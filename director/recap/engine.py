"""Stateless per-turn engine using an injected chat client and baseline, without direct
vendor-specific API calls. Feature options (`motion_plan`, `motion_plan_reveal_object`,
`tracking_walk`) keep stable defaults when omitted from the constructor."""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, replace
from enum import Enum

from .state.accessories import (
    AccessoryFeedback,
    AppearancePersistencePolicy,
    accessory_request_text,
    apply_active_accessory_state,
    infer_accessory_feedback_from_render,
    rendered_accessory_transitions,
    rendered_dynamic_text,
    resolve_accessory_subject,
    update_accessory_feedback,
)
from .motion.action_catalog import (
    action_prompt_hold_seconds,
    builtin_action_ids,
    contains_builtin_action,
)
from .motion.action_plan import (
    ACTION_HOLD_KEY,
    ACTION_STEPS_KEY,
    ActionPlan,
    ActionStep,
    decode_steps,
    encode_steps,
    explicit_dance_hold_seconds,
    extract_hold_seconds,
    plan_action_steps,
    step_record,
)
from .state.baseline_posture import current_static_holding, current_static_visual_subject
from .state.posture import (
    BodyPostureState,
    apply_body_posture,
    baseline_pose_text,
    commit_posture_support,
    confirm_body_posture,
    infer_body_posture_from_render,
    posture_label,
    posture_request_text,
    resolve_posture_subject,
    update_body_posture,
)
from .prompts.behavior import current_recap_request
from .motion.camera import (
    CameraControl,
    MotionPermissions,
    ShotPlanningResult,
    body_stop_fallback_text,
    camera_performance,
    plan_shot_intent,
    resolve_camera_intent,
    shot_body_stage_prompt,
)
from .state.expression import (
    FacialExpressionState,
    apply_facial_expression,
)
from .motion.interface_motion import INTERFACE_OP_KEY, classify_plan, classify_spoken_move
from .motion.motion_agent import (
    _prefix_performance,
    apply_motion_to_prompt,
    observe_scene,
    plan_stateful_motion,
)
from .caption.document import (
    coerce_baseline_mapping,
    compose_video_prompt,
    extract_baseline_environment,
    extract_baseline_subject,
)
from .prompts.library import (
    build_performance_messages,
    build_subject_messages,
    resolve_recap_system_prompts,
)
from .reference.placement import (
    adopt_r2v_placement_assignment,
    r2v_placement_assignment_request,
    split_r2v_subject_placement,
)
from .reference.placement_table import r2v_slot_occupied_hands
from .reference.queue import (
    R2VReferenceQueueSnapshot,
    bind_r2v_held_motion,
    r2v_source_reference_context,
    recover_r2v_held_object_motion,
    resolve_r2v_queue_intent,
)
from .reference.references import (
    R2VReference,
    apply_reference_to_video_prompt,
    extract_initial_visual_props,
    materialize_r2v_application,
    r2v_camera_holding_state,
    r2v_native_held_props,
    reference_stage_context,
    remove_initial_visual_props,
    resolve_r2v_intent,
    with_r2v_application_kind,
)
from .state.scene_items import (
    DescribedRequest,
    clean_description,
    default_wearable,
    find_scene_item,
    gift_phrase,
    item_appearance,
    noun_pattern,
    parse_item_intent,
    pick_surface,
    requested_colour,
    split_described_request,
    third_person,
    wearable_sentence,
)
from .motion.shot_fields import (
    normalize_shot_fields,
    normalize_shot_performance,
    normalize_shot_subject,
)
from .runtime.stage_diagnostics import (
    STAGE_NAMES as STAGE_NAMES,  # noqa: PLC0414 - preserved module-level re-export
    degraded_stages,
    sanitize_diagnostic_text,
    sanitize_rejected_subject,
    sanitize_stage_errors,
    stage_status_text,
)
from .state.timing import TimingWindow

DEFAULT_SUBJECT_TIMEOUT_SECONDS = 3.0
DEFAULT_PERFORMANCE_TIMEOUT_SECONDS = 3.0
DEFAULT_EMOTION_TIMEOUT_SECONDS = 3.0
DEFAULT_ITEM_TIMEOUT_SECONDS = 3.0
MAX_REFERENCE_FRAME_BYTES = 512 * 1024

logger = logging.getLogger(__name__)
_DIAGNOSTIC_LOG_EXCERPT_CHARS = 2000


class RecapMode(str, Enum):
    NORMAL = "normal"
    FAREWELL = "farewell"


def _without_item_sentences(subject: str, noun: str, *, keep_worn: bool) -> str:
    """The Subject without the stage's own sentences about the object (its reach, its position)."""

    pattern = noun_pattern(noun)
    worn = re.compile(r"\b(?:wears?|wearing|worn)\b", re.IGNORECASE)
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", str(subject or "")):
        if pattern.search(sentence) and not (keep_worn and worn.search(sentence)):
            continue
        kept.append(sentence)
    return " ".join(part for part in kept if part)


_GESTURE_HAND = re.compile(r"\b(left|right)\s+(?:hand|forearm|arm)\b", re.IGNORECASE)


_SIDE_WORD = re.compile(r"\b(left|right)(\s+(?:forearm|hand|arm|wrist)s?)\b", re.IGNORECASE)


def _keep_the_waving_hand_free(prompt, holding: str):
    """Assign a waving gesture to the unoccupied hand when the other hand holds an object."""

    performance = str(prompt.get("Performance") or "")
    if not re.search(r"\bwav", performance, re.IGNORECASE) or "both hands" in holding.lower():
        return prompt, holding
    wave_sides = {m.group(1).lower() for m in _SIDE_WORD.finditer(performance)}
    if len(wave_sides) != 1:
        return prompt, holding
    wave = next(iter(wave_sides))
    other = "right" if wave == "left" else "left"
    hold_sides = {
        m.group(1).lower()
        for m in re.finditer(r"\b(left|right)\s+(?:hand|arm)\b", holding, re.IGNORECASE)
    }  # noqa: E501
    if hold_sides == {wave}:
        swapped = _SIDE_WORD.sub(lambda m: f"{other}{m.group(2)}", performance)
        return {**prompt, "Performance": swapped}, holding
    if not hold_sides and re.search(r"\bin one hand\b|\bwith one hand\b", holding, re.IGNORECASE):
        changed = re.sub(
            r"(?:in|with) one hand", f"in her {other} hand", holding, count=1, flags=re.IGNORECASE
        )  # noqa: E501
        is_valid, canonical = _holding_contract(changed)
        if is_valid and canonical:
            return prompt, canonical
    return prompt, holding


def _shift_the_gift_first(prompt, description: str, moved: str):
    """The gift changes hands before the wave: say so, otherwise the state change has no cause."""

    hand = re.search(r"in her (left|right) hand", moved)
    performance = str(prompt.get("Performance") or "")
    if not hand or not performance:
        return prompt
    performance = re.sub(
        r"[,;]?\s*(?:and\s+)?then\s+(?:lowers|returns|brings)\b[^.]*?\b(?:resum\w+|regrip\w*|re-grip\w*)\b[^.]*",
        "",
        performance,
        flags=re.IGNORECASE,
    ).rstrip(" ,;")
    if not performance.endswith("."):
        performance += "."
    prompt = {**prompt, "Performance": performance}
    from .caption.reference_caption import _head_noun_of_description

    name = (
        _head_noun_of_description(description) or (gift_phrase(description).split() or ["gift"])[-1]
    )  # noqa: E501
    lead = re.match(r"(The character|She|He)\s+", performance)
    subject = lead.group(1) if lead else "She"
    rest = performance[lead.end() :] if lead else performance
    return {
        **prompt,
        "Performance": f"{subject} first shifts the {name} into her {hand.group(1)} hand, then "
        + rest[:1].lower()
        + rest[1:],  # noqa: E501
    }


_BOTH_LIMBS = re.compile(r"\bboth\s+(forearms|hands|arms)\b", re.IGNORECASE)


def _wave_with_one_hand(prompt, holding: str):
    """Both hands hold the gift and the stage waves "with both forearms": one hand waves, the other holds."""  # noqa: E501

    performance = str(prompt.get("Performance") or "")
    if not re.search(r"\bwav", performance, re.IGNORECASE):
        return prompt
    detour = r"[^.]*\bputs? down\b[^.]*\bback up\."
    cleaned = " ".join(re.sub(detour, " ", str(prompt.get("Subject") or "")).split())
    if cleaned != str(prompt.get("Subject") or ""):
        prompt = {**prompt, "Subject": cleaned}
    if re.search(
        r"\breleases?\b|\bputs? (?:it |the \w+ )?down\b|\bsets? (?:it |the \w+ )?down\b|\bsettle",
        performance,
        re.IGNORECASE,
    ):  # noqa: E501
        count = "three" if re.search(r"\bthree\b|\b3\b", performance) else "two"
        side = "left" if re.search(r"\bright hand\b", holding, re.IGNORECASE) else "right"
        subject = str(prompt.get("Subject") or "")  # noqa: E501
        return {
            **prompt,
            "Subject": subject,
            "Performance": (
                f"The character lifts her {side} forearm naturally until the hand is visible near shoulder level, "  # noqa: E501
                f"with the elbow comfortably bent. She keeps the upper arm relaxed and completes {count} moderate "  # noqa: E501
                "side-to-side waves with a loose wrist and naturally extended fingers."
            ),
        }
    if "both hands" not in holding.lower():
        return prompt
    if not re.search(
        r"\bboth\s+(?:forearms|hands|arms)\b|\bhands are visible\b|\belbows\b|\bwrists\b",
        performance,
        re.IGNORECASE,
    ):  # noqa: E501
        return prompt
    one = _BOTH_LIMBS.sub(
        lambda m: {
            "forearms": "her right forearm",
            "hands": "her right hand",
            "arms": "her right arm",
        }[m.group(1).lower()],
        performance,
    )  # noqa: E501
    for old, new in (
        (r"\buntil her hands are visible\b", "until the hand is visible"),
        (r"\bher hands\b(?= are)", "the hand"),
        (r"\bher hands\b", "the hand"),
        (r"\bher elbows\b", "the elbow"),
        (r"\bher upper arms\b", "the upper arm"),
        (r"\bloose wrists\b", "a loose wrist"),
        (r",?\s*then lowers (?:her )?hands?\b[^,.]*", ""),
        (r"\s*simultaneously\b", ""),
    ):
        one = re.sub(old, new, one, flags=re.IGNORECASE)
    return {**prompt, "Performance": one}


def _hold_in_free_hand(holding: str, prompt) -> str:
    """Reassign a two-handed hold to the non-waving hand when a single-hand wave is rendered."""

    performance = str(prompt.get("Performance") or "")
    if not holding or "both hands" not in holding.lower() or not performance:
        return holding
    if re.search(
        r"\bboth\s+(?:hands|arms|forearms)\b|\bclaps?\b|\bsimultaneously\b",
        performance,
        re.IGNORECASE,
    ):  # noqa: E501
        return holding
    sides = {m.group(1).lower() for m in _GESTURE_HAND.finditer(performance)}
    if len(sides) != 1:
        return holding
    other = "right" if sides == {"left"} else "left"
    changed = re.sub(
        r"(?:in|with) both hands", f"in her {other} hand", holding, count=1, flags=re.IGNORECASE
    )  # noqa: E501
    is_valid, canonical = _holding_contract(changed)
    return canonical if is_valid and canonical else holding


def _second_object_in_the_other_hand(first: str, second: str) -> bool:
    """ "holds a candy jar with her left arm" + "holds a piece of candy in her right hand": another object."""  # noqa: E501

    def hand(text: str) -> str:
        m = re.search(r"\b(left|right)\s+(?:hand|arm)\b", text, re.IGNORECASE)
        return m.group(1).lower() if m else ""

    a, b = hand(first), hand(second)
    if "both hands" in first.lower() or "both hands" in second.lower():
        return False
    if (
        a
        and not b
        and re.search(
            r"\b(?:one|a|her|his)\s+hand\b|\bnear (?:her|his) (?:lips|mouth)\b",
            second,
            re.IGNORECASE,
        )
    ):  # noqa: E501
        return True
    return bool(a and b and a != b)  # noqa: E501


def _gift_wearable_kind(description: str) -> tuple[str, str]:
    from .state.scene_items import wearable_kind

    kind, matched = wearable_kind(description)
    return (
        (kind, matched.lower())
        if kind in {"headwear", "eyewear", "headphones", "scarf"}
        else ("", "")
    )  # noqa: E501


def _hold_head(text: str) -> str:
    """ "(3)(H) She holds a candy jar close to her chest with her left arm." -> "jar"."""

    m = re.search(
        r"\bholds?\s+(?:an?|the|some|one|her|his)?\s*(?P<np>.+?)\s+(?:in|with|close|against|near|before|at|by|on|to)\b",
        text,
        re.IGNORECASE,
    )
    words = re.findall(r"[A-Za-z]+", m.group("np")) if m else []
    if words and words[-1].lower() in {"hand", "hands"}:
        return ""
    if len(words) >= 3 and words[-2].lower() == "of":
        return words[-1].lower().rstrip("s")
    return words[-1].lower().rstrip("s") if words else ""


def _item_description_head(item: str) -> str:
    """Extract a normalized head noun from an item description by stripping
    trailing clauses, punctuation, and simple plural suffixes.
    """
    clause = re.split(
        r"[.;:]|\b(?:with|that|which|overflowing|partially|wrapped|filled)\b|,",
        item.strip(),
        maxsplit=1,
    )[0]  # noqa: E501
    words = re.findall(r"[A-Za-z]+", clause)
    return words[-1].lower().rstrip("s") if words else ""


def _same_object(previous, holding: str) -> bool:
    """Return whether two hand-action sentences refer to the same held object by comparing head nouns."""

    now = _hold_head(holding)
    before = {
        h
        for h in (
            _hold_head(previous.holding_subject),
            _item_description_head(previous.item),
        )
        if h
    }
    if now and before:
        return now in before or any(
            now in h or h in now for h in before if len(h) >= 4 and len(now) >= 4
        )  # noqa: E501

    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _FILLER_WORDS}

    return bool(
        words(holding) & (words(previous.item.split(".")[0]) | words(previous.holding_subject))
    )  # noqa: E501


_FILLER_WORDS = frozenset(
    {
        "holds",
        "holding",
        "both",
        "hands",
        "hand",
        "left",
        "right",
        "with",
        "from",
        "that",
        "this",
        "her",
        "his",
        "their",
        "front",
        "chest",
        "close",
        "near",
        "against",
        "pair",
        "cute",
    }
)  # noqa: E501


def _without_accessory_sentences(subject: str, kind: str) -> str:
    """The Subject without the sentences that put an accessory on her that the scene never had."""

    from .state.accessories import _ACCESSORY_TERMS

    label, pattern = _ACCESSORY_TERMS[kind]
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", str(subject or "")):
        if (label in sentence or re.search(pattern, sentence, re.IGNORECASE)) and re.search(
            r"\b(?:wears?|worn|wearing)\b", sentence, re.IGNORECASE
        ):
            continue
        kept.append(sentence)
    return " ".join(part for part in kept if part)


def _without_repeated_sentences(text: str) -> str:
    seen: set[str] = set()
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", str(text or "")):
        key = sentence.strip().casefold()
        if key and key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
    return " ".join(part for part in kept if part)


_CAMERA_COMMAND = re.compile(
    r"\b(?:camera (?:moves?|pans?|zooms?|tilts?|tracks?|pulls?|pushes?)|zoom (?:in|out)|pan (?:left|right))\b",  # noqa: E501
    re.IGNORECASE,
)


def _clean_text(value) -> str:
    text = str(value or "").strip()
    return "" if text.casefold() in {"(none)", "none"} else text


def _plan_summary(plan) -> dict:
    return {
        "source": plan.source,
        "split": plan.split,
        "elapsed_seconds": plan.elapsed_seconds,
        "steps": [{"text": step.text, "hold_seconds": step.hold_seconds} for step in plan.steps],
    }


@dataclass(frozen=True)
class ItemFeedback:
    """Immutable held-object state snapshot containing the canonical `(H)` sentence
    (`holding_subject`), appearance paragraph (`item`), and owning visual `reference_id`."""

    holding_subject: str = ""
    item: str = ""
    reference_id: str | None = None

    def __post_init__(self):
        for name in ("holding_subject", "item"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            object.__setattr__(self, name, value.strip())
        if self.reference_id is not None:
            if not isinstance(self.reference_id, str):
                raise TypeError("reference_id must be a string or None")
            reference_id = self.reference_id.strip()
            if not reference_id:
                raise ValueError("reference_id cannot be blank")
            object.__setattr__(self, "reference_id", reference_id)
        if self.holding_subject:
            is_valid, canonical = _holding_contract(self.holding_subject)
            if not is_valid or not canonical or canonical != self.holding_subject:
                raise ValueError(
                    "holding_subject must be exactly one canonical numbered (H) sentence"
                )


_PUBLIC_ITEM_RE = re.compile(
    r"<public_item>\s*(.*?)\s*</public_item>",
    re.IGNORECASE | re.DOTALL,
)
_HELD_ITEM_RE = re.compile(
    r"<held_item>\s*(.*?)\s*</held_item>",
    re.IGNORECASE | re.DOTALL,
)
_ITEM_CHANNEL_TAG_RE = re.compile(r"</?(?:public_item|held_item)>", re.IGNORECASE)
_ITEM_CHANNEL_INTENT_RE = re.compile(
    r"<\s*/?\s*(?:public|held)[\s_-]*item\b|"
    r"[\"']?\b(?:public|held)[\s_-]*item\b[\"']?\s*[:=]",
    re.IGNORECASE,
)
_NONE_ITEM_RE = re.compile(r"^\s*\(?none\)?\s*[.!?]?\s*$", re.IGNORECASE)
_MOTION_STOP_INTENT_RE = re.compile(
    r"\b(?:stop|cease|cancel|end)\b",
    re.IGNORECASE,
)
_KEEP_MOVING_INTENT_RE = re.compile(
    r"keep\s+(?:going|moving)|do\s+not\s+stop|don't\s+stop",
    re.IGNORECASE,
)
_STOP_REQUEST_PREFIX_RE = re.compile(
    r"(?:\b(?:please|now|can\s+you|could\s+you|would\s+you|okay|ok)\b|[\s,，])*",
    re.IGNORECASE,
)
_GLOBAL_STOP_PREFIX_RE = re.compile(
    r"\b(?:all|every)\s+(?:actions?|movements?|motion)\s*$", re.IGNORECASE
)
_STOP_REQUEST_CONTINUATION_RE = re.compile(
    r"[,，;；。.!?！？\n]\s*\S|\b(?:and|then|afterwards|finally|but|while)\b",
    re.IGNORECASE,
)
_STOP_RECOVERY_SUFFIX_RE = re.compile(
    r"(?:waving|scratching(?:\s+your\s+head)?)\s*"
    r"(?:[,，]\s*)?(?:(?:and|then)\s+)?lower\s+(?:your\s+|both\s+)?(?:hands?|arms?)",
    re.IGNORECASE,
)
_STOP_HOLD_SUFFIX_RE = re.compile(
    r"(?:(?P<head_en>nodding(?:\s+your\s+head)?|shaking\s+your\s+head)|waving|scratching(?:\s+your\s+head)?)\s*(?:[,;.!?]\s*|(?:and|then|while)\s+)*(?:keep|maintain|hold)\s+(?:(?:your|the)\s+)?(?:current|existing|same|original)\s+(?:pose|posture|hand\s+(?:support|positions?)|support|position)(?:[,;\s]+(?:(?:and|while|then)\s+)?(?P<gaze_en>(?:look(?:ing)?|gaz(?:e|ing))\s+(?:at|towards?)\s+(?:the\s+)?camera))?",
    re.IGNORECASE,
)
_HEAD_SCRATCH_STOP_RE = re.compile(
    r"\b(?:stop|cease|end)\s+scratch(?:ing)?\b|\bscratch(?:ing)?\s+(?:my|your|the|their|his|her|its)?\s*(?:head|hair|scalp)\b",
    re.IGNORECASE,
)


def _is_motion_stop_instruction(value: object) -> bool:
    text = current_recap_request(str(value or "")).strip()
    if not text or _KEEP_MOVING_INTENT_RE.search(text):
        return False
    stop = _MOTION_STOP_INTENT_RE.search(text)
    if stop is None:
        return False
    prefix = text[: stop.start()]
    suffix = text[stop.end() :].rstrip(".!?。！？").strip()
    if not _STOP_REQUEST_PREFIX_RE.fullmatch(prefix):
        global_prefix = _GLOBAL_STOP_PREFIX_RE.search(prefix)
        if (
            global_prefix is None
            or suffix
            or not _STOP_REQUEST_PREFIX_RE.fullmatch(prefix[: global_prefix.start()])
        ):
            return False
    if re.search(r"\b(?:keep|maintain|hold)\b", suffix, re.IGNORECASE):
        return bool(_STOP_HOLD_SUFFIX_RE.fullmatch(suffix))
    continuation = _STOP_REQUEST_CONTINUATION_RE.search(suffix)
    return continuation is None or bool(_STOP_RECOVERY_SUFFIX_RE.fullmatch(suffix))


def _is_head_scratch_stop_instruction(value: object) -> bool:
    text = current_recap_request(str(value or "")).strip()
    return bool(_is_motion_stop_instruction(text) and _HEAD_SCRATCH_STOP_RE.search(text))


_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?。！？])\s+|[,;，；]\s*(?:and\s+)?(?:then\s+)?|\s+(?:and\s+then|then)\s+",
    re.IGNORECASE,
)
_SPIN_RE = re.compile(
    r"\b(?:spin|spins|spun|spinning|rotate|rotates|rotated|rotating|rotations?|full\s+turns?|360[- ]degree\s+turns?)\b",
    re.IGNORECASE,
)
_NON_SPIN_ACTION_RE = re.compile(
    r"\b(?:clap(?:s|ped|ping)?|touch(?:es|ed|ing)?|wave(?:s|d|ing)?|squat(?:s|ted|ting)?|balanc(?:e|es|ed|ing)?|single[- ]leg|sit(?:s|ting)?\s+(?:back|down)|stand(?:s|ing)?\s+up\b|walk(?:s|ed|ing)?|jump(?:s|ed|ing)?|kneel(?:s|ed|ing)?|bow(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "once": 1, "twice": 2, "thrice": 3,
}  # fmt: skip
_SPIN_COUNT_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:total\s+of|exactly)\s+(one|two|three|four|five|\d+)\b",
        r"\b(one|two|three|four|five|\d+)(?:(?:\s+|,\s*)[\w-]+){0,4}\s+"
        r"(?:times|rotations?|turns?|circles?)\b",
        r"\b(once|twice|thrice)\b",
    )
)


def _is_spin(text: str) -> bool:
    return bool(_SPIN_RE.search(text))


def _spin_count(text: str) -> int:
    """Requested number of full rotations; a bare spin verb means two."""

    for pattern in _SPIN_COUNT_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            value = match.group(1).lower()
            return int(value) if value.isdigit() else _COUNT_WORDS.get(value, 1)
    if re.search(
        r"\b(?:spin|spins|spun|spinning|rotate|rotates|rotated|rotating)\b",
        text,
        re.IGNORECASE,
    ):
        return 2
    return 1


def _deterministic_turn_fallback(value: object) -> tuple[str, str] | None:
    """Return a full-turn prompt when Subject generation is unavailable."""

    text = str(value or "").strip()
    if not text or builtin_action_ids(text) != {"turn"} or _NON_SPIN_ACTION_RE.search(text):
        return None
    clauses = [c.strip().strip(".") for c in _CLAUSE_BOUNDARY_RE.split(text) if c]
    spins = [c for c in clauses if contains_builtin_action(c) and _is_spin(c)]
    if not spins:
        return None
    count = max(_spin_count(clause) for clause in spins)
    noun = "rotation" if count == 1 else "rotations"
    subject = (
        f"The character completes exactly {count} full 360-degree {noun} in one direction. "
        "The head, gaze, neck, shoulders, torso, hips, and feet rotate together, and the "
        "character returns to face the camera only after the final rotation, then holds still."
    )
    direction = (
        " clockwise as seen from above"
        if re.search(r"clockwise", text, re.I)
        and not re.search(r"counter", text, re.I)  # noqa: E501
        else " counter-clockwise as seen from above"
        if re.search(r"counter", text, re.I)
        else " in one direction"
    )
    cycles = "once" if count == 1 else f"{count} times"
    performance = (
        "The character begins facing the camera with the whole body still. "
        f"The character spins around {cycles} on the spot, turning{direction}: the character "
        "turns one shoulder away from the camera, so the face passes through a clear side view, "
        "back view and opposite side view, and comes back to face the camera, the hair and clothes "
        "swinging "
        "with the turn"
        + f", for the {count} complete 360-degree {noun}"
        + ("" if count == 1 else ", repeating the same full circle each time")
        + ". After the final rotation the character holds the front-facing pose still without "
        "starting another turn."
    )
    return subject, performance


_PREVIOUS_WAS_LOWERING = re.compile(
    r"\blower(?:s|ed|ing)?\b|\bdrop(?:s|ped|ping)?\b|\bput(?:s|ting)? down\b",
    re.IGNORECASE,
)  # noqa: E501
_LOWERING_PERFORMANCE = re.compile(
    r"^\s*(?:the character|she|he|it)?\s*(?:lowers|drops|puts down|lets)\b", re.IGNORECASE
)  # noqa: E501
_SIMULTANEOUS = re.compile(r"\bat the same time\b|\bsimultaneous", re.IGNORECASE)
_SIMULTANEOUS_NOTE = (
    "Timing note: actions in User Speech joined by simultaneous markers (such as "
    '"at the same time" or "while") start together and run concurrently in one '
    "continuous motion. Describe them as simultaneous; never write one as happening "
    'after another settles (e.g., no "then as she settles").'
)
_REFERENCE_RELEASE = (
    "The character first lowers any raised arm to hang relaxed at the side, then"  # noqa: E501
)


_TIMED_FIRST_PHASE = re.compile(
    r"^(\s*0(?:\.0+)?\s*-\s*[\d.]+\s*s\s+)the character\s+", re.IGNORECASE
)  # noqa: E501


def _with_arm_release(performance: str) -> str:
    """Merge an arm-release clause into the action sentence, joining the first phase of timed gestures
    so renderer summaries retain both."""

    timed = _TIMED_FIRST_PHASE.match(performance)
    if timed:
        return (
            f"{timed.group(1)}the character first lowers any raised arm all the way down to hang "
            "relaxed at the side, the hand open and no longer pointing, and "
            f"{performance[timed.end() :]}"
        )
    lead = "The character "
    rest = performance[len(lead) :] if performance.startswith(lead) else performance
    return f"{_REFERENCE_RELEASE} {rest[:1].lower() + rest[1:]}"


_TAIL = r"[\s,，。.!！]*$"
_HEAD_GESTURES = {
    "nod": (
        re.compile(
            r"nod(?:\s+your\s+head)?(?:\s+(once|twice))?"
            + _TAIL,  # noqa: E501
            re.IGNORECASE,
        ),
        "the character tilts the head forward, lowering the chin until it nearly touches the collar",  # noqa: E501
        "the character lifts the head back to upright",
        "the character returns to upright, facing the camera",
        "nods {noun}, lowering the chin toward the collar and lifting the head back to upright each time",  # noqa: E501
    ),
    "shake": (
        re.compile(
            r"shake(?:\s+your)?\s+head(?:\s+(once|twice))?"
            + _TAIL,  # noqa: E501
            re.IGNORECASE,
        ),
        "the character turns the head to the left until the face is in clear profile",
        "the character turns the head through the center to the right until the face is in clear profile",  # noqa: E501
        "the character returns the head to facing the camera",
        "shakes the head {noun}, turning it to one side and then the other",
    ),
    "blink": (
        re.compile(
            r"blink(?:\s+(once|twice))?" + _TAIL,  # noqa: E501
            re.IGNORECASE,
        ),
        "the character's eyes close fully",
        "the character's eyes open",
        "the character's eyes open and look at the camera",
        "blinks {noun}, the eyes closing fully and opening again each time",
    ),
}


_HEAD_GESTURE_STATES = {
    "nod": (
        "The character begins with the head upright and level, looking directly toward the lens.",
        "The character ends with the head upright and level, looking directly toward the lens.",
    ),
    "shake": (
        "The character begins with the head upright and level, looking directly toward the lens.",
        "The character ends with the head upright and level, looking directly toward the lens.",
    ),
    "blink": (
        "The character begins with the eyes open, looking directly toward the lens.",
        "The character ends with the eyes open, looking directly toward the lens.",
    ),
}


def _head_gesture_timeline(count: int, down: str, up: str, settle: str) -> str:
    """One phase per second (shorter for three), so the model gets a pitch for every moment."""

    step = 1.0 if count <= 2 else 0.8
    parts, t = [], 0.0
    for index in range(count):
        parts.append(f"{t:g}-{t + step:g}s {down}")
        t += step
        parts.append(f"{t:g}-{t + step:g}s {up if index < count - 1 else settle}")
        t += step
    return "; ".join(parts) + "."


def _deterministic_head_gesture(value: object) -> tuple[str, str] | None:
    """Rewrite standalone head nod, head shake, or blink requests into deterministic timed sequences
    using gender-neutral phrasing."""

    text = str(value or "").strip()
    for _kind, (pattern, down, up, settle, subject_template) in _HEAD_GESTURES.items():
        match = pattern.match(text)
        if not match:
            continue
        if match.group(1):
            count = 2 if match.group(1).lower() == "twice" else 1
        else:
            count = 2
        noun = "once" if count == 1 else ("twice" if count == 2 else "three times")
        subject = f"The character {subject_template.format(noun=noun)}, then holds still facing the camera."  # noqa: E501
        start, end = _HEAD_GESTURE_STATES[_kind]
        return subject, f"{start} {_head_gesture_timeline(count, down, up, settle)} {end}"
    return None


def _valid_item_channel_wrappers(raw):
    """Return whether all channel tags form unique, non-nested wrappers."""
    tags = list(_ITEM_CHANNEL_TAG_RE.finditer(raw))
    if not tags:
        return False

    without_exact_tags = _ITEM_CHANNEL_TAG_RE.sub("", raw)
    if _ITEM_CHANNEL_INTENT_RE.search(without_exact_tags):
        return False

    opened = None
    counts = {"public_item": 0, "held_item": 0}
    for tag in tags:
        token = tag.group().casefold()
        channel = "public_item" if "public_item" in token else "held_item"
        is_closing = token.startswith("</")
        if is_closing:
            if opened != channel:
                return False
            opened = None
            counts[channel] += 1
        else:
            if opened is not None:
                return False
            opened = channel
    return opened is None and all(count <= 1 for count in counts.values())


def _normalize_item_channel(value):
    value = (value or "").strip()
    return "" if _NONE_ITEM_RE.fullmatch(value) else value


_TAKE_OFF_BY_KIND = {
    "eyewear": (
        "raises both hands to the frames at the temples, lifts the {noun} off the face, "
        "and lowers them out of frame at the side, ending with the face bare and the hands down."
    ),
    "headphones": (
        "raises both hands to the ear cups, lifts the {noun} off the head, and lowers them out of "
        "frame at the side, ending with the ears bare and the hands down."
    ),
    "headwear": (
        "raises both hands to the {noun}, lifts it off the head, and lowers it out of frame at "
        "the side, ending with the head bare and the hands down."
    ),
    "scarf": (
        "unwinds the {noun} from the neck with both hands and lowers it out of frame at the "
        "side, ending with the neck bare and the hands down."
    ),
}


def _worn_accessory_take_off(kind: str, noun: str, subject: str) -> str:
    """The take-off of an accessory the session itself put on, written without the model."""

    from .caption.vidu_prompt import _subject_pronouns

    pronoun, possessive = _subject_pronouns(subject)
    word = pronoun if pronoun in {"She", "He", "It"} else "The character"
    body = _TAKE_OFF_BY_KIND.get(kind, "takes the {noun} off and lowers it out of frame.")
    body = body.format(noun=str(noun or kind).strip() or kind)
    if possessive in {"her", "his", "its", "their"}:
        for part in ("face", "head", "neck", "ears"):
            body = body.replace(f" the {part}", f" {possessive} {part}")
    return f"{word} {body}"


def _parse_item_channels(raw, *, has_holding):
    """Split an Item response into public and feedback-only descriptions, treating untagged responses
    as public text that also seeds held-item feedback when a final `(H)` is present."""
    raw = _strip_fences(raw).strip()
    has_channel_intent = bool(_ITEM_CHANNEL_INTENT_RE.search(raw))
    if not has_channel_intent:
        text = _normalize_item_channel(raw)
        return text, (text if has_holding else "")
    if not _valid_item_channel_wrappers(raw):
        return "", ""

    public_matches = list(_PUBLIC_ITEM_RE.finditer(raw))
    held_matches = list(_HELD_ITEM_RE.finditer(raw))
    if len(public_matches) > 1 or len(held_matches) > 1:
        return "", ""
    if not public_matches and not held_matches:
        if has_channel_intent:
            return "", ""

    public_item = _normalize_item_channel(public_matches[0].group(1) if public_matches else "")
    held_item = _normalize_item_channel(held_matches[0].group(1) if held_matches else "")
    if has_holding and held_item and not public_item:
        public_item = held_item
    return public_item, (held_item if has_holding else "")


def _strip_markdown(text):
    """Strip Markdown emphasis and inline code markers from sentence text while preserving internal
    hyphens and underscores."""
    if not text:
        return text
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"^\s*#{1,6}\s*", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def parse_marked(text):
    """Parse marked Subject text into maps of sentence numbers to plain text (`segments`) and tag kinds
    (`"S"`, `"D"`, `"M"`, `"H"`, or `None`)."""
    matches = list(re.finditer(r"\((\d+)\)", text))
    segments = {}
    kinds = {}
    for index, match in enumerate(matches):
        number = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        tag = re.match(r"\(([SDMH])\)\s*", body)
        if tag:
            kinds[number] = tag.group(1)
            body = body[tag.end() :].strip()
        else:
            kinds[number] = None
        segments[number] = _strip_markdown(body)
    return segments, kinds


def rebuild_marked(segments, kinds=None):
    """Rebuild a Subject from numbered (S), (D), and (H) segments."""
    kinds = kinds or {}
    parts = []
    for number in sorted(segments):
        tag = f"({kinds[number]})" if kinds.get(number) else ""
        parts.append(f"({number}){tag} {segments[number]}".rstrip())
    return " ".join(parts)


def rebuild_clean(segments):
    """Rebuild the plain, unmarked Subject used in the final video prompt."""
    return " ".join(segments[number] for number in sorted(segments))


@dataclass(frozen=True)
class SubjectParts:
    """A Subject split by Recap's internal sentence-marker contract."""

    marked: bool
    clean: str
    static: str
    dynamic: str
    holding: str


def split_subject_parts(subject: str) -> SubjectParts:
    """Split marked Subject text into static, dynamic (including `M` and untyped numbered sentences),
    and final holding (`H`) parts with markers removed."""

    segments, kinds = parse_marked(subject)
    if not segments:
        clean = _strip_markdown(subject.strip())
        return SubjectParts(
            marked=False,
            clean=clean,
            static="",
            dynamic="",
            holding="",
        )
    static_segments = {
        number: text for number, text in segments.items() if kinds.get(number) == "S"
    }
    dynamic_segments = {
        number: text for number, text in segments.items() if kinds.get(number) in {"D", "M", None}
    }
    holding_segments = {
        number: text for number, text in segments.items() if kinds.get(number) == "H"
    }
    return SubjectParts(
        marked=True,
        clean=rebuild_clean(segments),
        static=rebuild_clean(static_segments),
        dynamic=rebuild_clean(dynamic_segments),
        holding=rebuild_clean(holding_segments),
    )


def clean_marked_subject(subject):
    """Strip `(N)(S)` and `(N)(D)` markers, Markdown fences, and field prefixes from Subject text,
    preserving unmarked body text instead of returning an empty string."""
    return split_subject_parts(subject).clean


def _committed_posture_sentence(state):
    """Return the sentence describing a non-default committed posture at segment start, or an empty
    string for `None` or standing."""

    if state is None or not state.active:
        return ""
    return (
        "Committed body posture at the start of this segment (already true, not a request):\n"
        f"the character is {posture_label(state.posture)}. Any change of posture the "
        "user asks for starts from this pose, so a request to leave it is not already "
        "satisfied."
    )


def _strip_fences(raw):
    """Remove Markdown code fences from a model response."""
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", raw).strip()
    return raw


def parse_edits(raw):
    """Parse numbered model edit sentences into `(edits, tags)` with text cleaned for downstream merge
    validation."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", raw).strip()
    matches = list(re.finditer(r"\((\d+)\)", raw))
    edits = {}
    tags = {}
    for index, match in enumerate(matches):
        number = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        text = raw[start:end].strip()
        tag = re.match(r"\(([SDMH])\)\s*", text)
        if tag:
            tags[number] = tag.group(1)
            text = text[tag.end() :].strip()
        else:
            tags[number] = None
        text = _strip_markdown(text)
        if text:
            edits[number] = text
    return edits, tags


def _model_dynamic_sentences(edits, edit_tags):
    dynamic = []
    for key, value in edits.items():
        if not (isinstance(value, str) and value.strip()):
            continue
        if edit_tags.get(key) != "D":
            continue
        value = re.sub(r"^\s*\(\d+\)\s*", "", value.strip())
        value = re.sub(r"^\((?:[SDMH])\)\s*", "", value).strip()
        if value:
            dynamic.append(value)
    return dynamic


def _holding_sentences(edits, edit_tags):
    """Return valid marked holding sentences in model order."""
    holding = []
    for key, value in edits.items():
        if edit_tags.get(key) != "H" or not isinstance(value, str) or not value.strip():
            continue
        holding.append((int(key), value.strip()))
    return holding


_HOLDING_SENTENCE_RE = re.compile(
    r"(?P<actor>he|she|it|they|the character)\s+"
    r"(?P<verb>holds|hold)\s+"
    r"(?P<components>.+)\.",
    re.IGNORECASE,
)
_HOLDING_COMPONENT_RE = re.compile(
    r"(?P<object>.+?)\s+(?:in|with)\s+"
    r"(?:(?P<possessive>his|her|its|their)\s+)?"
    r"(?:(?P<hand>left|right|one|both)\s+)?(?P<hand_noun>hands|hand)",
    re.IGNORECASE,
)
_HOLDING_HAND_LOCATION_RE = re.compile(
    r"(?P<location>\s(?:in|with)\s+(?:his|her|its|their)\s+)"
    r"(?P<anatomical>anatomical\s+)?(?P<side>left|right)\s+(?P<part>hand|palm)\.$",
    re.IGNORECASE,
)
_HOLDING_SLOT_COMPONENT_RE = re.compile(
    r"(?P<actor>he|she|it|they|the character)\s+(?P<verb>holds|hold)\s+"
    r"(?P<object>.+?)\s+(?:in|on|at|under|behind|across|against)\s+"
    r"(?:(?P<possessive>his|her|its|their)\s+)?"
    r"(?P<slot>(?:left|right)-"
    r"(?:hand-overhead|hand-extended|hand-beside-face|palm-up|underarm|elbow-crook"
    r"|hip|knee|chest|shoulder|behind-back)|"
    r"head-top|both-hands|hands|on-surface)\.",
    re.IGNORECASE,
)
_HOLDING_NO_HAND_LOCATION = {
    "head-top": "her head",
    "left-shoulder": "her left shoulder",
    "right-shoulder": "her right shoulder",
    "on-surface": "the surface",
}
_HOLDING_NO_HAND_PROSE_RE = re.compile(
    r"(?P<actor>he|she|it|they|the character)\s+(?P<verb>holds?)\s+"
    r"(?P<object>.+?)\s+"
    r"(?:on\s+(?:(?P<possessive>his|her|its|their)\s+)?"
    r"(?P<location>head|left shoulder|right shoulder)|on the surface)\.",
    re.IGNORECASE,
)
_NO_HAND_PROSE_SLOTS = {
    "head": "head-top",
    "left shoulder": "left-shoulder",
    "right shoulder": "right-shoulder",
    "surface": "on-surface",
}


def _slot_canonical_location(possessive: str | None, slot: str) -> str:
    """Convert a placement slot name inside an `(H)` sentence to its canonical hand or non-hand
    location prose."""

    spelled = slot.casefold()
    owner = possessive.casefold() if possessive else "her"
    if spelled in ("hands", "both-hands"):
        return "both hands"
    if spelled in _HOLDING_NO_HAND_LOCATION:
        location = _HOLDING_NO_HAND_LOCATION[spelled]
        if owner != "her" and location.startswith("her "):
            location = f"{owner} {location[4:]}"
        return location
    side = spelled.split("-", 1)[0]
    if side not in ("left", "right"):
        return ""
    return f"{owner} {side} hand"


def _canonicalize_holding_slot(text: str) -> tuple[str, bool]:
    """Rewrite placement slot names in an `(H)` sentence to plain prose and return `(text,
    spends_no_hand)`."""

    stripped = text.strip()
    match = _HOLDING_SLOT_COMPONENT_RE.fullmatch(stripped)
    slot = match.group("slot").casefold() if match is not None else None
    if slot is None:
        match = _HOLDING_NO_HAND_PROSE_RE.fullmatch(stripped)
        if match is None:
            return text, False
        slot = _NO_HAND_PROSE_SLOTS[match.group("location").casefold()]
    location = _slot_canonical_location(match.group("possessive"), slot)
    if not location:
        return text, False
    no_hand = slot in _HOLDING_NO_HAND_LOCATION
    object_phrase = match.group("object").strip()
    preposition = "on" if no_hand else "in"
    return (
        f"{match.group('actor')} {match.group('verb')} {object_phrase} {preposition} {location}.",
        no_hand,
    )


_ANY_H_TAG_RE = re.compile(r"\(\s*h\s*\)", re.IGNORECASE)
_HOLDING_OBJECT_ANY_RE = re.compile(
    r"(?P<actor>he|she|it|they|the character)\s+(?P<verb>holds?)\s+"
    r"(?P<object>(?:a|an|the|another|one|his|her|its|their)\s+[^.]+?)\s+"
    r"(?:on|at)\s+(?:(?:her|his|its|their)\s+)?"
    r"(?:head|left shoulder|right shoulder|surface)\.",
    re.IGNORECASE,
)


def _held_without_a_hand(text, number, expected_possessive):
    """Validate a holding sentence whose placement slot occupies no hand, ensuring a single named
    object without transition verbs."""

    match = _HOLDING_OBJECT_ANY_RE.fullmatch(text)
    if match is None:
        return False, ""
    object_phrase = match.group("object").strip()
    if (
        _HOLDING_OBJECT_START_RE.match(object_phrase) is None
        or _HOLDING_MULTI_COUNT_RE.match(object_phrase)
        or _HOLDING_OBJECT_FORBIDDEN_RE.search(object_phrase)
    ):
        return False, ""
    possessive = re.search(r"\b(?:on|at)\s+(her|his|its|their)\b", text, re.IGNORECASE)
    if possessive is not None and possessive.group(1).casefold() != expected_possessive:
        return False, ""
    return True, f"({number})(H) {text}"


_SUBJECT_WITH_PLACEMENT_TOKENS = 1024
_SUBJECT_CONTROL_RE = re.compile(
    r"\b(?:item[\s_-]*transition|holding[\s_-]*state|held[\s_-]*state)\s*[:=]|"
    r"</?(?:item[\s_-]*transition|holding[\s_-]*state|held[\s_-]*state)\b",
    re.IGNORECASE,
)
_HOLDING_OBJECT_FORBIDDEN_RE = re.compile(
    r"(?:^|\s)(?:\(none\)|none|nothing|no\s+(?:item|object|thing))\s*$|"
    r"\b(?:item[\s_-]*transition|holding[\s_-]*state|held[\s_-]*state)\b|"
    r"[<>=,;:&/+]|"
    r"\b(?:and|or|plus|then|while|as|before|after)\b|"
    r"\bbroadly\b",
    re.IGNORECASE,
)
_HOLDING_OBJECT_START_RE = re.compile(
    r"(?:(?:a|an|the|another|one|two|three|four|both|some|his|her|its|their)\s+|"
    r"\d+\s+)",
    re.IGNORECASE,
)
_HOLDING_MULTI_COUNT_RE = re.compile(
    r"^(?:(?:the|his|her|its|their)\s+)?(?:two|three|four|both|some|\d+)\b",
    re.IGNORECASE,
)


_HAND_SUBJECT_HOLDING_RE = re.compile(
    r"^(?P<poss>Her|His|Their|Its)\s+(?P<side>left|right)\s+hand\s+holds\s+(?P<object>.+?)\.?$",
    re.IGNORECASE,
)
_POSSESSIVE_ACTOR = {"her": "She", "his": "He", "their": "They", "its": "It"}


def _canonical_hand_subject(text):
    """Normalize hand-as-subject clauses (e.g., "Her left hand holds X.") into actor-as-subject form
    ("She holds X in her left hand.") to satisfy the holding-state contract."""

    match = _HAND_SUBJECT_HOLDING_RE.match(text.strip())
    if match is None:
        return text
    possessive = match.group("poss").lower()
    actor = _POSSESSIVE_ACTOR[possessive]
    verb = "hold" if actor == "They" else "holds"
    side = match.group("side").lower()
    return f"{actor} {verb} {match.group('object')} in {possessive} {side} hand."


def _canonical_holding_hand_location(text):
    """Normalize an explicit anatomical palm location to its corresponding hand for final occupancy
    checks."""

    match = _HOLDING_HAND_LOCATION_RE.search(text)
    if match is None or (match.group("part").lower() == "hand" and not match.group("anatomical")):
        return text
    return f"{text[: match.start()]}{match.group('location')}{match.group('side')} hand."


def _merge_accessory_feedback(
    from_speech: AccessoryFeedback,
    from_render: AccessoryFeedback,
    previous: AccessoryFeedback | None,
    *,
    rendered_kinds: set[str] | None = None,
) -> AccessoryFeedback:
    """Merge speech and rendered motion accessory states, requiring rendered motion to confirm speech
    keywords and prioritizing speech when both name the same accessory kind."""

    before = previous.as_dict() if previous is not None else {}
    spoken = from_speech.as_dict()
    merged = dict(spoken)
    for kind, present in from_render.as_dict().items():
        if spoken.get(kind) == before.get(kind):
            merged[kind] = present
    if rendered_kinds is not None:
        for kind, present in spoken.items():
            if present == before.get(kind) or kind in rendered_kinds:
                continue
            if kind in before:
                merged[kind] = before[kind]
            else:
                merged.pop(kind, None)
    speech_phrases = from_speech.phrase_dict()
    render_phrases = from_render.phrase_dict()
    phrases: dict[str, str] = {}
    for kind, present in merged.items():
        if not present:
            continue
        render_phrase = render_phrases.get(kind, "")
        speech_phrase = speech_phrases.get(kind, "")
        if render_phrase and re.search(r"[A-Za-z]", render_phrase):
            phrases[kind] = render_phrase
        elif speech_phrase:
            phrases[kind] = speech_phrase
        elif render_phrase:
            phrases[kind] = render_phrase
    return AccessoryFeedback(tuple(merged.items()), tuple(phrases.items()))


def _holding_contract(subject_raw):
    """Validate raw Subject output against the holding contract and return `(is_valid,
    canonical_holding)`, requiring at most one final uppercase `(H)` segment with a canonical hand
    location."""
    raw = _strip_fences(subject_raw or "")
    normalized_raw = _strip_markdown(raw)
    matches = list(re.finditer(r"\((\d+)\)", raw))
    prefix = raw[: matches[0].start()] if matches else raw
    if (
        prefix.strip()
        or _SUBJECT_CONTROL_RE.search(raw)
        or _SUBJECT_CONTROL_RE.search(normalized_raw)
    ):
        return False, ""
    holding = []
    recognized_h_tags = 0
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        body = raw[match.end() : end].strip()
        tag = re.match(r"\(([SDMH])\)\s*", body)
        if tag is None or tag.group(1) != "H":
            continue
        recognized_h_tags += 1
        text = _canonical_holding_hand_location(
            _canonical_hand_subject(_strip_markdown(body[tag.end() :].strip()))
        )
        holding.append((index, match.group(1), text))

    h_like_tags = list(_ANY_H_TAG_RE.finditer(raw))
    if len(h_like_tags) != recognized_h_tags:
        return False, ""
    if not holding:
        return True, ""
    if len(holding) != 1 or holding[0][0] != len(matches) - 1:
        return False, ""
    _index, number, text = holding[0]
    semantic = _HOLDING_SENTENCE_RE.fullmatch(text)
    if semantic is None:
        return False, ""
    actor = semantic.group("actor").casefold()
    verb = semantic.group("verb").casefold()
    if (actor == "they") != (verb == "hold"):
        return False, ""
    expected_possessive = {
        "he": "his",
        "she": "her",
        "it": "its",
        "they": "their",
        "the character": "their",
    }[actor]
    text, slot_spends_no_hand = _canonicalize_holding_slot(text)
    if slot_spends_no_hand:
        return _held_without_a_hand(text, number, expected_possessive)
    semantic = _HOLDING_SENTENCE_RE.fullmatch(text)
    if semantic is None:
        return False, ""
    components = semantic.group("components")
    position = 0
    component_count = 0
    for component in _HOLDING_COMPONENT_RE.finditer(components):
        separator = components[position : component.start()]
        object_phrase = component.group("object").strip()
        if component_count and object_phrase.lower().startswith("and "):
            object_phrase = object_phrase[4:].strip()
            separator = " and "
        if component_count and re.fullmatch(r"\s+and\s+", separator, re.IGNORECASE) is None:
            return False, ""
        if not component_count and separator.strip():
            return False, ""
        if (
            not object_phrase
            or _HOLDING_OBJECT_START_RE.match(object_phrase) is None
            or _HOLDING_MULTI_COUNT_RE.match(object_phrase)
            or _HOLDING_OBJECT_FORBIDDEN_RE.search(object_phrase)
        ):
            return False, ""
        if component_count:
            return False, ""
        hand_raw = component.group("hand")
        hand = hand_raw.casefold() if hand_raw else None
        hand_noun = component.group("hand_noun").casefold()
        if hand is None:
            if hand_noun != "hands":
                return False, ""
            hand = "both"
        if (hand == "both") != (hand_noun == "hands"):
            return False, ""
        possessive = component.group("possessive")
        if hand in {"left", "right"} and possessive is None:
            return False, ""
        if possessive is not None and possessive.casefold() != expected_possessive:
            return False, ""
        position = component.end()
        component_count += 1
    if not component_count or components[position:].strip():
        return False, ""
    return True, f"({number})(H) {text}"


def _genericize_outgoing_holding_subject(holding_subject: str) -> str:
    """Retain hand occupancy without carrying the old object's identity."""

    is_valid, canonical = _holding_contract(holding_subject)
    if not is_valid or not canonical:
        return ""
    marked = re.fullmatch(r"\((?P<number>\d+)\)\(H\)\s+(?P<text>.+)", canonical)
    if marked is None:
        return ""
    semantic = _HOLDING_SENTENCE_RE.fullmatch(marked.group("text"))
    if semantic is None:
        return ""
    component = _HOLDING_COMPONENT_RE.fullmatch(semantic.group("components"))
    if component is None:
        return ""

    possessive = component.group("possessive")
    hand = component.group("hand")
    hand_noun = component.group("hand_noun")
    location = " ".join(part for part in (possessive, hand, hand_noun) if part)
    return (
        f"({marked.group('number')})(H) {semantic.group('actor')} "
        f"{semantic.group('verb')} one outgoing object in {location}."
    )


def _authoritative_subject_callback_value(accepted_subject):
    """Format reviewed Subject sentences for the aggregation callback when renderable actions are
    present."""
    if not accepted_subject:
        return None
    edits, tags = parse_edits(accepted_subject)
    return accepted_subject if _model_dynamic_sentences(edits, tags) else None


@dataclass(frozen=True)
class _SubjectReview:
    """Review result for raw Subject output containing `accepted` numbered sentences, committed
    `holding` text (`""` when empty-handed), `frozen` fallback status, and validation `notes`."""

    accepted: str
    holding: str
    frozen: bool = False
    notes: tuple[str, ...] = ()

    @property
    def diagnostic(self) -> str | None:
        if not self.notes:
            return None
        return "invalid holding-state contract: " + "; ".join(self.notes)


def _has_subject_control_text(text):
    plain = _strip_markdown(text)
    return bool(_SUBJECT_CONTROL_RE.search(text) or _SUBJECT_CONTROL_RE.search(plain))


_ITEM_PHRASE_STOP = (
    r"(?:to|from|with|in|into|on|onto|off|out|over|at|by|for|of|and|or|then|while|as|"
    r"toward|towards|aside|away|down|up|back|behind|beside|against|under|inside|across|"
    r"through|around|along|forward|forwards|backward|backwards|sideways|closer|together|"
    r"apart|again|overhead|until|so|before|after|once|twice|when|if)"
)
_HELD_ITEM_PHRASE = (
    r"(?P<item>it|them|(?:the|a|an|her|his|their|its|this|that|one)"
    rf"(?:\s+(?!{_ITEM_PHRASE_STOP}\b)[a-z'-]+){{1,4}})"
)
_BODY_PART_WORDS = frozenset(
    "hand hands arm arms finger fingers palm palms wrist wrists elbow elbows head chin hair "
    "gaze eyes eye shoulder shoulders leg legs knee knees foot feet body weight lip lips mouth "
    "face".split()
)
_NOT_A_HELD_ITEM = _BODY_PART_WORDS | frozenset(
    "nod wave smile wink thumb thumbs thumbs-up look glance shrug bow salute kiss grin "
    "laugh sigh hug breath step seat pose posture attention sip bite moment pause turn "
    "peek photo picture selfie time stance break stroll walk swing spin jump leap hop rest "
    "nap chance place position shot lead glimpse edge side corner sign heart gesture "
    "little bit lot touch few".split()
)


def _held_item_phrase_head(item):
    """The head noun of an item phrase, or ``None`` when it names no holdable item."""

    words = item.lower().split()
    while len(words) > 1 and words[-1].endswith("ly"):
        words.pop()
    head = words[-1]
    if head in _NOT_A_HELD_ITEM or (head.endswith("s") and head[:-1] in _NOT_A_HELD_ITEM):
        return None
    return head


_SURFACE = (
    r"(?:the|a|an|her|his|their)\s+(?:[a-z'-]+\s+){0,2}?(?:ground|floor|court|grass|table|desk|"
    r"counter|bench|sofa|couch|chair|bed|shelf|surface|leg|knee|lap)\b"
)
_HELD_ITEM_CHANGES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:puts?|putting|sets?|setting|lays?|laying|places?|placing)\s+(?:down|aside|away)\b",
        rf"\b(?:puts?|putting|sets?|setting|lays?|laying|places?|placing|leans?|leaning|"
        rf"props?|propping|tucks?|tucking|stows?|stowing|stash(?:es)?|stashing|pockets?|"
        rf"pocketing)\s+{_HELD_ITEM_PHRASE}\s+(?:down|aside|away|back|on|onto|in|into|inside|"
        r"beside|against|under|behind)\b",
        rf"\b(?:lowers?|lowering|rests?|resting)\s+{_HELD_ITEM_PHRASE}\s+(?:on|onto|against|to)\s+"
        + _SURFACE,
        rf"\bdrop(?:s|ped|ping)?\s+{_HELD_ITEM_PHRASE}",
        rf"\breleas(?:e|es|ed|ing)\s+{_HELD_ITEM_PHRASE}",
        r"\breleas(?:e|es|ed|ing)\s+(?:her|his|their|its)\s+(?:grip|hold)\b",
        r"\blet(?:s|ting)?\s+go\b",
        rf"\blet(?:s|ting)?\s+{_HELD_ITEM_PHRASE}\s+(?:fall|drop|slip|go)\b",
        rf"\b(?:she|he|they|it|character|then|and)\s+(?:[a-z]+ly\s+)?hands?\s+"
        rf"(?:over\b|{_HELD_ITEM_PHRASE}\s+(?:over|to)\b)",
        rf"\b(?:gives?|giving|gave|pass(?:es)?|passing|passed)\s+{_HELD_ITEM_PHRASE}\s+(?:to|over)\b",
        rf"\b(?:handing|handed)\s+(?:over\b|{_HELD_ITEM_PHRASE}\s+(?:over|to)\b)",
        rf"\b(?:throws?|throwing|threw|thrown|toss(?:es)?|tossing|tossed|flings?|flinging|flung|"
        rf"hurls?|hurling|lobs?|lobbing|launch(?:es|ed|ing)?|discards?|discarding)\s+"
        rf"{_HELD_ITEM_PHRASE}",
        rf"\b(?:returns?|returning|returned|hangs?|hanging|hung)\s+{_HELD_ITEM_PHRASE}\s+"
        r"(?:to|on|onto|over|from|in|into|back)\b",
        rf"\b(?:stores?|storing|stored|deposits?|depositing|deposited)\s+{_HELD_ITEM_PHRASE}",
        r"\b(?:leaves?|leaving|left)\s+(?:her|his|their|its)\s+(?:left\s+|right\s+|both\s+)?"
        r"(?:hand|hands|grip|grasp|fingers)\b",
        r"\b(?:falls?|falling|fell|slips?|slipping|slipped|drops?|dropping|dropped|tumbles?|"
        r"tumbling|tumbled)\s+(?:from|out\s+of)\s+(?:her|his|their|its)\s+"
        r"(?:left\s+|right\s+|both\s+)?(?:hand|hands|grip|grasp|fingers)\b",
        r"\b(?:both\s+)?hands\s+(?:are\s+|now\s+|left\s+)?(?:empty|bare)\b|\bempty[- ]handed\b",
        r"\bpick(?:s|ed|ing)?\s+up\b",
        rf"\bpick(?:s|ed|ing)?\s+{_HELD_ITEM_PHRASE}\s+(?:back\s+)?up\b",
        r"\b(?:takes?|taking|took|pulls?|pulling|pulled|brings?|bringing|brought|draws?|"
        r"drawing|drew)\s+out\b",
        rf"\b(?:takes?|taking|took|pulls?|pulling|pulled|brings?|bringing|brought|draws?|"
        rf"drawing|drew)\s+{_HELD_ITEM_PHRASE}\s+(?:out|from|off)\b",
        rf"\b(?:produc(?:es|e|ing|ed)|retriev(?:es|e|ing|ed)|fetch(?:es|ing|ed)?|"
        rf"grab(?:s|bed|bing)?|grasp(?:s|ed|ing)?|snatch(?:es|ing|ed)?|receiv(?:es|e|ing|ed)|"
        rf"accept(?:s|ing|ed)?|catch(?:es|ing)?|caught|remov(?:es|e|ing|ed)|"
        rf"tak(?:es|e|ing|en)|took)\s+{_HELD_ITEM_PHRASE}",
        r"\btak(?:es|e|ing)\s+(?:hold\s+of|off)\b",
        rf"\bput(?:s|ting)?\s+on\s+{_HELD_ITEM_PHRASE}",
        r"\b(?:switch(?:es|ed|ing)?|chang(?:es|ed|ing))\s+hands\b",
        rf"\b(?:swap(?:s|ped|ping)?|switch(?:es|ed|ing)?|exchang(?:es|e|ed|ing)|"
        rf"replac(?:es|e|ed|ing)|trad(?:es|e|ed|ing)|transfer(?:s|red|ring)?)\s+{_HELD_ITEM_PHRASE}",
        rf"\b(?:shifts?|shifting|moves?|moving)\s+{_HELD_ITEM_PHRASE}\s+(?:to|into)\s+"
        r"(?:her|his|their|the)\s+(?:other|left|right)\s+hand\b",
    )
)


def _changes_held_item(sentence):
    """Return whether a sentence contains known phrasing that changes hand occupancy."""

    for pattern in _HELD_ITEM_CHANGES:
        for match in pattern.finditer(sentence):
            item = match.groupdict().get("item")
            if item is None or _held_item_phrase_head(item) is not None:
                return True
    return False


_PROSE_HOLDING_RE = re.compile(
    r"\b(?:hold|holds|holding|held|hand|hands|grip|grips|gripping|carr(?:y|ies|ying)|item|prop)\b",
    re.IGNORECASE,
)
_HANDLESS_HOLDING_RE = re.compile(
    r"(?P<actor>he|she|it|they|the character)\s+"
    r"(?:(?:is|are)\s+(?:still\s+)?holding|(?:still\s+)?(?:holds|hold))\s+"
    r"(?P<object>[^.]+?)"
    r"(?:\s+(?:in|with)\s+(?:(?:her|his|its|their)\s+)?(?:own\s+)?hands?)?\s*\.?",
    re.IGNORECASE,
)
_HOLDING_LOCATION_WORD_RE = re.compile(
    r"\b(?:in|with|at|on|by|against|near|beside|behind|under|over|across|inside|onto|into|"
    r"from|to|toward|towards|close|front|left|right|both)\b",
    re.IGNORECASE,
)


def _held_noun_pattern(object_phrase):
    words = re.findall(r"[a-z]+", object_phrase.lower())
    if not words or words[-1] in _BODY_PART_WORDS:
        return None
    head = words[-1]
    forms = {head}
    if head.endswith("ies"):
        forms.add(head[:-3] + "y")
    elif head.endswith("es"):
        forms.update((head[:-1], head[:-2]))
    elif head.endswith("s") and not head.endswith("ss"):
        forms.add(head[:-1])
    alternatives = "|".join(sorted((re.escape(form) for form in forms), key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})(?:e?s)?\b", re.IGNORECASE)


@dataclass(frozen=True)
class _HeldItem:
    """Represent an item held before the turn, where empty ``hands`` omits the side and ``equipment``
    marks a non-replaceable filming grip."""

    noun: re.Pattern[str]
    hands: frozenset[str]
    equipment: bool = False


_BOTH_HANDS = frozenset({"left", "right"})
_HOLD_OBJECT_RE = re.compile(
    r"\b(?:holds?|holding|grips?|gripping|carr(?:y|ies|ying)|clutch(?:es|ing)?|"
    rf"cradl(?:es|e|ing))\s+{_HELD_ITEM_PHRASE}"
    rf"(?:\s+of\s+(?P<contents>[a-z'-]+(?:\s+(?!{_ITEM_PHRASE_STOP}\b)[a-z'-]+){{0,3}}))?",
    re.IGNORECASE,
)


_DESCRIPTION_HEAD_END_RE = re.compile(
    r"\b(?:with|featuring|features?|that|which|in|on|wrapped|filled|resting|made|having|"
    r"has|have|is|are|showing|covered)\b",
    re.IGNORECASE,
)


def _reference_item_phrases(description):
    """The words a held reference object is named by: its head noun and holdable nouns."""

    from .state.scene_items import HOLDABLE_NOUNS

    first = re.split(r"[.;:]", str(description or "").strip(), maxsplit=1)[0]
    head = _DESCRIPTION_HEAD_END_RE.split(first, maxsplit=1)[0]
    words = re.findall(r"[a-z][a-z'-]*", head.lower())
    phrases = [words[-1]] if words else []
    phrases.extend(
        word
        for word in re.findall(r"[a-z]+", first.lower())
        if word in HOLDABLE_NOUNS or (word.endswith("s") and word[:-1] in HOLDABLE_NOUNS)
    )
    return phrases


def _held_items(committed_holding, current_subject="", references=()):
    """Return items held before the turn from committed ``(H)`` state, current-frame holds, and active
    object references as ``(description, hands)``."""

    sources = []
    marked = re.fullmatch(r"\(\d+\)\(H\)\s+(?P<text>.+)", committed_holding or "")
    semantic = _HOLDING_SENTENCE_RE.fullmatch(marked.group("text")) if marked else None
    component = _HOLDING_COMPONENT_RE.fullmatch(semantic.group("components")) if semantic else None
    if component is not None:
        side = (component.group("hand") or "").casefold()
        if side in ("left", "right"):
            hands = frozenset({side})
        elif side == "both" or component.group("hand_noun").casefold() == "hands":
            hands = _BOTH_HANDS
        else:
            hands = frozenset()
        sources.append((component.group("object"), hands, False))
    frame = {"Subject": current_subject or ""}
    camera = r2v_camera_holding_state(frame)
    sentences = [(prop.sentence, prop.hands, False) for prop in r2v_native_held_props(frame)]
    if camera.subject:
        sentences.append((camera.subject, camera.hands or _BOTH_HANDS, True))
    for sentence, hands, equipment in sentences:
        for found in _HOLD_OBJECT_RE.finditer(sentence):
            sources.extend(
                (phrase, hands, equipment)
                for phrase in (found.group("item"), found.group("contents"))
                if phrase
            )
    for description, hands in references:
        sources.extend((phrase, hands, False) for phrase in _reference_item_phrases(description))
    items = []
    for phrase, hands, equipment in sources:
        phrase = re.sub(
            r"\s+(?:containing|contained|filled|filling|holding|featuring|showing|"
            r"covered|covering|made)\b.*$",
            "",
            phrase,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        noun = _held_noun_pattern(phrase)
        if (
            noun is not None
            and phrase.lower() not in ("it", "them")
            and _held_item_phrase_head(phrase)
        ):
            items.append(_HeldItem(noun, frozenset(hands), equipment))
    return tuple(items)


def _held_reference(text, held):
    """The held items a text names: by head noun, or all of them for "it"/"them"."""

    named = [item for item in held if item.noun.search(text)]
    if not named and held and re.search(r"\b(?:it|them)\b", text, re.IGNORECASE):
        return list(held)
    return named


_ACQUIRE_RE = re.compile(
    r"\b(?:lifts?|lifting|lifted|scoops?|scooping|scooped|gets?|getting|got|collects?|"
    r"collecting|collected|grips?|gripping|gripped|grabs?|grabbing|grabbed|grasps?|grasping|"
    r"grasped|snatch(?:es|ing|ed)?|holds?\s+up|holding\s+up|held\s+up|"
    r"reach(?:es|ing|ed)?\s+(?:out\s+)?for|picks?|picking|picked|takes?|taking|took|"
    r"catch(?:es|ing)?|caught|receiv(?:es|e|ing|ed)|accept(?:s|ing|ed)?|"
    r"fetch(?:es|ing|ed)?|retriev(?:es|e|ing|ed)|produc(?:es|e|ing|ed))\s+"
    rf"(?:up\s+|out\s+)?{_HELD_ITEM_PHRASE}",
    re.IGNORECASE,
)


def _acquires_item(text, held):
    """Whether the text takes hold of an item the hands do not already hold."""

    for match in _ACQUIRE_RE.finditer(text):
        item = match.group("item")
        if _held_item_phrase_head(item) is None:
            continue
        if item.lower() in ("it", "them"):
            if not held:
                return True
        elif not any(entry.noun.search(item) for entry in held):
            return True
    return False


_ITEM_PLACE_RE = re.compile(
    r"\b(?:at|on|onto|by|beside|near|into|from|off|against|under|behind)\s+"
    r"(?:the|a|an|her|his|their|its|this|that|it|them)\b|\b(?:aside|away|behind)\b|"
    rf"\bto\s+{_SURFACE}",
    re.IGNORECASE,
)
_ITEM_STAYS_HELD_RE = re.compile(
    r"\b(?:at|into|toward|towards)\s+(?:the\s+)?(?:camera|lens|viewer|audience)\b|"
    r"\bat\s+the\s+same\s+time\b|"
    r"\b(?:at|on|onto|against|from)\s+(?:her|his|their|its)\s+(?:(?:left|right|own)\s+)?"
    r"(?:hips?|waist|chest|shoulders?|sides?|torso|heart|stomach|belly|cheeks?|chin|face|"
    r"head|hair|neck|ears?|forehead|temples?|lips|mouth|arms?|elbows?)\b|"
    r"\b(?:at|on|onto|against)\s+(?:her|his|their|its)\s+(?:(?:left|right|own)\s+)?"
    r"(?:wrists?|palms?|fingers?)\b",
    re.IGNORECASE,
)
_HAND_MENTION_RE = re.compile(
    r"\b(?:(?P<side>left|right|both|one|other|free|empty)\s+)?(?P<noun>hands?)\b",
    re.IGNORECASE,
)
_HAND_CLAUSE_SPLIT_RE = re.compile(
    r"\s*;\s*|\s+(?:and|then|while|whereas|as|but)\s+", re.IGNORECASE
)


def _in_another_hand(item, side, plural):
    if side in ("other", "free", "empty"):
        return True
    if not item.hands:
        return side == "both" or (plural and not side)
    if side in ("left", "right"):
        return side not in item.hands
    if side == "both" or (plural and not side):
        return item.hands != _BOTH_HANDS
    return side == "one" and item.hands == _BOTH_HANDS


def _names_another_hand(clause, items):
    """Whether a clause puts the held items it names in a hand that does not hold them."""

    for match in _HAND_MENTION_RE.finditer(clause):
        side = (match.group("side") or "").casefold()
        plural = match.group("noun").casefold() == "hands"
        if items and all(_in_another_hand(item, side, plural) for item in items):
            return True
    return False


def _changes_hands(text, held):
    """Return whether a sentence alters ``held`` items when ``(H)`` is untrusted or repaired, failing
    closed on named items, locations, hand transfers, or prop removal."""

    plain = " ".join(_strip_markdown(text or "").split())
    if not plain:
        return False
    if _changes_held_item(plain) or _acquires_item(plain, held):
        return True
    if not _held_reference(plain, held):
        return False
    from .runtime.session_reducer import _PROP_LEAVES_RE

    if _PROP_LEAVES_RE.search(plain) or _ITEM_PLACE_RE.search(_ITEM_STAYS_HELD_RE.sub(" ", plain)):
        return True
    for clause in _HAND_CLAUSE_SPLIT_RE.split(plain):
        named = _held_reference(clause, held)
        if named and _names_another_hand(clause, named):
            return True
    return False


_RETURN_RE = re.compile(
    r"\b(?:picks?|picking|picked|takes?|taking|took|lifts?|lifting|lifted|grabs?|"
    r"grabbing|grabbed)\b[^.!?]{0,40}\b(?:back(?:\s+up)?|again)\b",
    re.IGNORECASE,
)
_RETURN_CLAUSE_SPLIT_RE = re.compile(
    r"\s*[,;]\s*(?:and\s+then\s+|and\s+|then\s+)?|"
    r"\s+(?:and\s+then|and|then|before|after|while)\s+",
    re.IGNORECASE,
)


def _returns_held_item(text, held):
    """Return whether a sentence sets down a held item and picks the same item back up into the same or
    unnamed hand."""

    plain = " ".join(_strip_markdown(text or "").split())
    returned = False
    for clause in _RETURN_CLAUSE_SPLIT_RE.split(plain):
        named = _held_reference(clause, held)
        is_return = bool(named and _RETURN_RE.search(clause))
        if not (is_return or _changes_hands(clause, held)):
            continue
        if (
            returned
            or not named
            or _acquires_item(clause, held)
            or _names_another_hand(clause, named)
        ):
            return False
        returned = is_return
    return returned


def _moves_held_item(text, held):
    """The one test for the frozen drop, the hand repair and the Performance guard."""

    return _changes_hands(text, held) and not _returns_held_item(text, held)


_OBJECT_REQUEST_RE = re.compile(
    r"\bpick(?:s|ed|ing)?(?:\s+\w+){0,3}\s+up\b|\bgrab(?:s|bed|bing)?\b|\bhold(?:s|ing)?\s+(?:a|an|the|this|that)\b|\btake(?:s|ing)?\s+(?:a|an|the|this|that)\b|\bgive\b|\bhand\s+me\b",
    re.IGNORECASE,
)
_SETDOWN_REQUEST_RE = re.compile(
    r"\bput(?:s|ting)?\s+down\b|\bset(?:s|ting)?\s+(?:it|them|the \w+)\s+down\b|\bplace(?:s|d)?\s+(?:it|them)\s+(?:down|on)\b",
    re.IGNORECASE,
)
_SETDOWN_CLAUSE = re.compile(
    r"(?:^|(?<=\.\s))"
    r"[A-Za-z][^.]*?\b(?:lowers?|puts?|places?|sets?)\b"
    r"[^.]*?\b(?:down|onto|against|on the \w+)\b"
    r"[^.]*?,\s*(?:then\s+)?",
    re.IGNORECASE,
)
_PICKUP_CLAUSE = re.compile(
    r",\s*then\s+(?:picks?|grasp\w*|takes?)\b[^.]*?\b(?:back up|again)\b[^.]*",
    re.IGNORECASE,
)
_RELAXED_OTHER_ARM = re.compile(
    r"\b[Tt]he (?P<side>left|right) arm hangs relaxed at the side"
    r"(?:, and only the (?P<raised>left|right) hand is raised)?"
)


def _holding_object_phrase(holding: str) -> str:
    marked = re.fullmatch(r"\(\d+\)\(H\)\s+(?P<text>.+)", holding or "")
    if marked is None:
        return ""
    body = marked.group("text")
    semantic = _HOLDING_SENTENCE_RE.fullmatch(body)
    component = _HOLDING_COMPONENT_RE.fullmatch(semantic.group("components")) if semantic else None
    placed = _HOLDING_OBJECT_ANY_RE.fullmatch(body)
    phrase = component.group("object") if component else placed.group("object") if placed else ""
    return phrase or ""


def _speech_keeps_hold(holding, held, user_speech: str) -> bool:
    """A new prop needs the user to ask for it. A grip the frame already has does not."""

    phrase = _holding_object_phrase(holding)
    if phrase and any(item.noun.search(phrase) for item in held if not item.equipment):
        return True
    return bool(_OBJECT_REQUEST_RE.search(str(user_speech or "")))


def _hold_is_admitted(holding, actions, held, *, user_speech, reference_owns_holding) -> bool:
    if reference_owns_holding or not holding:
        return True
    if not _names_known_item(holding, actions, held):
        return False
    if user_speech is None:
        return True
    phrase = _holding_object_phrase(holding)
    noun = _held_noun_pattern(phrase) if phrase else None
    if noun is not None and noun.search(actions or ""):
        return True
    return _speech_keeps_hold(holding, held, user_speech)


def ground_held_item_appearance(item: str, sources: str, holding_subject: str) -> str:
    """Preserve a detailed baseline first-frame object description over a newly generated item-stage
    description unless the baseline is just a bare noun."""

    text = " ".join(str(item or "").split())
    if not text or text.casefold() in {"none", "(none)"}:
        return text
    phrase = _holding_object_phrase(holding_subject)
    noun = _held_noun_pattern(phrase) if phrase else None
    if noun is None:
        return text
    candidates = []
    for sentence in re.split(r"(?<=[.!?])\s+|(?<=[。！？])", str(sources or "")):
        for found in re.finditer(r"\b(?:a|an|the)\s+[^.;]{0,180}", sentence, re.IGNORECASE):
            clause = found.group(0).strip(" ,")
            if noun.search(clause):
                candidates.append(clause)
    if not candidates:
        return text
    grounded = max(candidates, key=lambda clause: len(clause.split()))
    grounded = re.sub(
        r"\s+\b(?:upright|overhead|still|motionless|steady)\b.*$",
        "",
        grounded,
        count=1,
        flags=re.IGNORECASE,
    ).strip(" ,")
    if len(grounded.split()) <= 2:
        return text
    if grounded[0].islower():
        grounded = grounded[0].upper() + grounded[1:]
    if not grounded.endswith("."):
        grounded += "."
    return grounded


def without_unrequested_setdown(text: str, user_speech: str) -> str:
    """Drop a put-down and pick-up wrapped around a gesture the user did not request."""

    if not text or _SETDOWN_REQUEST_RE.search(str(user_speech or "")):
        return text
    if _SETDOWN_CLAUSE.search(text) is None or _PICKUP_CLAUSE.search(text) is None:
        return text
    cleaned = _SETDOWN_CLAUSE.sub("", text, count=1)
    cleaned = _PICKUP_CLAUSE.sub("", cleaned, count=1)
    return " ".join(cleaned.split())


def _gesture_keeps_occupied_hand(performance: str, held) -> str:
    """A one-hand template must not drop the other hand when that hand already holds something."""

    occupied = set()
    for item in held:
        if not item.equipment:
            occupied |= set(item.hands)
    if not occupied or not performance:
        return performance

    def replace(match):
        side = match.group("side").lower()
        if side not in occupied:
            return match.group(0)
        return f"The {side} hand keeps holding what it already holds"

    return _RELAXED_OTHER_ARM.sub(replace, performance)


def _names_known_item(holding, text, held):
    """Return whether a valid ``(H)`` names an already held or turn-mentioned item, or if hands are
    empty or holding only filming equipment."""

    if all(item.equipment for item in held):
        return True
    phrase = _holding_object_phrase(holding)
    noun = _held_noun_pattern(phrase) if phrase else None
    if noun is None:
        return True
    return any(item.noun.search(phrase) for item in held) or bool(noun.search(text or ""))


def _numbered_action_text(raw):
    """Every numbered sentence of a Subject output except its (H), as plain text."""

    edits, tags = parse_edits(raw)
    return " ".join(text for key, text in edits.items() if tags.get(key) != "H")


def _repair_holding_hand(text, committed_holding):
    """Return the committed ``(H)`` if a handless ``(H)`` names the same item without a location, or
    ``None`` if untrusted."""

    match = _HANDLESS_HOLDING_RE.fullmatch(_strip_markdown(text).strip())
    marked = re.fullmatch(r"\(\d+\)\(H\)\s+(?P<text>.+)", committed_holding or "")
    if match is None or marked is None:
        return None
    object_phrase = match.group("object").strip()
    if (
        _HOLDING_OBJECT_START_RE.match(object_phrase) is None
        or _HOLDING_MULTI_COUNT_RE.match(object_phrase)
        or _HOLDING_OBJECT_FORBIDDEN_RE.search(object_phrase)
        or _HOLDING_LOCATION_WORD_RE.search(object_phrase)
    ):
        return None
    noun = _held_noun_pattern(object_phrase)
    semantic = _HOLDING_SENTENCE_RE.fullmatch(marked.group("text"))
    component = _HOLDING_COMPONENT_RE.fullmatch(semantic.group("components")) if semantic else None
    if noun is None or component is None or not noun.search(component.group("object")):
        return None
    return committed_holding


def _final_holding_text(holding, used_numbers):
    """Place a committed (H) after every kept sentence, renumbered only if needed."""

    marked = re.fullmatch(r"\((?P<number>\d+)\)\(H\)\s+(?P<text>.+)", holding)
    number = int(marked.group("number"))
    if any(int(used) >= number for used in used_numbers):
        number = max(int(used) for used in used_numbers) + 1
    return f"({number})(H) {marked.group('text')}"


def _review_subject_contract(
    subject_raw,
    *,
    committed_holding="",
    held=None,
    reference_owns_holding=False,
    user_speech=None,
):
    """Filter malformed Subject output to safe sentences, repairing handless ``(H)`` matches to
    committed ``(H)`` and dropping held-item movements when holding state is untrusted."""

    raw = _strip_fences(subject_raw or "")
    held = _held_items(committed_holding) if held is None else held
    is_valid, canonical = _holding_contract(raw)
    admitted_actions = _numbered_action_text(raw)
    if is_valid and (
        not canonical
        or _hold_is_admitted(
            canonical,
            admitted_actions,
            held,
            user_speech=user_speech,
            reference_owns_holding=reference_owns_holding,
        )
    ):
        return _SubjectReview(raw, canonical)
    notes = []
    trusted = True
    matches = list(re.finditer(r"\((\d+)\)", raw))
    prefix = raw[: matches[0].start()] if matches else raw
    if prefix.strip():
        if (
            not matches
            or _ANY_H_TAG_RE.search(prefix)
            or _has_subject_control_text(prefix)
            or _PROSE_HOLDING_RE.search(prefix)
        ):
            trusted = False
            notes.append("dropped unnumbered text that may state the holding")
        else:
            notes.append("ignored unnumbered text")
    kept = []
    holdings = []
    for index, match in enumerate(matches):
        number = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        body = raw[match.end() : end].strip()
        tag = re.match(r"\(([SDMH])\)\s*", body)
        kind = tag.group(1) if tag else None
        text = body[tag.end() :] if tag else body
        control = _SUBJECT_CONTROL_RE.search(text)
        stray = _ANY_H_TAG_RE.search(text)
        if control is None and _has_subject_control_text(text):
            trusted = False
            notes.append(f"dropped ({number}) with control text")
            continue
        if kind == "H" and control is None and stray is None:
            holdings.append((index, number, text.strip()))
            continue
        cuts = [found.start() for found in (control, stray) if found is not None]
        if cuts:
            trusted = False
            notes.append(
                f"dropped control text in ({number})"
                if control is not None
                else f"dropped a malformed holding tag in ({number})"
            )
            text = text[: min(cuts)]
            if kind in (None, "H"):
                continue
        text = text.strip()
        if not text:
            continue
        marker = f"({number})({kind})" if kind else f"({number})"
        kept.append((number, f"{marker} {text}", _strip_markdown(text)))
    holding = ""
    own_holding = False
    if len(holdings) > 1:
        trusted = False
        notes.append(f"dropped {len(holdings)} holding sentences")
    elif holdings:
        index, number, text = holdings[0]
        is_valid, holding = _holding_contract(f"({number})(H) {text}")
        own_holding = is_valid
        actions = " ".join(plain for _number, _marked, plain in kept)
        if index != len(matches) - 1:
            trusted = False
            notes.append(f"dropped ({number})(H) before a later sentence")
        elif is_valid and not _hold_is_admitted(
            holding,
            actions,
            held,
            user_speech=user_speech,
            reference_owns_holding=reference_owns_holding,
        ):
            trusted = False
            notes.append(f"dropped ({number})(H) naming an item nothing holds or acquires")
        elif not is_valid:
            holding = _repair_holding_hand(text, committed_holding)
            moved = any(_moves_held_item(plain, held) for _number, _marked, plain in kept)
            if holding and not moved:
                notes.append(f"repaired ({number})(H) to the committed holding")
            else:
                trusted = False
                notes.append(f"dropped ({number})(H) without a trusted item and hand")
    if not trusted:
        holding = committed_holding or ""
        own_holding = False
        for entry in list(kept):
            number, _marked, plain = entry
            if _moves_held_item(plain, held):
                kept.remove(entry)
                notes.append(f"dropped ({number}) that changes a held item")
    accepted = " ".join(marked for _number, marked, _plain in kept)
    if holding:
        placed = (
            holding
            if own_holding
            else _final_holding_text(holding, [number for number, _marked, _plain in kept])
        )
        accepted = f"{accepted} {placed}".strip()
    if not _holding_contract(accepted)[0]:
        return _SubjectReview(
            "", committed_holding or "", True, (*notes, "dropped the remaining output")
        )
    return _SubjectReview(accepted, holding, not trusted, tuple(notes))


def _append_feedback_holding(segments, baseline_segments, baseline_kinds, holding_subject):
    """Add a committed holding sentence to a degraded Subject safely."""
    hand_num = _hand_num(baseline_segments, baseline_kinds)
    new = {
        number: text
        for number, text in segments.items()
        if not (
            text == baseline_segments.get(number)
            and (baseline_kinds.get(number) == "H" or number == hand_num)
        )
    }
    if not holding_subject:
        return new
    holding_segments, holding_kinds = parse_marked(holding_subject)
    held = [
        (number, text)
        for number, text in holding_segments.items()
        if holding_kinds.get(number) == "H"
    ]
    if not held:
        return new
    requested_number, text = held[-1]
    if text in new.values():
        return new
    number = max(max(new, default=0) + 1, requested_number)
    new[number] = text
    return new


def _without_baseline_holding(segments, baseline_segments, baseline_kinds):
    """Remove untouched baseline ``(H)`` sentences from the Subject when the accepted canonical holding
    state is empty."""
    return {
        number: text
        for number, text in segments.items()
        if not (baseline_kinds.get(number) == "H" and text == baseline_segments.get(number))
    }


def _without_hold_sentences(text):
    """Remove baseline hold sentences from a first-frame pose source when the accepted canonical
    holding state is empty."""
    segments, kinds = parse_marked(text)
    if kinds:
        return rebuild_marked(
            {
                number: value
                for number, value in segments.items()
                if kinds.get(number) != "H"
            },
            kinds,
        )
    from .state.baseline_posture import current_static_holding

    holds = current_static_holding(text)
    if not holds:
        return text
    kept = [
        sentence
        for sentence in re.split(r"(?<=[.!?])(?=\s|$)|(?<=[。！？])", str(text))
        if sentence.strip() and sentence.strip() not in holds
    ]
    return " ".join(kept).strip()


def _static_only(segments, kinds):
    """Keep only static ``(S)`` sentences as a fallback when the model produces no dynamic sentences,
    returning the input unchanged if no ``(S)`` exists."""
    static = {number: text for number, text in segments.items() if (kinds or {}).get(number) == "S"}
    return dict(static) if static else dict(segments)


_LEGACY_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+")
_LEGACY_EXPRESSION_RE = re.compile(r"\bexpress(?:ion|ions|es|ive)\b", re.IGNORECASE)


def _split_unmarked_subject(subject):
    """Split an unnumbered Subject paragraph into static identity segments and individual dynamic
    segments anchored at the expression sentence."""
    sentences = [s.strip() for s in _LEGACY_SENTENCE_BOUNDARY.split(subject) if s.strip()]
    if len(sentences) < 2:
        return {1: subject}, {1: "S"}
    expression_index = next(
        (
            index
            for index, sentence in enumerate(sentences)
            if _LEGACY_EXPRESSION_RE.search(sentence)
        ),
        None,
    )
    if expression_index is None or expression_index == 0:
        if len(sentences) >= 6:
            dynamic = 3
        elif len(sentences) >= 4:
            dynamic = 2
        else:
            dynamic = 1
        return (
            {1: " ".join(sentences[:-dynamic]), 2: " ".join(sentences[-dynamic:])},
            {1: "S", 2: "D"},
        )
    segments = {}
    kinds = {}
    if expression_index:
        segments[1] = " ".join(sentences[:expression_index])
        kinds[1] = "S"
    for offset, sentence in enumerate(sentences[expression_index:], start=len(segments) + 1):
        segments[offset] = sentence
        kinds[offset] = "D"
    return segments, kinds


def _current_expression_sentence(text):
    """Recognize a current expression without treating eye color as facial state."""

    from .state.expression import _is_facial_state_sentence
    from .caption.vidu_prompt import _NEUTRAL_EXPRESSION_TERMS, _NON_NEUTRAL_EXPRESSION_TERMS

    if _is_facial_state_sentence(text):
        return True
    return bool(
        re.match(
            r"^(?:she|he|they|the character|the subject)\s+(?:looks?|appears?|seems?|is|are)\b",
            text,
            re.I,
        )
        and (_NEUTRAL_EXPRESSION_TERMS.search(text) or _NON_NEUTRAL_EXPRESSION_TERMS.search(text))
    )


def _expression_num(segments, kinds, *, single_dynamic_fallback=True):
    """Return the sentence number of the baseline expression dynamic sentence, matching
    ``expression``/``expresses`` or a sole dynamic sentence, while ignoring static ``(S)``
    sentences."""
    dynamic = [n for n in sorted(segments) if (kinds or {}).get(n) in ("D", None)]
    for number in dynamic:
        text = segments[number].lower()
        if (
            "expression" in text
            or "expresses" in text
            or (not single_dynamic_fallback and _current_expression_sentence(text))
        ):
            return number
    return dynamic[0] if single_dynamic_fallback and len(dynamic) == 1 else None


def _hand_num(segments, kinds):
    """Locate the baseline sentence numbers that describe hands or arms."""
    dynamic = [n for n in sorted(segments) if (kinds or {}).get(n) in ("D", None)]
    for number in dynamic:
        if "hand" in segments[number].lower():
            return number
    return None


_SLOT_FAMILY_PATTERNS = {
    "hand": re.compile(r"\b(?:hands?|arms?|wrists?|fingers?|palms?|elbows?)\b", re.IGNORECASE),
    "head": re.compile(
        r"\b(?:heads?|gaze|nods?|tilting|tilts?|turns? (?:her|his|their) head|shakes? "
        r"(?:her|his|their) head)\b",
        re.IGNORECASE,
    ),
    "posture": re.compile(
        r"\b(?:stands?|sits?|sitting|seated|legs?|feet|foot|weight|posture|leans?|"
        r"leaning|kneels?|crouches?|walks?|steps?|strides?|spins?|turn around)\b",
        re.IGNORECASE,
    ),
    "facing": re.compile(r"\bfac(?:es|ing) (?:the|toward the) camera\b", re.IGNORECASE),
    "empty_hands": re.compile(
        r"\b(?:hold|holds|holding) no object\b|\bhands?\s+(?:are|remain)\s+empty\b",
        re.IGNORECASE,
    ),
}
_ACTION_RETIRES = {
    "hand": re.compile(
        r"\b(?:raise|raises|raised|lift|lifts|reaches|reaching|waves?|waving|grabs?|"
        r"grasps?|points?|pointing|touches?|tucking|tucks|scratching|scratches)\b",
        re.IGNORECASE,
    ),
    "head": re.compile(
        r"\b(?:nods?|nodding|tilts?|tilting|shakes? (?:her|his|their) head|"
        r"turns? (?:her|his|their) head|looks? (?:up|down|away|aside))\b",
        re.IGNORECASE,
    ),
    "posture": re.compile(
        r"\b(?:stands? up|sits? (?:down|back)|leaps?|leaning (?:in|forward|back)|"
        r"crosses? (?:her|his|their) legs|shifts? (?:her|his|their) weight|"
        r"steps?|walks?|kneels?|crouches?|spins?|turns? around)\b",
        re.IGNORECASE,
    ),
}
_BIMANUAL_GESTURE = re.compile(
    r"^(?P<actor>she|he|they|the character|the subject)\s+(?:gently\s+|softly\s+)?"
    r"(?:clap(?:s|ping|ped)?\s+(?:(?P<clap_owner>her|his|their)\s+|(?:both|two)\s+)?"
    r"hands\b|"
    r"(?:makes?|forms?)\s+(?:a\s+)?heart(?: shape)?\s+(?:with|using)\s+"
    r"(?:(?P<form_owner>her|his|their)\s+)?(?:both|two)\s+hands\b|"
    r"brings?\s+(?:both|two|(?P<hand_owner>her|his|their))\s+hands\s+together"
    r"(?:\s+in front of\s+(?P<chest_owner>her|his|their)\s+(?:chest|torso))?\s+"
    r"(?:to form|and forms?)\s+a\s+heart(?: shape)?"
    r"(?:\s+with\s+(?P<finger_owner>her|his|their)\s+(?:fingers|hands))?"
    r"(?=\s*(?:[.!?]|$)))",
    re.I,
)
_HAND_POSE_GESTURE = re.compile(
    r"(?P<actor>she|he|they|the character|the subject)\s+"
    r"(?:gently\s+|slowly\s+)?(?:"
    r"brings?\s+(?:both|two|her|his|their)\s+hands\s+together\s+"
    r"in front of\s+(?:her|his|their)\s+chest\s+in a prayer(?:-like)?\s+gesture|"
    r"opens?\s+(?:both|two|her|his|their)\s+arms\s+wide\s+"
    r"to\s+(?:her|his|their)\s+sides|"
    r"crosses?\s+(?:both|two|her|his|their)\s+arms\s+"
    r"(?:in front of|across)\s+(?:her|his|their)\s+chest|"
    r"moves?\s+(?:her|his|their)\s+(?P<side>left|right)\s+hand\s+"
    r"from\s+(?:her|his|their)\s+side\s+to\s+rest\s+(?:gently\s+)?"
    r"on\s+(?:her|his|their)\s+chest)\s*[.!]?",
    re.I,
)
_SIDED_HAND_POSE = re.compile(
    r"^(?:(?:her|his|their|the)\s+)?(?P<side>left|right)\s+(?:hand|arm)\b", re.I
)
_DIRECT_HAND_ACTION_SCOPE = re.compile(
    r"^(?:she|he|they|the character|the subject)\s+(?:gently\s+|slowly\s+)?"
    r"(?:raises?|lifts?|waves?|reaches?|points?|touches?|tucks?|scratches?)\s+"
    r"(?:(?:with|using)\s+)?(?:"
    r"(?:her|his|their)\s+(?P<side>left|right)\s+(?:hand|arm)|"
    r"(?P<both>(?:(?:her|his|their)\s+)?(?:both|two)\s+(?:hands|arms)|"
    r"(?:her|his|their)\s+(?:hands|arms)))\b",
    re.I,
)
_FREE_HAND_POSE = re.compile(
    r"(?:(?:her|his|their|both|the)\s+)?(?:(?:left|right|both)\s+)?(?:hands?|arms?)\s+"
    r"(?:rests?|hangs?|remains?|stays?|is|are)\s+"
    r"(?:(?:straight|relaxed|loosely|naturally|gently)\s+)*(?:at|by|beside)\s+"
    r"(?:(?:her|his|their|the)\s+)?(?:sides?|body)",
    re.I,
)
_FORWARD_EYE_GAZE = re.compile(
    r"^(?P<owner>her|his|their|its)\s+eyes\s+(?:look|are looking)\s+"
    r"(?:(?:straight|directly)\s+)?(?:ahead|forward)\.?$",
    re.I,
)
_PURE_GAZE_TARGET = (
    r"(?:(?:the|her|his|their|its)\s+)?"
    r"(?:(?:blue|red|white|black|green|yellow|ceramic|glass|small|large|speckled)\s+){0,3}"
    r"(?:mug|cup|camera(?:\s+lens)?|lens)"
)
_CURRENT_DIRECTIONAL_EYE_GAZE = re.compile(
    r"^(?:her|his|their|its)\s+(?:gaze|eyes)\s+"
    r"(?:(?:is|are|remains?|stays?)\s+)?(?:directed|fixed|focused|looking)\s+"
    r"(?:(?:down(?:ward)?|up(?:ward)?|left|right|ahead|forward)"
    rf"(?:\s+(?:at|on|towards?|into)\s+{_PURE_GAZE_TARGET})?|"
    rf"(?:at|on|towards?|into)\s+{_PURE_GAZE_TARGET})[.!?]?$",
    re.I,
)
_NODDING_EXPRESSION = re.compile(
    r"^(?P<expression>(?P<owner>her|his|their)\s+expression\b.+?)"
    r"\s+(?:as|while|and)\s+(?P<actor>she|he|they)\s+"
    r"(?:nods?|(?:is|are)\s+nodding)"
    r"(?:\s+(?:gently|slightly|repeatedly|once|twice|slowly))*[.!?]?$",
    re.I,
)
_SELF_HEAD_TURN = re.compile(
    r"^(?P<actor>she|he|they|it|the character|the subject)\s+"
    r"(?:(?:gently|slowly|smoothly|naturally)\s+)*"
    r"(?P<verb>shakes?|turns?)\s+(?P<owner>her|his|their|its)\s+head\b(?P<tail>.*)$",
    re.I,
)


_SUPPORTED_STRAP_GRIP = re.compile(
    r"(?P<owner>her|his|their)\s+(?:left|right)\s+hand\s+(?:grips?|holds?)\s+"
    r"(?P=owner)\s+(?P<object>bag|purse|satchel|backpack)(?:'s)?\s+strap"
    r"(?:\s+near\s+(?:her|his|their)\s+(?:chest|waist))?",
    re.I,
)


def _known_stop_hold_owner(segments, kinds):
    from .caption.vidu_prompt import (
        _FEMININE_SUBJECT_TERMS,
        _MASCULINE_SUBJECT_TERMS,
        _subject_pronouns,
    )

    identity = " ".join(text for number, text in segments.items() if kinds.get(number) == "S")
    if bool(_FEMININE_SUBJECT_TERMS.search(identity)) == bool(
        _MASCULINE_SUBJECT_TERMS.search(identity)
    ):
        return None
    actor, owner = _subject_pronouns(identity)
    return owner if actor in {"She", "He"} else None


def _retires_forward_eye_gaze(action, gaze):
    """Return whether a self head turn retires a standalone forward-eye gaze clause, excluding nods,
    tilts, explicit gaze, mixed clauses, and other actors."""
    forward = _FORWARD_EYE_GAZE.fullmatch(gaze.strip())
    turn = _SELF_HEAD_TURN.fullmatch(action.strip())
    if forward is None or turn is None:
        return False
    if re.search(r"\b(?:not|never|without|stops?|stopping|eyes|gaze)\b", turn["tail"], re.I):
        return False
    owner = forward["owner"].lower()
    actor_owner = {"she": "her", "he": "his", "they": "their", "it": "its"}.get(
        turn["actor"].lower(), turn["owner"].lower()
    )
    if owner != actor_owner or owner != turn["owner"].lower():
        return False
    return turn["verb"].lower().startswith("shake") or bool(
        re.match(
            r"\s+(?:(?:to|toward)\s+(?:(?:the|her|his|their|its)\s+)?)?"
            r"(?:left|right|away|aside)\b",
            turn["tail"],
            re.I,
        )
    )


def _is_bimanual_gesture(text):
    match = _BIMANUAL_GESTURE.search(text)
    if match is None or re.search(r"\b(?:not|never|without|stops?|stopping)\b", text, re.I):
        return False
    owners = {
        match.group(name).lower()
        for name in ("clap_owner", "form_owner", "hand_owner", "chest_owner", "finger_owner")
        if match.group(name)
    }
    actor_owner = {"she": "her", "he": "his", "they": "their"}.get(match.group("actor").lower())
    return len(owners) <= 1 and (actor_owner is None or not owners or owners == {actor_owner})


def _releasable_bimanual_slot(text, static_subject):
    """Return whether a bimanual slot describes only free arms or a shoulder-supported strap that a new
    gesture may replace."""
    clauses = re.split(r",\s*(?:and\s+)?|\s+and\s+", text.strip(" ."), flags=re.I)
    for clause in clauses:
        if _FREE_HAND_POSE.fullmatch(clause):
            continue
        grip = _SUPPORTED_STRAP_GRIP.fullmatch(clause)
        if grip is None or not r2v_native_held_props({"Subject": clause}):
            return False
        noun = re.escape(grip.group("object"))
        anchors = [
            sentence for sentence in static_subject if re.search(rf"\b{noun}\b", sentence, re.I)
        ]
        if (
            len(anchors) != 1
            or len(re.findall(rf"\b{noun}\b", anchors[0], re.I)) != 1
            or re.search(r"\b(?:not|never|no longer)\b", anchors[0], re.I)
        ):
            return False
        if not re.search(
            rf"\b{noun}\b[^.!?]{{0,40}}\b(?:hangs? from|is suspended from|rests? on)\s+"
            rf"{re.escape(grip.group('owner'))}\s+(?:(?:left|right)\s+)?shoulder\b",
            anchors[0],
            re.I,
        ):
            return False
    return bool(clauses)


def _hand_pose_gesture(text):
    """Recognize a bounded self-gesture, not a hand mention or object operation."""
    match = _HAND_POSE_GESTURE.fullmatch(text.strip())
    if match is None:
        return None
    owners = set(re.findall(r"\b(?:her|his|their)\b", text.lower()))
    owner = {"she": "her", "he": "his", "they": "their"}.get(match["actor"].lower())
    if len(owners) != 1 or (owner is not None and owners != {owner}):
        return None
    return owners.pop(), (match["side"].lower(),) if match["side"] else ("left", "right")


def _other_hand_gesture_scope(text):
    """Keep other same-turn actions in the new clause merge's retirement scope."""
    if re.search(r"\b(?:not|never|without|stops?|stopping)\b", text, re.I):
        return None
    actor = re.match(r"^(she|he|they|the character|the subject)\b", text, re.I)
    if actor is None:
        return None
    owners = set(re.findall(r"\b(?:her|his|their)\b", text.lower()))
    actor_owner = {"she": "her", "he": "his", "they": "their"}.get(actor[1].lower())
    if actor_owner:
        owners.add(actor_owner)
    if len(owners) != 1:
        return None
    owner = owners.pop()
    if _is_bimanual_gesture(text):
        return owner, ("left", "right")
    match = _DIRECT_HAND_ACTION_SCOPE.match(text)
    if match is not None:
        return owner, (match["side"].lower(),) if match["side"] else ("left", "right")
    return None


def _retire_hand_pose_clauses(text, gestures, static_subject):
    gestures = [
        (owner, sides)
        for owner, sides in gestures
        if len(sides) == 1 or _releasable_bimanual_slot(text, static_subject)
    ]
    clauses = re.split(r",\s*(?:and\s+)?|\s+and\s+", text.strip(" ."), flags=re.I)
    kept = []
    for clause in clauses:
        owners = set(re.findall(r"\b(?:her|his|their)\b", clause.lower()))
        side = _SIDED_HAND_POSE.match(clause)
        affected = any(
            owners == {owner}
            and (len(sides) == 2 or (side is not None and side["side"].lower() in sides))
            for owner, sides in gestures
        )
        if not affected or not _releasable_bimanual_slot(clause, static_subject):
            kept.append(clause)
    if len(kept) == len(clauses):
        return text
    if not kept:
        return ""
    retained = ", and ".join(kept)
    return retained[0].upper() + retained[1:] + "."


def _unaffected_wave_contact(text, actions):
    """A bounded one-hand wave may leave the other supplied limb in place."""
    from .caption.reference_caption import _field_resolved_pose

    observation = re.match(
        r"^(?P<owner>her|his|their)\s+(?:anatomical\s+)?(?P<side>left|right)\s+"
        r"(?:hand|arm|forearm|wrist|elbow)\b",
        text,
        re.I,
    )
    if observation is None or text not in {
        _field_resolved_pose(text),
        current_static_visual_subject(text),
    }:
        return False
    owner, side = observation["owner"].casefold(), observation["side"].casefold()
    other = "left" if side == "right" else "right"
    if re.search(rf"\b(?:{other}|other|opposite|both|together|clasped|interlocked)\b", text, re.I):
        return False
    if set(re.findall(r"\b(?:her|his|their)\b", text.casefold())) != {owner}:
        return False
    actor = {"her": "she", "his": "he", "their": "they"}[owner]
    wave = re.compile(
        rf"{actor}\s+(?:gently\s+)?waves?\s+{owner}\s+(?:anatomical\s+)?{other}\s+hand"
        r"(?:\s+(?:towards?\s+the\s+(?:camera(?:\s+lens)?|lens)|once|twice))*"
        rf"(?:,?\s+then\s+(?:lowers?\s+it\s+back|returns?\s+it)\s+to\s+rest\s+"
        rf"(?:near|on|at)\s+{owner}\s+(?:ankles|lap|thigh|knee)"
        rf"(?:\s+beside\s+{owner}\s+{side}\s+hand)?)?"
        rf"(?:\s+while\s+keeping\s+{owner}\s+(?:anatomical\s+)?{side}\s+hand\s+in\s+place)?"
        r"[.!]?",
        re.I,
    )
    return bool(actions) and all(wave.fullmatch(action.strip()) for action in actions)


_WORD_RE = re.compile(r"[a-z]+")


def _slot_family(text):
    for family in ("empty_hands", "facing", "hand", "head", "posture"):
        if _SLOT_FAMILY_PATTERNS[family].search(text):
            return family
    return None


def _stem(word):
    """Perform basic suffix folding so inflected variants of the same word compare equal."""
    for suffix, floor in (("ing", 5), ("ed", 4), ("es", 4), ("s", 3)):
        if len(word) > floor and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _content_tokens(text):
    tokens = set()
    for word in _WORD_RE.findall(text.lower()):
        if len(word) <= 2 or word in _STOPWORDS:
            continue
        tokens.add(_stem(word))
    return tokens


_STOPWORDS = frozenset(
    "the her his their she he they it its and with both at on in of to a an as is are "
    "stays stay remains remain still while her both all".split()
)


def _is_restatement(candidate, existing, threshold=0.7):
    """Return True if the generated sentence restates a baseline pose sentence rather than replacing it
    with a new action."""
    left, right = _content_tokens(candidate), _content_tokens(existing)
    if not left or not right:
        return False
    return len(left & right) / len(left | right) >= threshold


def _model_dynamic_numbered(edits, edit_tags):
    numbered = []
    for key, value in edits.items():
        if edit_tags.get(key) != "D" or not isinstance(value, str) or not value.strip():
            continue
        text = re.sub(r"^\s*\(\d+\)\s*", "", value.strip())
        text = re.sub(r"^\((?:[SDMH])\)\s*", "", text).strip()
        if text:
            numbered.append((int(key), text))
    return sorted(numbered)


def apply_edits(
    segments,
    edits,
    kinds=None,
    edit_tags=None,
    *,
    single_dynamic_expression=True,
    first_dynamic_is_expression=False,
):
    """Merge model output into baseline segments by replacing the expression sentence, deduplicating
    restatements, retiring only matched action families via ``_ACTION_RETIRES``, and keeping
    static-only on empty ``(D)``; return ``(segments, changed)``."""
    kinds = kinds or {}
    edit_tags = edit_tags or {}
    model_dynamic = _model_dynamic_numbered(edits, edit_tags)
    model_holding = _holding_sentences(edits, edit_tags)
    if not model_dynamic:
        new = _static_only(segments, kinds)
        if model_holding:
            number, value = model_holding[-1]
            while number in new:
                number += 1
            new[number] = value
        return new, ([number] if model_holding else [])

    dynamic_slots = [n for n in sorted(segments) if kinds.get(n) in ("D", None)]
    expression_num = _expression_num(
        segments, kinds, single_dynamic_fallback=single_dynamic_expression
    )

    new = dict(segments)
    changed = []
    expression_text = model_dynamic[0][1]
    remaining = list(model_dynamic[1:])
    if expression_num is not None:
        if expression_text != segments[expression_num].strip():
            changed.append(expression_num)
        new[expression_num] = expression_text
        if not single_dynamic_expression:
            for number in dynamic_slots:
                if number != expression_num and _current_expression_sentence(segments[number]):
                    new.pop(number, None)
    else:
        if not first_dynamic_is_expression:
            remaining.insert(0, model_dynamic[0])
        if model_holding:
            for number in [n for n in new if kinds.get(n) == "H"]:
                del new[number]

    actions = [text for _number, text in remaining]
    bimanual = any(_is_bimanual_gesture(text) for text in actions)
    hand_gestures = [gesture for text in actions if (gesture := _hand_pose_gesture(text))]
    if hand_gestures:
        hand_gestures.extend(
            gesture for text in actions if (gesture := _other_hand_gesture_scope(text))
        )
    static_subject = [text for number, text in segments.items() if kinds.get(number) == "S"]
    retired = set()
    for family, pattern in _ACTION_RETIRES.items():
        if not any(pattern.search(text) for text in actions) and not (
            family == "hand" and (bimanual or hand_gestures)
        ):
            continue
        for number in dynamic_slots:
            if number == expression_num or number in retired:
                continue
            forward_eye_gaze = family == "head" and _FORWARD_EYE_GAZE.fullmatch(
                segments[number].strip()
            )
            if _slot_family(segments[number]) == family or forward_eye_gaze:
                if forward_eye_gaze and not any(
                    _retires_forward_eye_gaze(text, segments[number]) for text in actions
                ):
                    continue
                if family == "hand" and hand_gestures:
                    updated = _retire_hand_pose_clauses(
                        segments[number], hand_gestures, static_subject
                    )
                    if not updated:
                        retired.add(number)
                    elif updated != segments[number]:
                        new[number] = updated
                        changed.append(number)
                    continue
                if family == "hand" and _unaffected_wave_contact(segments[number], actions):
                    continue
                if (
                    family == "hand"
                    and bimanual
                    and not _releasable_bimanual_slot(segments[number], static_subject)
                ):
                    continue
                retired.add(number)
    if model_holding:
        hand_num = _hand_num(segments, kinds)
        for number in dynamic_slots:
            if _slot_family(segments[number]) == "empty_hands":
                retired.add(number)
        if hand_num is not None:
            retired.add(hand_num)
        for number in [n for n in new if kinds.get(n) == "H"]:
            del new[number]
        retired.discard(expression_num)
    for number in retired:
        new.pop(number, None)

    live_slots = {n: new[n] for n in new if n in segments}
    kept = []
    for number, text in remaining:
        if any(_is_restatement(text, existing) for existing in live_slots.values()):
            continue
        kept.append((number, text))

    for number, text in kept:
        if number in new and number not in segments:
            number = max(new, default=0) + 1
        while number in new:
            number += 1
        new[number] = text
        changed.append(number)

    if model_holding:
        number, value = model_holding[-1]
        while number in new:
            number += 1
        new[number] = value
        changed.append(number)
    return new, sorted(set(changed))


def apply_edits_preserve(
    segments, edits, kinds=None, edit_tags=None, *, retire_hand_conflicts=False
):
    """Merge model output in farewell mode by replacing only the baseline expression and hand sentences
    with valid ``(D)`` sentences while preserving all other baseline sentences."""
    kinds = kinds or {}
    edit_tags = edit_tags or {}
    model_dynamic = _model_dynamic_sentences(edits, edit_tags)
    model_holding = _holding_sentences(edits, edit_tags)
    expression_output = model_dynamic[0] if model_dynamic else None
    action_output = model_dynamic[1:]

    if retire_hand_conflicts and action_output:
        expression_num = _expression_num(segments, kinds)
        protected_kinds = {
            number: (
                "S"
                if number != expression_num
                and kinds.get(number) != "H"
                and _slot_family(text) != "hand"
                else kinds.get(number)
            )
            for number, text in segments.items()
        }
        new, _ = apply_edits(
            {number: text for number, text in segments.items() if kinds.get(number) != "H"},
            edits,
            protected_kinds,
            edit_tags,
            single_dynamic_expression=expression_num is not None,
            first_dynamic_is_expression=True,
        )
        changed = sorted(
            number
            for number in segments.keys() | new.keys()
            if segments.get(number) != new.get(number)
        )
        return new, changed

    new = {number: text for number, text in segments.items() if kinds.get(number) != "H"}
    changed = []
    expression_num = _expression_num(segments, kinds)
    if expression_output is not None and expression_num is not None:
        if expression_output != segments[expression_num].strip():
            changed.append(expression_num)
        new[expression_num] = expression_output

    hand_num = _hand_num(segments, kinds)
    if action_output and hand_num is not None:
        value = " ".join(action_output)
        if value != segments[hand_num].strip():
            changed.append(hand_num)
        new[hand_num] = value
    if model_holding:
        number, value = model_holding[-1]
        if not action_output and hand_num is not None:
            new.pop(hand_num, None)
        while number in new:
            number += 1
        new[number] = value
        changed.append(number)
    return new, sorted(changed)


def _rejected_subject_excerpt(value: object) -> str | None:
    """A sanitized, bounded excerpt of a rejected Subject for the log line."""

    return sanitize_diagnostic_text(value, _DIAGNOSTIC_LOG_EXCERPT_CHARS) or None


def _stage_evidence(result: Mapping[str, object]) -> dict[str, object] | None:
    """Sanitized stage evidence of one generated step, or ``None`` when it is clean."""

    errors = sanitize_stage_errors(result.get("stage_errors")) or {}
    rejected = _rejected_subject_excerpt(result.get("rejected_subject_raw"))
    if not (degraded_stages(result) or errors or rejected):
        return None
    return {
        "stage_status": stage_status_text(result, default="-"),
        "stage_errors": errors,
        "rejected_subject_raw": rejected,
    }


def _log_stage_diagnostics(
    result: Mapping[str, object],
    *,
    turn_id: object = None,
    later_steps: Sequence[Mapping[str, object]] = (),
) -> None:
    """Log a single sanitized warning when any stage in a turn fails, times out, or has rejected
    Subject text."""

    first = _stage_evidence(result)
    later = [
        {
            "step": number,
            "request_id": None if step.get("request_id") is None else str(step["request_id"]),
            **evidence,
        }
        for number, step in enumerate(later_steps, start=2)
        if (evidence := _stage_evidence(step)) is not None
    ]
    if first is None and not later:
        return
    rejected = first["rejected_subject_raw"] if first is not None else None
    logger.warning(
        "recap stage diagnostics turn_id=%s request_id=%s stage_status=%s stage_errors=%s "
        "rejected_subject_raw=%s%s",
        turn_id,
        result.get("request_id"),
        stage_status_text(result, default="-"),
        json.dumps(first["stage_errors"] if first else {}, ensure_ascii=False, sort_keys=True),
        json.dumps(rejected, ensure_ascii=False) if rejected else "-",
        f" later_steps={json.dumps(later, ensure_ascii=False, sort_keys=True)}" if later else "",
    )


def _observed_body_state_context(body_state: str, *, stage: str) -> str:
    """Format the latest frame's observed body state as starting-pose context for the turn."""

    lines = [
        "Current body state, observed in the latest generated frame (supplied context, "
        "not a new action):",
        body_state,
        "Start this turn's action from this pose; it is the current position of every body "
        "part it names. Objects in the hands stay as the Subject sentences and the reference "
        "queue state them.",
    ]
    if stage == "performance":
        lines.append("Write the start state and the end state of each body part named above.")
    else:
        lines.append(
            "Where a numbered (D) sentence places one of these body parts differently, the "
            "observed position is the current one."
        )
    return "\n".join(lines)


class RecapStageError(RuntimeError):
    """Exception raised with sanitized ``stage_status`` and ``stage_errors`` when a required Recap
    stage fails or times out."""

    def __init__(self, stage, status, error, *, stage_status, stage_errors):
        self.stage = stage
        self.status = status
        self.error = error
        self.stage_status = dict(stage_status)
        self.stage_errors = dict(stage_errors)
        detail = f": {error}" if error else ""
        super().__init__(f"Recap {stage} stage {status}{detail}")


class RecapEngine:
    """Stateless per-turn Recap engine using an injected ``ChatClient`` and baseline to produce
    ``video_prompt`` and ``subject`` from ``user_speech``."""

    def __init__(
        self,
        *,
        chat_client,
        baseline,
        clock=None,
        subject_prompt=None,
        performance_prompt=None,
        emotion_prompt=None,
        item_prompt=None,
        r2v_reference_provider: Callable[[], R2VReference | None] | None = None,
        r2v_queue_provider: (Callable[[], R2VReferenceQueueSnapshot | None] | None) = None,
        subject_prompt_without_default_action=None,
        performance_prompt_without_default_action=None,
        default_action_timing=None,
        subject_timeout_seconds=DEFAULT_SUBJECT_TIMEOUT_SECONDS,
        performance_timeout_seconds=DEFAULT_PERFORMANCE_TIMEOUT_SECONDS,
        emotion_timeout_seconds=DEFAULT_EMOTION_TIMEOUT_SECONDS,
        item_timeout_seconds=DEFAULT_ITEM_TIMEOUT_SECONDS,
        appearance_policy: AppearancePersistencePolicy | None = None,
        performance_persona: str | None = None,
        camera_motion_enabled: bool = False,
        shot_planning_enabled: bool = False,
        shot_planning_timeout_seconds: float = 1.5,
        preserve_visual_context: bool = False,
        camera_control: CameraControl | None = None,
        caption_profile: str | None = None,
        motion_permissions: MotionPermissions | None = None,
        action_split_mode: str = "off",
        described_item_llm: bool = True,
        described_item_timeout_seconds: float = 3.0,
        action_split_timeout_seconds: float = 3.0,
        motion_plan: bool | None = None,
        motion_plan_reveal_object: bool | None = None,
        tracking_walk: bool | None = None,
        item_interaction: bool = False,
        turn_router=None,
        turn_route_timeout_seconds: float = 6.0,
    ):
        self.chat = chat_client
        self._turn_router = turn_router
        self._turn_route_timeout = float(turn_route_timeout_seconds)
        self._active_route = None
        self._item_interaction = bool(item_interaction)
        if action_split_mode not in ("off", "regex", "llm"):
            raise ValueError("action_split_mode must be 'off', 'regex' or 'llm'")
        self._action_split_mode = action_split_mode
        self._diagnostic_turns = itertools.count(1)
        self._described_item_turn = False
        self._described_item_llm = bool(described_item_llm)
        self._described_item_timeout = float(described_item_timeout_seconds)
        self._action_split_timeout = float(action_split_timeout_seconds)
        self._motion_plan = True if motion_plan is None else bool(motion_plan)
        self._motion_plan_reveal_object = (
            True if motion_plan_reveal_object is None else bool(motion_plan_reveal_object)
        )
        self._tracking_walk = False if tracking_walk is None else bool(tracking_walk)
        if not isinstance(preserve_visual_context, bool):
            raise TypeError("preserve_visual_context must be a bool")
        self._preserve_visual_context = preserve_visual_context
        if not isinstance(camera_motion_enabled, bool):
            raise TypeError("camera_motion_enabled must be a bool")
        self._camera_motion_enabled = camera_motion_enabled
        if not isinstance(shot_planning_enabled, bool):
            raise TypeError("shot_planning_enabled must be a bool")
        if camera_motion_enabled and shot_planning_enabled:
            raise ValueError("camera_motion_enabled and shot_planning_enabled are exclusive")
        if motion_permissions is not None and not isinstance(motion_permissions, MotionPermissions):
            raise TypeError("motion_permissions must be MotionPermissions or None")
        self._persona_shot_planning = shot_planning_enabled
        self._motion_permissions = motion_permissions or MotionPermissions()
        if camera_motion_enabled and self._motion_permissions.any:
            raise ValueError("subtle_push_pull owns the camera; it cannot take motion switches")
        self._shot_planning_enabled = shot_planning_enabled or self._motion_permissions.any
        self._shot_guard_applied = False
        if camera_control is not None and not isinstance(camera_control, CameraControl):
            raise TypeError("camera_control must be a CameraControl or None")
        self._camera_control = camera_control
        self._camera_control_hold = camera_control.hold_turns if camera_control else 0
        self._expression_turn = 0
        self._expression_seen_state = None
        self.shot_planning_timeout_seconds = self._validate_timeout(
            "shot_planning_timeout_seconds", shot_planning_timeout_seconds
        )
        if not math.isfinite(self.shot_planning_timeout_seconds):
            raise ValueError("shot_planning_timeout_seconds must be finite")
        resolved_prompts = resolve_recap_system_prompts(
            subject_prompt=subject_prompt,
            performance_prompt=performance_prompt,
            emotion_prompt=emotion_prompt,
            item_prompt=item_prompt,
            performance_persona=performance_persona,
        )
        self._subject_prompt = resolved_prompts["recap_subject_system"]
        self._subject_prompt_without_default_action = (
            subject_prompt_without_default_action or self._subject_prompt
        )
        if default_action_timing is not None and not isinstance(
            default_action_timing, TimingWindow
        ):
            raise TypeError("default_action_timing must be a TimingWindow or None")
        self._default_action_timing = default_action_timing
        self._default_action_turn = 0
        self._default_action_window_open = True
        self._performance_prompt = resolved_prompts["recap_performance_system"]
        self._performance_prompt_without_default_action = (
            performance_prompt_without_default_action or self._performance_prompt
        )
        if self._shot_planning_enabled:
            self._apply_shot_guard()
        from .caption.reference_caption import parse_r2v_caption_profile

        self.caption_profile = parse_r2v_caption_profile(caption_profile)
        self._emotion_prompt = resolved_prompts["recap_emotion_system"]
        self._item_prompt = resolved_prompts["recap_item_system"]
        self._clock = clock
        if r2v_reference_provider is not None and not callable(r2v_reference_provider):
            raise TypeError("r2v_reference_provider must be callable or None")
        self._r2v_reference_provider = r2v_reference_provider
        if r2v_queue_provider is not None and not callable(r2v_queue_provider):
            raise TypeError("r2v_queue_provider must be callable or None")
        self._r2v_queue_provider = r2v_queue_provider
        self._get_reference_frame: Callable[[], bytes | None] | None = None
        self.appearance_policy = appearance_policy or AppearancePersistencePolicy()
        if not isinstance(self.appearance_policy, AppearancePersistencePolicy):
            raise TypeError("appearance_policy must be an AppearancePersistencePolicy")
        self.subject_timeout_seconds = self._validate_timeout(
            "subject_timeout_seconds", subject_timeout_seconds
        )
        self.performance_timeout_seconds = self._validate_timeout(
            "performance_timeout_seconds", performance_timeout_seconds
        )
        self.emotion_timeout_seconds = self._validate_timeout(
            "emotion_timeout_seconds", emotion_timeout_seconds
        )
        self.item_timeout_seconds = self._validate_timeout(
            "item_timeout_seconds", item_timeout_seconds
        )

        self.baseline_document = dict(coerce_baseline_mapping(baseline))
        self.raw_subject = extract_baseline_subject(self.baseline_document)
        self.segs, self.kinds = parse_marked(self.raw_subject)
        self._subject_had_markers = bool(self.segs)
        if not self.segs:
            self.segs, self.kinds = _split_unmarked_subject(
                _strip_markdown(self.raw_subject.strip())
            )
        self.numbered = rebuild_marked(self.segs, self.kinds)
        self.baseline_clean = rebuild_clean(self.segs)
        self._previous_action = ""
        self._pose_subject: str | None = None
        self._plan_colour = ""
        self.baseline_video_prompt = compose_video_prompt(
            self.baseline_document, self.baseline_clean
        )

        static_segs = {n: s for n, s in self.segs.items() if self.kinds.get(n) == "S"}
        self._static_baseline = rebuild_clean(static_segs) if static_segs else None
        self._environment = extract_baseline_environment(self.baseline_document)
        self._initial_visual_props = extract_initial_visual_props(self.numbered)

    @property
    def static_subject(self):
        """Stable identity/appearance text for downstream schema adapters."""
        if self._subject_had_markers:
            return self._static_baseline or ""
        return self.baseline_clean

    def _monotonic(self):
        return self._clock.monotonic() if self._clock is not None else time.perf_counter()

    def _read_r2v_reference(self) -> R2VReference | None:
        provider = self._r2v_reference_provider
        if provider is None:
            return None
        reference = provider()
        if reference is not None and not isinstance(reference, R2VReference):
            raise TypeError("r2v_reference_provider must return R2VReference or None")
        return reference

    def _read_r2v_queue(self) -> R2VReferenceQueueSnapshot | None:
        provider = self._r2v_queue_provider
        if provider is None:
            return None
        snapshot = provider()
        if snapshot is not None and not isinstance(
            snapshot,
            R2VReferenceQueueSnapshot,
        ):
            raise TypeError("r2v_queue_provider must return R2VReferenceQueueSnapshot or None")
        return snapshot

    def _resolve_r2v_queue(
        self,
        snapshot: R2VReferenceQueueSnapshot | None,
    ) -> R2VReferenceQueueSnapshot | None:
        if snapshot is None:
            return self._read_r2v_queue()
        if not isinstance(snapshot, R2VReferenceQueueSnapshot):
            raise TypeError("queue_snapshot must be an R2VReferenceQueueSnapshot")
        return snapshot

    def _route_r2v_reference(self, user_speech):
        reference = self._read_r2v_reference()
        if reference is None:
            return None, None
        decision = resolve_r2v_intent(user_speech, reference)
        routed_reference = materialize_r2v_application(
            with_r2v_application_kind(reference, decision.application_kind)
        )
        return routed_reference, decision

    def _route_r2v_turn(self, user_speech, queue_snapshot, original_text=None):
        """Apply package conflict policy to a legacy reference or active queue."""

        from .language import command_text

        # Reference names bind against the user's own words; the resolvers render the control
        # command themselves.
        route = self._active_route
        spoken = None
        if original_text:
            bound = command_text(original_text)
            if bound and bound == command_text(str(user_speech or "")):
                # One ordered step keeps its own clause of the user's words; the utterance as a
                # whole would name every step's references.
                spoken = original_text
        if spoken is None:
            spoken = (
                route.original_text
                if route is not None
                and route.original_text
                and str(user_speech or "").strip() == route.permitted_text
                else user_speech
            )
        if queue_snapshot is not None and queue_snapshot.layers:
            decision = resolve_r2v_queue_intent(spoken, queue_snapshot)
            if decision is not None and decision.status == "correct":
                user_speech = decision.effective_action
            return user_speech, None, decision
        reference, decision = self._route_r2v_reference(spoken)
        if decision is not None:
            user_speech = decision.effective_action
        return user_speech, reference, decision

    def _object_reference_turn_context(self, reference, feedback):
        """Return render phase and baseline-prop context for this reference turn."""
        if reference is None or reference.kind != "object":
            return "auto", self._initial_visual_props
        if feedback is not None:
            if feedback.holding_subject:
                transition = "hold" if feedback.reference_id == reference.id else "replace"
                return transition, ""
            return "acquire", ""
        if self._initial_visual_props:
            return "replace", self._initial_visual_props
        return "acquire", ""

    @staticmethod
    def _subject_feedback_for_reference(reference, feedback):
        if (
            feedback is None
            or not feedback.item
            or reference is None
            or reference.kind != "object"
            or feedback.reference_id == reference.id
        ):
            return feedback
        return ItemFeedback(
            holding_subject=_genericize_outgoing_holding_subject(feedback.holding_subject),
            reference_id=feedback.reference_id,
        )

    @staticmethod
    def _validate_timeout(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be a positive number; got {value!r}")
        return float(value)

    @property
    def previous_action(self) -> str:
        """Return or restore the committed previous action that a subsequent segment would release if
        the generated turn is discarded."""

        return self._previous_action

    @previous_action.setter
    def previous_action(self, value: str) -> None:
        self._previous_action = str(value or "")

    def set_camera_control(self, camera_control: CameraControl | None) -> None:
        """Set or clear the camera and character movement directive, restarting the turn hold budget on
        each new directive or restoring planner control when ``None``."""

        if camera_control is not None and not isinstance(camera_control, CameraControl):
            raise TypeError("camera_control must be a CameraControl or None")
        self._camera_control = camera_control
        self._camera_control_hold = camera_control.hold_turns if camera_control else 0

    def camera_control_expired(self) -> bool:
        """True when a directive was set but its turn budget has run out."""

        return self._camera_control is not None and self._camera_control_hold < 0

    def set_frame_getter(self, getter: Callable[[], bytes | None] | None) -> None:
        """Set the optional provider for the latest JPEG frame."""
        if getter is not None and not callable(getter):
            raise TypeError("frame getter must be callable or None")
        self._get_reference_frame = getter

    def set_r2v_queue_provider(
        self,
        provider: Callable[[], R2VReferenceQueueSnapshot | None] | None,
    ) -> None:
        """Attach the caller-retained package reducer snapshot provider."""

        if provider is not None and not callable(provider):
            raise TypeError("R2V queue provider must be callable or None")
        self._r2v_queue_provider = provider

    def _read_reference_frame(self):
        getter = self._get_reference_frame
        if getter is None:
            return None
        try:
            frame = getter()
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            return None
        frame = bytes(frame)
        if not frame or len(frame) > MAX_REFERENCE_FRAME_BYTES:
            return None
        return frame

    def _current_visual_document(
        self, snapshot: R2VReferenceQueueSnapshot | None, feedback: ItemFeedback | None = None
    ) -> dict[str, str] | None:
        if not self._preserve_visual_context:
            return None
        source = dict(snapshot.active_prompt if snapshot is not None else self.baseline_document)
        camera = r2v_camera_holding_state(source)
        holding_source = source.get("Subject", "")
        if snapshot is not None:
            from .state.subject_roles import clean_subject_roles

            holding_source = clean_subject_roles(holding_source)
        holding = (
            feedback.holding_subject
            if feedback is not None
            else extract_initial_visual_props(holding_source)
        )
        occupied = set(camera.hands)
        for side in re.findall(r"\b(left|right|both)\b(?=\s+hands?\b)", holding, re.I):
            occupied.update({"left", "right"} if side.lower() == "both" else {side.lower()})
        if snapshot is not None:
            for layer in (*snapshot.layers, *snapshot.held_over_layers):
                if layer.application_kind == "object":
                    occupied.update(r2v_slot_occupied_hands(layer.semantic_slot))
        static = current_static_visual_subject(source.get("Subject", ""), occupied_hands=occupied)
        camera_support = current_static_holding(camera.subject)
        if camera.hands and not camera_support:
            camera_support = current_static_holding(source.get("Camera Language", ""))
        clean_holding = current_static_holding(holding)
        if camera_support in clean_holding:
            camera_support = ""
        source["Subject"] = " ".join(
            dict.fromkeys(part for part in (static, camera_support, clean_holding) if part)
        )
        return source

    def plan_shot(
        self, user_speech: object, *, current_prompt: Mapping[str, str] | None = None
    ) -> ShotPlanningResult:
        """Inspect the optional request-local shot decision without mutating live state."""
        if not self._shot_planning_enabled:
            return ShotPlanningResult("disabled")
        if current_prompt is None and self._preserve_visual_context:
            current_prompt = self._current_visual_document(self._read_r2v_queue())
        source = self.baseline_document if current_prompt is None else current_prompt
        result = plan_shot_intent(
            self.chat,
            str(user_speech or ""),
            camera_context=source.get("Camera Language", ""),
            subject_context=source.get("Subject", ""),
            timeout_seconds=self.shot_planning_timeout_seconds,
        )
        if result.plan is None:
            return result
        permissions = self._motion_permissions
        if self._persona_shot_planning:
            return result
        restricted = result.plan.restricted(permissions, user_speech=str(user_speech or ""))
        if restricted is result.plan:
            return result
        if restricted is None:
            return replace(result, status="disabled", plan=None)
        return replace(result, plan=restricted)

    @property
    def motion_permissions(self) -> MotionPermissions:
        return self._motion_permissions

    def set_motion_permissions(self, permissions: MotionPermissions) -> None:
        """Enable or disable character and camera motion mid-session, toggling shot-planner calls on
        future turns while keeping the body-stage framing guard."""

        if not isinstance(permissions, MotionPermissions):
            raise TypeError("permissions must be MotionPermissions")
        if self._camera_motion_enabled and permissions.any:
            raise ValueError("subtle_push_pull owns the camera; it cannot take motion switches")
        self._motion_permissions = permissions
        self._shot_planning_enabled = self._persona_shot_planning or permissions.any
        if self._shot_planning_enabled:
            self._apply_shot_guard()

    def _apply_shot_guard(self) -> None:
        """Layer the camera/body ownership guard onto the body stages, once."""

        if self._shot_guard_applied:
            return
        self._subject_prompt = shot_body_stage_prompt(self._subject_prompt)
        self._performance_prompt = shot_body_stage_prompt(self._performance_prompt)
        self._subject_prompt_without_default_action = shot_body_stage_prompt(
            self._subject_prompt_without_default_action
        )
        self._performance_prompt_without_default_action = shot_body_stage_prompt(
            self._performance_prompt_without_default_action
        )
        self._shot_guard_applied = True

    def _camera_clause(self, speech: str) -> str | None:
        """Return the camera sentence for the current step from either the model route or the
        rules-based step clause."""

        from .motion.turn_intent import resolve_turn

        text = " ".join(str(speech or "").split()).strip()
        route = self._active_route
        if route is not None and route.source == "model":
            for task in route.tasks:
                if task.kind == "camera_move" and task.text == text:
                    return task.text
            if route.camera_text and text == route.permitted_text:
                return route.camera_text
            return None
        return resolve_turn(text).camera_text

    def _with_retained_pose(self, result: Mapping[str, object]) -> dict[str, object]:
        """Put the baseline limbs and starting posture back on the video prompt."""

        from .state.starting_pose import remembered_pose, retain_prompt_pose

        updated = dict(result)
        prompt = updated.get("video_prompt")
        if isinstance(prompt, Mapping):
            source = self._pose_subject or str(
                self.baseline_document.get("Subject") or ""
            )
            if not getattr(updated.get("item_feedback"), "holding_subject", None):
                source = _without_hold_sentences(source)
            updated["video_prompt"] = retain_prompt_pose(prompt, source)
            performance = str(updated["video_prompt"].get("Performance") or "")
            revised = remembered_pose(source, performance)
            if revised != source.strip():
                self._pose_subject = revised
        return updated

    def generate(
        self,
        user_speech,
        *,
        item_description: str | None = None,
        turn_id: object = None,
        current_body_state: str | None = None,
        **kwargs,
    ):
        """Generate a single-turn recap, preserving explicit or ``item_interaction`` object
        descriptions, starting from ``current_body_state``, and labeling diagnostic warnings with
        ``turn_id``."""

        sequence = next(self._diagnostic_turns)
        log_turn_id = turn_id if turn_id is not None else f"engine-{sequence}"
        from .motion.turn_intent import resolve_turn, resolve_turn_model

        spoken = str(user_speech or "")
        if self._turn_router is None:
            route = resolve_turn(spoken)
        else:
            route = resolve_turn_model(
                spoken, self._turn_router, timeout_seconds=self._turn_route_timeout
            )
        if route.permitted_text and route.permitted_text != str(user_speech or "").strip():
            user_speech = route.permitted_text
        described = None
        if self._item_interaction and kwargs.get("mode", RecapMode.NORMAL) == RecapMode.NORMAL:
            if item_description:
                described = DescribedRequest(
                    action=str(user_speech or ""), description=clean_description(item_description)
                )
            else:
                described = split_described_request(
                    str(user_speech or ""),
                    chat_client=self.chat if self._described_item_llm else None,
                    timeout_seconds=self._described_item_timeout,
                )
            if described is not None and described.description:
                user_speech = described.action
            else:
                described = None
        self._plan_colour = requested_colour(str(user_speech or ""))
        if kwargs.get("posture_state") is None and self._r2v_queue_provider is not None:
            snapshot = kwargs.get("queue_snapshot") or self._read_r2v_queue()
            committed = getattr(snapshot, "posture_state", None)
            if snapshot is not None:
                kwargs = {**kwargs, "queue_snapshot": snapshot}
            if committed is not None and committed.active:
                kwargs = {**kwargs, "posture_state": committed}
        self._described_item_turn = described is not None
        body_state = " ".join(str(current_body_state or "").split())
        later_steps: list[Mapping[str, object]] = []
        self._active_route = route
        # One directive for the whole user turn, shared by every ordered step.
        camera_control = self._camera_control
        if camera_control is not None and (
            not camera_control.active or self._camera_control_hold < 0
        ):
            camera_control = None
        try:
            result = self._generate_planned(
                user_speech,
                later_step_results=later_steps,
                body_state=body_state,
                turn_route=route,
                camera_control=camera_control,
                **kwargs,
            )
        finally:
            self._plan_colour = ""
            self._described_item_turn = False
            self._active_route = None
        result = self._with_retained_pose(result)
        result["turn_route"] = route.as_dict()
        if described is not None:
            result = self._with_described_item(
                result, described, self._normalize_item_feedback(kwargs.get("item_feedback"))
            )
        _log_stage_diagnostics(result, turn_id=log_turn_id, later_steps=later_steps)
        # A replacement or clear landing mid-turn leaves the new budget alone.
        if camera_control is not None and self._camera_control is camera_control:
            self._camera_control_hold -= 1
            if self._camera_control_hold < 0:
                self._camera_control = None
        return result

    def _with_described_item(self, result, described, previous=None):
        """Put the described appearance on the object, and make sure the object appears."""

        description = described.description
        prompt = dict(result["video_prompt"])
        prompt["Item"] = description
        if not _clean_text(prompt.get("Performance")):
            from .caption.vidu_prompt import _subject_pronouns

            pronoun, possessive = _subject_pronouns(
                str(prompt.get("Subject") or self.baseline_document.get("Subject", ""))
            )
            subject_word = pronoun if pronoun in {"She", "He", "It"} else "The character"
            performance = third_person(
                described.action_en or described.action, possessive=possessive, subject=subject_word
            )
            prompt["Performance"] = performance or (
                f"{subject_word} reaches out, takes the object and holds it with both hands "
                f"in front of {possessive} chest."
            )
        later = prompt.get(ACTION_STEPS_KEY)
        if later:
            records = decode_steps(later)
            first = result.get("item_feedback")
            main_hold = first.holding_subject if first is not None else ""
            for record in records:
                record["prompt"]["Item"] = description
                if isinstance(record.get("item"), dict):
                    record["item"]["item"] = description
                    if (
                        main_hold
                        and record["item"].get("holding_subject")
                        and _second_object_in_the_other_hand(  # noqa: E501
                            main_hold, record["item"]["holding_subject"]
                        )
                    ):
                        record["item"]["holding_subject"] = main_hold
            prompt[ACTION_STEPS_KEY] = encode_steps(records)
        if (
            previous is not None
            and previous.holding_subject
            and previous.item
            and previous.item != description
        ):  # noqa: E501
            from .caption.vidu_prompt import _subject_pronouns

            pronoun, _ = _subject_pronouns(
                str(prompt.get("Subject") or self.baseline_document.get("Subject", ""))
            )  # noqa: E501
            subject_word = pronoun if pronoun in {"She", "He", "It"} else "The character"
            old = gift_phrase(previous.item) or "object"
            performance = _clean_text(prompt.get("Performance"))
            prompt["Performance"] = (
                f"{subject_word} first lowers the {old} out of frame and lets go of it, then "
                + (
                    performance[:1].lower() + performance[1:]
                    if performance
                    else "reaches for the new object"
                )  # noqa: E501
            )
        result = dict(result)
        result["video_prompt"] = prompt
        result["item"] = description
        feedback = result.get("item_feedback")
        if feedback is not None and feedback.holding_subject:
            result["item_feedback"] = ItemFeedback(
                holding_subject=feedback.holding_subject,
                item=description,
                reference_id=feedback.reference_id,
            )
        result["described_item"] = True
        kind, matched = _gift_wearable_kind(description)
        accessory = result.get("accessory_feedback")
        if kind and accessory is not None and accessory.as_dict().get(kind):
            states = dict(accessory.as_dict())
            phrases = dict(accessory.phrase_dict())
            phrases[kind] = gift_phrase(description) or matched
            updated = AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))
            prompt = dict(result["video_prompt"])
            prompt["Subject"] = resolve_accessory_subject(
                _without_item_sentences(prompt.get("Subject", ""), matched, keep_worn=True), updated
            )
            result["video_prompt"] = prompt
            result["accessory_feedback"] = updated
            if not (feedback is not None and feedback.holding_subject):
                result["item_feedback"] = ItemFeedback(holding_subject="", item=description)
        return result

    def _generate_planned(
        self,
        user_speech,
        *,
        mode=RecapMode.NORMAL,
        item_feedback=None,
        accessory_feedback=None,
        posture_state=None,
        expression_state=None,
        queue_snapshot: R2VReferenceQueueSnapshot | None = None,
        previous_action: str | None = None,
        on_subject_ready: Callable[[str | None], None] | None = None,
        on_performance_ready: Callable[[str | None], None] | None = None,
        on_emotion_ready: Callable[[str | None], None] | None = None,
        on_item_ready: Callable[[str | None], None] | None = None,
        later_step_results: list[Mapping[str, object]] | None = None,
        body_state: str = "",
        turn_route=None,
        camera_control: CameraControl | None = None,
    ):
        """Generate a turn by splitting sequential compound requests into ``ACTION_STEPS_KEY`` prompts
        while keeping single, parallel, chat, or dance-extension turns on the single-request path."""
        duration_source = str(user_speech or "")
        common = {
            "mode": mode,
            "item_feedback": item_feedback,
            "accessory_feedback": accessory_feedback,
            "posture_state": posture_state,
            "expression_state": expression_state,
            "queue_snapshot": queue_snapshot,
            "previous_action": previous_action,
            "camera_control": camera_control,
        }
        callbacks = {
            "on_subject_ready": on_subject_ready,
            "on_performance_ready": on_performance_ready,
            "on_emotion_ready": on_emotion_ready,
            "on_item_ready": on_item_ready,
        }
        plan = None
        text = str(user_speech or "")
        from .motion.turn_intent import resolve_turn

        routed = turn_route if turn_route is not None else resolve_turn(text)
        if len(routed.action_tasks) > 1 and mode == RecapMode.NORMAL:
            plan = ActionPlan(
                steps=tuple(
                    ActionStep(
                        task.text,
                        task.hold_seconds
                        if task.hold_seconds
                        else extract_hold_seconds(task.text),
                        task.original,
                    )
                    for task in routed.action_tasks
                ),
                source="turn-route",
            )
        elif routed.source != "model" and (
            self._action_split_mode != "off"
            and mode == RecapMode.NORMAL
            and not _CAMERA_COMMAND.search(text)
        ):
            plan = plan_action_steps(
                text,
                mode=self._action_split_mode,
                chat_client=self.chat,
                timeout_seconds=self._action_split_timeout,
            )
        if plan is None:
            return self._generate_single(
                user_speech,
                duration_source=duration_source if self._action_split_mode == "off" else None,
                body_state=body_state,
                **common,
                **callbacks,
            )
        if not plan.split:
            result = self._generate_single(
                user_speech, body_state=body_state, **common, **callbacks
            )
            hold = plan.steps[0].hold_seconds
            if hold:
                result["video_prompt"] = {**result["video_prompt"], ACTION_HOLD_KEY: f"{hold:g}"}
            result["action_plan"] = _plan_summary(plan)
            return result
        carried = previous_action if previous_action is not None else self._previous_action
        shared = {k: v for k, v in common.items() if k != "previous_action"}
        with ThreadPoolExecutor(max_workers=len(plan.steps)) as pool:
            futures = [
                pool.submit(
                    self._generate_single,
                    step.text,
                    **shared,
                    original_text=step.original or None,
                    previous_action=carried if index == 0 else plan.steps[index - 1].text,
                    body_state=body_state if index == 0 else "",
                    **(callbacks if index == 0 else {}),
                )
                for index, step in enumerate(plan.steps)
            ]
            results = [future.result() for future in futures]
        for index in range(1, len(plan.steps)):
            before = results[index - 1]
            this = results[index]
            this_is_empty = this.get("scene_item") == "noop" or not _clean_text(
                (this.get("video_prompt") or {}).get("Performance")
            )
            if (
                before.get("scene_item") in {"wear", "take", "conjure-wear"}
                and this_is_empty
                and before.get("accessory_feedback") is not None
            ):
                carried_state = dict(shared)
                carried_state["accessory_feedback"] = before.get("accessory_feedback")
                if before.get("item_feedback") is not None:
                    carried_state["item_feedback"] = before.get("item_feedback")
                results[index] = self._generate_single(
                    plan.steps[index].text,
                    **carried_state,
                    original_text=plan.steps[index].original or None,
                    previous_action=plan.steps[index - 1].text,
                )
        if previous_action is None:
            last = _clean_text(results[-1]["video_prompt"].get("Performance"))
            if last:
                self._previous_action = last
        if later_step_results is not None:
            later_step_results.extend(results[1:])
        first = results[0]
        later = []
        previous_emotion = _clean_text(first["video_prompt"].get("Emotion"))
        for step, result in zip(plan.steps[1:], results[1:]):
            prompt = result["video_prompt"]
            emotion = _clean_text(prompt.get("Emotion"))
            if not _clean_text(prompt.get("Performance")):
                if not emotion or emotion == previous_emotion:
                    continue
            previous_emotion = emotion or previous_emotion
            later.append(
                step_record(
                    prompt,
                    step.hold_seconds,
                    item=result.get("item_feedback"),
                    accessory=result.get("accessory_feedback"),
                    posture=result.get("posture_state"),
                )
            )
        video_prompt = dict(first["video_prompt"])
        if plan.steps[0].hold_seconds and (_clean_text(video_prompt.get("Performance")) or later):
            video_prompt[ACTION_HOLD_KEY] = f"{plan.steps[0].hold_seconds:g}"
        if later:
            video_prompt[ACTION_STEPS_KEY] = encode_steps(later)
        merged = dict(first)
        merged["video_prompt"] = video_prompt
        merged["action_plan"] = _plan_summary(plan)
        merged["elapsed_seconds"] = (
            max(r.get("elapsed_seconds", 0.0) for r in results) + plan.elapsed_seconds
        )  # noqa: E501
        return merged

    @staticmethod
    def _booked_hands(queue_snapshot):
        """The hands the reference queue holds an object in (empty without a queue)."""

        from .reference.queue import r2v_object_placement

        hands: set[str] = set()
        for layer in getattr(queue_snapshot, "layers", ()) or ():
            if layer.application_kind == "object":
                hands |= set(r2v_object_placement(layer.semantic_slot).hands)
        return hands

    def _generate_single(self, user_speech, **kwargs):
        """One step's video prompt; with ``item_interaction`` an object the scene already holds is handled here."""  # noqa: E501

        previous = self._normalize_item_feedback(kwargs.get("item_feedback"))
        carried = bool(
            self._item_interaction
            and previous is not None
            and previous.item
            and not previous.holding_subject
            and previous.reference_id is None
        )
        if carried:
            kwargs = {**kwargs, "item_feedback": None}
        result = self._generate_single_raw(user_speech, **kwargs)
        if self._item_interaction and kwargs.get("mode", RecapMode.NORMAL) == RecapMode.NORMAL:
            result = self._scene_item_turn(result, str(user_speech or ""), kwargs)
            result = self._carry_object(result, previous)
        return result

    def _carry_object(self, result, previous):
        """Preserve the committed ``<Subject2>`` object description across turns while an item remains
        worn, held, or conjured until released or replaced."""

        if previous is None or not previous.item or previous.reference_id is not None:
            return result
        if result.get("scene_item") not in (None, "noop") or result.get("described_item"):
            return result
        feedback = result.get("item_feedback")
        holding = feedback.holding_subject if feedback is not None else ""
        if previous.holding_subject:
            if not holding:
                if _clean_text(result["video_prompt"].get("Performance")):
                    result = dict(result)
                    result["video_prompt"] = {**result["video_prompt"], "Item": previous.item}
                return result
            if not _same_object(previous, holding):
                if not _second_object_in_the_other_hand(previous.holding_subject, holding):
                    return result
                result = dict(result)
                result["video_prompt"] = {**result["video_prompt"], "Item": previous.item}
                result["item_feedback"] = ItemFeedback(
                    holding_subject=previous.holding_subject, item=previous.item
                )  # noqa: E501
                return result
            result = dict(result)
            result["video_prompt"] = _wave_with_one_hand(result["video_prompt"], holding)
            stage_holding = holding
            result["video_prompt"], holding = _keep_the_waving_hand_free(
                result["video_prompt"], holding
            )  # noqa: E501
            moved = _hold_in_free_hand(holding, result["video_prompt"])
            keep = ItemFeedback(holding_subject=moved, item=previous.item)
            if moved != stage_holding:
                result["video_prompt"] = _shift_the_gift_first(
                    result["video_prompt"], previous.item, moved
                )  # noqa: E501
            if moved != holding:
                hand = re.search(r"in her (left|right) hand", moved)
                if hand:
                    subject = re.sub(
                        r"(?<=\bholds )([^.]*?)(?:in|with) both hands",
                        lambda m: f"{m.group(1)}in her {hand.group(1)} hand",
                        str(result["video_prompt"].get("Subject") or ""),
                    )
                    performance = re.sub(
                        r"((?:grip|holding|holds?|hold)\b[^.]*?\bin her )(?:left|right)( hand)",
                        lambda m: f"{m.group(1)}{hand.group(1)}{m.group(2)}",
                        str(result["video_prompt"].get("Performance") or ""),
                        flags=re.IGNORECASE,
                    )
                    result["video_prompt"] = {
                        **result["video_prompt"],
                        "Subject": subject,
                        "Performance": performance,
                    }  # noqa: E501
        else:
            if holding:
                return result
            keep = ItemFeedback(holding_subject="", item=previous.item)
        result = dict(result)
        prompt = dict(result["video_prompt"])
        prompt["Item"] = previous.item
        result["video_prompt"] = prompt
        result["item_feedback"] = keep
        return result

    def _conjured_wearable_turn(self, result, intent, kwargs, text=""):
        """Handle putting on or taking off an unshown scene wearable using a consistent object
        description across turns."""

        if intent.kind not in {
            "headphones",
            "eyewear",
            "headwear",
            "scarf",
        } or intent.action not in {"wear", "remove"}:  # noqa: E501
            return result
        if not self.appearance_policy.persists(intent.kind):
            return result
        previous = self._normalize_accessory_feedback(kwargs.get("accessory_feedback"))
        phrases = dict(result["accessory_feedback"].phrase_dict())
        states = dict(result["accessory_feedback"].as_dict())
        known = (previous.phrase_dict().get(intent.kind) if previous is not None else "") or ""
        known_item = known or default_wearable(
            intent.noun, requested_colour(text) or self._plan_colour
        )
        if not known_item:
            return result
        result = dict(result)
        prompt = dict(result["video_prompt"])
        prompt["Item"] = known_item[0].upper() + known_item[1:] + "."
        if intent.action == "wear":
            phrases[intent.kind] = known_item
            states[intent.kind] = True
            prompt["Subject"] = _without_item_sentences(
                prompt.get("Subject", ""), intent.noun, keep_worn=True
            )  # noqa: E501
            held = result.get("item_feedback")
            if (
                held is not None
                and held.holding_subject
                and noun_pattern(intent.noun).search(held.holding_subject)
            ):  # noqa: E501
                result["item_feedback"] = None
        else:
            was_worn = bool(previous is not None and previous.as_dict().get(intent.kind))
            if was_worn and not _clean_text(prompt.get("Performance")):
                prompt["Performance"] = _worn_accessory_take_off(
                    intent.kind, intent.noun, str(prompt.get("Subject") or "")
                )
            states[intent.kind] = False
            phrases.pop(intent.kind, None)
        updated = AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))
        result["accessory_feedback"] = updated
        prompt["Subject"] = _without_repeated_sentences(
            resolve_accessory_subject(str(prompt.get("Subject") or ""), updated)
        )
        result["video_prompt"] = prompt
        result["item_feedback"] = ItemFeedback(holding_subject="", item=prompt["Item"])
        result["scene_item"] = f"conjure-{intent.action}"
        return result

    def _scene_item_turn(self, result, text, kwargs):
        """Generate consistent wear, take-off, or take actions for first-frame scene items using the
        Environment description while updating scene state via ``environment_for_accessory_state``."""

        intent = parse_item_intent(text)
        if intent is None:
            return result
        queue_snapshot = kwargs.get("queue_snapshot")
        environment = ""
        if queue_snapshot is not None:
            environment = str(queue_snapshot.initial_prompt.get("Environment") or "")
        environment = environment or str(self.baseline_document.get("Environment") or "")
        item = find_scene_item(environment, intent)
        if item is None:
            return self._conjured_wearable_turn(result, intent, kwargs, text)
        prompt = dict(result["video_prompt"])
        from .caption.vidu_prompt import _subject_pronouns

        pronoun, possessive = _subject_pronouns(
            str(prompt.get("Subject") or self.baseline_document.get("Subject", ""))
        )
        subject_word = pronoun if pronoun in {"She", "He", "It"} else "The character"
        obj = "<Subject2>"
        result = dict(result)

        if item.kind and intent.action in {"wear", "remove"} and item.kind == intent.kind:
            previous = self._normalize_accessory_feedback(kwargs.get("accessory_feedback"))
            before = previous.as_dict().get(item.kind) if previous is not None else None
            from .state.accessories import _baseline_wears

            worn = bool(before) or (
                before is None
                and _baseline_wears(item.kind, str(self.baseline_document.get("Subject", "")))  # noqa: E501
            )
            states = dict(result["accessory_feedback"].as_dict())
            phrases = dict(result["accessory_feedback"].phrase_dict())
            known = set(previous.as_dict()) if previous is not None else set()
            for other in list(states):
                if (
                    other != item.kind
                    and other not in known
                    and not _baseline_wears(other, str(self.baseline_document.get("Subject", "")))
                ):  # noqa: E501
                    states.pop(other, None)
                    phrases.pop(other, None)
                    prompt["Subject"] = _without_accessory_sentences(
                        prompt.get("Subject", ""), other
                    )  # noqa: E501
            if intent.action == "wear" and worn or intent.action == "remove" and not worn:
                prompt["Performance"] = ""
                for field in ("Emotion",):
                    if prompt.get(field):
                        prompt[field] = re.sub(
                            r"\s*(?:,|and)?\s*as (?:she|he|they)\s+(?:puts?|places?|takes?|removes?|wears?|lifts?|slides?)\b[^.]*",  # noqa: E501
                            "",
                            str(prompt[field]),
                            flags=re.IGNORECASE,
                        ).strip()
                prompt["Subject"] = _without_item_sentences(
                    prompt.get("Subject", ""), item.noun, keep_worn=True
                )  # noqa: E501
                prompt.pop("Item", None)
                if before is None and not worn:
                    states.pop(
                        item.kind, None
                    )
                else:
                    states[item.kind] = bool(before) if before is not None else worn
                if states.get(item.kind):
                    phrases[item.kind] = item.phrase or item.noun
                result["scene_item"] = "noop"
            else:
                dest = pick_surface(environment)
                source_item = item
                if intent.action == "wear" and before is False:
                    from dataclasses import replace as _replace

                    source_item = _replace(item, where=f"resting {dest}", side="")
                sentence = wearable_sentence(
                    item.kind,
                    intent.action,
                    source_item,
                    subject=subject_word,
                    possessive=possessive,
                    obj=obj,
                    dest=dest,  # noqa: E501
                )
                if sentence:
                    prompt["Performance"] = sentence
                    prompt["Subject"] = _without_item_sentences(
                        prompt.get("Subject", ""), item.noun, keep_worn=False
                    )  # noqa: E501
                    prompt["Item"] = item_appearance(item)
                    states[item.kind] = intent.action == "wear"
                    if intent.action == "wear":
                        phrases[item.kind] = item.phrase or item.noun
                    else:
                        phrases.pop(item.kind, None)
                    result["scene_item"] = intent.action
            if self.appearance_policy.persists(item.kind):
                updated = AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))
                result["accessory_feedback"] = updated
                prompt["Subject"] = _without_repeated_sentences(
                    resolve_accessory_subject(str(prompt.get("Subject") or ""), updated)
                )
                if result.get("scene_item") == "wear":
                    prompt["Subject"] = _without_accessory_sentences(
                        str(prompt.get("Subject") or ""), item.kind
                    )
                held = result.get("item_feedback")
                if (
                    held is not None
                    and held.holding_subject
                    and noun_pattern(item.noun).search(held.holding_subject)
                ):  # noqa: E501
                    result["item_feedback"] = None
                if result.get("scene_item") in {"wear", "remove"} or (
                    result.get("scene_item") == "noop" and states.get(item.kind)
                ):  # noqa: E501
                    result["item_feedback"] = ItemFeedback(
                        holding_subject="", item=item_appearance(item)
                    )  # noqa: E501
                    prompt["Item"] = item_appearance(item)
            else:
                held = result.get("item_feedback")
                if (
                    held is not None
                    and held.holding_subject
                    and noun_pattern(item.noun).search(held.holding_subject)
                ):  # noqa: E501
                    result["item_feedback"] = None
        elif intent.action == "take" and not item.kind:
            prompt["Item"] = item_appearance(item)
            feedback = result.get("item_feedback")
            if feedback is not None and feedback.holding_subject:
                result["item_feedback"] = ItemFeedback(
                    holding_subject=feedback.holding_subject,
                    item=prompt["Item"],
                    reference_id=feedback.reference_id,
                )
            result["scene_item"] = "take"
        result["video_prompt"] = prompt
        return result

    def _plan_motion_turn(self, op, user_speech, video_prompt, current_visual):
        """(encoded plan, window seconds) for a classified move or camera move, or None."""

        from .motion.action_plan import extract_hold_seconds
        from .motion.motion_plan import (
            DEFAULT_CAMERA_SECONDS,
            DEFAULT_MOVE_SECONDS,
            encode_op,
            plan_motion,
        )

        base = str(op).partition(":")[0]
        moves = base.startswith("walk_")
        window = DEFAULT_MOVE_SECONDS if moves else DEFAULT_CAMERA_SECONDS
        explicit = extract_hold_seconds(user_speech)
        if explicit:
            window = max(window, explicit + 2.0)
        source = current_visual or self.baseline_document
        subject = re.sub(r"\(\d+\)\s*\([SDMH]\)\s*", "", str(source.get("Subject") or ""))
        plan = plan_motion(
            self.chat,
            str(user_speech),
            framing=str(source.get("Camera Language") or "")[:240],
            scene=str(source.get("Environment") or "")[:900],
            opening_state=" ".join(subject.split())[:700],
            duration=window,
            reveal_object=self._motion_plan_reveal_object,
            explicit_seconds=explicit,
        )
        if plan is None:
            return None
        return encode_op(plan), plan.duration

    def _generate_single_raw(
        self,
        user_speech,
        *,
        duration_source: str | None = None,
        mode=RecapMode.NORMAL,
        item_feedback=None,
        accessory_feedback=None,
        posture_state=None,
        expression_state=None,
        queue_snapshot: R2VReferenceQueueSnapshot | None = None,
        previous_action: str | None = None,
        on_subject_ready: Callable[[str | None], None] | None = None,
        on_performance_ready: Callable[[str | None], None] | None = None,
        on_emotion_ready: Callable[[str | None], None] | None = None,
        on_item_ready: Callable[[str | None], None] | None = None,
        body_state: str = "",
        camera_control: CameraControl | None = None,
        original_text: str | None = None,
    ):
        """Run the Subject stage followed concurrently by enabled Item, Performance, and Emotion stages
        with ``body_state``, filtering untrusted holds and raising ``RecapStageError`` on stage
        failure or timeout."""
        try:
            mode = RecapMode(mode)
        except ValueError as exc:
            raise ValueError(f"Unsupported Recap mode: {mode!r}") from exc

        overall_started = self._monotonic()
        original_user_speech = str(user_speech or "")
        if self._preserve_visual_context:
            queue_snapshot = self._resolve_r2v_queue(queue_snapshot)
        feedback = self._normalize_item_feedback(item_feedback)
        current_visual = self._current_visual_document(queue_snapshot, feedback)
        planning_visual = dict(current_visual or self.baseline_document)
        if feedback is not None and feedback.holding_subject:
            planning_visual["Subject"] = " ".join(
                part
                for part in (
                    planning_visual.get("Subject", ""),
                    feedback.holding_subject,
                )
                if part
            )
        pure_gesture = self._action_split_mode != "off" and bool(
            _deterministic_head_gesture(original_user_speech)
        )
        shot_result = (
            self.plan_shot(user_speech, current_prompt=planning_visual)
            if mode is RecapMode.NORMAL and not pure_gesture
            else ShotPlanningResult("disabled")
        )
        shot_plan = shot_result.plan
        if shot_plan is not None:
            user_speech = shot_plan.body_speech
        camera_intent = (
            resolve_camera_intent(user_speech)
            if self._camera_motion_enabled and mode is RecapMode.NORMAL
            else None
        )
        camera_callbacks = None
        if camera_intent is not None or (shot_plan is not None and shot_plan.has_clauses):
            camera_callbacks = (
                on_subject_ready,
                on_performance_ready,
                on_emotion_ready,
                on_item_ready,
            )
            on_subject_ready = None
            on_performance_ready = None
            on_emotion_ready = None
            on_item_ready = None
        if not self._preserve_visual_context:
            queue_snapshot = self._resolve_r2v_queue(queue_snapshot)
        previous_accessory_feedback = self._normalize_accessory_feedback(accessory_feedback)
        if previous_accessory_feedback is None and queue_snapshot is not None:
            previous_accessory_feedback = queue_snapshot.accessory_feedback
        appearance_policy = (
            queue_snapshot.appearance_policy
            if queue_snapshot is not None
            else self.appearance_policy
        )
        next_accessory_feedback = update_accessory_feedback(
            previous_accessory_feedback,
            original_user_speech,
            policy=appearance_policy,
        )
        normalized_posture = self._normalize_posture_state(posture_state)
        next_posture_state = update_body_posture(
            normalized_posture,
            str(user_speech or ""),
            baseline_text=baseline_pose_text(self.baseline_video_prompt),
        )
        utterance_named_posture = next_posture_state != (
            normalized_posture or BodyPostureState()
        )
        if queue_snapshot is not None:
            queue_snapshot = (
                replace(queue_snapshot, accessory_feedback=next_accessory_feedback)
                if self._preserve_visual_context
                else queue_snapshot.with_accessory_feedback(next_accessory_feedback)
            )
        baseline_segments, baseline_kinds = self.segs, self.kinds
        started = self._monotonic()
        executor = ThreadPoolExecutor(max_workers=4)
        image = self._read_reference_frame()
        user_speech, r2v_reference, intent_decision = self._route_r2v_turn(
            user_speech,
            queue_snapshot,
            original_text,
        )
        if (
            shot_plan is not None
            and shot_plan.ordered_body_speech
            and r2v_reference is None
            and not (queue_snapshot and queue_snapshot.layers)
        ):
            user_speech = shot_plan.ordered_body_speech
        motion_plan = plan_stateful_motion(
            original_user_speech,
            observe_scene(
                str(self.baseline_document.get("Subject") or ""),
                str(self.baseline_document.get("Environment") or ""),
                normalized_posture,
                feedback.holding_subject if feedback is not None else "",
                frame_seen=image is not None,
            ),
        )
        if motion_plan.user_note:
            user_speech = f"{motion_plan.user_note}\n{user_speech}"
        object_transition, initial_visual_props = self._object_reference_turn_context(
            r2v_reference,
            feedback,
        )
        subject_feedback = self._subject_feedback_for_reference(
            r2v_reference,
            feedback,
        )

        def timed_call(call, *args):
            result = call(*args)
            return self._monotonic(), result

        subject_future = executor.submit(
            timed_call,
            self._run_llm_subject,
            user_speech,
            subject_feedback,
            image,
            r2v_reference,
            initial_visual_props,
            queue_snapshot,
            body_state,
        )

        callback_lock = threading.Lock()
        callbacks_emitted = set()

        def emit_once(name, callback, value):
            if callback is None:
                return
            with callback_lock:
                if name in callbacks_emitted:
                    return
                callbacks_emitted.add(name)
            callback(value)

        def notify_when_done(
            name,
            future,
            callback,
            value_index,
            transform=None,
        ):
            def notify(done_future):
                try:
                    _completed_at, result = done_future.result()
                except Exception:  # noqa: BLE001
                    emit_once(name, callback, None)
                    return
                value = result[value_index]
                emit_once(name, callback, transform(value) if transform else value)

            future.add_done_callback(notify)

        committed_holding = feedback.holding_subject if feedback is not None else ""
        object_layers = (
            ()
            if queue_snapshot is None
            else tuple(
                layer
                for layer in (*queue_snapshot.layers, *queue_snapshot.held_over_layers)
                if layer.application_kind == "object"
            )
        )
        held_references = [
            (layer.reference.description, r2v_slot_occupied_hands(layer.semantic_slot))
            for layer in object_layers
        ]
        if r2v_reference is not None and r2v_reference.kind == "object":
            held_references.append((r2v_reference.description, frozenset()))
        held_before_turn = _held_items(
            committed_holding,
            str((current_visual or self.baseline_document).get("Subject") or ""),
            held_references,
        )
        reference_owns_holding = bool(held_references) or self._described_item_turn

        def review_subject(raw):
            return _review_subject_contract(
                raw,
                committed_holding=committed_holding,
                held=held_before_turn,
                reference_owns_holding=reference_owns_holding,
                user_speech=original_user_speech,
            )

        notify_when_done(
            "subject",
            subject_future,
            on_subject_ready,
            2,
            lambda raw: _authoritative_subject_callback_value(review_subject(raw).accepted),
        )

        def collect(name, future, deadline, callback):
            remaining = max(0.0, deadline - self._monotonic())
            try:
                _completed_at, result = future.result(timeout=remaining)
                return result, "completed", None
            except FutureTimeoutError:
                future.cancel()
                emit_once(name, callback, None)
                return None, "timeout", f"no answer within {remaining:.3g}s"
            except Exception as exc:  # noqa: BLE001
                emit_once(name, callback, None)
                return None, "failed", f"{type(exc).__name__}: {exc}"

        stage_outcomes: dict[str, tuple[str, str | None]] = {}

        def fail_request(stage, status, error):
            """Raise a visible failure; tail observers learn nothing was published."""
            executor.shutdown(wait=False, cancel_futures=True)
            for name, callback in (
                ("subject", on_subject_ready),
                ("item", on_item_ready),
                ("performance", on_performance_ready),
                ("emotion", on_emotion_ready),
            ):
                emit_once(name, callback, None)
            stage_outcomes[stage] = (status, error)
            raise RecapStageError(
                stage,
                status,
                sanitize_stage_errors({stage: error}).get(stage) if error else None,
                stage_status={name: outcome[0] for name, outcome in stage_outcomes.items()},
                stage_errors=sanitize_stage_errors(
                    {name: outcome[1] for name, outcome in stage_outcomes.items() if outcome[1]}
                ),
            )

        def collect_required(name, future, deadline, callback):
            result, status, error = collect(name, future, deadline, callback)
            if status in ("failed", "timeout"):
                fail_request(name, status, error)
            stage_outcomes[name] = (status, error)
            return result, status, error

        subject_result, subject_status, subject_error = collect_required(
            "subject", subject_future, started + self.subject_timeout_seconds, on_subject_ready
        )
        run_tails = True
        tail_subject = None
        rejected_subject_raw = None
        (
            edits,
            edit_tags,
            subject_raw,
            subject_elapsed,
            subject_usage,
            request_id,
        ) = subject_result
        review = review_subject(subject_raw)
        planning_raw = subject_raw
        if review.notes:
            rejected_subject_raw = subject_raw
            subject_error = review.diagnostic
            subject_raw = review.accepted
            edits, edit_tags = parse_edits(subject_raw)
        holding_frozen = review.frozen
        proposed_holding_subject = review.holding
        subject_has_valid_dynamic = bool(_model_dynamic_sentences(edits, edit_tags))
        if mode is RecapMode.FAREWELL:
            segments, changed = apply_edits_preserve(
                baseline_segments,
                edits,
                baseline_kinds,
                edit_tags,
            )
            tail_subject = subject_raw or None
        else:
            segments, changed, tail_subject, run_tails = self._plan_tail(
                edits,
                edit_tags,
                subject_raw or planning_raw,
                baseline_segments=baseline_segments,
                baseline_kinds=baseline_kinds,
            )

        has_authoritative_subject = bool(subject_raw and subject_has_valid_dynamic)
        discard_model_holding = bool(proposed_holding_subject and not has_authoritative_subject)
        if discard_model_holding:
            usable_edits = {key: value for key, value in edits.items() if edit_tags.get(key) != "H"}
            usable_tags = {key: tag for key, tag in edit_tags.items() if tag != "H"}
            if mode is RecapMode.FAREWELL:
                segments, changed = apply_edits_preserve(
                    baseline_segments,
                    usable_edits,
                    baseline_kinds,
                    usable_tags,
                )
            else:
                segments, changed, _ignored_tail_subject, _ignored_run_tails = self._plan_tail(
                    usable_edits,
                    usable_tags,
                    subject_raw,
                    baseline_segments=baseline_segments,
                    baseline_kinds=baseline_kinds,
                )
            proposed_holding_subject = ""

        previous_holding_subject = feedback.holding_subject if feedback is not None else ""
        continues_committed_snapshot = bool(
            previous_holding_subject
            and proposed_holding_subject
            and proposed_holding_subject == previous_holding_subject
        )
        if (
            r2v_reference is not None
            and r2v_reference.kind == "object"
            and has_authoritative_subject
            and proposed_holding_subject
        ):
            continues_committed_snapshot = False

        tail_started = self._monotonic()
        item_deadline = tail_started + self.item_timeout_seconds
        perf_deadline = tail_started + self.performance_timeout_seconds
        emo_deadline = tail_started + self.emotion_timeout_seconds
        perf_future = None
        emo_future = None
        item_future = None
        queue_owns_held_state = bool(
            queue_snapshot is not None
            and any(layer.application_kind == "object" for layer in queue_snapshot.layers)
        )

        def reconcile_performance(raw):
            if (
                mode is RecapMode.NORMAL
                and has_authoritative_subject
                and queue_snapshot is not None
            ):
                return recover_r2v_held_object_motion(
                    current_recap_request(original_user_speech),
                    _model_dynamic_sentences(edits, edit_tags),
                    raw,
                    queue_snapshot,
                )
            return raw

        def frozen_performance(text):
            """Strip sentences that move a retained held item from Performance text and return the
            filtered text and dropped sentence count."""

            if not (holding_frozen and text):
                return text, 0
            sentences = [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]
            kept = [part for part in sentences if not _moves_held_item(part, held_before_turn)]
            return " ".join(kept), len(sentences) - len(kept)

        def published_performance(raw):
            reconciled = reconcile_performance(raw)
            kept, dropped = frozen_performance(reconciled)
            return (kept or None) if dropped else reconciled

        run_performance = not (
            (holding_frozen and not has_authoritative_subject)
            or (
                not has_authoritative_subject
                and not queue_owns_held_state
                and feedback is not None
                and feedback.holding_subject
            )
        )
        fallback_item = ""
        if feedback is not None and (
            not has_authoritative_subject or continues_committed_snapshot or holding_frozen
        ):
            fallback_item = feedback.item
        if run_tails:
            stage_feedback = feedback if continues_committed_snapshot else None
            if not holding_frozen:
                item_future = executor.submit(
                    timed_call,
                    self._run_llm_item,
                    tail_subject,
                    user_speech,
                    stage_feedback,
                    r2v_reference,
                    initial_visual_props,
                    queue_snapshot,
                )
            if run_performance:
                perf_future = executor.submit(
                    timed_call,
                    self._run_llm_performance,
                    tail_subject,
                    user_speech,
                    image,
                    r2v_reference,
                    initial_visual_props,
                    queue_snapshot,
                    current_visual,
                    normalized_posture,
                    body_state,
                )
            emo_future = executor.submit(
                timed_call, self._run_llm_emotion, tail_subject, user_speech
            )
            if perf_future is not None:
                notify_when_done(
                    "performance", perf_future, on_performance_ready, 0, published_performance
                )
            notify_when_done("emotion", emo_future, on_emotion_ready, 0)
            item_has_holding = bool(proposed_holding_subject)

            def callback_item(raw):
                if not has_authoritative_subject:
                    return (feedback.item if feedback is not None else "") or "(none)"
                _public, held = _parse_item_channels(raw, has_holding=item_has_holding)
                if not proposed_holding_subject:
                    return "(none)"
                if continues_committed_snapshot and feedback is not None:
                    held = held or feedback.item
                return held or "(none)"

            if item_future is not None:
                notify_when_done(
                    "item",
                    item_future,
                    on_item_ready,
                    0,
                    callback_item,
                )

        if item_future is None:
            item, item_elapsed, item_usage = "", None, {}
            item_status, item_error = "skipped", None
            emit_once("item", on_item_ready, fallback_item or None)
        else:
            item_result, item_status, item_error = collect_required(
                "item",
                item_future,
                item_deadline,
                on_item_ready,
            )
            item, item_elapsed, item_usage = item_result
            if item.lower() == "(none)":
                item = ""

        recovered_held_motion = False
        recovered_held_clause = ""
        performance_plan_raw = ""
        if perf_future is None:
            performance, perf_elapsed, perf_usage = "", None, {}
            performance_status, performance_error = "skipped", None
            emit_once("performance", on_performance_ready, None)
        else:
            perf_result, performance_status, performance_error = collect_required(
                "performance",
                perf_future,
                perf_deadline,
                on_performance_ready,
            )
            performance, perf_elapsed, perf_usage = perf_result
            from .caption.vidu_prompt import blank_stage_answer

            if blank_stage_answer(performance):
                performance = ""
            reconciled = reconcile_performance(performance)
            if performance.lstrip().startswith(("{", "[", "```")) and reconciled != performance:
                performance_plan_raw = performance
            recovered_held_motion = reconciled != performance and not performance_plan_raw
            if recovered_held_motion:
                recovered_held_clause = reconcile_performance("")
            performance = reconciled
            kept_performance, dropped_sentences = frozen_performance(performance)
            if dropped_sentences:
                performance = kept_performance
                performance_error = (
                    f"dropped {dropped_sentences} sentence(s) that change a held item "
                    "the Subject keeps"
                )
                if not performance:
                    performance_status = "skipped"
                if not (recovered_held_clause and recovered_held_clause in performance):
                    recovered_held_motion, recovered_held_clause = False, ""

        if emo_future is None:
            emotion, emo_elapsed, emo_usage = "", None, {}
            emotion_status, emotion_error = "skipped", None
            emit_once("emotion", on_emotion_ready, None)
        else:
            emo_result, emotion_status, emotion_error = collect_required(
                "emotion",
                emo_future,
                emo_deadline,
                on_emotion_ready,
            )
            emotion, emo_elapsed, emo_usage = emo_result

        if not has_authoritative_subject and not emotion:
            expression_num = _expression_num(baseline_segments, baseline_kinds)
            if expression_num is not None:
                expression = baseline_segments[expression_num]
                if "expression" in expression.lower() or "expresses" in expression.lower():
                    segments[expression_num] = expression

        executor.shutdown(wait=False, cancel_futures=True)
        total_elapsed = self._monotonic() - overall_started

        planning_usage = shot_result.tokens

        stage_usages = (subject_usage, perf_usage, emo_usage, item_usage, planning_usage)
        total_prompt_tokens = sum(usage.get("prompt_tokens") or 0 for usage in stage_usages)
        total_completion_tokens = sum(
            usage.get("completion_tokens") or 0 for usage in stage_usages
        )
        planning_unclassified_tokens = max(
            0,
            (planning_usage.get("total_tokens") or 0)
            - (planning_usage.get("prompt_tokens") or 0)
            - (planning_usage.get("completion_tokens") or 0),
        )

        if not has_authoritative_subject or holding_frozen:
            next_feedback = feedback or ItemFeedback()
            public_item = next_feedback.item
            held_item = next_feedback.item
            holding_subject = next_feedback.holding_subject
            if holding_subject:
                segments = _append_feedback_holding(
                    segments,
                    baseline_segments,
                    baseline_kinds,
                    holding_subject,
                )
        else:
            _public_item, generated_held_item = _parse_item_channels(
                item,
                has_holding=bool(proposed_holding_subject),
            )

            if not proposed_holding_subject:
                holding_subject = ""
                held_item = ""
                public_item = ""
                next_feedback = ItemFeedback()
            else:
                holding_subject = proposed_holding_subject
                held_item = generated_held_item
                if continues_committed_snapshot and feedback is not None and not held_item:
                    held_item = feedback.item
                public_item = held_item
                next_feedback = ItemFeedback(
                    holding_subject=holding_subject,
                    item=held_item,
                )

        fallback_used = "held-reference-subject-motion" if recovered_held_motion else ""
        turn_fallback = (
            _deterministic_turn_fallback(user_speech) if mode is RecapMode.NORMAL else None
        )
        head_gesture = (
            _deterministic_head_gesture(user_speech)
            if mode is RecapMode.NORMAL
            and turn_fallback is None
            and self._action_split_mode != "off"  # noqa: E501
            else None
        )
        if head_gesture is not None:
            turn_fallback = head_gesture
        if turn_fallback is not None:
            turn_subject, performance = turn_fallback
            segments = _static_only(baseline_segments, baseline_kinds)
            turn_number = max(segments, default=0) + 1
            segments[turn_number] = turn_subject
            changed = [turn_number]
            fallback_used = (
                "deterministic-head-gesture" if head_gesture is not None else "deterministic-turn"
            )  # noqa: E501
            if next_feedback.holding_subject:
                segments = _append_feedback_holding(
                    segments,
                    baseline_segments,
                    baseline_kinds,
                    next_feedback.holding_subject,
                )

        stop_speech = (
            body_stop_fallback_text(original_user_speech)
            if self._shot_planning_enabled and shot_plan is None
            else user_speech
        )
        if (
            mode is RecapMode.NORMAL
            and camera_intent is None
            and _is_motion_stop_instruction(stop_speech)
        ):
            stop_request = current_recap_request(str(stop_speech or "")).strip()
            stop_match = _MOTION_STOP_INTENT_RE.search(stop_request)
            stop_hold = (
                _STOP_HOLD_SUFFIX_RE.fullmatch(
                    stop_request[stop_match.end() :].rstrip(".!?。！？").strip()
                )
                if stop_match is not None
                else None
            )
            segments = _static_only(baseline_segments, baseline_kinds)
            if stop_hold is not None:
                for number, text in baseline_segments.items():
                    contact = " ".join(
                        dict.fromkeys(
                            kept
                            for sentence in _LEGACY_SENTENCE_BOUNDARY.split(text)
                            for kept in (
                                current_static_visual_subject(sentence),
                                current_static_holding(sentence),
                            )
                            if kept
                        )
                    )
                    if number not in segments and contact:
                        segments[number] = contact
            stop_owner = _known_stop_hold_owner(baseline_segments, baseline_kinds)
            if (
                stop_hold is not None
                and stop_owner is not None
                and (stop_hold.group("gaze_cn") or stop_hold.group("gaze_en"))
            ):
                for number, text in list(segments.items()):
                    if baseline_kinds.get(number) == "S":
                        continue
                    kept = [
                        sentence
                        for sentence in _LEGACY_SENTENCE_BOUNDARY.split(text)
                        if not (
                            sentence.lower().startswith(f"{stop_owner} ")
                            and (
                                _FORWARD_EYE_GAZE.fullmatch(sentence)
                                or (_CURRENT_DIRECTIONAL_EYE_GAZE.fullmatch(sentence))
                            )
                        )
                    ]
                    if kept:
                        segments[number] = " ".join(kept)
                    else:
                        del segments[number]
            if stop_hold is not None and str(
                stop_hold.group("head_en") or ""
            ).lower().startswith("nodding"):
                for number, text in list(segments.items()):
                    if baseline_kinds.get(number) == "S":
                        continue
                    kept = []
                    for sentence in _LEGACY_SENTENCE_BOUNDARY.split(text):
                        nod = _NODDING_EXPRESSION.fullmatch(sentence)
                        if (
                            nod is not None
                            and _current_expression_sentence(nod["expression"])
                            and nod["owner"].lower() == stop_owner
                            and {"she": "her", "he": "his", "they": "their"}[nod["actor"].lower()]
                            == nod["owner"].lower()
                        ):
                            sentence = nod["expression"].rstrip(" ,.;") + "."
                        kept.append(sentence)
                    segments[number] = " ".join(kept)
            stop_number = max(segments, default=0) + 1
            head_scratch_stop = _is_head_scratch_stop_instruction(user_speech)
            if stop_hold is not None:
                still = (
                    "The head settles in its current position and stays still. "
                    if stop_hold.group("head_cn") or stop_hold.group("head_en")
                    else "The current movement settles and the character holds the pose steady. "
                )
                support = "The character maintains the current posture and supporting contacts."
                gaze = (
                    " The character keeps a steady gaze toward the camera."
                    if stop_hold.group("gaze_cn") or stop_hold.group("gaze_en")
                    else ""
                )
                stop_action = performance = still + support + gaze
                emotion = ""
                fallback_used = "deterministic-stop-hold"
            elif head_scratch_stop:
                stop_action = (
                    "The character's hand immediately leaves the outer temple and scalp, lowers "
                    "to its baseline resting hand position, and both hands remain still away from "
                    "the head and face."
                )
                performance = (
                    "The character begins with one hand raised against the outer temple and scalp. "
                    "The hand immediately leaves the outer temple and scalp and lowers in one "
                    "direct motion to the baseline resting hand position. The character ends with "
                    "both hands resting still at the sides, away from the head and face."
                )
            else:
                stop_action = (
                    "The character immediately lowers all active limbs to relaxed baseline "
                    "resting positions and holds a settled, still posture."
                )
                performance = (
                    "The character begins with one or more limbs still in motion. All active "
                    "limbs immediately return to relaxed baseline resting positions. The "
                    "character ends with every limb at rest and the whole body in a settled, "
                    "still posture."
                )
            segments[stop_number] = stop_action
            subject_raw = f"({stop_number})(D) {stop_action}"
            changed = [stop_number]
            next_feedback = feedback or ItemFeedback()
            public_item = next_feedback.item
            if next_feedback.holding_subject:
                segments = _append_feedback_holding(
                    segments,
                    baseline_segments,
                    baseline_kinds,
                    next_feedback.holding_subject,
                )

        if camera_intent is not None or (shot_plan is not None and shot_plan.shot_only):
            segments = {
                number: text
                for number, text in baseline_segments.items()
                if baseline_kinds.get(number) == "S"
            } or {1: "The character's appearance follows the input first frame."}
            next_feedback = feedback or ItemFeedback()
            public_item = next_feedback.item
            if next_feedback.holding_subject:
                segments = _append_feedback_holding(
                    segments, baseline_segments, baseline_kinds, next_feedback.holding_subject
                )
            state_visual = current_visual or self.baseline_document
            state_subject = state_visual.get("Subject", "")
            occupied_hands = set(
                side.casefold()
                for side in re.findall(
                    r"\b(left|right)\s+hand\b",
                    next_feedback.holding_subject,
                    re.I,
                )
            )
            if re.search(r"\bboth\s+hands\b", next_feedback.holding_subject, re.I):
                occupied_hands.update(("left", "right"))
            for stable_part in (
                current_static_visual_subject(
                    state_subject,
                    occupied_hands=occupied_hands,
                    exclude_occupied_contacts=True,
                ),
                current_static_holding(state_subject),
            ):
                if stable_part and stable_part not in segments.values():
                    segments[max(segments, default=0) + 1] = stable_part
            allowed = r2v_reference is None and not (queue_snapshot and queue_snapshot.layers)
            performance = (
                camera_performance(camera_intent) if allowed and camera_intent is not None else ""
            )
            performance_status = "completed" if allowed else "skipped"
            performance_error = None
            subject_raw = ""
            emotion = ""
            changed = []
            fallback_used = "camera-command" if allowed else "camera-reference-suppressed"

        if shot_plan is not None and shot_plan.has_clauses:
            allowed = r2v_reference is None and not (queue_snapshot and queue_snapshot.layers)
            if shot_plan.has_canonical_character:
                segments = _static_only(baseline_segments, baseline_kinds)
                changed = []
                canonical_subject_parts = []
                state_visual = current_visual or self.baseline_document
                if shot_plan.preserves_current_pose():
                    current_pose = current_static_visual_subject(
                        state_visual.get("Subject", ""),
                        occupied_hands=shot_plan.acting_sides(),
                        exclude_occupied_contacts=True,
                    )
                    if current_pose and current_pose not in segments.values():
                        segments[max(segments, default=0) + 1] = current_pose
                    current_holding = current_static_holding(state_visual.get("Subject", ""))
                    if current_holding and current_holding not in segments.values():
                        segments[max(segments, default=0) + 1] = current_holding
                action = shot_plan.character_track(displacement_allowed=allowed)
                if action:
                    number = max(segments, default=0) + 1
                    segments[number] = action
                    changed.append(number)
                    canonical_subject_parts.append(f"({number})(D) {action}")
                reference_owns_holding = bool(
                    (r2v_reference is not None and r2v_reference.kind == "object")
                    or (
                        queue_snapshot is not None
                        and any(
                            layer.application_kind == "object" for layer in queue_snapshot.layers
                        )
                    )
                )
                if not reference_owns_holding:
                    next_feedback = feedback or ItemFeedback()
                public_item = next_feedback.item
                subject_raw = "\n".join(canonical_subject_parts)
                if next_feedback.holding_subject:
                    holding_segments, holding_kinds = parse_marked(next_feedback.holding_subject)
                    holding_texts = [
                        text
                        for holding_number, text in holding_segments.items()
                        if holding_kinds.get(holding_number) == "H"
                    ]
                    segments = _append_feedback_holding(
                        segments,
                        baseline_segments,
                        baseline_kinds,
                        next_feedback.holding_subject,
                    )
                    if holding_texts:
                        holding_text = holding_texts[-1]
                        assigned_holding_number = next(
                            number
                            for number in sorted(segments, reverse=True)
                            if segments[number] == holding_text
                        )
                        subject_raw += f"\n({assigned_holding_number})(H) {holding_text}"
            else:
                displacement = shot_plan.displacement_subject() if allowed else ""
                if displacement:
                    number = max(segments, default=0) + 1
                    segments[number] = displacement
                    changed.append(number)
                    subject_raw = "\n".join(
                        part for part in (subject_raw, f"({number})(D) {displacement}") if part
                    )
            if allowed and shot_plan.performance():
                performance_status = "completed"
                performance_error = None
            fallback_used = "shot-plan" if allowed else "shot-reference-suppressed"

        previous_item = " ".join(str(getattr(feedback, "item", "") or "").split())
        appearance_sources = "\n".join(
            str((current_visual or self.baseline_document).get(key) or "")
            for key in ("Subject", "Environment")
        )
        grounded_item = public_item
        if " ".join(str(public_item or "").split()) != previous_item:
            grounded_item = ground_held_item_appearance(
                public_item,
                appearance_sources,
                str(getattr(next_feedback, "holding_subject", "") or ""),
            )
        if grounded_item != public_item and isinstance(next_feedback, ItemFeedback):
            next_feedback = replace(next_feedback, item=grounded_item)
        public_item = grounded_item
        item = public_item

        if motion_plan.leaves_support:
            performance = _prefix_performance(
                str(performance or ""), motion_plan.performance_prefix
            )
            next_posture_state = BodyPostureState()
        next_posture_state = confirm_body_posture(
            normalized_posture,
            next_posture_state,
            f"{subject_raw}\n{performance}",
        )
        rendered_dynamic = rendered_dynamic_text(subject_raw, performance)
        if accessory_request_text(original_user_speech):
            rendered_found, _rendered_phrases = rendered_accessory_transitions(
                rendered_dynamic, appearance_policy
            )
            rendered_kinds = set(rendered_found)
            next_accessory_feedback = _merge_accessory_feedback(
                next_accessory_feedback,
                infer_accessory_feedback_from_render(
                    previous_accessory_feedback,
                    subject_raw,
                    performance,
                    policy=appearance_policy,
                ),
                previous_accessory_feedback,
                rendered_kinds=rendered_kinds,
            )
        if not utterance_named_posture and posture_request_text(original_user_speech):
            next_posture_state = infer_body_posture_from_render(
                next_posture_state,
                rendered_dynamic,
                baseline_text=baseline_pose_text(self.baseline_video_prompt),
            )
        next_posture_state = commit_posture_support(
            normalized_posture,
            next_posture_state,
            f"{subject_raw}\n{performance}",
        )
        if not appearance_policy.persist_postures:
            next_posture_state = BodyPostureState()
        if (
            has_authoritative_subject
            and not holding_frozen
            and not next_feedback.holding_subject
        ):
            segments = _without_baseline_holding(segments, baseline_segments, baseline_kinds)
        subject = resolve_posture_subject(rebuild_clean(segments), next_posture_state)
        prompt_source = self.baseline_video_prompt if current_visual is None else current_visual
        if shot_plan is not None and shot_plan.has_clauses:
            shot_fields = normalize_shot_fields(
                shot_plan,
                subject=subject,
                body_performance=performance,
                emotion=emotion,
                holding_subject=next_feedback.holding_subject,
                held_item=next_feedback.item,
                source_environment=prompt_source.get("Environment", ""),
                source_camera_language=prompt_source.get("Camera Language", ""),
                camera_allowed=allowed,
            )
            subject = shot_fields.subject
            item = shot_fields.item
            emotion = shot_fields.emotion
            performance = shot_fields.performance
            if shot_plan.has_canonical_character:
                subject_status, subject_error = "completed", None
                performance_status, performance_error = "completed", None
                emotion_status, emotion_error = "completed", None
            prompt_source = {
                **prompt_source,
                "Environment": shot_fields.environment,
                "Camera Language": shot_fields.camera_language,
            }

        model_raw = subject_raw
        if item:
            model_raw += f"\n\n[ITEM]\n{item}"
        if emotion:
            model_raw += f"\n\n[EMOTION]\n{emotion}"
        if performance:
            model_raw += f"\n\n[PERFORMANCE]\n{performance}"

        performance = _gesture_keeps_occupied_hand(performance, held_before_turn)
        performance = without_unrequested_setdown(performance, original_user_speech)
        subject = without_unrequested_setdown(subject, original_user_speech)
        caption_emotion = emotion
        video_prompt = compose_video_prompt(
            prompt_source,
            subject,
            item=item,
            emotion=caption_emotion,
            performance=performance,
        )
        next_previous_action: str | None = None
        carried = previous_action if previous_action is not None else self._previous_action
        performed = str(performance or "").strip()
        held = bool(getattr(next_feedback, "holding_subject", None))
        if (
            carried
            and not _PREVIOUS_WAS_LOWERING.search(str(carried))
            and performed
            and not held
            and not performed.startswith(_REFERENCE_RELEASE)
            and not _LOWERING_PERFORMANCE.match(performed)
        ):
            video_prompt = {
                **video_prompt,
                "Performance": _with_arm_release(performed),
            }
        if previous_action is None and performed:
            next_previous_action = performed
        video_prompt = apply_reference_to_video_prompt(
            video_prompt,
            r2v_reference,
            object_transition=object_transition,
        )
        if queue_snapshot is not None and queue_snapshot.layers:
            preserve_camera_state = current_visual is not None and (
                camera_intent is not None or (shot_plan is not None and shot_plan.shot_only)
            )
            if preserve_camera_state:
                queue_snapshot = replace(
                    queue_snapshot,
                    active_prompt={**queue_snapshot.active_prompt, "Subject": subject},
                )
            video_prompt = queue_snapshot.compose_turn_prompt(video_prompt)
            if preserve_camera_state:
                assert current_visual is not None
                contacts = current_static_visual_subject(current_visual["Subject"])
                for sentence in re.split(r"(?<=[.!?])\s+", contacts):
                    if sentence and sentence not in video_prompt["Subject"]:
                        video_prompt["Subject"] += " " + sentence
        video_prompt = apply_active_accessory_state(
            video_prompt,
            next_accessory_feedback,
        )
        reference_active = bool(
            r2v_reference is not None or (queue_snapshot is not None and queue_snapshot.layers)
        )
        if shot_plan is not None and shot_plan.has_clauses and reference_active:
            reference_subject = video_prompt.get("Subject", "")
            if not shot_plan.has_canonical_character and not shot_plan.shot_only:
                reference_subject = subject
            final_subject = normalize_shot_subject(
                reference_subject, holding_subject=next_feedback.holding_subject
            )
            canonical_action = (
                shot_plan.character_track(displacement_allowed=False)
                if shot_plan.has_canonical_character
                else ""
            )
            if canonical_action and canonical_action.casefold() not in final_subject.casefold():
                final_subject = " ".join((final_subject, canonical_action)).strip()

            reference_performance = (
                "" if shot_plan.shot_only else video_prompt.get("Performance", "").strip()
            )
            canonical_performance = (
                normalize_shot_performance(shot_plan, "", camera_allowed=False)
                if shot_plan.has_canonical_character
                else ""
            )
            final_performance = reference_performance
            if (
                canonical_performance
                and canonical_performance.casefold() not in reference_performance.casefold()
            ):
                final_performance = " ".join(
                    part for part in (reference_performance, canonical_performance) if part
                )
            elif (
                not shot_plan.has_canonical_character
                and performance
                and performance.casefold() not in reference_performance.casefold()
            ):
                final_performance = " ".join(
                    part for part in (reference_performance, performance) if part
                )

            final_emotion = (
                shot_plan.character_emotion
                if shot_plan.has_canonical_character
                else emotion or video_prompt.get("Emotion", "").strip()
            )
            final_item = (
                video_prompt.get("Item", "").strip() if next_feedback.holding_subject else ""
            )
            video_prompt.update(
                Subject=final_subject,
                Performance=final_performance,
                Emotion=final_emotion,
                Item=final_item,
            )
            subject = final_subject
            performance = final_performance
            emotion = final_emotion
            item = final_item
        if camera_control is not None:
            camera_allowed = r2v_reference is None and not (
                queue_snapshot is not None and queue_snapshot.layers
            )
            video_prompt["Camera Language"] = camera_control.camera_language(
                video_prompt.get("Camera Language", "")
            )
            video_prompt["Performance"] = camera_control.performance(
                video_prompt.get("Performance", ""), camera_allowed=camera_allowed
            )
            hint = camera_control.subject_hint()
            if hint and hint.casefold() not in video_prompt.get("Subject", "").casefold():
                video_prompt["Subject"] = " ".join(
                    part for part in (video_prompt.get("Subject", ""), hint) if part
                )
            subject = video_prompt.get("Subject", subject)
            performance = video_prompt.get("Performance", performance)
        video_prompt = apply_body_posture(
            video_prompt,
            next_posture_state,
            transition=next_posture_state
            != (normalized_posture or BodyPostureState()),
        )
        if motion_plan.leaves_support:
            video_prompt = apply_motion_to_prompt(video_prompt, motion_plan)
            subject = str(video_prompt.get("Subject") or subject)
            performance = str(video_prompt.get("Performance") or performance)
        norm_expr = self._turn_expression_state(expression_state)
        video_prompt = apply_facial_expression(video_prompt, norm_expr)

        canonical_item = video_prompt.get("Item", "")
        canonical_reference_id = next_feedback.reference_id
        if (
            r2v_reference is not None
            and r2v_reference.kind == "object"
            and next_feedback.holding_subject
            and canonical_item
        ):
            canonical_reference_id = r2v_reference.id
        if not (queue_snapshot is not None and queue_snapshot.layers) and (
            canonical_item != item or canonical_reference_id != next_feedback.reference_id
        ):
            item = canonical_item
            next_feedback = ItemFeedback(
                holding_subject=next_feedback.holding_subject,
                item=item,
                reference_id=canonical_reference_id,
            )

        stage_status = {
            "subject": subject_status,
            "item": item_status,
            "performance": performance_status,
            "emotion": emotion_status,
        }
        stage_errors = sanitize_stage_errors(
            {
                name: error
                for name, error in (
                    ("subject", subject_error),
                    ("item", item_error),
                    ("performance", performance_error),
                    ("emotion", emotion_error),
                )
                if error is not None
            }
        )

        if camera_callbacks is not None:
            subject_callback = (
                subject if shot_plan is not None and not shot_plan.shot_only and subject else None
            )
            for callback, value in zip(
                camera_callbacks,
                (subject_callback, performance or None, emotion or None, item or "(none)"),
            ):
                if callback is not None:
                    callback(value)

        if next_previous_action is not None:
            self._previous_action = next_previous_action

        from .motion.motion_plan import is_camera_command

        camera_text = self._camera_clause(original_user_speech)
        camera_move_requested = self._motion_plan and camera_text is not None
        camera_source = camera_text or original_user_speech
        if not self._persona_shot_planning and (
            shot_plan is not None or self._motion_permissions.character_motion or camera_move_requested
        ):
            interface_op = classify_plan(shot_plan) if shot_plan is not None else None
            if interface_op is None and (self._motion_permissions.character_motion or camera_move_requested):
                interface_op = classify_spoken_move(camera_source)
                camera_needed = bool(interface_op) and ":" in str(interface_op)
                if (
                    camera_needed
                    and not self._motion_permissions.camera_motion
                    and not self._motion_plan
                ):
                    interface_op = None
            if (
                interface_op is None
                and self._motion_plan
                and is_camera_command(camera_source)
            ):
                interface_op = "camera"
            planned = None
            if interface_op and self._motion_plan:
                planned = self._plan_motion_turn(
                    str(interface_op), camera_source, video_prompt, current_visual
                )
            if planned is not None:
                interface_op, window = planned
                video_prompt = {**video_prompt, ACTION_HOLD_KEY: f"{window:g}"}
            elif camera_text and (self._tracking_walk or self._motion_plan):
                from .motion.action_plan import extract_hold_seconds
                from .motion.motion_plan import encode_op
                from .motion.walk import HOLD_SECONDS, tracking_walk_plan

                seconds = extract_hold_seconds(original_user_speech)
                walk_plan = tracking_walk_plan(
                    camera_text,
                    walk_seconds=max(4.0, seconds - HOLD_SECONDS) if seconds else None,
                )
                if walk_plan is not None:
                    interface_op = encode_op(walk_plan)
                    video_prompt = {**video_prompt, ACTION_HOLD_KEY: f"{walk_plan.duration:g}"}
            if interface_op == "camera":
                interface_op = None
            if interface_op:
                video_prompt = {**video_prompt, INTERFACE_OP_KEY: interface_op}

        if recovered_held_clause and queue_snapshot is not None:
            video_prompt = bind_r2v_held_motion(video_prompt, recovered_held_clause, queue_snapshot)

        if mode == RecapMode.NORMAL and duration_source is not None:
            hold = explicit_dance_hold_seconds(
                duration_source, str(video_prompt.get("Performance") or "")
            )
            if hold is not None:
                hold = max(
                    hold,
                    action_prompt_hold_seconds(
                        video_prompt,
                        transient_hold_seconds=appearance_policy.transient_hold_seconds,
                    ),
                )
                video_prompt = {**video_prompt, ACTION_HOLD_KEY: f"{hold:g}"}

        return {
            "shot_planning": shot_result.as_dict(),
            **({"performance_plan_raw": performance_plan_raw} if performance_plan_raw else {}),
            "video_prompt": video_prompt,
            "subject": subject,
            "subject_raw": subject_raw,
            **(
                {"rejected_subject_raw": sanitize_rejected_subject(rejected_subject_raw)}
                if rejected_subject_raw is not None
                else {}
            ),
            "performance": performance,
            "emotion": emotion,
            "item": item,
            "item_feedback": next_feedback,
            "accessory_feedback": next_accessory_feedback,
            "posture_state": next_posture_state,
            "expression_state": self._normalize_expression_state(expression_state),
            "subject_elapsed_seconds": (
                None if subject_elapsed is None else round(subject_elapsed, 3)
            ),
            "performance_elapsed_seconds": (
                None if perf_elapsed is None else round(perf_elapsed, 3)
            ),
            "emotion_elapsed_seconds": (None if emo_elapsed is None else round(emo_elapsed, 3)),
            "item_elapsed_seconds": (None if item_elapsed is None else round(item_elapsed, 3)),
            "stage_status": stage_status,
            "stage_errors": stage_errors,
            "changed_segments": changed,
            "model_raw": model_raw,
            "elapsed_seconds": round(total_elapsed, 3),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": (
                total_prompt_tokens + total_completion_tokens + planning_unclassified_tokens
            ),
            "request_id": request_id,
            "fallback_used": fallback_used,
            "r2v_reference_id": r2v_reference.id if r2v_reference is not None else None,
            "r2v_reference_kind": (
                intent_decision.reference_kind
                if intent_decision is not None
                else (r2v_reference.kind if r2v_reference is not None else None)
            ),
            "r2v_application_kind": (
                intent_decision.application_kind if intent_decision is not None else None
            ),
            "r2v_intent_source": (intent_decision.source if intent_decision is not None else None),
            "r2v_intent_status": (intent_decision.status if intent_decision is not None else None),
            "r2v_spoken_notice": (
                intent_decision.spoken_notice if intent_decision is not None else None
            ),
            "r2v_effective_action": (
                intent_decision.effective_action if intent_decision is not None else None
            ),
            "r2v_queue_revision": queue_snapshot.revision if queue_snapshot is not None else None,
            "r2v_source_reference_context": (
                r2v_source_reference_context(queue_snapshot) if queue_snapshot is not None else None
            ),
            "r2v_active_reference_ids": (
                list(queue_snapshot.reference_ids)
                if queue_snapshot is not None and queue_snapshot.layers
                else []
            ),
        }

    def _plan_tail(
        self,
        edits,
        edit_tags,
        subject_raw,
        *,
        baseline_segments=None,
        baseline_kinds=None,
    ):
        """Plan normal-mode tail execution from Subject output, returning ``(segments, changed,
        tail_subject, run_tails)`` for empty, static-only fallback, or valid dynamic Subject
        results."""
        baseline_segments = self.segs if baseline_segments is None else baseline_segments
        baseline_kinds = self.kinds if baseline_kinds is None else baseline_kinds
        if not subject_raw:
            return dict(baseline_segments), [], None, False

        model_dynamic = _model_dynamic_sentences(edits, edit_tags or {})
        segments, changed = apply_edits(
            baseline_segments,
            edits,
            baseline_kinds,
            edit_tags,
            single_dynamic_expression=True,
        )
        if not model_dynamic:
            return segments, changed, None, True
        return segments, changed, subject_raw, True

    @staticmethod
    def _normalize_item_feedback(item_feedback):
        if item_feedback is None or isinstance(item_feedback, ItemFeedback):
            return item_feedback
        if isinstance(item_feedback, str):
            return ItemFeedback(item=item_feedback)
        raise TypeError("item_feedback must be ItemFeedback, str, or None")

    @staticmethod
    def _normalize_accessory_feedback(accessory_feedback):
        if accessory_feedback is None or isinstance(accessory_feedback, AccessoryFeedback):
            return accessory_feedback
        raise TypeError("accessory_feedback must be AccessoryFeedback or None")

    @staticmethod
    def _normalize_posture_state(posture_state):
        if posture_state is None or isinstance(posture_state, BodyPostureState):
            return posture_state
        raise TypeError("posture_state must be BodyPostureState or None")

    @staticmethod
    def _normalize_expression_state(expression_state):
        if expression_state is None or isinstance(expression_state, FacialExpressionState):
            return expression_state
        raise TypeError("expression_state must be FacialExpressionState or None")

    def _default_action_open(self) -> bool:
        """Return whether the standing default action window is open for this turn and advance its turn
        counter."""
        turn = self._default_action_turn
        self._default_action_turn += 1
        self._default_action_window_open = self._default_action_timing.applies_on(turn)
        return self._default_action_window_open

    def _turn_subject_prompt(self) -> str:
        """Build the Subject system prompt for the current turn, omitting the default-action permission
        clause when the default-action window is closed."""
        if self._default_action_timing is None:
            return self._subject_prompt
        return (
            self._subject_prompt
            if self._default_action_open()
            else self._subject_prompt_without_default_action
        )

    def _turn_expression_state(self, expression_state):
        """Advance and evaluate the per-directive turn window for the active ``FacialExpressionState``,
        resetting the count only when the directive value changes."""
        state = self._normalize_expression_state(expression_state)
        if state is None or not state.active:
            self._expression_seen_state = state
            self._expression_turn = 0
            return state
        if state != self._expression_seen_state:
            self._expression_seen_state = state
            self._expression_turn = 0
        turn = self._expression_turn
        self._expression_turn += 1
        return state if state.timing.applies_on(turn) else FacialExpressionState()

    @staticmethod
    def _subject_placement_request(user_speech, r2v_queue):
        """Resolve the turn's object placement proposal from Subject against the placement table and
        queue invariants."""

        if r2v_queue is None:
            return None
        return r2v_placement_assignment_request(
            current_recap_request(str(user_speech or "")), r2v_queue.layers
        )

    def _run_llm_subject(
        self,
        user_speech,
        item_feedback=None,
        image=None,
        r2v_reference: R2VReference | None = None,
        initial_visual_props: str | None = None,
        r2v_queue: R2VReferenceQueueSnapshot | None = None,
        body_state: str = "",
    ):
        """First step: call the model to produce the current Subject and final held-object state."""
        subject_input = self.numbered
        if (
            r2v_reference is not None
            and r2v_reference.kind == "object"
            and initial_visual_props == ""
        ):
            subject_input = remove_initial_visual_props(subject_input)
        parts = [f"Subject:\n{subject_input}"]
        if r2v_reference is not None:
            parts.append(
                reference_stage_context(
                    r2v_reference,
                    "subject",
                    initial_visual_props=(
                        self._initial_visual_props
                        if initial_visual_props is None
                        else initial_visual_props
                    ),
                )
            )
        if r2v_queue is not None and r2v_queue.layers:
            parts.append(
                r2v_queue.stage_context(
                    "subject",
                )
            )
        holding = item_feedback.holding_subject if item_feedback is not None else ""
        previous_item = item_feedback.item if item_feedback is not None else ""
        parts.append(f"Previous Holding Subject:\n{holding or '(none)'}")
        parts.append(f"Previous Item:\n{previous_item or '(none)'}")
        if body_state:
            parts.append(_observed_body_state_context(body_state, stage="subject"))
        parts.append(f"User Speech:\n{user_speech}")
        if _SIMULTANEOUS.search(str(user_speech or "")):
            parts.append(_SIMULTANEOUS_NOTE)
        placement_request = self._subject_placement_request(user_speech, r2v_queue)
        if placement_request is not None:
            parts.append(placement_request.question)
        user_message = "\n\n".join(parts)
        messages = build_subject_messages(
            self._turn_subject_prompt(),
            user_message,
            image=image,
        )
        started = self._monotonic()
        content, usage, request_id = self.chat(
            messages,
            **({"max_tokens": _SUBJECT_WITH_PLACEMENT_TOKENS} if placement_request else {}),
        )

        def subject_text(content):
            raw = _strip_fences(content.strip())
            if placement_request is not None:
                raw, placement_reply = split_r2v_subject_placement(raw)
                if placement_reply:
                    adopt_r2v_placement_assignment(
                        placement_request,
                        placement_reply,
                        r2v_queue.layers if r2v_queue is not None else (),
                    )
            return raw

        raw = subject_text(content)
        edits, edit_tags = parse_edits(raw)
        elapsed = self._monotonic() - started
        return edits, edit_tags, raw, elapsed, usage, request_id

    def _run_llm_performance(
        self,
        subject_text,
        user_speech,
        image=None,
        r2v_reference: R2VReference | None = None,
        initial_visual_props: str | None = None,
        r2v_queue: R2VReferenceQueueSnapshot | None = None,
        current_visual: Mapping[str, str] | None = None,
        posture: BodyPostureState | None = None,
        body_state: str = "",
    ):
        """Use baseline context, an optional Subject, User Speech, and current visual state."""
        user_message = self._build_tail_user_message(
            subject_text,
            user_speech,
            r2v_reference=r2v_reference,
            stage="performance",
            initial_visual_props=initial_visual_props,
            r2v_queue=r2v_queue,
            current_visual=current_visual,
            posture=posture,
            body_state=body_state,
        )
        window_closed = (
            self._default_action_timing is not None and not self._default_action_window_open
        )
        system = (
            self._performance_prompt_without_default_action
            if window_closed
            else self._performance_prompt
        )
        messages = build_performance_messages(system, user_message, image=image)
        return self._chat_stage(messages)

    def _build_tail_user_message(
        self,
        subject_text,
        user_speech,
        *,
        r2v_reference: R2VReference | None = None,
        stage: str | None = None,
        initial_visual_props: str | None = None,
        r2v_queue: R2VReferenceQueueSnapshot | None = None,
        current_visual: Mapping[str, str] | None = None,
        posture: BodyPostureState | None = None,
        body_state: str = "",
    ):
        parts = []
        if self._static_baseline:
            parts.append(f"Character baseline:\n{self._static_baseline}")
        posture_sentence = _committed_posture_sentence(posture)
        if posture_sentence:
            parts.append(posture_sentence)
        current_subject = str((current_visual or {}).get("Subject") or "")
        if current_subject:
            parts.append(
                "Current static visual state (supplied context, not a new action):\n"
                + current_subject
            )
        environment = (
            self._environment if current_visual is None else current_visual.get("Environment", "")
        )
        if environment:
            parts.append(f"Environment:\n{environment}")
        if subject_text:
            parts.append(f"Subject sentences:\n{subject_text}")
        if r2v_reference is not None and stage is not None:
            parts.append(
                reference_stage_context(
                    r2v_reference,
                    stage,
                    initial_visual_props=(
                        self._initial_visual_props
                        if initial_visual_props is None
                        else initial_visual_props
                    ),
                )
            )
        if r2v_queue is not None and r2v_queue.layers and stage is not None:
            parts.append(
                r2v_queue.stage_context(
                    stage,
                )
            )
        if stage == "performance" and body_state:
            parts.append(_observed_body_state_context(body_state, stage="performance"))
        parts.append(f"User Speech:\n{user_speech}")
        if _SIMULTANEOUS.search(str(user_speech or "")):
            parts.append(_SIMULTANEOUS_NOTE)
        return "\n\n".join(parts)

    def _chat_stage(self, messages):
        """One tail-stage call: its stripped reply, elapsed seconds, and usage."""

        started = self._monotonic()
        content, usage, _ = self.chat(messages)
        elapsed = self._monotonic() - started
        return content.strip(), elapsed, usage

    def _run_llm_emotion(self, subject_text, user_speech):
        """Use baseline context, an optional Subject, and User Speech."""
        user_message = self._build_tail_user_message(subject_text, user_speech)
        messages = [
            {"role": "system", "content": self._emotion_prompt},
            {"role": "user", "content": user_message},
        ]
        return self._chat_stage(messages)

    def _run_llm_item(
        self,
        subject_text,
        user_speech,
        item_feedback=None,
        r2v_reference: R2VReference | None = None,
        initial_visual_props: str | None = None,
        r2v_queue: R2VReferenceQueueSnapshot | None = None,
    ):
        """Describe only physical objects authorized by the current Subject."""
        if not subject_text:
            return "(none)", 0.0, {}
        parts = []
        if item_feedback is not None:
            parts.append(f"Previous Item:\n{item_feedback.item or '(none)'}")
            parts.append(f"Previous Holding Subject:\n{item_feedback.holding_subject or '(none)'}")
        parts.append(
            self._build_tail_user_message(
                subject_text,
                user_speech,
                r2v_reference=r2v_reference,
                stage="item",
                initial_visual_props=initial_visual_props,
                r2v_queue=r2v_queue,
            )
        )
        user_message = "\n\n".join(parts)
        messages = [
            {"role": "system", "content": self._item_prompt},
            {"role": "user", "content": user_message},
        ]
        return self._chat_stage(messages)
