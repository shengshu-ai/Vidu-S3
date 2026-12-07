"""Vidu S3 RI2V caption encoding; the input first frame is separate from R1..Rn."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from ..state.accessories import AccessoryFeedback
from ..motion.action_catalog import _R2V_RECOMPOSE_BOILERPLATE
from ..motion.action_plan import ACTION_HOLD_KEY
from .entities import CaptionEntityMap
from .text import AVATAR_CAPTION, NO_OVERLAY_BODY, NONE_SECTION_BODY
from .field_roles import without_observed_head_tilt
from ..motion.interface_motion import INTERFACE_OP_KEY
from ..reference.placement_table import (
    r2v_object_placement,
    r2v_placement_contact,
    r2v_placement_scale,
    r2v_slot_occupied_hands,
)
from ..state.speech import SpeechPromptPhase

if TYPE_CHECKING:
    from ..reference.queue import (
        R2VReferenceLayer,
        R2VReferenceQueueSnapshot,
        R2VReferenceQueueState,
        R2VReferenceReplacement,
    )

R2VCaptionProfile = Literal["s3-ri2v"]

def validate_caption_window_seconds(value: object) -> float:
    """Validate the encoder's default local window, independent of action clocks."""

    message = "caption_window_seconds must be a finite number between 0.1 and 60"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(number) or not 0.1 <= number <= 60:
        raise ValueError(message)
    return number


_EXPLICIT_CAPTION_DURATION = re.compile(
    r"(?<![\w.])(?:\d+(?:\.\d+)?\s*[-–—]?\s*|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|half|a|an)(?:\s+|\s*[-–—]\s*))(?:seconds?|secs?|s|minutes?|mins?)(?!\w)",
    re.IGNORECASE,
)


_ORDINAL_SECOND_ENTITY = re.compile(
    r"(?:[-–—]\s*hand\b|\s+"
    r"(?:(?:wooden|standing|ceramic|glass|metal|small|large|blue|red|green|white|black)\s+)*"
    r"(?:tables?|lamps?|hands?|waves?|thoughts?|cups?|mugs?|bottles?|chairs?|"
    r"objects?|persons?|people|women|men|rings?|books?)\b)",
    re.I,
)


def _has_explicit_caption_duration(text: str) -> bool:
    for match in _EXPLICIT_CAPTION_DURATION.finditer(text):
        if re.fullmatch(r"a\s+second", match[0], re.I) and _ORDINAL_SECOND_ENTITY.match(
            text[match.end() :]
        ):
            continue
        return True
    return False


def _default_caption_window_seconds(
    prompt: Mapping[str, object], value: object
) -> float:
    """Keep existing explicit timing; only replace an untimed fallback window."""

    window = validate_caption_window_seconds(value)
    from ..motion.motion_plan import decode_op

    planned = decode_op(prompt.get(INTERFACE_OP_KEY))
    if planned is not None:
        return (
            planned.duration
        )
    if (
        ACTION_HOLD_KEY in prompt
        or prompt.get(INTERFACE_OP_KEY)
        or any(_has_explicit_caption_duration(str(text)) for text in prompt.values())
    ):
        return 5.0
    return window


INSTANT_SWAP_SECONDS = 0.5


def is_instant_swap(
    *,
    transition: bool,
    layers: Sequence[R2VReferenceLayer],
    previous_layers: Sequence[R2VReferenceLayer],
    appended_reference_ids: Sequence[str],
    removed_reference_ids: Sequence[str],
    departing_reference_ids: Sequence[str] = (),
    reference_replacements: Sequence[object] = (),
) -> bool:
    """Return True if the transition only swaps backgrounds and instant garments without object
    entries, object exits, or physical garment exchanges."""

    if not transition or departing_reference_ids or reference_replacements:
        return False
    changed = {*appended_reference_ids, *removed_reference_ids}
    if not changed:
        return False
    known = {layer.id: layer for layer in (*previous_layers, *layers)}
    for reference_id in changed:
        layer = known.get(reference_id)
        if layer is None:
            return False
        if layer.application_kind == "background":
            continue
        if (
            layer.application_kind == "garment"
            and layer.reference.garment_change_mode != "physical"
        ):
            continue
        return False
    return True


def validate_transition_budget(value: float | None) -> float | None:
    """Validate a local declared Prompt lifetime, never an inference completion receipt."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "transition_budget_seconds must be a positive finite number or None"
        )
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(
            "transition_budget_seconds must be a positive finite number or None"
        ) from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            "transition_budget_seconds must be a positive finite number or None"
        )
    return number


@dataclass(frozen=True)
class PreparedReferencePrompt:
    """One compilation supplies both the wire caption and its local action budget."""

    wire_prompt: Mapping[str, Any]
    transition_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "wire_prompt", MappingProxyType(dict(self.wire_prompt))
        )
        object.__setattr__(
            self,
            "transition_budget_seconds",
            validate_transition_budget(self.transition_budget_seconds),
        )


DEFAULT_R2V_CAPTION_PROFILE: R2VCaptionProfile = "s3-ri2v"
_CAPTION_TIME_RANGE = re.compile(
    r"(?<![\w.])(?P<start>\d+(?:\.\d+)?)\s*[-–—~～]\s*(?P<end>\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)(?!\w)",
    re.IGNORECASE,
)

_STILLNESS_LOCK = re.compile(
    r"\bmotionless\b|\bstay(?:s)?\s+crossed\b|\bremain(?:s)?\s+(?:completely\s+)?still\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")

_GAZE_DIRECTED = re.compile(
    r"\b(?:gaz(?:e|es|ing)|glanc\w*|stares?|staring|watch(?:es|ing)?|peer\w*|"
    r"look(?:s|ing)?\s+(?:at|toward|towards|to|down|up|away|aside|left|right|back|over|around|"
    r"into|past|through|straight|directly|forward|ahead)|"
    r"face[sd]?\s+away|turns?\s+(?:her|his|their|the)\s+(?:head|face)|back\s+view|"
    r"away\s+from\s+the\s+(?:camera|lens)|leaves?\s+the\s+camera|downcast)\b"
    r"|\b(?:clos\w+|shut\w*)\s+(?:her|his|their|both|the)?\s*eyes?\b|\beyes?\s+(?:closed|shut)\b",
    re.IGNORECASE,
)
_CAMERA_GAZE_SENTENCE = "<Subject1> looks directly toward the lens."


_SPEECH_TIMING_SENTENCE = re.compile(
    r"\bspeech\s+(?:continues|goes\s+on)\b"
    r"|\b(?:continues?|keeps?)\s+(?:to\s+)?(?:speak(?:ing)?|talk(?:ing)?)\b",
    re.IGNORECASE,
)


def _without_speech_timing_sentences(text: str) -> str:
    kept = [
        sentence
        for sentence in _SENTENCE_SPLIT.split(str(text or "").strip())
        if sentence and not _SPEECH_TIMING_SENTENCE.search(sentence)
    ]
    return " ".join(kept)


_SPEAKING_MOUTH_PARAGRAPH = (
    "While speaking, <Subject1>'s mouth opens naturally, narrows, and briefly closes. "
    "The lips occasionally round slightly or protrude gently, while the jaw rises and "
    "falls through a moderate range. These mouth shapes flow naturally into one another "
    "and remain clearly visible, without a fixed sequence, and the mouth does not stay "
    "frozen in a single shape."
)
_SPEAKING_BEAK_PARAGRAPH = (
    "While speaking, <Subject1>'s upper and lower beak open naturally, narrow, and briefly "
    "close through a moderate range. These changes flow naturally into one another and "
    "remain clearly visible, without a fixed sequence, and the beak does not stay frozen "
    "at a single opening angle."
)
_BEAK_SUBJECT = re.compile(r"\bbeaks?\b", re.IGNORECASE)
_SILENT_MOUTH_PARAGRAPH = (
    "When <Subject1> is not speaking, including pauses between sentences, the moment "
    "right after the last word, and while waiting, <Subject1>'s lips close and rest "
    "gently together in one closed, still shape, with the teeth hidden and the jaw "
    "relaxed. The mouth does not stay open, does not hang slightly apart, and does not "
    "keep moving without speech."
)
_SILENT_MOUTH_ACTION_PARAGRAPH = (
    "Apart from the described mouth action, when <Subject1> is not speaking, including "
    "pauses between sentences, the moment right after the last word, and while waiting, "
    "<Subject1>'s lips return to rest gently together in one closed, still shape, with the "
    "teeth hidden and the jaw relaxed. Outside that action, the mouth does not stay open, "
    "does not hang slightly apart, and does not keep moving without speech."
)
_STYLIZED_SILENT_MOUTH_PARAGRAPH = (
    "When <Subject1> is not speaking, including pauses between sentences, the moment "
    "right after the last word, and while waiting, <Subject1>'s mouth settles into its "
    "closed resting design and holds that shape still, with the teeth hidden. The mouth "
    "does not stay open and does not keep moving without speech."
)
_SMILE_EXPRESSION = re.compile(
    r"\b(?:smiles?|smiling|grins?|grinning|amused|playful|cheerful|beaming)\b",
    re.IGNORECASE,
)
_OPEN_SMILE_WORDING = re.compile(
    r"(?:,\s*|\s+)(?:with\s+)?(?:the\s+|her\s+|his\s+|their\s+)?mouth\s+open\b"
    r"|\bopen-mouthed\s+"
    r"|\bopen\s+smile\b",
    re.IGNORECASE,
)
_CLOSED_SMILE_SENTENCE = (
    "The smile stays closed, with the lips together and the teeth hidden. "
    "The smile does not open the mouth."
)
_VISIBLE_TEETH = re.compile(
    r"(?:\s*,\s*|\s+(?:and|with|while)\s+)?(?P<phrase>(?:(?:her|his|their|its|the)\s+)?(?:(?:upper|lower|front|white)\s+)?teeth\s+(?:(?:slightly|clearly|partly|partially)\s+)?(?:visible|showing|shown|bared|exposed)\b|(?:showing|baring|exposing|revealing)\s+(?:(?:her|his|their|its|the)\s+)?(?:(?:upper|lower|front|white)\s+)?teeth\b|\btoothy\s+)",
    re.IGNORECASE,
)
_NEGATED_TEETH = re.compile(r"(?:\b(?:without|no|not|never)\s*)$", re.IGNORECASE)


def _without_open_smile(text: str) -> str:
    """Drop "mouth open" from a smile so it is not replayed as an open mouth."""

    if not text or _SMILE_EXPRESSION.search(text) is None:
        return text
    return " ".join(_OPEN_SMILE_WORDING.sub(" ", text).split()).strip(" ,;")


def _closed_mouth_smile(text: str) -> str:
    """Append a closed-mouth, hidden-teeth smile constraint to text that bypasses the lip filter."""

    if not text or _SMILE_EXPRESSION.search(text) is None:
        return text
    closure = _CLOSED_SMILE_SENTENCE
    if closure.casefold() in text.casefold():
        return text
    cleaned = " ".join(_OPEN_SMILE_WORDING.sub(" ", text).split()).strip(" ,;")
    if not cleaned:
        cleaned = "A smile"
    if cleaned[-1] not in ".!?":
        cleaned += "."
    return f"{cleaned} {closure}"


def _without_visible_teeth(text: str) -> str:
    """Drop visible-teeth wording; "without showing teeth" stays."""

    kept: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(" ".join(text.split())):
        if not sentence:
            continue
        opens_with_teeth = False

        def drop(match: re.Match[str], sentence: str = sentence) -> str:
            nonlocal opens_with_teeth
            before = sentence[: match.start("phrase")]
            if _NEGATED_TEETH.search(before):
                return match.group(0)
            if not before.strip() and match.group("phrase")[:1].isascii():
                opens_with_teeth = True
            return ""

        stripped = _VISIBLE_TEETH.sub(drop, sentence)
        if not opens_with_teeth:
            kept.append(stripped)
    return " ".join(kept)


def _without_stillness_lock(text: str) -> str:
    """Drop stillness locks from the appearance line, keeping the rest."""

    kept: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if not _STILLNESS_LOCK.search(sentence):
            kept.append(sentence)
            continue
        clauses = [
            clause.strip(" ,;")
            for clause in re.split(r",\s*(?:and\s+)?|\s+and\s+", sentence)
            if clause.strip() and not _STILLNESS_LOCK.search(clause)
        ]
        if clauses:
            survivor = ", ".join(clauses)
            if survivor[-1] not in ".!?。！？":
                survivor += "."
            kept.append(survivor)
    return " ".join(kept).strip()


def parse_r2v_caption_profile(value: object) -> R2VCaptionProfile:
    """Normalize the caption profile."""

    profile = str(value or DEFAULT_R2V_CAPTION_PROFILE).strip().lower()
    if profile == DEFAULT_R2V_CAPTION_PROFILE:
        return DEFAULT_R2V_CAPTION_PROFILE  # type: ignore[return-value]
    raise ValueError(
        f"R2V caption profile must be {DEFAULT_R2V_CAPTION_PROFILE!r}; got {value!r}"
    )


def encode_r2v_departure_prompt(
    source: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    reference_ids: Sequence[str],
    *,
    speech_phase: SpeechPromptPhase | str,
    input_aspect_ratio: float | None = None,
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
) -> dict[str, Any]:
    """Render an object departure prompt while retaining active R images. This function is pure;
    callers must pop departed IDs and re-encode as settled after the exit window completes."""

    return dict(
        prepare_r2v_departure_prompt(
            source,
            reference_ids,
            speech_phase=speech_phase,
            input_aspect_ratio=input_aspect_ratio,
            caption_profile=caption_profile,
            caption_window_seconds=caption_window_seconds,
        ).wire_prompt
    )


def prepare_r2v_departure_prompt(
    source: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    reference_ids: Sequence[str],
    *,
    speech_phase: SpeechPromptPhase | str,
    input_aspect_ratio: float | None = None,
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
) -> PreparedReferencePrompt:
    """The departure wire plus the exit duration its media window must cover."""

    from ..reference.queue import (
        R2VReferenceQueueSnapshot,
        R2VReferenceQueueState,
        _free_hands_rest_seated,
    )

    if isinstance(source, R2VReferenceQueueState):
        source = source.snapshot()
    if not isinstance(source, R2VReferenceQueueSnapshot):
        raise TypeError("departure source must be a reference queue state or snapshot")
    if isinstance(reference_ids, (str, bytes)):
        raise ValueError("departure reference_ids must be a sequence of IDs")
    ids = tuple(reference_ids)
    if not ids or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("departure reference_ids must contain nonempty IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("departure reference_ids must be unique")
    active = {layer.id: layer for layer in source.layers}
    if any(
        item not in active or active[item].application_kind != "object" for item in ids
    ):
        raise ValueError("departure targets must be currently active object references")
    return prepare_s3_ri2v_caption(
        dict(source.active_prompt),
        layers=source.layers,
        accessory_feedback=source.accessory_feedback,
        speech_phase=speech_phase,
        transition=True,
        departing_reference_ids=ids,
        previous_layers=source.held_over_layers,
        held_over_reference_ids=tuple(layer.id for layer in source.held_over_layers),
        input_aspect_ratio=input_aspect_ratio,
        caption_window_seconds=caption_window_seconds,
        transition_source_prompt=dict(source.active_prompt),
        free_hand_seated=_free_hands_rest_seated(source),
    )


def encode_r2v_initial_prop_departure_prompt(
    source: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    *,
    speech_phase: SpeechPromptPhase | str,
    input_aspect_ratio: float | None = None,
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
) -> dict[str, Any]:
    """Render a prompt for initial first-frame handheld props departing before any R reference is
    added. This function is pure; callers must wait for the full exit window before adopting an
    empty-hands baseline."""

    from ..reference.queue import R2VReferenceQueueSnapshot, R2VReferenceQueueState
    from ..reference.references import extract_initial_visual_props
    from ..state.subject_roles import clean_subject_roles

    if isinstance(source, R2VReferenceQueueState):
        source = source.snapshot()
    if not isinstance(source, R2VReferenceQueueSnapshot):
        raise TypeError(
            "initial prop source must be a reference queue state or snapshot"
        )
    if source.revision or source.layers or source.held_over_layers:
        raise ValueError(
            "initial prop departure requires the initial state without active references"
        )
    props = extract_initial_visual_props(
        clean_subject_roles(str(source.initial_prompt.get("Subject") or ""))
    )
    if not props:
        raise ValueError("initial baseline contains no recognized handheld props")
    return compose_s3_ri2v_caption(
        dict(source.active_prompt),
        layers=(),
        accessory_feedback=source.accessory_feedback,
        speech_phase=speech_phase,
        transition=True,
        initial_prop_departure=props,
        input_aspect_ratio=input_aspect_ratio,
        caption_window_seconds=caption_window_seconds,
    )


_DISPLAY_SUPPORT_BODY = (
    r",?\s*\b(?:display(?:ed|ing)|shown|presented|mounted|hung)\b[^.;]{0,40}?"
    r"\b(?:on|from)\s+(?:a|an|the)\s+(?:mannequin|hanger|clothing rack|rack|dress form)\b"
)
_DISPLAY_SUPPORT = re.compile(_DISPLAY_SUPPORT_BODY, re.IGNORECASE)
_PACKSHOT_SETTING = re.compile(
    r"\b(?:stand(?:s|ing)?|sit(?:s|ting)?|rest(?:s|ing)?|plac(?:ed|ing)|position(?:ed|ing)|set|"
    r"display(?:ed|ing)|lean(?:s|ing)?|float(?:s|ing)?|isolated|shown)\b[^.;]{0,60}?"
    r"\b(?:on|against|in front of|over|upon)\s+(?:a|an|the)?\s*"
    r"(?:plain\s+|pure\s+|solid\s+|seamless\s+|clean\s+|neutral\s+|light\s+|white\s+|grey\s+|"
    r"gray\s+)*(?:white|grey|gray|neutral|plain|seamless|studio)\s*"
    r"(?:surface|background|backdrop|table|tabletop|floor|setting)\b|"
    r"\b(?:on|against)\s+(?:a|an|the)\s+(?:plain\s+|pure\s+|solid\s+)?white\s+(?:surface|background|backdrop)\b|"
    + _DISPLAY_SUPPORT_BODY,
    re.IGNORECASE,
)


def _without_display_support(description: object) -> str:
    """Drop a mannequin or hanger from a product photo without dropping the garment."""

    text = " ".join(str(description or "").split())
    cleaned = _DISPLAY_SUPPORT.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;])", r"\1", cleaned).strip(" ,;")
    return cleaned or text


def _without_packshot_setting(description: object) -> str:
    """The object's own appearance, without how the reference photo staged it."""

    text = " ".join(str(description or "").split())
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        cleaned = _PACKSHOT_SETTING.sub("", sentence)
        cleaned = re.sub(r"\s+,", ",", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
        if cleaned != sentence.strip():
            cleaned = re.sub(r"\s+(?:is|are|was|were)\s*\.$", ".", cleaned, flags=re.I)
            cleaned = cleaned.rstrip(".") + "." if len(cleaned) >= 12 else ""
        if cleaned:
            kept.append(cleaned)
    return " ".join(kept) or text


def _sentence(value: object) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text + "." if text and text[-1] not in ".!?。！？" else text


_FIELD_PASSIVE_BODY_POSE = re.compile(
    r"(?P<state>\b(?:head|chin|neck|torso|body|shoulders?|arms?|hands?|elbows?|"
    r"legs?|knees?|feet|foot)\s+(?:is|are|remains?|stays?)\s+"
    r"(?:(?:slightly|gently|partly|partially|fully|completely|already)\s+)?)"
    r"(?:tilted|bent|crossed|raised|lowered|extended|folded)\b",
    re.I,
)
_FIELD_FOREARM_GEOMETRY = re.compile(
    r"(?P<owner>her|his|their)\s+(?:anatomical\s+)?(?P<side>left|right)\s+forearm\s+"
    r"extends\s+(?:downward|upward|horizontally)\s+from\s+its\s+"
    r"(?:ruffled\s+)?sleeve\s+cuff\s+toward\s+(?P=owner)\s+(?P=side)\s+hand"
    r"(?:\s+near\s+(?P=owner)\s+(?:crossed\s+)?ankles)?[.!]?",
    re.I,
)
_FIELD_OBSERVED_HEAD_POSE = re.compile(
    r"(?:Her head is visibly tilted(?:, and she looks directly toward the lens)?|"
    r"His head is visibly tilted(?:, and he looks directly toward the lens)?|"
    r"Their head is visibly tilted(?:, and they look directly toward the lens)?)[.!]?",
    re.I,
)
_FIELD_SEATED_BODY_POSE = re.compile(
    r"(?:She is seated|He is seated|They are seated)"
    r"(?: on (?:the|a) (?:patterned |padded |wooden )?(?:rug|floor|cushion|chair|seat))?"
    r" with (?:her|his|their) (?:legs|ankles) crossed(?: in front of (?:her|him|them))?[.!]?",
    re.I,
)
_FIELD_FORWARD_GAZE = re.compile(
    r"(?P<owner>\b(?:her|his|their|its))\s+"
    r"(?P<color>(?:(?:dark|light|deep|bright|brown|blue|green|hazel|black|grey|gray|amber)\s+)*)"
    r"(?P<part>eyes|gaze)\s+"
    r"(?:look|looks|(?:are|is|remain|remains|stay|stays)\s+(?:directed|focused|fixed))\s+"
    r"(?:(?:directly|straight)\s+)?(?:forward|ahead)"
    r"(?:\s+(?:towards?|at|into)\s+(?:the\s+)?(?:camera|lens))?"
    r"(?=[.!?;]|$)",
    re.I,
)
_FIELD_LENS_GAZE = re.compile(
    r"(?:(?P<owner>\b(?:her|his|their|its))\s+"
    r"(?P<color>(?:(?:dark|light|deep|bright|brown|blue|green|hazel|black|grey|gray|amber)\s+)*)"
    r"(?P<part>eyes|gaze)\s+"
    r"(?:look|looks|(?:are|is|remain|remains|stay|stays)\s+(?:directed|focused|fixed))"
    r"|(?:\b(?:she|he|they|the character)|<Subject1>)\s+(?:is\s+|are\s+)?(?:looks?|looking))\s+"
    r"(?:(?:directly|straight)\s+)?(?:towards?|at|into)\s+(?:the\s+)?(?:lens|camera)"
    r"(?=[.!?;]|$)",
    re.I,
)
_FIELD_STABLE_EYE_STATE = re.compile(
    r"\b(?:eyes|eyelids|gaze)\s+(?:look(?:s)?(?=\s+(?:directly\s+)?"
    r"(?:at|towards?|down|up|away)\b)|"
    r"(?:are|is|remain|remains|stay|stays)\s+"
    r"(?:(?:half|partly|partially|fully|gently)[\s-]+)?"
    r"(?:closed|shut|downcast|directed|focused|fixed|averted))\b",
    re.I,
)
_FIELD_STABLE_PERSON_GAZE = re.compile(
    r"(?:\b(?:she|he|they|the character)|<Subject1>)\s+(?:(?:is|are)\s+)?"
    r"(?:look(?:s|ing)?|gaz(?:e|es|ing))(?=\s+(?:(?:directly|straight|steadily)\s+)?"
    r"(?:at|towards?|into|down|up|away)\b)"
    r"|(?:\b(?:she|he|they|the character)|<Subject1>)\s+watch(?:es)?\b",
    re.I,
)
_FIELD_GAZE_TARGET = re.compile(
    r"\b(?:look(?:s|ing)?|gaz(?:e|es|ing)|glanc(?:e|es|ing)|focus(?:es|ing)?)\s+(?:(?:directly|straight|softly|steadily|back)\s+)*(?:at|towards?|into|down(?:ward)?|up(?:ward)?|left|right|away|past|over|sideways|elsewhere)\b|(?:\b(?:she|he|they|the character)|<Subject1>)\s+(?:watch(?:es)?|observ(?:e|es)|examin(?:e|es)|stud(?:y|ies))\b|\b(?:eyes|gaze)\b[^.;]{0,55}\b(?:directed|focused|fixed|averted|downcast|tracking|following|settles|settling)\b|\bgaze\s+(?:is|remains?|stays?)\s+(?:on|towards?)\b",
    re.I,
)
_FIELD_GAZE_EXCEPTION = re.compile(
    r"\b(?:eyes|eyelids)\b[^.;]{0,30}\b(?:closed|shut|covered)\b|\b(?:clos(?:e|es|ing)|shut(?:s|ting)?|cover(?:s|ing)?)\b[^.;]{0,25}\beyes\b|\b(?:blink(?:s|ing)?|wink(?:s|ing)?)\b|\b(?:shift(?:s|ing)?|mov(?:e|es|ing)|lower(?:s|ing)?|rais(?:e|es|ing)|lift(?:s|ing)?|redirect(?:s|ing)?|avert(?:s|ing)?|turn(?:s|ing)?)\b[^.;]{0,25}\b(?:eyes|gaze)\b|\b(?:turn(?:s|ing)?|rotat(?:e|es|ing)|pivot(?:s|ing)?)\s+(?:(?:her|his|their|the|whole|entire)\s+)*(?:head|face|body|torso)\b|\b(?:head|face|body|torso)\b[^.;]{0,25}\b(?:turned|facing|faces|rotating)\b[^.;]{0,25}\b(?:left|right|away|side|back)\b|\b(?:side|back|rear)\s+(?:view|profile)\b",
    re.I,
)


def _field_has_gaze_direction(text: str, *, ignore_lens_default: bool = False) -> bool:
    """A requested target, closed eyes or body orientation owns its gaze."""

    from ..motion.action_catalog import contains_full_body_rotation

    without_default = _FIELD_FORWARD_GAZE.sub("", text)
    if ignore_lens_default:
        without_default = _FIELD_LENS_GAZE.sub("", without_default)
    return bool(
        _FIELD_GAZE_TARGET.search(without_default)
        or _FIELD_GAZE_EXCEPTION.search(without_default)
        or contains_full_body_rotation(without_default)
    )


def _field_forward_gaze(text: str, *, retire: bool = False) -> str:
    """Normalize only main-character gaze clauses; retain their eye appearance."""

    from .vidu_prompt import _SENTENCE_BOUNDARY

    sentences = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        timed_start = re.search(
            r"\b(?:begins?|starts?|initially|before)\b", sentence, re.I
        )

        def replace_gaze(
            match: re.Match[str], should_retire: bool = retire and not timed_start
        ) -> str:
            owner, color, part = (
                match["owner"],
                match["color"].strip(),
                match["part"].lower(),
            )
            if should_retire:
                return f"{owner} eyes are {color}" if part == "eyes" and color else ""
            if part == "gaze":
                return f"{owner} gaze is directed toward the lens"
            return f"{owner} {color + ' ' if color else ''}eyes look directly toward the lens"

        if retire and not timed_start:
            sentence = _FIELD_LENS_GAZE.sub(
                lambda match: (
                    f"{match['owner']} eyes are {match['color'].strip()}"
                    if match["part"] == "eyes" and match["color"].strip()
                    else ""
                ),
                sentence,
            )
        sentence = _FIELD_FORWARD_GAZE.sub(replace_gaze, sentence)
        sentence = re.sub(r",?\s+and\s*(?=[.!?;]|$)", "", sentence, flags=re.I)
        if sentence.strip(" .!?;"):
            sentences.append(sentence.strip())
    return " ".join(sentences)


_FIELD_STATIC_POSTURE = re.compile(
    r"(?:she|he|they|the character)\s+(?:is\s+|are\s+)?"
    r"(?:sits?|sitting|seated|stands?|standing|kneels?|kneeling|crouch(?:es|ing)|lies|lying)"
    r"(?:\s+(?:upright|cross-legged|straight|tall|still|low|comfortably|casually|relaxed))*"
    r"(?:\s+(?:on|in|at|beside|near|against|in\s+front\s+of|facing)\s+"
    r"(?:the|a|an|her|his|their)\s+[\w' -]{1,50}?)?"
    r"(?:,?\s+(?:her|his|their)\s+(?:torso|body|back|shoulders|upper\s+body)\s+"
    r"(?:(?:is|are)\s+)?(?:leaning|angled|tilted|bent)?\s*(?:slightly|gently|a\s+little)?\s*"
    r"(?:forward|back|backward|to\s+the\s+(?:left|right)))?[.!]?",
    re.IGNORECASE,
)


def _field_resolved_pose(subject_motion: str) -> str:
    """Keep supplied state, retiring explicit motion without consulting the first frame."""

    from .text import _EXPRESSION_ONLY
    from .vidu_prompt import _SENTENCE_BOUNDARY, _describes_subject_motion

    retained = []
    for sentence in _SENTENCE_BOUNDARY.split(
        without_observed_head_tilt(subject_motion)
    ):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _FIELD_LOCAL_HAND_ACTION.search(sentence):
            continue
        if _FIELD_STATIC_POSTURE.fullmatch(sentence):
            retained.append(sentence)
            continue
        probe = _FIELD_PASSIVE_BODY_POSE.sub(r"\g<state>still", sentence)
        if _FIELD_FOREARM_GEOMETRY.fullmatch(probe):
            probe = re.sub(r"\bextends\b", "spans", probe, flags=re.I)
        if _FIELD_OBSERVED_HEAD_POSE.fullmatch(probe):
            probe = re.sub(r"\btilted\b", "still", probe, flags=re.I)
        if _FIELD_SEATED_BODY_POSE.fullmatch(probe):
            probe = re.sub(r"\bcrossed\b", "still", probe, flags=re.I)
        probe = _FIELD_STABLE_EYE_STATE.sub("eyes remain still", probe)
        probe = _FIELD_STABLE_PERSON_GAZE.sub("the character is still", probe)
        if _EXPRESSION_ONLY.fullmatch(probe):
            probe = re.sub(r"\b(?:smile|grin)\b", "expression", probe, flags=re.I)
        if not _describes_subject_motion(probe):
            retained.append(sentence)
    return " ".join(retained)


_HIDDEN_HAND_CLAUSE = re.compile(
    r"(?P<link>,\s*(?:and\s+)?|\s+and\s+)?"
    r"(?P<owner>\b(?:her|his|their|its))\s+"
    r"(?:(?P<side>left|right|both)\s+)?"
    r"(?P<limbs>arms?(?:\s+and\s+hands?)?|hands?(?:\s+and\s+arms?)?)\s+"
    r"(?P<verb>is|are|remains?)\s+"
    r"(?P<state>not\s+visible(?:\s+in\s+(?:the\s+)?frame)?|"
    r"out\s+of\s+(?:the\s+)?(?:frame|view)|outside\s+(?:the\s+)?frame)"
    r"(?=[.!?]|$)",
    re.I,
)


def _without_superseded_hand_visibility(
    subject: str,
    visible_hands: set[str],
    *,
    actor_owner: str | None = None,
    preserve_arm_visibility: bool = False,
) -> str:
    """Retire a prior hidden-limb claim only where current placement makes it visible."""

    if not visible_hands:
        return subject

    def replace_hidden(match: re.Match[str]) -> str:
        if actor_owner is not None and match.group("owner").casefold() != actor_owner:
            return match.group()
        if (
            visible_hands != {"left", "right"}
            and not match.group("side")
            and not all(
                limb.casefold().endswith("s")
                for limb in match.group("limbs").split(" and ")
            )
        ):
            return match.group()
        side = (match.group("side") or "both").casefold()
        sides = {"left", "right"} if side == "both" else {side}
        if not sides & visible_hands:
            return match.group()
        remaining = sides - visible_hands
        if preserve_arm_visibility and re.search(
            r"\barms?\b", match.group("limbs"), re.I
        ):
            if not re.search(r"\bhands?\b", match.group("limbs"), re.I):
                return match.group()
            arm = re.search(r"\barms?\b", match.group("limbs"), re.I).group()
            plural_arm = arm.casefold().endswith("s")
            arm_verb = (
                ("remain" if plural_arm else "remains")
                if match.group("verb").casefold().startswith("remain")
                else ("are" if plural_arm else "is")
            )
            arm_side = f"{match.group('side')} " if match.group("side") else ""
            preserved = (
                f"{match.group('link') or ''}{match.group('owner')} "
                f"{arm_side}{arm} {arm_verb} {match.group('state')}"
            )
            if remaining:
                owner = match.group("owner").capitalize()
                hand_verb = (
                    "remains"
                    if match.group("verb").casefold().startswith("remain")
                    else "is"
                )
                preserved += f". {owner} {next(iter(remaining))} hand {hand_verb} {match.group('state')}"
            return preserved
        if not remaining:
            return ""
        limbs = re.sub(r"\b(arm|hand)s\b", r"\1", match.group("limbs"), flags=re.I)
        plural = " and " in limbs.casefold()
        verb = (
            ("remain" if plural else "remains")
            if match.group("verb").casefold().startswith("remain")
            else ("are" if plural else "is")
        )
        return (
            f"{match.group('link') or ''}{match.group('owner')} {next(iter(remaining))} "
            f"{limbs} {verb} {match.group('state')}"
        )

    parts = [
        _HIDDEN_HAND_CLAUSE.sub(replace_hidden, part)
        for part in _SENTENCE_SPLIT.split(subject)
    ]
    return " ".join(part.strip() for part in parts if part.strip(" .!?"))


def _ri2v_identifiers(
    text: str, image_subjects: Mapping[int, str] | CaptionEntityMap
) -> str:
    """Translate package-internal Image1 identity / Image2.. references once."""

    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return (
            "<Subject1>" if index == 1 else image_subjects.get(index - 1, "the target")
        )

    text = (
        image_subjects.rewrite_queue_images(text)
        if isinstance(image_subjects, CaptionEntityMap)
        else re.sub(r"<?Image(\d+)>?", replace, text)
    )
    text = text.replace("the exact <Subject1> subject", "<Subject1>")
    text = text.replace("The exact <Subject1> subject", "<Subject1>")
    text = text.replace("<Subject1> subject", "<Subject1>")
    return text


def _object_placement_caption(
    entity: str,
    slot: str | None,
    *,
    entering: bool = False,
) -> tuple[str, str]:
    """Return static placement and its separately scoped action-state description."""

    destination = _placement_destination(slot)
    contact = _placement_contact(slot)
    scale = r2v_placement_scale(slot)
    if slot in {"left-hand", "right-hand"}:
        scale += (
            ", with the object's longest side no greater than the length of that "
            "gripping hand and the object not spanning the torso"
        )
    caption = f"{entity} is {destination}, {scale}; {contact}."
    if slot in {"left-hand", "right-hand"}:
        caption = (
            caption.rstrip(".") + ". Exactly one instance exists, in that hand alone."
        )
    elif slot in {"hands", "both-hands"}:
        caption = (
            caption.rstrip(".") + ". Exactly one instance exists, in those hands alone."
        )
    if entering:
        return caption, f"By the end of this segment, {caption}"
    return caption, caption


_SUBJECT_SIDE_TO_FRAME_EDGE = {"left": "right", "right": "left"}


def _free_hand_rest(side: str, owner: str, *, seated: bool) -> str:
    """Generate the resting position description for a newly vacated hand based on whether the
    character is seated or standing."""

    if seated:
        return f"rests open, palm down, on {owner} {side} knee"
    return f"hangs naturally at {owner} {side} side"


def _both_free_hands_rest(owner: str, *, seated: bool) -> str:
    """Both emptied hands at rest, for the clear that takes the last held object away."""

    if seated:
        return f"Both of {owner} empty hands rest open, palms down, on {owner} knees."
    return f"Both of {owner} empty hands rest naturally at {owner} sides."


def _rest_possessive(subject: str) -> str:
    """Determine the possessive pronoun ('her', 'his', 'their', or '') for resting hands from the
    acting pronoun, possessive, or Subject description."""

    from ..state.subject_roles import clean_subject_roles
    from .vidu_prompt import _subject_pronouns

    text = clean_subject_roles(str(subject or ""))
    actors = {
        {"she": "her", "he": "his", "they": "their"}[match[1].casefold()]
        for match in re.finditer(r"\b(she|he|they)\b", text, re.I)
    }
    if len(actors) == 1:
        return next(iter(actors))
    if actors:
        return ""
    owners = {
        match[1].casefold() for match in re.finditer(r"\b(her|his|their)\b", text, re.I)
    }
    if len(owners) == 1:
        return next(iter(owners))
    if owners:
        return ""
    _, possessive = _subject_pronouns(text)
    return possessive if possessive in {"her", "his", "their"} else ""


_CLOSE_FRAMING_RE = re.compile(
    r"\b(?:close-?ups?|medium(?:[-\s]close)?|bust|upper[-\s]bod(?:y|ies)|half[-\s]bod(?:y|ies)|waist(?:-|\s)?up|head\s+and\s+shoulders|portraits?)\b",
    re.IGNORECASE,
)
_FULL_FRAMING_RE = re.compile(
    r"\b(?:full[-\s]bod(?:y|ies)|full[-\s]length|head[-\s]to[-\s](?:feet|toe|toes)|wide[-\s]shot|long\s+shot|establishing\s+shot)\b",
    re.IGNORECASE,
)
_CROPPED_LOWER_BODY_RE = re.compile(
    r"outside the crop|below the frame|out of frame|waist-up",
    re.IGNORECASE,
)
_VISIBLE_FLOOR_RE = re.compile(
    r"\bfloor\s+is\b|\bfloor\b[^.]{0,48}\b(?:visible|shown|in\s+view|in\s+the\s+frame)\b",
    re.IGNORECASE,
)
_FOOTWEAR_RE = re.compile(
    r"\b(?:high\s+heels?|heels?|shoes?|sneakers?|boots?|sandals?|loafers?|barefoot|feet)\b",
    re.IGNORECASE,
)
_ONLY_OWN_HANDS_STATE = "Only <Subject1>'s own hands are visible, and only those hands touch the held objects."


def _anatomical_placement_text(text: str) -> str:
    """Own the sided limbs in package placement templates, never rewrite source prose."""

    return re.sub(
        r"(?:(?:the|its|<Subject1>'s)\s+)?"
        r"(?P<pose>(?:(?:raised|open|upturned|flat|extended|bent)\s+)*)"
        r"(?:anatomical\s+)?"
        r"(?P<side>left|right)\s+(?P<part>hand|arm|palm|wrist|forearm|elbow|hip|knee|shoulder)\b",
        lambda match: (
            f"<Subject1>'s {match['pose']}anatomical {match['side']} {match['part']}"
        ),
        text,
    )


def _placement_destination(slot: str | None, *, positive: bool = False) -> str:
    if positive and slot == "on-surface":
        return "on the supporting surface in front of <Subject1>"
    text = r2v_object_placement(slot).destination.replace("its ", "<Subject1>'s ")
    return _anatomical_placement_text(text) if positive else text


def _placement_contact(slot: str | None) -> str:
    placement = r2v_object_placement(slot)
    return r2v_placement_contact(slot, visible=not placement.occluded)


def _occupied_hands(layers: Sequence[object]) -> frozenset[str]:
    occupied: set[str] = set()
    for layer in layers:
        if getattr(layer, "application_kind", None) != "object":
            continue
        occupied.update(r2v_slot_occupied_hands(getattr(layer, "semantic_slot", None)))
    return frozenset(occupied)


def _current_visual_grip_hands(prompt: Mapping[str, object]) -> frozenset[str]:
    """Reserve current native and filming grips, never restore initial props."""

    from ..reference.queue import _without_composed_queue_layers
    from ..reference.references import r2v_camera_holding_state, r2v_native_held_props

    support = {
        **prompt,
        "Subject": _without_composed_queue_layers(str(prompt.get("Subject") or "")),
    }
    hands = set(r2v_camera_holding_state(support).hands)
    for prop in r2v_native_held_props(support):
        hands.update(prop.hands)
    for side in re.findall(
        r"The [^.]{1,80}? from the first frame stays in the subject's (left|right|other) hand",
        support["Subject"],
    ):
        hands.update((side,) if side != "other" else ("left", "right"))
    return frozenset(hands)


def _entry_side(slot: str | None, occupied: frozenset[str]) -> str:
    """The hand that brings a new object in. The first free hand is the left."""

    hands = r2v_object_placement(slot).hands
    if len(hands) == 1:
        return next(iter(hands))
    if "left" not in occupied:
        return "left"
    if "right" not in occupied:
        return "right"
    return "left"


def _handheld_delivery_mode(
    camera_language: str, subject: str = "", scene: str = ""
) -> str:
    """Select 'reach' for close or half-body shots and 'handoff' for full-body shots away from frame
    edges, inferring full-body framing when both floor and footwear are visible."""

    camera = camera_language or ""
    scene_text = scene or ""
    if _CLOSE_FRAMING_RE.search(camera) or _CROPPED_LOWER_BODY_RE.search(
        f"{camera} {scene_text}"
    ):
        return "reach"
    if _FULL_FRAMING_RE.search(camera):
        return "handoff"
    if _VISIBLE_FLOOR_RE.search(scene_text) and _FOOTWEAR_RE.search(subject or ""):
        return "handoff"
    return "reach"


def _other_hand_clause(entity: str, side: str, occupied_hands: frozenset[str]) -> str:
    other = "right" if side == "left" else "left"
    if other in occupied_hands:
        return (
            f" The {other} hand keeps holding the object it already holds and does not "
            "reach outside the frame."
        )
    return f" The {other} hand stays down and does not take {entity}."


def _handheld_entry_action(
    entity: str,
    slot: str | None,
    *,
    occupied_hands: frozenset[str],
    delivery: str = "reach",
) -> str:
    """Format a handheld object entry action using the character's own hand for a reach or a temporary
    same-sized outside hand for a handoff, leaving already occupied hands unchanged."""

    placement = r2v_object_placement(slot)
    destination = _placement_destination(slot)
    actor = "No other person enters the frame."

    if placement.surface_borne:
        side = _entry_side(slot, occupied_hands)
        other = "right" if side == "left" else "left"
        occupied = (
            f" The {other} hand keeps holding the object it already holds and does not "
            "reach outside the frame."
            if other in occupied_hands
            else f" The {other} hand does not take {entity}."
        )
        return (
            f"<Subject1>'s {side} hand brings {entity} into view and places it {destination}. "
            "The object settles with its weight resting on the supporting surface. "
            f"{actor}{occupied}"
        )
    if delivery == "handoff":
        return _handheld_handoff_action(entity, slot, occupied_hands=occupied_hands)
    hands = placement.hands
    if hands == frozenset({"left", "right"}) and not (hands & occupied_hands):
        return (
            f"{entity} is already outside the frame by itself on <Subject1>'s left side, "
            "which is the right edge of the frame. Both of <Subject1>'s own hands reach "
            f"past that edge to secure {entity} off-screen, then draw it in through the "
            "right edge until both hands support it in front of the body. Both reaching "
            "hands stay attached to <Subject1>'s arms and stay the same size as each other. "
            + "No separate hand comes in from outside. " + actor
        )
    side = _entry_side(slot, occupied_hands)
    other = "right" if side == "left" else "left"
    other_clause = _other_hand_clause(entity, side, occupied_hands)
    frame = _SUBJECT_SIDE_TO_FRAME_EDGE[side]
    if not hands:
        settle = f"then places it {destination}"
    else:
        settle = (
            f"until that {side} hand supports it. {entity} ends in the {side} hand, "
            f"not the {other} hand"
        )
    return (
        f"{entity} is already outside the frame by itself on <Subject1>'s {side} side, "
        f"which is the {frame} edge of the frame. Only <Subject1>'s {side} hand reaches "
        f"past that edge to secure {entity} off-screen, then draws it in through the "
        f"{frame} edge {settle}.{other_clause} The reaching hand stays attached to "
        f"<Subject1>'s arm and is the same size as <Subject1>'s other hand. "
        + "No separate hand comes in from outside. " + actor
    )


def _handheld_handoff_action(
    entity: str,
    slot: str | None,
    *,
    occupied_hands: frozenset[str],
) -> str:
    """One same-sized outside hand passes the object, then leaves in this segment."""

    placement = r2v_object_placement(slot)
    hands = placement.hands
    if hands == frozenset({"left", "right"}) and not (hands & occupied_hands):
        return (
            f"{entity} is already outside the frame on <Subject1>'s left side, which is "
            "the right edge of the frame. One hand the same size as <Subject1>'s own hand, "
            f"not enlarged, comes in from the right edge only long enough to pass {entity} "
            "to both of <Subject1>'s hands. Both of <Subject1>'s hands take it and support "
            "it in front of the body. The object is no taller than one of "
            "<Subject1>'s hands and does not span the torso. That delivering hand "
            "withdraws out of view before the end of this segment. No other person "
            "stays in view."
        )
    side = _entry_side(slot, occupied_hands)
    frame = _SUBJECT_SIDE_TO_FRAME_EDGE[side]
    other = "right" if side == "left" else "left"
    other_clause = _other_hand_clause(entity, side, occupied_hands)
    return (
        f"{entity} is already outside the frame on <Subject1>'s {side} side, which is "
        f"the {frame} edge of the frame. One hand the same size as <Subject1>'s own "
        f"{side} hand, not enlarged, comes in from the {frame} edge only long enough to "
        f"pass {entity} into <Subject1>'s {side} hand. <Subject1>'s {side} hand takes "
        f"{entity} and supports it. {entity} is no taller than that hand and does not "
        f"span the torso. {entity} ends in the {side} hand, not the {other} hand."
        f"{other_clause} That delivering hand withdraws out of view before the end of "
        "this segment. No other person stays in view."
    )


def _held_object_exit_action(
    slot: str | None,
    body: str,
) -> str:
    """Describe a held object's outward departure on the holding hand's side and
    its resulting state outside the frame.
    """

    hands = r2v_object_placement(slot).hands
    if len(hands) == 1:
        side = next(iter(hands))
        edge = _SUBJECT_SIDE_TO_FRAME_EDGE[side]
        release = (
            f" <Subject1>'s {side} hand is the hand that carries it out. "
            f"The empty {side} hand returns into the frame"
            " and stays empty. "
        )
    else:
        edge = "right"
        release = " Both empty hands return into the frame and stay empty. "
    release += "The object does not come back into either hand."
    return (
        f"{body} continuously across the {edge} edge until it is completely outside the frame."
        f"{release}"
    )


_NEW_GRIP_VERB_RE = re.compile(
    r"\b(?:holds?|holding|grips?|gripping|grasps?|grasping|carr(?:y|ies|ying)|clutch(?:es|ing)?|"
    r"takes? out|pulls? out|picks? up|phone|smartphone|camera)\b",
    re.I,
)
_HAND_OF_SIDE_RE = re.compile(
    r"\b(?:in|with|using|into)\s+(?:her|his|their|the)\s+(left|right)\s+hand\b", re.I
)


def _empty_hands_without_new_grip(
    empty_hands: list[str], action_text: str
) -> list[str]:
    """Exclude hands that receive an object during the current action from empty-hand declarations."""

    taken = {
        side.casefold()
        for sentence in _sentences_of(action_text)
        if _NEW_GRIP_VERB_RE.search(sentence)
        for side in _HAND_OF_SIDE_RE.findall(sentence)
    }
    if not taken:
        return empty_hands
    out = []
    for entry in empty_hands:
        if entry.startswith("Both of <Subject1>'s hands are empty"):
            free = [side for side in ("left", "right") if side not in taken]
            out.extend(_empty_hand_states(frozenset(taken)) if free else [])
        else:
            match = re.match(r"<Subject1>'s (left|right) hand is empty", entry)
            if match and match.group(1) in taken:
                continue
            out.append(entry)
    return out


def _sentences_of(text: str) -> list[str]:
    return [
        part
        for part in re.split(r"(?<=[.!?])(?=\s|$)\s*", " ".join(str(text).split()))
        if part
    ]


def _empty_hand_states(occupied: frozenset[str]) -> list[str]:
    """Say a free hand is empty so a departed object cannot stay or walk back in."""

    free = [side for side in ("left", "right") if side not in occupied]
    if not free:
        return []
    if len(free) == 2:
        return [
            "Both of <Subject1>'s hands are empty. Neither hand is holding an object, "
            "and no handheld object is in the frame or coming back from outside it."
        ]
    side = free[0]
    return [
        f"<Subject1>'s {side} hand is empty and is not holding an object. "
        "No object comes back into that hand from outside the frame."
    ]


_REPLACEMENT_GARMENT_SLOTS = frozenset(
    {
        "upper-body-garment",
        "lower-body-garment",
        "full-body-garment",
        "outerwear",
        "footwear",
        "headwear",
    }
)
_WORN_ACCESSORY_SLOTS = frozenset(
    {
        "headwear",
        "eyewear",
        "face-mask",
        "watch",
        "necklace",
        "earrings",
        "bracelet",
        "ring",
        "hair-accessory",
        "gloves",
    }
)
_IDENTITY_CLOTHING_PRESERVED = (
    "<Subject1>: The input first frame supplies the identity, appearance, original "
    "clothing and accessories, which are preserved."
)
_IDENTITY_WITH_BACKGROUND = (
    "<Subject1>: The provided first frame supplies the identity, face, hairstyle, "
    "build, clothing and accessories."
)
_BACKGROUND_REPLACED = "The original setting in the person first frame is not retained."
_CLOTHING_SCENE_UNCHANGED = (
    "<Scene1>: The provided first frame supplies the setting, which stays unchanged."
)
_GARMENT_FULLY_PRESERVED = "fully_preserved for the current garment color, material, cut and visible design details."


def _clothing_retention_lead(slots: frozenset[str] | set[str]) -> str:
    """Generate the clothing-retention lead sentence based on which garment slots are being replaced."""

    slots = set(slots)
    if slots and slots <= {"upper-body-garment", "outerwear"}:
        kept = "accessories, and unreplaced lower-body clothing and footwear"
        replaced = "The replaced original clothing is no longer used."
        return (
            "<Subject1>: The provided first frame supplies the identity, face, hairstyle, "
            f"build, {kept}. {replaced}"
        )
    covers_upper = bool(
        slots & {"full-body-garment", "upper-body-garment", "outerwear"}
    )
    covers_lower = bool(slots & {"full-body-garment", "lower-body-garment"})
    covers_feet = "footwear" in slots
    covers_head = "headwear" in slots
    kept_parts = ["accessories"]
    if covers_upper or covers_lower:
        if not covers_upper:
            kept_parts.append("unreplaced upper-body clothing")
        if not covers_lower:
            kept_parts.append("unreplaced lower-body clothing")
        if not covers_feet:
            kept_parts.append("unreplaced footwear")
    else:
        kept_parts.append("clothing")
    replaced_parts: list[str] = []
    if covers_upper and covers_lower:
        replaced_parts.append("upper-body and lower-body clothing")
    elif covers_upper or covers_lower:
        replaced_parts.append("clothing" if covers_upper else "lower-body clothing")
    if covers_feet:
        replaced_parts.append("footwear")
    if covers_head:
        replaced_parts.append("headwear")
    if not replaced_parts:
        replaced_parts.append("clothing")
    if len(kept_parts) == 1:
        kept = kept_parts[0]
    elif len(kept_parts) == 2:
        kept = f"{kept_parts[0]} and {kept_parts[1]}"
    else:
        kept = ", ".join(kept_parts[:-1]) + f", and {kept_parts[-1]}"
    verb = "is" if len(replaced_parts) == 1 else "are"
    replaced = (
        "The replaced original "
        + " and ".join(replaced_parts)
        + f" {verb} no longer used."
    )
    return (
        "<Subject1>: The provided first frame supplies the identity, face, hairstyle, "
        f"build, {kept}. {replaced}"
    )


def _garment_reference_retention(image: str, slot: str | None) -> str:
    """Build the ``fully_preserved`` garment retention clause for clothes bench references, excluding
    aprons worn over existing clothing."""

    if slot == "apron":
        retention = (
            f"<Subject1>: {image} fully_preserved for this apron's color, material, "
            "cut and visible design details. It is worn over the existing clothing, "
            + "and that clothing stays visible where the apron does not cover it."
        )
    elif slot in _WORN_ACCESSORY_SLOTS:
        retention = (
            f"<Subject1>: {image} fully_preserved for this wearable's color, material, "
            "and visible design details. The product photo's support and backdrop stay out "
            "of the worn result. The clothing already on <Subject1> stays."
        )
    else:
        retention = (
            f"<Subject1>: {image} {_GARMENT_FULLY_PRESERVED} "
            "The product photo's support and backdrop stay out of the worn result."
        )
    return retention


_WORN_PLACEMENT = {
    "headwear": (
        " It sits on the top of <Subject1>'s head, the crown over the hair and the brim above the "
        "forehead, at natural worn scale; it is not held in a hand and not in front of the body."
    ),
    "eyewear": (
        " It sits on <Subject1>'s face, the bridge on the nose and the arms over the ears, at "
        "natural worn scale; it is not held in a hand."
    ),
}
_ACCESSORY_WORN_PLACE = {
    "headwear": (
        "on the top of <Subject1>'s head, the crown over the hair and the brim above the forehead"
    ),
    "eyewear": "on <Subject1>'s face, the bridge on the nose and the arms over the ears",
    "face-mask": "over <Subject1>'s face",
    "watch": "on <Subject1>'s wrist",
    "bracelet": "on <Subject1>'s wrist",
    "necklace": "around <Subject1>'s neck",
    "earrings": "on <Subject1>'s ears",
    "ring": "on <Subject1>'s finger",
    "hair-accessory": "in <Subject1>'s hair",
    "gloves": "on <Subject1>'s hands",
}


def _current_garment_clause(
    caption: str,
    image: str,
    slot: str | None,
    *,
    physical: bool,
) -> str:
    """Subject line in the clothes-bench order: garment, kept region, image."""

    if slot == "apron":
        role = (
            "Target apron after the exchange"
            if physical
            else "Apron worn over the existing clothing"
        )  # noqa: E501
        return f"{role}: {caption} Informed by {image}."
    if slot in _WORN_ACCESSORY_SLOTS:
        placed = _WORN_PLACEMENT.get(slot or "", "")
        return f"{_garment_role(slot)}: {caption}.{placed} Informed by {image}."
    label = "Target garment after the exchange" if physical else "Current garment"
    kept = ""
    if not physical and slot in {"upper-body-garment", "outerwear"}:
        kept = " Retained lower-body clothing and footwear continue from the provided first frame."
    placed = _WORN_PLACEMENT.get(slot or "", "")
    return f"{label}: {caption}.{kept}{placed} Informed by {image}."


def _background_reference_retention(image: str) -> str:
    """Background-bench scene line: the reference replaces the first-frame room."""

    replaced = _BACKGROUND_REPLACED
    return (
        f"<Scene1>: {image} fully_preserved for the current background design, "
        f"layout, structures and fixtures. {replaced}"
    )


def _garment_role(slot: str) -> str:
    return {
        "apron": "Apron worn over the existing clothing",
        "outerwear": "Current outer garment",
        "upper-body-garment": "Current upper-body garment",
        "lower-body-garment": "Current lower-body garment",
        "full-body-garment": "Current full-body garment",
        "footwear": "Current footwear",
        "headwear": "Current headwear",
        "eyewear": "Current eyewear",
        "shoulder-carry": "Bag worn on the shoulders",
    }.get(slot, "Current worn accessory")


def _accessory_worn_place(slot: str) -> str:
    return _ACCESSORY_WORN_PLACE.get(slot, "in its worn place on <Subject1>")


def _accessory_entry_action(slot: str, image: str, previous: str | None) -> str:
    """Put a hat or glasses on. The outfit already worn stays where it is."""

    role = _garment_role(slot).replace("Current ", "the current ")
    place = _accessory_worn_place(slot)
    noun = role.removeprefix("the current ")
    if previous:
        return (
            f"At the start of this segment, <Subject1> is wearing {previous}. Within about "
            f"0.5 seconds, at 0.5 seconds, that {noun} is replaced by {role} from {image}, "
            f"worn {place}, at natural worn scale. The clothing already on <Subject1> stays."
        )
    return (
        f"Within about 0.5 seconds, at 0.5 seconds, <Subject1> wears {role} from {image} "
        f"{place}, at natural worn scale. The clothing already on <Subject1> stays."
    )


def _physical_garment_exchange(slot: str) -> str:
    """Describe only the requested exchange, without inventing sleeves or fasteners."""

    if slot in _WORN_ACCESSORY_SLOTS:
        target = _garment_role(slot).lower().replace("current", "target", 1)
        return (
            f"<Subject1> puts on the {target} {_accessory_worn_place(slot)}, at natural worn "
            "scale. The clothing already on <Subject1> stays. It reaches that worn position "
            "by the end of this segment."
        )
    if slot == "apron":
        preparation = "<Subject1> keeps the underlying clothing worn"
        placement = "over the existing clothing"
        target = "target apron"
    else:
        target = _garment_role(slot).lower().replace("current", "target", 1)
        preparation = "<Subject1> takes off and sets aside the superseded wearable on that body area"
        placement = "on the matching body area"
    return (
        f"{preparation}, then physically puts on the {target} {placement}, "
        "using the garment's actual openings and adjusting only its depicted closures. "
        "The handling and fabric move continuously; the garment reaches its final worn "
        "position by the end of this segment."
    )


_POSTURE_WORDS = frozenset(
    {
        "a",
        "afterward",
        "afterwards",
        "again",
        "an",
        "and",
        "arm",
        "arms",
        "as",
        "at",
        "back",
        "be",
        "been",
        "being",
        "bent",
        "body",
        "both",
        "character",
        "chest",
        "close",
        "during",
        "elbow",
        "elbows",
        "extended",
        "facing",
        "finger",
        "fingers",
        "foot",
        "feet",
        "forearm",
        "forearms",
        "from",
        "gently",
        "hand",
        "hands",
        "he",
        "head",
        "her",
        "hip",
        "hips",
        "his",
        "hold",
        "holding",
        "holds",
        "in",
        "into",
        "inward",
        "is",
        "keep",
        "keeping",
        "keeps",
        "kept",
        "knee",
        "knees",
        "leg",
        "legs",
        "lower",
        "maintain",
        "maintained",
        "maintaining",
        "maintains",
        "naturally",
        "neck",
        "of",
        "on",
        "or",
        "outward",
        "palm",
        "palms",
        "pose",
        "position",
        "posture",
        "relaxed",
        "remain",
        "remained",
        "remaining",
        "remains",
        "she",
        "shoulder",
        "shoulders",
        "side",
        "sides",
        "slightly",
        "softly",
        "stable",
        "standing",
        "stay",
        "stayed",
        "staying",
        "stays",
        "steadily",
        "steady",
        "still",
        "straight",
        "the",
        "their",
        "they",
        "throughout",
        "to",
        "torso",
        "upper",
        "upright",
        "waist",
        "while",
        "with",
        "wrist",
        "wrists",
    }
)
_SUMMARY_MANNER_TAIL = re.compile(
    r",?\s+(?:with|while|as|keeping|maintaining)\b[^.;]*$",
    re.IGNORECASE,
)
_SUMMARY_PERSON = re.compile(
    r"^(?:the\s+character|she|he|they)\b\s*",
    re.IGNORECASE,
)
_STARTS = r"(?:the\s+character|she|he|they)\s+(?:begins|starts)"
_START_STATE_SENTENCE = re.compile(
    rf"^{_STARTS}(?!.*\b(?:then|before|until|as\s+(?:she|he|they))\b)"
    r"(?:\s+(?:in|from|with|facing|standing|seated|sitting|holding|looking|upright)\b[^;]*)?$",
    re.IGNORECASE,
)
_START_STATE_LEAD = re.compile(
    rf"^{_STARTS}\s+(?:in|from|with|facing|standing|seated|sitting|holding|looking|upright)\b[^;]*?"
    r"(?:\s+and\s+|,\s*then\s+(?:[a-z]+ly\s+)?|,\s+and\s+)"
    r"(?!(?:his|hers|theirs|its|this|these|those)\b)(?=[a-z]+s\b)",
    re.IGNORECASE,
)
_SUMMARY_LEADING_THEN = re.compile(r"^(?:then)\s*", re.IGNORECASE)
_TURN_RECOVERY = re.compile(
    r"^\s*(?:\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*s\s+)?"
    r"immediately finish or correct the current turn",
    re.IGNORECASE,
)
_SUMMARY_TIME_PREFIX = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*s\b[:,]?\s*", re.IGNORECASE
)  # noqa: E501
_SUMMARY_NOUN_PHRASE = re.compile(
    r"^(?:all|both|every|each|the|a|an|one|two|three)\s+\w+", re.IGNORECASE
)  # noqa: E501
_SUMMARY_POSSESSIVE = re.compile(r"^(?:her|his|their)\s+", re.IGNORECASE)
_START_GAZE_TARGET = re.compile(
    r"\b(?:gaze|eyes?|look(?:s|ing)?|focus(?:es|ing)?)\b[^.;]{0,120}"
    r"\b(?:at|on)\s+(?:the|an?)\s+(?!(?:object|thing)\b)[\w-]+",
    re.I,
)
_GAZE_CONTEXT_REFERENCE = re.compile(
    r"\b(?:this|that|the same)\s+(?:(?:downward|upward|steady)\s+)?(?:look|gaze|orientation)\b"
    r"|\b(?:look(?:s|ing)?|gaz(?:e|es|ing)|focus(?:es|ing)?)\s+"
    r"(?:(?:down|up)\s+)?(?:at|on)\s+(?:it|the object)\b",
    re.I,
)


def _gaze_start_context(
    sentences: Sequence[str], layers: Sequence[R2VReferenceLayer] = ()
) -> set[str]:
    """Retain a verified reference observation or a gaze needed by its successor."""

    from ..reference.queue import (
        _HEAD_REFERENCE_OBSERVATION_RE,
        _current_hand_gaze_context,
    )

    retained = {
        sentence
        for sentence, following in zip(sentences, sentences[1:])
        if _START_STATE_SENTENCE.match(sentence)
        and _START_GAZE_TARGET.search(sentence)
        and _GAZE_CONTEXT_REFERENCE.search(following)
    }
    for sentence in sentences:
        if not _HEAD_REFERENCE_OBSERVATION_RE.fullmatch(sentence):
            continue
        observed = _current_hand_gaze_context(sentence, layers)
        if (
            observed is not None
            and observed.authored == sentence
            and len(observed.action_bindings) == 1
        ):
            retained.add(sentence)
    return retained


def _summary_with_original_subjects(sentences: Sequence[str], subject: str) -> str:
    from .text import _tag_entities
    from .vidu_prompt import _subject_anchor

    body = _tag_entities(
        " ".join(_sentence(part) for part in sentences),
        anchor=_subject_anchor(subject) or "the character",
        scene="",
    )
    return _SUMMARY_POSSESSIVE.sub("<Subject1>'s ", body, count=1)


def _summary_content_words(text: str) -> list[str]:
    english = [
        word
        for word in re.findall(r"[A-Za-z]+", text)
        if word.lower() not in _POSTURE_WORDS
    ]
    return english


def _without_posture_tails(clause: str) -> str:
    """Drop a trailing posture hold, and keep a trailing clause that names an action."""

    while True:
        tail = _SUMMARY_MANNER_TAIL.search(clause)
        if tail is None or _summary_content_words(tail.group(0)):
            return clause.strip(" ,;，。.")
        clause = clause[: tail.start()].strip(" ,;，")


_HELD_NP_RE = re.compile(
    r"\b(?:holds?|holding|carr(?:y|ies|ying)|grips?|gripping|cradl(?:e|es|ing)|clutch(?:es|ing)?|"
    r"wears?|wearing)\s+(?:(?:a|an|the|some|one|her|his|their|its|a\s+pair\s+of|pair\s+of)\s+)*"
    r"(?P<np>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,4}?)"
    r"(?=\s+(?:with|overflowing|filled|containing|that|which|wrapped|in|on|at|close|against|before|"
    r"from|by|near|beside|toward|towards|over(?!-)|above|and|while)\b(?!-)|[.,;]|$)",
    re.IGNORECASE,
)


_NOT_AN_OBJECT_WORD = frozenset(
    {
        "white",
        "black",
        "red",
        "blue",
        "green",
        "gray",
        "grey",
        "yellow",
        "pink",
        "purple",
        "brown",
        "gold",
        "silver",  # noqa: E501
        "orange",
        "large",
        "small",
        "big",
        "little",
        "long",
        "short",
        "dark",
        "light",
        "bright",
        "clear",
        "new",
        "old",
    }  # noqa: E501
)


def _held_noun_phrase(subject: str) -> str:
    """ "She holds a Reaper Doll in both hands" -> "Reaper Doll" (the last hold in the Subject)."""

    found = ""
    for match in _HELD_NP_RE.finditer(subject):
        np = match.group("np").strip()
        lead = subject[max(0, match.start() - 8) : match.start()].casefold()
        if "as if" in lead:
            continue
        if np.casefold() not in {
            "hands",
            "hand",
            "it",
            "them",
            "her",
            "his",
            "a pose",
            "pose",
            "camera",
        }:  # noqa: E501
            if np.split()[-1].casefold() in _NOT_AN_OBJECT_WORD:
                continue
            found = np
    return found


_BODY_WORDS = frozenset(
    {
        "body",
        "hand",
        "hands",
        "arm",
        "arms",
        "head",
        "face",
        "chest",
        "eyes",
        "hair",
        "shoulder",
        "shoulders",
    }
)  # noqa: E501


def _tag_item_mentions(text: str, noun_phrase: str) -> str:
    """Name the declared object as <Subject2> in an action sentence."""

    if not text or not noun_phrase or "<Subject2>" in text:
        return text
    words = noun_phrase.split()
    head = words[-1]
    if head.casefold() in _BODY_WORDS:
        return text
    pattern = re.compile(
        rf"(?<![-\w])(?:the|a|an|her|his|their)\s+(?:[A-Za-z'-]+\s+){{0,2}}{re.escape(head)}s?\b(?!-)|(?<![-\w]){re.escape(noun_phrase)}s?\b(?!-)",
        re.IGNORECASE,
    )
    return pattern.sub("<Subject2>", text)


_MARKER_RE = re.compile(
    r"\(\s*[SDH]?\d+\s*\)\s*(?:\(\s*[SDH]\s*\))?|\(\s*[SDH]\d*\s*\)"
)
_THIRD_PERSON_VERB = re.compile(
    r"\b(?:twists?|takes?|lifts?|raises?|places?|puts?|opens?|unwraps?|pinches?|bites?|brings?|sets?|"
    r"turns?|pulls?|pushes?|lowers?|looks?|smiles?)\b",
    re.IGNORECASE,
)


_CARRY_VERB_RE = re.compile(
    r"\b(?:holds?|holding|carr(?:y|ies|ying)|grips?|gripping|cradl(?:e|es|ing)|clutch(?:es|ing)?)\b",
    re.IGNORECASE,
)


_CAMERA_POSE_RE = re.compile(
    r",?\s*with (?:her|his|their) (?:left|right) arm extended (?:slightly )?forward"
    r" as if holding a camera",
    re.IGNORECASE,
)


def _without_camera_pose(text: str) -> str:
    """A selfie baseline's "as if holding a camera" is a second claim about the gift's hand."""

    return _CAMERA_POSE_RE.sub("", text)


def _plain_subject_cleanup(subject: str, *, declared_item: bool) -> str:
    """Strip baseline numbering, duplicate hold sentences, and trailing turn actions from a plain I2V
    Subject line."""

    text = _MARKER_RE.sub("", subject)
    if not declared_item:
        return " ".join(text.split())
    text = _without_camera_pose(text)
    text = re.sub(
        r"(?<=[.!?])\s+(?:holds?|holding)\s+it\b[^.!?]*[.!?]?",
        "",
        " ".join(text.split()),
    )  # noqa: E501
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        if part.strip()
    ]  # noqa: E501
    out: list[str] = []
    seen_hold: set[str] = set()
    for sentence in sentences:
        if _CARRY_VERB_RE.search(sentence):
            match = _HELD_NP_RE.search(sentence)
            key = match.group("np").casefold() if match else sentence.casefold()
            if key in seen_hold:
                continue
            seen_hold.add(key)
            head, comma, tail = sentence.partition(",")
            if comma and _THIRD_PERSON_VERB.search(tail):
                sentence = head.rstrip(" ,") + "."
        out.append(sentence)
    return " ".join(out)


def _np_names_the_item(noun_phrase: str, description: str) -> bool:
    """Is "colorful candy" the candy jar? No: it is something she took out of it. "case of cash" is the briefcase."""  # noqa: E501

    clause = re.split(
        r"[.;:]|\b(?:with|that|which|overflowing|partially|wrapped|filled)\b|,",
        description.strip(),
        maxsplit=1,
    )[0]  # noqa: E501
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", clause)
    if not words:
        return True
    heads = {words[-1].lower()}
    if "of" in [w.lower() for w in words]:
        heads.add(words[[w.lower() for w in words].index("of") - 1].lower())

    def norm(w: str) -> str:
        w = w.lower()
        return w[:-1] if w.endswith("s") and len(w) > 3 else w

    heads = {norm(h) for h in heads}
    for word in re.findall(r"[A-Za-z]+", noun_phrase):
        w = norm(word)
        if len(w) >= 3 and w in heads:
            return True
        if len(w) >= 4 and any(w in h or h in w for h in heads if len(h) >= 4):
            return True
    return False


def _worn_sentence(*, during: bool) -> str:
    """Keep a worn object where the Subject line already places it, in affirmative phrasing."""

    lead = "Through all of this, " if during else ""
    return (
        f"{lead}<Subject2> remains on <Subject1> in the exact worn position described above, "
        "with the same shape, colors, and details."
    )


def _head_noun_of_description(description: str) -> str:
    """ "Dark purple classic Halloween witch hat. Soft plush ..." -> "hat"."""

    first = re.split(r"[.;:]", description.strip(), maxsplit=1)[0]
    first = re.split(
        r"\b(?:with|of|that|which|overflowing|partially|in|on|wrapped|filled|features?|has|have|is|are|made|matching|resembling)\b|,",
        first,
        maxsplit=1,
    )[0]  # noqa: E501
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", first)
    return words[-1] if words else ""


def _short_descriptor(description: str) -> str:
    """The object's first clause, for a parenthesis at its first mention: "(the dark purple ... witch hat)"."""  # noqa: E501

    first = re.split(r"(?<=[.!?])\s", " ".join(description.split()), maxsplit=1)[
        0
    ].rstrip(".")
    first = re.sub(r"^(?:an?|the)\s+", "", first, flags=re.IGNORECASE)
    first = first.split(";")[0].strip()
    words = first.split()
    if len(words) > 22:
        first = " ".join(words[:22]).rstrip(",;")
    return first[:1].lower() + first[1:] if first else ""


def _describe_first_mention(text: str, descriptor: str) -> str:
    """<Subject2> -> <Subject2> (the descriptor), once. The RI2V captions name an object this way."""  # noqa: E501

    if not descriptor or "<Subject2> (" in text:
        return text
    return text.replace("<Subject2>", f"<Subject2> (the {descriptor})", 1)


_SUBJECT2_RETENTION = (
    "<Subject2> is exactly the object described in its line above: it keeps that shape, those colors and "  # noqa: E501
    "every detail unchanged from the moment it appears until the end of the segment, stays clearly "
    "separate from <Subject1>'s clothing and body, and never merges with them."
)


_SUBJECT2_STAYS = (
    "<Subject2> stays exactly as described in its line above, with the same shape, colors and every "  # noqa: E501
    "detail, and it neither disappears nor changes nor merges with <Subject1>."
)
_TIMELINE_CLAUSE = re.compile(r"(?:^|;\s*)\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*s\s+")


def _timeline_summary(performance: str) -> str:
    """Condense a timestamped Performance description into a single chronological summary sentence with
    repeated cycles counted rather than repeated."""

    first = re.search(r"\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*s\s+", performance)
    if first is not None:
        performance = re.sub(
            r"\s*The character ends\b[^.]*\.\s*$", "", performance[first.start() :]
        )
    if len(_TIMELINE_CLAUSE.findall(performance)) < 2:
        return ""
    clauses = [
        c.strip(" .;") for c in _TIMELINE_CLAUSE.split(performance) if c.strip(" .;")
    ]
    cleaned = []
    for clause in clauses:
        clause = re.sub(
            r"^(?:the\s+character|she|he|they)\b\s*", "", clause, flags=re.IGNORECASE
        )
        clause = clause.strip()
        if cleaned and clause.startswith("'s "):
            clause = "the " + clause[3:]
        cleaned.append(clause)
    if not cleaned:
        return ""

    def key(clause: str) -> str:
        return re.sub(r"^(?:'s|the)\s+", "", clause)

    seen: dict[str, str] = {}
    for clause in cleaned:
        seen.setdefault(key(clause), clause)
    unique = list(seen.values())
    repeats = [key(c) for c in cleaned].count(key(cleaned[0]))
    body = ", then ".join(unique)
    if repeats > 1:
        body += f", repeated {'twice' if repeats == 2 else str(repeats) + ' times'}"
    joiner = "" if body.startswith("'s ") else " "
    return f"<Subject1>{joiner}{body}."


_SAME_OBJECT_SENTENCE = re.compile(
    r"^(?:<Subject2>|The\s+[\w\s-]+?)\s+is\s+the\s+same\s+single\b", re.IGNORECASE
)  # noqa: E501


def _summary_covers_the_action(
    performance: str, _subject: str, layers: Sequence[R2VReferenceLayer] = ()
) -> str:
    """Format the segment action as a single ``<Subject1>`` summary sentence for I2V/IT2AV, omitting
    passive pose-holding clauses while retaining active continuous clauses."""

    from .text import _EXPRESSION_ONLY
    from .vidu_prompt import _SENTENCE_BOUNDARY

    if _TURN_RECOVERY.match(performance):
        return (
            "<Subject1> finishes the turn and holds still, squarely facing the camera."
        )
    timed = _timeline_summary(performance)
    if timed:
        return timed
    performance = _SUMMARY_TIME_PREFIX.sub("", performance)
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(performance)
        if sentence.strip()
    ]
    if not sentences:
        return performance
    steady = [s for s in sentences if not _SAME_OBJECT_SENTENCE.match(s)]
    sentences = steady or sentences
    actions: list[str] = []
    manner: list[str] = []
    gaze_context = _gaze_start_context(sentences, layers)
    stripped = [
        s if s in gaze_context else _START_STATE_LEAD.sub("", s).strip()
        for s in sentences
    ]
    kept = [
        s
        for s in stripped
        if s and (s in gaze_context or not _START_STATE_SENTENCE.match(s))
    ]
    if kept:
        sentences = kept
    for sentence in sentences:
        if _EXPRESSION_ONLY.match(sentence):
            continue
        clause = _without_posture_tails(sentence.rstrip(".!?。！？"))
        if not clause:
            continue
        if _summary_content_words(clause):
            actions.append(clause)
        else:
            manner.append(clause)
    chosen = actions or manner or sentences[:1]
    if gaze_context:
        return _summary_with_original_subjects(chosen, _subject)
    clauses: list[str] = []
    for sentence in chosen:
        clause = _SUMMARY_PERSON.sub("", sentence).strip(" ,;。.")
        clause = _SUMMARY_LEADING_THEN.sub("", clause).strip(" ,;。.")
        if clause[:1].isupper():
            clause = clause[0].lower() + clause[1:]
        clause = re.sub(
            r"^within\s+(\d+(?:\.\d+)?)\s+seconds?,\s*(?:she|he|they|it|the character)\s+(.+)$",
            r"\2 within \1 seconds",
            clause,
            flags=re.IGNORECASE,
        )
        if clause:
            clauses.append(clause)
    if not clauses:
        return performance
    joiner = ", then "
    body = joiner.join(clauses)
    body = re.sub(r",\s+then\s+then\b", ", then", body, flags=re.IGNORECASE)
    if _SUMMARY_POSSESSIVE.match(body):
        return f"<Subject1>'s {_SUMMARY_POSSESSIVE.sub('', body, count=1)}."
    if _SUMMARY_NOUN_PHRASE.match(body):
        return f"<Subject1> settles as {body}."
    return f"<Subject1> {body}."


_FIELD_LOCAL_HAND_ACTION = re.compile(
    r"(?:^|[,;]\s*|\b(?:and|as|while|then)\s+)"
    r"(?:(?:she|he|they|the character)\s+(?:(?:is|are)\s+)?(?:[a-z]+ly\s+)?"
    r"snap(?:s|ping)?\s+(?:her|his|their)\s+fingers|"
    r"(?:her|his|their)\s+(?:anatomical\s+)?(?:(?:left|right|both)\s+)?fingers\s+"
    r"(?:(?:is|are)\s+)?(?:[a-z]+ly\s+)?snap(?:s|ping)?|"
    r"(?:(?:she|he|they|the character)|(?:her|his|their)\s+(?:anatomical\s+)?"
    r"(?:(?:left|right|both)\s+)?(?:hands?|fingers?))\s+"
    r"(?:(?:is|are)\s+)?(?:[a-z]+ly\s+)?(?:trace|traces|tracing)\s+(?:a|one)\s+circle)"
    r"(?:\s+(?:once|twice|\d+\s+times))?(?=[.!?,;]|\s+(?:and|as|while|then)\b|$)",
    re.I,
)


_SHOT_SIZE = re.compile(
    r"\b(?P<vertical>vertical\s+)?(?P<size>extreme close-up|medium close-up|medium full shot|"
    r"medium full|medium shot|medium|close-up|full shot|full-body|full|wide shot|wide|long shot)\b",
    re.IGNORECASE,
)


def _opening_shot_size(camera_language: str) -> str:
    """ "medium close-up", "full shot", ... or "" when the first frame names none."""

    match = _SHOT_SIZE.search(camera_language)
    if match is None:
        return ""
    size = match.group("size").lower()
    size = {
        "medium": "medium shot",
        "full": "full shot",
        "full-body": "full shot",
        "wide": "wide shot",
        "medium full": "medium full shot",
    }.get(size, size)
    return (match.group("vertical") or "").lower() + size


def _is_plain_i2v(
    *,
    layers,
    transition,
    appended_reference_ids,
    removed_reference_ids,
    previous_layers,
    held_over_reference_ids,
    reference_replacements,
    departing_reference_ids,
    initial_prop_departure,
) -> bool:
    """Return True if the segment is plain I2V with no active reference images, popped or replaced
    references, or departing first-frame props."""

    return not (
        layers
        or previous_layers
        or transition
        or appended_reference_ids
        or removed_reference_ids
        or held_over_reference_ids
        or reference_replacements
        or departing_reference_ids
        or initial_prop_departure
    )


def compose_s3_ri2v_caption(
    prompt: Mapping[str, object],
    *,
    layers: Sequence[R2VReferenceLayer],
    accessory_feedback: AccessoryFeedback,
    speech_phase: SpeechPromptPhase | str,
    transition: bool = False,
    appended_reference_ids: Sequence[str] = (),
    removed_reference_ids: Sequence[str] = (),
    previous_layers: Sequence[R2VReferenceLayer] = (),
    held_over_reference_ids: Sequence[str] = (),
    reference_replacements: Sequence[R2VReferenceReplacement] = (),
    departing_reference_ids: Sequence[str] = (),
    initial_prop_departure: str | None = None,
    neutral_body: bool = False,
    input_aspect_ratio: float | None = None,
    reference_history: bool = True,
    caption_window_seconds: float = 5.0,
) -> dict[str, Any]:
    """Compose the seven-section Vidu S3 RI2V caption with its local action timeline, labeling queued R
    images as ``ImageN`` while keeping ``Subject1`` and the original scene on Main I0."""

    return dict(
        prepare_s3_ri2v_caption(
            prompt,
            layers=layers,
            accessory_feedback=accessory_feedback,
            speech_phase=speech_phase,
            transition=transition,
            appended_reference_ids=appended_reference_ids,
            removed_reference_ids=removed_reference_ids,
            previous_layers=previous_layers,
            held_over_reference_ids=held_over_reference_ids,
            reference_replacements=reference_replacements,
            departing_reference_ids=departing_reference_ids,
            initial_prop_departure=initial_prop_departure,
            neutral_body=neutral_body,
            input_aspect_ratio=input_aspect_ratio,
            reference_history=reference_history,
            caption_window_seconds=caption_window_seconds,
        ).wire_prompt
    )


def _is_queue_guidance(text: str) -> bool:
    """Whether a composed Performance is the queue's own guidance, not a body action."""

    return bool(
        _R2V_RECOMPOSE_BOILERPLATE.search(text)
        or re.match(r"\s*establish and then maintain\b", text, re.I)
        or re.match(r"\s*isolate the exact image\d foreground subject", text, re.I)
    )


def prepare_s3_ri2v_caption(
    prompt: Mapping[str, object],
    *,
    layers: Sequence[R2VReferenceLayer],
    accessory_feedback: AccessoryFeedback,
    speech_phase: SpeechPromptPhase | str,
    transition: bool = False,
    appended_reference_ids: Sequence[str] = (),
    removed_reference_ids: Sequence[str] = (),
    previous_layers: Sequence[R2VReferenceLayer] = (),
    held_over_reference_ids: Sequence[str] = (),
    reference_replacements: Sequence[R2VReferenceReplacement] = (),
    departing_reference_ids: Sequence[str] = (),
    initial_prop_departure: str | None = None,
    neutral_body: bool = False,
    input_aspect_ratio: float | None = None,
    reference_history: bool = True,
    transition_source_prompt: Mapping[str, str] | None = None,
    garment_source_prompt: Mapping[str, str] | None = None,
    caption_window_seconds: float = 5.0,
    free_hand_seated: bool | None = None,
) -> PreparedReferencePrompt:
    """Compose the seven-section Vidu S3 RI2V caption with its local action timeline, labeling queued R
    images as ``ImageN`` while keeping ``Subject1`` and the original scene on Main I0. The
    ``free_hand_seated`` argument is a no-op retained for compatibility."""

    from ..engine import clean_marked_subject
    from ..reference.queue import (
        OPENING_OUTFIT_REFERENCE_ID,
        _compact_active_wire_subject,
        _held_over_layer_sentence,
        _lowered_clause_opener,
        _single_clause_description,
        _without_composed_queue_layers,
        _without_inlined_reference_description,
        is_r2v_reference_layer_visible,
        r2v_garment_reference_superseded,
        r2v_source_garment_description,
    )
    from ..reference.references import (
        extract_initial_visual_props,
        r2v_camera_holding_state,
        r2v_native_held_props,
        remove_initial_visual_props,
    )
    from .vidu_prompt import (
        _MOUTH_ACTION_TERMS,
        _STYLIZED_SUBJECT_TERMS,
        ACCESSORY_TRANSITION_KEY,
        _camera_move_lead,
        _split_unmarked_subject,
        _without_fixed_lip_state,
        _without_speaking_activity,
        blank_stage_answer,
        PreparedS3Prompt,
        pop_expression_requested,
    )

    window = 5.0
    if is_instant_swap(
        transition=transition,
        layers=layers,
        previous_layers=previous_layers,
        appended_reference_ids=appended_reference_ids,
        removed_reference_ids=removed_reference_ids,
        departing_reference_ids=departing_reference_ids,
        reference_replacements=reference_replacements,
    ):
        window = INSTANT_SWAP_SECONDS
    phase = SpeechPromptPhase(speech_phase)
    prompt, expression_requested = pop_expression_requested(dict(prompt))
    interface_op = str(prompt.pop(INTERFACE_OP_KEY, "") or "")
    plain_i2v = not reference_history and _is_plain_i2v(
        layers=layers,
        transition=transition,
        appended_reference_ids=appended_reference_ids,
        removed_reference_ids=removed_reference_ids,
        previous_layers=previous_layers,
        held_over_reference_ids=held_over_reference_ids,
        reference_replacements=reference_replacements,
        departing_reference_ids=departing_reference_ids,
        initial_prop_departure=initial_prop_departure,
    )

    def without_lips(value: str) -> str:
        return _without_fixed_lip_state(
            _without_visible_teeth(value), preserve_mouth_expression=expression_requested
        )

    visible = [
        layer
        for layer in layers
        if is_r2v_reference_layer_visible(layer, accessory_feedback)
    ]
    subject = str(prompt.get("Subject") or "")
    from ..reference.queue import GONE_PROP_SENTENCE_RE

    gone_states = [
        match.group(0).strip() for match in GONE_PROP_SENTENCE_RE.finditer(subject)
    ]
    subject = GONE_PROP_SENTENCE_RE.sub("", subject)
    if initial_prop_departure:
        subject = remove_initial_visual_props(subject)
    for previous in previous_layers:
        if previous.id in departing_reference_ids:
            subject = subject.replace(
                _sentence(_held_over_layer_sentence(previous)), ""
            )
    held_over_reference_ids = tuple(
        reference_id
        for reference_id in held_over_reference_ids
        if reference_id not in departing_reference_ids
    )
    subject = clean_marked_subject(subject)
    subject = _compact_active_wire_subject(_without_composed_queue_layers(subject))
    subject = without_lips(subject)
    static_subject, subject_motion = _split_unmarked_subject(subject)
    static_subject = _without_speech_timing_sentences(static_subject)
    subject_motion = _without_speech_timing_sentences(subject_motion)
    props = extract_initial_visual_props(subject_motion)
    if props and props not in static_subject:
        static_subject = f"{static_subject} {props}".strip()
    subject = static_subject or ("The character shown in the provided first frame.")
    background = next(
        (layer for layer in visible if layer.application_kind == "background"), None
    )
    carried_background = next(
        (
            layer
            for layer in reversed(previous_layers)
            if background is None
            and layer.application_kind == "background"
            and layer.id in held_over_reference_ids
        ),
        None,
    )
    scene_layer = background or carried_background
    scene = (
        scene_layer.reference.description
        if scene_layer is not None
        else str(
            (
                prompt.get("Environment")
                or ("The setting shown in the input first frame.")
            )
        )
    )
    image_indices = {layer.id: index for index, layer in enumerate(visible, start=1)}
    extra_entity_ids = tuple(
        dict.fromkeys(
            [
                *(
                    prior.id
                    for prior in previous_layers
                    if prior.id in held_over_reference_ids
                    and prior.id not in image_indices
                    and prior.application_kind != "background"
                ),
            ]
        )
    )
    # Validate queue and visible reference ids (raises on duplicates) before composing.
    CaptionEntityMap(layers, visible, extra_subject_keys=extra_entity_ids)
    object_subjects: dict[str, str] = {}
    for layer in visible:
        if layer.application_kind == "object":
            object_subjects[layer.id] = f"<Subject{len(object_subjects) + 2}>"
    image_subjects = {
        image_indices[layer.id]: (
            "<Scene1>"
            if layer.application_kind == "background"
            else object_subjects.get(layer.id, "the current garment")
        )
        for layer in visible
    }
    subject = _ri2v_identifiers(subject, image_subjects)
    source_lines = [
        f"<Image{image_indices[layer.id]}>: "
        + _sentence(
            _without_display_support(
                layer.reference.description
                if layer.application_kind == "object"
                else layer.reference.source_description or layer.reference.description
            )
        )
        for layer in visible
    ]
    source = "\n".join(source_lines) or "No reference image input."
    subject = _without_stillness_lock(subject) or subject
    if phase is SpeechPromptPhase.IDLE:
        subject = _closed_mouth_smile(
            subject,
        )
    plain_item = ""
    plain_item_np = ""
    plain_item_head = ""
    if plain_i2v:
        candidate = " ".join(str(prompt.get("Item") or "").split())
        if candidate.casefold() not in {"", "none", "(none)"}:
            plain_item = candidate
        subject = _plain_subject_cleanup(subject, declared_item=bool(plain_item))
    subjects = [f"<Subject1>: {_sentence(subject)}"]
    if plain_item:
        plain_item_np = _held_noun_phrase(subject)
        if plain_item_np and not _np_names_the_item(plain_item_np, plain_item):
            plain_item_np = ""
        plain_item_head = _head_noun_of_description(plain_item)
        subjects.append(f"<Subject2>: {_sentence(plain_item)}")
        if plain_item_np:
            subjects[0] = " ".join(
                _tag_item_mentions(sentence, plain_item_np)
                if re.search(
                    r"\b(?:holds?|holding|carr(?:y|ies)|grips?|cradl\w+|clutch\w*)\b",
                    sentence,
                    re.IGNORECASE,
                )  # noqa: E501
                and not re.search(r"\bwear", sentence, re.IGNORECASE)
                else sentence
                for sentence in re.split(r"(?<=[.!?])\s+", subjects[0])
            )
    retention = [_IDENTITY_CLOTHING_PRESERVED]
    replacement_slots = {
        layer.semantic_slot
        for layer in (
            *visible,
            *(
                layer
                for layer in previous_layers
                if layer.id in held_over_reference_ids
            ),
        )
        if layer.application_kind == "garment"
        and layer.semantic_slot in _REPLACEMENT_GARMENT_SLOTS
    }
    if replacement_slots:
        retention[0] = _clothing_retention_lead(
            replacement_slots,
        )
    elif background is not None or carried_background is not None:
        retention[0] = _IDENTITY_WITH_BACKGROUND
    states: list[str] = []
    transition_actions: list[str] = []
    summary_actions: list[str] = []

    def add_action(detail: str, summary: str | None = None) -> None:
        transition_actions.append(detail)
        summary_actions.append(detail if summary is None else summary)

    garments: list[str] = []
    if initial_prop_departure:
        subjects.append(
            "Source-frame handheld props before exit: "
            + _sentence(initial_prop_departure)
        )
        retention.append(
            "The provided first frame supplies the initial handheld props and their appearance "
            "until they leave. The person, clothing, accessories and background "
            "remain continuous."
        )
        add_action(
            "<Subject1> physically lowers every source-frame handheld prop completely below "
            "the frame, one after another, and sets the props down outside the frame. "
            "The props keep their source-frame shapes and materials while moving. "
            "<Subject1> then returns both empty hands to a relaxed visible position "
            "while remaining in view.",
        )
        states.append(
            "By the end of this segment, all initial handheld props are outside the frame and "
            "both hands are empty. <Subject1> remains in view with the same identity, clothing "
            "and accessories; the original background remains unchanged.")
    replacement_sources = {
        item.previous_reference_id for item in reference_replacements
    }
    replacements = {item.reference_id: item for item in reference_replacements}
    for previous in previous_layers:
        if (
            not transition
            or previous.id not in removed_reference_ids
            or previous.id in appended_reference_ids
            or previous.id in held_over_reference_ids
            or previous.id in replacement_sources
        ):
            continue
        if previous.application_kind == "object":
            description = (previous.reference.description).rstrip(". ")
            clause = _single_clause_description(description)
            if clause == description:
                departing_object = f"the previously displayed object, {_lowered_clause_opener(description)},"
                tail = ""
            else:
                departing_object = "the previously displayed object"
                tail = f" The departing object is {_lowered_clause_opener(clause)}."
            body = f"<Subject1> carries {departing_object}"
            add_action(
                _held_object_exit_action(
                    previous.semantic_slot,
                    body,
                )
                + tail,
            )
        elif previous.application_kind == "garment" and not any(
            layer.application_kind == "garment"
            and layer.id in appended_reference_ids
            and layer.reference.garment_change_mode == "physical"
            for layer in visible
        ):
            states.append(
                "The previous wearable is removed; the current clothing described above "
                "is visible from the first frame of this segment.")
    for layer in visible:
        index = image_indices[layer.id]
        image = f"<Image{index}>"
        caption = _sentence(
            (
                layer.reference.description
                if layer.application_kind == "background"
                else _without_packshot_setting(layer.reference.description)
            )
        )
        if layer.application_kind == "background":
            retention.append((_background_reference_retention(image)))
            entering_background = transition and layer.id in appended_reference_ids
            if entering_background:
                keep = (
                    "Subject identity, clothing, accessories, foreground position, framing, and "
                    "ongoing actions remain continuous"
                )
                persist = (
                    "It does not revert to the original photo background or any earlier "
                    "background."
                )
                add_action(
                    "At 0.0 seconds of this segment, the previous background is instantaneously "
                    f"replaced within one frame by the current <Scene1> supplied by {image}. "
                    + (f"{keep}; there is no fade or scene-transition effect.")
                    + f" {persist} Foreground props and body supports used in the specified "
                    "actions remain with the subject while only the background changes.",
                    "The background instantly changes to the current <Scene1>.",
                )
            states.append(
                (
                    f"<Scene1> from {image} remains the background throughout this segment, "
                )
                + "with its layout, structures and fixtures preserved "
                "during all foreground actions."
            )
        elif layer.application_kind == "garment":
            physical_exchange = (
                transition
                and layer.id in appended_reference_ids
                and layer.reference.garment_change_mode == "physical"
            )
            superseded = [
                prior
                for prior in previous_layers
                if prior.application_kind == "garment"
                and prior.id != layer.id
                and r2v_garment_reference_superseded(
                    layer.semantic_slot, prior.semantic_slot
                )
            ]
            worn_accessory = layer.semantic_slot in _WORN_ACCESSORY_SLOTS
            instant_exchange = (
                transition
                and layer.id in appended_reference_ids
                and not physical_exchange
                and not worn_accessory
                and (layer.semantic_slot != "apron" or bool(superseded))
            )
            garment_subjects = instant_exchange and not any(
                item.application_kind == "object"
                for item in (*visible, *previous_layers)
            )
            if not garment_subjects:
                garments.append(
                    _current_garment_clause(
                        caption,
                        image,
                        layer.semantic_slot,
                        physical=physical_exchange,
                    )
                )
            retention.append(
                _garment_reference_retention(
                    image,
                    layer.semantic_slot,
                )
            )
            if physical_exchange:
                add_action(_physical_garment_exchange(layer.semantic_slot))
                worn = (
                    f"the wearable from {image} is worn {_accessory_worn_place(layer.semantic_slot)}"
                    if worn_accessory
                    else f"the garment from {image} is fully worn in its intended position"
                )
                states.append(
                    f"By the end of this segment, {worn} and stays settled there. The target "
                    "worn state is reached only after the physical exchange. The clothing "
                    "already on <Subject1> stays."
                    if worn_accessory
                    else f"By the end of this segment, {worn} and stays settled there. "
                    "The target worn state is reached only after the physical exchange."
                )
            elif worn_accessory and transition and layer.id in appended_reference_ids:
                previous = (
                    " ".join(
                        prior.reference.description.strip(" .") for prior in superseded
                    )
                    if superseded
                    else r2v_source_garment_description(
                        garment_source_prompt or transition_source_prompt,
                        layer.semantic_slot,
                    )
                )
                previous = previous.strip(" .") if previous else None
                detail = _accessory_entry_action(layer.semantic_slot, image, previous)
                add_action(
                    detail,
                    re.sub(r"<Image\d+>", "the reference image", detail),
                )
                states.append(
                    "After the change, "
                    + _garment_role(layer.semantic_slot).replace(
                        "Current ", "the current "
                    )
                    + f" from {image} remains worn {_accessory_worn_place(layer.semantic_slot)}. "
                    "The clothing already on <Subject1> stays."
                )
            elif instant_exchange:
                old_worn = (
                    " ".join(
                        prior.reference.description.strip(" .") for prior in superseded
                    )
                    if superseded
                    else r2v_source_garment_description(
                        garment_source_prompt or transition_source_prompt,
                        layer.semantic_slot,
                    )
                )
                old_worn = old_worn.strip(" .") if old_worn else old_worn
                opening = layer.id == OPENING_OUTFIT_REFERENCE_ID
                if garment_subjects:
                    opening_fact = (
                        " This image is the opening first frame. Wear only the clothing "
                        "on the person in it. Do not add a second person, the frame's "
                        "backdrop, or its pose."
                        if opening
                        else ""
                    )
                    subjects.append(
                        f"<Subject2>: Current garment: {caption}. This is the only "
                        "referenced garment worn. The product photograph's background, "
                        "mannequin, hanger, photography shadow and flat-lay are reference "
                        f"facts and are not worn.{opening_fact} Where <Subject2> ends "
                        "shorter than the clothing it replaces, the newly visible skin is "
                        f"<Subject1>'s own. Informed by {image}."
                    )
                    if old_worn:
                        subjects.append(
                            f"<Subject3>: The clothing removed at the change: {old_worn}."
                        )
                worn_as = "<Subject2>" if garment_subjects else "the current garment"
                removed_as = (
                    "<Subject3>" if garment_subjects and old_worn else "that clothing"
                )
                if old_worn:
                    add_action(
                        f"At the start of this segment, <Subject1> is wearing {old_worn}. Within "
                        f"about 0.5 seconds, at 0.5 seconds, {removed_as} is instantly replaced "
                        f"by {worn_as} on <Subject1>. No visible dressing action occurs. The "
                        "product photograph's background, mannequin, hanger, photography shadow "
                        "and flat-lay are not worn. Where the new garment ends shorter than the "
                        "clothing it replaces, the newly visible skin is <Subject1>'s own. The "
                        "person's identity and scene stay continuous."
                    )
                else:
                    add_action(
                        "Within about 0.5 seconds, at 0.5 seconds, the clothing worn at the "
                        f"start is instantly replaced by {worn_as} on <Subject1>. No visible "
                        "dressing action occurs. The product photograph's background, mannequin, "
                        "hanger, photography shadow and flat-lay are not worn. Where the new "
                        "garment ends shorter than the clothing it replaces, the newly visible "
                        "skin is <Subject1>'s own. The person's identity and scene stay continuous."
                    )
                states.append(
                    f"After the change, the current garment from {image} remains worn in its "
                    "settled position, with its complete design retained. It is the only "
                    "referenced garment."
                )
            else:
                if worn_accessory:
                    states.append(
                        _garment_role(layer.semantic_slot)
                        + f" from {image} remains worn {_accessory_worn_place(layer.semantic_slot)} "
                        "from the first frame through the end of this segment. The clothing "
                        "already on <Subject1> stays."
                    )
                else:
                    states.append(
                        f"The current garment from {image} remains worn from the first frame "
                        "through the end of this segment, retaining its complete design "
                        + ("without repeating a clothing exchange.")
                    )
        else:
            entity = object_subjects[layer.id]
            departing = transition and layer.id in departing_reference_ids
            replacement = replacements.get(layer.id)
            moved = (
                replacement is not None
                and replacement.previous_slot != layer.semantic_slot
            )
            prior = next(
                (
                    item
                    for item in previous_layers
                    if item.id == layer.id and item.application_kind == "object"
                ),
                None,
            )
            relocating = (
                prior is not None
                and prior.semantic_slot != layer.semantic_slot
            )
            reasserting = (
                prior is not None
                and prior.semantic_slot == layer.semantic_slot
                and transition
                and layer.id in appended_reference_ids
                and replacement is None
            )
            entering = (
                transition
                and layer.id in appended_reference_ids
                and (replacement is None or moved)
                and not relocating
                and not reasserting
            )
            spatial_caption, state_caption = _object_placement_caption(
                entity,
                layer.semantic_slot,
                entering=entering,
            )
            if departing:
                state_caption = (
                    f"By the end of this segment, {entity} is completely outside the frame "
                    + ("and does not reappear.")
                )
            entering_hand = entering and re.search(
                r"\bin and supported by the (?:left|right) hand\b"
                r"|\bsupported by both hands\b",
                spatial_caption,
                re.IGNORECASE,
            )
            subjects.append(
                f"{entity}: {caption}"
                + (
                    f" Informed by {image}."
                    + ("" if entering_hand else f" {spatial_caption}")
                )
            )
            retention.append(
                (
                    f"{entity}: {image} fully_preserved for object shape, color, material, "
                    "proportions, and visible details"
                    + "; its packshot backdrop is not used."
                )
            )
            placement = r2v_object_placement(layer.semantic_slot)
            destination = _placement_destination(layer.semantic_slot)
            states.append(state_caption)
            if departing:
                if placement.surface_borne:
                    body = f"<Subject1> lifts {entity} from its supporting surface and carries it"
                else:
                    body = f"<Subject1> carries {entity}"
                add_action(
                    _held_object_exit_action(
                        layer.semantic_slot,
                        body,
                    )
                )
            elif relocating:
                origin = _placement_destination(
                    prior.semantic_slot,
                )
                if origin and origin != _placement_destination(
                    layer.semantic_slot, positive=False
                ):
                    states.append(
                        f"The place where {entity} was before ({origin}) is vacant afterwards."
                    )
                same_hand = (
                    r2v_slot_occupied_hands(prior.semantic_slot)
                    == r2v_slot_occupied_hands(layer.semantic_slot)
                    and len(r2v_slot_occupied_hands(layer.semantic_slot)) == 1
                )
                if (
                    not r2v_slot_occupied_hands(layer.semantic_slot)
                    and not placement.surface_borne
                ):
                    add_action(
                        f"<Subject1> moves {entity} from {origin} to {destination} and "
                        "releases the grip once it is supported there. The object stays "
                        "in the frame and nobody brings in another copy from outside."
                    )
                elif same_hand:
                    side = next(iter(r2v_slot_occupied_hands(layer.semantic_slot)))
                    hand = side
                    add_action(
                        f"<Subject1> keeps hold of {entity} with the {hand} hand and moves it "
                        f"from {origin} to {destination}. "
                        + (
                            "The object never leaves that hand or the frame, and nobody "
                            "brings in another copy from outside."
                        ),
                    )
                else:
                    add_action(
                        f"<Subject1> keeps hold of {entity} and moves it from {origin} "
                        f"to {destination}. The object stays in <Subject1>'s hands the whole "
                        "time, never leaves the frame, and nobody brings in another copy "
                        "from outside."
                    )
            elif transition and replacement is not None:
                if moved:
                    add_action(
                        f"{entity} has its updated appearance. <Subject1> moves {entity} "
                        f"to its current position {destination}, then holds the position steady.",
                    )
                else:
                    add_action(
                        f"{entity} keeps its existing position and is shown with its updated "
                        "appearance.",
                    )
            elif reasserting:
                add_action(
                    (
                        f"<Subject1> keeps hold of {entity} where it already is, {destination}. "
                        "The object stays in the frame and is not brought in from outside again."
                    ),
                )
            elif entering:
                if layer.id in removed_reference_ids:
                    add_action(
                        f"<Subject1> moves {entity} to its current position {destination}, "
                        "then holds the completed position steady.",
                    )
                else:
                    others = [
                        item
                        for item in (*visible, *previous_layers)
                        if getattr(item, "id", None) != layer.id
                        and getattr(item, "application_kind", None) == "object"
                        and (
                            item in visible
                            or getattr(item, "id", None) in held_over_reference_ids
                        )
                    ]
                    add_action(
                        _handheld_entry_action(
                            entity,
                            layer.semantic_slot,
                            occupied_hands=_occupied_hands(others),
                            delivery=_handheld_delivery_mode(
                                str(prompt.get("Camera Language") or ""),
                                subject,
                                scene,
                            ),
                        ),
                    )
    for previous in previous_layers:
        if previous.id not in held_over_reference_ids:
            continue
        if previous.application_kind == "garment":
            if previous.semantic_slot in _REPLACEMENT_GARMENT_SLOTS:
                garments.append(
                    "Current garment: "
                    f"{_sentence(previous.reference.description)} "
                    "The current garment continues from the preceding generated frames."
                )
                retention.append(
                    "<Subject1>: The current garment keeps its color, material, cut and "
                    "visible design details while its reference image is temporarily absent. "
                    + ("The replaced original clothing is no longer used.")
                )
                states.append(
                    "The current garment remains worn with the same design throughout this "
                    "segment. " + ("The replaced original clothing does not return.")
                )
            else:
                garments.append(
                    f"{_garment_role(previous.semantic_slot)}: "
                    f"{_sentence(previous.reference.description)} "
                    "Appearance continues from the preceding generated frames."
                )
                retention.append(
                    "<Subject1>: The current wearable remains authoritative for its occupied "
                    "body region while its reference image is temporarily absent."
                )
                states.append(
                    "The current wearable remains worn with the same design throughout this "
                    "segment; unreplaced clothing and accessories remain unchanged."
                )
            continue
        if previous.application_kind != "object":
            continue
        entity = f"<Subject{len(object_subjects) + 2}>"
        object_subjects[previous.id] = entity
        spatial_caption, state_caption = _object_placement_caption(
            entity,
            previous.semantic_slot,
        )
        subjects.append(
            f"{entity}: {_sentence(previous.reference.description)}"
            + (f" {spatial_caption}")
        )
        retention.append(
            f"{entity}: Appearance and position continue from the preceding generated frames."
        )
        states.append(state_caption)
    if not initial_prop_departure:
        still_held = [
            layer
            for layer in visible
            if layer.application_kind == "object"
            and not (transition and layer.id in departing_reference_ids)
        ]
        still_held.extend(
            previous
            for previous in previous_layers
            if previous.application_kind == "object"
            and previous.id in held_over_reference_ids
            and previous.id not in departing_reference_ids
        )
        occupied = set(_occupied_hands(still_held))
        current_visual = {
            "Subject": subject,
            "Camera Language": prompt.get("Camera Language", ""),
        }
        occupied.update(r2v_camera_holding_state(current_visual).hands)
        for native_prop in r2v_native_held_props(current_visual):
            occupied.update(native_prop.hands)
        empty_hands = _empty_hand_states(frozenset(occupied))
    else:
        empty_hands = []
    if plain_i2v:
        empty_hands = []
    else:
        empty_hands = [*gone_states, *empty_hands]
    if garments:
        subjects[0] += " " + " ".join(garments)
        if replacement_slots:
            subjects[0] += (
                " Identity and accessories continue from the provided first frame."
            )
    elif replacement_slots and any(
        line.startswith("<Subject2>: Current garment:") for line in subjects
    ):
        subjects[0] += (
            " Identity and accessories continue from the provided first frame."
        )
    subjects[0] = subjects[0].rstrip()
    scene_source = (
        f"Informed by <Image{image_indices[background.id]}>."
        if background is not None
        else (
            "Appearance continues from the preceding generated frames."
            if carried_background is not None
            else ""
        )
    )
    if plain_i2v:
        lighting = str(prompt.get("Lighting") or "").strip().rstrip(".")
        scene_line = _sentence(scene) + (f" {_sentence(lighting)}" if lighting else "")
        subjects.append(f"<Scene1>: {scene_line}")
    else:
        scene_line = _sentence(scene)
        if scene_source:
            scene_line = f"{scene_line} {scene_source}"
        subjects.append(f"<Scene1>: {scene_line}")
    if carried_background is not None:
        retention.append(
            "<Scene1>: The current background continues from the preceding generated frames. "
            + (_BACKGROUND_REPLACED)
        )
        if replacement_slots:
            states.append(
                "<Scene1> remains the currently visible background throughout this segment. "
                "Keep the foreground person and unrelated objects continuous."
            )
        else:
            states.append(
                "<Scene1> remains the currently visible background throughout this segment. "
                "Keep the foreground person, clothing and unrelated objects continuous."
            )
    elif background is None:
        retention.append(
            _CLOTHING_SCENE_UNCHANGED
            if replacement_slots
            else (
                "<Scene1>: The actual setting and lighting of the input first frame are "
                "preserved throughout."
            )
        )

    performance = _without_inlined_reference_description(
        str(prompt.get("Performance") or subject_motion), layers
    )
    if blank_stage_answer(performance):
        performance = ""
    if transition:
        performance = " ".join(transition_actions)
    elif _is_queue_guidance(performance):
        performance = ""
    performance = _without_speaking_activity(
        without_lips(performance)
    )
    performance = _ri2v_identifiers(performance, image_subjects)
    if plain_item:
        performance = _without_camera_pose(performance)
    given = str(prompt.get("Performance") or "").strip().strip(".").casefold() not in {
        "",
        "none",
        "(none)",
    }  # noqa: E501
    camera_language = str(prompt.get("Camera Language") or "") or "Locked-off camera."
    style = str(prompt.get("Style") or "Follow the visual style of the provided first frame.")
    # Only timing inputs are needed here to compute the local duration.
    dynamic = PreparedS3Prompt(
        {
            "Style": style,
            "Subject": subject,
            "Camera Language": camera_language,
            "Performance": performance,
            ACCESSORY_TRANSITION_KEY: str(prompt.get(ACCESSORY_TRANSITION_KEY) or ""),
        },
        speech_phase=SpeechPromptPhase.IDLE,
        neutral_body=neutral_body,
        static_subject=subject,
        caption_window_seconds=window,
    ).dynamic()
    # RI2V takes the latest authored end across the narrative rather than rebasing.
    duration = max(
        (float(match.group("end")) for match in _CAPTION_TIME_RANGE.finditer(dynamic.text)),
        default=5.0,
    )
    duration_text = str(duration) if window != 5.0 else f"{duration:.1f}"
    if object_subjects and not transition and not initial_prop_departure:
        states.append(_ONLY_OWN_HANDS_STATE)
    state_text = " ".join(states)
    if transition_actions:
        summary = " ".join(summary_actions)
    elif performance:
        summary = _summary_covers_the_action(performance, subject, layers)
    else:
        summary = "In <Scene1>, <Subject1> remains in view."
    summary = _ri2v_identifiers(summary, image_subjects)
    action_parts: list[str] = []
    if transition_actions:
        action_parts.append(" ".join(transition_actions))
    elif performance:
        action_parts.append(performance)
    if state_text:
        action_parts.append(state_text)
        summary = (
            (summary + " " + state_text)
            if transition_actions
            else (state_text + " " + summary)
        )
    if plain_i2v:
        from .text import _tag_entities
        from .vidu_prompt import _subject_anchor

        anchor = _subject_anchor(subject) or "the character"
        action_parts = [
            _tag_entities(part, anchor=anchor, scene=scene)
            for part in action_parts
        ]
        if plain_item:
            for name in dict.fromkeys(n for n in (plain_item_np, plain_item_head) if n):
                action_parts = [_tag_item_mentions(part, name) for part in action_parts]
                summary = _tag_item_mentions(summary, name)
            descriptor = _short_descriptor(plain_item)
            if action_parts:
                names_it = any("<Subject2>" in part for part in action_parts)
                action_parts[0] = _describe_first_mention(action_parts[0], descriptor)
                if action_parts[-1].rstrip()[-1:] not in ".!?。！？":
                    action_parts[-1] = (
                        action_parts[-1].rstrip() + "."
                    )
                worn_on_her = bool(
                    plain_item_head
                    and re.search(
                        rf"\bwears?\b[^.]*\b{re.escape(plain_item_head)}",
                        subject,
                        re.IGNORECASE,
                    )
                )
                action_parts.append(_SUBJECT2_RETENTION)
                if not names_it and worn_on_her:
                    action_parts.append(_worn_sentence(during=True))
            elif not (transition_actions or given):
                worn = plain_item_head and re.search(
                    rf"\bwears?\b[^.]*\b{re.escape(plain_item_head)}",
                    subject,
                    re.IGNORECASE,
                )
                action_parts.append(
                    _worn_sentence(during=False)
                    if worn
                    else _SUBJECT2_STAYS
                )
            summary = _describe_first_mention(summary, descriptor)
    emotion_source = " ".join(str(prompt.get("Emotion") or "").split()).strip()
    emotion = _without_speaking_activity(without_lips(emotion_source))
    if phase is SpeechPromptPhase.IDLE:
        emotion = _without_open_smile(emotion)
    if emotion.lower() in {"", "none", "(none)"}:
        emotion = ""
    camera_lead = _camera_move_lead(camera_language)
    if camera_lead:
        lowered = camera_lead[0].lower() + camera_lead[1:]
        opening = (
            f"At 0.0-{duration_text} seconds, {lowered} "
            f"An eye-level shot frames <Subject1> in <Scene1>."
        )
    else:
        size = _opening_shot_size(camera_language) if plain_i2v else ""
        centered = " centered" if size and "center" in camera_language.lower() else ""
        opening = (
            f"At 0.0-{duration_text} seconds, a locked-off eye-level "
            f"{size or 'shot'} frames <Subject1>{centered} in <Scene1>."
        )
    plan_hold = ""
    if interface_op and not neutral_body and not source_lines:
        from ..motion.interface_motion import interface_pieces
        from ..motion.motion_plan import decode_op, timeline
        from .vidu_prompt import _subject_pronouns

        plan = decode_op(interface_op)
        if plan is not None:
            motion_paragraph, hold_paragraph = timeline(plan)
            summary = plan.summary
            opening = motion_paragraph
            plan_hold = hold_paragraph
            action_parts = []
            duration_text = f"{plan.duration:.1f}"
            interface_op = "planned"
        else:
            pieces = interface_pieces(
                interface_op,
                _subject_pronouns(subject)[0],
                duration,
            )
            if pieces is not None:
                summary = pieces.summary
                opening = (
                    f"At 0.0-{duration_text} seconds, {pieces.camera.rstrip('.')}."
                )
                action_parts = [pieces.action]
    paragraphs = [opening]
    if plan_hold:
        paragraphs.append(plan_hold)
    else:
        from ..state.starting_pose import description_pose, without_pose_locks

        pose_line, pose_locks = description_pose(
            str(prompt.get("Subject") or subject), performance or subject_motion
        )
        if pose_line:
            paragraphs.append(pose_line)
        if pose_locks and subjects:
            subjects[0] = without_pose_locks(subjects[0], pose_locks)
    if emotion:
        from ..state.expression import _EXPRESSION_SUBJECT_START

        if (plain_i2v) and _EXPRESSION_SUBJECT_START.match(emotion):
            paragraphs.append(f"{emotion[0].upper()}{emotion[1:].rstrip('.')}.")
        elif _EXPRESSION_SUBJECT_START.match(emotion):
            sentence = re.sub(
                r"^(?:her|his|its|their|the character's)\s+",
                "<Subject1>'s ",
                emotion,
                flags=re.I,
            )
            sentence = re.sub(
                r"^(?:she|he|they|it)\s+", "<Subject1> ", sentence, flags=re.I
            )
            paragraphs.append(f"Throughout this segment, {sentence.rstrip('.!?')}.")
        else:
            conveyed = (
                emotion[0].lower() + emotion[1:] if emotion[:1].isupper() else emotion
            )
            if conveyed[-1] not in ".!?":
                conveyed += "."
            paragraphs.append(f"Throughout this segment, <Subject1> conveys {conveyed}")
    gaze_source = " ".join([emotion or "", *action_parts])
    if _GAZE_DIRECTED.search(gaze_source) is None and not interface_op:
        paragraphs.append(_CAMERA_GAZE_SENTENCE)
    if action_parts:
        paragraphs.append(
            " ".join(
                part if part.rstrip()[-1:] in ".!?。！？" else part.rstrip() + "."
                for part in action_parts
            )
        )
    paragraphs = [
        text for text in (without_lips(paragraph) for paragraph in paragraphs) if text
    ]
    stylized = bool(
        _STYLIZED_SUBJECT_TERMS.search(f"{subject} {style}")
    )
    has_beak = bool(_BEAK_SUBJECT.search(f"{subject} {style}"))
    mouth_action = bool(_MOUTH_ACTION_TERMS.search(" ".join(action_parts)))
    if phase is SpeechPromptPhase.IDLE:
        if _SMILE_EXPRESSION.search(" ".join([subject, emotion_source, *action_parts])):
            paragraphs.append(_CLOSED_SMILE_SENTENCE)
        if stylized:
            paragraphs.append((_STYLIZED_SILENT_MOUTH_PARAGRAPH))
        elif mouth_action:
            paragraphs.append((_SILENT_MOUTH_ACTION_PARAGRAPH))
        else:
            paragraphs.append((_SILENT_MOUTH_PARAGRAPH))
    else:
        if has_beak:
            paragraphs.append((_SPEAKING_BEAK_PARAGRAPH))
        else:
            paragraphs.append((_SPEAKING_MOUTH_PARAGRAPH))
    empty_hands = _empty_hands_without_new_grip(empty_hands, " ".join(action_parts))
    if empty_hands:
        paragraphs.append(" ".join(empty_hands))
    complete = "\n\n".join(paragraphs)
    from .text import _summary_names_declared_entities

    summary = _summary_names_declared_entities(summary, subjects)
    if plain_item and not (transition_actions or given):
        worn = plain_item_head and re.search(
            rf"\bwears?\b[^.]*\b{re.escape(plain_item_head)}", subject, re.IGNORECASE
        )  # noqa: E501
        if worn:
            summary = "In <Scene1>, <Subject1> remains in view, still wearing <Subject2> unchanged."
        elif re.search(r"\bholds?\s+<Subject2>", subjects[0], re.IGNORECASE):
            summary = "In <Scene1>, <Subject1> remains in view, still holding <Subject2> unchanged."
    if empty_hands:
        summary = f"{summary.rstrip()} {' '.join(empty_hands)}"
    summary = without_lips(summary)
    if input_aspect_ratio is not None:
        # The aspect control stays validated even though the caption no longer
        # renders an aspect-ratio section; the request carries the value.
        if input_aspect_ratio <= 0:
            raise ValueError("input_aspect_ratio must be positive")
        from .text import snapped_aspect_ratio

        snapped_aspect_ratio(input_aspect_ratio)
    style_body = _sentence(style)
    gaze_source = " ".join([emotion or "", *action_parts])
    if (
        not interface_op
        and action_parts
        and _field_has_gaze_direction(gaze_source, ignore_lens_default=True)
    ):
        subjects[0] = (
            " ".join(_field_forward_gaze(subjects[0], retire=True).split())
            or subjects[0]
        )
    subject_body = "\n".join(subjects)
    # An active reference fills the first and fourth sections. Without one, the
    # initial portrait stays the opening frame and is never Image1, so both
    # reference sections keep their place with the contract's literal None body.
    has_reference = bool(source_lines)
    bodies = dict(
        zip(
            AVATAR_CAPTION.headings,
            (
                source if has_reference else NONE_SECTION_BODY,
                style_body,
                subject_body,
                "\n".join(retention) if has_reference else NONE_SECTION_BODY,
                summary,
                complete,
                NO_OVERLAY_BODY,
            ),
        )
    )
    return PreparedReferencePrompt(
        {
            "text": AVATAR_CAPTION.render(bodies)
        },
        (None),
    )
