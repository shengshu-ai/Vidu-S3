"""Shared posture wording rules for resolving visual baselines across input and R2V baseline states."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping

from .posture import _GENERATED_POSTURE_SENTENCE

_SENTENCES = re.compile(r"(?<=[.!?。！？])\s+")
_SUBJECT_MARKERS = re.compile(r"(?:\(\d+\)\s*)?\([SDMH]\)\s*")
_SUPPORTED_POSE = re.compile(
    r"^(?:she|he|they|the woman|the man|the character|the subject)\s+"
    r"(?:(?:lies|reclines|sits|stands)|(?:is|are)\s+"
    r"(?:lying|reclining|sitting|seated|standing))\s+"
    r"(?:on|in|at|beside|upright|still|along)\b|"
    r"^(?:her|his|their)\s+(?:head|torso|body|legs|bent legs)\b.{0,100}"
    r"\b(?:supported by|rest(?:s|ing)? on)\b",
    re.I,
)
_TRANSIENT_POSE = re.compile(
    r"\b(?:reaches?|picks?|lifts?|raises?|waves?|turns?|leans?|nods?|steps?|walks?|rolls?)\b",
    re.I,
)
_NONPOSE_CLAUSE = re.compile(
    r"\s*,?\s*(?:with|and)\s+(?:(?:her|his|their)\s+)?"
    r"(?:(?:empty|left|right|both)\s+)*hands?\b|"
    r"\s*,?\s+(?:holding|carrying|wearing|dressed in|clad in)\b|"
    r"\s*,?\s+(?:and|while)\s+(?:(?:she|he|they)\s+)?(?:holds?|carries|wears|is holding)\b",
    re.I,
)

_REFERENCE_LABEL = re.compile(r"<?\bImage\d+\b>?|\breference image\b", re.I)


def _pose_sentences(subject: str) -> list[str]:
    return _SENTENCES.split(_SUBJECT_MARKERS.sub("", str(subject)).strip())


def _committed_posture_sentence(sentence: str) -> bool:
    """Return the canonical sentence that `apply_body_posture` writes for a committed posture."""

    return _GENERATED_POSTURE_SENTENCE.fullmatch(sentence.strip()) is not None


def current_supported_pose(subject: str) -> str:
    """Select static body support without copying gestures or hand/object clauses."""
    selected = []
    for sentence in _pose_sentences(subject):
        if (
            not _SUPPORTED_POSE.search(sentence)
            or _REFERENCE_LABEL.search(sentence)
            or _committed_posture_sentence(sentence)
        ):
            continue
        body = _NONPOSE_CLAUSE.split(sentence, maxsplit=1)[0].rstrip(" ,.。")
        if body and not _TRANSIENT_POSE.search(body) and not re.search(r"\bhand\w*\b", body, re.I):
            selected.append(body + ".")
    return " ".join(dict.fromkeys(selected))


_LIMB_SUBJECT = r"(?:(?:her|his|their|its)\s+(?:anatomical\s+)?(?:(?:left|right|both)\s+)?|both\s+)"
_NO_OBJECT_HOLD = r"holds?\s+(?:no\s+(?:objects?|items?|props?)|nothing)\b"
_STATIC_LIMB = re.compile(
    rf"^{_LIMB_SUBJECT}(?:hands?|arms?|forearms?|elbows?|feet|foot|knees?|paws?|"
    rf"(?:front|hind)\s+(?:paws?|limbs?))\s+"
    rf"(?:rests?|supports?|remain(?:s)?|stays?|lies?|hangs?|extends?|is|are|{_NO_OBJECT_HOLD})\b",
    re.I,
)
_STATIC_HAND_SUPPORT = re.compile(
    rf"^{_LIMB_SUBJECT}(?:hands?|forearms?|arms?)\s+supports?\s+"
    r"(?!(?:her|his|their|the)\s+(?:chin|head|face|cheek|forehead|body|torso|"
    r"wrist|elbow|arm|hand|leg|knee)\b)",
    re.I,
)
_TRANSIENT_TAIL = re.compile(
    r"\s+(?:and|while|with)\s+(?:(?:she|he|they)\s+)?"
    r"(?:(?:a|an|her|his|their)\s+)?(?:(?:small|relaxed|warm|gentle)\s+)?"
    r"(?:smil\w*|grin\w*|look\w*|gaz\w*|wav\w*|nod\w*|reach\w*|"
    r"lift\w*|rais\w*|turn\w*|step\w*|walk\w*)\b",
    re.I,
)
_TRANSIENT_VISUAL = re.compile(
    r"\b(?:smil\w*|grin\w*|expression|gaze|look\w*|waving|nodding|reaching|"
    r"lifting|raising|turning|stepping|walking)\b",
    re.I,
)


def current_static_visual_subject(
    subject: str,
    *,
    occupied_hands: Collection[str] = (),
    exclude_occupied_contacts: bool = False,
) -> str:
    """Select supplied posture and limb contacts, excluding old gestures and expressions."""
    selected = []
    for sentence in _pose_sentences(subject):
        if _committed_posture_sentence(sentence):
            continue
        body = _TRANSIENT_TAIL.split(sentence, maxsplit=1)[0].rstrip(" ,.。")
        if _SUPPORTED_POSE.search(body):
            body = _NONPOSE_CLAUSE.split(body, maxsplit=1)[0].rstrip(" ,.。")
        if (
            not (_SUPPORTED_POSE.search(body) or _STATIC_LIMB.search(body))
            or _REFERENCE_LABEL.search(body)
            or _TRANSIENT_POSE.search(body)
            or _TRANSIENT_VISUAL.search(body)
        ):
            continue
        if re.search(rf"\bempty\b|\b{_NO_OBJECT_HOLD}", body, re.I) or (
            exclude_occupied_contacts
            and re.match(
                rf"{_LIMB_SUBJECT}(?:hands?|arms?|forearms?|elbows?)\b",
                body,
                re.I,
            )
        ):
            hand = re.match(
                r"(?:her|his|their)\s+(left|right)\s+(?:hand|arm|forearm|elbow)\b", body, re.I
            )
            sides = {hand.group(1).lower()} if hand else {"left", "right"}
            if sides & set(occupied_hands):
                continue
        selected.append(body + ".")
    return " ".join(dict.fromkeys(selected))


def current_static_holding(subject: str) -> str:
    """Retain an existing hold without an attached old gesture or expression."""
    selected = []
    for sentence in _pose_sentences(subject):
        if _committed_posture_sentence(sentence):
            continue
        body = _TRANSIENT_TAIL.split(sentence, maxsplit=1)[0].rstrip(" ,.。")
        if (
            (
                re.search(
                    r"\b(?:holds?|holding|held|carries|carrying|grips?|hand-held)\b", body, re.I
                )
                or _STATIC_HAND_SUPPORT.search(body)
            )
            and not _TRANSIENT_POSE.search(body)
            and not _TRANSIENT_VISUAL.search(body)
        ):
            selected.append(body + ".")
    return " ".join(dict.fromkeys(selected))


_CAMERA_GAZE = re.compile(
    r"(?:^|[,;]\s*|\s+(?:and|while|with)\s+)"
    r"(?P<gaze>(?:(?:(?:she|he|they|the woman|the man|the character|the subject)\s+)?"
    r"(?:looks?|gazes?|stares?)\s+(?:(?:directly|softly|steadily)\s+)?"
    r"(?:at|towards?|into)|"
    r"(?:her|his|their)\s+(?:eyes|gaze)\s+"
    r"(?:is|are|remains?|stays?)\s+(?:fixed|directed|focused)\s+(?:at|on|towards?|into))"
    r"\s+(?:the\s+)?(?:camera(?:\s+lens)?|lens))\b",
    re.I,
)
_STATIC_SMILE_TEXT = r"(?:a\s+)?(?:(?:small|relaxed|soft|warm|gentle)\s+)*smile"
_GAZE_SMILE = re.compile(rf"^with\s+(?P<expression>{_STATIC_SMILE_TEXT})\b", re.I)
_STATIC_SMILE = re.compile(
    rf"^(?:her|his|their)\s+expression\s+is\s+{_STATIC_SMILE_TEXT}[.!]?\s*$", re.I
)
_UNRESOLVED_GAZE = re.compile(
    r"\b(?:looks?|looking|gazes?|gazing|stares?|staring|eye contact)\b|"
    r"\b(?:eyes?|eyelids?)\b.{0,30}\b(?:closed|shut|fixed|directed|focused)\b",
    re.I,
)


def split_current_camera_gaze(subject: str) -> tuple[str, str]:
    """Separate a bounded positive camera gaze, or leave unsupported input untouched."""
    retained = []
    anchors = []

    def is_static_clause(clause: str) -> bool:
        expected = clause.rstrip(" ,.。").casefold()
        return any(
            expected == select(clause).rstrip(" ,.。").casefold()
            for select in (current_static_visual_subject, current_static_holding)
        )

    for sentence in _pose_sentences(subject):
        match = _CAMERA_GAZE.search(sentence)
        if match is None:
            if _UNRESOLVED_GAZE.search(sentence):
                return subject, ""
            retained.append(sentence)
            continue
        before = sentence[: match.start()].strip(" ,;.")
        after = sentence[match.end() :].strip(" ,.。")
        smile = _GAZE_SMILE.match(after)
        after = _GAZE_SMILE.sub("", after).strip(" ,;")
        after = re.sub(r"^(?:and|while|with)\s+", "", after, flags=re.I)
        if (
            _REFERENCE_LABEL.search(sentence)
            or (before and not is_static_clause(before))
            or (after and not is_static_clause(after))
        ):
            return subject, ""
        anchor = match.group("gaze")
        if re.match(r"(?:looks?|gazes?|stares?)\b", anchor, re.I):
            if not before:
                return subject, ""
            actor = re.match(
                r"(?:she|he|they|the woman|the man|the character|the subject)\b", before, re.I
            )
            if actor is None:
                return subject, ""
            anchor = actor.group() + " " + anchor
        anchors.append(anchor[:1].upper() + anchor[1:] + ".")
        if smile is not None:
            if re.match(r"(?:she|her|the woman)\b", anchor, re.I):
                possessive = "Her"
            elif re.match(r"(?:he|his|the man)\b", anchor, re.I):
                possessive = "His"
            else:
                possessive = "Their"
            retained.append(f"{possessive} expression is {smile.group('expression')}.")
        retained.extend(part[:1].upper() + part[1:] + "." for part in (before, after) if part)
    if not anchors:
        return subject, ""
    return " ".join(retained), " ".join(dict.fromkeys(anchors))


def current_static_smile(subject: str) -> str:
    """Retain an explicitly supplied smile state without introducing a smiling action."""
    return " ".join(
        dict.fromkeys(
            sentence for sentence in _pose_sentences(subject) if _STATIC_SMILE.fullmatch(sentence)
        )
    )


_ACTOR_FORMS = {
    "she": ("She", "is"),
    "her": ("She", "is"),
    "he": ("He", "is"),
    "his": ("He", "is"),
    "they": ("They", "are"),
    "their": ("They", "are"),
    "the woman": ("She", "is"),
    "the man": ("The man", "is"),
    "the character": ("The character", "is"),
    "the subject": ("The subject", "is"),
}
_ACTOR_PREFIX_RE = re.compile(
    r"(the woman|the man|the character|the subject|they|their|she|her|he|his)\b", re.I
)


def _actor_grammar(sentence: str) -> tuple[str, str]:
    """Return the subject and copula from the sentence's leading actor or
    possessive prefix, without inferring gender from object nouns.
    """

    match = _ACTOR_PREFIX_RE.match(sentence.strip())
    return _ACTOR_FORMS[match.group(1).casefold()] if match else ("She", "is")


def apply_stable_scene(
    initial: Mapping[str, str], scene: Mapping[str, str] | None
) -> dict[str, str]:
    """Overlay only accepted pose/camera/crop; identity and native props stay immutable."""
    result = dict(initial)
    if not scene:
        return result
    pose = current_supported_pose(scene.get("Subject", ""))
    if pose:
        kept = []
        for sentence in _pose_sentences(result.get("Subject", "")):
            if _committed_posture_sentence(sentence):
                continue
            if not _SUPPORTED_POSE.search(sentence):
                kept.append(sentence)
                continue
            hand_clause = _NONPOSE_CLAUSE.search(sentence)
            if hand_clause is not None:
                tail = sentence[hand_clause.start() :].lstrip(" ,")
                tail = re.sub(r"^(?:with|and|while)\s+", "", tail, flags=re.I)
                lead, copula = _actor_grammar(sentence)
                if re.match(r"(?:holding|carrying|wearing|dressed in|clad in)\b", tail, re.I):
                    tail = f"{lead} {copula} {tail}"
                elif re.match(r"(?:holds?|carries|wears)\b", tail, re.I):
                    tail = f"{lead} {tail}"
                kept.append(tail[:1].upper() + tail[1:])
        result["Subject"] = " ".join([*kept, pose]).strip()
    for field in ("Camera Language", "Environment"):
        value = scene.get(field, "")
        if value:
            result[field] = value
    return result


def stable_scene_candidate(
    initial: Mapping[str, str], previous: Mapping[str, str] | None, source: Mapping[str, str]
) -> dict[str, str]:
    """Extract an intent candidate, leaving publication to the reducer's ACK boundary."""
    scene = dict(previous or {})
    pose = current_supported_pose(source.get("Subject", ""))
    performance = source.get("Performance", "").strip()
    stale_initial_pose = (
        scene.get("Subject")
        and pose == current_supported_pose(initial.get("Subject", ""))
        and not re.search(
            r"\b(?:sits?|sitting|lies?|lying|reclines?|reclining|stands?|standing)\b",
            performance,
            re.I,
        )
    )
    if pose and not stale_initial_pose:
        scene["Subject"] = pose
    camera = source.get("Camera Language", "")
    camera_action = re.search(
        r"\bcamera makes one continuous coordinated adjustment\b|"
        r"\bcamera\b.{0,100}\b(?:push|pull|track|slide|pan|tilt|move|dolly|"
        r"rise|lower|zoom|orbit|return)\w*\b",
        performance,
        re.I,
    )
    if camera and camera_action:
        scene["Camera Language"] = camera
        if source.get("Environment"):
            scene["Environment"] = source["Environment"]
    return normalize_stable_scene(scene)


def normalize_stable_scene(scene: Mapping[str, str] | None) -> dict[str, str]:
    """Validate the narrow, replayable scene state and strip non-pose Subject text."""
    if scene is not None and not isinstance(scene, Mapping):
        raise ValueError("stable scene must be a mapping")
    result = dict(scene or {})
    if set(result) - {"Subject", "Camera Language", "Environment"} or any(
        not isinstance(value, str) for value in result.values()
    ):
        raise ValueError("stable scene contains unsupported fields or non-text values")
    if "Subject" in result:
        result["Subject"] = current_supported_pose(result["Subject"])
    return {
        field: value
        for field, value in result.items()
        if value and not _REFERENCE_LABEL.search(value)
    }


_WELDED_POSTURE_CLOTHING = re.compile(
    r"\b(?:(?P<aux>is|are|was|were)\s+)?"
    r"(?P<posture>stands?|standing|sits?|sitting|kneels?|kneeling|"
    r"crouch(?:es)?|crouching|lies?|lying|leans?|leaning|poses?|posing)"
    r"\s+(?P<clothing>wearing|dressed\s+in|clad\s+in)\b",
    re.IGNORECASE,
)
_PLURAL_POSTURE_FORMS = frozenset("stand sit kneel crouch lie lean pose".split())


def posture_neutral_clothing(subject: str) -> str:
    """Split posture verbs out of clothing or identity sentences into a replaceable posture sentence
    while leaving dedicated posture sentences intact."""

    return _WELDED_POSTURE_CLOTHING.sub(_unwelded_clothing_verb, subject)


def _unwelded_clothing_verb(match: re.Match[str]) -> str:
    clothing = re.sub(r"\s+", " ", match.group("clothing").lower())
    plural = match.group("posture").lower() in _PLURAL_POSTURE_FORMS or (
        match.group("aux") or ""
    ).lower() in {"are", "were"}
    if clothing == "wearing":
        return "wear" if plural else "wears"
    return f"{'are' if plural else 'is'} {clothing}"


__all__ = [
    "posture_neutral_clothing",
    "current_supported_pose",
    "current_static_visual_subject",
    "current_static_holding",
    "split_current_camera_gaze",
    "current_static_smile",
    "apply_stable_scene",
    "stable_scene_candidate",
    "normalize_stable_scene",
]
