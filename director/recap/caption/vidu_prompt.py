"""Canonical Vidu prompt serialization shared by online services."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..motion.action_catalog import contains_full_body_rotation
from ..state.posture import POSTURE_STATE_MARKER
from .text import (
    AVATAR_CAPTION,
    NONE_SECTION_BODY,
    NO_OVERLAY_BODY,
    _clean,
)
from ..engine import clean_marked_subject, parse_marked, rebuild_clean
from ..motion.interface_motion import INTERFACE_OP_KEY
from ..state.speech import strip_mouth_state
from .document import coerce_baseline_mapping
from ..prompts.library import strip_prompt_field_label
from ..state.speech import SpeechPromptPhase

ViduPromptFormat = Literal["json", "markdown"]
VIDU_PROMPT_FORMATS = frozenset({"json", "markdown"})
# The canonical section order quoted when a document is not readable.
S3_MARKDOWN_SECTION_HEADINGS: tuple[str, ...] = AVATAR_CAPTION.headings

_TIMED_DESCRIPTION = re.compile(
    r"^\s*(?:At\s+)?(?P<start>\d+(?:[.．]\d+)?)\s*(?:[-–—~～])\s*(?P<end>\d+(?:[.．]\d+)?)\s*(?:s|sec|secs|seconds)(?=\s|[,，:：;；。]|$)",
    re.IGNORECASE,
)
_INTERNAL_SUBJECT_MARKER = re.compile(r"\(\d+\)\s*\([SDMH]\)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])(?!\d)\s*")
_EXPRESSION_WORD_RE = re.compile(r"\bexpress(?:ion|ions|es|ive)\b", re.IGNORECASE)
_BLANK_STAGE_ANSWER = re.compile(
    r"^[\s`\"'“”]*\(?(?:none)\)?[\s`\"'“”.。]*$",
    re.IGNORECASE,
)


def blank_stage_answer(value: object) -> bool:
    """True when a stage answered empty, including a backticked ``(none)``."""

    return _BLANK_STAGE_ANSWER.fullmatch(str(value or "").strip()) is not None
_CLAUSE_BOUNDARY = re.compile(r"(?<=[,;，；])\s*")
_BACKGROUND_AUDIO_QUOTED_TEXT = re.compile(
    r'"[^"\r\n]*"|“[^”\r\n]*”|‘[^’\r\n]*’|(?<!\w)\'[^\'\r\n]*\'(?!\w)'
)
_BACKGROUND_AUDIO_CLAUSE = re.compile(
    r"(?<!\w)(?P<connector>(?:and|as|while|with)\s+)?"
    r"(?:(?:the|some)\s+)?"
    r"(?:(?:soft|quiet|gentle|cheerful|upbeat|calm|subtle|faint|light|instrumental|"
    r"jazz|pop|classical|background|ambient)\s+){0,4}"
    r"(?:music|soundtrack|(?:ambient|background)(?:\s+(?:cafe|street|room))?\s+(?:sounds?|noise))"
    r"\s+(?:plays?|playing|continues?|(?:is|are)(?:\s+being)?\s+(?:played|playing|heard|audible)|"
    r"(?:fills?|filling)\s+(?:the\s+)?(?:room|scene|background)|"
    r"accompanies?\s+(?:the\s+)?(?:scene|action))\b"
    r"(?:\s+(?:softly|quietly|gently|faintly|continuously))*"
    r"(?:\s+(?:in\s+the\s+background|throughout\s+the\s+scene))?"
    r"(?:\s+(?:softly|quietly|gently|faintly|continuously))*",
    re.IGNORECASE,
)
_CAMERA_LEAD_IN = re.compile(
    r"^The locked-off [^.]{0,80}?shot holds(?: steady)? as\s+",
    re.IGNORECASE,
)
_DYNAMIC_CAMERA_TERMS = re.compile(
    r"\b(?:pan|pans|panning|zoom|zooms|zooming|dolly|dollies|tracking|track(?:s|ing)?|crane|orbit|orbits|orbiting|handheld|cut|cuts|rack focus|camera move(?:s|ment)?)\b|\b(?:move|shift|drift|slide)s?\s+the\s+camera\b|\bthe\s+camera\s+(?:drifts?|slides?|moves|moving)\b",
    re.IGNORECASE,
)
_LOCKED_CAMERA_TERMS = re.compile(
    r"\b(?:locked[- ]off|static|stationary|fixed camera)\b",
    re.IGNORECASE,
)
EXPRESSION_REQUESTED_KEY = "_expression_requested"
ACCESSORY_TRANSITION_KEY = "_accessory_transition"
_SPEECH_ACTIVITY_TERMS = re.compile(
    r"\b(?:(?:audible\s+)?speech(?:\s+articulation)?|speaking|speaks?|talk(?:s|ing)?|address(?:es|ing)\s+the\s+camera)\b",
    re.IGNORECASE,
)
_SPEAKING_SENTENCE = "<Subject1> is speaking."
_SPEAKING_LIP_CLAUSE = (
    "{pronoun} speaks but may pause with {possessive} mouth and jaw naturally still, and "
    "{possessive} facial animation stays calm and low-amplitude"
)
_STYLIZED_SPEAKING_LIP_CLAUSE = (
    "{pronoun} speaks but may pause with {possessive} mouth settling into its natural "
    "resting design"
)
_IDLE_LIP_CLAUSE = (
    "{pronoun} stays silent with {possessive} lips resting gently together in one closed, "
    "still shape, while {possessive} body and hands stay free to move"
)
_STYLIZED_IDLE_LIP_CLAUSE = (
    "{pronoun} stays silent with {possessive} resting face held as one unchanged design, "
    "while {possessive} body stays free to move"
)
_MOUTH_ACTION_TERMS = re.compile(
    r"\b(?:sips?|sipping|drinks?|drinking|drank|bites?|biting|bitten|chews?|chewing|eats?|eating|ate|swallows?|swallowing|tastes?|tasting|licks?|licking|sucks?|sucking|gulps?|gulping|munch(?:es|ing)?|nibbles?|nibbling|yawns?|yawning|blows?|blowing|blew|whistles?|whistling|kiss(?:es|ing)?|spits?|spitting|coughs?|coughing|sneezes?|sneezing|puckers?|puckering|purses?|pursing|pouts?|pouting)\b|\b(?:stick(?:s|ing)?\s+(?:out\s+)?(?:(?:her|his|their|its|the)\s+)?tongue(?:\s+out)?|tongue\s+out|(?:her|his|their|its)\s+tongue)\b|\b(?:to|into|toward|towards)\s+(?:her|his|its|their|the)\s+(?:mouth|lips)\b",
    re.IGNORECASE,
)
_MOUTH_ACTION_SPEAKING_LIP_CLAUSE = (
    "{pronoun} speaks, {possessive} mouth also following the described action, and "
    "{possessive} facial animation stays calm and low-amplitude"
)
_STYLIZED_MOUTH_ACTION_SPEAKING_LIP_CLAUSE = (
    "{pronoun} speaks, {possessive} face also following the described action"
)
_MOUTH_ACTION_IDLE_LIP_CLAUSE = (
    "{pronoun} stays silent with {possessive} mouth following only the described action, "
    "while {possessive} body and hands stay free to move"
)
_STYLIZED_MOUTH_ACTION_IDLE_LIP_CLAUSE = (
    "{pronoun} stays silent with {possessive} face following only the described action, "
    "while {possessive} body stays free to move"
)
_NEUTRAL_BODY_STABILITY_INSTRUCTION = (
    "Apart from speech-synchronized mouth articulation while audio is present, hold the current "
    "visible pose as one still state: do not sway, rock, shift weight, gesture, adjust the head, "
    "gaze, shoulders, or hands, or begin or repeat any body action."
)
_IDLE_NEUTRAL_BODY_STABILITY_INSTRUCTION = (
    "Hold the current visible pose as one still state: do not sway, rock, shift weight, gesture, "
    "adjust the head, gaze, shoulders, or hands, or begin or repeat any body action. Keep the "
    "selected silent smile or closed-mouth expression completely static."
)
_ACTION_COMPLETION_INSTRUCTION = (
    "Execute only the requested number of repetitions. After the final requested repetition, "
    "finish the action and hold its resulting stable end state without restarting or looping it."
)
_FRONT_FACING_RECOVERY_PERFORMANCE = (
    "0-2s Immediately finish or correct the current turn exactly once: rotate only as far as "
    "needed until the face, head, shoulders, torso, hips, and feet are squarely front-facing "
    "toward the camera in the original baseline pose. Decelerate to a complete stop at that "
    "front-facing pose and hold it. Do not begin another turn, continue rotating through the "
    "front, reverse away again, or remain side-facing or back-facing."
)
_EXPLICIT_CONTINUATION_TERMS = re.compile(
    r"\b(?:keep\s+(?:going|moving|doing)|do\s+not\s+stop|don't\s+stop|without\s+stopping)\b",
    re.IGNORECASE,
)
_FULL_BODY_ROTATION_GUIDANCE = (
    "Complete exactly one smooth 360-degree axial spin in place across 0-5s. Use the requested "
    "direction; when none is requested, rotate clockwise, and never change direction during the "
    "spin. 0-1250ms: rotate from front-facing to the first side profile. 1250-2500ms: continue "
    "in the same direction until the back of the head, shoulders, torso, hips, and heels directly "
    "faces the camera and the face is completely hidden; this rear view at 2500ms is mandatory. "
    "2500-3750ms: continue in that same direction to the opposite side profile. 3750-5000ms: "
    "continue in that same direction to the original front-facing pose and stop. Rotate the head, "
    "shoulders, torso, hips, and feet together around one vertical axis without translating. "
    "This is a 360-degree spin, never a 90-degree turn-and-return; do not reverse at a side "
    "profile."
)
_ACCESSORY_TRANSITION_GUIDANCE = (
    "Make the accessory transition visibly physical and direct: preserve any existing held prop, "
    "free the hand or hands required by the requested accessory, and visibly reach the accessory's "
    "actual worn location—face or head for eyewear, masks, hats, headwear, and hair accessories; "
    "neck or ear for necklaces and earrings; wrist, finger, or hand for watches, bracelets, rings, "
    "and gloves. Grasp the one real accessory already present there for removal, or bring the one "
    "real accessory from its visible source to that location when putting it on. Complete the "
    "requested transition exactly once. Never create a duplicate, skip the location-specific "
    "reach, or make another held prop disappear."
)
_ACTION_TERMS = (
    "raise",
    "lift",
    "lower",
    "tilt",
    "turn",
    "lean",
    "step",
    "stride",
    "walk",
    "shift",
    "nod",
    "shake",
    "wave",
    "bring",
    "open",
    "close",
    "hold",
    "touch",
    "wipe",
    "bounce",
    "bend",
    "extend",
    "draw",
    "sweep",
    "flick",
    "dip",
    "establish",
    "maintain",
    "replace",
    "change",
    "dress",
    "wear",
    "acquire",
    "pick",
    "take",
    "release",
    "transfer",
    "grasp",
    "present",
)
_BODY_ACTION_TERMS = re.compile(
    r"\b(?:arms?|hands?|wrists?|fingers?|shoulders?|heads?|necks?|torsos?|bodies|waists?|hips?|knees?|legs?|feet|foot)\b",
    re.IGNORECASE,
)
_INHERENTLY_WHOLE_BODY_TERMS = re.compile(
    r"\b(?:dance|jump|leap|hop|skip|crouch|squat|kneel|bow|twirl|whirl|march|run|jog|sway|wiggle|shuffle)(?:s|ed|ing)?\b",
    re.IGNORECASE,
)
_WHOLE_BODY_MOTION_TERMS = re.compile(
    r"\b(?:turn|spin|rotate|pivot|revolve|swivel|step|stride|walk|approach|retreat|advance)(?:s|ed|ing)?\b|\b(?:moves?|moving|moved|backs?|backing|backed)\s+(?:toward|towards|closer|nearer|away|back|forward|backward|backwards|up)\b|\b(?:stands?|standing|stood|sits?|sitting|sat)\s+(?:up|down)\b",
    re.IGNORECASE,
)
_STATIVE_ACTION_TERMS = frozenset(
    {"acquire", "change", "dress", "establish", "hold", "maintain", "present", "replace", "wear"}
)
_ADJECTIVAL_MOTION_TERMS = frozenset(
    {"bend", "close", "dip", "draw", "extend", "lower", "open", "shake", "shift", "wave"}
)


def _inflections(term: str) -> set[str]:
    variants = {term, f"{term}s", f"{term}ed", f"{term}ing"}
    if term.endswith("e"):
        variants |= {f"{term}d", f"{term[:-1]}ing"}
    return variants


def _motion_term_variants(term: str) -> set[str]:
    variants = _inflections(term)
    if term in _ADJECTIVAL_MOTION_TERMS:
        variants.discard(term)
    return variants


_SUBJECT_MOTION_TERMS = re.compile(
    "|".join(
        rf"\b{re.escape(variant)}\b"
        for term in (
            *(term for term in _ACTION_TERMS if term not in _STATIVE_ACTION_TERMS),
            "adjust",
            "blink",
            "clap",
            "cross",
            "fold",
            "gesture",
            "glance",
            "move",
            "point",
            "reach",
            "rotate",
            "rub",
            "smile",
            "spin",
            "tap",
        )
        for variant in _motion_term_variants(term)
    ),
    re.IGNORECASE,
)
_NOUN_BASED_BODY_EVENT = re.compile(
    r"\b(?:gives?|gave|giving|makes?|made|making|performs?|performed|performing|"
    r"completes?|completed|completing)\s+"
    r"(?:(?:one|a|an|single|small|gentle|brief|slow|subtle|slight|tiny|quick|short|"
    r"light|little|controlled|side-to-side)[,\s-]+){1,8}"
    r"(?:wave|nod|glance|blink|shrug)\b",
    re.IGNORECASE,
)
_ACTOR_CROSSES = re.compile(
    r"(?:\b(?:she|he|they|it|the\s+(?:subject|character|presenter))|<Subject1>)"
    r"\s+(?:[a-z]+ly\s+)?crosses\b",
    re.IGNORECASE,
)
_MOTION_ADJECTIVE_AFTER_DETERMINER = re.compile(
    r"\b(?:a|an|the|his|her|its|their)\s+"
    r"(?:(?:loosely|tightly|slightly|partly|partially|fully)\s+)?"
    r"(?:folded|crossed|extended|bent|cropped|curled|tucked|raised|lowered|pointed)\b",
    re.IGNORECASE,
)
_SUBJECT_APPEARANCE_PHRASES_RE = re.compile(
    r"\b(?:pointed(?:-|\s+)collars?|lean\s+build|cross\s+pendants?|"
    r"cross[-\s]?body\s+(?:straps?|bags?|purses?|satchels?|harnesses?)|"
    r"bow(?:\s+|-)?ties?|"
    r"bows?(?:\s+|-)?(?:clips?|headbands?|barrettes?|hairpins?|ribbons?|knots?|accents?|"
    r"details?|appliqu[eé]s?|motifs?|shaped|hair\s+ties?|scrunchies?)|"
    r"(?:running|jogging|dancing|dance|jumping)\s+(?:shoes?|sneakers?|pants|shorts|trousers|"
    r"jackets?|tops?|outfits?|costumes?|skirts?|leggings))\b|"
    r"\bbow\b(?=\s+(?:in|on|atop)\s+(?:his|her|their|the)\s+(?:hair|head)\b)|"
    r"\bbow\b(?=\s+(?:with\s+"
    r"(?:(?!\b(?:she|he|they|it|then|and)\b)[^,;.!?]){1,100}\s+)?"
    r"(?:sits?|rests?|(?:is\s+)?(?:tied|pinned|fastened|attached))\s+"
    r"(?:atop|on|in|at|around)\s+(?:(?:his|her|their|its|the)\s+)?"
    r"(?:head|hair|neck|collar|waist)\b)",
    re.IGNORECASE,
)
_NEGATIVE_CONSTRAINT_TERMS = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not|cannot|can't)\b",
    re.IGNORECASE,
)
_CONDITIONAL_CONSTRAINT_TERMS = re.compile(
    r"^\s*(?:if|when|unless)\b",
    re.IGNORECASE,
)
_POSITIVE_TARGET_TERMS = re.compile(
    r"\b(?:establish(?:es|ed|ing)?|final(?:ly)?|maintain(?:s|ed|ing)?|referenced|target)\b",
    re.IGNORECASE,
)
_R2V_FINAL_STATE_TERMS = re.compile(
    r"\b(?:solid referenced object|complete worn reference garment|"
    r"complete referenced environment|final held state)\b",
    re.IGNORECASE,
)
_STYLIZED_SUBJECT_TERMS = re.compile(
    r"\b(?:2d|3d)\s+animation\b|\b(?:animal|animated|anime|cartoon|chibi|creature|illustration|mascot|stylized|non-human|plush|toon|toy)\b|イラスト|アニメ",
    re.IGNORECASE,
)
_ENGLISH_SUBJECT_NOUN = re.compile(
    r"\b(?:adult|boy|character|child|creature|female|girl|human|male|man|mascot|"
    r"person|presenter|speaker|subject|warrior|woman)\b",
    re.IGNORECASE,
)
_NON_HUMAN_SUBJECT_TERMS = re.compile(
    r"\bnon-?human\b|\b(?:animal|beast|creature|mascot|plush|puppet)\b",
    re.IGNORECASE,
)
_HUMAN_SUBJECT_TERMS = re.compile(
    r"\b(?:man|men|woman|women|boy|girl|lady|gentleman|person|people|human|male|female|guy|kid|child|children|businessman|businesswoman)\b",
    re.IGNORECASE,
)
_FEMININE_SUBJECT_TERMS = re.compile(
    r"\b(?:woman|women|girl|girls|lady|ladies|female|she|her|hers|mother|daughter|sister|wife|actress|queen|princess|businesswoman|waitress|hostess)\b",
    re.IGNORECASE,
)
_MASCULINE_SUBJECT_TERMS = re.compile(
    r"\b(?:man|men|boy|boys|guy|guys|gentleman|gentlemen|male|he|him|his|father|son|brother|husband|actor|king|prince|businessman|waiter)\b",
    re.IGNORECASE,
)
_GENDERED_PRONOUN = re.compile(r"\b(?:he|him|his|himself|she|her|hers|herself)\b", re.IGNORECASE)
_CAMERA_HOLD_VERB = re.compile(
    r"\b(?:holds?|remains?|stays?|sits?|rests?|keeps?|does\s+not\s+move)\b",
    re.IGNORECASE,
)
_FUSABLE_CLAUSE_LEAD = re.compile(r"^(?:The|A|An|She|He|It|They|His|Her|Its|Their)\b")
_NEUTER_PRONOUN = {
    "he": "it",
    "him": "it",
    "his": "its",
    "himself": "itself",
    "she": "it",
    "hers": "its",
    "herself": "itself",
}
_HER_POSSESSIVE_FOLLOWER = re.compile(
    r"\s+(?:(?:own|left|right|upper|lower|outer|inner|entire|whole|small|large|"
    r"both|two|long|short|thick|grey|gray|dark|light)\s+)*"
    r"(?:arms?|hands?|wrists?|fingers?|palms?|claws?|paws?|shoulders?|heads?|necks?|"
    r"torsos?|bodies|body|waists?|hips?|knees?|legs?|feet|foot|tails?|ears?|"
    r"faces?|eyes?|eyebrows?|mouths?|lips?|jaws?|noses?|chins?|cheeks?|fur|whiskers?|"
    r"expressions?|gazes?|postures?|stances?|movements?|gestures?|"
    r"clothing|outfits?|garments?|coats?|jackets?|shirts?|dresses|hats?|badges?|"
    r"lanyards?|glasses|scarves|scarfs?|gloves?|shoes?)\b",
    re.IGNORECASE,
)
_NON_HUMAN_LITERAL = re.compile(r"\bnon-?human\b", re.IGNORECASE)
_ENGLISH_SUBJECT_BOUNDARY = re.compile(
    r"\s+(?:who|with|wears?|faces?|stands?|sits?|holds?|has|is|looks?)\b|[,;]",
    re.IGNORECASE,
)
_ENGLISH_PERSON_REFERENCE = re.compile(
    r"^(?P<possessive>His|Her|Their|Its)\b|"
    r"^(?P<subject>He|She|They|It|The character|The subject)\b",
    re.IGNORECASE,
)
_NEUTRAL_EXPRESSION_TERMS = re.compile(
    r"\b(?:emotionally\s+)?neutral\b",
    re.IGNORECASE,
)
_NON_NEUTRAL_EXPRESSION_TERMS = re.compile(
    r"\b(?:happy|happiness|smil(?:e|es|ing)|delight(?:ed)?|excited|sad|concerned|worried|angry|surprised|curious|hurt|defiant|frustrated|sincere)\b",
    re.IGNORECASE,
)


def parse_vidu_prompt_format(value: object) -> ViduPromptFormat:
    prompt_format = str(value or "json").strip().lower()
    if prompt_format not in VIDU_PROMPT_FORMATS:
        supported = ", ".join(sorted(VIDU_PROMPT_FORMATS))
        raise ValueError(
            f"unsupported Vidu prompt format: {prompt_format!r}; expected one of {supported}"
        )
    return prompt_format  # type: ignore[return-value]


def neutralize_vidu_prompt_document(
    prompt: Mapping[str, Any],
    *,
    baseline_prompt: Mapping[str, Any],
) -> dict[str, Any]:
    """Reset Subject motion, Performance, and Emotion to the neutral baseline while preserving current
    static fields and held items for speaking/idle boundaries."""

    baseline_subject = baseline_prompt.get("Subject")
    if not isinstance(baseline_subject, str) or not baseline_subject.strip():
        raise ValueError("baseline_prompt Subject must be a non-empty string")
    neutral = dict(prompt)
    neutral["Subject"] = baseline_subject
    neutral.pop("Performance", None)
    neutral.pop("Emotion", None)
    neutral.pop("Previous Action", None)
    return neutral


def front_facing_recovery_vidu_prompt_document(
    prompt: Mapping[str, Any],
    *,
    baseline_prompt: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one bounded turn that restores the baseline front-facing pose."""

    recovery = neutralize_vidu_prompt_document(
        prompt,
        baseline_prompt=baseline_prompt,
    )
    recovery["Performance"] = _FRONT_FACING_RECOVERY_PERFORMANCE
    return recovery


def encode_vidu_prompt(
    prompt: Mapping[str, Any],
    *,
    prompt_format: ViduPromptFormat,
    summary: str | None = None,
    static_subject: str | None = None,
    dynamic_subject: str | None = None,
    speech_phase: SpeechPromptPhase | str | None = None,
    neutral_body: bool = False,
) -> dict[str, Any]:
    from ..reference.queue import public_r2v_motion_prompt

    prompt = public_r2v_motion_prompt(prompt)
    if "text" in prompt:
        if set(prompt) != {"text"}:
            raise ValueError(
                "an encoded Vidu prompt cannot mix 'text' with canonical prompt fields"
            )
        if prompt_format != "markdown":
            raise ValueError("an encoded S3 Markdown prompt requires prompt_format='markdown'")
        # Only the canonical Avatar caption is accepted; it is returned as authored
        # and states its own speech phase and reference binding.
        return {"text": clean_markdown_baseline(prompt["text"])}
    if prompt_format == "json":
        encoded = {
            key: strip_prompt_field_label(value, str(key)) if isinstance(value, str) else value
            for key, value in prompt.items()
            if key
            not in {
                "Previous Action",
                EXPRESSION_REQUESTED_KEY,
                ACCESSORY_TRANSITION_KEY,
                INTERFACE_OP_KEY,
            }
        }
        if "Subject" in encoded:
            encoded["Subject"] = clean_marked_subject(str(encoded["Subject"]))
        return _apply_speech_phase_to_json(
            encoded,
            speech_phase,
            neutral_body=neutral_body,
        )
    return {
        "text": compose_s3_markdown(
            prompt,
            summary=summary,
            static_subject=static_subject,
            dynamic_subject=dynamic_subject,
            speech_phase=speech_phase,
            neutral_body=neutral_body,
        )
    }


def clean_markdown_baseline(value: object) -> str:
    """Validate an Avatar caption in the required Markdown format."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("encoded S3 Markdown must be a non-empty string")
    bodies = AVATAR_CAPTION.split(value)
    if bodies is None:
        expected = " → ".join(S3_MARKDOWN_SECTION_HEADINGS)
        raise ValueError(f"encoded S3 Markdown must contain exactly these sections: {expected}")
    for heading, body in bodies.items():
        if not body:
            raise ValueError(f"encoded S3 Markdown section is empty: {heading}")
    if _INTERNAL_SUBJECT_MARKER.search(value):
        raise ValueError("encoded S3 Markdown cannot contain internal Subject markers")
    return _without_field_labels(value)


def resolve_vidu_prompt_document(
    value: Mapping[str, object] | str,
    *,
    baseline: Mapping[str, object] | str,
) -> dict[str, str]:
    """Convert a canonical JSON prompt or rendered S3 Markdown string into a canonical
    `ViduPromptDocument`."""

    document = value
    if isinstance(document, Mapping) and set(document) == {"text"}:
        document = document["text"]
    try:
        parsed = coerce_baseline_mapping(document)
    except ValueError:
        parsed = {
            **coerce_baseline_mapping(baseline),
            "Performance": _markdown_action_for_document(document),
        }
    return {str(key): str(item).strip() for key, item in parsed.items() if str(item).strip()}


def _markdown_action_for_document(value: object) -> str:
    """Return only this turn's action from a rendered Avatar caption.

    The Dynamic Description opens with static framing and continues with the
    timed action, so the action paragraphs are kept and the framing is dropped.
    The package-owned baseline still supplies everything settled.
    """

    bodies = AVATAR_CAPTION.split(clean_markdown_baseline(value))
    return _caption_action(bodies["Shot Overview"], bodies["Dynamic Description"])


_STATIC_FRAMING_OPENING = re.compile(
    r"^(?:(?:A|An|The)\s+)*(?:locked-off|eye-level|static|fixed)[^.!?]*[.!?]\s*",
    re.IGNORECASE,
)
_PACKAGE_BOILERPLATE = re.compile(
    r"^(?:"
    r"[^.]*\bstays? silent with (?:her|his|their) lips resting gently together in one closed, still shape[^.]*\."
    r"|Execute only the requested number of repetitions\."
    r"|After the final requested repetition[^.]*\."
    r")$",
    re.IGNORECASE,
)


def _caption_action(summary: str, complete: str) -> str:
    """Return the action a canonical caption states, without its static setup.

    Only the opening framing sentence and the package's own fixed instructions
    are removed. Any user action, camera movement or explicit timing that
    follows is preserved as written.
    """

    paragraphs = [
        part.strip() for part in complete.split("\n\n") if part.strip()
    ]
    cleaned: list[str] = []
    for index, paragraph in enumerate(paragraphs):
        if index == 0:
            paragraph = re.sub(
                r"^At \d+(?:\.\d+)?-\d+(?:\.\d+)? seconds,\s*", "", paragraph
            )
            paragraph = _STATIC_FRAMING_OPENING.sub("", paragraph, count=1)
        if paragraph.strip() and not _PACKAGE_BOILERPLATE.match(paragraph.strip()):
            cleaned.append(paragraph.strip())
    action = " ".join(cleaned).strip()
    return action or summary.strip()


def compose_s3_markdown(
    prompt: Mapping[str, Any],
    *,
    summary: str | None = None,
    static_subject: str | None = None,
    dynamic_subject: str | None = None,
    speech_phase: SpeechPromptPhase | str | None = None,
    neutral_body: bool = False,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
) -> str:
    """Render a canonical Recap document as the seven-section Avatar caption."""

    prepared = PreparedS3Prompt(
        prompt,
        summary=summary,
        static_subject=static_subject,
        dynamic_subject=dynamic_subject,
        speech_phase=speech_phase,
        neutral_body=neutral_body,
        caption_window_seconds=caption_window_seconds,
    )
    dynamic = prepared.dynamic()
    parts = prepared.sections(dynamic)
    if input_aspect_ratio is not None:
        # The aspect control stays validated even though the caption no longer
        # renders an aspect-ratio section; the request carries the value.
        if input_aspect_ratio <= 0:
            raise ValueError("input_aspect_ratio must be positive")
        from .text import snapped_aspect_ratio

        snapped_aspect_ratio(input_aspect_ratio)
    subject_entity = parts["Subject Entity"].strip() or "The subject remains as shown."
    scene_entity = parts["Scene Entity"].strip()
    subject_scene = f"<Subject1>: {subject_entity}"
    if scene_entity:
        subject_scene = f"{subject_scene}\n<Scene1>: {scene_entity}"
    anchor = parts["Subject Entity"].strip()
    # Tag the body, not the timed lead, so a leading pronoun still resolves.
    body = _with_entity_references(dynamic.body.lstrip(" ,，:："), anchor, scene_entity)
    summary_text = _with_entity_references(parts["Shot Overview"], anchor, scene_entity)
    if scene_entity:
        summary_text = _declare_scene_in_body(summary_text, scene_entity)
        body = _declare_scene_in_body(body, scene_entity)
    bodies = {
        "Multimodal Input Description": NONE_SECTION_BODY,
        "Visual Style": parts["Visual Style"],
        "Static Description": subject_scene,
        "Retention Analysis": NONE_SECTION_BODY,
        "Shot Overview": summary_text,
        "Dynamic Description": f"At 0.0-{dynamic.local_span} seconds, {body}",
        "Frame Overlays": NO_OVERLAY_BODY,
    }
    return AVATAR_CAPTION.render(bodies)


def _declare_scene_in_body(text: str, scene: str) -> str:
    """Name the declared scene once, before the action, when the body omits it."""

    value = text.strip()
    if not value or "<Scene1>" in value or not scene:
        return value
    # Person nouns are already tagged, so only a plain leading pronoun needs
    # lowercasing to sit after the comma.
    lead = value[0].lower() + value[1:] if value[:3] in ("She", "He ", "The", "They") else value
    return f"In <Scene1>, {lead}"


def _with_entity_references(text: str, anchor: str, scene: str = "") -> str:
    """Tag the declared subject and scene by name wherever the body names them."""

    if not text or not (anchor or scene):
        return text
    from .text import _tag_entities

    return _tag_entities(text, anchor=anchor, scene=scene)


@dataclass(frozen=True)
class TimedDynamic:
    """Dynamic Description clock and narrative body before consumer-specific formatting."""

    start: str
    end: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.start}-{self.end}s {self.body}"

    @property
    def local_span(self) -> str:
        return f"{max(float(self.end) - float(self.start), 0.0):.1f}"


def compose_s3_semantic_parts(
    prompt: Mapping[str, Any],
    *,
    summary: str | None = None,
    static_subject: str | None = None,
    dynamic_subject: str | None = None,
    speech_phase: SpeechPromptPhase | str | None = None,
    neutral_body: bool = False,
    caption_window_seconds: float = 5.0,
) -> dict[str, str]:
    """Build the semantic parts one S3 caption is assembled from: four rendered bodies plus the
    subject and scene entity strings."""

    return PreparedS3Prompt(
        prompt,
        summary=summary,
        static_subject=static_subject,
        dynamic_subject=dynamic_subject,
        speech_phase=speech_phase,
        neutral_body=neutral_body,
        caption_window_seconds=caption_window_seconds,
    ).sections()


class PreparedS3Prompt:
    """Canonical Recap fields cleaned once for the Dynamic Description and the other sections."""

    def __init__(
        self,
        prompt: Mapping[str, Any],
        *,
        summary: str | None = None,
        static_subject: str | None = None,
        dynamic_subject: str | None = None,
        speech_phase: SpeechPromptPhase | str | None = None,
        neutral_body: bool = False,
        caption_window_seconds: float = 5.0,
    ) -> None:
        from .reference_caption import validate_caption_window_seconds

        self.window = validate_caption_window_seconds(caption_window_seconds)
        self.values = values = {
            str(key): _clean(strip_prompt_field_label(value, str(key)))
            for key, value in prompt.items()
        }
        raw_subject = str(prompt.get("Subject") or "")
        subject_segments, subject_kinds = parse_marked(raw_subject)
        subject_is_marked = bool(subject_segments)
        self.subject = subject = (
            rebuild_clean(subject_segments) if subject_is_marked else clean_marked_subject(raw_subject)
        )
        self.subject_style_context = " ".join((subject, values.get("Style", "")))
        self.stylized_subject = stylized_subject = (
            _STYLIZED_SUBJECT_TERMS.search(self.subject_style_context) is not None
        )
        performance = _without_fixed_lip_state(
            values.get("Performance", ""),
            preserve_mouth_expression=not stylized_subject,
        )
        emotion = _without_fixed_lip_state(
            values.get("Emotion", ""),
            preserve_mouth_expression=not stylized_subject,
        )
        phase = SpeechPromptPhase(speech_phase) if speech_phase is not None else None
        if neutral_body:
            performance = ""
        if speech_phase is not None:
            performance = _without_speaking_activity(performance)
            emotion = _without_speaking_activity(emotion)
        if phase is SpeechPromptPhase.IDLE:
            emotion = ""
        stylized_speaking = phase is SpeechPromptPhase.SPEAKING and stylized_subject
        if (
            stylized_speaking
            and _NEUTRAL_EXPRESSION_TERMS.search(emotion)
            and not _NON_NEUTRAL_EXPRESSION_TERMS.search(emotion)
        ):
            emotion = ""
        self.performance = performance
        self.emotion = emotion
        self.speech_phase = speech_phase
        self.neutral_body = neutral_body
        explicit_static_subject = clean_marked_subject(_clean(static_subject))
        explicit_dynamic_subject = clean_marked_subject(_clean(dynamic_subject))
        has_explicit_dynamic = dynamic_subject is not None
        self.stable_camera, self.dynamic_camera = _camera_framing_and_move(
            values.get("Camera Language", "")
        )

        unmarked_static, unmarked_dynamic = (
            ("", "") if subject_is_marked else _split_unmarked_subject(subject)
        )
        if (
            emotion
            and unmarked_static
            and _EXPRESSION_WORD_RE.search(unmarked_static) is not None
            and emotion.casefold() not in unmarked_static.casefold()
        ):
            superseded = _drop_expression_sentences(unmarked_static)
            if superseded:
                unmarked_static = superseded

        def marked(static: bool) -> str:
            return rebuild_clean(
                {
                    number: text
                    for number, text in subject_segments.items()
                    if (subject_kinds.get(number) == "S") is static
                }
            )

        marked_static = marked(True) if subject_is_marked else ""
        self.subject_anchor_source = (
            explicit_static_subject
            if static_subject is not None
            else marked_static or unmarked_static or (subject if not subject_is_marked else "")
        )
        self.subject_anchor = _subject_anchor(self.subject_anchor_source)
        marked_dynamic = marked(False) if subject_is_marked else ""
        resolved_dynamic = _without_fixed_lip_state(
            explicit_dynamic_subject if has_explicit_dynamic else marked_dynamic or unmarked_dynamic,
            preserve_mouth_expression=not stylized_subject,
        )
        if speech_phase is not None:
            resolved_dynamic = _without_speaking_activity(resolved_dynamic)
        if stylized_speaking:
            resolved_dynamic = _without_stylized_neutral_expression(resolved_dynamic)
        self.resolved_dynamic = resolved_dynamic
        # The dynamic subject summarises an intent only when authored apart from the static one.
        self.intent_summary_source = (
            resolved_dynamic if has_explicit_dynamic or subject_is_marked or unmarked_static else ""
        )
        self.explicit_summary = clean_marked_subject(_clean(summary))
        self.accessory_transition = bool(str(prompt.get(ACCESSORY_TRANSITION_KEY) or "").strip())

    def dynamic(self) -> TimedDynamic:
        """Build the Dynamic Description narrative and its authored clock."""

        performance = self.performance
        resolved_dynamic = self.resolved_dynamic
        motion_detail = _without_time_range(performance or resolved_dynamic)
        motion_detail = _normalize_first_person_reference(motion_detail, self.subject_anchor)
        if _is_non_human_subject(self.subject_style_context):
            motion_detail = _neuter_gendered_pronouns(motion_detail)
        full_rotation_guidance = full_body_rotation_guidance(
            " ".join(
                (
                    self.explicit_summary,
                    self.subject,
                    resolved_dynamic,
                    performance,
                    motion_detail,
                )
            )
        )
        timing_match = _TIMED_DESCRIPTION.match(
            performance or resolved_dynamic or self.explicit_summary
        )
        if full_rotation_guidance:
            start, end = "0", "5"
        elif timing_match:
            start, end = (timing_match.group(name).replace("．", ".") for name in ("start", "end"))
        else:
            start, end = "0", ("5" if self.window == 5.0 else str(self.window))
        camera_directed = _contains_camera_direction(motion_detail)
        dynamic_parts = [
            "" if camera_directed else _stable_camera_lead(self.stable_camera),
            _speech_phase_instruction(self.speech_phase, self.subject_style_context, motion_detail),
            full_rotation_guidance,
            _compact_motion_text(
                motion_detail,
                max_chars=1000,
            ),
            _ACCESSORY_TRANSITION_GUIDANCE
            if self.accessory_transition and not self.neutral_body
            else "",
            _action_completion_instruction(
                " ".join((self.subject, resolved_dynamic, performance)),
                has_action=bool(performance),
            ),
            _neutral_body_stability_instruction(self.speech_phase) if self.neutral_body else "",
            _compact_text(
                self.emotion,
                max_chars=180,
            ),
            _compact_text(
                "" if camera_directed else self.dynamic_camera,
                max_chars=400,
            ),
        ]
        body = _with_camera_fused_into_lead(_join_dynamic_parts(dynamic_parts))
        return TimedDynamic(start, end, body)

    def sections(self, dynamic: TimedDynamic | None = None) -> dict[str, str]:
        """Render the four section bodies plus the subject and scene entity strings."""

        if dynamic is None:
            dynamic = self.dynamic()
        values = self.values
        performance = self.performance
        emotion = self.emotion
        r2v_summary_source = performance if _R2V_FINAL_STATE_TERMS.search(performance) else ""
        summary_source = _without_fixed_lip_state(
            _without_time_range(
                self.explicit_summary
                or r2v_summary_source
                or self.intent_summary_source
                or performance
                or emotion
                or self.subject
            ),
            preserve_mouth_expression=not self.stylized_subject,
        )
        if self.speech_phase is not None:
            summary_source = _without_speaking_activity(summary_source)
        summary_text = _action_summary(
            summary_source,
            prefer_target_state=bool(_R2V_FINAL_STATE_TERMS.search(summary_source)),
        )
        if not summary_text:
            summary_text = "The subject remains in the described scene."
        summary_text = _normalize_first_person_reference(summary_text, self.subject_anchor)
        summary_text = _summary_with_emotion(summary_text, emotion)
        summary_text = _with_speaking_context(summary_text, self.speech_phase)
        if _is_non_human_subject(self.subject_style_context):
            summary_text = _neuter_gendered_pronouns(summary_text)

        additional_information = values.get("Additional Information", "")
        constraints = (
            _constraint_sentence(additional_information)
            if additional_information and additional_information.lower() != "none"
            else ""
        )
        subject_sentence = _as_sentence(
            _without_fixed_lip_state(
                self.subject_anchor_source,
                preserve_mouth_expression=not self.stylized_subject,
            )
        )
        item_sentence = _item_sentence(values.get("Item", ""))
        scene_parts = [
            _as_sentence(values.get("Environment", "")),
            _as_sentence(self.stable_camera),
            _as_sentence(values.get("Lighting", "")),
        ]
        static_parts = [subject_sentence, item_sentence, *scene_parts, constraints]
        static = "\n\n".join(part for part in static_parts if part)
        if not static:
            static = "The stable visual appearance follows the supplied reference image."

        return {
            "Visual Style": _single_sentence(_as_sentence(_expanded_style(values.get("Style", "")))),
            "Shot Overview": summary_text,
            "Dynamic Description": dynamic.text,
            "Static Description": static,
            "Subject Entity": " ".join(
                part for part in (subject_sentence, item_sentence, constraints) if part
            ),
            "Scene Entity": " ".join(part for part in scene_parts if part),
        }


def _sentences(text: str) -> list[str]:
    """Split text at sentence punctuation, dropping blank pieces."""

    return [sentence.strip() for sentence in _SENTENCE_BOUNDARY.split(text) if sentence.strip()]


def _as_sentence(value: str) -> str:
    text = _clean(value)
    if text and text[-1] not in ".!?。！？":
        text += "."
    return text


def _first_sentence(value: str) -> str:
    return next(iter(_sentences(_clean(value))), "")


def _action_completion_instruction(context: str, *, has_action: bool) -> str:
    if (
        not has_action
        or _EXPLICIT_CONTINUATION_TERMS.search(context)
        or _R2V_FINAL_STATE_TERMS.search(context)
    ):
        return ""
    return _ACTION_COMPLETION_INSTRUCTION


def _subject_anchor(value: str) -> str:
    """Extract a short explicit subject noun phrase from the static identity."""

    first = _first_sentence(value).strip().rstrip(".!?。！？")
    if not first:
        return ""
    boundary = _ENGLISH_SUBJECT_BOUNDARY.search(first)
    candidate = first[: boundary.start()] if boundary is not None else first
    candidate = candidate.strip().rstrip(",;")
    candidate = re.sub(
        r"\s+(?:around|aged?)\s+(?:\w+(?:[- ]\w+)?|\d+(?:\s+years?\s+old)?)$",
        "",
        candidate,
        flags=re.IGNORECASE,
    )
    if not candidate or _ENGLISH_SUBJECT_NOUN.search(candidate) is None:
        return ""
    if _ENGLISH_PERSON_REFERENCE.match(candidate):
        return ""
    return candidate


def _is_non_human_subject(subject_context: str) -> bool:
    if not _NON_HUMAN_SUBJECT_TERMS.search(subject_context):
        return False
    return not _HUMAN_SUBJECT_TERMS.search(_NON_HUMAN_LITERAL.sub(" ", subject_context))


def _neuter_gendered_pronouns(value: str) -> str:
    """Rewrite third-person gendered pronouns to `it`/`its` when the subject is unambiguously
    non-human."""

    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        lowered = word.casefold()
        if lowered == "her":
            if not _HER_POSSESSIVE_FOLLOWER.match(value[match.end() :]):
                return word
            neuter = "its"
        else:
            neuter = _NEUTER_PRONOUN[lowered]
        return neuter[:1].upper() + neuter[1:] if word[:1].isupper() else neuter

    return _GENDERED_PRONOUN.sub(replace, value)


def _normalize_first_person_reference(value: str, subject_anchor: str) -> str:
    """Replace the first pronoun-led person sentence with an explicit subject."""

    text = _clean(value)
    anchor = _clean(subject_anchor).rstrip(".!?。！？")
    if not text or not anchor:
        return text
    sentences = _sentences(text)
    for index, sentence in enumerate(sentences):
        english = _ENGLISH_PERSON_REFERENCE.match(sentence)
        if english is not None:
            if english.group("possessive"):
                possessive = f"{anchor}'" if anchor.casefold().endswith("s") else f"{anchor}'s"
                sentences[index] = possessive + sentence[english.end() :]
            else:
                sentences[index] = anchor + sentence[english.end() :]
            break
    return " ".join(sentences)


def _with_speaking_context(
    summary: str,
    phase: SpeechPromptPhase | str | None,
) -> str:
    """Add the runtime-owned speaking phase to the Shot Overview as its own sentence."""

    text = _clean(summary)
    if (
        not text
        or phase is None
        or SpeechPromptPhase(phase) is not SpeechPromptPhase.SPEAKING
        or _SPEECH_ACTIVITY_TERMS.search(text)
    ):
        return text
    return f"{_as_sentence(text)} {_SPEAKING_SENTENCE}"


def _stable_camera_lead(value: str) -> str:
    camera = _clean(value)
    if not camera:
        return ""
    sentences = _sentences(camera)[:2]
    lead = " ".join(sentences)
    return _as_sentence(_compact_text(lead, max_chars=260))


def _single_sentence(value: str) -> str:
    sentences = [sentence.rstrip(".!?。！？；;") for sentence in _sentences(_clean(value))]
    if len(sentences) <= 1:
        return _as_sentence(sentences[0]) if sentences else ""
    sentences[1:] = [
        re.sub(r"^(The|A|An)\b", lambda match: match.group(1).lower(), sentence)
        for sentence in sentences[1:]
    ]
    return _as_sentence("; ".join(sentences))


def _join_dynamic_parts(parts: list[str]) -> str:
    cleaned = [part.strip() for part in parts if part.strip()]
    return " ".join(cleaned)


def _camera_hold_clause(camera: str) -> str:
    """Shortest leading clause of a camera sentence that still states the framing."""

    clauses = [clause for clause in re.split(r"\s*[;,]\s*", camera.rstrip(".!?")) if clause]
    for index, clause in enumerate(clauses):
        if _CAMERA_HOLD_VERB.search(clause):
            return ", ".join(clauses[: index + 1])
    return ""


def _with_camera_fused_into_lead(dynamic: str) -> str:
    """Fold the initial camera-framing sentence into the following action clause so STI2V captions open
    with a single combined clause."""

    body = _clean(dynamic)
    if not body:
        return body
    sentences = _sentences(body)
    if len(sentences) < 2:
        return body
    camera, follow = sentences[0], sentences[1]
    if not _contains_camera_direction(camera) or _contains_camera_direction(follow):
        return body
    if not _FUSABLE_CLAUSE_LEAD.match(follow):
        return body
    head = _camera_hold_clause(camera)
    if not head:
        return body
    fused = _as_sentence(f"{head} as {follow[0].lower()}{follow[1:]}")
    return " ".join([fused, *sentences[2:]])


def pop_expression_requested(prompt: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return the prompt without the internal expression flag."""

    data = dict(prompt)
    return data, bool(data.pop(EXPRESSION_REQUESTED_KEY, False))


def _without_fixed_lip_state(
    value: str,
    *,
    preserve_mouth_expression: bool = True,
) -> str:
    cleaned = strip_mouth_state(
        value,
        preserve_expression=preserve_mouth_expression,
        preserve_corners=preserve_mouth_expression,
    )
    return _as_sentence(cleaned) if cleaned and cleaned != value else cleaned


def _without_speaking_activity(value: str) -> str:
    """Remove authored speech-timing clauses so the runtime phase owns articulation."""

    retained = []
    for sentence in _sentences(_clean(value)):
        match = _SPEECH_ACTIVITY_TERMS.search(sentence)
        if match is None:
            retained.append(sentence)
            continue

        prefix = sentence[: match.start()].rstrip(" ,;，；")
        prefix = re.sub(
            r"\s+(?:and|while|as|with)"
            r"(?:\s+(?:the|her|his|their|its|she|he|they|it))?$",
            "",
            prefix,
            flags=re.IGNORECASE,
        ).rstrip(" ,;，；")
        prefix_is_only_timing = re.fullmatch(
            r"(?:from\s+)?\d+(?:\.\d+)?\s*(?:to|[-–])\s*"
            r"\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds)?",
            prefix,
            re.IGNORECASE,
        )
        prefix_is_only_subject = re.fullmatch(
            r"(?:the\s+(?:character|subject|person|presenter)|s?he|they|it|<Subject\d+>)",
            prefix,
            re.IGNORECASE,
        )
        prefix_is_only_connective = re.fullmatch(
            r"(?:while|as|when)(?:\s+(?:the\s+(?:character|subject|person|presenter)|s?he|they|"
            r"it|<Subject\d+>)(?:\s+(?:is|are))?)?",
            prefix,
            re.IGNORECASE,
        )
        if (
            prefix
            and prefix_is_only_timing is None
            and prefix_is_only_subject is None
            and prefix_is_only_connective is None
            and not re.search(
                r"\b(?:continue[sd]?|keep[sd]?|prevent(?:s|ed)?|stop(?:s|ped)?|"
                r"interrupt(?:s|ed)?)(?:\s+the)?$",
                prefix,
                re.IGNORECASE,
            )
        ):
            retained.append(_as_sentence(prefix))

        suffix = sentence[match.end() :]
        main_clause = re.search(r"[,，]\s*(.+)$", suffix)
        if prefix_is_only_connective is not None and main_clause is not None:
            clause = main_clause.group(1).strip()
            clause = _without_speaking_activity(_as_sentence(clause[:1].upper() + clause[1:]))
            if clause:
                retained.append(clause)
            continue
        action_suffix = re.search(
            r"\b(?:and|while|as|then)\b\s+(.+)$",
            suffix,
            re.IGNORECASE,
        )
        if action_suffix is not None:
            candidate = action_suffix.group(1).strip()
            lowered = candidate.casefold()
            if _action_term_count(lowered):
                if prefix_is_only_subject is not None and _action_term_count(lowered.split()[0]):
                    candidate = f"{prefix} {candidate}"
                retained.append(_as_sentence(candidate))
            elif (
                prefix_is_only_subject is not None
                and re.match(r"[a-z]+ing\b", lowered)
                and not re.search(r"\b(?:lips?|mouth|jaw|teeth)\b", lowered)
            ):
                retained.append(_as_sentence(f"{prefix} is {candidate}"))
    return " ".join(retained)


def neutralize_speech_phase_text(
    value: str,
    *,
    preserve_mouth_expression: bool = True,
) -> str:
    """Remove authored speaking activity and fixed lip-state instructions."""

    return _without_speaking_activity(
        _without_fixed_lip_state(
            value,
            preserve_mouth_expression=preserve_mouth_expression,
        )
    )


def strip_generated_background_audio(value: str) -> str:
    """Remove explicit background-audio clauses while preserving visual descriptions, quoted content,
    dance rhythm, visible performance, and line breaks."""

    return re.sub(r"[^\r\n]+", lambda match: _without_background_audio_line(match[0]), value)


def _without_background_audio_line(value: str) -> str:
    marker = "\ufffc"
    while marker in value:
        marker += "\ufffc"
    quotes: list[str] = []

    def protect_quote(match: re.Match[str]) -> str:
        quotes.append(match[0])
        return f"{marker}{len(quotes) - 1}{marker}"

    masked = _BACKGROUND_AUDIO_QUOTED_TEXT.sub(protect_quote, value)
    boundaries = [0, *(match.end() for match in _SENTENCE_BOUNDARY.finditer(masked))]
    if boundaries[-1] != len(masked):
        boundaries.append(len(masked))
    retained = []
    changed = False
    for start, end in zip(boundaries, boundaries[1:]):
        sentence = masked[start:end]
        search_text = masked[start:end]
        spans = []
        for match in _BACKGROUND_AUDIO_CLAUSE.finditer(search_text):
            prefix = search_text[: match.start()].rstrip()
            suffix = search_text[match.end() :].lstrip()
            if prefix and prefix[-1] not in ",;，；" and not match["connector"]:
                continue
            if re.search(
                r"\b(?:read(?:s|ing)?|say(?:s|ing)?|labelled|labeled|display(?:s|ing)?|"
                r"words?|text|lettering)\s*[:,;，；：]*$",
                prefix,
                re.IGNORECASE,
            ):
                continue
            if match["connector"] and re.search(
                r"\b(?:in time|in sync|to the rhythm|along)\s*$",
                prefix,
                re.IGNORECASE,
            ):
                continue
            if (
                suffix
                and suffix[0] not in ",;.!?，；。！？"
                and not re.match(r"(?:and|as|while|then|but)\b", suffix, re.IGNORECASE)
            ):
                continue
            spans.append((match.start(), match.end()))
        if not spans:
            retained.append(sentence.strip())
            continue
        changed = True
        pieces = []
        cursor = 0
        for left, right in spans:
            pieces.append(sentence[cursor:left])
            cursor = right
        pieces.append(sentence[cursor:])
        text = _clean("".join(pieces))
        text = re.sub(r"\s+([,;.!?，；。！？])", r"\1", text)
        text = re.sub(r"([,;，；])(?:\s*[,;，；])+", r"\1", text)
        text = re.sub(r"[,;，；]\s*([.!?。！？])", r"\1", text)
        text = text.strip(" ,;，；")
        text = re.sub(r"^(?:and|as|while)\s+", "", text, flags=re.IGNORECASE)
        timing = re.sub(r"^(?:At|From)\s+", "", text.strip(" .!?。！？"), flags=re.IGNORECASE)
        if _TIMED_DESCRIPTION.fullmatch(timing):
            continue
        if text.strip(" .!?。！？"):
            retained.append(_as_sentence(text[:1].upper() + text[1:]))
    if not changed:
        return value
    result = " ".join(part for part in retained if part)
    for index, quote in enumerate(quotes):
        result = result.replace(f"{marker}{index}{marker}", quote)
    return result


def _without_stylized_neutral_expression(value: str) -> str:
    return " ".join(
        sentence
        for sentence in _sentences(_clean(value))
        if not _NEUTRAL_EXPRESSION_TERMS.search(sentence)
    )


def _neutral_body_stability_instruction(
    phase: SpeechPromptPhase | str | None,
) -> str:
    if phase is not None and SpeechPromptPhase(phase) is SpeechPromptPhase.IDLE:
        return _IDLE_NEUTRAL_BODY_STABILITY_INSTRUCTION
    return _NEUTRAL_BODY_STABILITY_INSTRUCTION


def _subject_pronouns(subject_context: str) -> tuple[str, str]:
    """Pick the pronoun pair the STI2V captions use for their speech clause."""

    if _is_non_human_subject(subject_context):
        return "It", "its"
    if _FEMININE_SUBJECT_TERMS.search(subject_context):
        return "She", "her"
    if _MASCULINE_SUBJECT_TERMS.search(subject_context):
        return "He", "his"
    return "The subject", "their"


def _speech_phase_instruction(
    phase: SpeechPromptPhase | str | None,
    subject_context: str = "",
    action_context: str = "",
) -> str:
    if phase is None:
        return ""
    resolved = SpeechPromptPhase(phase)
    pronoun, possessive = _subject_pronouns(subject_context)
    stylized = bool(_STYLIZED_SUBJECT_TERMS.search(subject_context))
    mouth_action = bool(_MOUTH_ACTION_TERMS.search(action_context))
    if resolved is SpeechPromptPhase.SPEAKING:
        if mouth_action:
            clause = (
                _STYLIZED_MOUTH_ACTION_SPEAKING_LIP_CLAUSE
                if stylized
                else _MOUTH_ACTION_SPEAKING_LIP_CLAUSE
            )
        else:
            clause = _STYLIZED_SPEAKING_LIP_CLAUSE if stylized else _SPEAKING_LIP_CLAUSE
    elif mouth_action:
        clause = (
            _STYLIZED_MOUTH_ACTION_IDLE_LIP_CLAUSE if stylized else _MOUTH_ACTION_IDLE_LIP_CLAUSE
        )
    else:
        clause = _STYLIZED_IDLE_LIP_CLAUSE if stylized else _IDLE_LIP_CLAUSE
    return _as_sentence(clause.format(pronoun=pronoun, possessive=possessive))


def _apply_speech_phase_to_json(
    prompt: Mapping[str, Any],
    phase: SpeechPromptPhase | str | None,
    *,
    neutral_body: bool,
) -> dict[str, Any]:
    encoded = dict(prompt)
    if phase is None:
        return encoded

    resolved_phase = SpeechPromptPhase(phase)
    subject_context = " ".join(str(encoded.get(field) or "") for field in ("Subject", "Style"))
    subject = encoded.get("Subject")
    if isinstance(subject, str):
        cleaned_subject = neutralize_speech_phase_text(
            subject,
            preserve_mouth_expression=resolved_phase is SpeechPromptPhase.SPEAKING,
        )
        if cleaned_subject:
            encoded["Subject"] = clean_marked_subject(cleaned_subject)

    performance = encoded.get("Performance")
    performance_text = performance if isinstance(performance, str) else ""
    performance_text = neutralize_speech_phase_text(
        performance_text,
        preserve_mouth_expression=resolved_phase is SpeechPromptPhase.SPEAKING,
    )
    if neutral_body:
        performance_text = ""
    if resolved_phase is SpeechPromptPhase.IDLE:
        encoded.pop("Emotion", None)

    phase_instructions = " ".join(
        part
        for part in (
            _speech_phase_instruction(resolved_phase, subject_context, performance_text),
            (_neutral_body_stability_instruction(resolved_phase) if neutral_body else ""),
        )
        if part
    )
    encoded["Performance"] = " ".join(
        part for part in (phase_instructions, performance_text) if part
    )
    return encoded


_ITEM_DESCRIPTION_VERB = re.compile(
    r"\b(?:is|are|was|were|am|be|been|being|"
    r"has|have|had|having|"
    r"contains?|contained|containing|features?|featured|featuring|"
    r"wears?|wore|worn|wearing|holds?|held|holding|"
    r"shows?|showed|shown|showing|displays?|displayed|displaying|"
    r"carries|carried|carrying|bears?|bore|borne|sports?|sported|"
    r"measures?|measured|comes?|came|sits?|sat|sitting|stands?|stood|standing|"
    r"rests?|rested|resting|remains?|remained|remaining|"
    r"opens?|opened|opening|closes?|closed|closing|"
    r"seals?|sealed|sealing|wraps?|wrapped|wrapping|ties?|tied|tying|"
    r"made|styled|finished|trimmed|accented|detailed|decorated|"
    r"removed|applied|attached|fastened|secured|added|set|placed)\b",
    re.IGNORECASE,
)


def _item_sentence(value: str) -> str:
    item = _clean(value)
    if not item:
        return ""
    if _ITEM_DESCRIPTION_VERB.search(item):
        return _as_sentence(item)
    return _as_sentence(f"{item.rstrip('.!?')} is currently visible")


def _constraint_sentence(value: str) -> str:
    is_resolved_r2v = value.lstrip().startswith("Current resolved R2V baseline")
    if is_resolved_r2v:
        constraint = _compact_text(
            value,
            max_chars=1200,
        )
    else:
        constraint = _compact_constraint(value)
    if not constraint:
        return ""
    prefix = "Additional constraints: "
    return _as_sentence(f"{prefix}{constraint}")


def _compact_constraint(value: str) -> str:
    """Compact caller constraints to the character budget while keeping the authoritative
    committed-posture constraint and its final framing sentence intact."""

    text = _clean(value)
    position = text.find(POSTURE_STATE_MARKER)
    if position == -1:
        return _compact_text(text, max_chars=420)
    other = text[:position].strip()
    posture = text[position:].strip()
    if not other:
        return posture
    compacted = _compact_text(other, max_chars=420)
    return " ".join(part for part in (compacted, posture) if part)


_IDENTITY_HEAD_RE = re.compile(
    r"^(?:an?|the)\s+(?:[\w'’-]+\s+){0,7}?(?:woman|man|girl|boy|lady|person|child|teen(?:ager)?|"
    r"male|female|gentleman|guy|figure|character)\b(?:\s+(?:in|with|wearing|who|aged|of|from)\b|[,.])",
    re.IGNORECASE,
)


def _split_unmarked_subject(subject: str) -> tuple[str, str]:
    sentences = _sentences(subject)
    if len(sentences) >= 6:
        static, tail = sentences[:-3], sentences[-3:]
    elif len(sentences) >= 4:
        static, tail = sentences[:-2], sentences[-2:]
    elif len(sentences) == 3:
        static, tail = sentences[:-1], sentences[-1:]
    else:
        static, tail = [], sentences
    moving = [
        sentence
        for sentence in tail
        if _describes_subject_motion(sentence)
        and not (sentence is sentences[0] and _IDENTITY_HEAD_RE.match(sentence))
    ]
    if not moving:
        still_sentences, moving_sentences = list(sentences), []
    else:
        moved = {id(sentence) for sentence in moving}
        still_sentences = [*static, *(s for s in tail if id(s) not in moved)]
        moving_sentences = list(moving)
    return " ".join(still_sentences), " ".join(moving_sentences)


def _drop_expression_sentences(value: str) -> str:
    """Remove the expression sentences from a static half, keeping the rest."""

    kept = [
        sentence
        for sentence in _sentences(_clean(value))
        if _EXPRESSION_WORD_RE.search(sentence) is None
    ]
    return " ".join(kept).strip()


def _describes_subject_motion(sentence: str) -> bool:
    """Whether a blended-Subject sentence moves the subject rather than dressing it."""

    if _NOUN_BASED_BODY_EVENT.search(sentence) or _ACTOR_CROSSES.search(sentence):
        return True
    sentence = _MOTION_ADJECTIVE_AFTER_DETERMINER.sub("", sentence)
    sentence = _SUBJECT_APPEARANCE_PHRASES_RE.sub("", sentence)
    if _INHERENTLY_WHOLE_BODY_TERMS.search(sentence) or _WHOLE_BODY_MOTION_TERMS.search(sentence):
        return True
    if _SUBJECT_MOTION_TERMS.search(sentence):
        return True
    return _is_person_action_shape(sentence)


_PERSON_ACTION_SHAPE = re.compile(
    r"^(?:She|He|They|It|The\s+(?:woman|man|character|subject|person|girl|boy|figure))"
    r"\s+(?:(?:then|also|just)\s+|[a-z]+ly\s+)?(?P<verb>[a-z]+(?:s|es))\b",
    re.IGNORECASE,
)
_PERSON_STATE_VERBS = frozenset(
    {
        "wears",
        "has",
        "is",
        "was",
        "seems",
        "appears",
        "remains",
        "stands",
        "sits",
        "rests",
        "lies",
        "faces",
        "keeps",
        "maintains",
        "holds",
        "carries",
        "stays",
        "looks",
    }
)
_GAZE_GOES_SOMEWHERE = re.compile(
    r"^(?:She|He|They|It)\s+(?:[a-z]+ly\s+)?looks?\s+(?:to|toward|towards|around|up|down|left|right|over|"
    r"away|back|at\s+(?:the\s+)?(?:camera|lens))\b",
    re.IGNORECASE,
)


def _is_person_action_shape(sentence: str) -> bool:
    """A person doing something, by sentence shape rather than vocabulary."""

    text = " ".join(sentence.split())
    if _GAZE_GOES_SOMEWHERE.match(text):
        return True
    match = _PERSON_ACTION_SHAPE.match(text)
    if match is None:
        return False
    if match.group("verb").casefold() in _PERSON_STATE_VERBS:
        return False
    return _SUBJECT_APPEARANCE_NOUN.search(text) is None


_SUBJECT_APPEARANCE_NOUN = re.compile(
    r"\b(?:hair|complexion|skin|wears?|wearing|dress\w*|shirt|jacket|sweater|jeans|shoes?|sneakers?|"
    r"earrings?|necklace|bracelet|gloves?|beard|moustache|fur|feathers?)\b",
    re.IGNORECASE,
)


def _is_whole_body_motion(sentence: str) -> bool:
    """Return True when a sentence directs the whole subject to turn or travel rather than moving a
    specific body part."""

    if _INHERENTLY_WHOLE_BODY_TERMS.search(sentence):
        return True
    return bool(
        _WHOLE_BODY_MOTION_TERMS.search(sentence) and not _BODY_ACTION_TERMS.search(sentence)
    )


def _action_summary(value: str, *, prefer_target_state: bool = False) -> str:
    sentences = _sentences(value)
    if not sentences:
        return ""
    best = max(
        enumerate(sentences),
        key=lambda item: (
            not bool(_NEGATIVE_CONSTRAINT_TERMS.search(item[1])),
            not bool(_CONDITIONAL_CONSTRAINT_TERMS.search(item[1])),
            (len(_POSITIVE_TARGET_TERMS.findall(item[1])) if prefer_target_state else 0),
            _is_whole_body_motion(item[1]),
            bool(_BODY_ACTION_TERMS.search(item[1]) and _action_term_count(item[1])),
            _action_term_count(item[1]),
            -item[0],
        ),
    )[1]
    best = _CAMERA_LEAD_IN.sub("", best).strip()
    summary = _compact_text(
        best,
        max_chars=180,
    )
    return summary[:1].upper() + summary[1:]


def full_body_rotation_guidance(value: object) -> str:
    """Return the shared deterministic axial-spin timeline when applicable."""

    text = str(value or "")
    return _FULL_BODY_ROTATION_GUIDANCE if contains_full_body_rotation(text) else ""


_ACTION_TERM_PATTERNS = tuple(
    re.compile(rf"\b(?:{'|'.join(sorted(map(re.escape, _inflections(term))))})\b")
    for term in _ACTION_TERMS
)


def _action_term_count(value: str) -> int:
    """Count the distinct action terms the text uses, in any inflection."""

    lowered = value.casefold()
    return sum(bool(pattern.search(lowered)) for pattern in _ACTION_TERM_PATTERNS)


_DISCOURSE_LEAD = re.compile(r"(?:finally|then|next|afterward|thereafter)[,;]?", re.IGNORECASE)


def _compact_text(value: str, *, max_chars: int) -> str:
    text = _clean(value)
    if len(text) <= max_chars:
        return text
    sentences = _sentences(text)
    if len(sentences) > 1:
        separator = " "
        kept: list[str] = []
        for sentence in sentences:
            if kept and len(separator.join((*kept, sentence))) > max_chars:
                break
            kept.append(sentence)
        if len(kept) > 1 or len(kept[0]) <= max_chars:
            return separator.join(kept).strip()
        text = kept[0]
    clauses = [clause.strip() for clause in _CLAUSE_BOUNDARY.split(text) if clause.strip()]
    if len(clauses) == 1:
        clauses = _sentences(text) or clauses
    separator = " "
    selected: list[str] = []
    for clause in clauses:
        candidate = separator.join((*selected, clause))
        if selected and len(candidate) > max_chars:
            if len(selected) == 1 and _DISCOURSE_LEAD.fullmatch(selected[0]):
                shortened = candidate[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;，；")
                selected[0] = shortened
            break
        selected.append(clause)
    if len(selected) < len(clauses):
        discourse_lead = bool(selected and _DISCOURSE_LEAD.fullmatch(selected[0]))
        while (
            len(selected) > 1
            and not discourse_lead
            and selected[-1].rstrip().endswith((",", ";", "，", "；"))
        ):
            selected.pop()
        if len(selected) == 1 and selected[0].rstrip().endswith((",", ";", "，", "；")):
            trimmed = re.sub(
                r"\s+(?:and|as|while|with)\b[^,;，；.!?。！？]*[,;，；]\s*$",
                "",
                selected[0],
                flags=re.IGNORECASE,
            ).strip()
            body = selected[0].rstrip(",;，；").strip()
            if len(trimmed) * 2 >= len(body):
                selected[0] = trimmed
    compact = separator.join(selected).strip().rstrip(",;，；")
    if not compact:
        compact = text[:max_chars].rsplit(" ", 1)[0].strip()
    if compact and compact[-1] not in ".!?。！？":
        compact += "."
    return compact


def _compact_motion_text(value: str, *, max_chars: int) -> str:
    """Compact ordinary motion from the front but retain an R2V final-state suffix."""

    text = _clean(value)
    if len(text) <= max_chars or not _R2V_FINAL_STATE_TERMS.search(text):
        return _compact_text(text, max_chars=max_chars)
    sentences = _sentences(text)
    final_indexes = [
        index for index, sentence in enumerate(sentences) if _R2V_FINAL_STATE_TERMS.search(sentence)
    ]
    if not final_indexes:
        return _compact_text(text, max_chars=max_chars)
    final_index = final_indexes[-1]
    final_state = " ".join(sentences[final_index:]).strip()
    if len(final_state) >= max_chars:
        return _compact_text(final_state, max_chars=max_chars)
    prefix_text = " ".join(sentences[:final_index]).strip()
    prefix = _compact_text(
        prefix_text,
        max_chars=max_chars - len(final_state) - 1,
    )
    return " ".join(part for part in (prefix, final_state) if part)


def _expanded_style(value: str) -> str:
    style = _clean(value)
    if len(style) < 3:
        return (
            "The visual style, character rendering, and color palette follow the "
            "supplied reference image."
        )
    if style.casefold() in {
        "realistic",
        "2d animation",
        "3d animation",
        "3d rendering",
        "ink wash painting",
        "line art",
        "pixel art",
        "oil painting",
        "sci-fi",
        "cyberpunk",
    }:
        live_action = " live-action" if style.casefold() == "realistic" else ""
        return (
            f"{style}{live_action} imagery with rendering treatment, shape language, palette, "
            "contrast, and image texture matched closely to the supplied reference, while the "
            "visual atmosphere remains consistent with that reference."
        )
    return style


def _without_field_labels(markdown: str) -> str:
    return re.sub(
        r"(?im)^(?:\*\*)?(?:Style|Subject(?:\s+Closed)?|"
        r"Environment|Camera\s+Language|Lighting)(?:\*\*)?\s*:\s*",
        "",
        markdown,
    )


def _summary_with_emotion(summary: str, emotion: str) -> str:
    emotion_text = _compact_text(emotion, max_chars=120)
    if not emotion_text or emotion_text.casefold() in summary.casefold():
        return summary
    return _compact_text(f"{summary} {emotion_text}", max_chars=240)


_LOCKED_OFF_WORD = re.compile(r"\blocked[- ]off\b", re.IGNORECASE)
_STATIC_CAMERA_CLAIM = re.compile(
    r"[;,]?\s*(?:the\s+camera\s+remains\s+(?:static|still|stationary|fixed)"
    r"|(?:static|stationary|fixed)\s+camera)\b",
    re.IGNORECASE,
)


def _without_static_camera_claim(value: str) -> str:
    """Strip static-camera claims such as "locked-off" and "static camera" while preserving shot size,
    angle, "no cuts", and movement clauses."""

    kept = []
    for sentence in _sentences(_clean(value)):
        sentence = _LOCKED_OFF_WORD.sub("", sentence)
        sentence = _STATIC_CAMERA_CLAIM.sub("", sentence)
        sentence = re.sub(r"\s{2,}", " ", sentence)
        sentence = re.sub(r"\s+([,.;])", r"\1", sentence)
        sentence = re.sub(r"\ba\s+eye\b", "an eye", sentence, flags=re.IGNORECASE)
        sentence = re.sub(r"(?:^|(?<=\s)),\s*", "", sentence)
        sentence = re.sub(r",\s*,", ",", sentence)
        sentence = re.sub(r",\s*$", "", sentence).strip(" ,;")
        if sentence:
            kept.append(sentence)
    return " ".join(kept)


def _camera_framing_and_move(camera_language: str) -> tuple[str, str]:
    """Split framing from movement; a moving shot drops its static-camera claims."""

    stable, dynamic = _split_camera_language(camera_language)
    if not dynamic:
        return stable, dynamic
    return _without_static_camera_claim(stable), _without_static_camera_claim(dynamic)


def _camera_move_lead(camera_language: str) -> str:
    """Framing plus the move, or "" when this shot does not move."""

    stable, dynamic = _camera_framing_and_move(camera_language)
    if not dynamic:
        return ""
    return " ".join(part for part in (_as_sentence(dynamic), _as_sentence(stable)) if part)


def _sentence_names_camera_move(sentence: str) -> bool:
    """Return True when the sentence requests a camera move, ignoring negated framing phrases like "no
    cuts"."""

    for match in _DYNAMIC_CAMERA_TERMS.finditer(sentence):
        if match.group(0).casefold() in {"cut", "cuts"}:
            prefix = sentence[max(0, match.start() - 4) : match.start()]
            if prefix.rstrip().casefold().endswith("no"):
                continue
        return True
    return False


def _split_camera_language(value: str) -> tuple[str, str]:
    camera = _clean(value)
    if not camera:
        return "", ""
    sentences = _sentences(camera) or [camera]
    stable = []
    dynamic = []
    for sentence in sentences:
        has_move = _sentence_names_camera_move(sentence)
        has_lock = _LOCKED_CAMERA_TERMS.search(sentence) is not None or re.search(
            r"\bno cuts?\b",
            sentence,
            re.IGNORECASE,
        )
        if has_move and has_lock:
            dynamic.append(_without_static_camera_claim(sentence) or sentence)
        elif has_lock:
            stable.append(sentence)
        elif has_move:
            dynamic.append(sentence)
        else:
            stable.append(sentence)
    return " ".join(stable), " ".join(dynamic)


def _without_time_range(value: str) -> str:
    match = _TIMED_DESCRIPTION.match(value)
    if not match:
        return value
    stripped = value[match.end() :].lstrip(" ,，:：;；-–—。")
    return stripped or value


_CAMERA_DIRECTION = re.compile(
    r"\b(?:shot|framing|locked[- ]off|static camera|stationary camera)\b", re.IGNORECASE
)


def _contains_camera_direction(value: str) -> bool:
    return _CAMERA_DIRECTION.search(value) is not None


__all__ = [
    "S3_MARKDOWN_SECTION_HEADINGS",
    "VIDU_PROMPT_FORMATS",
    "ViduPromptFormat",
    "clean_markdown_baseline",
    "compose_s3_markdown",
    "encode_vidu_prompt",
    "front_facing_recovery_vidu_prompt_document",
    "neutralize_speech_phase_text",
    "neutralize_vidu_prompt_document",
    "parse_vidu_prompt_format",
    "strip_generated_background_audio",
]
