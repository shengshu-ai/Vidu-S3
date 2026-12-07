"""Caption layouts (the Avatar 7-section and Editing 6-section contracts) and shared caption
text utilities: entity tagging, expression exclusion, adjacent-tag collapsing and aspect-ratio
snapping."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction


_H1_HEADING = re.compile(r"(?m)^# ([^\r\n]+?)\s*$")


@dataclass(frozen=True)
class CaptionLayout:
    """One Vidu caption contract: its level-one headings, each once and in this order."""

    name: str
    headings: tuple[str, ...]

    def render(self, bodies: Mapping[str, str]) -> str:
        """Render every section in contract order with the canonical separator."""

        return "\n".join(f"# {heading}\n{bodies[heading]}" for heading in self.headings)

    def split(self, text: str) -> dict[str, str] | None:
        """Return the stripped section bodies when ``text`` follows this layout exactly.

        Every heading must appear once and in order, with no text before the first
        heading; otherwise the text is not a caption of this layout and ``None`` is returned.
        """

        matches = list(_H1_HEADING.finditer(text))
        if not matches or text[: matches[0].start()].strip():
            return None
        if tuple(match.group(1).strip() for match in matches) != self.headings:
            return None
        return {
            heading: text[match.end() : (
                matches[index + 1].start() if index + 1 < len(matches) else len(text)
            )].strip()
            for index, (heading, match) in enumerate(zip(self.headings, matches))
        }


AVATAR_CAPTION = CaptionLayout(
    "avatar",
    (
        "Multimodal Input Description",
        "Visual Style",
        "Static Description",
        "Retention Analysis",
        "Shot Overview",
        "Dynamic Description",
        "Frame Overlays",
    ),
)
# Editing captions carry every Avatar section except the timed action.
EDITING_CAPTION = CaptionLayout(
    "editing",
    tuple(heading for heading in AVATAR_CAPTION.headings if heading != "Dynamic Description"),
)

# The body used when a section has no active content, so the section keeps its
# place in the canonical order instead of disappearing.
NONE_SECTION_BODY = "None"

# The clean-frame statement every Avatar caption carries in Frame Overlays.
NO_OVERLAY_BODY = (
    "No persistent subtitles, watermarks, on-screen text, UI elements, "
    "or overlays appear in the video."
)


def _clean(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


_PERSON_NOUNS = r"(?:woman|man|girl|boy|person|character|subject|figure|mascot|child|teen)"
_PERSON_NOUN = re.compile(
    r"\b(?:a|an|the)\s+(?:(?!and\b|or\b|camera\b|lens\b|shot\b)[a-z-]+\s+){0,3}"
    rf"{_PERSON_NOUNS}\b(?!\s+(?:and\s+camera|tracks?)\b)",
    re.IGNORECASE,
)
_BARE_PERSON_NOUN = re.compile(rf"\b{_PERSON_NOUNS}\b", re.IGNORECASE)


_GENERIC_PERSON_NOUNS = frozenset({"person", "character", "subject", "figure"})


def _person_head_noun(anchor: str) -> str:
    """Return the head person noun from the profile anchor (e.g., 'woman'), or an
empty string if none is found."""

    found = _PERSON_NOUN.search(anchor or "") or _BARE_PERSON_NOUN.search(anchor or "")
    return found.group(0).split()[-1].casefold() if found else ""


_LEADING_PERSON_PRONOUN = re.compile(r"^(?:She|He|They|It)\b")


def _governed_by_preposition(text: str, match: re.Match[str]) -> bool:
    """Return whether the matched person noun is immediately preceded by a spatial or
relational preposition, indicating a prepositional object rather than the
clause subject."""

    before = text[: match.start()].rstrip()
    word = re.search(r"([A-Za-z]+)\s*$", before)
    if word is None:
        return False
    return word.group(1).casefold() in {
        "at",
        "to",
        "toward",
        "towards",
        "with",
        "beside",
        "near",
        "behind",
        "across",
        "by",
        "for",
        "past",
        "around",
        "opposite",
        "facing",
        "from",
    }


_EARLY_PERSON_PRONOUN = re.compile(
    r"^(?:The\s+)?(?:woman|man|girl|boy|character|subject|figure)\b",
    re.IGNORECASE,
)


_STANDARD_ASPECTS = (
    (9, 16),
    (16, 9),
    (3, 4),
    (4, 3),
    (1, 1),
    (2, 3),
    (3, 2),
    (21, 9),
    (9, 21),
)


def snapped_aspect_ratio(input_aspect_ratio: float) -> Fraction:
    """Return the nearest standard aspect ratio within 6%, or a rational
approximation with a denominator of at most 4096."""

    best = min(_STANDARD_ASPECTS, key=lambda r: abs(input_aspect_ratio / (r[0] / r[1]) - 1))
    if abs(input_aspect_ratio / (best[0] / best[1]) - 1) <= 0.06:
        return Fraction(*best)
    return Fraction(input_aspect_ratio).limit_denominator(4096)


_EXPRESSION_ONLY = re.compile(
    r"^(?:(?:She|He|They|The\s+character)\s+looks?\s+(?!at\b|to\b|toward|towards|into\b|"
    r"around\b|over\b|up\b|down\b|back\b|away\b|left\b|right\b)[\w\s,-]{1,40}|"
    r"(?:Her|His|Their)\s+(?:face|expression)\s+is\b[^.]*)[.!]?$",
    re.IGNORECASE,
)


def _summary_names_declared_entities(summary: str, profile_lines: list[str]) -> str:
    """Ensure the summary includes ``<Scene1>`` (if declared) and every
``<Subject...>`` tag declared in the profile, adding any missing references."""

    declared: list[str] = []
    for line in profile_lines:
        match = re.match(r"\s*(<(?:Subject|Scene)\d+>)", line)
        if match and match.group(1) not in declared:
            declared.append(match.group(1))
    text = _clean(summary)
    if not text:
        text = "<Subject1> remains in view."
    if "<Scene1>" in declared and "<Scene1>" not in text:
        body = text[0].lower() + text[1:] if text[:1].isupper() else text
        text = f"In <Scene1>, {body}"
    missing = [tag for tag in declared if tag.startswith("<Subject") and tag not in text]
    if missing:
        if len(missing) == 1:
            names = missing[0]
        else:
            names = ", ".join(missing[:-1]) + f" and {missing[-1]}"
        text = text.rstrip(".") + f", with {names} in view."
    if text and text[-1] not in ".!?。！？":
        text += "."
    return text


_ADJACENT_TAG = re.compile(r"(<[A-Za-z]+\d+>)[ \t]*[,，;；][ \t]*\1")


_ADJACENT_TAG_AND_PRONOUN = re.compile(
    r"(<[A-Za-z]+\d+>)[ \t]*[,，;；][ \t]*(?:she|he|they|it|the\s+subject|the\s+character)\b",
    re.IGNORECASE,
)


def _collapse_adjacent_tags(value: str) -> str:
    """Collapse consecutive duplicate entity tags or immediately following coreferent
subject pronouns into a single mention."""

    previous = None
    while previous != value:
        previous = value
        value = _ADJACENT_TAG.sub(r"\1", value)
        value = _ADJACENT_TAG_AND_PRONOUN.sub(r"\1", value)
    return value


def _tag_entities(text: str, *, anchor: str, scene: str) -> str:
    """Replace person and scene noun phrases and leading subject pronouns with entity
tags while leaving internal pronouns unchanged."""

    value = _clean(text)
    if not value:
        return value

    if anchor and anchor.casefold() != "the character":
        value = re.sub(re.escape(anchor), "<Subject1>", value, flags=re.IGNORECASE)
    value = _LEADING_PERSON_PRONOUN.sub("<Subject1>", value)
    value = _EARLY_PERSON_PRONOUN.sub("<Subject1>", value)
    own_noun = _person_head_noun(anchor)

    def person(match: re.Match[str]) -> str:
        if _governed_by_preposition(value, match):
            return match.group(0)
        noun = match.group(0).split()[-1].casefold()
        if (
            own_noun
            and own_noun not in _GENERIC_PERSON_NOUNS
            and noun not in _GENERIC_PERSON_NOUNS
            and noun != own_noun
        ):
            return match.group(0)
        return "<Subject1>"

    value = _PERSON_NOUN.sub(person, value)
    value = re.sub(r"\bthe subject\b", "<Subject1>", value, flags=re.IGNORECASE)
    if scene:
        first_scene = _first_clause(scene)
        if first_scene:
            value = value.replace(first_scene, "<Scene1>")
    return _collapse_adjacent_tags(value)


def _first_clause(value: str) -> str:
    head = re.split(r"[,;，；]", _clean(value), maxsplit=1)[0].strip()
    return head if len(head) >= 8 else ""
