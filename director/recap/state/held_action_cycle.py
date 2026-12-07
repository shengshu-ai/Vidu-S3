"""Recognize closed same-hand display cycles while preserving the authored timeline; relies on the
queue for identity and support resolution without mutating references, changing hands, or inferring
rendered poses."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_NOUN = r"[a-z]+(?:[ -][a-z]+){0,11}?"
_HOLD = re.compile(
    r"(?P<owner>his|her|their) (?P<side>left|right) hand "
    r"(?:still |continues to )?(?:holds?|holding|supports?|supporting|cradles?|cradling) "
    rf"the (?P<target>{_NOUN})"
    r"(?: by its (?P<handle>(?:[a-z]-shaped )?handle))?(?: steadily| securely| firmly)?"
    r"(?: at chest (?:height|level)| in front of (?P<body_owner>his|her|their) torso)?"
    r"(?:, elbow bent|, raised to chest height with the elbow bent)?",
    re.I,
)
_RAISE = re.compile(
    r"(?P<actor>He|She|They) (?:(?:slowly|gently|smoothly) )?(?:raises?|lifts?) "
    rf"the (?P<target>{_NOUN}) in (?P<owner>his|her|their) (?P<side>left|right) hand "
    r"(?:upward |up |to )?beside (?P<face_owner>his|her|their) face"
    r"(?:, (?:keeping|maintaining) a (?:firm|secure|continuous|steady) grip on "
    r"(?:the|its) (?P<handle>handle))?[.]?",
    re.I,
)
_RETURN = re.compile(
    r"(?:After reaching the side of (?P<face_owner>his|her|their) face, |Then |Next, )?"
    r"(?P<actor>he|she|they) (?:then )?(?:slowly |gently )?lowers? "
    rf"(?:(?:the (?:same )?(?P<target>{_NOUN}))|(?P<pronoun>it)) back (?:down )?to "
    r"(?:chest (?:height|level)|(?P<chest_owner>his|her|their) chest)[.]?",
    re.I,
)
_START = re.compile(r"(?P<actor>He|She|They) begins? with (?P<holds>.+)[.]", re.I)
_FINAL_GAZE = re.compile(
    r"(?P<actor>He|She|They) ends? looking directly (?:at the camera|toward the lens), with "
    rf"the (?P<target>{_NOUN}) held at chest level in (?P<owner>his|her|their) "
    r"(?P<side>left|right) hand and the "
    rf"(?P<other>{_NOUN}) resting in (?P<other_owner>his|her|their) (?P<other_side>left|right)[.]?",
    re.I,
)
_END = re.compile(r"(?P<actor>He|She|They) ends? with (?P<holds>.+)[.]", re.I)
_GAZE = re.compile(
    r", and (?P<owner>his|her|their) gaze directed "
    r"(?:straight at the camera|directly toward the lens)$",
    re.I,
)
_OWNER = {"he": "his", "she": "her", "they": "their"}


@dataclass(frozen=True)
class HeldActionCycle:
    text: str
    start: int
    stop: int
    bindings: tuple[tuple[str, str], ...]
    action_sentences: tuple[str, str]
    rejected_end: int | None = None


def held_action_cycles(
    performance: str, resolve: Callable[[str, str, str | None], str | None]
) -> tuple[HeldActionCycle, ...]:
    """Return fully validated held-action cycle spans while leaving unknown wording under the ordinary
    guard. Resolves each target to a unique reference ID and anatomical hand, checking multi-object
    support states independently."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", performance)]

    def supports(text: str, owner: str) -> tuple[tuple[str, str], ...] | None:
        pieces = re.split(r", while |, (?=(?:his|her|their) (?:left|right) hand)", text, flags=re.I)
        found = []
        for piece in pieces:
            match = _HOLD.fullmatch(piece)
            if not match or match["owner"].lower() != owner:
                return None
            if match["body_owner"] and match["body_owner"].lower() != owner:
                return None
            side = match["side"].lower()
            target = resolve(match["target"], side, match["handle"])
            if target is None or any(x == target or hand == side for x, hand in found):
                return None
            found.append((target, side))
        return tuple(found)

    cycles = []
    for index, sentence in enumerate(sentences[:-1]):
        raised = _RAISE.fullmatch(sentence)
        returned = _RETURN.fullmatch(sentences[index + 1])
        if not raised or not returned:
            continue
        owner = _OWNER[raised["actor"].lower()]
        side = raised["side"].lower()
        if any(raised[key].lower() != owner for key in ("owner", "face_owner")):
            continue
        if _OWNER[returned["actor"].lower()] != owner or (
            returned["face_owner"] and returned["face_owner"].lower() != owner
        ):
            continue
        target = resolve(raised["target"], side, raised["handle"])
        if returned["chest_owner"] and returned["chest_owner"].lower() != owner:
            continue
        if target is None or (
            returned["target"] and resolve(returned["target"], side, None) != target
        ):
            continue
        bindings = {(target, side)}
        start, stop = index, index + 2
        rejected_end = None
        if index:
            initial_text = sentences[index - 1].rstrip(".")
            initial_start = _START.fullmatch(sentences[index - 1])
            if initial_start and _OWNER[initial_start["actor"].lower()] == owner:
                initial_text = initial_start["holds"]
            initial = supports(initial_text, owner)
            if initial and (target, side) in initial:
                start = index - 1
                bindings.update(initial)
        if stop < len(sentences) and re.match(
            r"Throughout this (?:movement|motion), ", sentences[stop]
        ):
            maintained_text = sentences[stop].split(", ", 1)[1].rstrip(".")
            gaze_end = re.search(
                r", and (?P<actor>he|she|they) ends looking directly "
                r"(?:toward the lens|at the camera)$",
                maintained_text,
                re.I,
            )
            if gaze_end and _OWNER[gaze_end["actor"].lower()] == owner:
                maintained_text = maintained_text[: gaze_end.start()]
            maintained = supports(maintained_text, owner)
            if maintained:
                bindings.update(maintained)
                stop += 1
        if stop < len(sentences):
            end = _END.fullmatch(sentences[stop])
            if end and re.match(r"(?:his|her|their) (?:left|right) hand\b", end["holds"], re.I):
                rejected_end = stop
            if end and _OWNER[end["actor"].lower()] == owner:
                holds = end["holds"]
                gaze = _GAZE.search(holds)
                if gaze and gaze["owner"].lower() == owner:
                    holds = holds[: gaze.start()]
                final = supports(holds, owner)
                if final and (target, side) in final:
                    bindings.update(final)
                    rejected_end = None
                    stop += 1
        if stop < len(sentences):
            final_gaze = _FINAL_GAZE.fullmatch(sentences[stop])
            if final_gaze:
                rejected_end = stop
            if (
                final_gaze
                and all(final_gaze[k].lower() == owner for k in ("owner", "other_owner"))
                and _OWNER[final_gaze["actor"].lower()] == owner
            ):
                final_target = resolve(final_gaze["target"], final_gaze["side"].lower(), None)
                other = resolve(final_gaze["other"], final_gaze["other_side"].lower(), None)
                if (
                    final_target == target
                    and final_gaze["side"].lower() == side
                    and other
                    and other != target
                    and final_gaze["other_side"].lower() != side
                ):
                    bindings.add((other, final_gaze["other_side"].lower()))
                    rejected_end = None
                    stop += 1
        cycles.append(
            HeldActionCycle(
                " ".join(sentences[start:stop]),
                start,
                stop,
                tuple(sorted(bindings)),
                (sentences[index], sentences[index + 1]),
                rejected_end,
            )
        )
    return tuple(cycles)
