"""Opt-in shot planning with deterministic compilation and an exact-command camera resolver."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace as dataclass_replace
from typing import Literal

from ..language import command_text

CameraIntent = Literal["push-in", "pull-back", "hold"]

_SHOT_PROMPT = """You are the Shot Intent Planner for a live avatar video.
Classify only the current `user_speech`. Return one JSON object and no markdown.
`camera_context` and `subject_context` are continuity references, not proof of a rendered frame. Never infer successful movement from a request or acknowledgement.

Required keys and allowed values (no extra keys):
- `request_id`: exact `request_id` string supplied in this request
- `camera_motion`: `none` | `adjust` | `handheld` | `hold`
- `distance`: `unchanged` | `closer` | `wider` | `close-up` | `upper-body` | `full-body`
- `angle`: `unchanged` | `higher` | `lower` | `left` | `right`
- `camera_path`: `unchanged` | `truck-left` | `truck-right` | `orbit-left` | `orbit-right`
- `translation_cm`: number `0` to `100` (`0` if no explicit measured translation)
- `rotation_degrees`: number `0` to `30` (`0` if no explicit measured angle)
- `composition`: `unchanged` | `left` | `center` | `right`
- `character_displacement`: `none` | `left` | `right` | `toward` | `away`
- `displacement_steps`: integer `0` | `1` | `2`
- `displacement_reference`: `screen` | `character`
- `camera_clauses`: array of exact, non-overlapping substrings from `user_speech`
- `position_clauses`: array of exact, non-overlapping substrings from `user_speech`
- `body_action_clauses`: array of exact, non-overlapping substrings from `user_speech`
- `temporal_relation`: `parallel` | `camera_then_body` | `body_then_camera` | `independent`
- `character_action`: always `""`
- `character_emotion`: always `""`

### Camera vs. Character Movement
- Separate camera framing/movement from physical character movement. Framing requests ("put me on the left of the frame", "pull back to show your full body") adjust `composition`/`distance` with no physical displacement unless stepping/walking is explicitly requested. Approaching/stepping ("step toward me") is `character_displacement`, not a zoom.
- Keep current body posture and support contacts (including seated/reclined); `full-body` frames the current body extent without standing up. Never invent objects, poses, or a camera operator, and never release the camera. Never infer a selfie rig or pose without supplied context evidence; classify explicit camera requests faithfully even when context indicates a selfie rig.
- Explicit target shot sizes use `close-up` (face close-up) or `upper-body`, not merely `closer`. One coordinated small camera move may combine `distance`, `angle`, and `composition`. An accepted camera move finishes once and then holds the new framing.
- `camera_path`: Lateral camera slide/move uses `truck-left`/`truck-right` (moves along initial camera horizontal axis, optical axes parallel, stationary character shifts toward opposite screen edge). Orbiting/arcing around the character as anchor uses `orbit-left`/`orbit-right` (constant radius around stationary person, aiming at anchor; character does not turn). Never swap `truck` and `orbit`. When `camera_path` is set, `distance`, `angle`, and `composition` must be `unchanged`, and do not combine multiple paths. Plain left/right viewpoint without travel uses `angle` with `camera_path: unchanged`.
- Measurements: Copy explicit camera translation into `translation_cm` (convert m to cm; applies only to `truck` or `closer`/`wider` dolly; a crop/shot-size request alone is not a travel measurement) and explicit viewpoint/orbit angle into `rotation_degrees` exactly as stated—no rounding, clamping, shrinking, or inventing. Only use numbers from `camera_clauses`, never body action numbers. Unspecified measurements are `0`. If a measurement exceeds `100` cm or `30` degrees, set `camera_motion: none` (all camera fields `unchanged`, measurements `0`) and keep the full clause in `camera_clauses`.
- `handheld`: Use only for direct requests for gentle handheld camera sway/shake (may combine with one `distance`/`angle`/`composition` adjustment). Violent shaking, repeated zooms, or extreme/ambiguous camera requests yield `camera_motion: none`.
- Character displacement: Default `displacement_reference` is `screen` (and always `screen` for screen-left/right). Use `character` only when explicitly referencing the character's own left/right ("your own right"). Preserve explicit `1` or `2` step counts; use `1` for an unspecified small movement. For >2 steps, repeated back-and-forth movement, or ambiguous displacement, set `character_displacement: none` and `displacement_steps: 0`, leaving the text outside `position_clauses`.

### Clauses and Reserved Slots
- Use exact non-overlapping source substrings (preserving case; include conjunctions only when joining clauses in the same array). Ordinary conversation with no camera, displacement, or body action produces empty clause arrays and no changes (`camera_motion: none`, `character_displacement: none`, `temporal_relation: independent`).
- `camera_clauses`: Complete camera instructions or mentions (including negations, quotes, cancellations, framing complements like "so head and shoes are visible", attached grip modifiers like "keep the camera steady in your left hand", and attached body-still/optical-axis continuity like "keep her body still").
- `position_clauses`: Only accepted physical displacement instructions.
- `body_action_clauses`: Distinct physical body, face, gesture, or pose actions that are not displacement, camera instructions, object-handling/pick-up/release/hand-over, or appearance/clothing replacement. Unsupported deterministic body-action grammar still stays in `body_action_clauses` for the normal body stages. Keep all body actions and body cancellations outside `camera_clauses` and `position_clauses`.
- `character_action` and `character_emotion` must always be `""`.

### Temporal Relation, Negation, and Validation
- `temporal_relation` applies only between the camera track and the combined character track (`position_clauses` + `body_action_clauses`), and never reorders two body actions: use `parallel` only for explicit simultaneous wording ("while", "at the same time"); `camera_then_body` or `body_then_camera` for explicit sequential ordering ("then", "after"; keep connectives outside `camera_clauses`); `independent` when one track is absent or no explicit timing word links them (never infer `parallel` from a comma, "and", or a follow-up sentence). If an orbit and character displacement are simultaneous or unordered, leave the displacement outside `position_clauses`.
- Apply only direct current instructions. Negated ("do not zoom in"), quoted, hypothetical, or meta camera mentions get `camera_motion: none` and `unchanged` fields, while still capturing the mention in `camera_clauses`. Explicit cancellation of a camera move ("stop the camera movement") gets `camera_motion: hold` with all camera fields `unchanged` and measurements `0`. The latest correction in the current utterance wins ("zoom in, actually keep the camera still" -> `hold`, capturing both clauses).
- Consistency: `adjust` requires >=1 non-`unchanged` camera field and a `camera_clauses` entry. `handheld` requires a `camera_clauses` entry. `none` and `hold` require all camera fields `unchanged` and measurements `0` (`hold` requires a `camera_clauses` entry). Non-`none` `character_displacement` requires a `position_clauses` entry and `displacement_steps` of `1` or `2`; `none` requires `displacement_steps: 0`.
"""

_SHOT_ENUMS = {
    "camera_motion": {"none", "adjust", "handheld", "hold"},
    "distance": {"unchanged", "closer", "wider", "close-up", "upper-body", "full-body"},
    "angle": {"unchanged", "higher", "lower", "left", "right"},
    "camera_path": {"unchanged", "truck-left", "truck-right", "orbit-left", "orbit-right"},
    "composition": {"unchanged", "left", "center", "right"},
    "character_displacement": {"none", "left", "right", "toward", "away"},
    "displacement_reference": {"screen", "character"},
}

_TEMPORAL_RELATIONS = {"parallel", "camera_then_body", "body_then_camera", "independent"}

_SHOT_PLANNER_MAX_IN_FLIGHT = 4
_SHOT_PLANNER_EXECUTOR = ThreadPoolExecutor(
    max_workers=_SHOT_PLANNER_MAX_IN_FLIGHT,
    thread_name_prefix="recap-shot-planner",
)
_SHOT_PLANNER_CAPACITY = threading.BoundedSemaphore(_SHOT_PLANNER_MAX_IN_FLIGHT)

_CAMERA_TERMS = (
    "camera",
    "framing",
    "frame",
    "shot",
    "zoom",
    "dolly",
    "truck",
    "orbit",
    "viewpoint",
    "optical axis",
    "angle",
    "pull back",
    "push in",
    "full body",
    "full-body",
    "handheld",
    "hand-held",
)
_CAMERA_CANCEL_FRAGMENTS = ("stop zooming",)
_HANDHELD_TERMS = ("handheld", "hand-held", "shake", "shaky", "sway", "jitter")

_CAMERA_CONTINUITY = re.compile(
    r"(?:(?:please\s+)?(?:keep|leave|hold)\s+(?:her|him|them|the\s+(?:character|person|woman|man))(?:['’]s)?(?:\s+(?:current\s+)?(?:body|pose|position|posture))?\s+(?:still|unchanged|fixed|stationary|in\s+place)|(?:keep|preserve|maintain)\s+(?:the\s+|your\s+|her\s+|his\s+)?(?:current\s+|same\s+)?(?:pose|posture|position)(?:\s+unchanged)?|(?:in|with)\s+(?:your|her|his|their|the)\s+(?:left|right)\s+hand|(?:then\s+)?stop\s+there)",
    re.I,
)
_CAMERA_CLAUSE_JOIN = re.compile(r"(?:\s|[,.;，。；]|\b(?:and|then)\b)*", re.I)


def _validate_camera_clause_continuity(clauses: list[str], user_speech: str) -> None:
    previous_end = None
    group_has_anchor = False
    for clause in sorted(clauses, key=user_speech.index):
        start = user_speech.index(clause)
        anchor = any(
            term in clause.casefold() for term in (*_CAMERA_TERMS, *_CAMERA_CANCEL_FRAGMENTS)
        )
        if not anchor and not _CAMERA_CONTINUITY.fullmatch(clause.strip(" \t\r\n,.;，。；")):
            raise ValueError("camera source clause has no camera evidence")
        adjacent = previous_end is not None and _CAMERA_CLAUSE_JOIN.fullmatch(
            user_speech[previous_end:start]
        )
        if not adjacent:
            if previous_end is not None and not group_has_anchor:
                raise ValueError("camera continuity fragment has no adjacent camera anchor")
            group_has_anchor = anchor
        else:
            group_has_anchor = group_has_anchor or anchor
        previous_end = start + len(clause)
    if previous_end is not None and not group_has_anchor:
        raise ValueError("camera continuity fragment has no adjacent camera anchor")


_SHOT_BODY_GUARD = """## Camera and body ownership
A separate camera planner may have already removed the main camera instruction from User Speech.
Remaining requirements about what enters or fits in the frame are still CAMERA FRAMING, not body
actions. For example, 'include her head and shoes in the frame' asks the camera to reveal her
body; never satisfy it by leaning, raising limbs, lifting feet, crouching, or inverting the person.
A visible head, torso, feet, or floor can be a crop requirement.
Keep the current body pose and object contacts unless a distinct physical action is explicitly
requested. 'Keep the person still' preserves the CURRENT pose, not the initial standing pose. For
framing or stillness alone, Subject makes no new dynamic body edit and Performance returns (none).
Do not copy camera motion into body Performance.
Preserve actual mixed requests such as waving the right hand once, smiling, or taking one step;
perform only that body action, without extra movements to fit the camera crop.
"""


def shot_body_stage_prompt(prompt: str) -> str:
    """Give both body stages independent framing ownership when shot planning is enabled."""

    return prompt + "\n\n" + _SHOT_BODY_GUARD


def body_stop_fallback_text(text: str) -> str:
    """Return minimal fallback text to prevent the body-stop override when camera planning fails,
    without accepting a plan or moving the camera or body."""
    value = text.casefold()
    for phrase in (
        "stop the camera movement",
        "stop camera movement",
        "stop the camera",
        "stop camera",
        "stop zooming",
        "stop moving the camera",
        "cancel the camera",
        "cancel camera",
        "cancel the zoom",
    ):
        value = value.replace(phrase, " ")
    if value == text.casefold():
        return text
    return re.sub(r"^(?:[\s,.;!，。；！]+|and\b|then\b|please\b)+", "", value)


@dataclass(frozen=True)
class ShotPlan:
    """Validated request-local choices; only the compiler creates renderer instructions."""

    request_id: str
    camera_motion: str
    distance: str
    angle: str
    composition: str
    character_displacement: str
    displacement_steps: int
    camera_clauses: tuple[str, ...]
    position_clauses: tuple[str, ...]
    body_speech: str
    ordered_body_speech: str
    camera_before_body: bool = False
    camera_path: str = "unchanged"
    translation_cm: float = 0.0
    rotation_degrees: float = 0.0
    selfie_view: bool = False
    selfie_handheld: bool = False
    reclined_pose: bool = False
    displacement_reference: str = "screen"
    limitation: str = ""
    body_action_clauses: tuple[str, ...] = ()
    temporal_relation: str = "independent"
    character_action: str = ""
    character_emotion: str = ""
    displacement_before_action: bool = True
    character_action_blocked: bool = False
    character_track_returned: bool = False

    @property
    def has_clauses(self) -> bool:
        return bool(self.camera_clauses or self.position_clauses or self.body_action_clauses)

    @property
    def shot_only(self) -> bool:
        return (
            self.has_clauses
            and not self.has_character_track
            and not any(char.isalnum() for char in self.body_speech)
        )

    @property
    def has_camera_track(self) -> bool:
        return bool(self.camera_clauses)

    @property
    def has_character_track(self) -> bool:
        return bool(self.position_clauses or self.body_action_clauses)

    @property
    def has_canonical_character(self) -> bool:
        return bool(
            self.body_action_clauses and (self.character_action or self.character_action_blocked)
        )

    def displacement_subject(self) -> str:
        """A physical step is a body instruction, never an implied camera move."""
        if self.ordered_body_speech and not self.has_canonical_character:
            return ""
        direction = {
            "left": (
                "to the character's left"
                if self.displacement_reference == "character"
                else "toward screen left"
            ),
            "right": (
                "to the character's right"
                if self.displacement_reference == "character"
                else "toward screen right"
            ),
            "toward": "toward the viewer",
            "away": "away from the viewer",
        }.get(self.character_displacement)
        steps = "one small step" if self.displacement_steps == 1 else "two small steps"
        return (
            f"The character takes {steps} {direction}, then settles in the new position "
            "while preserving current held-object contacts."
            if direction
            else ""
        )

    def character_track(self, *, displacement_allowed: bool = True) -> str:
        """Compile one character track shared verbatim by Subject and Performance."""

        displacement = self.displacement_subject() if displacement_allowed else ""
        action = self.character_action if self.has_canonical_character else ""
        parts = (displacement, action) if self.displacement_before_action else (action, displacement)
        return " ".join(part.strip() for part in parts if part and part.strip())

    def acting_sides(self) -> frozenset[str]:
        """Return validated limb sides whose old static contacts must yield to this action."""

        if self.character_action_blocked:
            return frozenset()
        return frozenset(
            _acting_hand_sides(self.character_action or " ".join(self.body_action_clauses))
        )

    def preserves_current_pose(self) -> bool:
        """Return whether existing support/posture remains compatible with the requested action."""

        source = " ".join(self.body_action_clauses)
        actions = set(_action_family_sequence(source))
        return not bool(actions & _POSTURE_CHANGING_FAMILIES) and not bool(
            _POSE_REORIENTATION.search(source)
        )

    def _camera_track(self) -> str:
        """Compile only the camera track; character motion is composed separately."""
        parts = []
        if self.camera_motion == "hold":
            parts.append("The camera stops its current movement and holds the current framing steady.")
        elif self.camera_motion in {"adjust", "handheld"}:
            directions = []
            if self.camera_path.startswith("truck-"):
                direction = self.camera_path.removeprefix("truck-")
                amount = f"{self.translation_cm:g} cm" if self.translation_cm else "a small distance"
                directions.append(
                    f"a horizontal translation of {amount} to the initial camera's {direction}, "
                    "keeping the optical axis parallel to its initial direction, camera height "
                    "and focal length unchanged; do not pan to recenter the character"
                )
            elif self.camera_path.startswith("orbit-"):
                direction = self.camera_path.removeprefix("orbit-")
                angle = self.rotation_degrees or 15
                directions.append(
                    f"a single arc of {angle:g} degrees toward the initial camera's {direction}, "
                    "using the stationary character as the orbit center at constant radius and "
                    "height, continuously aiming at that same anchor; the body keeps its world "
                    "orientation instead of turning to follow the camera"
                )
            elif self.translation_cm:
                direction = "toward" if self.distance == "closer" else "away from"
                motion = "push-in" if self.distance == "closer" else "pull-back"
                directions.append(
                    f"one {motion} of {self.translation_cm:g} cm along the current optical axis "
                    f"{direction} the character, keeping focal length, height and orientation fixed"
                )
            elif self.distance == "closer":
                directions.append("a subtle push-in with a small change in shot size")
            elif self.distance == "wider":
                directions.append("a subtle pull-back with a small change in shot size")
            elif self.distance == "close-up":
                directions.append("a smooth push-in to a face close-up with the full head readable")
            elif self.distance == "upper-body":
                directions.append(
                    "a smooth adjustment to upper-body framing with the head and torso visible"
                )
            elif self.distance == "full-body":
                if self.has_character_track:
                    directions.append(
                        "a smooth pull-back only as far as needed to keep the full body from head to "
                        "feet readable through the explicitly requested character action, without "
                        "changing that action to fit the frame"
                    )
                else:
                    directions.append(
                        "a smooth pull-back only as far as needed to show the full body from head to "
                        "feet in its current posture on the existing support"
                    )
            if self.angle != "unchanged":
                eye_relation = _eye_level_relation(" ".join(self.camera_clauses))
                if eye_relation and self.rotation_degrees:
                    angle_direction = (
                        f"a move to a viewpoint {self.rotation_degrees:g} degrees {eye_relation} "
                        "the character's eye level"
                    )
                elif self.rotation_degrees:
                    angle_direction = (
                        f"a {self.rotation_degrees:g} degrees change "
                        f"toward a {self.angle} camera viewpoint"
                    )
                else:
                    angle_direction = f"a slightly {self.angle} camera viewpoint"
                directions.append(angle_direction)
            if self.composition != "unchanged":
                target = (
                    "center of the frame"
                    if self.composition == "center"
                    else f"{self.composition} side of the frame"
                )
                directions.append(f"reframing the character at the {target} without moving their body")
            if self.camera_motion == "handheld":
                parts.append(
                    "The camera makes one short interval of gentle, visible handheld sway over the "
                    "first three seconds: small irregular lateral and vertical translations with "
                    "slight tilt under one degree; then stabilizes and holds the resulting framing. "
                    + (
                        "During that interval, coordinate " + "; ".join(directions) + ". "
                        if directions
                        else ""
                    )
                    + "Keep the average viewing direction steady. No violent jolts, cuts, orbit, "
                    "repeated zooms or invented scene content."
                )
            else:
                limit = self.rotation_degrees or (5 if self.selfie_view else 15)
                if (
                    self.translation_cm
                    and self.angle == "unchanged"
                    and self.composition == "unchanged"
                ):
                    angle_limit = ""
                elif self.rotation_degrees and _eye_level_relation(" ".join(self.camera_clauses)):
                    angle_limit = (
                        "End at the specified eye-relative angle without adding an extra rotation; "
                    )
                else:
                    angle_limit = f"Limit viewpoint change to {limit:g} degrees; "
                exclusions = (
                    "No cuts, shake, repeated motion or invented scene content."
                    if self.camera_path.startswith("orbit-")
                    else "No cuts, orbit, shake, repeated motion or invented scene content."
                )
                visibility = (
                    "let scene geometry determine visibility without moving the character to fit. "
                    if self.camera_path.startswith("truck-")
                    else "keep the face readable. "
                )
                parts.append(
                    "The camera makes one continuous coordinated adjustment "
                    "over the first three seconds: "
                    + "; ".join(directions)
                    + ". Then hold the resulting framing. "
                    + angle_limit
                    + visibility
                    + "Let the requested crop determine which hands, clothing "
                    "and room surfaces remain in view, without moving them to fit. " + exclusions
                )
        if parts and self.selfie_handheld:
            parts.append(
                "Maintain the same holding hand and grip on the selfie camera "
                "while preserving the body's existing support contacts."
            )
            if self.camera_motion in {"adjust", "handheld"}:
                parts.append(
                    "Use only a small supported wrist adjustment for the requested camera move."
                )
        return "0-5s " + " ".join(parts) if parts else ""

    def performance(self) -> str:
        """Compile finite camera and displacement choices into a single bounded Performance."""

        camera = self._camera_track()
        displacement = self.displacement_subject()
        if camera:
            if displacement:
                return camera + " " + displacement
            if self.shot_only:
                return (
                    camera + " The character's current body pose, position and object contacts "
                    "remain unchanged."
                )
            return camera
        return "0-5s " + displacement if displacement else ""

    def compose_performance(self, body_performance: str, guidance: str) -> str:
        """Compose camera and character tracks on one explicit request-local timeline."""

        if (
            guidance
            and not body_performance
            and self.character_displacement == "none"
            and not self.body_action_clauses
            and not self.character_track_returned
            and "current body pose, position and object contacts remain unchanged" not in guidance
        ):
            guidance += (
                " The character's current body pose, position and object contacts remain unchanged."
            )
        if not guidance:
            return body_performance

        def without_outer_timing(text: str) -> str:
            return re.sub(
                r"^\s*\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?\s*s\b[\s:]*",
                "",
                text,
            ).strip()

        camera = without_outer_timing(self._camera_track())
        if self.has_canonical_character:
            body = without_outer_timing(body_performance)
        else:
            displacement = self.displacement_subject()
            body = " ".join(
                part
                for part in (displacement, without_outer_timing(body_performance))
                if part and part != "(none)"
            )
        if camera and body and self.temporal_relation == "camera_then_body":
            return (
                "0-3s "
                + camera
                + " During this camera phase, the character preserves the current body pose and "
                "object contacts. 3-5s Only after the camera has finished and holds steady, "
                "begin the requested body action: " + body
            )
        if camera and body and self.temporal_relation == "body_then_camera":
            return (
                "0-2s The character performs and completes the requested body action while the camera "
                "holds its incoming framing: "
                + body
                + " 2-5s Only after the character action has completed and settles, begin the camera "
                "track: "
                + camera
                + " The character holds the resulting body pose and object contacts during this "
                "camera phase."
            )
        if camera and body and self.temporal_relation == "parallel":
            return (
                "0-3s The camera and character tracks begin together and run simultaneously. Camera "
                "track: "
                + camera
                + " Character track: "
                + body
                + " The camera movement does not move the character, and the character movement does "
                "not steer, follow or recenter the camera. 3-5s Hold the resulting camera framing and "
                "let the character settle at the requested action endpoint."
            )
        if self.has_canonical_character:
            if camera and body:
                return (
                    "0-5s Execute both validated tracks once within the same continuous take. "
                    "Character track: " + body + " Camera track: " + camera
                )
            if body:
                return "0-5s The validated character track executes once: " + body
            return guidance
        return " ".join(part for part in (body_performance, guidance) if part)

    def camera_language(self) -> str:
        """Describe the requested target frame without retaining an incompatible initial crop."""

        if self.camera_motion == "none" and self.character_displacement == "none":
            return ""
        parts = ["One continuous take with no cuts."]
        if self.camera_motion == "hold":
            parts.append(
                "Hold the current framing and viewpoint steady without returning to the initial shot."
            )
        elif self.camera_path.startswith("truck-"):
            drift = "right" if self.camera_path == "truck-left" else "left"
            character_effect = (
                f"The stationary character shifts toward screen {drift}; preserve this parallax "
                "instead of panning or tracking to recenter her."
                if self.character_displacement == "none"
                else "Combine this parallax with the separately requested character displacement; "
                "do not pan or track to cancel either movement."
            )
            parts.append(
                "Hold the translated camera position with the optical axis parallel to its initial "
                f"direction. {character_effect} Keep focal length and camera height unchanged. "
                "Reveal only the same scene's newly visible region."
            )
        elif self.camera_path.startswith("orbit-"):
            anchor = (
                "the stationary character at the same screen position"
                if self.character_displacement == "none"
                else "the character's settled position after the character track"
                if self.temporal_relation == "body_then_camera"
                else "the character's stationary position during the camera track"
            )
            parts.append(
                "Hold the new viewpoint on the constant-radius arc, aiming at "
                f"{anchor}. The character keeps her world orientation and does not turn to follow "
                "the camera. Keep camera height and focal length unchanged."
            )
        else:
            distance = {
                "closer": (
                    "Use a closer portrait framing than the incoming frame "
                    "after the requested adjustment."
                ),
                "wider": (
                    "Use a wider framing of the same person and setting after the requested adjustment."
                ),
                "close-up": (
                    "At the end of the continuous move, the target is a face close-up: "
                    "the full head and a little shoulder are visible; "
                    "lower body and shoes are outside the crop."
                ),
                "upper-body": (
                    "At the end of the continuous move, the target is upper-body framing: "
                    "the head and torso are visible; "
                    "lower legs and shoes are outside the crop."
                ),
                "full-body": (
                    "At the end of the continuous move, the target is head-to-feet framing with the "
                    "complete head and feet readable through the explicitly requested character "
                    "action, without changing that action to fit the frame."
                    if self.has_character_track
                    else "At the end of the continuous move, the target is head-to-feet framing "
                    "with the complete head and feet visible in the current posture, together with "
                    "the existing supporting surface where it fits the frame."
                    if not self.reclined_pose
                    else "At the end of the continuous move, show the full body in its current "
                    "reclined posture, with head and feet visible on the existing support. "
                    "Preserve all support contacts and body orientation."
                ),
            }.get(
                self.distance,
                "Keep the current shot size unless the requested character movement "
                "changes the visible body extent.",
            )
            parts.append(distance)
            viewpoint = {
                "higher": "Use a slightly elevated viewpoint looking gently downward.",
                "lower": "Use a slightly lower viewpoint looking gently upward.",
                "left": "Use a slightly leftward camera viewpoint on the same person.",
                "right": "Use a slightly rightward camera viewpoint on the same person.",
            }.get(self.angle, "Keep the current viewing angle.")
            if self.rotation_degrees and self.angle != "unchanged":
                orientation = {
                    "higher": "looking downward",
                    "lower": "looking upward",
                    "left": "toward the initial camera's left",
                    "right": "toward the initial camera's right",
                }[self.angle]
                eye_relation = _eye_level_relation(" ".join(self.camera_clauses))
                viewpoint = (
                    f"Hold the viewpoint {self.rotation_degrees:g} degrees {eye_relation} "
                    f"the character's eye level, {orientation}."
                    if eye_relation
                    else f"Hold the viewpoint after the requested {self.rotation_degrees:g}-degree "
                    f"change, {orientation}."
                )
            parts.append(viewpoint)
            if self.composition != "unchanged":
                placement = "center" if self.composition == "center" else f"{self.composition} side"
                if self.character_displacement != "none":
                    if self.temporal_relation in {"parallel", "independent"}:
                        timing = (
                            "during the same interval"
                            if self.temporal_relation == "parallel"
                            else "without inventing a before/after order"
                        )
                        parts.append(
                            f"Apply the requested camera framing toward the {placement} {timing}, "
                            "without tracking or counteracting the separate character steps. Treat "
                            "the endpoint screen placement as the combined result of both requested "
                            "tracks."
                        )
                    else:
                        relation = (
                            "before the separate character steps"
                            if self.temporal_relation == "camera_then_body"
                            else "after the separate character steps"
                        )
                        parts.append(
                            f"Use camera framing to place the person at the {placement} {relation}; "
                            "do not add any unrequested tracking or recentering."
                        )
                else:
                    parts.append(
                        f"Place the person at the {placement} of the frame by camera framing, "
                        "without body displacement."
                    )
            elif self.character_displacement == "none":
                parts.append(
                    "Keep the current screen placement while changing only "
                    "the requested camera properties."
                )
        if self.character_displacement != "none":
            parts.append(
                "The character's placement follows the requested physical steps; "
                "do not track or recenter the character automatically. Keep the camera position "
                "and crop fixed unless a separate camera adjustment is explicitly included."
            )
        parts.append(
            "Preserve the current body posture, world position and supporting contacts unless "
            "a separate physical movement is explicitly requested. "
            "Clothing and scene details outside this crop remain in the scene; "
            "they need not be visible."
        )
        if self.selfie_view:
            parts.append("Keep the established selfie rig and support; no independent camera travel.")
        return " ".join(parts)

    def restricted(self, permissions: MotionPermissions, *, user_speech: str) -> ShotPlan | None:
        """Remove disabled tracks from a validated shot plan and restore dropped clauses to `body_speech`,
        returning `None` if no tracks remain."""

        if not isinstance(permissions, MotionPermissions):
            raise TypeError("permissions must be MotionPermissions")
        drop_camera = self.has_camera_track and not permissions.camera_motion
        drop_character = self.has_character_track and not permissions.character_motion
        if not drop_camera and not drop_character:
            return self
        if (drop_camera or not self.has_camera_track) and (
            drop_character or not self.has_character_track
        ):
            return None
        changes: dict[str, object] = {}
        kept: list[str] = []
        if not drop_camera:
            kept.extend(self.camera_clauses)
        else:
            changes.update(
                camera_motion="none",
                distance="unchanged",
                angle="unchanged",
                composition="unchanged",
                camera_path="unchanged",
                translation_cm=0.0,
                rotation_degrees=0.0,
                camera_clauses=(),
                temporal_relation="independent",
                camera_before_body=False,
            )
        if not drop_character:
            kept.extend(self.position_clauses)
        else:
            changes.update(
                character_displacement="none",
                displacement_steps=0,
                position_clauses=(),
                body_action_clauses=(),
                character_action="",
                character_emotion="",
                character_action_blocked=False,
                temporal_relation="independent",
                ordered_body_speech="",
                character_track_returned=True,
            )
        body_speech = user_speech
        for clause in kept:
            body_speech = body_speech.replace(clause, " ", 1)
        changes["body_speech"] = body_speech.strip()
        return dataclass_replace(self, **changes)


@dataclass(frozen=True)
class ShotPlanningResult:
    status: Literal["completed", "limited", "invalid", "failed", "timeout", "disabled"]
    plan: ShotPlan | None = None
    elapsed_seconds: float | None = None
    tokens: dict[str, int] = dataclass_field(default_factory=dict)
    request_id: str | None = None

    def as_dict(self) -> dict:
        """JSON-compatible diagnostics for verification without inspecting engine internals."""
        result = {
            "status": self.status,
            "plan": asdict(self.plan) if self.plan else None,
            "elapsed_seconds": self.elapsed_seconds,
            "tokens": dict(self.tokens),
            "request_id": self.request_id,
        }
        if self.plan is not None and self.plan.limitation:
            result["reason"] = self.plan.limitation
        return result


_SELFIE_VIEW = re.compile(r"\bselfie\b", re.I)
_HELD_CAMERA = re.compile(
    r"\b(?:camera|phone)\b[^.\n]{0,100}\b(?:held|hand-held|holding)\b|\b(?:holds?|holding)\b[^.\n]{0,80}\b(?:camera|phone)\b",
    re.I,
)
_RECLINED_POSE = re.compile(
    r"\breclin(?:es?|ed|ing)\b(?!\s+(?:chair|seat|sofa|couch))|\b(?:lies|lying)\s+(?:on\s+)?(?:her\s+|his\s+|their\s+)?(?:(?:left|right)\s+)?(?:side|back|down)\b",
    re.I,
)
_MEASUREMENT = re.compile(
    r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*(cm\b|centimet(?:er|re)s?\b|m\b|met(?:er|re)s?\b|degrees?\b|°)",
    re.I,
)
_PATH_EVIDENCE = {
    "truck": re.compile(
        r"\b(?:truck|slide|translate|translation)\b|\b(?:move|shift) the camera\b",
        re.I,
    ),
    "orbit": re.compile(r"\b(?:orbit|around|arc)\b", re.I),
}
_CHARACTER_COORDINATES = re.compile(
    r"\b(?:your|her|his|their|the character's)\s+(?:own\s+)?(?:left|right)\b",
    re.I,
)
_PARALLEL_MARKER = re.compile(
    r"\b(?:simultaneously|at\s+the\s+same\s+time|in\s+parallel|while)\b",
    re.I,
)
_SEQUENTIAL_MARKER = re.compile(
    r"\bonly\s+after\b|\bfollowed\s+by\b|\b(?:then|before|after)\b",
    re.I,
)
_CONTROL_MARKER = re.compile(
    r"\(\d+\)\s*\([SDMH]\)|\[(?:SUBJECT|PERFORMANCE|EMOTION|ITEM)\]|```",
    re.I,
)
_RELOCATING_BODY_ACTION = re.compile(
    r"\b(?:walk|run|step|circle|pace|approach|retreat|cross|go)\w*\b|\bmov(?:e|es|ed|ing)\s+(?:to\s+)?(?:screen\s+)?(?:left|right|forward|back(?:ward)?|toward|away|closer|around|across)\b",
    re.I,
)
_OBJECT_ACTION_IDIOM = re.compile(
    r"\btake\s+(?:(?:one|a|another|slow|deep)\s+)*(?:bow|breath|step|look|seat)\b|"
    r"\bgive\s+(?:(?:one|a|another|small|soft|gentle)\s+)*"
    r"(?:(?:me|us|her|him|them)\s+)?(?:a\s+)?(?:small\s+|soft\s+|gentle\s+)?"
    r"(?:smile|nod|wink|wave|laugh)\b|"
    r"\bhold\s+(?:(?:your|her|his|their|the)\s+)?"
    r"(?:left\s+|right\s+|both\s+)?(?:arm|arms|hand|hands|leg|legs|pose|position)\b|"
    r"\bhold\s+(?:still|steady)\b",
    re.I,
)
_OBJECT_HANDLING_PATTERNS = (
    re.compile(
        r"\b(?:pick\s+up|put\s+(?:it|them|the\s+\w+|a\s+\w+)?\s*"
        r"(?:down|back|away)|hand\s+over|let\s+go(?:\s+of)?|switch\s+hands?|transfer)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:set|place|move|shift)\s+"
        r"(?:it|them|this|that|the\s+\w+|a\s+\w+|an\s+\w+|\w+)\s+"
        r"(?:from|to|into|onto|on|under|beside|inside|outside|down|back|away)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:grab|release|drop|throw|pass|take|give|hold)\s+"
        r"(?:it|them|this|that|the\s+\w+|a\s+\w+|an\s+\w+|my\s+\w+|"
        r"your\s+\w+|her\s+\w+|his\s+\w+|their\s+\w+|\w+)\b",
        re.I,
    ),
)
_APPEARANCE_CHANGE_ACTION = re.compile(
    r"\b(?:(?:put\s+on|take\s+off|remove|wear)\b[^.!?\n]{0,32}\b(?:clothes|clothing|outfit|dress|shirt|top|blouse|coat|jacket|skirt|trousers|pants|shoes?|hat|cap|glasses|jewelry|accessor(?:y|ies))|dress\s+(?:in|with)\b[^.!?\n]{0,32}|(?:change|replace)\s+(?:the\s+)?(?:clothes|clothing|outfit))\b",
    re.I,
)
_IMPLICIT_OBJECT_CONTACT_ACTION = re.compile(
    r"\b(?:lift|raise|lower|rest|carry|bring|push|pull)\w*\s+(?!(?:(?:the|a|an|this|that|her|his|their|your)\s+)?(?:(?:left|right|both)\s+)?(?:hand|hands|arm|arms|leg|legs|foot|feet|head|chin|eyebrow|eyebrows|shoulder|shoulders|body|torso|pose)\b)(?:(?:the|a|an|this|that|her|his|their|your)\s+)?(?:mug|cup|glass|bottle|tray|book|phone|camera|bag|box|gift|flower|object|prop|[a-z][a-z'-]{2,})\b",
    re.I,
)
_NEGATED_BODY_ACTION = re.compile(
    r"\b(?:do\s+not|don't|dont|never|not\s+to|stop|avoid|without)\b[^.!?]{0,40}\b(?:wave|smile|wink|blink|nod|shake|look|gaze|point|clap|turn|lean|sit|stand|lie|jump|bow|raise|lift|lower|fold|cross|shrug|breathe|touch|tap|pat|rub|scratch|move|hold|frown|laugh|squint)\w*\b",
    re.I,
)
_UNSUPPORTED_BODY_VERB = re.compile(
    r"\b(?:kick|cartwheel|backflip|crawl|dance|salute|crouch|stretch|spin|kneel|squat|punch|run|walk|hop|leap|roll|grab|throw|toss)\w*\b",
    re.I,
)
_POSE_REORIENTATION = re.compile(
    r"\b(?:turn|roll)\w*\s+(?:over|onto\s+(?:her|his|their|your|the)?\s*(?:back|side|stomach))\b",
    re.I,
)
_BODY_SIDE_PATTERNS = {
    "left": re.compile(
        r"\bleft(?:[- ](?:hand|arm|leg|foot|shoulder|side)|\s+(?:hand|arm|leg|foot|shoulder))\b",
        re.I,
    ),
    "right": re.compile(
        r"\bright(?:[- ](?:hand|arm|leg|foot|shoulder|side)|\s+(?:hand|arm|leg|foot|shoulder))\b",
        re.I,
    ),
    "both": re.compile(
        r"\bboth\s+(?:hands|arms|legs|feet|shoulders)\b",
        re.I,
    ),
}
_ACTION_COUNT_PATTERNS = {
    1: re.compile(r"\bonce\b|\bone\b|\b1\s*(?:time|times)\b", re.I),
    2: re.compile(r"\btwice\b|\btwo\b|\b2\s*(?:time|times)\b", re.I),
    3: re.compile(r"\bthree\b|\b3\s*(?:time|times)\b", re.I),
}
_ACTION_FAMILY_PATTERNS = {
    "wave": re.compile(r"\bwav\w*\b", re.I),
    "smile": re.compile(r"\b(?:smil|grin)\w*\b", re.I),
    "wink": re.compile(r"\bwink\w*\b", re.I),
    "blink": re.compile(r"\bblink\w*\b", re.I),
    "nod": re.compile(r"\bnod\w*\b", re.I),
    "head-shake": re.compile(r"\bshak\w*\s+(?:her|his|their|the)?\s*head\b", re.I),
    "look": re.compile(r"\b(?:look|gaze|stare)\w*\b", re.I),
    "point": re.compile(r"\bpoint\w*\b", re.I),
    "touch": re.compile(r"\b(?:touch|tap|pat|rub|scratch)\w*\b", re.I),
    "move-limb": re.compile(
        r"\bmov\w*\s+(?:(?:her|his|their|your|the)\s+)?(?:(?:left|right|both)\s+)?(?:hand|hands|arm|arms|leg|legs|foot|feet)\b",
        re.I,
    ),
    "clap": re.compile(r"\bclap\w*\b", re.I),
    "turn": re.compile(r"\bturn\w*\b", re.I),
    "lean": re.compile(r"\blean\w*\b", re.I),
    "sit": re.compile(r"\bsit\w*\b", re.I),
    "stand": re.compile(r"\bstand\w*\b", re.I),
    "lie": re.compile(r"\b(?:lie|lies|lying|recline)\w*\b", re.I),
    "jump": re.compile(r"\bjump\w*\b", re.I),
    "bow": re.compile(r"\bbow\w*\b", re.I),
    "raise-limb": re.compile(
        r"\b(?:rais|lift)\w*\s+(?:(?:her|his|their|your|the)\s+)?(?:(?:left|right|both)\s+)?(?:hand|hands|arm|arms|leg|legs|foot|feet)\b",
        re.I,
    ),
    "lower-limb": re.compile(
        r"\blower\w*\s+(?:(?:her|his|their|your|the)\s+)?(?:(?:left|right|both)\s+)?(?:hand|hands|arm|arms|leg|legs|foot|feet)\b",
        re.I,
    ),
    "fold-arms": re.compile(r"\b(?:fold|cross)\w*\s+(?:her|his|their|your)?\s*arms\b", re.I),
    "shrug": re.compile(r"\bshrug\w*\b", re.I),
    "breathe": re.compile(r"\b(?:breath|breathe)\w*\b", re.I),
    "hold-limb": re.compile(
        r"\bhold\w*\s+(?:(?:her|his|their|your|the)\s+)?(?:(?:left|right|both)\s+)?(?:hand|hands|arm|arms|leg|legs)\b",
        re.I,
    ),
    "frown": re.compile(r"\bfrown\w*\b", re.I),
    "laugh": re.compile(r"\blaugh\w*\b", re.I),
    "squint": re.compile(r"\bsquint\w*\b", re.I),
    "eyebrow": re.compile(
        r"\b(?:rais|lift|arch)\w*\s+(?:an?\s+|her\s+|his\s+)?eyebrow\b",
        re.I,
    ),
}

_FACE_ACTION_FAMILIES = {
    "smile",
    "wink",
    "blink",
    "look",
    "frown",
    "laugh",
    "squint",
    "eyebrow",
}
_HAND_ACTION_FAMILIES = {
    "wave",
    "point",
    "touch",
    "move-limb",
    "hold-limb",
    "clap",
    "fold-arms",
    "raise-limb",
    "lower-limb",
}
_POSTURE_CHANGING_FAMILIES = {"sit", "stand", "lie", "lean"}
def _body_sides(value: str) -> set[str]:
    return {name for name, pattern in _BODY_SIDE_PATTERNS.items() if pattern.search(value)}


def _action_counts(value: str) -> set[int]:
    counts = {count for count, pattern in _ACTION_COUNT_PATTERNS.items() if pattern.search(value)}
    counts.update(
        int(number) for number in re.findall(r"\b(\d{1,2})\s*(?:times?\b)", value, re.I)
    )
    return counts


def _acting_hand_sides(value: str) -> set[str]:
    """Return acting-hand sides without confusing a touched target's side."""

    sides = set()
    for family, component_sides, _counts, window in _action_components(value):
        if family in {"move-limb", "hold-limb", "raise-limb", "lower-limb"} and not re.search(
            r"\b(?:hand|hands|arm|arms)\b", window, re.I
        ):
            continue
        if family == "touch":
            actors = re.findall(
                r"\b(?:with|using)\s+(?:(?:her|his|their|your|the)\s+)?"
                r"(left|right)\s+hand\b|"
                r"\b(left|right)\s+hand\b[^.!?]{0,32}\b(?:touch|tap|pat|rub|scratch)\w*\b",
                window,
                re.I,
            )
            sides.update(side.casefold() for pair in actors for side in pair if side)
        else:
            sides.update(component_sides)
    if "both" in sides:
        sides.update(("left", "right"))
    return sides & {"left", "right"}


def _hand_action_families(value: str) -> set[str]:
    actions = set()
    for family, _sides, _counts, window in _action_components(value):
        if family not in _HAND_ACTION_FAMILIES:
            continue
        if family in {"move-limb", "hold-limb", "raise-limb", "lower-limb"} and not re.search(
            r"\b(?:hand|hands|arm|arms)\b", window, re.I
        ):
            continue
        actions.add(family)
    return actions


def _action_family_sequence(value: str) -> tuple[str, ...]:
    matches = []
    for name, pattern in _ACTION_FAMILY_PATTERNS.items():
        matches.extend((match.start(), name) for match in pattern.finditer(value))
    return tuple(name for _start, name in sorted(matches))


def _action_components(
    value: str,
) -> tuple[tuple[str, frozenset[str], frozenset[int], str], ...]:
    """Bind source-local modifiers to each finite action in source order."""

    matches = []
    for name, pattern in _ACTION_FAMILY_PATTERNS.items():
        matches.extend((match.start(), match.end(), name) for match in pattern.finditer(value))
    matches.sort()
    separator = re.compile(
        r"[,;，；]|\b(?:and|then|while|as)\b",
        re.I,
    )
    components = []
    for index, (start, end, name) in enumerate(matches):
        if index == 0:
            left = 0
        else:
            between = value[matches[index - 1][1] : start]
            separators = tuple(separator.finditer(between))
            left = (
                matches[index - 1][1] + separators[-1].end()
                if separators
                else matches[index - 1][1]
            )
        if index + 1 == len(matches):
            right = len(value)
        else:
            between = value[end : matches[index + 1][0]]
            next_separator = separator.search(between)
            right = end + next_separator.start() if next_separator else matches[index + 1][0]
        window = value[left:right]
        components.append(
            (name, frozenset(_body_sides(window)), frozenset(_action_counts(window)), window)
        )
    return tuple(components)


def _has_held_object_transaction(value: str) -> bool:
    """Recognize contact-changing object actions without swallowing common body idioms."""

    candidate = _OBJECT_ACTION_IDIOM.sub(" ", value)
    return bool(_IMPLICIT_OBJECT_CONTACT_ACTION.search(candidate)) or any(
        pattern.search(candidate) for pattern in _OBJECT_HANDLING_PATTERNS
    )


def _face_modifiers(value: str) -> frozenset[str]:
    if not set(_action_family_sequence(value)) & _FACE_ACTION_FAMILIES:
        return frozenset()
    modifiers = set()
    if re.search(r"\b(?:soft|small|gentle|subtle|slight|faint)\w*\b", value, re.I):
        modifiers.add("subtle")
    if re.search(r"\b(?:broad|wide|big|intense)\w*\b", value, re.I):
        modifiers.add("broad")
    if re.search(
        r"\b(?:without\s+(?:showing\s+)?teeth|closed[- ]mouth)\b", value, re.I
    ):
        modifiers.add("closed-mouth")
    if re.search(
        r"\b(?:toothy|showing\s+(?:her|his|their)?\s*teeth|teeth\s+visible)\b", value, re.I
    ):
        modifiers.add("toothy")
    return frozenset(modifiers)


def _occupied_hands(value: str) -> frozenset[str]:
    hands = set()
    patterns = (
        r"\b(?:holds?|holding|grips?|gripping|carries|carrying)\b[^.\n]{0,80}"
        r"\b(?:in|with)\s+(?:(?:her|his|their|the)\s+)?(left|right|both)\s+hands?\b",
        r"\b(left|right|both)\s+hands?\b[^.\n]{0,50}"
        r"\b(?:holds?|holding|grips?|gripping|carries|carrying)\b",
        r"\b(?:camera|phone)\b[^.\n]{0,80}\b(left|right|both)\s+hands?\b",
    )
    for pattern in patterns:
        for side in re.findall(pattern, value, re.I):
            if side.casefold() == "both":
                hands.update(("left", "right"))
            else:
                hands.add(side.casefold())
    if not hands and _SELFIE_VIEW.search(value) and _HELD_CAMERA.search(value):
        hands.update(("left", "right"))
    return frozenset(hands)


def _count_phrase(counts: frozenset[int]) -> str:
    if not counts:
        return ""
    if len(counts) != 1:
        raise ValueError("one action cannot carry conflicting repeat counts")
    count = next(iter(counts))
    if count == 1:
        return " once"
    if count == 2:
        return " twice"
    return f" {count} times"


def _side_phrase(sides: frozenset[str], *, noun: str = "hand") -> str:
    if "both" in sides or {"left", "right"}.issubset(sides):
        plural = "feet" if noun == "foot" else f"{noun}s"
        return f" both {plural}"
    if "left" in sides:
        return f" her left {noun}"
    if "right" in sides:
        return f" her right {noun}"
    return ""


def _limb_noun(source: str) -> str:
    if re.search(r"\b(?:arm|arms)\b", source, re.I):
        return "arm"
    if re.search(r"\b(?:leg|legs)\b", source, re.I):
        return "leg"
    if re.search(r"\b(?:foot|feet)\b", source, re.I):
        return "foot"
    return "hand"


def _motion_adverb(source: str) -> str:
    if re.search(r"\b(?:slow|slowly|gradual|gradually)\b", source, re.I):
        return " slowly"
    if re.search(r"\b(?:quick|quickly|rapid|rapidly|fast)\b", source, re.I):
        return " quickly"
    if re.search(r"\b(?:gentle|gently|soft|softly)\b", source, re.I):
        return " gently"
    return ""


def _spatial_direction(source: str) -> str:
    choices = []
    patterns = {
        "upward": r"\b(?:up|upward|upwards|above)\b",
        "downward": r"\b(?:down|downward|downwards|below)\b",
        "toward screen left": r"\bscreen\s+left(?:ward|wards)?\b",
        "toward screen right": r"\bscreen\s+right(?:ward|wards)?\b",
        "to her left": r"\b(?<!screen\s)left(?:ward|wards)?\b",
        "to her right": r"\b(?<!screen\s)right(?:ward|wards)?\b",
        "forward": r"\bforward(?:s)?\b",
        "backward": r"\bback(?:ward|wards)?\b",
    }
    for direction, pattern in patterns.items():
        if re.search(pattern, source, re.I):
            choices.append(direction)
    return choices[0] if len(choices) == 1 else ""


def _source_action_is_simple(source: str) -> bool:
    """Reject negation or an unmodelled action attached to a supported action."""

    if _NEGATED_BODY_ACTION.search(source) or _UNSUPPORTED_BODY_VERB.search(source):
        return False
    parts = re.split(
        r"\s*(?:[,;，；]|\b(?:and|then|while|as)\b)\s*",
        source,
        flags=re.I,
    )
    endpoint = re.compile(
        r"^(?:(?:she|he|they|it)\s+)?(?:settle|hold|keep|remain|return|rest|stop|finish|complete)\w*(?:\s+[^,;，；]+)?$",
        re.I,
    )
    for part in parts:
        part = part.strip(" .!?。！？")
        if not part:
            continue
        if _action_family_sequence(part) or endpoint.fullmatch(part):
            continue
        return False
    if re.search(
        r"\bwith\s+(?!(?:(?:her|his|their|your)\s+)?(?:left|right|both)\s+hands?\b|"
        r"(?:teeth\s+visible|no\s+teeth|a\s+(?:small|soft|gentle)\s+smile)\b)",
        source,
        re.I,
    ):
        return False
    return True


def _face_style_phrase(source: str) -> str:
    modifiers = _face_modifiers(source)
    parts = []
    if "subtle" in modifiers:
        parts.append(
            "softly"
            if re.search(r"\bsoft(?:ly)?\b", source, re.I)
            else "gently"
            if re.search(r"\bgentl(?:e|y)\b", source, re.I)
            else "subtly"
        )
    elif "broad" in modifiers:
        parts.append("broadly")
    if "closed-mouth" in modifiers:
        parts.append("without showing teeth")
    elif "toothy" in modifiers:
        parts.append("with teeth visible")
    return (" " + " and ".join(parts)) if parts else ""


def _compile_character_action(source: str, *, default_hand: str | None = None) -> str:
    """Compile validated finite actions; never publish planner-authored free prose."""

    if not _source_action_is_simple(source) or _POSE_REORIENTATION.search(source):
        raise ValueError("character action is outside the finite source grammar")
    clauses = []
    components = _action_components(source)
    if not components:
        raise ValueError("character action is outside the finite source grammar")
    has_parallel = bool(_PARALLEL_MARKER.search(source))
    has_sequential = bool(_SEQUENTIAL_MARKER.search(source))
    if len(components) > 1 and has_parallel and has_sequential:
        raise ValueError("mixed character phases require structured phase data")
    if len(components) > 1 and re.search(
        r"\b(?:before|after|only\s+after)\b",
        source,
        re.I,
    ):
        raise ValueError("non-textual body order requires structured phase data")
    for family, sides, counts, window in components:
        if not sides and default_hand and family in _HAND_ACTION_FAMILIES:
            sides = frozenset({default_hand})
        count = _count_phrase(counts)
        side = _side_phrase(sides)
        adverb = _motion_adverb(window)
        if family == "wave":
            clause = f"She waves{side}{adverb}{count}"
        elif family == "smile":
            clause = "She smiles" + _face_style_phrase(window)
        elif family == "wink":
            clause = f"She winks{adverb}{count}"
        elif family == "blink":
            clause = f"She blinks{adverb}{count}"
        elif family == "nod":
            clause = f"She nods{adverb}{count}"
        elif family == "head-shake":
            clause = f"She shakes her head{adverb}{count}"
        elif family == "clap":
            clause = f"She claps both hands{adverb}{count}"
        elif family == "stand":
            clause = "She stands up and settles in the new upright posture"
        elif family == "sit":
            clause = "She sits down and settles in the new seated posture"
        elif family == "lie":
            clause = "She lies down and settles in the requested reclined posture"
        elif family == "jump":
            clause = f"She jumps{count} and lands in a stable posture"
        elif family == "bow":
            clause = f"She bows{adverb}{count} and settles"
        elif family == "fold-arms":
            clause = "She folds her arms and holds that pose"
        elif family == "shrug":
            clause = f"She shrugs{adverb}{count} and settles"
        elif family == "breathe":
            clause = f"She takes a slow breath{count} and settles"
        elif family == "frown":
            clause = "She frowns" + _face_style_phrase(window)
        elif family == "laugh":
            clause = "She laughs" + _face_style_phrase(window)
        elif family == "squint":
            clause = "She squints" + _face_style_phrase(window)
        elif family == "eyebrow":
            clause = f"She raises an eyebrow{count}"
        elif family == "raise-limb":
            limb = _limb_noun(window)
            target = _side_phrase(sides, noun=limb) or f" the requested {limb}"
            pronoun = "them" if "both" in sides or {"left", "right"}.issubset(sides) else "it"
            clause = f"She raises{target}{adverb} and holds {pronoun} there"
        elif family == "lower-limb":
            limb = _limb_noun(window)
            target = _side_phrase(sides, noun=limb) or f" the requested {limb}"
            clause = f"She lowers{target}{adverb} and settles"
        elif family == "move-limb":
            limb = _limb_noun(window)
            target = _side_phrase(sides, noun=limb) or f" the requested {limb}"
            direction = _spatial_direction(window)
            direction_text = f" {direction}" if direction else ""
            clause = f"She moves{target}{direction_text}{adverb}{count} and settles"
        elif family == "hold-limb":
            limb = _limb_noun(window)
            target = _side_phrase(sides, noun=limb) or f" the requested {limb}"
            direction = _spatial_direction(window)
            position = f" {direction}" if direction else " in the requested position"
            clause = f"She holds{target}{position}"
        elif family == "point":
            direction = _spatial_direction(window)
            if not direction:
                raise ValueError("point action requires a supported source direction")
            clause = f"She points{side} {direction}{adverb}"
        elif family == "look":
            direction = _spatial_direction(window)
            if not direction:
                raise ValueError("gaze action requires a supported source direction")
            clause = f"She looks {direction}{adverb} and holds that gaze"
        elif family == "turn":
            direction = _spatial_direction(window)
            if not direction:
                raise ValueError("turn action requires a supported source direction")
            part = "her head" if re.search(r"\bhead\b", window, re.I) else "her body"
            clause = f"She turns {part} {direction}{adverb} and settles"
        elif family == "lean":
            direction = _spatial_direction(window)
            if direction not in {
                "forward",
                "backward",
                "toward screen left",
                "toward screen right",
                "to her left",
                "to her right",
            }:
                raise ValueError("lean action requires a supported source direction")
            clause = f"She leans {direction}{adverb} and settles in that posture"
        elif family == "touch":
            actor_match = re.search(
                r"\b(?:with|using)\s+(?:(?:her|his|their|your|the)\s+)?"
                r"(left|right)\s+hand\b|"
                r"\b(left|right)\s+hand\b[^.!?]{0,32}\b(?:touch|tap|pat|rub|scratch)\w*\b",
                window,
                re.I,
            )
            target_match = re.search(
                r"\b(?:(left|right)\s+)?(head|hair|face|cheek|chin|temple|shoulder|arm|hand)\b",
                window,
                re.I,
            )
            if target_match is None:
                raise ValueError("touch action requires a supported body target")
            target = " ".join(part for part in target_match.groups() if part).casefold()
            actor = (
                next(
                    (part.casefold() for part in actor_match.groups() if part),
                    default_hand,
                )
                if actor_match
                else default_hand
            )
            actor_phrase = f" with her {actor} hand" if actor else " with one hand"
            clause = f"She touches her {target}{actor_phrase}{adverb}{count} and settles"
        else:
            raise ValueError("canonical character action requires structured target data")
        clauses.append(clause)
    if len(clauses) > 1 and has_parallel:
        simultaneous = []
        for clause in clauses:
            simultaneous.append(re.sub(r"^She\s+", "she ", clause))
        return "At the same time, " + "; ".join(simultaneous) + "."
    return ". Then ".join(clauses) + ("." if clauses else "")


def _compile_character_emotion(source: str) -> str:
    face_components = [
        component
        for component in _action_components(source)
        if component[0] in _FACE_ACTION_FAMILIES
    ]
    if not face_components:
        return ""
    family, _sides, _counts, face_window = face_components[-1]
    modifiers = _face_modifiers(face_window)
    if family == "smile":
        qualities = []
        if "subtle" in modifiers:
            qualities.append("subtle")
        elif "broad" in modifiers:
            qualities.append("broad")
        if "closed-mouth" in modifiers:
            qualities.append("closed-mouth")
        elif "toothy" in modifiers:
            qualities.append("toothy")
        return "A " + (" ".join(qualities) + " " if qualities else "visible ") + "smile."
    style = _face_style_phrase(face_window)
    descriptions = {
        "wink": "A visible wink endpoint",
        "blink": "Eyes settled after the requested blink",
        "look": "The requested gaze endpoint",
        "frown": "A frown" + style,
        "laugh": "A laughing expression" + style,
        "squint": "A visible squint" + style,
        "eyebrow": "One visibly raised eyebrow",
    }
    return descriptions[family] + "."


def _validate_measurement(payload: dict, name: str, limit: float, clauses: str) -> None:
    value = payload[name]
    if type(value) not in {int, float} or not 0 <= value <= limit or not math.isfinite(value):
        raise ValueError("invalid camera measurement")
    evidence = []
    for number, unit in _MEASUREMENT.findall(clauses):
        unit = unit.casefold()
        is_angle = unit in {"degree", "degrees", "°"}
        if is_angle != (name == "rotation_degrees"):
            continue
        multiplier = 100 if unit in {"m", "meter", "meters", "metre", "metres"} else 1
        evidence.append(float(number) * multiplier)
    if not value:
        if evidence and payload["camera_motion"] in {"adjust", "handheld"}:
            raise ValueError("explicit camera measurement was omitted")
        return
    if not any(math.isclose(value, candidate) for candidate in evidence):
        raise ValueError("camera measurement lacks source evidence")


def _eye_level_relation(clauses: str) -> str | None:
    """Retain a measured eye-level target instead of treating it as an added rotation."""

    relations = set(
        re.findall(
            r"\b\d+(?:\.\d+)?\s*(?:degrees?|°)\s+(above|below)\s+"
            r"(?:(?:her|his|their|your|the\s+character's)\s+)?eye[- ]level\b",
            clauses,
            re.I,
        )
    )
    return next(iter(relations)).lower() if len(relations) == 1 else None


def _temporal_track_pair(
    source: str,
    marker_start: int,
    marker_end: int,
    spans: list[tuple[int, int, str]],
) -> tuple[str, str, bool] | None:
    """Return the two tracks related by a connective and whether it is clause-initial."""

    if any(start < marker_end and marker_start < end for start, end, _track in spans):
        return None

    prefix = source[:marker_start]
    clause_initial = not prefix.strip() or bool(re.search(r"[.!?。！？;；]\s*$", prefix))
    if clause_initial:
        following = [span for span in spans if span[0] >= marker_end]
        if not following:
            return None
        first = following[0][2]
        second = next((track for _start, _end, track in following[1:] if track != first), None)
        return (first, second, True) if second else None

    before = [span for span in spans if span[1] <= marker_start]
    after = [span for span in spans if span[0] >= marker_end]
    if not before or not after or before[-1][2] == after[0][2]:
        return None
    return before[-1][2], after[0][2], False


def _ordered_track_relation(first: str, second: str) -> str | None:
    if first == "camera" and second == "character":
        return "camera_then_body"
    if first == "character" and second == "camera":
        return "body_then_camera"
    return None


def _temporal_relations_with_source_evidence(
    source: str,
    camera_spans: list[tuple[int, int]],
    character_spans: list[tuple[int, int]],
) -> set[str]:
    """Resolve connective semantics without equating text order with execution order."""

    spans = sorted(
        [(start, end, "camera") for start, end in camera_spans]
        + [(start, end, "character") for start, end in character_spans]
    )
    evidence_source = source
    for quoted in re.finditer(
        r"\"[^\"\n]*\"|'[^'\n]*'|“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』",
        source,
    ):
        evidence_source = (
            evidence_source[: quoted.start()]
            + " " * (quoted.end() - quoted.start())
            + evidence_source[quoted.end() :]
        )
    relations: set[str] = set()
    for marker in _PARALLEL_MARKER.finditer(evidence_source):
        pair = _temporal_track_pair(source, marker.start(), marker.end(), spans)
        if pair:
            relations.add("parallel")

    for marker in _SEQUENTIAL_MARKER.finditer(evidence_source):
        pair = _temporal_track_pair(source, marker.start(), marker.end(), spans)
        if not pair:
            continue
        first, second, clause_initial = pair
        connective = " ".join(marker.group().casefold().split())
        reverse = (connective in {"only after", "after"} and not clause_initial) or (
            connective == "before" and clause_initial
        )
        if reverse:
            first, second = second, first
        relation = _ordered_track_relation(first, second)
        if relation:
            relations.add(relation)
    return relations


def _parse_shot_plan(
    content: str, request_id: str, user_speech: str, camera_context: str = ""
) -> ShotPlan:
    payload = json.loads(content)
    if isinstance(payload, dict):
        has_body_clauses = "body_action_clauses" in payload
        has_temporal_relation = "temporal_relation" in payload
        if has_body_clauses != has_temporal_relation:
            raise ValueError("partial unified motion schema")
        canonical_fields = {"character_action", "character_emotion"}
        supplied_canonical_fields = canonical_fields.intersection(payload)
        if supplied_canonical_fields and supplied_canonical_fields != canonical_fields:
            raise ValueError("partial canonical character schema")
        canonical_motion_schema = supplied_canonical_fields == canonical_fields
        legacy_motion_schema = not has_body_clauses
        if canonical_motion_schema and legacy_motion_schema:
            raise ValueError("canonical character schema requires unified motion schema")
        if has_body_clauses and not canonical_motion_schema:
            raise ValueError("unified motion schema requires one canonical character action")
        payload.setdefault("camera_path", "unchanged")
        payload.setdefault("translation_cm", 0)
        payload.setdefault("rotation_degrees", 0)
        payload.setdefault("displacement_reference", "screen")
        payload.setdefault("body_action_clauses", [])
        payload.setdefault("temporal_relation", "independent")
        payload.setdefault("character_action", "")
        payload.setdefault("character_emotion", "")
    else:
        legacy_motion_schema = False
        canonical_motion_schema = False
    if not isinstance(payload, dict) or set(payload) != {
        "request_id",
        "camera_clauses",
        "position_clauses",
        "body_action_clauses",
        "temporal_relation",
        "character_action",
        "character_emotion",
        "displacement_steps",
        "translation_cm",
        "rotation_degrees",
        *_SHOT_ENUMS,
    }:
        raise ValueError("unexpected shot plan schema")
    if payload["request_id"] != request_id:
        raise ValueError("stale shot plan")
    for name, choices in _SHOT_ENUMS.items():
        if not isinstance(payload[name], str) or payload[name] not in choices:
            raise ValueError("unknown shot choice")
    if (
        not isinstance(payload["temporal_relation"], str)
        or payload["temporal_relation"] not in _TEMPORAL_RELATIONS
    ):
        raise ValueError("unknown temporal relation")
    for name in ("character_action", "character_emotion"):
        value = payload[name]
        if not isinstance(value, str) or len(value) > 1200 or _CONTROL_MARKER.search(value):
            raise ValueError("invalid canonical character field")
        payload[name] = value.strip()
        if payload[name]:
            raise ValueError("planner-authored character prose is not accepted")
    spans = []
    removal_spans = []
    camera_spans = []
    character_spans = []
    position_spans = []
    body_action_spans = []
    for field in ("camera_clauses", "position_clauses", "body_action_clauses"):
        clauses = payload[field]
        if not isinstance(clauses, list) or len(clauses) > 8:
            raise ValueError("invalid source clauses")
        field_spans = []
        for clause in clauses:
            if not isinstance(clause, str) or not clause.strip() or user_speech.count(clause) != 1:
                raise ValueError("source clause is not unique in current request")
            if field == "body_action_clauses" and not any(char.isalnum() for char in clause):
                raise ValueError("body action clause has no action evidence")
            start = user_speech.index(clause)
            field_spans.append((start, clause))
            spans.append((start, start + len(clause)))
            if field == "camera_clauses":
                camera_spans.append((start, start + len(clause)))
            else:
                character_spans.append((start, start + len(clause)))
                if field == "position_clauses":
                    position_spans.append((start, start + len(clause)))
                else:
                    body_action_spans.append((start, start + len(clause)))
            if field != "body_action_clauses":
                removal_spans.append((start, start + len(clause)))
        if field == "camera_clauses":
            _validate_camera_clause_continuity(clauses, user_speech)
        payload[field] = tuple(clause for _start, clause in sorted(field_spans))
    spans.sort()
    if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping source clauses")
    body_action_source = " ".join(payload["body_action_clauses"])
    if _has_held_object_transaction(body_action_source):
        raise ValueError("held-object transaction cannot be owned by shot planning")
    if _APPEARANCE_CHANGE_ACTION.search(body_action_source):
        raise ValueError("appearance transaction cannot be owned by shot planning")
    unclaimed_source = user_speech
    for start, end in sorted(spans, reverse=True):
        unclaimed_source = unclaimed_source[:start] + " " + unclaimed_source[end:]
    if camera_spans and (
        _has_held_object_transaction(unclaimed_source)
        or _has_held_object_transaction(body_action_source)
    ):
        raise ValueError("camera and held-object action require the Subject transaction")
    if camera_spans and (
        _APPEARANCE_CHANGE_ACTION.search(unclaimed_source)
        or _APPEARANCE_CHANGE_ACTION.search(body_action_source)
    ):
        raise ValueError("camera and appearance action require the Subject transaction")
    has_canonical_source = bool(payload["body_action_clauses"])
    character_action_blocked = False
    if canonical_motion_schema:
        compiled_action = ""
        compiled_emotion = ""
        if has_canonical_source:
            residual = re.sub(
                r"\b(?:and|then|while|as|before|after|please|now|also|you|your|the|she|he|they|i|me|my|her|his|their|at|same|time)\b",
                " ",
                unclaimed_source,
                flags=re.I,
            )
            has_unclaimed_content = any(char.isalnum() for char in residual)
            acting_hands = _acting_hand_sides(body_action_source)
            occupied_hands = _occupied_hands(camera_context)
            hand_actions = _hand_action_families(body_action_source)
            two_hand_action = bool(
                {"clap", "fold-arms"} & hand_actions or {"left", "right"}.issubset(acting_hands)
            )
            default_hand = None
            if hand_actions and not acting_hands and not two_hand_action:
                available_hands = {"left", "right"} - set(occupied_hands)
                if "right" in available_hands:
                    default_hand = "right"
                elif "left" in available_hands:
                    default_hand = "left"
                else:
                    character_action_blocked = True
            if (acting_hands & set(occupied_hands)) or (two_hand_action and occupied_hands):
                character_action_blocked = True
            try:
                if has_unclaimed_content or character_action_blocked:
                    raise ValueError("character clauses do not cover the current instruction")
                first_body_start = min(start for start, _end in body_action_spans)
                last_body_end = max(end for _start, end in body_action_spans)
                body_timeline_source = user_speech[first_body_start:last_body_end]
                relation_prefix = user_speech[
                    max(
                        max(
                            (end for _start, end in camera_spans if end <= first_body_start),
                            default=0,
                        ),
                        0,
                    ) : first_body_start
                ]
                if len(body_action_spans) == 1 and not re.search(
                    r"\b(?:then|before|after)\b",
                    body_timeline_source,
                    re.I,
                ):
                    relation_prefix = ""
                compiled_action = _compile_character_action(
                    (relation_prefix + body_timeline_source).strip(),
                    default_hand=default_hand,
                )
                compiled_emotion = _compile_character_emotion(body_timeline_source)
            except ValueError:
                compiled_action = ""
                compiled_emotion = ""
        payload["character_action"] = compiled_action
        payload["character_emotion"] = compiled_emotion
    relation = payload["temporal_relation"]
    if relation != "independent" and not (camera_spans and character_spans):
        raise ValueError("temporal relation requires camera and character tracks")
    evidenced_relations = _temporal_relations_with_source_evidence(
        user_speech, camera_spans, character_spans
    )
    if len(evidenced_relations) > 1:
        raise ValueError("interleaved camera and character tracks need more than one phase")
    if relation == "independent" and evidenced_relations:
        raise ValueError("independent relation contradicts explicit temporal evidence")
    if relation != "independent" and relation not in evidenced_relations:
        raise ValueError("temporal relation lacks matching source evidence")
    path = payload["camera_path"]
    camera_changed = path != "unchanged" or any(
        payload[name] != "unchanged" for name in ("distance", "angle", "composition")
    )
    if (payload["camera_motion"] == "adjust" and not camera_changed) or (
        payload["camera_motion"] in {"none", "hold"} and camera_changed
    ):
        raise ValueError("inconsistent camera motion")
    clauses = " ".join(payload["camera_clauses"])
    _validate_measurement(payload, "translation_cm", 100, clauses)
    _validate_measurement(payload, "rotation_degrees", 30, clauses)
    eye_relation = _eye_level_relation(clauses)
    if eye_relation and payload["camera_motion"] in {"adjust", "handheld"}:
        expected_angle = "higher" if eye_relation == "above" else "lower"
        if payload["angle"] != expected_angle:
            raise ValueError("eye-level target conflicts with selected camera angle")
    if path != "unchanged" and any(
        payload[name] != "unchanged" for name in ("distance", "angle", "composition")
    ):
        raise ValueError("camera path conflicts with independent reframing")
    if path != "unchanged":
        kind, direction = path.split("-")
        direction_source = rf"\b{direction}\b"
        if (
            payload["camera_motion"] != "adjust"
            or not _PATH_EVIDENCE[kind].search(clauses)
            or not re.search(direction_source, clauses, re.I)
        ):
            raise ValueError("camera path lacks compatible source evidence")
    if payload["translation_cm"] and not (
        path.startswith("truck-")
        or (path == "unchanged" and payload["distance"] in {"closer", "wider"})
    ):
        raise ValueError("translation measurement has no translation")
    if payload["rotation_degrees"] and not (
        path.startswith("orbit-") or (path == "unchanged" and payload["angle"] != "unchanged")
    ):
        raise ValueError("angle measurement has no angular move")
    if payload["camera_motion"] in {"none", "hold"} and (
        payload["translation_cm"] or payload["rotation_degrees"]
    ):
        raise ValueError("stationary camera has a movement measurement")
    if payload["camera_motion"] == "handheld" and not any(
        term in clause.casefold()
        for clause in payload["camera_clauses"]
        for term in _HANDHELD_TERMS
    ):
        raise ValueError("handheld camera motion lacks explicit source evidence")
    if payload["camera_motion"] != "none" and not payload["camera_clauses"]:
        raise ValueError("camera motion lacks source")
    if payload["character_displacement"] != "none" and not payload["position_clauses"]:
        raise ValueError("character displacement lacks source")
    steps = payload["displacement_steps"]
    if type(steps) is not int or steps not in {0, 1, 2}:
        raise ValueError("invalid displacement step count")
    if (payload["character_displacement"] == "none") != (steps == 0):
        raise ValueError("inconsistent displacement step count")
    position_source = " ".join(payload["position_clauses"])
    own_coordinates = bool(_CHARACTER_COORDINATES.search(position_source))
    if own_coordinates and payload["displacement_reference"] == "screen":
        payload["displacement_reference"] = "character"
    if payload["character_displacement"] in {"left", "right"}:
        if (payload["displacement_reference"] == "character") != own_coordinates:
            raise ValueError("character coordinates lack matching source evidence")
        direction = payload["character_displacement"]
        if not re.search(
            rf"\b{direction}\b", position_source, re.I
        ):
            raise ValueError("character direction lacks source evidence")
    if (
        path.startswith("orbit-")
        and relation in {"parallel", "independent"}
        and (
            payload["character_displacement"] != "none"
            or _RELOCATING_BODY_ACTION.search(" ".join(payload["body_action_clauses"]))
            or re.search(
                r"\b(?:jump|hop|leap|roll)\w*\s+(?:to|toward|towards|into)\s+(?:screen\s+)?(?:left|right|forward|backward)\b",
                " ".join(payload["body_action_clauses"]),
                re.I,
            )
        )
    ):
        raise ValueError("moving orbit anchor requires an explicit sequential relation")
    selfie_view = bool(_SELFIE_VIEW.search(camera_context))
    selfie_handheld = selfie_view and bool(_HELD_CAMERA.search(camera_context))
    limitation = "occupied-hand-action-unsupported" if character_action_blocked else ""
    limited_selfie_move = (
        path != "unchanged"
        or payload["distance"] != "unchanged"
        or payload["composition"] != "unchanged"
        or payload["translation_cm"]
        or payload["rotation_degrees"] > 5
    )
    if (
        selfie_view
        and payload["camera_motion"] in {"adjust", "handheld"}
        and (limited_selfie_move or not selfie_handheld)
    ):
        payload.update(
            camera_motion="none",
            camera_path="unchanged",
            distance="unchanged",
            angle="unchanged",
            composition="unchanged",
            translation_cm=0,
            rotation_degrees=0,
        )
        selfie_limitation = (
            "selfie-rig-travel-unsupported" if selfie_handheld else "selfie-support-unconfirmed"
        )
        limitation = "+".join(part for part in (limitation, selfie_limitation) if part)
    body_speech = user_speech
    for start, end in sorted(removal_spans, reverse=True):
        body_speech = body_speech[:start] + " " + body_speech[end:]
    ordered_body_speech = ""
    if (
        steps
        and any(char.isalnum() for char in body_speech)
        and re.search(r"\b(?:then|before|after)\b", user_speech, re.IGNORECASE)
    ):
        ordered_body_speech = user_speech
        for start, end in sorted(camera_spans, reverse=True):
            ordered_body_speech = ordered_body_speech[:start] + " " + ordered_body_speech[end:]
    legacy_camera_before_body = bool(
        payload["camera_motion"] in {"adjust", "handheld"}
        and not steps
        and camera_spans
        and not any(char.isalnum() for char in user_speech[: min(camera_spans)[0]])
        and re.match(
            r"^[\s,.;:!?，。；：！？]*(?:then\b)",
            user_speech[max(camera_spans)[1] :],
            re.I,
        )
    )
    if legacy_motion_schema:
        relation = "camera_then_body" if legacy_camera_before_body else "independent"
        payload["temporal_relation"] = relation
    camera_before_body = relation == "camera_then_body"
    displacement_before_action = True
    if position_spans and body_action_spans:
        if max(end for _start, end in position_spans) <= min(
            start for start, _end in body_action_spans
        ):
            displacement_before_action = True
        elif max(end for _start, end in body_action_spans) <= min(
            start for start, _end in position_spans
        ):
            displacement_before_action = False
        elif canonical_motion_schema:
            raise ValueError("interleaved character track requires structured action steps")
    return ShotPlan(
        **payload,
        body_speech=body_speech.strip(),
        ordered_body_speech=ordered_body_speech.strip(),
        camera_before_body=camera_before_body,
        selfie_view=selfie_view,
        selfie_handheld=selfie_handheld,
        reclined_pose=bool(_RECLINED_POSE.search(camera_context)),
        limitation=limitation,
        displacement_before_action=displacement_before_action,
        character_action_blocked=character_action_blocked,
    )


def plan_shot_intent(
    chat_client,
    user_speech: str,
    *,
    camera_context: str,
    timeout_seconds: float,
    subject_context: str = "",
) -> ShotPlanningResult:
    """Execute one bounded shot-intent chat call, rejecting stale or invalid output and ignoring late
    completions after timeout."""
    started = time.monotonic()
    request_id = uuid.uuid4().hex
    messages = [
        {"role": "system", "content": _SHOT_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "request_id": request_id,
                    "user_speech": user_speech,
                    "camera_context": camera_context,
                    "subject_context": subject_context,
                },
                ensure_ascii=False,
            ),
        },
    ]
    deadline = started + timeout_seconds

    def result(
        status: Literal["completed", "limited", "invalid", "failed", "timeout", "disabled"],
        plan: ShotPlan | None = None,
        *,
        usage: dict | None = None,
        upstream_request_id: str | None = None,
    ) -> ShotPlanningResult:
        return ShotPlanningResult(
            status,
            plan,
            max(0.0, time.monotonic() - started),
            dict(usage or {}),
            upstream_request_id,
        )

    if not _SHOT_PLANNER_CAPACITY.acquire(blocking=False):
        return result("timeout")

    def call():
        try:
            content, usage, upstream_request_id = chat_client(messages)
            return content, dict(usage or {}), upstream_request_id, time.monotonic()
        finally:
            _SHOT_PLANNER_CAPACITY.release()

    try:
        future = _SHOT_PLANNER_EXECUTOR.submit(call)
    except Exception:  # noqa: BLE001
        _SHOT_PLANNER_CAPACITY.release()
        return result("failed")
    try:
        content, usage, upstream_request_id, completed = future.result(
            timeout=max(0.0, deadline - time.monotonic())
        )
        if completed > deadline:
            return result("timeout")
    except FutureTimeoutError:
        if future.cancel():
            _SHOT_PLANNER_CAPACITY.release()
        return result("timeout")
    except Exception:  # noqa: BLE001
        return result("failed")
    try:
        plan = _parse_shot_plan(
            content, request_id, user_speech, camera_context + "\n" + subject_context
        )
        return result(
            "limited" if plan.limitation else "completed",
            plan,
            usage=usage,
            upstream_request_id=upstream_request_id,
        )
    except (ValueError, TypeError):
        return result("invalid", usage=usage, upstream_request_id=upstream_request_id)


def compiled_shot_hold_seconds(performance: str) -> float:
    """Minimum lifetime only for this module's bounded, compiled camera captions."""

    return (
        5.0
        if re.search(
            r"\b(?:"
            r"0-(?:3|5)s The camera (?:"
            r"makes one continuous coordinated adjustment over the first three seconds:|"
            r"makes one short interval of gentle, visible handheld sway "
            r"over the first three seconds:|"
            r"stops its current movement and holds the current framing steady\.)|"
            r"0-3s The camera and character tracks begin together and run simultaneously\.|"
            r"2-5s Only after the character action has completed and settles, begin the camera "
            r"track: The camera (?:makes|stops)|"
            r"0-5s (?:Execute both validated tracks once within the same continuous take\.|"
            r"The validated character track executes once:)"
            r")",
            performance,
        )
        else 0.0
    )


_ENVIRONMENT_SCOPES = {
    "unchanged": "Show only the part of this same setting inside the current camera framing.",
    "close-up": (
        "At face close-up, only the nearby background behind the head and shoulders is visible. "
        "The floor and baseboards stay outside the close-up crop; keep the same wall materials "
        "where visible, with less background detail than the wider shot."
    ),
    "upper-body": (
        "The upper-body crop shows the nearby background behind the head and torso. "
        "The floor around the feet is outside the crop; keep the same visible wall and furnishings."
    ),
    "full-body": (
        "The head-to-feet crop includes the existing surface supporting the body and a wider "
        "portion of the same setting, without requiring the whole room to appear or changing "
        "a seated or reclined posture."
    ),
}


def camera_environment(environment: str, *, distance: str = "unchanged") -> str:
    """Retain room facts while replacing obsolete requirements about their visibility."""

    text = environment
    for previous_scope in _ENVIRONMENT_SCOPES.values():
        text = text.replace(previous_scope, "")
    text = re.sub(
        r"\b(?:a\s+)?(?:wide[- ]angle|wide|panoramic|full|complete)\s+(?:view|shot)\s+of\s+",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(?:the\s+)?(?:whole|entire|complete)\s+(?:room|scene|environment)\s+"
        r"(?:is|remains|stays|must remain|must be)\s+(?:(?:always|fully|entirely)\s+)*visible[.!]?",
        "",
        text,
        flags=re.I,
    )
    text = " ".join(text.split()).strip(" ,;")
    if text and not text.endswith((".", "!", "?")):
        text += "."
    scope = _ENVIRONMENT_SCOPES.get(distance, _ENVIRONMENT_SCOPES["unchanged"])
    return " ".join(part for part in (text, scope) if part)


_EN_PREFIX = r"(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
_EN_MANNER = r"(?:(?:slowly|gently|slightly)\s+)?"
_EN_SUFFIX = r"(?:\s+(?:slightly|a little|a bit))?(?:,?\s+please)?"

_COMMANDS: tuple[tuple[CameraIntent, re.Pattern[str]], ...] = tuple(
    (intent, re.compile(pattern, re.IGNORECASE))
    for intent, pattern in (
        (
            "push-in",
            rf"{_EN_PREFIX}{_EN_MANNER}(?:zoom in|push the camera in|dolly (?:the camera )?in|"
            rf"move the camera closer){_EN_SUFFIX}",
        ),
        (
            "pull-back",
            rf"{_EN_PREFIX}{_EN_MANNER}(?:zoom out|pull the camera back|"
            rf"dolly (?:the camera )?out|move the camera (?:back|farther away)){_EN_SUFFIX}",
        ),
        (
            "hold",
            rf"{_EN_PREFIX}(?:keep the camera (?:still|steady)|hold the camera (?:still|steady)|"
            rf"hold (?:the |this |current )?framing(?: steady)?|stop (?:zooming|"
            rf"(?:the )?camera movement|moving the camera)){_EN_SUFFIX}",
        ),
    )
)


@dataclass(frozen=True)
class MotionPermissions:
    """Configure whether spoken movement requests may trigger character or camera motion
    (`character_motion` and `camera_motion`, both disabled by default). Disabled tracks return to
    standard body stages rather than being suppressed, while personas that already own camera
    behavior retain control."""

    character_motion: bool = False
    camera_motion: bool = False

    def __post_init__(self) -> None:
        for name in ("character_motion", "camera_motion"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")

    @property
    def any(self) -> bool:
        return self.character_motion or self.camera_motion


def resolve_camera_intent(text: object) -> CameraIntent | None:
    """Match a complete, explicit camera command from the supported vocabulary, ignoring partial
    matches and non-command phrasing."""

    normalized = " ".join(command_text(text).split()).strip().rstrip(".!?")
    return next((intent for intent, pattern in _COMMANDS if pattern.fullmatch(normalized)), None)


def camera_performance(intent: CameraIntent) -> str:
    """Use the existing bounded Performance lifetime without moving the avatar."""

    if intent == "hold":
        return (
            "0-5s The camera stops any camera movement and holds its current framing steady. "
            "The character's current body pose, position and object contacts remain unchanged."
        )
    motion = (
        "one subtle push-in toward the character"
        if intent == "push-in"
        else "one subtle pull-back away from the character"
    )
    return (
        f"0-5s The camera framing makes {motion} once over the first three seconds, "
        "then stops and holds the resulting framing for the rest of the segment. "
        "The change in shot size stays small: keep the full head, face and shoulders visible "
        "and preserve room for the hands and objects currently in view. "
        "The character's current body pose, position and object contacts remain unchanged. "
        "No panning, tilting, orbiting, shaking, cuts or repeated camera movement."
    )


@dataclass(frozen=True)
class CameraControl:
    """Explicit caller-supplied camera (`camera_prompt`) and character (`character_prompt`) movement
    overrides, re-applied for `hold_turns` additional turns (default 0 for current turn only) while
    deferring empty turns to the intent planner."""

    camera_prompt: str = ""
    character_prompt: str = ""
    hold_turns: int = 0

    def __post_init__(self) -> None:
        for name in ("camera_prompt", "character_prompt"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be text")
            object.__setattr__(self, name, " ".join(value.split()))
        turns = self.hold_turns
        if not isinstance(turns, int) or isinstance(turns, bool):
            raise TypeError("hold_turns must be an int")
        if turns < 0 or turns > 20:
            raise ValueError("hold_turns must be between 0 and 20")

    @property
    def active(self) -> bool:
        return bool(self.camera_prompt or self.character_prompt)

    def camera_language(self, base: str) -> str:
        """Return the Camera Language field with this turn's camera text applied."""

        if not self.camera_prompt:
            return base
        return f"{self.camera_prompt} {base}".strip() if base else self.camera_prompt

    def performance(self, base: str, *, camera_allowed: bool) -> str:
        """Build the Performance field with character movement and, when camera movement is permitted
        for the turn, camera movement."""

        parts = [base.strip()]
        if self.character_prompt:
            parts.append(self.character_prompt)
        if self.camera_prompt and camera_allowed:
            parts.append(self.camera_prompt)
        return " ".join(part for part in parts if part)

    def subject_hint(self) -> str:
        return self.character_prompt
