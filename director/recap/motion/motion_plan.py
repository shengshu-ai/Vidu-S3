# ruff: noqa: E501
"""Plan and validate a unified timeline (`dynamic_description`, `during.camera`, `scene_motion`, and
`timing`) for spoken character or camera movements, optionally revealing a leading-edge stationary
object (`reveal_object`)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ..prompts.library import _load_prompt_sections
from ..language import command_text

MOTION_PLAN_KEY = "_motion_plan"

DEFAULT_MOVE_SECONDS = 10.0
DEFAULT_CAMERA_SECONDS = 5.0
DEFAULT_AFTER_CAMERA = (
    "Locked-off shot held at the viewpoint reached by the move, static with no cuts."
)

_HEADER = """You plan ONE segment of a live digital-human video from the user's spoken command. Plan the whole command once, on one timeline for the subject, the camera and the visible scene. Return exactly one JSON object and nothing else:
{"video":{"shot_overview":"one visible event of <Subject1> in <Scene1>","dynamic_description":"the subject's visible movement only, from the first preparation to the stop","during":{"camera":"the camera's opening view, path and reached viewpoint"},"scene_motion":"what the scene shows while the camera or the subject travels (omit when the scene looks unchanged)","timing":{"motion_seconds":<number>,"terminal_pose":"one short steady end pose"}},"handoff":{"after":{"camera":"the framing and viewpoint the camera holds once the move is over, as one static shot"}}}
This task has no endpoint, reference, editable-field or needs_fields mechanism and no handoff except handoff.after.camera: ignore every instruction below about the others. "video.during.camera" is always required, also for a fixed camera. The caller supplies the static paragraphs, the timestamps and the headings; write no headings, no numeric times and no technical field names inside the prose. Write English. Use anatomical left/right for the subject's own side and "screen-left" / "screen-right" for the picture. The subject faces the lens at the start unless the opening_state says otherwise.
"""

_TASK_RULES = """
Task rules for this segment:
- The subject's own words about the move are authoritative: keep the direction, the number of steps, the camera request and the order.
- The camera request decides the camera: "fixed" / "keep the camera still" -> a fixed camera, the subject crosses or approaches within the shot; "follow" -> the camera travels with the subject; "high angle / look down" -> the camera rises above the subject and follows while looking down; none stated -> the camera follows a walk and stays put for a gesture.
- A walk away from the lens shows the subject's back; toward the lens, the subject grows larger. Name what the camera and the scene do for that direction.
- With a fixed camera the scene does not move: leave scene_motion out. A moving or following camera shows the scene sliding opposite to its travel.
- Scenery that comes into view is an inanimate part of the same place: a structure, piece of furniture, plant, light, sign or set piece. Never introduce a person, model, mannequin, crowd or animal.
- terminal_pose is the steady state at the end (position in the frame is free, no centering words), in one sentence, with no further movement.
"""


_CAMERA_COMMAND = re.compile(
    r"(?:zoom (?:in|out)|pan (?:left|right)|close[- ]up shot|camera (?:pulls|moves|pans|zooms|tracks|follows|stays fixed))",
    re.I,
)


def is_camera_command(text: str) -> bool:
    return bool(_CAMERA_COMMAND.search(command_text(text)))


def system_prompt(*, reveal_object: bool = True) -> str:
    sections = _load_prompt_sections("motion_rules.toml")
    camera = sections["camera_motion"].strip()
    if not reveal_object:
        camera = camera.split("\n\nFor every moving shot, also choose")[0].strip()
    timing = sections["action_timing"].strip()
    timing = timing.split("\n\nChoose one resting_eyes")[0].replace(
        ',"resting_eyes":"natural|constrained|unobservable|inapplicable"', ""
    )
    return "\n\n".join(
        (
            _HEADER.strip(),
            sections["shot_tracks"].strip(),
            camera,
            sections["ordered_timeline"].strip(),
            timing,
            sections["entity_references"].strip(),
            _TASK_RULES.strip(),
        )
    )


_FRAME_CENTERING = re.compile(
    r"\b(?:keep(?:s|ing)?|stay(?:s|ing)?|hold(?:s|ing)?|maintain(?:s|ing)?|remain(?:s|ing)?|"
    r"bring(?:s|ing)?|return(?:s|ing)?|lock(?:s|ing)?)\b[^.!?;]{0,55}"
    r"\b(?:cent(?:ered|red)|(?:the )?cent(?:er|re) of (?:the )?(?:frame|shot|view|screen)|"
    r"(?:its|her|his|their) central position)\b|\bre[- ]?cent(?:er|re)(?:s|ed|ing)?\b"
    r"|\b(?:leav(?:e|es|ing)|end(?:s|ing)?(?: up)?)\b[^.!?;]{0,55}\b(?:cent(?:ered|red))"
    r"\s+(?:in|within) (?:the |a )?(?:(?:[\w-]+\s+){0,3})(?:frame|shot|view|composition|framing)\b",
    re.I,
)
_PAN_TERM = re.compile(r"\bpan(?:s|ned|ning)?\b", re.I)
_PAN_PROSE = re.compile(
    r"\b(?:camera|lens|viewpoint|shot)\b[^.!?;,]{0,36}\bpan(?:s|ned|ning)?\b"
    r"|\b(?:left(?:ward)?|right(?:ward)?|horizontal)\s+pan(?:ning)?\b",
    re.I,
)
_PHYSICAL_TRAVEL = re.compile(
    r"\b(?:truck(?:s|ing)?|doll(?:y|ies|ying)|translat(?:e|es|ing|ion))\b"
    r"|\b(?:travels?|moves?|glides?|slides?)\b[^.!?;,]{0,24}"
    r"\b(?:sideways|laterally|horizontally|alongside|parallel|left(?:ward)?|right(?:ward)?)\b",
    re.I,
)
_CAMERA_TILT = re.compile(
    r"\b(?:camer(?:a|awork)|lens)\b[^.!?;,]{0,40}\b(?:tilt|pitch)(?:s|ing)?"
    r"|\b(?:upward|downward) (?:camera |lens )?(?:tilt|pitch)\b",
    re.I,
)
_CAMERA_SENTENCE = re.compile(
    r"(?:^|[.!?]\s+)The (?:camera|viewpoint) "
    r"(?:(?:then|smoothly|slowly|steadily|gradually) )?"
    r"(?:pans|tilts|trucks|tracks|dollies|zooms|rises|lifts|moves|holds|stays|remains|stops|performs)\b",
    re.I,
)
_FOLLOW = re.compile(
    r"\b(?:camera|shot)\b[^.!?;,]{0,28}\b(?:follow(?:s|ing)?|track(?:s|ing)?)\b|\bfollow(?:s|ing)?\b",
    re.I,
)
_LATERAL = re.compile(
    r"\b(?:truck(?:s|ing)?\s+(?:left|right)|camera\b[^.!?;,]{0,30}(?:truck(?:s|ing)?|translat))",
    re.I,
)
_EXPLICIT_PAN = re.compile(
    r"\b(?:pan(?:s|ning)?\s+(?:to\s+the\s+)?(?:screen[- ])?(?:left|right)|horizontal pan)\b",
    re.I,
)
_EXPLICIT_TILT = re.compile(r"\b(?:tilt|pitch)\b", re.I)
_HIGH = re.compile(
    r"high[- ]angle|from\s+(?:above|overhead)|overhead",
    re.I,
)
_HOLD = re.compile(
    r"\b(?:keep|hold)\s+the\s+camera\s+(?:still|fixed|steady)\b|camera\s+(?:stays|remains)\s+(?:still|fixed)",
    re.I,
)
_TRANSLATION_CORRECTION = (
    "Physically translate the camera alongside the subject. For a horizontal follow, write that the "
    "camera trucks in the direction of travel and stops at the reached viewpoint. Avoid pan, panning "
    "and fixed-axis rotation in all shot prose."
)


_FIXED_CAMERA = re.compile(
    r"\b(?:remains?|stays?|holds?|is)\b[^.]{0,30}\b(?:fixed|still|static|stationary)\b", re.I
)
_WALK = re.compile(
    r"\b(?:walks?|steps?|strolls?|approach(?:es)?|back(?:s)? away)\b",
    re.I,
)
_INTRODUCED_PERSON = re.compile(
    r"\b(?:people|persons?|pedestrians?|passers?(?:-by)?|crowds?|audiences?|mannequins?|bystanders?|strangers?|wom[ae]n|men|man|girls?|boys?|child(?:ren)?|models?)\b",
    re.I,
)


class MotionPlanError(ValueError):
    """The planner's reply failed a check; the message is the correction sent back."""


def check_video(video: Mapping[str, object], command: str, duration: float) -> None:
    for key in ("shot_overview", "dynamic_description"):
        if not isinstance(video.get(key), str) or not str(video[key]).strip():
            raise MotionPlanError(f"video.{key} must be a nonempty string")
    during = video.get("during")
    camera = during.get("camera") if isinstance(during, Mapping) else None
    if not isinstance(camera, str) or not camera.strip():
        raise MotionPlanError(
            "video.during.camera must describe the camera, also for a fixed camera"
        )
    timing = video.get("timing")
    if not isinstance(timing, Mapping):
        raise MotionPlanError("video.timing must give motion_seconds and terminal_pose")
    try:
        motion = float(timing["motion_seconds"])
    except (KeyError, TypeError, ValueError):
        raise MotionPlanError("timing.motion_seconds must be a number") from None
    pose = timing.get("terminal_pose")
    if not isinstance(pose, str) or not pose.strip():
        raise MotionPlanError("timing.terminal_pose must be one steady end-state sentence")
    if not 0 < motion < duration or not (motion * 2).is_integer():
        raise MotionPlanError(
            f"Choose motion_seconds on a half-second boundary, strictly between 0 and {duration:g}, leaving the remaining time for the terminal pose"
        )
    if re.search(r"[\r\n]|\b(?:then|next|once again|returns? to)\b", pose, re.I):
        raise MotionPlanError(
            "terminal_pose must be one steady, visible end-state declaration, without another movement"
        )
    if "<Subject1>" not in video["shot_overview"]:
        raise MotionPlanError("Bind <Subject1> and <Scene1> in the shot_overview")
    if "<Subject1>" not in video["dynamic_description"]:
        raise MotionPlanError("Bind <Subject1> in dynamic_description")
    scene = video.get("scene_motion")
    if scene is not None and not isinstance(scene, str):
        raise MotionPlanError("scene_motion must be a string")
    if _CAMERA_SENTENCE.search(str(video["dynamic_description"])):
        raise MotionPlanError(
            "Keep standalone camera sentences in the camera field; use dynamic_description for the subject's action."
        )
    explicit_pan = _EXPLICIT_PAN.search(command)
    lateral = _LATERAL.search(command) and not explicit_pan
    follow = _FOLLOW.search(command)
    vertical = (_HIGH.search(command) or follow) and not _EXPLICIT_TILT.search(command)
    translating = (lateral or follow) and not explicit_pan
    prose = (camera, video["shot_overview"], video["dynamic_description"], scene, pose)
    if translating and (
        _PAN_TERM.search(camera) or (lateral and not _PHYSICAL_TRAVEL.search(camera))
    ):
        raise MotionPlanError(_TRANSLATION_CORRECTION)
    for text in prose:
        if not isinstance(text, str):
            continue
        if _FRAME_CENTERING.search(text):
            raise MotionPlanError(
                "The camera moves. Remove screen-centering language from all video prose and the terminal pose. Describe the camera path and what becomes visible."
            )
        if translating and _PAN_PROSE.search(text):
            raise MotionPlanError(_TRANSLATION_CORRECTION)
        if vertical and _HIGH.search(command) and _CAMERA_TILT.search(text):
            raise MotionPlanError(
                "Translate the whole camera along the requested path. For a raised follow, describe the camera body rising above the subject and following from there, looking down, and holding the reached view."
            )
    if isinstance(scene, str) and _INTRODUCED_PERSON.search(scene):
        raise MotionPlanError(
            "Scenery that comes into view is an inanimate part of the same place. "
            "Do not introduce a person, model, mannequin, crowd or animal."
        )
    if _WALK.search(command) and not _HOLD.search(command) and _FIXED_CAMERA.search(camera):
        raise MotionPlanError(
            "The user did not ask for a fixed camera. A walk is followed: the camera travels with <Subject1> along the path, and the scene slides opposite to that travel. Write the camera path and the scene_motion accordingly."
        )
    if _HOLD.search(command) and re.search(
        r"\b(?:trucks?|tracks?|follows?|travels?|glides?|dollies|pedestals?)\b", camera, re.I
    ):
        raise MotionPlanError(
            "The user asked for a fixed camera: describe a camera that stays on its fixed position while the subject crosses or approaches within the shot."
        )


@dataclass(frozen=True)
class MotionPlan:
    summary: str
    camera: str
    subject: str
    scene: str
    terminal_pose: str
    motion_seconds: float
    duration: float
    after_camera: str = ""

    def as_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> MotionPlan:
        return cls(**json.loads(raw))


PLAN_OP_PREFIX = "plan:"


def encode_op(plan: MotionPlan) -> str:
    return PLAN_OP_PREFIX + plan.as_json()


def decode_op(value: object) -> MotionPlan | None:
    text = str(value or "")
    if not text.startswith(PLAN_OP_PREFIX):
        return None
    try:
        return MotionPlan.from_json(text[len(PLAN_OP_PREFIX) :])
    except (ValueError, TypeError):
        return None


def _sentence(text: str) -> str:
    text = " ".join(str(text or "").split())
    return text if not text or text.endswith((".", "!", "?")) else text + "."


def timeline(plan: MotionPlan) -> tuple[str, str]:
    motion = " ".join(
        x for x in (_sentence(plan.camera), _sentence(plan.subject), _sentence(plan.scene)) if x
    )
    if motion[:1].isupper() and not motion.startswith("<"):
        motion = motion[0].lower() + motion[1:]
    if motion and "<Subject1>" in motion and "<Scene1>" not in motion:
        motion = f"in <Scene1>: {motion}"
    hold = f"{_sentence(plan.terminal_pose)} The camera holds the resulting view."
    return (
        f"At 0.0-{plan.motion_seconds:.1f} seconds, {motion}",
        f"At {plan.motion_seconds:.1f}-{plan.duration:.1f} seconds, {hold[0].lower() + hold[1:] if hold[:1].isupper() and not hold.startswith('<') else hold}",
    )


def _json_object(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", str(text or "").strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise MotionPlanError("Return one JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise MotionPlanError(f"The reply is not valid JSON: {exc}") from None
    return data if isinstance(data, dict) else {}


def plan_motion(
    chat: Callable[..., tuple[str, dict, str | None]],
    command: str,
    *,
    framing: str,
    scene: str,
    opening_state: str,
    duration: float,
    reveal_object: bool = True,
    explicit_seconds: float | None = None,
) -> MotionPlan | None:
    """The validated plan, or ``None`` when the model cannot produce one (the caller keeps its text)."""

    payload = {
        "user_command": command,
        "duration_seconds": duration,
        "framing": framing,
        "editable_fields": {"camera": "The camera paragraph may be rewritten for this segment."},
        "scene_for_camera": scene,
        "opening_state": opening_state,
    }
    if explicit_seconds:
        payload["requested_motion_seconds"] = explicit_seconds
    messages = [
        {"role": "system", "content": system_prompt(reveal_object=reveal_object)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        content, _usage, _rid = chat(messages, max_tokens=1800)
    except Exception:  # noqa: BLE001 - a failed planner leaves the deterministic text
        return None
    try:
        reply = _json_object(content)
        video = reply.get("video", reply)
        handoff = reply.get("handoff") if isinstance(reply.get("handoff"), dict) else {}
        after = (
            (handoff.get("after") or {}).get("camera")
            if isinstance(handoff.get("after"), dict)
            else None
        )
        if not isinstance(video, dict):
            raise MotionPlanError("video must be an object")
        check_video(video, command, duration)
        timing = video["timing"]
        scene_motion = str(video.get("scene_motion") or "").strip()
        if _HOLD.search(command) or _FIXED_CAMERA.search(str(video["during"]["camera"])):
            scene_motion = ""
        return MotionPlan(
            summary=_sentence(video["shot_overview"]),
            camera=str(video["during"]["camera"]).strip(),
            subject=str(video["dynamic_description"]).strip(),
            scene=scene_motion,
            terminal_pose=str(timing["terminal_pose"]).strip(),
            motion_seconds=float(timing["motion_seconds"]),
            duration=float(duration),
            after_camera=(
                " ".join(str(after).split())
                if isinstance(after, str)
                and after.strip()
                and not _FRAME_CENTERING.search(after)
                else DEFAULT_AFTER_CAMERA
            ),
        )
    except MotionPlanError:
        return None


__all__ = [
    "DEFAULT_CAMERA_SECONDS",
    "DEFAULT_MOVE_SECONDS",
    "MOTION_PLAN_KEY",
    "PLAN_OP_PREFIX",
    "MotionPlan",
    "MotionPlanError",
    "check_video",
    "decode_op",
    "encode_op",
    "is_camera_command",
    "plan_motion",
    "system_prompt",
    "timeline",
]
