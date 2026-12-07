from __future__ import annotations

import logging
import math
import mimetypes
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any, Literal

from director.qwen_omni import DEFAULT_MODEL as DEFAULT_QWEN_MODEL
from director.qwen_omni import QwenOmniClient, QwenOmniConfig
from director.qwen_omni.prompts import compose_omni_prompt_bundle
from director.recap import (
    DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS,
    DEFAULT_FAREWELL_INSTRUCTION,
    DEFAULT_FAREWELL_USER_TEXT,
    REFERENCE_DEPARTURE_TIMEOUT_SECONDS,
    AppearancePersistencePolicy,
    BaselineInputResolution,
    FacialExpressionState,
    HttpChatClient,
    MotionPermissions,
    R2VCaptionProfile,
    R2VReference,
    R2VReferenceCandidate,
    R2VReferenceQueueState,
    R2VRoutedReference,
    RecapEngine,
    ViduPromptFormat,
    analyze_r2v_reference,
    normalize_baseline_input,
    parse_r2v_caption_profile,
    parse_vidu_prompt_format,
    render_behavior_prompt_block,
    resolve_session_farewell_policy,
    route_r2v_reference,
    validate_caption_window_seconds,
)
from director.recap.clients.omni_providers import provider_capabilities
from director.recap.caption.reference_caption import DEFAULT_R2V_CAPTION_PROFILE
from director.recap.prompts.personas import (
    build_persona_context,
    load_persona_profile,
)
from director.recap.reference.references import (
    DEFAULT_R2V_MAIN_CACHE_POLICY,
    R2VMainCachePolicy,
    validate_r2v_main_cache_policy,
)
from director.recap.runtime import RecapRuntime, live_session_runtime_config

from .api_contract import (
    SessionControl,
    behavior_prompt_specs,
    decode_inline_image,
    r2v_candidate_from_spec,
    session_control_from_handshake,
)
from .body_state_observer import BodyStateObserverConfig
from .external_services import (
    resolve_vidu_url,
    resolve_model_endpoint,
    resolve_vidu_endpoint,
)
from .model_clients import (
    DEFAULT_RECAP_MODEL,
    PLACEMENT,
    TURN_ROUTER,
    auxiliary_chat_client,
    recap_chat_client,
    resolve_baseline_model,
    vision_chat_client,
)
from .recap_configuration import (
    resolve_recap_caption_window_seconds,
    resolve_recap_stage_timeouts,
    resolve_service_system_prompts,
)
from .recap_scheduler import RecapSchedulingEngine
from .vidu_client import DEFAULT_REFERENCE_ACK_TIMEOUT_S, ViduReferenceImage

DEFAULT_VIDU_URL = "ws://127.0.0.1:10802/control"
DEFAULT_BROWSER_MESSAGE_MAX_BYTES = 8 * 1024 * 1024
logger = logging.getLogger(__name__)

class InvalidViduUrlError(ValueError):
    close_code = 1008

    def __init__(self, url: str, reason: str | None = None) -> None:
        detail = reason or "URL must use an allowed WebSocket endpoint"
        super().__init__(f"Vidu server URL is not allowed: {url}; {detail}")


DEFAULT_REFERENCE_DEPARTURE_TIMEOUT_S = REFERENCE_DEPARTURE_TIMEOUT_SECONDS


def _is_positive_seconds(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class SessionSettings:
    persona_profile_id: str = "default"
    persona_subject_source: str = "package-default"
    persona_subject_rejected_reason: str | None = None
    persona_context: str = ""
    motion_permissions: MotionPermissions = field(default_factory=MotionPermissions)
    initial_expression_state: FacialExpressionState = field(default_factory=FacialExpressionState)
    omni_behavior_prompt: str = ""
    omni_default_actions: str = ""
    omni_system_override: str = ""
    omni_policy_override: str = ""
    language: str = "auto"
    vidu_enabled: bool = False
    vidu_is_external: bool = False
    vidu_url: str = DEFAULT_VIDU_URL
    vidu_headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    vidu_reference_image: ViduReferenceImage | None = None
    vidu_close_timeout_s: float = 15.0
    vidu_connect_timeout_s: float = 15.0
    vidu_input_mode: Literal["live", "burst"] = "live"
    vidu_operation_timeout_s: float | None | Literal["inherit"] = "inherit"
    vidu_reference_ack_timeout_s: float | Literal["inherit"] = "inherit"
    browser_message_max_bytes: int = DEFAULT_BROWSER_MESSAGE_MAX_BYTES
    vidu_prompt_format: ViduPromptFormat = "markdown"
    r2v_caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE
    vidu_reference_controls: str = "none"
    fusion_enabled: bool = False
    fusion_endpoint: str = ""
    fusion_model: str = ""
    fusion_timeout_s: float = 60.0
    recap_image_enabled: bool = False
    farewell_enabled: bool = True
    farewell_user_text: str = DEFAULT_FAREWELL_USER_TEXT
    farewell_instruction: str = DEFAULT_FAREWELL_INSTRUCTION
    farewell_close_delay_s: float = DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS
    omni_provider: str = "qwen"
    omni_model: str = DEFAULT_QWEN_MODEL
    recap_model: str = DEFAULT_RECAP_MODEL
    baseline_provider: str = "gemini"
    baseline_model: str = "gemini-3.5-flash"
    reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY
    caption_window_seconds: float = 5.0

    def __post_init__(self) -> None:
        validate_r2v_main_cache_policy(self.reference_main_cache_policy)
        validate_caption_window_seconds(self.caption_window_seconds)
        if self.vidu_input_mode not in ("live", "burst"):
            raise ValueError("vidu_input_mode must be 'live' or 'burst'")
        _validate_vidu_operation_timeout(
            self.effective_vidu_operation_timeout_s, "vidu_operation_timeout_s"
        )
        if self.vidu_reference_ack_timeout_s != "inherit" and not _is_positive_seconds(
            self.vidu_reference_ack_timeout_s
        ):
            raise ValueError("vidu_reference_ack_timeout_s must be a finite positive number")
        if (
            isinstance(self.browser_message_max_bytes, bool)
            or not isinstance(self.browser_message_max_bytes, int)
            or self.browser_message_max_bytes <= 0
        ):
            raise ValueError("browser_message_max_bytes must be a positive integer")

    @property
    def effective_vidu_operation_timeout_s(self) -> float | None:
        if self.vidu_operation_timeout_s == "inherit":
            return self.vidu_close_timeout_s
        return self.vidu_operation_timeout_s

    @property
    def effective_vidu_reference_ack_timeout_s(self) -> float:
        """The longest wait for one reference boundary ACK; never unlimited."""

        if self.vidu_reference_ack_timeout_s != "inherit":
            return float(self.vidu_reference_ack_timeout_s)
        operation = self.effective_vidu_operation_timeout_s
        return DEFAULT_REFERENCE_ACK_TIMEOUT_S if operation is None else float(operation)


@dataclass(frozen=True)
class SessionCore:
    qwen: QwenOmniClient
    recap: RecapRuntime
    engine: RecapEngine
    scheduler: RecapSchedulingEngine | None = None
    settings: SessionSettings = field(default_factory=SessionSettings)
    r2v_reference_queue_state: R2VReferenceQueueState | None = None
    placement_chat: HttpChatClient | None = None
    placement_system_prompt: str | None = None
    initial_r2v_routed: R2VRoutedReference | None = None
    r2v_reference_analyzer: Callable[[R2VReferenceCandidate], R2VReference] | None = None
    body_state_observer_config: BodyStateObserverConfig | None = None


CoreFactory = Callable[[dict[str, Any]], SessionCore]


def enabled(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).lower() in {"1", "true", "yes", "on"}


def bool_setting(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def configured_vidu_url() -> str:
    return os.environ.get("DIRECTOR_VIDU_REALTIME_URL", DEFAULT_VIDU_URL).strip()


def configured_vidu_input_mode() -> Literal["live", "burst"]:
    mode = os.environ.get("DIRECTOR_VIDU_INPUT_MODE", "live").strip().lower()
    if mode not in ("live", "burst"):
        raise ValueError("DIRECTOR_VIDU_INPUT_MODE must be 'live' or 'burst'")
    return mode


def _validate_vidu_operation_timeout(value: object, name: str) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number or None")


def configured_vidu_operation_timeout_s() -> float | None:
    value = os.environ.get(
        "DIRECTOR_VIDU_OPERATION_TIMEOUT_S", os.environ.get("DIRECTOR_VIDU_CLOSE_TIMEOUT_S", "15")
    ).strip()
    if value.lower() == "none":
        return None
    try:
        timeout = float(value)
    except ValueError as exc:
        raise ValueError(
            "DIRECTOR_VIDU_OPERATION_TIMEOUT_S must be a finite positive number or 'none'"
        ) from exc
    _validate_vidu_operation_timeout(timeout, "DIRECTOR_VIDU_OPERATION_TIMEOUT_S")
    return timeout


def configured_vidu_reference_ack_timeout_s() -> float:
    """`DIRECTOR_VIDU_REFERENCE_ACK_TIMEOUT_S` bounds one reference ACK; it has no 'none'."""

    raw = os.environ.get(
        "DIRECTOR_VIDU_REFERENCE_ACK_TIMEOUT_S", str(DEFAULT_REFERENCE_ACK_TIMEOUT_S)
    ).strip()
    try:
        timeout = float(raw)
    except ValueError:
        timeout = math.nan
    if not _is_positive_seconds(timeout):
        raise ValueError("DIRECTOR_VIDU_REFERENCE_ACK_TIMEOUT_S must be a finite positive number")
    return timeout


def configured_effective_vidu_reference_ack_timeout_s() -> float:
    """The reference ACK bound a Vidu session started now would use."""

    if "DIRECTOR_VIDU_REFERENCE_ACK_TIMEOUT_S" in os.environ:
        return configured_vidu_reference_ack_timeout_s()
    operation = configured_vidu_operation_timeout_s()
    return DEFAULT_REFERENCE_ACK_TIMEOUT_S if operation is None else operation


def configured_browser_message_max_bytes() -> int:
    """The largest browser WebSocket message the page may send, in bytes."""

    raw = os.environ.get(
        "DIRECTOR_BROWSER_MESSAGE_MAX_BYTES", str(DEFAULT_BROWSER_MESSAGE_MAX_BYTES)
    ).strip()
    try:
        limit = int(raw)
    except ValueError:
        limit = 0
    if limit <= 0:
        raise ValueError("DIRECTOR_BROWSER_MESSAGE_MAX_BYTES must be a positive integer")
    return limit


def configured_vidu_prompt_format() -> ViduPromptFormat:
    return parse_vidu_prompt_format(os.environ.get("DIRECTOR_VIDU_PROMPT_FORMAT", "markdown"))


def configured_caption_profile() -> R2VCaptionProfile:
    return parse_r2v_caption_profile(os.environ.get("DIRECTOR_R2V_CAPTION_PROFILE"))


def build_session_settings(
    handshake: Mapping[str, Any],
    *,
    control: SessionControl | None = None,
) -> SessionSettings:
    if control is None:
        control = session_control_from_handshake(dict(handshake))
    external_vidu = (
        resolve_vidu_endpoint(control.services.vidu) if control.services.vidu is not None else None
    )
    vidu_enabled = external_vidu is not None or bool_setting(
        handshake.get("vidu_enabled"),
        default=enabled("DIRECTOR_VIDU_ENABLED"),
    )
    if external_vidu is not None:
        vidu_url = external_vidu.endpoint
        vidu_headers = external_vidu.headers
        vidu_connect_timeout_s = external_vidu.connect_timeout_seconds
        vidu_close_timeout_s = float(os.environ.get("DIRECTOR_VIDU_CLOSE_TIMEOUT_S", "15"))
        vidu_reference_controls = external_vidu.reference_controls
    else:
        vidu_url = str(handshake.get("vidu_realtime_url") or configured_vidu_url()).strip()
        vidu_headers = {}
        vidu_close_timeout_s = (
            float(os.environ.get("DIRECTOR_VIDU_CLOSE_TIMEOUT_S", "15")) if vidu_enabled else 15.0
        )
        vidu_connect_timeout_s = (
            float(
                os.environ.get(
                    "DIRECTOR_VIDU_CONNECT_TIMEOUT_S",
                    str(vidu_close_timeout_s),
                )
            )
            if vidu_enabled
            else 15.0
        )
        if vidu_enabled and "vidu_realtime_url" in handshake:
            try:
                vidu_url = resolve_vidu_url(vidu_url)
            except ValueError as exc:
                raise InvalidViduUrlError(vidu_url, str(exc)) from exc
        elif vidu_enabled and not vidu_url.startswith(("ws://", "wss://")):
            raise InvalidViduUrlError(vidu_url)
        vidu_reference_controls = str(
            handshake.get("vidu_reference_controls")
            or os.environ.get("DIRECTOR_VIDU_REFERENCE_CONTROLS")
            or "none"
        ).strip()
    if vidu_reference_controls not in {"none", "append-pop-batch-v1"}:
        raise ValueError("vidu_reference_controls must be 'none' or 'append-pop-batch-v1'")
    reference_main_cache_policy = validate_r2v_main_cache_policy(
        handshake["reference_main_cache_policy"]
        if "reference_main_cache_policy" in handshake
        else os.environ.get("DIRECTOR_R2V_MAIN_CACHE_POLICY", DEFAULT_R2V_MAIN_CACHE_POLICY)
    )
    reference_image = None
    if vidu_enabled:
        if control.reference_image is not None:
            reference_image = _decode_reference_image(control)
        else:
            ref_image_path = os.environ.get("DIRECTOR_REF_IMAGE_PATH", "").strip()
            if not ref_image_path:
                raise RuntimeError(
                    "enabled Vidu requires control.reference_image or DIRECTOR_REF_IMAGE_PATH"
                )
            reference_image = _load_reference_image(Path(ref_image_path))
    vidu_prompt_format: ViduPromptFormat = (
        parse_vidu_prompt_format(
            handshake.get("vidu_prompt_format") or configured_vidu_prompt_format()
        )
        if vidu_enabled
        else "markdown"
    )
    recap_image_enabled = vidu_enabled and bool_setting(
        handshake.get("recap_image_enabled"),
        default=enabled("DIRECTOR_RECAP_IMAGE_ENABLED"),
    )
    fusion_enabled = vidu_enabled and bool_setting(
        handshake.get("fusion_enabled"),
        default=enabled("DIRECTOR_FUSION_ENABLED"),
    )
    fusion_endpoint = os.environ.get("DIRECTOR_FUSION_ENDPOINT", "").strip()
    fusion_model = os.environ.get("DIRECTOR_FUSION_MODEL", "").strip()
    if fusion_enabled and not (fusion_endpoint and fusion_model):
        raise RuntimeError(
            "enabled first-frame fusion requires DIRECTOR_FUSION_ENDPOINT and DIRECTOR_FUSION_MODEL"
        )
    farewell_enabled = enabled(
        "DIRECTOR_FAREWELL_ENABLED",
        "true",
    )
    farewell_policy = resolve_session_farewell_policy(
        enabled=farewell_enabled,
        user_text=os.environ.get("DIRECTOR_FAREWELL_USER_TEXT"),
        omni_instruction=os.environ.get("DIRECTOR_FAREWELL_INSTRUCTION"),
        close_delay_seconds=os.environ.get("DIRECTOR_FAREWELL_CLOSE_DELAY"),
    )
    persona_profile_id = str(
        control.persona.profile_id
        or handshake.get("persona")
        or os.environ.get("DIRECTOR_DEFAULT_PERSONA_PROFILE", "default")
    )
    load_persona_profile(persona_profile_id)
    omni_provider = control.models.omni_provider
    omni_model = (
        control.models.omni_model or os.environ.get("DIRECTOR_QWEN_MODEL") or DEFAULT_QWEN_MODEL
    )
    recap_model = (
        control.services.recap.model
        if control.services.recap is not None
        else control.models.recap_model
        or os.environ.get(
            "DIRECTOR_RECAP_MODEL",
            DEFAULT_RECAP_MODEL,
        )
    )
    baseline_provider = (
        control.services.baseline.protocol
        if control.services.baseline is not None
        else control.models.baseline_provider
    )
    baseline_model = (
        control.services.baseline.model
        if control.services.baseline is not None
        else resolve_baseline_model(
            baseline_provider,
            model=control.models.baseline_model,
        )
    )
    return SessionSettings(
        persona_profile_id=persona_profile_id,
        motion_permissions=control.motion.to_package_permissions(),
        language=str(handshake.get("language") or os.environ.get("DIRECTOR_ASR_LANGUAGE", "auto")),
        vidu_enabled=vidu_enabled,
        vidu_is_external=external_vidu is not None,
        vidu_url=vidu_url,
        vidu_headers=vidu_headers,
        vidu_reference_image=reference_image,
        vidu_close_timeout_s=vidu_close_timeout_s,
        vidu_connect_timeout_s=vidu_connect_timeout_s,
        vidu_input_mode=configured_vidu_input_mode() if vidu_enabled else "live",
        vidu_operation_timeout_s=(
            configured_vidu_operation_timeout_s()
            if vidu_enabled and "DIRECTOR_VIDU_OPERATION_TIMEOUT_S" in os.environ
            else "inherit"
        ),
        vidu_reference_ack_timeout_s=(
            configured_vidu_reference_ack_timeout_s()
            if vidu_enabled and "DIRECTOR_VIDU_REFERENCE_ACK_TIMEOUT_S" in os.environ
            else "inherit"
        ),
        browser_message_max_bytes=configured_browser_message_max_bytes(),
        vidu_prompt_format=vidu_prompt_format,
        r2v_caption_profile=configured_caption_profile(),
        caption_window_seconds=resolve_recap_caption_window_seconds(os.environ),
        vidu_reference_controls=vidu_reference_controls,
        reference_main_cache_policy=reference_main_cache_policy,
        fusion_enabled=fusion_enabled,
        fusion_endpoint=fusion_endpoint,
        fusion_model=fusion_model,
        fusion_timeout_s=float(os.environ.get("DIRECTOR_FUSION_TIMEOUT_S", "60")),
        recap_image_enabled=recap_image_enabled,
        farewell_enabled=farewell_policy.enabled,
        farewell_user_text=farewell_policy.user_text,
        farewell_instruction=farewell_policy.omni_instruction,
        farewell_close_delay_s=farewell_policy.close_delay_seconds,
        omni_provider=omni_provider,
        omni_model=omni_model,
        recap_model=recap_model,
        baseline_provider=baseline_provider,
        baseline_model=baseline_model,
    )


def _load_reference_image(path: Path) -> ViduReferenceImage:
    content_type, _ = mimetypes.guess_type(path.name)
    if content_type is None or not content_type.startswith("image/"):
        raise ValueError(f"DIRECTOR_REF_IMAGE_PATH must identify an image file: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"failed to read DIRECTOR_REF_IMAGE_PATH: {path}") from exc
    return ViduReferenceImage(content_type=content_type, data=data)


def _decode_reference_image(control: SessionControl) -> ViduReferenceImage:
    image = control.reference_image
    if image is None:
        raise RuntimeError("control.reference_image is required")
    data = decode_inline_image(image)
    return ViduReferenceImage(content_type=image.content_type, data=data)


def _baseline_from_optional_file(env_name: str) -> str | None:
    value = os.environ.get(env_name, "").strip()
    return Path(value).read_text(encoding="utf-8") if value else None


def configured_visual_baseline() -> BaselineInputResolution:
    """Resolve the server baseline shared by live construction and its workbench."""
    return normalize_baseline_input(
        visual_baseline=_baseline_from_optional_file("DIRECTOR_VISUAL_BASELINE_PATH"),
    )


def configured_qwen_response_context_mode() -> Literal[
    "response-instructions", "conversation-item"
]:
    mode = os.environ.get("DIRECTOR_QWEN_RESPONSE_CONTEXT_MODE", "response-instructions").strip()
    if mode == "response-instructions":
        return "response-instructions"
    if mode == "conversation-item":
        return "conversation-item"
    raise ValueError(
        "DIRECTOR_QWEN_RESPONSE_CONTEXT_MODE must be 'response-instructions' or 'conversation-item'"
    )


def build_session(
    handshake: dict[str, Any] | None = None,
    *,
    describe_first_frame: bool = False,
) -> SessionCore:
    handshake = handshake or {}
    control = session_control_from_handshake(handshake)
    stage_timeouts = resolve_recap_stage_timeouts(os.environ)
    settings = build_session_settings(handshake, control=control)
    if (
        settings.vidu_enabled
        and control.r2v_reference is not None
        and settings.vidu_reference_controls != "append-pop-batch-v1"
    ):
        raise RuntimeError(
            "Full-session R2V requires a Vidu endpoint that declares "
            "vidu_reference_controls='append-pop-batch-v1'."
        )
    initial_r2v_candidate = (
        None
        if control.r2v_reference is None
        else r2v_candidate_from_spec(control.r2v_reference)
    )
    if initial_r2v_candidate is not None and not settings.vidu_enabled:
        raise RuntimeError("initial R2V reference is unsupported without a Vidu inference boundary")
    qwen_api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not qwen_api_key:
        raise RuntimeError("missing required environment variable: DASHSCOPE_API_KEY")
    external_recap = (
        resolve_model_endpoint(control.services.recap)
        if control.services.recap is not None
        else None
    )
    has_control_baseline = control.visual_baseline is not None
    first_frame = settings.vidu_reference_image
    if describe_first_frame and first_frame is None:
        if control.reference_image is not None:
            first_frame = _decode_reference_image(control)
        elif path := os.environ.get("DIRECTOR_REF_IMAGE_PATH", "").strip():
            first_frame = _load_reference_image(Path(path))
    if describe_first_frame and first_frame is not None:
        from .generation_api import generate_image_baseline

        try:
            generated = generate_image_baseline(
                first_frame.data, first_frame.content_type, config=control,
            )
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("First-frame caption generation failed (%s)", type(exc).__name__)
            raise RuntimeError("Could not generate a caption for the first frame. Retry Apply.") from exc
        baseline_resolution = normalize_baseline_input(visual_baseline=generated["visual_baseline"])
    elif has_control_baseline:
        baseline_resolution = normalize_baseline_input(
            visual_baseline=control.visual_baseline,
        )
    else:
        baseline_resolution = configured_visual_baseline()
    visual_baseline = dict(baseline_resolution.visual_baseline)
    chat = recap_chat_client(
        external=external_recap,
        model=None if external_recap is not None else control.models.recap_model,
        timeout=stage_timeouts.max_seconds,
    )
    managed_recap = (
        chat
        if external_recap is None
        else recap_chat_client(model=control.models.recap_model, timeout=stage_timeouts.max_seconds)
    )
    r2v_vlm_chat = vision_chat_client(lenders=(managed_recap,))
    placement_chat = (
        auxiliary_chat_client(
            PLACEMENT, follow=managed_recap, timeout=4.0, lenders=(r2v_vlm_chat,)
        )
        if os.environ.get("DIRECTOR_PLACEMENT_RESOLVER", "1").strip() not in ("0", "false", "off")
        else None
    )

    def analyze_reference(candidate: R2VReferenceCandidate) -> R2VReference:
        return analyze_r2v_reference(
            candidate,
            r2v_vlm_chat,
            system_prompt=control.prompts.r2v_reference_analysis_system,
        )

    initial_r2v_routed = None
    if initial_r2v_candidate is not None:
        analyzed_reference = analyze_reference(initial_r2v_candidate)
        initial_r2v_routed = route_r2v_reference(
            analyzed_reference,
            intent_text=initial_r2v_candidate.user_description,
        )
    appearance_policy = AppearancePersistencePolicy(
        persist_accessories=control.appearance_persistence.action_accessory_keep,
        persist_garments=control.appearance_persistence.garment_changes_keep,
        persist_postures=control.appearance_persistence.action_posture_keep,
        transient_hold_seconds=control.appearance_persistence.transient_hold_seconds,
    )
    r2v_reference_queue_state = R2VReferenceQueueState(
        visual_baseline,
        max_size=control.reference_queue.max_active_references,
        max_held_objects=control.reference_queue.max_held_objects,
        appearance_policy=appearance_policy,
        adaptive_hand_placement=control.reference_queue.adaptive_hand_placement,
        reference_main_cache_policy=settings.reference_main_cache_policy,
    )
    profile = load_persona_profile(
        settings.persona_profile_id,
        camera_vision=provider_capabilities(settings.omni_provider).camera_frames_reach_model,
    )
    persona = control.persona
    router_enabled = os.environ.get("DIRECTOR_TURN_ROUTER", "1").strip().lower() not in {
        "0",
        "false",
        "off",
    }
    turn_router = auxiliary_chat_client(TURN_ROUTER, follow=chat, timeout=6.0) if router_enabled else None
    system_prompts = resolve_service_system_prompts(control, persona_profile=profile)
    settings = dataclass_replace(
        settings,
        persona_subject_source=system_prompts.persona_subject_source,
        persona_subject_rejected_reason=system_prompts.persona_subject_rejected_reason,
    )
    if system_prompts.persona_subject_rejected_reason is not None:
        logger.warning(
            "Rejected injected Recap persona habits; source=%s reason=%s",
            system_prompts.persona_subject_source,
            system_prompts.persona_subject_rejected_reason,
        )
    profile = dataclass_replace(
        profile,
        instructions=persona.omni_instructions or profile.instructions,
    )
    engine = RecapEngine(
        chat_client=chat,
        baseline=visual_baseline,
        **system_prompts.recap_engine_kwargs,
        r2v_queue_provider=r2v_reference_queue_state.snapshot,
        subject_timeout_seconds=stage_timeouts.subject,
        shot_planning_timeout_seconds=stage_timeouts.subject,
        item_timeout_seconds=stage_timeouts.item,
        performance_timeout_seconds=stage_timeouts.performance,
        emotion_timeout_seconds=stage_timeouts.emotion,
        appearance_policy=appearance_policy,
        motion_permissions=settings.motion_permissions,
        caption_profile=settings.r2v_caption_profile,
        item_interaction=enabled("DIRECTOR_RECAP_ITEM_INTERACTION"),
        action_split_mode=os.environ.get("DIRECTOR_RECAP_ACTION_SPLIT_MODE", "off").strip() or "off",
        action_split_timeout_seconds=float(
            os.environ.get("DIRECTOR_RECAP_ACTION_SPLIT_TIMEOUT_S", "3")
        ),
        described_item_timeout_seconds=float(
            os.environ.get("DIRECTOR_RECAP_DESCRIBED_ITEM_TIMEOUT_S", "3")
        ),
        turn_router=turn_router,
        turn_route_timeout_seconds=turn_router.timeout if turn_router is not None else 6.0,
    )
    recap = RecapRuntime(
        engine=engine,
        visual_baseline=visual_baseline,
        resolved_baseline_state=r2v_reference_queue_state,
        config=live_session_runtime_config(
            idle_seconds=float(os.environ.get("DIRECTOR_IDLE_SECONDS", "10")),
        ),
    )
    persona_context = build_persona_context(visual_baseline, engine.baseline_clean)
    extra_instructions = os.environ.get("DIRECTOR_QWEN_INSTRUCTIONS", "").strip()
    if extra_instructions:
        persona_context = "\n\n".join((persona_context, extra_instructions))
    omni_behavior_prompt = render_behavior_prompt_block(
        behavior_prompt_specs(control.behaviors),
        target="omni",
    )
    omni_bundle = compose_omni_prompt_bundle(
        persona_instructions=profile.instructions,
        persona_context=persona_context,
        behavior_prompt=omni_behavior_prompt,
        default_actions=control.prompts.omni_default_actions or "",
        system_override=control.prompts.omni_system or "",
        policy_override=control.prompts.omni_policy or "",
    )
    instructions = omni_bundle["instructions"]
    policy_text = omni_bundle["policy_text"]
    voice = str(
        handshake.get("voice") or os.environ.get("DIRECTOR_QWEN_VOICE") or profile.default_voice
    )
    qwen = QwenOmniClient(
        QwenOmniConfig(
            api_key=qwen_api_key,
            model=settings.omni_model,
            region=os.environ.get("DIRECTOR_QWEN_REGION", "cn"),  # type: ignore[arg-type]
            endpoint=os.environ.get("DIRECTOR_QWEN_ENDPOINT", "").strip(),
            voice=voice,
            asr_language=os.environ.get("DIRECTOR_QWEN_ASR_LANGUAGE", "").strip() or settings.language,
            asr_model=os.environ.get("DIRECTOR_QWEN_ASR_MODEL", "").strip()
            or "qwen3-asr-flash-realtime",
            response_language=settings.language,
            instructions=instructions,
            policy_text=policy_text,
            vad_silence_ms=int(os.environ.get("DIRECTOR_QWEN_VAD_SILENCE_MS", "800")),
            vad_type=os.environ.get("DIRECTOR_QWEN_VAD_TYPE", "").strip() or "auto",  # type: ignore[arg-type]
            disable_data_inspection=enabled(
                "DIRECTOR_QWEN_DISABLE_DATA_INSPECTION",
                "true",
            ),
            response_context_mode=configured_qwen_response_context_mode(),
        )
    )
    return SessionCore(
        qwen=qwen,
        recap=recap,
        engine=engine,
        scheduler=RecapSchedulingEngine(
            runtime=recap,
            prompt_engine=engine,
        ),
        settings=dataclass_replace(
            settings,
            persona_context=persona_context,
            omni_behavior_prompt=omni_behavior_prompt,
            omni_default_actions=control.prompts.omni_default_actions or "",
            omni_system_override=control.prompts.omni_system or "",
            omni_policy_override=control.prompts.omni_policy or "",
        ),
        r2v_reference_queue_state=r2v_reference_queue_state,
        placement_chat=placement_chat,
        placement_system_prompt=control.prompts.r2v_placement_system,
        initial_r2v_routed=initial_r2v_routed,
        r2v_reference_analyzer=analyze_reference,
        body_state_observer_config=(
            BodyStateObserverConfig.from_env(os.environ) if settings.vidu_enabled else None
        ),
    )
