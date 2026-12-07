"""Stateless Recap and initialization-baseline API implementations."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from io import BytesIO
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from PIL import Image
from director.recap import (
    BASELINE_GENERATION_MAX_TOKENS,
    AppearancePersistencePolicy,
    BaselineGenerationSection,
    R2VReference,
    R2VReferenceCandidate,
    R2VRoutedReference,
    RecapConversationTurn,
    RecapEngine,
    RejectRedirectHandler,
    ResolvedSystemPrompts,
    build_r2v_generation_metadata,
    encode_data_url,
    format_recap_user_input,
    gemini_baseline_request_payload,
    generate_visual_baseline,
    normalize_baseline_input,
    parse_baseline_response,
    parse_r2v_caption_profile,
    recap_baseline_messages,
    resolve_system_prompts,
    route_r2v_candidate,
    validate_reference_aspect,
)
from director.recap.reference.queue import public_r2v_motion_prompt

from .api_contract import (
    RecapGenerateRequest,
    RecapPromptGenerateRequest,
    SessionControl,
    decode_inline_image,
    r2v_candidate_from_spec,
)
from .external_services import ResolvedModelEndpoint, resolve_model_endpoint
from .model_clients import (
    recap_chat_client,
    resolve_baseline_model,
    vision_chat_client,
)
from .recap_configuration import (
    resolve_recap_caption_window_seconds,
    resolve_recap_stage_timeouts,
    resolve_service_system_prompts,
)


def _r2v_reference_candidate_from_control(
    control: SessionControl,
) -> R2VReferenceCandidate | None:
    spec = control.r2v_reference
    if spec is None:
        return None
    return r2v_candidate_from_spec(
        spec,
        analysis_system_prompt=control.prompts.r2v_reference_analysis_system,
    )


def _r2v_routed_from_request(
    request: RecapGenerateRequest,
    chat_client=None,
) -> R2VRoutedReference | None:
    candidate = _r2v_reference_candidate_from_control(request.config)
    if candidate is None:
        return None
    if chat_client is None:
        raise RuntimeError("R2V reference image requires a configured VLM")
    return route_r2v_candidate(
        candidate,
        chat_client,
        intent_text=request.user_text,
    )


def _r2v_aspect_warning(
    control: SessionControl,
    reference: R2VReference | None,
) -> str | None:
    if reference is None or control.reference_image is None or reference.image is None:
        return None
    identity_image = decode_inline_image(control.reference_image)
    try:
        with Image.open(BytesIO(reference.image)) as image:
            reference_size = image.size
        with Image.open(BytesIO(identity_image)) as image:
            target_size = image.size
    except (OSError, ValueError) as exc:
        raise ValueError(f"unable to inspect R2V image dimensions: {exc}") from exc
    return validate_reference_aspect(
        reference,
        reference_size=reference_size,
        target_size=target_size,
    )


def _recap_prompt_metadata(
    resolved: ResolvedSystemPrompts, *, caption_profile: str
) -> dict[str, Any]:
    """Snapshot the stage templates, before dynamic turn/reference messages."""
    prompts = resolved.recap_stage_prompts
    return {
        "caption_profile": caption_profile,
        "caption_window_seconds": resolve_recap_caption_window_seconds(os.environ),
        "scope": "resolved-stage-templates",
        "prompts": prompts,
        "prompt_sha256": {
            name: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for name, value in prompts.items()
        },
    }


def generate_recap_prompt(request: RecapPromptGenerateRequest) -> dict[str, Any]:
    """Resolve the effective four-stage Recap prompts without calling a model."""

    control = request.config
    resolved = resolve_service_system_prompts(control)
    caption_profile = parse_r2v_caption_profile(os.environ.get("DIRECTOR_R2V_CAPTION_PROFILE"))
    r2v_candidate = _r2v_reference_candidate_from_control(control)
    return {
        "persona_profile_id": resolved.persona_profile_id,
        "persona_subject_source": resolved.persona_subject_source,
        "persona_subject_rejected_reason": resolved.persona_subject_rejected_reason,
        **_recap_prompt_metadata(resolved, caption_profile=caption_profile),
        "applied_behaviors": [
            behavior.id for behavior in control.behaviors if behavior.recap_instruction
        ],
        "r2v_reference": (
            {
                "id": r2v_candidate.id,
                "requested_kind_hint": r2v_candidate.requested_kind,
                "user_description_hint": r2v_candidate.user_description,
                "transition": r2v_candidate.transition,
                **(
                    {"garment_change_mode": r2v_candidate.garment_change_mode}
                    if r2v_candidate.garment_change_mode != "instant"
                    else {}
                ),
                "analysis_required": True,
                "stage_contexts": None,
            }
            if r2v_candidate is not None
            else None
        ),
    }


def recap_stage_timeouts() -> dict[str, float]:
    """Use the same server-owned stage budgets as Realtime Session construction."""
    return resolve_recap_stage_timeouts(os.environ).as_dict()


def generate_recap(request: RecapGenerateRequest) -> dict[str, Any]:
    control = request.config
    appearance_policy = AppearancePersistencePolicy(
        persist_accessories=control.appearance_persistence.action_accessory_keep,
        persist_garments=control.appearance_persistence.garment_changes_keep,
        persist_postures=control.appearance_persistence.action_posture_keep,
        transient_hold_seconds=control.appearance_persistence.transient_hold_seconds,
    )
    baseline = normalize_baseline_input(
        visual_baseline=control.visual_baseline,
    ).visual_baseline
    resolved = resolve_service_system_prompts(control)
    external_recap = (
        resolve_model_endpoint(control.services.recap)
        if control.services.recap is not None
        else None
    )
    chat = recap_chat_client(
        external=external_recap,
        model=None if external_recap is not None else control.models.recap_model,
        timeout=float(os.environ.get("DIRECTOR_RECAP_API_TIMEOUT_S", "15")),
    )
    configured_model = chat.model
    http_timeout_seconds = chat.timeout
    r2v_candidate = _r2v_reference_candidate_from_control(control)
    routed_reference = None
    r2v_vlm_model = None
    if r2v_candidate is not None:
        r2v_vlm_chat = vision_chat_client()
        r2v_vlm_model = r2v_vlm_chat.model
        routed_reference = _r2v_routed_from_request(request, r2v_vlm_chat)
    r2v_reference = routed_reference.reference if routed_reference is not None else None
    r2v_aspect_warning = _r2v_aspect_warning(control, r2v_reference)
    stage_timeouts = recap_stage_timeouts()
    caption_profile = parse_r2v_caption_profile(os.environ.get("DIRECTOR_R2V_CAPTION_PROFILE"))
    prompt_metadata = _recap_prompt_metadata(resolved, caption_profile=caption_profile)
    resolved_configuration = {
        "model": configured_model,
        "caption_profile": caption_profile,
        "caption_window_seconds": prompt_metadata["caption_window_seconds"],
        "persona_profile_id": control.persona.profile_id or "default",
        "stage_timeouts_seconds": dict(stage_timeouts),
        "http_timeout_seconds": http_timeout_seconds,
        "appearance_persistence": control.appearance_persistence.model_dump(),
        "baseline_sha256": _digest_json(baseline),
        "reference_image_sha256": None,
    }
    engine = RecapEngine(
        chat_client=chat,
        baseline=baseline,
        subject_timeout_seconds=stage_timeouts["subject"],
        item_timeout_seconds=stage_timeouts["item"],
        performance_timeout_seconds=stage_timeouts["performance"],
        emotion_timeout_seconds=stage_timeouts["emotion"],
        shot_planning_timeout_seconds=stage_timeouts["subject"],
        **resolved.recap_engine_kwargs,
        r2v_reference_provider=((lambda: r2v_reference) if r2v_reference is not None else None),
        appearance_policy=appearance_policy,
        motion_permissions=control.motion.to_package_permissions(),
        caption_profile=caption_profile,
    )
    if control.reference_image is not None:
        frame = decode_inline_image(control.reference_image)
        engine.set_frame_getter(lambda: frame)
        resolved_configuration["reference_image_sha256"] = hashlib.sha256(frame).hexdigest()
    result = engine.generate(_recap_user_input(request))
    result.pop("r2v_source_reference_context", None)
    result["recap_prompt_metadata"] = {
        **prompt_metadata,
        "configured_model": configured_model,
        "stage_timeouts_seconds": stage_timeouts,
        "resolved_configuration": resolved_configuration,
    }
    if result.get("posture_state") is not None:
        result["posture_state"] = result["posture_state"].as_dict()
    if routed_reference is not None:
        result.update(
            build_r2v_generation_metadata(
                routed_reference,
                video_prompt=result["video_prompt"],
                baseline=baseline,
            )
        )
        result["r2v_reference_analysis"]["model"] = r2v_vlm_model
    if r2v_aspect_warning is not None:
        result["r2v_warnings"] = [r2v_aspect_warning]
    result["persona_subject_source"] = resolved.persona_subject_source
    result["persona_subject_rejected_reason"] = resolved.persona_subject_rejected_reason
    result["video_prompt"] = public_r2v_motion_prompt(result["video_prompt"])
    return result


def _recap_user_input(request: RecapGenerateRequest) -> str:
    return format_recap_user_input(
        request.user_text,
        tuple(
            RecapConversationTurn(
                user_text=turn.user_text,
                assistant_text=turn.assistant_text,
            )
            for turn in request.conversation_history
        ),
    )


def generate_image_baseline(
    image: bytes,
    content_type: str,
    *,
    config: SessionControl,
    provider: str | None = None,
    model: str | None = None,
    subject_environment_prompt: str | None = None,
    style_lighting_prompt: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    external_baseline = (
        resolve_model_endpoint(config.services.baseline)
        if config.services.baseline is not None
        else None
    )
    provider = (
        external_baseline.protocol
        if external_baseline is not None
        else provider or config.models.baseline_provider
    )
    model = (
        external_baseline.model
        if external_baseline is not None
        else resolve_baseline_model(provider, model=model or config.models.baseline_model)
    )
    baseline_prompts = resolve_system_prompts(
        config.system_prompt_overrides().merged(
            {
                "baseline_subject_environment": subject_environment_prompt,
                "baseline_style_lighting": style_lighting_prompt,
            }
        ),
    ).prompts
    generated = generate_visual_baseline(
        provider=provider,
        model=model,
        image=image,
        content_type=content_type,
        subject_environment_prompt=baseline_prompts["baseline_subject_environment"],
        style_lighting_prompt=baseline_prompts["baseline_style_lighting"],
        enable_thinking=enable_thinking,
        generate_section=lambda section: _generate_baseline_section(
            section,
            external_service=external_baseline,
        ),
    )
    return generated.as_dict()


def _generate_baseline_section(
    section: BaselineGenerationSection,
    *,
    external_service: ResolvedModelEndpoint | None = None,
) -> dict[str, Any]:
    """Execute one package-planned section against the selected provider."""

    if section.provider == "gemini":
        return _call_gemini(section, external_service=external_service)
    return _call_recap(section, external_service=external_service)


def _call_gemini(
    section: BaselineGenerationSection,
    *,
    external_service: ResolvedModelEndpoint | None = None,
) -> dict[str, Any]:
    """Send one Gemini section with its own schema and thinking configuration."""

    credential = (
        external_service.api_key
        if external_service is not None
        else os.environ.get("GEMINI_API_KEY", "").strip()
    )
    if not credential and external_service is None:
        raise RuntimeError("Gemini baseline generation requires server-side GEMINI_API_KEY")
    import base64

    payload = gemini_baseline_request_payload(
        section,
        encoded_image=base64.b64encode(section.image).decode("ascii"),
    )
    url = (
        external_service.endpoint
        if external_service is not None
        else (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{section.model}:generateContent"
        )
    ).replace("{model}", section.model)
    timeout = external_service.timeout_seconds if external_service is not None else 180.0
    if credential:
        url = _with_query_parameter(url, "key", credential)
    proxy = os.environ.get("DIRECTOR_BASELINE_PROXY", "").strip()
    handlers = [RejectRedirectHandler()]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())
    text = "".join(part.get("text", "") for part in body["candidates"][0]["content"]["parts"])
    return parse_baseline_response(text)


def _call_recap(
    section: BaselineGenerationSection,
    *,
    external_service: ResolvedModelEndpoint | None = None,
) -> dict[str, Any]:
    chat = recap_chat_client(
        external=external_service,
        model=section.model,
        timeout=float(os.environ.get("DIRECTOR_BASELINE_TIMEOUT_S", "180")),
    )
    text, _usage, _request_id = chat(
        recap_baseline_messages(
            section,
            image_data_url=encode_data_url(section.image, section.content_type),
        ),
        max_tokens=BASELINE_GENERATION_MAX_TOKENS,
    )
    return parse_baseline_response(text)


def _digest_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _with_query_parameter(url: str, name: str, value: str) -> str:
    parsed = urlsplit(url)
    query = parse_qsl(parsed.query, keep_blank_values=True)
    query.append((name, value))
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(query),
            parsed.fragment,
        )
    )
