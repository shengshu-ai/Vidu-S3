"""Public Recap API."""

from importlib import import_module as _import_module
from typing import Any as _Any

# Public names joined with the submodule that defines them, in ``__all__`` order.
# Each name appears exactly once, and nothing is imported until it is first used.
_EXPORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("caption.reference_caption", (
        "encode_r2v_initial_prop_departure_prompt", "encode_r2v_departure_prompt",
        "prepare_r2v_departure_prompt",
    )),
    ("reference.references", ("R2VGarmentChangeMode",)),
    ("motion.camera", ("CameraControl", "MotionPermissions",)),
    ("state.timing", ("TimingWindow",)),
    ("state.posture", (
        "BodyPostureState", "confirm_body_posture", "update_body_posture",
        "apply_body_posture", "resolve_posture_subject",
    )),
    ("state.expression", ("MAX_EXPRESSION_CHARS",)),
    ("runtime.session_reducer", ("FacialExpressionConfigured",)),
    ("state.expression", (
        "FacialExpressionState", "FacialExpressionMode", "apply_facial_expression",
        "expression_for_pose", "resolve_facial_subject", "update_facial_expression",
    )),
    ("reference.fusion_images", ("DEFAULT_MAX_EDGE",)),
    ("reference.fusion", ("FUSION_EDIT_ASSETS", "FUSION_KINDS",)),
    ("reference.fusion", ("FUSION_STATE_VERSION", "REQUIRED_EVIDENCE",)),
    ("state.accessories", ("AccessoryFeedback", "AppearancePersistencePolicy",)),
    ("motion.motion_agent", (
        "MotionPlan", "SceneObservation", "observe_scene", "plan_stateful_motion",
    )),
    ("runtime.omni_visual", ("ApplyOmniInstructionsEffect",)),
    ("runtime.session_end", ("ApplyFarewellVisualEffect",)),
    ("prompts.baseline_generation", (
        "BASELINE_GENERATION_MAX_TOKENS", "BASELINE_STYLE_LIGHTING_FIELDS",
        "BASELINE_SUBJECT_ENVIRONMENT_FIELDS", "BaselineGenerationSection",
    )),
    ("prompts.baseline_input", ("BaselineInputResolution",)),
    ("prompts.baseline_generation", ("BaselineSectionGenerator",)),
    ("prompts.baseline_input", ("BaselineSource",)),
    ("prompts.behavior", ("BehaviorPromptSpec", "BehaviorPromptTarget",)),
    ("prompts.library", ("DEFAULT_BASELINE_CAMERA_LANGUAGE",)),
    ("runtime.session_end", (
        "DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS", "DEFAULT_FAREWELL_INSTRUCTION",
        "DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS", "DEFAULT_FAREWELL_USER_TEXT",
    )),
    ("reference.queue", ("DEFAULT_MAX_HELD_R2V_OBJECTS",)),
    ("caption.document", ("BASELINE_FIELDS",)),
    ("motion.action_catalog", ("BUILTIN_ACTION_CAPABILITIES",)),
    ("reference.queue", ("R2VBoundaryPromptInput", "R2VBoundaryPromptMode",)),
    ("motion.action_catalog", (
        "FRONT_FACING_RECOVERY_HOLD_SECONDS", "FULL_BODY_ROTATION_HOLD_SECONDS",
        "R2V_QUEUE_RECOMPOSITION_HOLD_SECONDS", "R2V_WALK_THROUGH_HOLD_SECONDS",
        "BuiltinActionCapability",
    )),
    ("engine", (
        "DEFAULT_EMOTION_TIMEOUT_SECONDS", "DEFAULT_ITEM_TIMEOUT_SECONDS",
        "DEFAULT_PERFORMANCE_TIMEOUT_SECONDS", "DEFAULT_SUBJECT_TIMEOUT_SECONDS",
    )),
    ("clients.external_services", ("ExternalServiceConfigurationError",)),
    ("runtime.session_end", (
        "FinishViduSessionEffect", "FreezeRecapDispatchEffect",
        "GenerateFarewellEffect",
    )),
    ("clients.chat", ("HttpChatClient",)),
    ("caption.document", ("InvalidBaselineError",)),
    ("engine", ("ItemFeedback",)),
    ("reference.queue", (
        "MAX_ACTIVE_R2V_REFERENCES", "MAX_HELD_R2V_OBJECTS", "R2V_AUTO_OBJECT_SLOTS",
    )),
    ("reference.placement_table", ("R2VObjectPlacement",)),
    ("reference.placement", ("R2VPlacementAnswer", "R2VPlacementRequest",)),
    ("reference.queue", ("R2V_OBJECT_SLOTS",)),
    ("reference.placement", ("adopt_r2v_placement", "parse_r2v_placement_answer",)),
    ("reference.placement_table", ("r2v_object_placement",)),
    ("reference.placement", (
        "r2v_placement_request", "r2v_queue_placement_request",
        "r2v_requests_unnamed_placement",
    )),
    ("reference.placement_table", ("r2v_slot_occupied_hands",)),
    ("clients.external_services", ("OutboundEndpointPolicy",)),
    ("runtime.omni_visual", (
        "OmniVisualResponseCompleted", "OmniVisualResponseStarted",
        "OmniVisualStateChanged", "OmniVisualRoutingEvent",
        "OmniVisualRoutingReduction", "OmniVisualRoutingState", "OmniVisualTurnPlan",
        "OmniVisualUserTurn",
    )),
    ("caption.document", ("PromptAuthority",)),
    ("runtime.session_end", ("PublishFarewellPromptEffect", "QuiesceRecapEffect",)),
    ("caption.document", ("PER_TURN_FIELDS",)),
    ("prompts.library", (
        "DEFAULT_ACTION_HEADING", "PERSONA_ACTION_HABITS_HEADING",
        "PERSONA_SOURCE_BUSINESS_DEFAULT", "PERSONA_SOURCE_INJECTED",
        "PERSONA_SOURCE_PACKAGE_DEFAULT",
    )),
    ("prompts.personas", ("PERSONA_PROFILE_IDS",)),
    ("caption.document", ("PROMPT_FIELD_ORDER",)),
    ("prompts.personas", ("PersonaProfile",)),
    ("prompts.library", ("PersonaSubjectResolution",)),
    ("clients.external_services", ("RejectRedirectHandler",)),
    ("reference.references", (
        "R2VIntentDecision", "R2VIntentStatus", "R2VMainCachePolicy",
        "R2VObjectTransition",
    )),
    ("reference.queue", (
        "R2VQueueAcknowledgement", "R2VQueueMutation", "R2VQueueMutationAction",
        "R2VQueueMutationPlan", "R2VQueuePromptFormat",
    )),
    ("reference.references", ("R2VReference", "R2VReferenceCandidate", "R2VReferenceKind",)),
    ("reference.queue", (
        "R2VReferenceLayer", "R2VReferenceReplacement", "R2VReferenceQueueSnapshot",
        "R2VReferenceQueueState", "R2VSerialBoundary", "R2VStatelessBoundaryPlan",
    )),
    ("reference.pipeline", ("R2VRoutedReference",)),
    ("reference.references", (
        "R2VResolvedBaselinePlan", "R2VResolvedBaselineState", "R2VTransition",
    )),
    ("engine", ("RecapEngine",)),
    ("prompts.behavior", ("RecapConversationTurn",)),
    ("engine", ("RecapMode",)),
    ("runtime.session_end", ("ReportFarewellFailureEffect",)),
    ("caption.vidu_prompt", ("S3_MARKDOWN_SECTION_HEADINGS",)),
    ("state.speech", ("SpeechPromptPhase",)),
    ("runtime.session_end", (
        "SendFarewellOmniEffect", "SessionEndEffect", "SessionFarewellPolicy",
        "StopSessionPlaybackEffect",
    )),
    ("engine", ("SubjectParts",)),
    ("prompts.personas", ("UnknownPersonaProfileError",)),
    ("caption.text", ("AVATAR_CAPTION", "EDITING_CAPTION", "CaptionLayout",)),
    ("caption.vidu_prompt", ("VIDU_PROMPT_FORMATS", "ViduPromptFormat",)),
    ("prompts.baseline_generation", ("VisualBaselineGeneration",)),
    ("runtime.session_end", ("WaitForFarewellReplyEffect", "WaitForOmniIdleEffect",)),
    ("motion.action_catalog", ("action_prompt_hold_seconds",)),
    ("state.accessories", ("apply_active_accessory_state", "apply_accessory_feedback",)),
    ("state.expression", ("apply_facial_expression_to_subject",)),
    ("state.posture", ("posture_label",)),
    ("reference.references", ("analyze_r2v_reference",)),
    ("engine", ("apply_edits", "apply_edits_preserve",)),
    ("reference.references", ("apply_reference_to_video_prompt",)),
    ("clients.external_services", ("authorization_headers",)),
    ("motion.action_catalog", ("builtin_action_ids",)),
    ("reference.references", ("build_r2v_reference_analysis_messages",)),
    ("reference.pipeline", (
        "build_r2v_append_transition", "build_r2v_apply_transition",
        "build_r2v_generation_metadata", "build_r2v_pop_all_transition",
        "build_r2v_pop_transition", "build_r2v_replace_all_transition",
        "build_r2v_replace_transition",
    )),
    ("reference.queue", ("build_r2v_queue_snapshot", "build_r2v_stateless_boundary",)),
    ("prompts.personas", ("build_persona_context",)),
    ("caption.vidu_prompt", ("clean_markdown_baseline",)),
    ("engine", ("clean_marked_subject",)),
    ("runtime.session_reducer", ("coalesce_live_visual_effects",)),
    ("caption.document", ("coerce_baseline_mapping",)),
    ("runtime.omni_visual", (
        "compose_committed_live_visual_context", "compose_live_visual_caption_bundle",
    )),
    ("reference.references", (
        "compose_r2v_multimodal_description", "compose_r2v_omni_instruction",
        "compose_r2v_omni_instructions",
    )),
    ("motion.action_catalog", (
        "contains_full_body_rotation", "contains_body_turn_action",
        "contains_turn_action",
    )),
    ("caption.vidu_prompt", ("compose_s3_markdown",)),
    ("prompts.library", (
        "compose_persona_default_action_prompt", "compose_persona_subject_prompt",
        "compose_system_prompt",
    )),
    ("caption.document", ("compose_video_prompt",)),
    ("motion.action_catalog", ("contains_builtin_action",)),
    ("caption.vidu_prompt", ("encode_vidu_prompt",)),
    ("reference.queue", ("encode_r2v_queue_prompt",)),
    ("caption.reference_caption", (
        "R2VCaptionProfile", "parse_r2v_caption_profile",
        "validate_caption_window_seconds",
    )),
    ("caption.vidu_prompt", ("front_facing_recovery_vidu_prompt_document",)),
    ("prompts.behavior", ("format_recap_user_input",)),
    ("prompts.baseline_generation", (
        "gemini_baseline_request_payload", "generate_visual_baseline",
    )),
    ("runtime.omni_visual", ("initialize_omni_visual_routing_state",)),
    ("clients.external_services", ("endpoint_policy_from_env",)),
    ("caption.document", ("extract_baseline_environment", "extract_baseline_subject",)),
    ("reference.references", ("extract_initial_visual_props",)),
    ("reference.queue", ("infer_r2v_semantic_slot", "is_r2v_reference_layer_visible",)),
    ("reference.references", ("materialize_r2v_application",)),
    ("prompts.baseline_generation", ("merge_visual_baseline_sections",)),
    ("reference.queue", ("normalize_r2v_target_layers",)),
    ("prompts.library", (
        "load_baseline_style_lighting_prompt",
        "load_baseline_subject_environment_prompt", "load_core_emotion_prompt",
        "load_core_item_prompt", "load_core_performance_prompt",
        "load_core_subject_only_prompt", "load_default_performance_prompt",
        "load_default_subject_only_prompt", "load_package_default_action_habits",
        "load_r2v_stage_contract", "load_r2v_vlm_system_prompt",
    )),
    ("prompts.personas", ("load_persona_profile",)),
    ("motion.action_catalog", ("match_builtin_actions",)),
    ("caption.vidu_prompt", (
        "neutralize_speech_phase_text", "neutralize_vidu_prompt_document",
    )),
    ("caption.document", ("normalize_baseline",)),
    ("prompts.baseline_input", ("normalize_baseline_input",)),
    ("prompts.library", ("normalize_baseline_camera_language",)),
    ("prompts.baseline_input", ("normalize_visual_baseline",)),
    ("clients.external_services", ("parse_allowed_hosts",)),
    ("prompts.baseline_generation", ("parse_baseline_response",)),
    ("engine", ("parse_edits", "parse_marked",)),
    ("clients.external_services", ("parse_secret_reference_map",)),
    ("caption.vidu_prompt", ("parse_vidu_prompt_format",)),
    ("runtime.omni_visual", ("plan_omni_visual_turn",)),
    ("reference.queue", (
        "plan_r2v_serial_boundaries", "preflight_r2v_serial_boundaries",
        "r2v_boundary_target_snapshot", "plan_r2v_target_snapshot",
    )),
    ("reference.pipeline", ("plan_first_frame_fusion", "plan_spoken_reference_role_change",)),
    ("runtime.session_end", (
        "plan_farewell_generation_failed", "plan_farewell_generation_succeeded",
        "plan_session_end_farewell_reply", "plan_session_end_start",
    )),
    ("prompts.personas", ("persona_profile_catalog",)),
    ("reference.references", (
        "prepare_r2v_analysis_image", "prepare_r2v_inference_reference",
        "r2v_application_kind", "r2v_reference_alias_match",
        "r2v_caption_needs_rewrite", "r2v_image_aspect", "r2v_reference_affordances",
    )),
    ("reference.queue", ("r2v_baseline_context_digest",)),
    ("reference.pipeline", ("r2v_analysis_payload", "r2v_placement_intent_text",)),
    ("engine", ("rebuild_clean", "rebuild_marked",)),
    ("prompts.baseline_generation", ("recap_baseline_messages",)),
    ("clients.external_services", ("redact_secrets",)),
    ("reference.references", (
        "reference_stage_context", "remove_initial_visual_props",
        "r2v_switch_main_cache_policy", "r2v_user_intent_text",
    )),
    ("clients.external_services", ("resolve_external_credential",)),
    ("prompts.library", ("resolve_persona_subject_prompt",)),
    ("prompts.personas", ("resolve_profile_subject_prompt",)),
    ("state.accessories", ("resolve_accessory_subject",)),
    ("prompts.library", ("resolve_recap_system_prompts",)),
    ("reference.references", ("resolve_r2v_intent",)),
    ("reference.queue", ("resolve_r2v_queue_intent", "resolve_r2v_queue_intent_target",)),
    ("reference.references", ("resolve_r2v_reference_kind",)),
    ("runtime.session_end", ("resolve_session_farewell_policy",)),
    ("caption.vidu_prompt", ("resolve_vidu_prompt_document",)),
    ("runtime.omni_visual", ("reduce_omni_visual_routing",)),
    ("prompts.behavior", ("render_behavior_prompt_block",)),
    ("reference.pipeline", ("route_r2v_candidate", "route_r2v_reference",)),
    ("reference.references", ("seconds_to_reference_chunk", "with_r2v_application_kind",)),
    ("engine", ("split_subject_parts",)),
    ("prompts.library", ("strip_prompt_field_label",)),
    ("clients.external_services", ("validate_outbound_endpoint",)),
    ("reference.references", ("validate_reference_aspect",)),
    ("prompts.baseline_generation", ("validate_baseline_section",)),
    ("state.accessories", ("update_accessory_feedback",)),
    ("prompts.library", ("validate_persona_action_habits",)),
    ("runtime.session_reducer", (
        "LIVE_VISUAL_STATE_SCHEMA", "LIVE_VISUAL_STATE_SCHEMA_VERSION",
        "ActionReady", "ActionRequested",
        "ActionStopRequested", "ApplyPromptEffect", "ApplyReferenceBoundaryEffect",
        "CancelLiveTimerEffect", "DeferredLiveAction", "LiveActionState",
        "LiveIdleElapsed", "LivePromptWaterline", "LiveSessionClosed",
        "LiveSpeechState", "LiveTimerFired",
    )),
    ("clients.omni_providers", (
        "OMNI_PROVIDER_IDS", "OmniProviderCapabilities", "provider_capabilities",
    )),
    ("runtime.prompt_admission", (
        "CheckedLiveVisualReduction", "VideoPromptEncoder",
        "reduce_live_visual_checked", "reduce_live_visual_events_checked",
    )),
    ("runtime.omni_visual", (
        "LIVE_VISUAL_CAPTION_BUNDLE_SCHEMA", "LiveVisualCaptionBundle",
    )),
    ("runtime.session_reducer", (
        "LiveVisualEffect", "LiveVisualEvent", "LiveVisualReducer",
        "LiveVisualReduction",
    )),
    ("runtime.omni_visual", ("LiveVisualReferenceCaption",)),
    ("runtime.session_reducer", (
        "LiveVisualState", "NativeMediaBoundary", "PendingReferenceBoundary",
        "PendingReferenceDeparture", "PromptEffectApplied", "PromptEffectFailed",
        "ProvidedPromptReady", "ReferenceBoundaryApplied", "ReferenceBoundaryFailed",
        "ReferenceDepartureFailed", "ReferenceDepartureMediaObserved",
        "ReferenceIntentFailed", "ReferenceIntentStarted", "ReferenceSnapshotRequested",
        "ScheduleLiveTimerEffect", "SpeechAudioDrained", "SpeechAudioStarted",
        "SpeechInterrupted", "SpeechResponseDone", "SpeechResponseStarted",
        "TerminateLiveSessionEffect", "WaitForAudioDrainEffect",
        "encode_live_reference_boundary_effect", "encode_live_prompt_effect",
        "prepare_video_prompt_effect", "prepare_live_reference_boundary_effect",
        "r2v_departure_reference_ids", "reference_departure_failure_reason",
        "initialize_live_visual_state", "live_visual_state_from_dict",
        "live_visual_media_is_current", "live_visual_state_to_dict",
        "reduce_live_visual_events", "reduce_live_visual_state",
        "withhold_video_prompt_effect", "live_visual_recovery_event",
        "REFERENCE_DEPARTURE_TIMEOUT_SECONDS",
    )),
    ("reference.fusion", ("FusionError", "FusionEvidenceError",)),
    ("clients.image_edit", ("FusionImageClient", "FusionImageEditError",)),
    ("reference.fusion", ("FusionRequest", "FusionResult",)),
    ("clients.image_edit", ("HttpImageEditClient", "ImageEditInput",)),
    ("reference.fusion", ("background_fusion_evidence",)),
    ("reference.fusion_images", ("encode_data_url",)),
    ("reference.fusion", ("edit_request_fields",)),
    ("reference.fusion_images", ("fit_image_to_aspect",)),
    ("reference.fusion", (
        "fuse_first_frame", "fusion_request_for_slot", "garment_fusion_evidence",
    )),
    ("reference.fusion_images", (
        "image_aspect", "image_dimensions", "image_format_content_type",
    )),
    ("reference.fusion", ("is_fusible_slot",)),
    ("reference.fusion", (
        "load_fusion_instruction_rewriter_prompt", "load_fusion_edit_asset",
        "load_fusion_edit_template",
    )),
    ("reference.fusion_images", ("normalize_for_edit",)),
    ("reference.fusion", ("object_fusion_evidence",)),
    ("reference.fusion", ("render_fusion_edit_request",)),
    ("reference.fusion_images", ("restore_aspect",)),
    ("runtime.session_reducer", (
        "recover_live_visual_transport", "replay_live_visual_history",
        "start_live_visual_session",
    )),
    ("prompts.system_prompts", ("TTS_REPLY_PLANNER_PROMPT",)),
    ("prompts.library", ("PERSONA_PERFORMANCE_HEADING",)),
    ("prompts.system_prompts", (
        "RESOLVED_SYSTEM_PROMPT_IDS", "SYSTEM_PROMPT_CATALOG_VERSION",
        "ResolvedSystemPrompts", "SystemPromptOverrides",
    )),
    ("prompts.library", (
        "compose_persona_performance_prompt", "load_r2v_placement_system_prompt",
    )),
    ("prompts.system_prompts", ("resolve_system_prompts",)),
    ("prompts.library", ("validate_persona_default_action", "validate_persona_performance",)),
)

# Submodules that are attributes of this package, loaded on first access.
_PUBLIC_SUBMODULES: frozenset[str] = frozenset({
    "caption", "clients", "engine", "motion", "prompts", "reference", "runtime", "state",
})

_EXPORT_MODULES: dict[str, str] = {
    name: module for module, names in _EXPORTS for name in names
}
__all__: list[str] = list(_EXPORT_MODULES)


def __getattr__(name: str) -> _Any:
    """Import the defining module for a public name, bind it, and return it."""
    submodule = _EXPORT_MODULES.get(name)
    if submodule is not None:
        value = getattr(_import_module(f"{__name__}.{submodule}"), name)
    elif name in _PUBLIC_SUBMODULES:
        value = _import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORT_MODULES, *_PUBLIC_SUBMODULES})
