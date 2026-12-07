"""Session control-plane contract for Vidu S3 Director sessions."""

from __future__ import annotations

import base64
import binascii
import os
import re
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from director.recap import (
    AppearancePersistencePolicy,
    BehaviorPromptSpec,
    R2VGarmentChangeMode,
    R2VReferenceCandidate,
    SystemPromptOverrides,
    validate_persona_performance,
)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_DEFAULT_APPEARANCE_POLICY = AppearancePersistencePolicy()


class StrictAPIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _env_choice(name: str, allowed: tuple[str, ...], default: str) -> str:
    """A server-wide default for a provider choice; anything unknown falls back."""

    value = os.environ.get(name, "").strip()
    return value if value in allowed else default


class ModelSelection(StrictAPIModel):
    """Provider/model choices; credentials remain server-owned."""

    omni_provider: Literal["qwen"] = "qwen"
    omni_model: str | None = Field(default=None, max_length=256)
    recap_model: str | None = Field(default=None, max_length=256)
    baseline_provider: Literal["gemini", "recap"] = Field(
        default_factory=lambda: _env_choice("DIRECTOR_BASELINE_PROVIDER", ("gemini", "recap"), "gemini")
    )
    baseline_model: str | None = Field(default=None, max_length=256)

    @field_validator(
        "omni_model",
        "recap_model",
        "baseline_model",
    )
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or not _IDENTIFIER.fullmatch(value):
            raise ValueError("model names must use letters, digits, '.', '_', ':', '/' or '-'")
        return value


class ExternalModelEndpoint(StrictAPIModel):
    """One request/session-scoped customer model endpoint."""

    protocol: Literal["openai-compatible", "gemini"] = "openai-compatible"
    endpoint: str = Field(min_length=1, max_length=2_048)
    model: str = Field(min_length=1, max_length=256)
    auth_type: Literal["bearer", "x-api-key", "gemini-query", "none"] = "bearer"
    api_key: SecretStr | None = Field(default=None, max_length=16_384, exclude=True)
    secret_ref: str | None = Field(default=None, max_length=128)
    timeout_seconds: float = Field(default=15.0, ge=0.5, le=120.0)

    @field_validator("endpoint", "model", "secret_ref")
    @classmethod
    def normalize_external_value(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("external model values cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_credentials(self) -> ExternalModelEndpoint:
        if self.api_key is not None and self.secret_ref is not None:
            raise ValueError("external model accepts either api_key or secret_ref, not both")
        if self.protocol == "gemini" and self.auth_type not in {"gemini-query", "none"}:
            raise ValueError("Gemini external models require auth_type='gemini-query' or 'none'")
        if self.protocol == "openai-compatible" and self.auth_type == "gemini-query":
            raise ValueError("OpenAI-compatible models cannot use auth_type='gemini-query'")
        return self


class ExternalViduEndpoint(StrictAPIModel):
    """Caller-provided Vidu realtime-inference v1 service."""

    protocol: Literal["vidu.realtime-inference/v1"] = "vidu.realtime-inference/v1"
    reference_controls: Literal["none", "append-pop-batch-v1"] = "none"
    endpoint: str = Field(min_length=1, max_length=2_048)
    auth_type: Literal["bearer", "x-api-key", "none"] = "none"
    api_key: SecretStr | None = Field(default=None, max_length=16_384, exclude=True)
    secret_ref: str | None = Field(default=None, max_length=128)
    connect_timeout_seconds: float = Field(default=15.0, ge=0.5, le=120.0)

    @field_validator("endpoint", "secret_ref")
    @classmethod
    def normalize_external_value(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("external Vidu values cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_credentials(self) -> ExternalViduEndpoint:
        if self.api_key is not None and self.secret_ref is not None:
            raise ValueError("external Vidu accepts either api_key or secret_ref, not both")
        return self


class ExternalServices(StrictAPIModel):
    """Optional custom service endpoints; absent fields use Director-managed services."""

    recap: ExternalModelEndpoint | None = None
    baseline: ExternalModelEndpoint | None = None
    vidu: ExternalViduEndpoint | None = None

    @model_validator(mode="after")
    def validate_stage_protocols(self) -> ExternalServices:
        if self.recap is not None and self.recap.protocol != "openai-compatible":
            raise ValueError("services.recap only supports protocol='openai-compatible'")
        return self


class PromptOverrides(StrictAPIModel):
    """Session-scoped prompt text exposed for product tuning."""

    omni_system: str | None = Field(default=None, max_length=100_000)
    omni_policy: str | None = Field(default=None, max_length=100_000)
    omni_default_actions: str | None = Field(
        default=None,
        max_length=20_000,
        description=(
            "Caller-authored default behavior rules for ordinary conversation, "
            "appended to the Omni system prompt. Use it for what the avatar should do "
            "when the user gave no explicit instruction. It does not replace the "
            "persona."
        ),
    )
    recap_subject_system: str | None = Field(default=None, max_length=100_000)
    recap_performance_system: str | None = Field(default=None, max_length=100_000)
    recap_emotion_system: str | None = Field(default=None, max_length=100_000)
    recap_item_system: str | None = Field(default=None, max_length=100_000)
    baseline_subject_environment: str | None = Field(default=None, max_length=100_000)
    baseline_style_lighting: str | None = Field(default=None, max_length=100_000)
    r2v_reference_analysis_system: str | None = Field(default=None, max_length=100_000)
    r2v_placement_system: str | None = Field(default=None, max_length=100_000)

    @field_validator("*")
    @classmethod
    def reject_blank_override(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("prompt overrides cannot be blank")
        return value


class PersonaInjection(StrictAPIModel):
    """Optional customer-owned persona text layered over a reviewed profile."""

    profile_id: str | None = Field(default=None, max_length=128)
    omni_instructions: str | None = Field(default=None, max_length=50_000)
    limitation: str | None = Field(default=None, max_length=50_000)
    motion: str | None = Field(default=None, max_length=50_000)
    recap_subject: str | None = Field(
        default=None,
        max_length=50_000,
        description=(
            "Persona action-habits fragment only. Use prompts.recap_subject_system "
            "for a full Subject system-prompt override."
        ),
    )
    recap_performance: str | None = Field(
        default=None,
        max_length=50_000,
        description=(
            "Persona motion-style fragment layered onto the Performance prompt. It "
            "shapes how selected actions move and never selects an action."
        ),
    )

    @field_validator("*")
    @classmethod
    def normalize_text(cls, value: object) -> object:
        if value is None or not isinstance(value, str):
            return value
        value = value.strip()
        if not value:
            raise ValueError("persona values cannot be blank")
        return value

    @field_validator("recap_performance")
    @classmethod
    def validate_recap_performance(cls, value: str | None) -> str | None:
        if value is not None:
            reason = validate_persona_performance(value)
            if reason is not None:
                raise ValueError(reason)
        return value


class BehaviorDefinition(StrictAPIModel):
    """A product-authored behavior hint shared with Omni and Recap."""

    id: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=2_000)
    trigger_examples: list[str] = Field(default_factory=list, max_length=32)
    omni_instruction: str | None = Field(default=None, max_length=20_000)
    recap_instruction: str | None = Field(default=None, max_length=20_000)
    default_duration_ms: int | None = Field(default=None, ge=100, le=60_000)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        value = value.strip()
        if not _IDENTIFIER.fullmatch(value):
            raise ValueError("behavior id has unsupported characters")
        return value

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str) -> str:
        return value.strip()

    @field_validator("trigger_examples")
    @classmethod
    def normalize_examples(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value if item.strip()]
        if len(normalized) != len(value):
            raise ValueError("behavior trigger examples cannot be blank")
        return normalized


class InlineReferenceImage(StrictAPIModel):
    content_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: str = Field(min_length=1, max_length=28_000_000)


class R2VReferenceSpec(StrictAPIModel):
    """One presence-gated object, garment, or background reference."""

    id: str = Field(min_length=1, max_length=128)
    kind: Literal["auto", "object", "garment", "background"] = "auto"
    description: str = Field(default="", max_length=4_000)
    transition: Literal["direct", "walk-through"] = "direct"
    garment_change_mode: R2VGarmentChangeMode = "instant"
    image: InlineReferenceImage

    @field_validator("id")
    @classmethod
    def normalize_reference_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("R2V reference id cannot be blank")
        return value

    @field_validator("description")
    @classmethod
    def normalize_reference_description(cls, value: str) -> str:
        return value.strip()


class AppearancePersistenceConfig(StrictAPIModel):
    """Client-selectable policy for post-action wearable state: True retains the changed state, while
    False restores the baseline after the action hold."""

    action_accessory_keep: bool = _DEFAULT_APPEARANCE_POLICY.persist_accessories
    garment_changes_keep: bool = _DEFAULT_APPEARANCE_POLICY.persist_garments
    action_posture_keep: bool = _DEFAULT_APPEARANCE_POLICY.persist_postures
    transient_hold_seconds: float | None = Field(
        default=_DEFAULT_APPEARANCE_POLICY.transient_hold_seconds,
        gt=0,
        le=30,
    )


class ReferenceQueueConfig(StrictAPIModel):
    """Package queue capacities selected by the caller."""

    max_active_references: int = Field(default=3, ge=1, le=3)
    max_held_objects: int = Field(default=1, ge=1, le=3)
    adaptive_hand_placement: bool = Field(
        default=False,
        description=(
            "Choose the hand a held reference object goes into from what the first frame "
            "already holds: a selfie phone or a native prop in one hand sends the object to "
            "the other, and with both hands full the first-frame prop in the right hand is set "
            "down beside the subject before the object is taken. Off keeps the fixed order."
        ),
    )

    @model_validator(mode="after")
    def validate_capacities(self) -> ReferenceQueueConfig:
        if self.max_held_objects > self.max_active_references:
            raise ValueError("max_held_objects cannot exceed max_active_references")
        return self


class MotionControlRequest(StrictAPIModel):
    """Configure whether spoken requests may trigger character or camera motion (`character_motion` and
    `camera_motion`, both disabled by default), while personas with dedicated camera policies ignore
    these flags."""

    character_motion: bool = False
    camera_motion: bool = False

    def to_package_permissions(self):
        from director.recap import MotionPermissions

        return MotionPermissions(
            character_motion=self.character_motion, camera_motion=self.camera_motion
        )


class SessionControl(StrictAPIModel):
    """Versioned control block carried by the first WS handshake."""

    models: ModelSelection = Field(default_factory=ModelSelection)
    services: ExternalServices = Field(default_factory=ExternalServices)
    prompts: PromptOverrides = Field(default_factory=PromptOverrides)
    persona: PersonaInjection = Field(default_factory=PersonaInjection)
    behaviors: list[BehaviorDefinition] = Field(default_factory=list, max_length=64)
    appearance_persistence: AppearancePersistenceConfig = Field(
        default_factory=AppearancePersistenceConfig
    )
    reference_queue: ReferenceQueueConfig = Field(default_factory=ReferenceQueueConfig)
    motion: MotionControlRequest = Field(default_factory=MotionControlRequest)
    visual_baseline: dict[str, str] | None = Field(
        default=None,
        description=(
            "Phase-neutral visual baseline. Speaking and idle mouth behavior is derived "
            "at the Vidu encoding boundary."
        ),
    )
    reference_image: InlineReferenceImage | None = None
    r2v_reference: R2VReferenceSpec | None = None

    def system_prompt_overrides(self) -> SystemPromptOverrides:
        """Carry the wire prompt and persona fields into the package override set."""

        prompts = self.prompts
        return SystemPromptOverrides(
            recap_subject_system=prompts.recap_subject_system,
            recap_subject_persona=self.persona.recap_subject,
            recap_performance_system=prompts.recap_performance_system,
            recap_performance_persona=self.persona.recap_performance,
            recap_emotion_system=prompts.recap_emotion_system,
            recap_item_system=prompts.recap_item_system,
            baseline_subject_environment=prompts.baseline_subject_environment,
            baseline_style_lighting=prompts.baseline_style_lighting,
            r2v_reference_analysis_system=prompts.r2v_reference_analysis_system,
            r2v_placement_system=prompts.r2v_placement_system,
        )


class ConversationTurn(StrictAPIModel):
    """One completed dialogue turn supplied as Recap-only context."""

    user_text: str = Field(min_length=1, max_length=8_000)
    assistant_text: str = Field(min_length=1, max_length=8_000)

    @field_validator("*")
    @classmethod
    def normalize_turn_text(cls, value: str) -> str:
        return value.strip()


class RecapGenerateRequest(StrictAPIModel):
    user_text: str = Field(default="", max_length=32_000)
    conversation_history: list[ConversationTurn] = Field(default_factory=list, max_length=2)
    config: SessionControl

    @field_validator("user_text")
    @classmethod
    def normalize_user_text(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def require_text_or_reference(self) -> RecapGenerateRequest:
        if not self.user_text and self.config.r2v_reference is None:
            raise ValueError("user_text can be empty only when config.r2v_reference is present")
        return self


class RecapPromptGenerateRequest(StrictAPIModel):
    """Resolve the four effective Recap system prompts without calling a model."""

    config: SessionControl = Field(default_factory=SessionControl)


def decode_inline_image(image: InlineReferenceImage) -> bytes:
    try:
        data = base64.b64decode(image.data_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image.data_base64 is invalid") from exc
    if not data:
        raise ValueError("image.data_base64 decoded to empty content")
    return data


def r2v_candidate_from_spec(
    spec: R2VReferenceSpec,
    *,
    analysis_system_prompt: str | None = None,
) -> R2VReferenceCandidate:
    """Map API spec fields into an R2V candidate and decode any base64 image
    bytes without re-encoding.
    """

    return R2VReferenceCandidate(
        id=spec.id,
        requested_kind=spec.kind,
        user_description=spec.description,
        transition=spec.transition,
        garment_change_mode=spec.garment_change_mode,
        content_type=spec.image.content_type,
        image=decode_inline_image(spec.image),
        analysis_system_prompt=analysis_system_prompt,
    )


def session_control_from_handshake(handshake: dict) -> SessionControl:
    """Read the versioned block without changing existing handshake fields."""

    value = handshake.get("control")
    if value is None:
        return SessionControl()
    try:
        return SessionControl.model_validate(value)
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise ValueError(f"invalid control configuration: {errors}") from None


def behavior_prompt_specs(
    behaviors: list[BehaviorDefinition],
) -> tuple[BehaviorPromptSpec, ...]:
    """Adapt validated API behavior objects to the package prompt contract."""

    return tuple(
        BehaviorPromptSpec(
            id=behavior.id,
            description=behavior.description,
            trigger_examples=tuple(behavior.trigger_examples),
            omni_instruction=behavior.omni_instruction,
            recap_instruction=behavior.recap_instruction,
            default_duration_ms=behavior.default_duration_ms,
        )
        for behavior in behaviors
    )
