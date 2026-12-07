"""Package-owned three-slot R2V reference queue and prompt composition."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from types import MappingProxyType
from typing import Any, Literal

from ..state.accessories import (
    AccessoryFeedback,
    AppearancePersistencePolicy,
    apply_active_accessory_state,
)
from ..motion.action_catalog import (
    _LOCAL_PRONOUN_TURN_PATTERN,
    _has_static_reference_support,
    _parse_static_maintenance_tail,
)
from ..state.baseline_posture import apply_stable_scene, normalize_stable_scene
from ..state.posture import (
    BodyPostureState,
    _frame_is_seated,
    _without_generated_posture_sentences,
    apply_body_posture,
)
from ..motion.camera import _hand_action_families
from ..state.expression import FacialExpressionState, apply_facial_expression_to_subject
from ..caption.field_roles import owned_body_motion_steps, without_copied_body_emotion
from ..language import command_text
from ..state.held_action_cycle import HeldActionCycle, held_action_cycles
from ..caption.document import ordered_prompt
from ..caption.reference_caption import (
    DEFAULT_R2V_CAPTION_PROFILE,
    PreparedReferencePrompt,
    R2VCaptionProfile,
    _both_free_hands_rest,
    _current_visual_grip_hands,
    _default_caption_window_seconds,
    _free_hand_rest,
    _occupied_hands,
    _rest_possessive,
    _without_superseded_hand_visibility,
    parse_r2v_caption_profile,
    validate_caption_window_seconds,
)
from .placement_table import (
    _R2V_OBJECT_PLACEMENTS,
    _RUNTIME_OBJECT_PLACEMENTS,
    _SIDED_OBJECT_PLACEMENTS,
    _SLOT_TOKEN_RE,
    _TABLE_PLACEMENT_PATTERNS,
    _UNSIDED_OBJECT_PLACEMENTS,
    _resolved_speech_slot,
    r2v_intent_text,
    r2v_mirrored_placement,
    r2v_named_placement_slots,
    r2v_object_placement,
    r2v_slot_contacts_crown,
    r2v_slot_is_shared,
    r2v_slot_is_surface_borne,
    r2v_slot_occupied_hands,
    r2v_surface_borne_slots,
    register_r2v_object_placement,
    requested_r2v_head_support,
)
from .references import (
    _HAND_PREPOSITION_DESTINATION_RE,
    _PLACEABLE_WORD_RE,
    CHEST_CENTER_PLACEMENT_RE,
    DEFAULT_R2V_MAIN_CACHE_POLICY,
    HEAD_TOP_PLACEMENT_RE,
    LOWERED_PLACEMENT_RE,
    PICK_UP_PLACEMENT_RE,
    RAISED_OVERHEAD_PLACEMENT_RE,
    SWAP_HAND_PLACEMENT_RE,
    R2VCameraHoldingState,
    R2VIntentDecision,
    R2VMainCachePolicy,
    R2VNativeProp,
    R2VReference,
    R2VResolvedBaselineState,
    _is_visible_prop_hold,
    apply_reference_to_video_prompt,
    materialize_r2v_application,
    r2v_application_kind,
    r2v_body_gesture_kind,
    r2v_camera_holding_state,
    r2v_native_held_props,
    r2v_reference_alias_match,
    reference_stage_context,
    remove_initial_visual_props,
    remove_restated_prop_holds,
    resolve_r2v_intent,
    validate_r2v_main_cache_policy,
)
from ..state.speech import SpeechPromptPhase
from ..state.subject_roles import (
    clean_subject_roles,
    retain_subject_roles,
    subject_role_segments,
    transform_prompt_subject_roles,
)

MAX_ACTIVE_R2V_REFERENCES = 3
MAX_HELD_R2V_OBJECTS = 3
DEFAULT_MAX_HELD_R2V_OBJECTS = 2
R2VQueueMutationAction = Literal["append", "pop"]
R2VQueuePromptFormat = Literal["markdown"]
R2VBoundaryPromptMode = Literal["provided", "compose"]

_QUEUE_STATE_MARKER = (
    "Active R2V reference queue is the sole visual-reference authority:"
)
_NO_CAMERA_HOLDING = R2VCameraHoldingState()


def _is_carried_object_slot(slot: str) -> bool:
    return slot in _CARRIED_OBJECT_SLOTS or slot in _RUNTIME_OBJECT_PLACEMENTS


_BOTH_HAND_OBJECT_SLOTS = frozenset(
    p.slot for p in _R2V_OBJECT_PLACEMENTS if p.hands == frozenset({"left", "right"})
)
_INDEX_HAND_ORDER = ("left-hand", "right-hand")
_SINGLE_OBJECT_SLOT_ORDER = (
    *_INDEX_HAND_ORDER,
    *(
        p.slot
        for p in _R2V_OBJECT_PLACEMENTS
        if p.auto and p.slot not in _INDEX_HAND_ORDER
    ),
)
R2V_AUTO_OBJECT_SLOTS = _SINGLE_OBJECT_SLOT_ORDER
R2V_OBJECT_SLOTS = tuple(p.slot for p in _R2V_OBJECT_PLACEMENTS if p.alias_of is None)
_CARRIED_OBJECT_SLOTS = frozenset(p.slot for p in _R2V_OBJECT_PLACEMENTS)
_FOOTWEAR_RE = re.compile(r"\b(?:shoes?|boots?|sneakers?|sandals?)\b", re.I)
_FULL_BODY_GARMENT_SPECIFIC_RE = re.compile(
    r"\b(?:dress|robe|qipao|cheongsam|overalls)\b",
    re.I,
)
_FULL_BODY_GARMENT_RE = re.compile(
    r"\b(?:dress|robe|uniform|costume|outfit|qipao|cheongsam|overalls)\b",
    re.I,
)
_ARMOR_SET_RE = re.compile(
    r"\b(?:complete|full|entire)\s+(?:set\s+of\s+)?(?:\w+[\s-]){0,3}armou?r\b|\b(?:set|suit)\s+of\s+(?:\w+[\s-]){0,3}armou?r\b|\b(?:full|whole)[\s-]body\s+armou?r\b",
    re.I,
)
_LOWER_GARMENT_RE = re.compile(
    r"\b(?:trousers|pants|jeans|skirt|shorts|leggings|stockings|tights|socks|hosiery)\b",
    re.I,
)
_UPPER_GARMENT_RE = re.compile(
    r"\b(?:shirt|blouse|sweater|hoodie|vest|tunic)\b|\btop\b(?!\s+(?:bar|rim|edge|frame|line|rail|border)\b)",
    re.I,
)
_OUTERWEAR_RE = re.compile(
    r"\b(?:raincoat|overcoat|coat|jacket|parka|windbreaker|shawl|cloak)\b",
    re.I,
)
_APRON_RE = re.compile(r"\bapron\b", re.I)
_HEADWEAR_RE = re.compile(r"\b(?:hat|cap|helmet|headwear)\b", re.I)
_ACCESSORY_SLOT_PATTERNS = (
    (
        "eyewear",
        re.compile(
            r"\b(?:eyewear|glasses|eyeglasses|spectacles|sunglasses)\b", re.I
        ),
    ),
    (
        "face-mask",
        re.compile(r"\b(?:face\s*mask|facemask|veil)\b", re.I),
    ),
    (
        "watch",
        re.compile(r"\b(?:watch|wristwatch|smartwatch|smart\s+watch)\b", re.I),
    ),
    ("necklace", re.compile(r"\bnecklaces?\b", re.I)),
    ("earrings", re.compile(r"\bearrings?\b", re.I)),
    (
        "bracelet",
        re.compile(
            r"\b(?:bracelet|bangle|wristband)\b|\bband\s+(?:on|around)\s+(?:(?:the|his|her|their|its|left|right|both)\s+)*wrists?\b",
            re.I,
        ),
    ),
    ("ring", re.compile(r"\bring\b", re.I)),
    (
        "hair-accessory",
        re.compile(
            r"\b(?:hair\s+(?:tie|clip|pin)|headband)\b", re.I
        ),
    ),
    ("gloves", re.compile(r"\bgloves?\b", re.I)),
)
_ACCESSORY_FEEDBACK_KIND_BY_SLOT = {
    "eyewear": "eyewear",
    "face-mask": "face_mask",
    "headwear": "headwear",
    "watch": "watch",
    "necklace": "necklace",
    "earrings": "earrings",
    "bracelet": "bracelet",
    "ring": "ring",
    "hair-accessory": "hair_accessory",
    "gloves": "gloves",
    "upper-body-garment": "upper_body_garment",
    "lower-body-garment": "lower_body_garment",
    "full-body-garment": "full_body_garment",
    "outerwear": "outerwear",
    "apron": "apron",
    "footwear": "footwear",
}
_GARMENT_OVERLAY_SLOTS = {"apron"}
_SINGLE_REFERENCED_OUTFIT_SLOTS = frozenset(
    {
        "upper-body-garment",
        "lower-body-garment",
        "full-body-garment",
        "outerwear",
        "apron",
    }
)
OPENING_OUTFIT_REFERENCE_ID = "opening-outfit"
_GARMENT_SLOT_INVALIDATIONS = {
    "upper-body-garment": frozenset(
        {"upper-body-garment", "full-body-garment", "outerwear"}
    ),
    "lower-body-garment": frozenset({"lower-body-garment", "full-body-garment"}),
    "full-body-garment": frozenset(
        {"upper-body-garment", "lower-body-garment", "full-body-garment", "outerwear"}
    ),
    "outerwear": frozenset({"upper-body-garment", "full-body-garment", "outerwear"}),
    "footwear": frozenset({"footwear"}),
    "headwear": frozenset({"headwear"}),
}
_BAG_RE = re.compile(
    r"\b(?:backpack|rucksack|knapsack|shoulder\s+bag|crossbody\s+bag)\b",
    re.I,
)
_REPLACED_ENTITY_PATTERNS = (
    re.compile(
        r"\breplace\s+(?P<target>[^,.!?]{1,48}?)(?:\s+with\b|$)",
        re.I,
    ),
)
_PORTABLE_ENTITY_PATTERNS = (
    re.compile(r"\b(?:bottle|thermos|tumbler)\b", re.I),
    re.compile(r"\b(?:book|notebook)\b", re.I),
    re.compile(r"\b(?:phone|mobile)\b", re.I),
    re.compile(
        r"\b(?:teddy(?:\s+bear)?|plush(?:ie)?|stuffed\s+(?:animal|toy|bear)|doll)\b",
        re.I,
    ),
)
_REFERENCE_ENTITY_PATTERNS = (
    _FOOTWEAR_RE,
    _FULL_BODY_GARMENT_RE,
    _LOWER_GARMENT_RE,
    _OUTERWEAR_RE,
    _APRON_RE,
    _HEADWEAR_RE,
    _BAG_RE,
    *(pattern for _, pattern in _ACCESSORY_SLOT_PATTERNS),
    *_PORTABLE_ENTITY_PATTERNS,
)
_GARMENT_NOUN = (
    r"(?:clothes?|clothing|garment|outfit|shirt|blouse|top|sweater|hoodie|"
    r"jacket|coat|raincoat|parka|windbreaker|dress|skirt|trousers|pants|"
    r"jeans|shorts|leggings|stockings|tights|socks|hosiery|apron|vest|tunic|"
    r"robe|uniform|costume|qipao|cheongsam|overalls|shawl|cloak|"
    r"shoes?|boots?|sneakers?|sandals?|hat|cap)"
)
_RECAP_PREFIX = r"(?:(?:\d+\([SD]\)|\([SD]\d*\)|\(\d+\))\s*)*"
_WEAR_LEAD_RE = re.compile(
    rf"^({_RECAP_PREFIX}(?:(?:it|she|he|they|the\s+(?:person|presenter|character|subject))\s+)?"
    r"(?:is\s+wearing|wearing|wears|was\s+wearing|wore|is\s+dressed\s+in|is\s+clad\s+in))\s+"
    r"(.+?)\s*$",
    re.I | re.S,
)
_EMBEDDED_WEAR_LIST_RE = re.compile(
    r"(?P<prefix>.*?)(?P<lead>(?:,\s+|\s+and\s+|\s+)"
    r"(?:wearing|wears|wore|dressed\s+in|clad\s+in)\s+)(?P<body>.+)$",
    re.I | re.S,
)
_WEAR_POSE_TAIL_RE = re.compile(
    r"(?P<list>.*?)(?P<tail>\s+(?:stands?|sits?|walks?|looks?|faces?|gazes?|holds?|holding|framed|standing|sitting|walking|looking|facing|raises?|raising)\b.*)",
    re.I | re.S,
)
_GARMENT_LIST_CONJUNCTION = (
    r"paired with|along with|together with"
)
_GARMENT_LIST_SPLIT_RE = re.compile(
    rf"\s*(?:,|;)\s+(?:(?:{_GARMENT_LIST_CONJUNCTION})\s+)?"
    rf"|\s+(?:{_GARMENT_LIST_CONJUNCTION})\s+",
    re.I,
)
_LEADING_GARMENT_CONNECTOR_RE = re.compile(
    r"^(?:and|plus|paired with|along with|together with)\s+",
    re.I,
)
_GARMENT_AND_SPLIT_RE = re.compile(
    rf"\s+and\s+(?=a\s+|an\s+|the\s+|(?:[\w'-]+\s+){{0,4}}?{_GARMENT_NOUN}\b)",
    re.I,
)
_QUEUE_LAYER_SUBJECT_VERBS = ("wears", "carries", "holds", "balances", "sets")
_QUEUE_LAYER_SUBJECT_RE = re.compile(
    r"The (?:exact\s+)?Image1 (?:person|subject)"
    r"(?:'s\s+(?:left|right)\s+hand)?\s+"
    rf"(?:continuously\s+)?(?:{'|'.join(_QUEUE_LAYER_SUBJECT_VERBS)})\b"
    r"|The subject also still (?:wears|holds)\b",
    re.I,
)
_BASELINE_POSE_STATE_RE = re.compile(
    r"^(?:its|her|his|their)\s+(?:expression|face|head|gaze|eyes?|mouth|lips|hands?|arms?|legs?|feet|shoulders?|posture|body)\b",
    re.I,
)
_LEFT_HAND_RE = re.compile(
    r"\b(?:left\s+(?:hand|palm)|left-handed)\b",
    re.I,
)
_RIGHT_HAND_RE = re.compile(
    r"\b(?:right\s+(?:hand|palm)|right-handed)\b",
    re.I,
)
_BOTH_HANDS_RE = re.compile(
    r"\b(?:both|two)\s+(?:of\s+(?:the\s+|her\s+|his\s+|its\s+|your\s+|my\s+|their\s+)?)?(?:hands?|arms?)\b",
    re.I,
)
_MOVE_TO_LEFT_HAND_RE = re.compile(
    r"\b(?:move|switch|transfer|pass|change)\b[^.!?]{0,40}\b(?:to|into)\s+(?:the\s+)?left\s+hand\b",
    re.I,
)
_MOVE_TO_RIGHT_HAND_RE = re.compile(
    r"\b(?:move|switch|transfer|pass|change)\b[^.!?]{0,40}\b(?:to|into)\s+(?:the\s+)?right\s+hand\b",
    re.I,
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！!？?、]+")
_KEPT_REFERENCE_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:while|and)\b",
    re.I,
)
_UNCHANGED_HAND = r"(?:(?:her|his|their|your|the)\s+)?(?:anatomical\s+)?(?:left|right)\s+(?:hand|palm)"
_UNCHANGED_HAND_POSITION = (
    r"(?:still|in\s+place|in\s+(?:its|the|her|his|their|your)\s+"
    r"(?:current|original|same)\s+position)"
)
_UNCHANGED_HAND_CLAUSE_RE = re.compile(
    rf"(?:keep|keeping)\s+{_UNCHANGED_HAND}\s+{_UNCHANGED_HAND_POSITION}"
    rf"|{_UNCHANGED_HAND}\s+(?:stays?|remains?)\s+{_UNCHANGED_HAND_POSITION}"
    rf"|(?:with\s+)?{_UNCHANGED_HAND}\s+(?:hangs?|hanging|rests?|resting)"
    r"(?:\s+(?:naturally|loosely|relaxed|down)){0,2}\s+(?:at|by)\s+(?:(?:her|his|their|your|the)\s+)?(?:(?:anatomical\s+)?(?:left|right)\s+)?side",
    re.I,
)
_INDEPENDENT_HAND_CLAUSE_RE = re.compile(
    rf"^{_UNCHANGED_HAND}\s+(?:brings?|takes?|picks?|holds?|grips?|carries|carry|"
    r"puts?|lifts?|raises?|stays?|remains?)\b"
    rf"|^(?:use|using|with)\s+{_UNCHANGED_HAND}\b"
    r"|^(?:bring|take|pick\s+up|hold|grip|carry|put|lift|raise|present)\b[^.!?;]{0,200}"
    rf"\b(?:with|in|into|using)\s+{_UNCHANGED_HAND}\b",
    re.I,
)
_UNRESOLVED_HAND_ANAPHOR_RE = re.compile(
    r"\b(?:it|this|that|same|other|former|latter)\b",
    re.I,
)
_KEPT_REFERENCE_RE = re.compile(
    r"\b(?:keep(?:s|ing)?|continu(?:e|es|ing)|still|remain(?:s|ing)?)\b",
    re.I,
)
_REFERENCE_HAND_TRANSFER_RE = re.compile(
    r"\b(?:from|move|switch|transfer|pass|change)\b",
    re.I,
)
_KEPT_REFERENCE_EXCLUSION_RE = re.compile(
    r"\b(?:not|never|no|without|stop(?:s|ping)?|cease|out\s+of|away\s+from)\b|\bdon['’]?t\b",
    re.I,
)
_LEFT_SIDE_RE = re.compile(r"\bleft\b", re.I)
_RIGHT_SIDE_RE = re.compile(r"\bright\b", re.I)
_LEFT_LIMB_RE = re.compile(r"\bleft\s+(?:hand|arm)\b", re.I)
_RIGHT_LIMB_RE = re.compile(r"\bright\s+(?:hand|arm)\b", re.I)
_ANY_UPPER_LIMB_RE = re.compile(r"\b(?:hands?|arms?)\b", re.I)
_NAMED_SIDE_RES = {
    "left": re.compile(
        r"\bleft\s+(?:(?:upper\s+|fore|lower\s+)?arm|hand|elbow|wrist|palm|fingers?|thumb|index\s+finger)\b",
        re.I,
    ),
    "right": re.compile(
        r"\bright\s+(?:(?:upper\s+|fore|lower\s+)?arm|hand|elbow|wrist|palm|fingers?|thumb|index\s+finger)\b",
        re.I,
    ),
}
_HAND_HELD_PLACEMENT_RE = re.compile(
    r"\b(?:hold|carry|keep)\b[^.!?]{0,24}\bin\s+(?:your|her|his|its|the)\s+hands?\b",
    re.I,
)
_ALL_HELD_OBJECTS_RE = re.compile(
    r"\b(?:both|all|each)\s+(?:of\s+)?(?:the\s+|them|items?|objects?|things?|props?)",
    re.I,
)
_HOLD_VERB = (
    r"hold(?:s|ing)?|held|carr(?:y|ies|ying|ied)|cradl(?:e|es|ing)"
    r"|grip(?:s|ping)?|grasp(?:s|ing)?|clutch(?:es|ing)?"
)
_CARRY_VERB = (
    rf"{_HOLD_VERB}|lift(?:s|ed|ing)?|rais(?:e|es|ed|ing)|plac(?:e|es|ed|ing)"
    r"|press(?:es|ed|ing)?|rest(?:s|ed|ing)?|tuck(?:s|ed|ing)?"
)
_HELD_AGAINST_BODY_RE = re.compile(
    rf"\b(?:{_HOLD_VERB})\b[^.!?]{{0,60}}\b(?:hands?|arms?|chest)\b"
    rf"|\b(?:hands?|arms?|chest)\b[^.!?]{{0,60}}\b(?:{_HOLD_VERB})\b"
    rf"|\b(?:{_CARRY_VERB})\b[^.!?]{{0,60}}\bchest\b"
    rf"|\bchest\b[^.!?]{{0,60}}\b(?:{_CARRY_VERB})\b"
    r"|\bkeep(?:s|ing)?\b[^.!?]{0,40}\b(?:in|with)\s+(?:both\s+|one\s+|either\s+|her\s+|his\s+|its\s+|the\s+)?hands?\b",
    re.I,
)
_DIRECTIONAL_KEEP_RE = re.compile(
    r"(?:\b(?:left|right|both)\s+(?:hands?|arms?)\b)[^.!?。！？]{0,160}\bkeeps?\b|\bkeeps?\b[^.!?。！？]{0,160}(?:\b(?:left|right|both)\s+(?:hands?|arms?)\b)",
    re.I,
)
_GARMENT_TRANSITION_RE = re.compile(
    rf"(?:\b(?:put(?:s|ting)?\s+on|take(?:s|n|ing)?\s+off|dress(?:es|ing)?"
    rf"|undress(?:es|ing)?|lift(?:s|ing)?|pick(?:s|ing)?\s+up|remove(?:s|d|ing)?"
    rf"|adjust(?:s|ed|ing)?|fasten(?:s|ed|ing)?|tie(?:s|d|ing)?)\b"
    rf"[^.!?。！？]{{0,120}}\b{_GARMENT_NOUN}\b"
    rf"|\b{_GARMENT_NOUN}\b[^.!?。！？]{{0,120}}"
    rf"\b(?:put(?:s|ting)?\s+on|take(?:s|n|ing)?\s+off|lift(?:s|ing)?"
    rf"|remove(?:s|d|ing)?|adjust(?:s|ed|ing)?|fasten(?:s|ed|ing)?)\b)",
    re.I,
)
_BACKGROUND_TRANSITION_RE = re.compile(
    r"\b(?:replace|change|switch|transform|move|walk|step|enter|go)\b[^.!?]{0,100}\b(?:background|environment|scene|room|interior|location)\b",
    re.I,
)
_VISUAL_STATE_QUESTION_RE = re.compile(
    r"\b(?:what|which|where)\b[^?!.]{0,80}\b(?:hold(?:ing)?|wear(?:ing)?|background|environment|located)\b",
    re.I,
)
_REPLACE_VERB_EN = (
    r"chang(?:e|ing)|switch(?:ing)?|swap(?:ping)?|replac(?:e|ing)|"
    r"substitut(?:e|ing)"
)
_OBJECT_SURFACE_EN = r"(?:the\s+)?(?:table|desk|counter|surface|floor|ground)"
_OBJECT_DISCARD_RE = re.compile(
    r"\b(?:throw|toss|chuck)(?:s|ing|n)?\b[^.!?]{0,20}\b(?:away|out)\b|\b(?:get\s+rid\s+of|discard|stop\s+holding|hand\s+(?:it|that|them)\s+over)\b|\bgive\s+(?:it|that|them)\s+(?:to\s+me|over)\b",
    re.I,
)
_OBJECT_ON_SURFACE_RE = re.compile(
    rf"\b(?:puts?|putting|sets?|setting|lays?|laying|places?|placing|rest(?:s|ing)?)\b"
    rf"[^.!?]{{0,24}}\b(?:on|onto)\s+{_OBJECT_SURFACE_EN}\b",
    re.I,
)
_OBJECT_PUT_DOWN_RE = re.compile(
    rf"{_OBJECT_DISCARD_RE.pattern}|{LOWERED_PLACEMENT_RE.pattern}|{_OBJECT_ON_SURFACE_RE.pattern}",
    re.I,
)
_OBJECT_TOWARD_SURFACE_RE = re.compile(
    rf"\b(?:toward|towards|down\s+(?:to|onto|on)|onto|on\s+top\s+of)\s+"
    rf"(?:\w+\s+){{0,3}}{_OBJECT_SURFACE_EN}\b"
    rf"|\b(?:rest(?:s|ing)?|set(?:s|ting)?|plac(?:es|ing)|lay(?:s|ing)?|"
    rf"lower(?:s|ing)?|plant(?:s|ing)?|park(?:s|ing)?)\b"
    rf"[^.!?]{{0,32}}\b(?:on|onto|against)\s+(?:\w+\s+){{0,3}}{_OBJECT_SURFACE_EN}\b",
    re.I,
)
_SCENE_SURFACE_RE = re.compile(
    r"\b(?:table|tabletop|desk|desktop|counter|countertop|worktop|bar|island|shelf|shelving|ledge|sill|windowsill|mantel|mantelpiece|dresser|sideboard|nightstand|bedside|stand|pedestal|plinth|podium|lectern|tray|cart|trolley|bench|stool|chair|seat|sofa|couch|bed|step|stairs|staircase|floor|ground|pavement|sidewalk|deck|patio|rug|carpet|mat|crate|box|barrel|log|rock|boulder|railing|balustrade|parapet|wall\s+top|piano|keyboard\s+stand)\b",
    re.I,
)
_PLACEMENT_SOURCE_RE = re.compile(
    r"\b(?:from|off|out\s+of)\s+(?:the|your|his|her|its)\s+(?:table|desk|counter|floor|ground|head|shoulder|chest|hands?|back)\b",
    re.I,
)
_ACTIVE_REFERENCE_REMOVAL_RE = {
    "object": re.compile(
        rf"{_OBJECT_DISCARD_RE.pattern}"
        rf"|\b(?:remove|{_REPLACE_VERB_EN})\b[^.!?]{{0,20}}"
        r"\b(?:object|item|prop|mug|cup|bottle|book|backpack|bag|raincoat)\b",
        re.I,
    ),
    "garment": re.compile(
        r"\b(?:take\s+off|stop\s+wearing)\b"
        rf"|\b(?:remove|{_REPLACE_VERB_EN})\b[^.!?]{{0,20}}"
        r"\b(?:garment|clothes|clothing|outfit|coat|shirt|dress|hat|shoes|"
        r"glasses|mask|watch|necklace|earrings|bracelet|ring|brooch|gloves)\b",
        re.I,
    ),
    "background": re.compile(
        rf"\b(?:leave|remove|clear|cancel|restore|{_REPLACE_VERB_EN})\b"
        rf"[^.!?]{{0,24}}\b(?:background|environment|scene)\b",
        re.I,
    ),
}
_NEGATED_PLACEMENT_RE = re.compile(
    r"\b(?:do\s+not|don't|do\s?nt|never|no\s+need\s+to|avoid|must\s+not)\b[^.!?,]{0,40}",
    re.IGNORECASE,
)
_NEGATED_REFERENCE_REMOVAL_RE = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not|without)\b"
    r"[^.!?]{0,24}\b"
    r"(?:(?:put(?:ting)?|sett?(?:ing)?|plac(?:e|ing)|lay(?:ing)?)"
    r"[^.!?]{0,20}\b(?:down|on\s+(?:the\s+)?(?:table|desk|counter|surface|floor))|"
    r"hand(?:ing)?\s+(?:it|that|them)\s+over|"
    r"drop(?:ping)?|throw(?:ing)?\s+away|"
    r"releas(?:e|ing)|stop(?:ping)?\s+holding|tak(?:e|ing)\s+off|"
    rf"remov(?:e|ing)|clear(?:ing)?|leav(?:e|ing)|restor(?:e|ing)|{_REPLACE_VERB_EN})\b",
    re.I,
)
_QUEUE_VISUAL_CONSTRAINT = (
    "Every active target remains complete, continuously visible, spatially distinct, "
    "and stable during facial expression and body motion. Only the active references "
    "occupy their declared semantic slots. Preserve complete hands and natural anatomy."
)
_QUEUE_ARTIFACT_CONSTRAINT = (
    "One person and one instance of each active target occupy the frame, each physically "
    "supported and distinct from the others, and the frame shows only the finished scene."
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass(frozen=True)
class R2VReferenceLayer:
    """One active reference plus its package-resolved scene slot."""

    reference: R2VReference
    semantic_slot: str

    def __post_init__(self) -> None:
        if not isinstance(self.reference, R2VReference):
            raise TypeError("reference must be an R2VReference")
        slot = str(self.semantic_slot or "").strip().lower().replace("_", "-")
        if not _SLOT_TOKEN_RE.fullmatch(slot):
            raise ValueError(
                "semantic_slot must contain lowercase letters, digits, and hyphens"
            )
        application = r2v_application_kind(self.reference)
        if application == "background" and slot != "background":
            raise ValueError(
                "background references must use semantic_slot='background'"
            )
        object.__setattr__(self, "semantic_slot", slot)

    @property
    def id(self) -> str:
        return self.reference.id

    @property
    def application_kind(self) -> str:
        return r2v_application_kind(self.reference)


@dataclass(frozen=True)
class R2VQueueMutation:
    """One inference-facing append or specified-ID pop operation."""

    action: R2VQueueMutationAction
    reference: R2VReference | None = None
    reference_id: str | None = None

    def __post_init__(self) -> None:
        if self.action == "append":
            if self.reference is None or self.reference_id is not None:
                raise ValueError("append requires reference and forbids reference_id")
            return
        if self.action == "pop":
            reference_id = str(self.reference_id or "").strip()
            if self.reference is not None or not reference_id:
                raise ValueError("pop requires reference_id and forbids reference")
            object.__setattr__(self, "reference_id", reference_id)
            return
        raise ValueError(f"unsupported R2V queue mutation: {self.action!r}")


@dataclass(frozen=True)
class R2VReferenceReplacement:
    """One existing object's new image, retaining its origin across serial boundaries."""

    previous_reference_id: str
    reference_id: str
    previous_slot: str | None


@dataclass(frozen=True)
class R2VQueueMutationPlan:
    """Atomic queue mutation and the complete package-rendered next scene."""

    base_revision: int
    mutations: tuple[R2VQueueMutation, ...]
    next_layers: tuple[R2VReferenceLayer, ...]
    expected_reference_ids: tuple[str, ...]
    removed_reference_ids: tuple[str, ...]
    transition_prompt: Mapping[str, str]
    settled_prompt: Mapping[str, str]
    multimodal_description: str
    accessory_feedback: AccessoryFeedback
    main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY
    reasserted_reference_ids: tuple[str, ...] = ()
    rehomed_off_absent_surface_ids: tuple[str, ...] = ()
    previous_layers: tuple[R2VReferenceLayer, ...] = ()
    held_over_reference_ids: tuple[str, ...] = ()
    reference_replacements: tuple[R2VReferenceReplacement, ...] = ()
    departing_reference_ids: tuple[str, ...] = ()
    removed_layers: tuple[R2VReferenceLayer, ...] = ()
    instruction_continues: bool = False
    settled_before_posture: Mapping[str, str] | None = None
    planned_posture_state: BodyPostureState | None = None
    transition_source_prompt: Mapping[str, str] | None = None
    reachable_layers: tuple[R2VReferenceLayer, ...] | None = None
    released_held_over_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_r2v_main_cache_policy(self.main_cache_policy)

    @property
    def expected_mode(self) -> Literal["i2v", "r2v"]:
        return "r2v" if self.next_layers else "i2v"


@dataclass(frozen=True)
class R2VBoundaryPromptInput:
    """One stateless boundary's prompt source."""

    mode: R2VBoundaryPromptMode
    model_prompt: Mapping[str, Any] | None = None
    action_prompt: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.mode == "provided":
            if self.action_prompt is not None:
                raise ValueError("provided prompt input forbids action_prompt")
            _validate_provided_model_prompt(self.model_prompt)
            return
        if self.mode == "compose":
            if self.model_prompt is not None:
                raise ValueError("compose prompt input forbids model_prompt")
            if self.action_prompt is not None and not isinstance(
                self.action_prompt,
                Mapping,
            ):
                raise TypeError("action_prompt must be a mapping")
            return
        raise ValueError(f"unsupported R2V boundary prompt mode: {self.mode!r}")


@dataclass(frozen=True)
class R2VStatelessBoundaryPlan:
    """Pure snapshot-in plan for one package-owned live boundary."""

    queue_plan: R2VQueueMutationPlan
    target_snapshot: R2VReferenceQueueSnapshot
    prompt_input: R2VBoundaryPromptInput
    model_prompt: Mapping[str, Any]
    deferred_action_prompt: Mapping[str, str] | None = None

    @property
    def base_queue_revision(self) -> int:
        return self.queue_plan.base_revision

    @property
    def expected_queue_revision(self) -> int:
        return self.queue_plan.base_revision + bool(self.queue_plan.mutations)


@dataclass(frozen=True)
class R2VQueueAcknowledgement:
    """Inference ACK fields required before committing local state; `evicted_reference_ids` covers both
    explicit pops and automatic FIFO evictions."""

    queue_revision: int
    active_reference_ids: tuple[str, ...]
    evicted_reference_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.queue_revision < 1:
            raise ValueError("queue_revision must be positive")
        active = tuple(str(item).strip() for item in self.active_reference_ids)
        evicted = tuple(str(item).strip() for item in self.evicted_reference_ids)
        if any(not item for item in (*active, *evicted)):
            raise ValueError("reference ids in an ACK cannot be blank")
        if len(active) > MAX_ACTIVE_R2V_REFERENCES:
            raise ValueError("ACK active reference queue exceeds package capacity")
        if len(set(active)) != len(active):
            raise ValueError("ACK active reference ids cannot contain duplicates")
        object.__setattr__(self, "active_reference_ids", active)
        object.__setattr__(self, "evicted_reference_ids", evicted)


@dataclass(frozen=True)
class R2VReferenceQueueSnapshot:
    """Immutable revision snapshot used by one concurrent Recap turn."""

    revision: int
    initial_prompt: Mapping[str, str]
    active_prompt: Mapping[str, str]
    layers: tuple[R2VReferenceLayer, ...]
    accessory_feedback: AccessoryFeedback
    posture_state: BodyPostureState = BodyPostureState()
    appearance_policy: AppearancePersistencePolicy = AppearancePersistencePolicy()
    max_size: int = MAX_ACTIVE_R2V_REFERENCES
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS
    held_over_layers: tuple[R2VReferenceLayer, ...] = ()
    stable_scene: Mapping[str, str] = dataclass_field(default_factory=dict)
    adaptive_hand_placement: bool = False
    reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY
    retired_props: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_r2v_main_cache_policy(self.reference_main_cache_policy)

    @property
    def reference_ids(self) -> tuple[str, ...]:
        return tuple(layer.id for layer in self.layers)

    @property
    def mode(self) -> Literal["i2v", "r2v"]:
        return "r2v" if self.layers else "i2v"

    @property
    def single_reference_id(self) -> str | None:
        identifiers = self.reference_ids
        return identifiers[0] if len(identifiers) == 1 else None

    def prompt(self) -> dict[str, str]:
        prompt = dict(self.active_prompt)
        if "Subject" in prompt:
            prompt["Subject"] = clean_subject_roles(prompt["Subject"])
        return prompt

    def scene_baseline(self) -> dict[str, str]:
        return _with_requested_free_hand_rest(
            transform_prompt_subject_roles(
                self.initial_prompt,
                lambda prompt: apply_stable_scene(prompt, self.stable_scene),
            ),
            self.active_prompt,
        )

    def with_stable_scene(self, scene: Mapping[str, str]) -> R2VReferenceQueueSnapshot:
        """Rebuild the same reference revision around an accepted stable scene intent."""
        return _snapshot_with(self, stable_scene=scene)

    def with_accessory_feedback(
        self,
        feedback: AccessoryFeedback,
    ) -> R2VReferenceQueueSnapshot:
        """Return the same queue revision with a newly committed appearance state."""

        return _snapshot_with(self, accessory_feedback=feedback)

    def with_retired_props(
        self,
        sentences: Sequence[str],
    ) -> R2VReferenceQueueSnapshot:
        """Return the same revision minus first-frame holds an action already ended."""

        merged = tuple(
            dict.fromkeys(
                (
                    *self.retired_props,
                    *(str(s).strip() for s in sentences if str(s).strip()),
                )
            )
        )
        if merged == self.retired_props:
            return self
        return replace(self, retired_props=merged)

    def with_posture_state(
        self,
        posture_state: BodyPostureState,
    ) -> R2VReferenceQueueSnapshot:
        """Return the same queue revision with a newly committed body posture."""

        return _snapshot_with(self, posture_state=posture_state)

    def compose_turn_prompt(
        self,
        prompt: Mapping[str, object],
    ) -> dict[str, str]:
        prompt = _revalidate_held_motion(prompt, self)
        motion_control = {
            key: prompt[key] for key in _HELD_MOTION_CONTROL_KEYS if key in prompt
        }
        if not self.layers and not self.held_over_layers:
            merged = dict(self.active_prompt)
            merged.update(ordered_prompt(prompt))
            subject = str(merged.get("Subject") or "")
            if clean_subject_roles(subject) == subject:
                merged["Subject"] = retain_subject_roles(
                    str(self.active_prompt.get("Subject") or ""), subject
                )
            merged = transform_prompt_subject_roles(
                merged,
                lambda plain: apply_body_posture(
                    apply_active_accessory_state(plain, self.accessory_feedback),
                    self.posture_state,
                ),
            )
            if self.retired_props:
                merged["Subject"] = _without_retired_sentences(
                    str(merged.get("Subject") or ""), self.retired_props
                )
            return _without_moving_free_hand_rest(
                {**ordered_prompt(merged), **motion_control}
            )
        merged = dict(self.active_prompt)
        merged["Subject"] = _without_generated_posture_sentences(
            str(merged.get("Subject") or "")
        )
        for field in ("Performance", "Emotion"):
            value = str(prompt.get(field) or "").strip()
            if value:
                merged[field] = value
        composed = _compose_r2v_queue_baseline(
            merged,
            self.layers,
            accessory_feedback=self.accessory_feedback,
            preserve_transient=True,
            first_frame_environment=str(self.initial_prompt.get("Environment") or ""),
            held_over_layers=self.held_over_layers,
            adaptive_hand_placement=self.adaptive_hand_placement,
            first_frame_subject=str(self.initial_prompt.get("Subject") or ""),
            retired_props=self.retired_props,
        )
        role_source = str(composed.get("Subject") or "")
        composed["Subject"] = clean_subject_roles(role_source)
        camera_language = str(prompt.get("Camera Language") or "").strip()
        if camera_language:
            composed["Camera Language"] = camera_language
        emotion = str(composed.get("Emotion") or "").strip()
        if emotion:
            emotion = _current_role_aligned_emotion(
                emotion,
                source_subject=str(prompt.get("Subject") or ""),
                current_subject=str(composed.get("Subject") or ""),
                performance=str(composed.get("Performance") or ""),
                layers=(*self.layers, *self.held_over_layers),
            )
            composed["Emotion"] = emotion
            subject = str(composed.get("Subject") or "").strip()
            if subject and emotion:
                composed["Subject"] = apply_facial_expression_to_subject(
                    subject, FacialExpressionState(emotion)
                )
        if "Performance" in composed:
            composed["Performance"] = _without_incompatible_gaze_maintenance(
                composed["Performance"],
                (*self.layers, *self.held_over_layers),
                self.posture_state,
            )
        resolved = apply_body_posture(composed, self.posture_state)
        if "Performance" in resolved:
            resolved["Performance"] = _without_unsupported_gaze_rest(
                resolved["Performance"],
                (*self.layers, *self.held_over_layers),
                str(resolved.get("Subject") or ""),
            )
        resolved["Subject"] = _without_conflicting_reference_gaze_state(
            str(resolved.get("Subject") or ""),
            str(resolved.get("Performance") or ""),
            (*self.layers, *self.held_over_layers),
        )
        resolved["Subject"] = retain_subject_roles(
            role_source, str(resolved.get("Subject") or "")
        )
        resolved = _without_moving_free_hand_rest(resolved)
        resolved = {**resolved, **motion_control}
        if not motion_control:
            cycles = _current_held_cycles(
                str(resolved.get("Performance") or ""),
                (*self.layers, *self.held_over_layers),
            )
            if len(cycles) == 1:
                cycle = cycles[0]
                return {
                    **resolved,
                    _HELD_MOTION_TEXT_KEY: cycle.text,
                    _HELD_MOTION_SOURCE_KEY: json.dumps(
                        {
                            "kind": "closed-cycle",
                            "queue_revision": self.revision,
                            "bindings": cycle.bindings,
                            "text": cycle.text,
                            "sha256": _held_motion_digest(cycle.text),
                        }
                    ),
                }
        return resolved

    def stage_context(
        self,
        stage: Literal["subject", "performance", "item"],
        *,
        maintain_active_objects: bool = False,
    ) -> str:
        return _r2v_queue_stage_context(
            self.layers,
            stage=stage,
            accessory_feedback=self.accessory_feedback,
            maintain_active_objects=maintain_active_objects,
        )


def build_r2v_queue_snapshot(
    initial_baseline: Mapping[str, object] | str,
    *,
    revision: int,
    layers: Sequence[R2VReferenceLayer] = (),
    accessory_feedback: AccessoryFeedback | None = None,
    posture_state: BodyPostureState | None = None,
    appearance_policy: AppearancePersistencePolicy | None = None,
    held_over_layers: Sequence[R2VReferenceLayer] = (),
    max_size: int = MAX_ACTIVE_R2V_REFERENCES,
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
    stable_scene: Mapping[str, str] | None = None,
    current_body_prompt: Mapping[str, str] | None = None,
    adaptive_hand_placement: bool = False,
    reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
    retired_props: Sequence[str] = (),
) -> R2VReferenceQueueSnapshot:
    """Build an immutable queue snapshot without retaining session state."""

    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("queue revision must be a non-negative integer")
    max_size, max_held_objects = _validate_queue_limits(max_size, max_held_objects)
    normalized_layers = normalize_r2v_target_layers(
        layers,
        max_size=max_size,
        max_held_objects=max_held_objects,
    )
    feedback = accessory_feedback or AccessoryFeedback()
    if not isinstance(feedback, AccessoryFeedback):
        raise TypeError("accessory_feedback must be an AccessoryFeedback")
    posture = posture_state or BodyPostureState()
    if not isinstance(posture, BodyPostureState):
        raise TypeError("posture_state must be a BodyPostureState")
    policy = appearance_policy or AppearancePersistencePolicy()
    if not isinstance(policy, AppearancePersistencePolicy):
        raise TypeError("appearance_policy must be an AppearancePersistencePolicy")
    initial_prompt = R2VResolvedBaselineState(
        initial_baseline, preserve_subject_roles=True
    ).prompt()
    scene = normalize_stable_scene(stable_scene)
    carried = tuple(held_over_layers)
    if not isinstance(adaptive_hand_placement, bool):
        raise TypeError("adaptive_hand_placement must be bool")
    active_prompt = _compose_r2v_queue_baseline(
        _with_requested_free_hand_rest(
            transform_prompt_subject_roles(
                initial_prompt, lambda plain: apply_stable_scene(plain, scene)
            ),
            current_body_prompt,
        ),
        normalized_layers,
        accessory_feedback=feedback,
        held_over_layers=carried,
        adaptive_hand_placement=adaptive_hand_placement,
        retired_props=retired_props,
    )
    active_prompt = ordered_prompt(
        transform_prompt_subject_roles(
            active_prompt, lambda plain: apply_body_posture(plain, posture)
        )
    )
    return R2VReferenceQueueSnapshot(
        revision=revision,
        initial_prompt=initial_prompt,
        active_prompt=active_prompt,
        layers=normalized_layers,
        accessory_feedback=feedback,
        posture_state=posture,
        appearance_policy=policy,
        held_over_layers=carried,
        max_size=max_size,
        max_held_objects=max_held_objects,
        stable_scene=scene,
        adaptive_hand_placement=adaptive_hand_placement,
        reference_main_cache_policy=reference_main_cache_policy,
        retired_props=tuple(str(s).strip() for s in retired_props if str(s).strip()),
    )


def r2v_baseline_context_digest(
    initial_baseline: Mapping[str, object] | str,
) -> str:
    """Return a stable digest for a caller-retained opaque baseline context."""

    prompt = R2VResolvedBaselineState(initial_baseline).prompt()
    payload = json.dumps(
        prompt,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def r2v_referenced_outfits_conflict(left: str | None, right: str | None) -> bool:
    """Two referenced outfits cannot be worn together."""

    return (
        left in _SINGLE_REFERENCED_OUTFIT_SLOTS
        and right in _SINGLE_REFERENCED_OUTFIT_SLOTS
    )


def r2v_garment_reference_superseded(
    new_slot: str | None, prior_slot: str | None
) -> bool:
    """Whether an arriving garment reference removes an earlier one."""

    if r2v_referenced_outfits_conflict(new_slot, prior_slot):
        return True
    return prior_slot in _GARMENT_SLOT_INVALIDATIONS.get(new_slot, {new_slot})


def r2v_opening_outfit_layer(
    image: bytes,
    content_type: str,
    prompt: Mapping[str, object],
) -> R2VReferenceLayer:
    """The opening first frame, used as the garment image when original clothes return."""

    description = r2v_source_garment_description(prompt, "full-body-garment") or (
        "the original clothing worn by the person in the opening first frame"
    )
    return R2VReferenceLayer(
        R2VReference(
            id=OPENING_OUTFIT_REFERENCE_ID,
            kind="garment",
            description=description,
            content_type=content_type,
            image=bytes(image),
        ),
        "full-body-garment",
    )


def restore_opening_outfit_layers(
    layers: Sequence[R2VReferenceLayer],
    leaving: R2VReferenceLayer | None,
    *,
    image: bytes | None,
    content_type: str | None,
    prompt: Mapping[str, object],
) -> tuple[R2VReferenceLayer, ...]:
    """Restore the opening frame as the outfit when the last referenced garment is removed (`layers`
    excludes `leaving`), ignoring footwear, accessories, and the opening outfit itself."""

    kept = tuple(layers)
    if (
        leaving is None
        or image is None
        or not content_type
        or leaving.application_kind != "garment"
        or leaving.semantic_slot not in _SINGLE_REFERENCED_OUTFIT_SLOTS
        or leaving.id == OPENING_OUTFIT_REFERENCE_ID
        or any(
            layer.application_kind == "garment"
            and layer.semantic_slot in _SINGLE_REFERENCED_OUTFIT_SLOTS
            for layer in kept
        )
    ):
        return kept
    return (*kept, r2v_opening_outfit_layer(image, content_type, prompt))


def _displaced_by(layer: R2VReferenceLayer, current: R2VReferenceLayer) -> bool:
    """Whether ``current`` takes the place a way station would keep ``layer`` in."""

    if layer.application_kind == current.application_kind == "object":
        return r2v_object_slots_conflict(layer.semantic_slot, current.semantic_slot)
    return layer.semantic_slot == current.semantic_slot or (
        layer.application_kind == current.application_kind == "garment"
        and r2v_garment_reference_superseded(current.semantic_slot, layer.semantic_slot)
    )


def _swapped_into_vacated_slots(
    held_over_layers: Sequence[R2VReferenceLayer],
    target: Sequence[R2VReferenceLayer],
    *,
    vacated_layers: Sequence[R2VReferenceLayer],
    instruction_continues: bool,
) -> tuple[R2VReferenceLayer, ...]:
    """Relocate a held-over object displaced by a re-entering object into the newly vacated slot during
    a hand swap when that slot is otherwise unoccupied."""

    if not instruction_continues or not held_over_layers or not vacated_layers:
        return tuple(held_over_layers)
    vacated_by_id = {layer.id: layer for layer in vacated_layers}
    target_ids = {layer.id for layer in target}
    kept: list[R2VReferenceLayer] = []
    for index, layer in enumerate(held_over_layers):
        if layer.application_kind != "object" or layer.id in target_ids:
            kept.append(layer)
            continue
        arriving = next(
            (
                current
                for current in target
                if current.id in vacated_by_id
                and current.application_kind == "object"
                and _displaced_by(layer, current)
            ),
            None,
        )
        if arriving is None:
            kept.append(layer)
            continue
        vacated = vacated_by_id[arriving.id]
        occupied = (
            *target,
            *(item for item in kept if item.id not in target_ids),
            *(
                item
                for item in held_over_layers[index + 1 :]
                if item.id not in target_ids
            ),
        )
        if vacated.application_kind != "object" or any(
            item.application_kind == "object"
            and r2v_object_slots_conflict(item.semantic_slot, vacated.semantic_slot)
            for item in occupied
        ):
            kept.append(layer)
            continue
        kept.append(R2VReferenceLayer(layer.reference, vacated.semantic_slot))
    return tuple(kept)


def plan_r2v_target_snapshot(
    snapshot: R2VReferenceQueueSnapshot,
    target_layers: Sequence[R2VReferenceLayer],
    *,
    vacated_layers: Sequence[R2VReferenceLayer] = (),
    instruction_continues: bool = False,
    reasserted_ids: Collection[str] = (),
    reference_replacements: Sequence[R2VReferenceReplacement] = (),
    departing_reference_ids: Sequence[str] = (),
    current_body_prompt: Mapping[str, str] | None = None,
) -> R2VQueueMutationPlan:
    """Diff a base snapshot into append and pop operations, using `vacated_layers` for exclusivity
    wording, `instruction_continues` for non-final steps, and `reasserted_ids` to force movement on
    unchanged placements."""

    if not isinstance(snapshot, R2VReferenceQueueSnapshot):
        raise TypeError("snapshot must be an R2VReferenceQueueSnapshot")
    target = normalize_r2v_target_layers(
        target_layers,
        max_size=snapshot.max_size,
        max_held_objects=snapshot.max_held_objects,
    )
    target, rehomed_off_absent_surface = _rehomed_off_absent_surfaces(
        snapshot,
        target,
        instruction_continues=instruction_continues,
        departing_reference_ids=departing_reference_ids,
    )
    camera_hands = r2v_camera_holding_state(snapshot.initial_prompt).hands
    for layer in target:
        if layer.application_kind == "object" and (
            r2v_slot_occupied_hands(layer.semantic_slot) & camera_hands
        ):
            raise ValueError(
                f"reference {layer.id!r} conflicts with the confirmed camera hand; "
                "confirm a camera release or hand transfer before using that hand"
            )
    base_by_id = {layer.id: layer for layer in snapshot.layers}
    target_by_id = {layer.id: layer for layer in target}
    reasserted = frozenset(reasserted_ids)
    unknown = reasserted - target_by_id.keys()
    if unknown:
        raise ValueError(
            f"reasserted reference ids are not in the target: {sorted(unknown)}"
        )
    passed_ids = _hand_passed_ids(snapshot.layers, target, reasserted)
    replaced_ids = {
        reference_id
        for reference_id in base_by_id.keys() & target_by_id.keys()
        if reference_id not in passed_ids
        and (
            reference_id in reasserted
            or base_by_id[reference_id] != target_by_id[reference_id]
            or base_by_id[reference_id].application_kind
            != target_by_id[reference_id].application_kind
        )
    }
    for reference_id in replaced_ids:
        if base_by_id[reference_id].reference != target_by_id[reference_id].reference:
            raise ValueError(
                f"active reference id {reference_id!r} cannot change content; use a new id"
            )
    surviving_base = tuple(
        layer.id
        for layer in snapshot.layers
        if layer.id in target_by_id and layer.id not in replaced_ids
    )
    surviving_target = tuple(
        layer.id
        for layer in target
        if layer.id in base_by_id and layer.id not in replaced_ids
    )
    if surviving_target != surviving_base:
        raise ValueError(
            "target snapshot cannot reorder surviving references; preserve FIFO order"
        )
    if tuple(layer.id for layer in target[: len(surviving_target)]) != surviving_target:
        raise ValueError(
            "new references must be appended after every surviving reference"
        )

    removed_layers = tuple(
        layer
        for layer in snapshot.layers
        if layer.id not in target_by_id or layer.id in replaced_ids
    )
    appended_layers = tuple(
        layer
        for layer in target
        if layer.id not in base_by_id or layer.id in replaced_ids
    )
    next_accessory_feedback = _feedback_for_queue_wearables(
        snapshot.accessory_feedback,
        appended_layers=appended_layers,
        removed_layers=removed_layers,
        target_layers=target,
    )
    mutations = tuple(
        [
            *(
                R2VQueueMutation(action="pop", reference_id=layer.id)
                for layer in removed_layers
            ),
            *(
                R2VQueueMutation(action="append", reference=layer.reference)
                for layer in appended_layers
            ),
        ]
    )
    held_over_layers = _swapped_into_vacated_slots(
        snapshot.held_over_layers,
        target,
        vacated_layers=vacated_layers,
        instruction_continues=instruction_continues,
    )
    previous_layers = tuple(
        {layer.id: layer for layer in (*held_over_layers, *snapshot.layers)}.values()
    )
    carried = tuple(
        layer
        for layer in (*held_over_layers, *removed_layers)
        if instruction_continues
        and layer.id not in target_by_id
        and layer.id not in departing_reference_ids
        and not any(_displaced_by(layer, current) for current in target)
    )
    released_held_over = (
        ()
        if instruction_continues
        else tuple(
            layer
            for layer in held_over_layers
            if layer.id not in target_by_id
            and layer.id not in {item.id for item in vacated_layers}
            and layer.id
            not in {item.previous_reference_id for item in reference_replacements}
            and not any(
                layer.application_kind != "object"
                and _narrated_replacement(layer, current)
                for current in appended_layers
            )
        )
    )
    scene = _with_requested_free_hand_rest(
        snapshot.scene_baseline(), current_body_prompt
    )
    emptied = _hands_a_departure_empties(
        snapshot, target, carried, departing_reference_ids
    )
    rest_owner = _rest_possessive(str(scene.get("Subject") or ""))
    rest_seated = _free_hands_rest_seated(snapshot)
    objects_remain = any(
        layer.application_kind == "object" for layer in (*target, *carried)
    )
    last_rest = (
        bool(emptied)
        and bool(rest_owner)
        and not objects_remain
        and not _current_visual_grip_hands(snapshot.active_prompt)
    )
    if emptied and rest_owner and objects_remain:
        scene = _with_requested_free_hand_rest(
            scene,
            {
                "Subject": " ".join(
                    f"{rest_owner.capitalize()} anatomical {side} hand "
                    f"{_free_hand_rest(side, rest_owner, seated=rest_seated)}."
                    for side in sorted(emptied)
                )
            },
        )
    settled = _compose_r2v_queue_baseline(
        scene,
        target,
        accessory_feedback=next_accessory_feedback,
        held_over_layers=carried,
        adaptive_hand_placement=snapshot.adaptive_hand_placement,
    )
    if last_rest:
        settled = _with_last_hands_resting(
            settled, rest_owner, emptied, seated=rest_seated
        )
    settled_before_posture = dict(settled)
    settled = ordered_prompt(
        transform_prompt_subject_roles(
            settled, lambda plain: apply_body_posture(plain, snapshot.posture_state)
        )
    )
    transition = _compose_r2v_queue_transition(
        settled,
        next_layers=target,
        removed_layers=(*removed_layers, *vacated_layers, *released_held_over),
        instruction_continues=instruction_continues and not appended_layers,
        reasserted_ids=reasserted,
    )
    transition = ordered_prompt(
        transform_prompt_subject_roles(
            transition, lambda plain: apply_body_posture(plain, snapshot.posture_state)
        )
    )
    return R2VQueueMutationPlan(
        base_revision=snapshot.revision,
        mutations=mutations,
        next_layers=target,
        expected_reference_ids=tuple(layer.id for layer in target),
        removed_reference_ids=tuple(layer.id for layer in removed_layers),
        transition_prompt=transition,
        settled_prompt=settled,
        multimodal_description=compose_r2v_queue_multimodal_description(
            snapshot.scene_baseline(),
            target,
            accessory_feedback=next_accessory_feedback,
        ),
        accessory_feedback=next_accessory_feedback,
        main_cache_policy=snapshot.reference_main_cache_policy,
        reasserted_reference_ids=tuple(sorted(reasserted)),
        previous_layers=previous_layers,
        reference_replacements=tuple(reference_replacements),
        departing_reference_ids=tuple(departing_reference_ids),
        held_over_reference_ids=tuple(layer.id for layer in carried),
        rehomed_off_absent_surface_ids=rehomed_off_absent_surface,
        removed_layers=tuple((*removed_layers, *vacated_layers, *released_held_over)),
        instruction_continues=instruction_continues,
        settled_before_posture=settled_before_posture,
        planned_posture_state=snapshot.posture_state,
        transition_source_prompt=dict(snapshot.active_prompt),
        released_held_over_ids=tuple(layer.id for layer in released_held_over),
    )


@dataclass(frozen=True)
class R2VSerialBoundary:
    """One wire boundary of a transition that spends more than one mutation."""

    target_layers: tuple[R2VReferenceLayer, ...]
    reference_ids: tuple[str, ...]
    vacated_layers: tuple[R2VReferenceLayer, ...] = ()
    instruction_continues: bool = False
    reasserted_ids: tuple[str, ...] = ()
    reference_replacements: tuple[R2VReferenceReplacement, ...] = ()
    departing_reference_ids: tuple[str, ...] = ()
    current_body_prompt: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.current_body_prompt is not None:
            object.__setattr__(
                self,
                "current_body_prompt",
                MappingProxyType(r2v_requested_body_rest(self.current_body_prompt)),
            )


def _vacancy_first(
    mutations: Sequence[R2VQueueMutation],
    incoming: Mapping[str, R2VReferenceLayer],
    layers: Sequence[R2VReferenceLayer],
) -> tuple[R2VQueueMutation, ...]:
    """Order placement mutations so destinations are vacated before incoming objects arrive, leaving
    direct swaps in their original order for held-back re-entry."""

    slots = {layer.id: layer.semantic_slot for layer in layers}
    pending = [m for m in mutations if m.action == "pop"]
    rest = [m for m in mutations if m.action != "pop"]
    ordered: list[R2VQueueMutation] = []
    while pending:
        for candidate in pending:
            reference_id = str(candidate.reference_id)
            arriving = incoming.get(reference_id)
            if arriving is None or not any(
                r2v_object_slots_conflict(
                    slots.get(str(other.reference_id)) or "",
                    arriving.semantic_slot or "",
                )
                for other in pending
                if str(other.reference_id) != reference_id
            ):
                ordered.append(candidate)
                pending.remove(candidate)
                break
        else:
            ordered.extend(pending)
            break
    return tuple(ordered) + tuple(rest)


def _narrated_replacement(layer: R2VReferenceLayer, current: R2VReferenceLayer) -> bool:
    """Return whether the incoming caption for `current` explicitly names `layer` as the garment it
    replaces, excluding overlay garments like aprons."""

    if current.application_kind == "garment" and current.semantic_slot == "apron":
        return False
    return _displaced_by(layer, current)


def _released_reference_ids(
    snapshot: R2VReferenceQueueSnapshot,
    plan: R2VQueueMutationPlan,
) -> frozenset[str]:
    """Return IDs of removed garments and backgrounds that have no replacement appended and must be
    dropped immediately at their pop boundary."""

    incoming = {layer.id for layer in plan.next_layers}
    appended = {
        mutation.reference.id
        for mutation in plan.mutations
        if mutation.action != "pop" and mutation.reference is not None
    }
    arriving = [layer for layer in plan.next_layers if layer.id in appended]
    return frozenset(
        layer.id
        for layer in snapshot.layers
        if layer.application_kind in {"garment", "background"}
        and layer.id not in incoming
        and not any(_narrated_replacement(layer, current) for current in arriving)
    )


def _automatic_placement_hands(
    snapshot: R2VReferenceQueueSnapshot,
    settled_prompt: Mapping[str, str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Return first-frame grips and hands reserved from automatic placement, including hands explicitly
    requested to rest free."""

    grips = _current_visual_grip_hands(snapshot.active_prompt)
    rest = r2v_requested_body_rest(settled_prompt).get("Subject", "")
    resting = {
        match["side"].casefold()
        for sentence in _SENTENCE_SPLIT_RE.split(rest)
        if (match := _REQUESTED_FREE_HAND_REST_RE.fullmatch(sentence.strip()))
    }
    return grips, grips | frozenset(resting)


def _held_over_objects_to_restore(
    snapshot: R2VReferenceQueueSnapshot,
    excluded_ids: Collection[str] = (),
) -> tuple[R2VReferenceLayer, ...]:
    """Return held-over objects from an interrupted move that remain in the caption and must be
    restored in their own boundary before placing newly appended objects."""

    present = [layer for layer in snapshot.layers if layer.application_kind == "object"]
    restored: list[R2VReferenceLayer] = []
    for layer in snapshot.held_over_layers:
        if (
            layer.application_kind != "object"
            or layer.id in snapshot.reference_ids
            or layer.id in excluded_ids
            or any(
                r2v_object_slots_conflict(other.semantic_slot, layer.semantic_slot)
                for other in (*present, *restored)
            )
        ):
            continue
        restored.append(layer)
    return tuple(restored)


def _automatic_placement_in_a_freed_hand(
    layers: Sequence[R2VReferenceLayer],
    reference_id: str,
    *,
    grips: frozenset[str],
    spoken_for: frozenset[str],
) -> tuple[R2VReferenceLayer, ...]:
    """Assign an automatically placed object to the hand of the oldest non-`spoken_for` hand-held
    object when all hands are occupied, evicting that holder while preserving prior capacity
    evictions on `layers`."""

    arriving = next((layer for layer in layers if layer.id == reference_id), None)
    if (
        arriving is None
        or arriving.application_kind != "object"
        or r2v_object_placement(arriving.semantic_slot).hands
    ):
        return tuple(layers)
    present = [layer for layer in layers if layer.id != reference_id]
    if not {"left", "right"} <= (grips | _occupied_hands(present)):
        return tuple(layers)
    holder = next(
        (
            layer
            for layer in present
            if layer.application_kind == "object"
            and r2v_slot_occupied_hands(layer.semantic_slot) - spoken_for
        ),
        None,
    )
    if holder is None:
        return tuple(layers)
    freed = r2v_slot_occupied_hands(holder.semantic_slot) - spoken_for
    side = "left" if "left" in freed else next(iter(freed))
    moved = R2VReferenceLayer(arriving.reference, f"{side}-hand")
    return tuple(
        moved if layer.id == reference_id else layer
        for layer in layers
        if layer.id != holder.id
    )


def _index_ordered_hands(
    layers: Sequence[R2VReferenceLayer],
    reference_id: str,
    *,
    requested_ids: Collection[str] = (),
    grips: frozenset[str] = frozenset(),
) -> tuple[R2VReferenceLayer, ...]:
    """Assign two ordinary hand-held objects by image index (earlier in left, later in right), passing
    a right-hand survivor to the left in place (`_hand_passed_ids`) when an automatic newcomer
    arrives unless the hand was explicitly named or is held by `grips`."""

    objects = [layer for layer in layers if layer.application_kind == "object"]
    held = [layer for layer in objects if layer.semantic_slot in _INDEX_HAND_ORDER]
    if (
        len(held) != 2
        or grips
        or any(
            r2v_slot_occupied_hands(layer.semantic_slot)
            for layer in objects
            if layer not in held
        )
    ):
        return tuple(layers)
    earlier, later = held
    if (
        later.id != reference_id
        or earlier.id in requested_ids
        or (earlier.semantic_slot, later.semantic_slot) != ("right-hand", "left-hand")
    ):
        return tuple(layers)
    relabelled = {
        earlier.id: R2VReferenceLayer(earlier.reference, "left-hand"),
        later.id: R2VReferenceLayer(later.reference, "right-hand"),
    }
    return tuple(relabelled.get(layer.id, layer) for layer in layers)


def _hand_passed_ids(
    base: Sequence[R2VReferenceLayer],
    target: Sequence[R2VReferenceLayer],
    reasserted: Collection[str],
) -> frozenset[str]:
    """Return IDs of surviving objects passed between hands in place without wire queue pop/append,
    riding on a boundary where a hand is freed or filled."""

    base_by_id = {layer.id: layer for layer in base}
    target_by_id = {layer.id: layer for layer in target}
    leaving = [
        layer
        for layer in base
        if layer.id not in target_by_id and layer.application_kind == "object"
    ]
    arriving = [
        layer
        for layer in target
        if layer.id not in base_by_id and layer.application_kind == "object"
    ]
    passed = set()
    for layer in target:
        before = base_by_id.get(layer.id)
        if (
            before is None
            or layer.id in reasserted
            or before.reference != layer.reference
            or {before.semantic_slot, layer.semantic_slot} != set(_INDEX_HAND_ORDER)
        ):
            continue
        origin = before.semantic_slot.split("-", 1)[0]
        destination = layer.semantic_slot.split("-", 1)[0]
        staying = [
            other for other in base if other.id in target_by_id and other.id != layer.id
        ]
        if destination in _occupied_hands(staying):
            continue
        if destination in _occupied_hands(leaving) or origin in _occupied_hands(
            arriving
        ):
            passed.add(layer.id)
    return frozenset(passed)


def plan_r2v_serial_boundaries(
    snapshot: R2VReferenceQueueSnapshot,
    plan: R2VQueueMutationPlan,
) -> tuple[R2VSerialBoundary, ...]:
    """Plan a queue transition as one wire mutation per boundary, pairing each eviction with a re-entry
    that records the vacated slot."""

    if not isinstance(snapshot, R2VReferenceQueueSnapshot):
        raise TypeError("snapshot must be an R2VReferenceQueueSnapshot")
    if not isinstance(plan, R2VQueueMutationPlan):
        raise TypeError("plan must be an R2VQueueMutationPlan")
    incoming = {layer.id: layer for layer in plan.next_layers}
    unspent = [
        mutation.reference.id
        for mutation in plan.mutations
        if mutation.action != "pop" and mutation.reference is not None
    ]
    released = _released_reference_ids(snapshot, plan)
    replacement_sources = {
        replacement.previous_reference_id for replacement in plan.reference_replacements
    }
    departing = {
        layer.id for layer in snapshot.layers if layer.application_kind == "object"
    } & (set(plan.removed_reference_ids) - incoming.keys() - replacement_sources)
    ordered = _vacancy_first(plan.mutations, incoming, snapshot.layers)
    pops = [mutation for mutation in ordered if mutation.action == "pop"]
    held_over_pops = [
        index
        for index, mutation in enumerate(pops)
        if str(mutation.reference_id) not in released | departing
    ]
    if held_over_pops and any(
        str(mutation.reference_id) in released for mutation in pops[held_over_pops[0] :]
    ):
        pops = [
            *(mutation for mutation in pops if str(mutation.reference_id) in released),
            *(
                mutation
                for mutation in pops
                if str(mutation.reference_id) not in released
            ),
        ]
    layers = list(snapshot.layers)
    Step = tuple[
        tuple[R2VReferenceLayer, ...], str, tuple[R2VReferenceLayer, ...], bool, bool
    ]
    steps: list[Step] = []
    mutated = {
        mutation.reference.id
        if mutation.reference is not None
        else str(mutation.reference_id)
        for mutation in plan.mutations
    }
    base_by_id = {layer.id: layer for layer in snapshot.layers}
    passes = {
        layer.id: layer
        for layer in plan.next_layers
        if layer.id in base_by_id
        and layer.id not in mutated
        and layer != base_by_id[layer.id]
    }

    def hand_over(
        leaving: Sequence[R2VReferenceLayer] = (),
        arriving: R2VReferenceLayer | None = None,
    ) -> None:
        freed = _occupied_hands(leaving)
        taken = _occupied_hands((arriving,) if arriving is not None else ())
        for index, layer in enumerate(layers):
            passed = passes.get(layer.id)
            if passed is None or passed == layer:
                continue
            destination = r2v_slot_occupied_hands(passed.semantic_slot)
            others = [other for other in layers if other.id != layer.id]
            if destination & _occupied_hands(others):
                continue
            if (
                destination & freed
                or r2v_slot_occupied_hands(layer.semantic_slot) & taken
            ):
                layers[index] = passed

    def enter(reference_id: str, vacated: tuple[R2VReferenceLayer, ...]) -> None:
        hand_over(arriving=incoming[reference_id])
        layers.append(incoming[reference_id])
        steps.append((tuple(layers), reference_id, vacated, False, True))

    for mutation in pops:
        reference_id = str(mutation.reference_id)
        leaving = tuple(layer for layer in layers if layer.id == reference_id)
        layers[:] = [layer for layer in layers if layer.id != reference_id]
        hand_over(leaving=leaving)
        steps.append(
            (
                tuple(layers),
                reference_id,
                (),
                bool(unspent) and reference_id not in released,
                False,
            )
        )
        arriving = incoming.get(reference_id)
        blocked = arriving is not None and any(
            r2v_object_slots_conflict(
                layer.semantic_slot or "", arriving.semantic_slot or ""
            )
            for layer in layers
        )
        if reference_id in unspent and not blocked:
            unspent.remove(reference_id)
            enter(reference_id, leaving)
    for reference_id in unspent:
        enter(reference_id, ())

    reasserted = frozenset(plan.reasserted_reference_ids)
    reentries = {
        reference_id: index
        for index, (_target, reference_id, _vacated, _continues, entry) in enumerate(
            steps
        )
        if entry
    }
    popped_at = {
        reference_id: index
        for index, (_target, reference_id, _vacated, _continues, entry) in enumerate(
            steps
        )
        if not entry and reference_id in reentries
    }
    return tuple(
        R2VSerialBoundary(
            target_layers=target,
            reference_ids=(reference_id,),
            vacated_layers=vacated,
            instruction_continues=continues
            or any(
                popped <= index < reentries[popped_id]
                for popped_id, popped in popped_at.items()
            )
            or (
                index < len(steps) - 1
                and any(
                    old.application_kind in {"background", "garment"}
                    and old.id not in released
                    and not any(
                        old.semantic_slot == current.semantic_slot for current in target
                    )
                    for old in snapshot.layers
                )
            ),
            reasserted_ids=(
                (reference_id,)
                if reference_id in reasserted
                and any(layer.id == reference_id for layer in target)
                else ()
            ),
            reference_replacements=tuple(
                replacement
                for replacement in plan.reference_replacements
                if reference_id
                in (replacement.previous_reference_id, replacement.reference_id)
            ),
            departing_reference_ids=(reference_id,)
            if reference_id in departing
            else (),
            current_body_prompt=plan.settled_prompt
            if index == len(steps) - 1
            else None,
        )
        for index, (target, reference_id, vacated, continues, _entry) in enumerate(
            steps
        )
    )


def r2v_boundary_target_snapshot(
    snapshot: R2VReferenceQueueSnapshot,
    plan: R2VQueueMutationPlan,
) -> R2VReferenceQueueSnapshot:
    """Return the committed queue snapshot expected after `plan`'s boundary ACK for planning subsequent
    serial steps."""

    return _snapshot_with(
        snapshot,
        revision=snapshot.revision + 1,
        layers=plan.next_layers,
        accessory_feedback=plan.accessory_feedback,
        held_over_layers=tuple(
            layer
            for layer in plan.previous_layers
            if layer.id in plan.held_over_reference_ids
        ),
        current_body_prompt=plan.settled_prompt,
    )


def preflight_r2v_serial_boundaries(
    snapshot: R2VReferenceQueueSnapshot,
    steps: Sequence[R2VSerialBoundary],
) -> tuple[R2VQueueMutationPlan, ...]:
    """Plan every serial step against its predicted queue before the first is sent."""

    if not isinstance(snapshot, R2VReferenceQueueSnapshot):
        raise TypeError("snapshot must be an R2VReferenceQueueSnapshot")
    plans: list[R2VQueueMutationPlan] = []
    current = snapshot
    for step in steps:
        plan = plan_r2v_target_snapshot(
            current,
            step.target_layers,
            vacated_layers=step.vacated_layers,
            instruction_continues=step.instruction_continues,
            reasserted_ids=step.reasserted_ids,
            reference_replacements=step.reference_replacements,
            departing_reference_ids=step.departing_reference_ids,
            current_body_prompt=step.current_body_prompt,
        )
        plans.append(plan)
        current = r2v_boundary_target_snapshot(current, plan)
    return tuple(plans)


def build_r2v_stateless_boundary(
    snapshot: R2VReferenceQueueSnapshot,
    target_layers: Sequence[R2VReferenceLayer],
    prompt_input: R2VBoundaryPromptInput,
    *,
    speech_phase: SpeechPromptPhase | str,
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
) -> R2VStatelessBoundaryPlan:
    """Build one complete boundary while storing no live-id state in Director."""

    caption_window_seconds = validate_caption_window_seconds(caption_window_seconds)
    if not isinstance(prompt_input, R2VBoundaryPromptInput):
        raise TypeError("prompt_input must be an R2VBoundaryPromptInput")
    queue_plan = plan_r2v_target_snapshot(snapshot, target_layers)
    target_snapshot = _snapshot_with(
        snapshot,
        revision=queue_plan.base_revision + bool(queue_plan.mutations),
        layers=queue_plan.next_layers,
        accessory_feedback=queue_plan.accessory_feedback,
        held_over_layers=(),
        current_body_prompt=None,
        retired_props=(),
    )
    if prompt_input.mode == "provided":
        assert prompt_input.model_prompt is not None
        return R2VStatelessBoundaryPlan(
            queue_plan=queue_plan,
            target_snapshot=target_snapshot,
            prompt_input=prompt_input,
            model_prompt=dict(prompt_input.model_prompt),
        )

    deferred = None
    if queue_plan.mutations:
        model_prompt = encode_r2v_queue_prompt(
            queue_plan,
            speech_phase=speech_phase,
            transition=True,
            prompt_format="markdown",
            caption_profile=caption_profile,
            caption_window_seconds=caption_window_seconds,
            input_aspect_ratio=input_aspect_ratio,
        )
        if prompt_input.action_prompt is not None:
            deferred = target_snapshot.compose_turn_prompt(
                prompt_input.action_prompt,
            )
    else:
        if prompt_input.action_prompt is not None:
            caption_window_seconds = _default_caption_window_seconds(
                prompt_input.action_prompt, caption_window_seconds
            )
            action_prompt = target_snapshot.compose_turn_prompt(
                prompt_input.action_prompt,
            )
            model_prompt = _encode_snapshot_prompt(
                target_snapshot,
                action_prompt,
                speech_phase=speech_phase,
                caption_profile=caption_profile,
                caption_window_seconds=caption_window_seconds,
                input_aspect_ratio=input_aspect_ratio,
            )
        else:
            model_prompt = encode_r2v_queue_prompt(
                target_snapshot,
                speech_phase=speech_phase,
                prompt_format="markdown",
                caption_profile=caption_profile,
                caption_window_seconds=caption_window_seconds,
                input_aspect_ratio=input_aspect_ratio,
            )
    return R2VStatelessBoundaryPlan(
        queue_plan=queue_plan,
        target_snapshot=target_snapshot,
        prompt_input=prompt_input,
        model_prompt=model_prompt,
        deferred_action_prompt=deferred,
    )


class R2VReferenceQueueState:
    """Own the active reference queue and its one combined visual baseline."""

    def __init__(
        self,
        initial_baseline: Mapping[str, object] | str,
        *,
        max_size: int = MAX_ACTIVE_R2V_REFERENCES,
        max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
        appearance_policy: AppearancePersistencePolicy | None = None,
        adaptive_hand_placement: bool = False,
        reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
    ) -> None:
        max_size, max_held_objects = _validate_queue_limits(max_size, max_held_objects)
        if not isinstance(adaptive_hand_placement, bool):
            raise TypeError("adaptive_hand_placement must be bool")
        self._adaptive_hand_placement = adaptive_hand_placement
        self._reference_main_cache_policy = validate_r2v_main_cache_policy(
            reference_main_cache_policy
        )
        neutral_state = R2VResolvedBaselineState(
            initial_baseline, preserve_subject_roles=True
        )
        self._initial_prompt = neutral_state.prompt()
        self._max_size = max_size
        self._max_held_objects = max_held_objects
        self._appearance_policy = appearance_policy or AppearancePersistencePolicy()
        if not isinstance(self._appearance_policy, AppearancePersistencePolicy):
            raise TypeError("appearance_policy must be an AppearancePersistencePolicy")
        self._layers: tuple[R2VReferenceLayer, ...] = ()
        self._held_over_layers: tuple[R2VReferenceLayer, ...] = ()
        self._accessory_feedback = AccessoryFeedback()
        self._posture_state = BodyPostureState()
        self._active_prompt = dict(self._initial_prompt)
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def posture_state(self) -> BodyPostureState:
        return self._posture_state

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def max_held_objects(self) -> int:
        return self._max_held_objects

    @property
    def layers(self) -> tuple[R2VReferenceLayer, ...]:
        return self._layers

    @property
    def reference_ids(self) -> tuple[str, ...]:
        return tuple(layer.id for layer in self._layers)

    @property
    def accessory_feedback(self) -> AccessoryFeedback:
        return self._accessory_feedback

    @property
    def appearance_policy(self) -> AppearancePersistencePolicy:
        return self._appearance_policy

    def prompt(self) -> dict[str, str]:
        prompt = dict(self._active_prompt)
        if "Subject" in prompt:
            prompt["Subject"] = clean_subject_roles(prompt["Subject"])
        return prompt

    def snapshot(self) -> R2VReferenceQueueSnapshot:
        return R2VReferenceQueueSnapshot(
            revision=self._revision,
            initial_prompt=dict(self._initial_prompt),
            active_prompt=dict(self._active_prompt),
            layers=self._layers,
            held_over_layers=self._held_over_layers,
            accessory_feedback=self._accessory_feedback,
            posture_state=self._posture_state,
            appearance_policy=self._appearance_policy,
            max_size=self._max_size,
            max_held_objects=self._max_held_objects,
            adaptive_hand_placement=self._adaptive_hand_placement,
            reference_main_cache_policy=self._reference_main_cache_policy,
        )

    @property
    def adaptive_hand_placement(self) -> bool:
        return self._adaptive_hand_placement

    def static_subject(self) -> str:
        return clean_subject_roles(self._active_prompt["Subject"])

    def compose_turn_prompt(
        self,
        prompt: Mapping[str, object],
    ) -> dict[str, str]:
        """Apply the active queue to one ordinary Recap turn document."""

        return self.snapshot().compose_turn_prompt(prompt)

    def stage_context(
        self,
        stage: Literal["subject", "performance", "item"],
        *,
        maintain_active_objects: bool = False,
    ) -> str:
        """Return ordered active-layer contracts for one Recap generation stage."""

        return self.snapshot().stage_context(
            stage, maintain_active_objects=maintain_active_objects
        )

    def multimodal_description(self) -> str:
        return compose_r2v_queue_multimodal_description(
            self._initial_prompt,
            self._layers,
            accessory_feedback=self._accessory_feedback,
        )

    def set_accessory_feedback(self, feedback: AccessoryFeedback) -> None:
        if not isinstance(feedback, AccessoryFeedback):
            raise TypeError("feedback must be an AccessoryFeedback")
        self._accessory_feedback = feedback
        self._rebuild_active_prompt()

    def _rebuild_active_prompt(self) -> None:
        prompt = _compose_r2v_queue_baseline(
            _with_requested_free_hand_rest(self._initial_prompt, self._active_prompt),
            self._layers,
            accessory_feedback=self._accessory_feedback,
            held_over_layers=self._held_over_layers,
            adaptive_hand_placement=self._adaptive_hand_placement,
        )
        self._active_prompt = ordered_prompt(
            transform_prompt_subject_roles(
                prompt, lambda plain: apply_body_posture(plain, self._posture_state)
            )
        )

    def commit_posture_state(self, posture_state: BodyPostureState) -> None:
        """Commit the current whole-body posture state across this queue revision, separate from
        wearable accessory slots."""

        if not isinstance(posture_state, BodyPostureState):
            raise TypeError("posture_state must be a BodyPostureState")
        if posture_state == self._posture_state:
            return
        self._posture_state = posture_state
        self._rebuild_active_prompt()

    def plan_append(
        self,
        reference: R2VReference,
        *,
        semantic_slot: str | None = None,
    ) -> R2VQueueMutationPlan:
        if not isinstance(reference, R2VReference):
            raise TypeError("reference must be an R2VReference")
        if reference.id in self.reference_ids:
            raise ValueError(
                f"reference.append cannot reuse active reference id {reference.id!r}; pop it first"
            )
        layer = R2VReferenceLayer(
            reference=reference,
            semantic_slot=semantic_slot
            or _infer_attached_slot(
                reference,
                active_layers=self._layers,
                max_held_objects=self._max_held_objects,
                baseline_prompt=self._initial_prompt,
                adaptive_hand_placement=self._adaptive_hand_placement,
            ),
        )
        return plan_r2v_target_snapshot(
            self.snapshot(),
            _attached_layers(
                self._layers,
                layer,
                max_size=self._max_size,
                max_held_objects=self._max_held_objects,
            ),
        )

    def plan_pop(self, reference_id: str) -> R2VQueueMutationPlan:
        normalized = str(reference_id or "").strip()
        if not normalized:
            raise ValueError("reference_id cannot be blank")
        if normalized not in self.reference_ids:
            raise ValueError(
                f"reference.pop cannot remove inactive reference id {normalized!r}"
            )
        next_layers = tuple(layer for layer in self._layers if layer.id != normalized)
        return plan_r2v_target_snapshot(self.snapshot(), next_layers)

    def plan_replace(
        self,
        reference: R2VReference,
        *,
        replaces: str,
        semantic_slot: str | None = None,
    ) -> R2VQueueMutationPlan:
        """Plan an in-place image replacement for an existing reference while preserving its current
        placement slot."""

        if not isinstance(reference, R2VReference):
            raise TypeError("reference must be an R2VReference")
        superseded = str(replaces or "").strip()
        if not superseded:
            raise ValueError("replaces cannot be blank")
        if superseded not in self.reference_ids:
            raise ValueError(
                f"reference.replace cannot supersede inactive reference id {superseded!r}"
            )
        if reference.id != superseded and reference.id in self.reference_ids:
            raise ValueError(
                f"reference.replace cannot reuse active reference id {reference.id!r}"
            )
        vacated = next(
            layer.semantic_slot for layer in self._layers if layer.id == superseded
        )
        incoming = R2VReferenceLayer(
            reference=reference,
            semantic_slot=semantic_slot or vacated,
        )
        survivors = tuple(layer for layer in self._layers if layer.id != superseded)
        return plan_r2v_target_snapshot(
            self.snapshot(),
            (*survivors, incoming),
            reference_replacements=(
                R2VReferenceReplacement(superseded, reference.id, vacated),
            )
            if reference.id != superseded
            else (),
        )

    def plan_replace_all(
        self,
        reference: R2VReference,
        *,
        semantic_slot: str | None = None,
    ) -> R2VQueueMutationPlan:
        """Compatibility plan for legacy set: pop all then append one."""

        if not isinstance(reference, R2VReference):
            raise TypeError("reference must be an R2VReference")
        layer = R2VReferenceLayer(
            reference=reference,
            semantic_slot=semantic_slot
            or infer_r2v_semantic_slot(
                reference,
                max_held_objects=self._max_held_objects,
                baseline_prompt=self._initial_prompt,
                adaptive_hand_placement=self._adaptive_hand_placement,
            ),
        )
        return plan_r2v_target_snapshot(self.snapshot(), (layer,))

    def plan_pop_all(self) -> R2VQueueMutationPlan:
        """Compatibility plan for legacy clear: pop every active reference."""

        return plan_r2v_target_snapshot(self.snapshot(), ())

    def validate_plan(self, plan: R2VQueueMutationPlan) -> None:
        if not isinstance(plan, R2VQueueMutationPlan):
            raise TypeError("plan must be an R2VQueueMutationPlan")
        validate_r2v_main_cache_policy(plan.main_cache_policy)
        if plan.base_revision != self._revision:
            raise ValueError(
                "stale R2V queue plan: "
                f"expected revision {self._revision}, got {plan.base_revision}"
            )
        appended_layers = tuple(
            layer for layer in plan.next_layers if layer.id not in self.reference_ids
        )
        target_ids = {layer.id for layer in plan.next_layers}
        expected_feedback = _feedback_for_queue_wearables(
            self._accessory_feedback,
            appended_layers=appended_layers,
            removed_layers=tuple(
                layer for layer in self.layers if layer.id not in target_ids
            ),
            target_layers=plan.next_layers,
        )
        if plan.accessory_feedback != expected_feedback:
            raise ValueError("stale R2V queue plan: accessory state changed")

    def commit(
        self,
        plan: R2VQueueMutationPlan,
        acknowledgement: R2VQueueAcknowledgement,
    ) -> int:
        self.validate_plan(plan)
        if not isinstance(acknowledgement, R2VQueueAcknowledgement):
            raise TypeError("acknowledgement must be an R2VQueueAcknowledgement")
        expected_revision = self._revision + 1
        if acknowledgement.queue_revision != expected_revision:
            raise ValueError(
                "R2V queue ACK revision mismatch: "
                f"expected {expected_revision}, got {acknowledgement.queue_revision}"
            )
        if acknowledgement.active_reference_ids != plan.expected_reference_ids:
            raise ValueError(
                "R2V queue ACK active ids mismatch: "
                f"expected {plan.expected_reference_ids!r}, "
                f"got {acknowledgement.active_reference_ids!r}"
            )
        if set(acknowledgement.evicted_reference_ids) != set(
            plan.removed_reference_ids
        ):
            raise ValueError(
                "R2V queue ACK removed ids mismatch: "
                f"expected {plan.removed_reference_ids!r}, "
                f"got {acknowledgement.evicted_reference_ids!r}"
            )
        self._layers = plan.next_layers
        self._held_over_layers = tuple(
            layer
            for layer in plan.previous_layers
            if layer.id in plan.held_over_reference_ids
        )
        self._accessory_feedback = plan.accessory_feedback
        settled = plan.settled_prompt
        if (
            plan.settled_before_posture is not None
            and plan.planned_posture_state is not None
            and plan.planned_posture_state != self._posture_state
        ):
            settled = ordered_prompt(
                transform_prompt_subject_roles(
                    plan.settled_before_posture,
                    lambda plain: apply_body_posture(plain, self._posture_state),
                )
            )
        self._active_prompt = {
            key: value
            for key, value in settled.items()
            if key not in ("_expression_requested", "_interface_op")
        }
        self._revision = acknowledgement.queue_revision
        return self._revision


def _explicit_replaced_garment_slot(
    intent_text: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str | None:
    target_text = ""
    for pattern in _REPLACED_ENTITY_PATTERNS:
        match = pattern.search(intent_text)
        if match is not None:
            target_text = match.group("target").strip()
            break
    if not target_text:
        return None
    slot_patterns = {
        "footwear": _FOOTWEAR_RE,
        "full-body-garment": _FULL_BODY_GARMENT_RE,
        "lower-body-garment": _LOWER_GARMENT_RE,
        "upper-body-garment": _UPPER_GARMENT_RE,
        "headwear": _HEADWEAR_RE,
        "shoulder-carry": _BAG_RE,
        "apron": _APRON_RE,
        "outerwear": _OUTERWEAR_RE,
        **dict(_ACCESSORY_SLOT_PATTERNS),
    }
    matches = {
        layer.semantic_slot
        for layer in active_layers
        if layer.application_kind == "garment"
        and (pattern := slot_patterns.get(layer.semantic_slot)) is not None
        and pattern.search(target_text)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def trim_r2v_held_objects(
    layers: Sequence[R2VReferenceLayer],
    *,
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
    protected_ids: Collection[str] = (),
) -> tuple[R2VReferenceLayer, ...]:
    """Evict the oldest held objects in FIFO order until `layers` fits within the held-object capacity
    limit."""

    protected = frozenset(protected_ids)
    remaining = list(layers)
    while (
        sum(layer.application_kind == "object" for layer in remaining)
        > max_held_objects
    ):
        evictable = next(
            (
                index
                for index, layer in enumerate(remaining)
                if layer.application_kind == "object" and layer.id not in protected
            ),
            None,
        )
        if evictable is None:
            break
        remaining.pop(evictable)
    return tuple(remaining)


def names_held_object_destination(speech: str) -> bool:
    """Return True when the utterance repositions a held object to a named hand or head destination
    rather than removing or replacing it."""

    text = _NEGATED_PLACEMENT_RE.sub(" ", r2v_intent_text(speech))
    if _OBJECT_DISCARD_RE.search(text):
        return False
    if (
        LOWERED_PLACEMENT_RE.search(text)
        or _OBJECT_ON_SURFACE_RE.search(text)
        or PICK_UP_PLACEMENT_RE.search(text)
    ):
        return True
    if _resolved_speech_slot(text) is not None:
        return True
    return any(
        pattern.search(text)
        for pattern in (
            _MOVE_TO_LEFT_HAND_RE,
            _MOVE_TO_RIGHT_HAND_RE,
            SWAP_HAND_PLACEMENT_RE,
            HEAD_TOP_PLACEMENT_RE,
            RAISED_OVERHEAD_PLACEMENT_RE,
            _BOTH_HANDS_RE,
            CHEST_CENTER_PLACEMENT_RE,
            _HAND_HELD_PLACEMENT_RE,
            _HAND_PREPOSITION_DESTINATION_RE,
            *_TABLE_PLACEMENT_PATTERNS,
        )
    )


def _occupied_object_hands(
    layers: Iterable[R2VReferenceLayer],
    *,
    excluding_slot: str | None = None,
) -> frozenset[str]:
    """ Return a frozenset of hands occupied by object layers, optionally excluding a specified
    semantic slot."""

    hands: set[str] = set()
    for layer in layers:
        if layer.application_kind != "object":
            continue
        if excluding_slot is not None and layer.semantic_slot == excluding_slot:
            continue
        hands.update(r2v_slot_occupied_hands(layer.semantic_slot))
    return frozenset(hands)


def _snapshot_with(
    snapshot: R2VReferenceQueueSnapshot, /, **updates: object
) -> R2VReferenceQueueSnapshot:
    """ Rebuild a queue snapshot with explicit keyword overrides and recompute its active prompt via
    build_r2v_queue_snapshot."""

    fields = dict(
        revision=snapshot.revision,
        layers=snapshot.layers,
        accessory_feedback=snapshot.accessory_feedback,
        posture_state=snapshot.posture_state,
        appearance_policy=snapshot.appearance_policy,
        held_over_layers=snapshot.held_over_layers,
        max_size=snapshot.max_size,
        max_held_objects=snapshot.max_held_objects,
        stable_scene=snapshot.stable_scene,
        current_body_prompt=snapshot.active_prompt,
        adaptive_hand_placement=snapshot.adaptive_hand_placement,
        reference_main_cache_policy=snapshot.reference_main_cache_policy,
        retired_props=snapshot.retired_props,
    )
    fields.update(updates)
    return build_r2v_queue_snapshot(snapshot.initial_prompt, **fields)


def _swapped_hand_slot(
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Resolve "use the other hand" against the slot the object occupies now."""

    if current_slot == "left-hand":
        return "right-hand"
    if current_slot == "right-hand":
        return "left-hand"
    if current_slot == "left-hand-overhead":
        return "right-hand-overhead"
    if current_slot == "right-hand-overhead":
        return "left-hand-overhead"
    return _free_hand_slot(current_slot, active_layers)


def _free_hand_slot(
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
    *,
    overhead: bool = False,
) -> str:
    """Return an unoccupied hand slot, preferring the left hand when both are free."""

    occupied = _occupied_object_hands(active_layers, excluding_slot=current_slot)
    side = "right" if "left" in occupied and "right" not in occupied else "left"
    return f"{side}-hand-overhead" if overhead else f"{side}-hand"


def _lowered_hand_slot(
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Return the ordinary hand slot for lowering an object, keeping its current arm if held on one or
    picking a free hand otherwise."""

    if current_slot.startswith("left-"):
        return "left-hand"
    if current_slot.startswith("right-"):
        return "right-hand"
    return _free_hand_slot(current_slot, active_layers)


def _raised_hand_slot(
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Raise the object with the hand already holding it, or with a free one."""

    if current_slot in ("left-hand", "left-hand-overhead"):
        return "left-hand-overhead"
    if current_slot in ("right-hand", "right-hand-overhead"):
        return "right-hand-overhead"
    return _free_hand_slot(current_slot, active_layers, overhead=True)


def _placement_side(
    intent: str,
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Pick which side a request that never named one should land on."""

    left = bool(_LEFT_SIDE_RE.search(intent))
    right = bool(_RIGHT_SIDE_RE.search(intent))
    if left != right:
        return "left" if left else "right"
    held = r2v_slot_occupied_hands(current_slot)
    if len(held) == 1:
        return next(iter(held))
    return _free_hand_slot(current_slot, active_layers).split("-", 1)[0]


_SHARED_HAND_PLACEMENTS = {"hands": "chest", "behind-back": "behind-back"}


def _shared_hand_slot(
    slot: str,
    intent: str,
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Resolve a both-hands destination to a single free arm when the other hand is occupied."""

    suffix = _SHARED_HAND_PLACEMENTS.get(slot)
    if suffix is None:
        return slot
    occupied = _occupied_object_hands(active_layers, excluding_slot=current_slot)
    if not occupied or {"left", "right"} <= occupied:
        return slot
    side = _placement_side(intent, current_slot, active_layers)
    if side in occupied:
        side = "right" if side == "left" else "left"
    return f"{side}-{suffix}"


def _resolved_slot_on_a_free_side(
    slot: str,
    intent: str,
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Shift a learned one-handed placement to the opposite side when the speaker named no side and the
    original hand is occupied."""

    if _LEFT_SIDE_RE.search(intent) or _RIGHT_SIDE_RE.search(intent):
        return slot
    mirrored = r2v_mirrored_placement(slot)
    if mirrored is None:
        return slot
    occupied = _occupied_object_hands(active_layers, excluding_slot=current_slot)
    if not r2v_slot_occupied_hands(slot) & occupied or mirrored.hands & occupied:
        return slot
    return register_r2v_object_placement(mirrored).slot


def _table_named_slot(
    intent: str,
    current_slot: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str | None:
    """Match the placements that declare their own pattern in the table."""

    resolved = _resolved_speech_slot(intent)
    if resolved is not None:
        return _resolved_slot_on_a_free_side(
            resolved, intent, current_slot, active_layers
        )
    for sided in _SIDED_OBJECT_PLACEMENTS:
        if sided.pattern is not None and sided.pattern.search(intent):
            side = _placement_side(intent, current_slot, active_layers)
            return f"{side}-{sided.suffix}"
    for placement in _UNSIDED_OBJECT_PLACEMENTS:
        if placement.pattern is not None and placement.pattern.search(intent):
            return _shared_hand_slot(
                placement.slot, intent, current_slot, active_layers
            )
    return None


def _placement_without_unchanged_hand_clauses(text: str) -> str:
    """An independent hand staying put does not place the reference in that hand."""

    if _UNRESOLVED_HAND_ANAPHOR_RE.search(text):
        return text
    clauses = [
        clause.strip(" .!?;,:")
        for sentence in re.split(r"\.\s+", text)
        for part in _CLAUSE_SPLIT_RE.split(sentence)
        for clause in _KEPT_REFERENCE_CLAUSE_SPLIT_RE.split(part)
        if clause.strip(" .!?;,:")
    ]
    kept = []
    removed = False
    for index, clause in enumerate(clauses):
        continuation = clauses[index + 1] if index + 1 < len(clauses) else ""
        if _UNCHANGED_HAND_CLAUSE_RE.fullmatch(clause) and (
            not continuation or _INDEPENDENT_HAND_CLAUSE_RE.search(continuation)
        ):
            removed = True
        else:
            kept.append(clause)
    return "; ".join(kept) if removed else text


def _named_held_object_slot(
    text: str,
    *,
    current_slot: str | None = None,
    active_layers: Sequence[R2VReferenceLayer] = (),
    allow_swap: bool = True,
    allow_both_hands: bool = True,
) -> str | None:
    """Return a named held-object destination, or None when the text is silent."""

    intent = _NEGATED_PLACEMENT_RE.sub(
        " ", _placement_without_unchanged_hand_clauses(r2v_intent_text(text))
    )
    if not intent.strip():
        return None
    normalized_current = str(current_slot or "").strip().lower().replace("_", "-")
    coming_down = bool(
        LOWERED_PLACEMENT_RE.search(intent) and not _OBJECT_ON_SURFACE_RE.search(intent)
    )
    picked_up = bool(PICK_UP_PLACEMENT_RE.search(intent))
    if coming_down or picked_up:
        intent = _PLACEMENT_SOURCE_RE.sub(" ", intent)
    supported_crown = requested_r2v_head_support(intent)
    if supported_crown is not None:
        return supported_crown
    tabled = _table_named_slot(intent, normalized_current, active_layers)
    if tabled is not None:
        return tabled
    raised = bool(RAISED_OVERHEAD_PLACEMENT_RE.search(intent))
    if _MOVE_TO_LEFT_HAND_RE.search(intent):
        return "left-hand-overhead" if raised else "left-hand"
    if _MOVE_TO_RIGHT_HAND_RE.search(intent):
        return "right-hand-overhead" if raised else "right-hand"
    if raised:
        if _LEFT_HAND_RE.search(intent):
            return "left-hand-overhead"
        if _RIGHT_HAND_RE.search(intent):
            return "right-hand-overhead"
        return _raised_hand_slot(normalized_current, active_layers)
    if HEAD_TOP_PLACEMENT_RE.search(intent):
        return "head-top"
    if allow_both_hands and _BOTH_HANDS_RE.search(intent):
        return "hands"
    if allow_swap and SWAP_HAND_PLACEMENT_RE.search(intent):
        return _swapped_hand_slot(normalized_current, active_layers)
    if _LEFT_HAND_RE.search(intent):
        return "left-hand"
    if _RIGHT_HAND_RE.search(intent):
        return "right-hand"
    if allow_both_hands and CHEST_CENTER_PLACEMENT_RE.search(intent):
        return _shared_hand_slot("hands", intent, normalized_current, active_layers)
    if _HAND_HELD_PLACEMENT_RE.search(intent):
        if normalized_current in ("left-hand", "right-hand"):
            return normalized_current
        return _free_hand_slot(normalized_current, active_layers)
    if coming_down or picked_up:
        return _lowered_hand_slot(normalized_current, active_layers)
    return None


def _native_prop_hands(
    baseline_prompt: Mapping[str, object],
    *,
    camera_hands: frozenset[str],
) -> frozenset[str]:
    """Hands the first frame's own props hold, excluding a filming grip."""

    return (
        frozenset().union(
            frozenset(),
            *(prop.hands for prop in r2v_native_held_props(baseline_prompt)),
        )
        - camera_hands
    )


def _adaptive_hand_slot(
    baseline_prompt: Mapping[str, object],
    *,
    camera_hands: frozenset[str],
    objects: Sequence[R2VReferenceLayer],
) -> str | None:
    """Select a free hand slot for a new object based on first-frame props: prefers an unoccupied hand,
    falls back to the right hand (unless holding the camera) by setting its native prop aside, or
    returns `None` if reference objects occupy all candidate hands."""

    reference_hands = _occupied_hands(objects)
    native_hands = _native_prop_hands(baseline_prompt, camera_hands=camera_hands)
    for side in ("left", "right"):
        if side in camera_hands or side in reference_hands or side in native_hands:
            continue
        return f"{side}-hand"
    for side in ("left", "right"):
        if side in camera_hands or side in reference_hands:
            continue
        return f"{side}-hand"
    return None


def _native_props_set_aside(
    prompt: Mapping[str, object],
    objects: Sequence[R2VReferenceLayer],
) -> tuple[R2VNativeProp, ...]:
    """First-frame props whose hand a reference object now holds."""

    taken = _occupied_hands(objects)
    return tuple(prop for prop in r2v_native_held_props(prompt) if prop.hands & taken)


def _set_aside_sentence(prop: R2VNativeProp) -> str:
    """Build a sentence placing a displaced first-frame prop onto the nearest surface beside the
    subject so it remains visible."""

    held = _HELD_PROP_NOUN_RE.search(prop.sentence)
    noun = held.group("noun").strip() if held else "the object it was holding"
    noun = re.sub(r"^(?:a|an|the|her|his|their|its)\s+", "", noun, flags=re.I)
    return (
        f"The {noun} held in the first frame is now set down on the nearest surface beside "
        "the subject, no longer held and still visible at natural scale."
    )


_NATIVE_PROP_SENTENCE_RE = re.compile(
    r"\s*The [^.]{1,80}? (?:held in the first frame is now set down|"
    r"from the first frame stays in the subject's)[^.]*\."
)


def _still_held_sentence(prop: R2VNativeProp) -> str:
    """Build an authority-block sentence keeping a first-frame prop in the named hand left free by a
    reference object."""

    held = _HELD_PROP_NOUN_RE.search(prop.sentence)
    noun = held.group("noun").strip() if held else "object"
    noun = re.sub(r"^(?:a|an|the|her|his|their|its)\s+", "", noun, flags=re.I)
    side = next(iter(prop.hands)) if len(prop.hands) == 1 else "other"
    return (
        f"The {noun} from the first frame stays in the subject's {side} hand, unchanged and "
        "visible, separate from every referenced object."
    )


GONE_PROP_SENTENCE_RE = re.compile(
    r"\s*The [^.]{1,80}? from the first frame is gone from the scene[^.]*\."
)


_GONE_BODY_NOUN = re.compile(
    r"^(?:(?:left|right|own)\s+)?(?:cheek|chin|jaw|forehead|temple|face|neck|head|"
    r"shoulder|arm|hand|palm|knee|leg|elbow|wrist|finger)s?$",
    re.I,
)


def _gone_prop_sentence(sentence: str) -> str:
    """State once that a first-frame prop no longer exists in the scene, and where it was."""

    held = _HELD_PROP_NOUN_RE.search(sentence)
    if not held:
        return ""
    noun = held.group("noun").strip()
    noun = re.sub(
        r"^(?:the\s+)?(?:handle|grip|shaft|neck|strap)\s+of\s+", "", noun, flags=re.I
    )
    noun = noun.split(" while ", 1)[0].strip(" ,")
    noun = re.sub(r"^(?:a|an|the|her|his|their|its)\s+", "", noun, flags=re.I)
    noun = re.sub(r"(?:\s+\w+(?:ed|ing))+$", "", noun)
    if not noun or _GONE_BODY_NOUN.match(noun):
        return ""
    return f"The {noun} from the first frame is gone from the scene."


_HELD_PROP_NOUN_RE = re.compile(
    r"\b(?:holds?|holding|carries|carrying|grips?|gripping|grasps?|grasping|clutches?|clutching|"
    r"cradles?|cradling)\s+(?P<noun>(?:(?:a|an|the|her|his|their|its)\s+)?"
    r"[\w' -]{1,60}?)(?=\s+(?:in|with|against|at|close|near|by)\b|[,.;]|$)",
    re.I,
)


def _camera_safe_unnamed_side(
    slot: str,
    intent: str,
    camera_hands: frozenset[str],
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """An unspecified side can use the free arm; an explicit side cannot change."""

    if not r2v_slot_occupied_hands(slot) & camera_hands or any(
        pattern.search(intent)
        for pattern in (
            _LEFT_SIDE_RE,
            _RIGHT_SIDE_RE,
            _BOTH_HANDS_RE,
            SWAP_HAND_PLACEMENT_RE,
        )
    ):
        return slot
    occupied = camera_hands.union(
        *(
            r2v_slot_occupied_hands(layer.semantic_slot)
            for layer in active_layers
            if layer.application_kind == "object"
        )
    )
    side, _, suffix = slot.partition("-")
    if side in {"left", "right"}:
        opposite = f"{'right' if side == 'left' else 'left'}-{suffix}"
        if (
            _is_carried_object_slot(opposite)
            and not r2v_slot_occupied_hands(opposite) & occupied
        ):
            return opposite
    mirrored = r2v_mirrored_placement(slot)
    if mirrored is not None and not mirrored.hands & occupied:
        return register_r2v_object_placement(mirrored).slot
    if slot in _SHARED_HAND_PLACEMENTS:
        for side in ("left", "right"):
            if side not in occupied:
                return f"{side}-{_SHARED_HAND_PLACEMENTS[slot]}"
    return slot


def _a_whole_body_look(description: str) -> bool:
    """Return whether a caption describes a full-body look: specific full-body garments (`dress`,
    `robe`) or combined upper-and-lower ensembles always qualify, while generic labels (`costume`,
    `outfit`) qualify only when no specific non-full-body piece is named."""

    if _FULL_BODY_GARMENT_SPECIFIC_RE.search(description):
        return True
    if not _FULL_BODY_GARMENT_RE.search(description):
        return False
    upper = _UPPER_GARMENT_RE.search(description) or _OUTERWEAR_RE.search(description)
    return bool(upper and _LOWER_GARMENT_RE.search(description))


def _kept_reference_clauses(
    reference: R2VReference,
    text: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> list[tuple[str, R2VReferenceLayer | None]]:
    """Return clauses of `text` paired with the single other held reference whose unchanged position
    they preserve without naming this reference or a transfer."""

    others = tuple(
        layer
        for layer in active_layers
        if layer.id != reference.id and layer.application_kind == "object"
    )
    if not others or not _KEPT_REFERENCE_RE.search(text):
        return [(text, None)]
    target = R2VReferenceLayer(
        reference, "left-hand"
    )
    clauses: list[tuple[str, R2VReferenceLayer | None]] = []
    for part in _CLAUSE_SPLIT_RE.split(text):
        for clause in _KEPT_REFERENCE_CLAUSE_SPLIT_RE.split(part):
            owners = [
                layer for layer in others if names_r2v_reference_entity(clause, layer)
            ]
            kept = (
                len(owners) == 1
                and _KEPT_REFERENCE_RE.search(clause)
                and not _KEPT_REFERENCE_EXCLUSION_RE.search(clause)
                and not _REFERENCE_HAND_TRANSFER_RE.search(clause)
                and not names_r2v_reference_entity(clause, target)
                and _named_held_object_slot(
                    clause, current_slot=owners[0].semantic_slot
                )
                == owners[0].semantic_slot
            )
            clauses.append((clause, owners[0] if kept else None))
    return clauses


def _placement_without_other_reference_holds(
    reference: R2VReference,
    text: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> str:
    """Strip clauses that merely preserve another reference's unchanged hold before inferring slots,
    keeping transfers, ambiguous owners, and clauses naming this reference."""

    text = str(text or "")
    clauses = _kept_reference_clauses(reference, text, active_layers)
    if all(kept is None for _clause, kept in clauses):
        return text
    return "; ".join(clause for clause, kept in clauses if kept is None)


def _kept_reference_ids(
    reference: R2VReference,
    text: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> tuple[str, ...]:
    """The other held references whose current hold the request explicitly keeps."""

    return tuple(
        kept.id
        for _clause, kept in _kept_reference_clauses(
            reference, str(text or ""), active_layers
        )
        if kept is not None
    )


def infer_r2v_semantic_slot(
    reference: R2VReference,
    *,
    intent_text: str = "",
    active_layers: Sequence[R2VReferenceLayer] = (),
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
    current_slot: str | None = None,
    baseline_prompt: Mapping[str, object] | None = None,
    adaptive_hand_placement: bool = False,
) -> str:
    """Infer a conservative exclusive semantic slot from application and caption text; when
    `adaptive_hand_placement` is enabled, first-frame props occupy their hands or are set aside if
    both hands are full."""

    if not isinstance(reference, R2VReference):
        raise TypeError("reference must be an R2VReference")
    application = r2v_application_kind(reference)
    description = reference.description
    if application == "background":
        return "background"
    if application == "object":
        intent_text = _placement_without_other_reference_holds(
            reference, intent_text, active_layers
        )
        camera_hands = r2v_camera_holding_state(baseline_prompt or {}).hands
        normalized_current = str(current_slot or "").strip().lower().replace("_", "-")
        named = _named_held_object_slot(
            intent_text,
            current_slot=normalized_current,
            active_layers=active_layers,
        )
        if named is not None:
            return _camera_safe_unnamed_side(
                named, intent_text, camera_hands, active_layers
            )
        if _is_carried_object_slot(normalized_current):
            return normalized_current
        _, max_held_objects = _validate_queue_limits(
            MAX_ACTIVE_R2V_REFERENCES,
            max_held_objects,
        )
        one_at_a_time = max_held_objects == 1 and not camera_hands
        candidates = (
            _INDEX_HAND_ORDER[:1] if one_at_a_time else _SINGLE_OBJECT_SLOT_ORDER
        )
        objects = tuple(
            layer for layer in active_layers if layer.application_kind == "object"
        )
        occupied = {layer.semantic_slot for layer in objects}
        if adaptive_hand_placement:
            preferred = _adaptive_hand_slot(
                baseline_prompt or {},
                camera_hands=camera_hands,
                objects=objects,
            )
            if preferred is not None:
                return preferred
        busy_hands = _occupied_hands(objects) | camera_hands
        for candidate in candidates:
            if candidate in occupied:
                continue
            if r2v_slot_occupied_hands(candidate) & busy_hands:
                continue
            return candidate
        if one_at_a_time:
            return candidates[0]
        if len(objects) < max_held_objects:
            for layer in objects:
                if layer.semantic_slot in candidates:
                    return layer.semantic_slot
        return _first_free_object_slot(
            [layer.semantic_slot for layer in objects],
            allow_head=False,
        )
    replaced_slot = _explicit_replaced_garment_slot(
        str(intent_text or ""),
        active_layers,
    )
    if replaced_slot is not None:
        return replaced_slot
    if _ARMOR_SET_RE.search(description):
        return "full-body-garment"
    if _FOOTWEAR_RE.search(description):
        return "footwear"
    if _a_whole_body_look(description):
        return "full-body-garment"
    if _HEADWEAR_RE.search(description):
        return "headwear"
    for slot, pattern in _ACCESSORY_SLOT_PATTERNS:
        if pattern.search(description):
            return slot
    if _LOWER_GARMENT_RE.search(description):
        return "lower-body-garment"
    if _UPPER_GARMENT_RE.search(description):
        return "upper-body-garment"
    if _BAG_RE.search(description):
        return "shoulder-carry"
    if _APRON_RE.search(description):
        return "apron"
    if _OUTERWEAR_RE.search(description):
        return "outerwear"
    return "upper-body-garment"


def resolve_r2v_queue_intent_target(
    user_speech: str,
    snapshot: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
) -> tuple[R2VReferenceLayer, R2VIntentDecision] | None:
    """Resolve one utterance and retain the active layer that owns the decision."""

    if not isinstance(snapshot, (R2VReferenceQueueState, R2VReferenceQueueSnapshot)):
        raise TypeError("snapshot must be an R2V reference queue state or snapshot")
    raw_speech = str(user_speech or "").strip()
    speech = command_text(raw_speech)
    if _VISUAL_STATE_QUESTION_RE.search(speech):
        return None
    removal_speech = _NEGATED_REFERENCE_REMOVAL_RE.sub("", speech)
    intent_speech = _NEGATED_PLACEMENT_RE.sub(
        " ",
        _NEGATED_REFERENCE_REMOVAL_RE.sub("", speech),
    )
    policy = snapshot.appearance_policy
    reposition = names_held_object_destination(speech)
    for layer in reversed(snapshot.layers):
        application_kind = layer.application_kind
        if not _ACTIVE_REFERENCE_REMOVAL_RE[application_kind].search(removal_speech):
            continue
        if reposition:
            continue
        feedback_kind = _ACCESSORY_FEEDBACK_KIND_BY_SLOT.get(layer.semantic_slot)
        if (
            application_kind == "garment"
            and feedback_kind is not None
            and policy.persists(feedback_kind)
        ):
            continue
        fallback = resolve_r2v_intent("", layer.reference)
        notice = {
            "object": (
                "The held reference is still active and speech alone cannot discard it. "
                "Ask for it to be lowered, rested at the side, or set down instead; removing "
                "it needs that reference cleared or replaced."
            ),
            "garment": (
                "The garment reference is still active and cannot be removed by an action "
                "alone; clear or replace that reference first."
            ),
            "background": (
                "The background reference is still active and cannot be removed by an "
                "action alone; clear or replace that reference first."
            ),
        }[application_kind]
        return layer, R2VIntentDecision(
            status="correct",
            reference_kind=layer.reference.kind,
            application_kind=application_kind,  # type: ignore[arg-type]
            detected_intents=(application_kind,),  # type: ignore[arg-type]
            source="user-speech",
            reason=(
                "spoken action conflicts with an ACK-committed reference slot; "
                "only a reference mutation may remove that state"
            ),
            effective_action=fallback.effective_action,
            spoken_notice=notice,
        )
    decisions = [
        (layer, resolve_r2v_intent(intent_speech, layer.reference))
        for layer in reversed(snapshot.layers)
    ]
    applicable = [
        (layer, decision)
        for layer, decision in decisions
        if decision.status == "apply" and decision.detected_intents
    ]
    if applicable:
        return max(
            applicable,
            key=lambda item: max(
                _r2v_intent_layer_score(speech, item[0]),
                _r2v_intent_layer_score(raw_speech, item[0]),
            ),
        )
    return decisions[0] if decisions else None


def names_r2v_reference_entity(speech: str, layer: R2VReferenceLayer) -> bool:
    """True when the utterance names this exact reference, not just a held object."""

    normalized = str(speech or "").casefold()
    if _names_reference_id(normalized, layer.id):
        return True
    if r2v_reference_alias_match(speech, layer.reference):
        return True
    description = layer.reference.description
    return any(
        pattern.search(speech) and pattern.search(description)
        for pattern in _REFERENCE_ENTITY_PATTERNS
    )


def _names_reference_id(text: str, reference_id: str) -> bool:
    return (
        re.search(r"(?<![\w-])" + re.escape(reference_id) + r"(?![\w-])", text, re.I)
        is not None
    )


_MOVED_OBJECT_RES = (
    re.compile(
        r"\b(?:put|place|set|move|lift|raise|hold|hang|rest|balance|carry|lower)\s+"
        r"(?:the\s+|your\s+|that\s+|this\s+|my\s+|a\s+)?(?P<object>[a-z]+(?:\s+[a-z]+)?)",
        re.I,
    ),
)


def _moved_object_kinds(text: str) -> list[re.Pattern[str]]:
    """The kinds of object an utterance moves, as far as the vocabulary knows."""

    phrases = [
        match.group("object")
        for pattern in _MOVED_OBJECT_RES
        for match in pattern.finditer(text)
    ]
    return [
        kind
        for kind in _REFERENCE_ENTITY_PATTERNS
        if any(kind.search(phrase) for phrase in phrases)
    ]


def r2v_speech_moves_missing_object(
    speech: str,
    layers: Sequence[R2VReferenceLayer],
) -> bool:
    """Return True when a collective placement utterance names a known entity kind that is absent from
    the currently held objects (unless an untyped held object could match it)."""

    text = str(speech or "")
    kinds = _moved_object_kinds(text)
    if not kinds:
        return False
    descriptions: list[str] = []
    for layer in layers:
        description = layer.reference.description
        if (
            layer.id.casefold() in text.casefold()
            or r2v_reference_alias_match(text, layer.reference)
        ) and not any(kind.search(description) for kind in kinds):
            return False
        if layer.application_kind == "object" and not any(
            pattern.search(description) for pattern in _REFERENCE_ENTITY_PATTERNS
        ):
            return False
        descriptions.append(description)
    return any(not any(kind.search(item) for item in descriptions) for kind in kinds)


def r2v_speech_names_absent_object(
    speech: str, layers: Sequence[R2VReferenceLayer]
) -> bool:
    """Return True when an utterance moves a known entity kind and all currently held objects are known
    to be of other kinds."""

    text = str(speech or "")
    if not _moved_object_kinds(text):
        return False
    held = False
    for layer in layers:
        if names_r2v_reference_entity(text, layer):
            return False
        if layer.application_kind != "object":
            continue
        held = True
        description = layer.reference.description
        if not any(
            pattern.search(description) for pattern in _REFERENCE_ENTITY_PATTERNS
        ):
            return False
    return held


def resolve_r2v_queue_placement_targets(
    user_speech: str,
    snapshot: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
) -> tuple[tuple[R2VReferenceLayer, R2VIntentDecision], ...]:
    """Return all held objects explicitly named by an utterance for placement, in queue order."""

    if not isinstance(snapshot, (R2VReferenceQueueState, R2VReferenceQueueSnapshot)):
        raise TypeError("snapshot must be an R2V reference queue state or snapshot")
    speech = str(user_speech or "").strip()
    if not names_held_object_destination(speech):
        return ()
    intent_speech = _NEGATED_PLACEMENT_RE.sub(
        " ",
        _NEGATED_REFERENCE_REMOVAL_RE.sub("", speech),
    )
    collective = len(
        [layer for layer in snapshot.layers if layer.application_kind == "object"]
    ) > 1 and bool(_ALL_HELD_OBJECTS_RE.search(speech))
    targets = []
    for layer in snapshot.layers:
        if layer.application_kind != "object":
            continue
        if not collective and not names_r2v_reference_entity(speech, layer):
            continue
        decision = resolve_r2v_intent(intent_speech, layer.reference)
        if decision.status != "apply" or not decision.detected_intents:
            continue
        targets.append((layer, decision))
    return tuple(targets)


def _r2v_intent_layer_score(speech: str, layer: R2VReferenceLayer) -> int:
    """Prefer the referenced entity named by the utterance over queue recency."""

    normalized = str(speech or "").casefold()
    score = 0
    if layer.id.casefold() in normalized:
        score += 100
    if r2v_reference_alias_match(speech, layer.reference):
        score += 30
    description = layer.reference.description
    for pattern in _REFERENCE_ENTITY_PATTERNS:
        if pattern.search(speech) and pattern.search(description):
            score += 10
    description_tokens = {
        token
        for token in re.findall(r"[a-z][a-z0-9-]{2,}", description.casefold())
        if token
        not in {
            "and",
            "the",
            "with",
            "one",
            "complete",
            "referenced",
            "object",
            "garment",
            "background",
        }
    }
    score += min(5, sum(token in normalized for token in description_tokens))
    if layer.application_kind == "object" and names_held_object_destination(speech):
        score += 20
    return score


def resolve_r2v_queue_intent(
    user_speech: str,
    snapshot: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
) -> R2VIntentDecision | None:
    """Resolve one utterance against the active queue, newest compatible layer first."""

    targeted = resolve_r2v_queue_intent_target(user_speech, snapshot)
    return None if targeted is None else targeted[1]


_SPOKEN_PLACEMENT_CLAUSE_SPLIT_RE = re.compile(
    r"[，,。；;！!？?、]+|\s*\b(?:and(?:\s+then)?|then|while|before|after|but)\b\s*",
    re.I,
)
_KEPT_HOLD_CLAUSE_RE = re.compile(
    r"\b(?:keep(?:s|ing)?|still|continu(?:e|es|ing)|remain(?:s|ing)?)\b[^.!?,;]{0,24}\b(?:hold(?:s|ing)?|grip(?:s|ping)?|carr(?:y|ies|ying)|in\s+(?:your|her|his|the)\s+(?:(?:left|right)\s+)?hands?)\b",
    re.I,
)
_KEPT_HOLD_MOTION_RE = re.compile(
    r"\b(?:rais|lift|lower|put|mov|switch|swap|pass|plac|set|bring|turn)\w*\b",
    re.I,
)
_ARM_LOWERING_RE = re.compile(LOWERED_PLACEMENT_RE.pattern, re.I)
_ARM_RAISED_SLOTS = frozenset({"left-hand-overhead", "right-hand-overhead"})
_GAZE_AT_RE = re.compile(
    r"\b(?:look(?:s|ed|ing)?|glanc(?:e|es|ed|ing)|gaz(?:e|es|ed|ing)|star(?:e|es|ed|ing)|peek(?:s|ed|ing)?|peer(?:s|ed|ing)?)\b(?:\s+(?:down|up|over|back|briefly|quickly|closely|again))*\s+(?:at|toward|towards|into)\b",
    re.I,
)
_PLACEABLE_ANAPHOR_RE = re.compile(r"\b(?:it|them)\b", re.I)


def _limb_sides(clause: str) -> frozenset[str]:
    """The arms one clause moves; an unsided hand or arm is either of them."""

    if _BOTH_HANDS_RE.search(clause):
        return frozenset({"left", "right"})
    sides = frozenset(
        side for side, pattern in _NAMED_SIDE_RES.items() if pattern.search(clause)
    )
    if sides:
        return sides
    return (
        frozenset({"left", "right"})
        if _ANY_UPPER_LIMB_RE.search(clause)
        else frozenset()
    )


def _names_a_held_kind(clause: str, layers: Sequence[R2VReferenceLayer]) -> bool:
    """Whether a clause names a held reference or a kind of object one could be."""

    return any(names_r2v_reference_entity(clause, layer) for layer in layers) or any(
        pattern.search(clause) for pattern in _PORTABLE_ENTITY_PATTERNS
    )


def _gazes_at_what_it_names(clause: str, layers: Sequence[R2VReferenceLayer]) -> bool:
    """Return whether a clause only gazes at its named object without moving it."""

    gaze = _GAZE_AT_RE.search(clause)
    return (
        gaze is not None
        and _names_a_held_kind(clause[gaze.end() :], layers)
        and not names_held_object_destination(clause)
    )


def _sends_beyond_the_moved_limb(clause: str) -> bool:
    """Return whether a clause sends its target to an external destination (such as a surface, the
    other hand, a handover, or overhead) rather than simply lowering a moved limb."""

    if not names_held_object_destination(clause):
        return False
    if _OBJECT_ON_SURFACE_RE.search(clause) or not _ARM_LOWERING_RE.search(clause):
        return True
    return names_held_object_destination(_ARM_LOWERING_RE.sub(" ", clause))


def _spoken_clause_readings(
    speech: str,
    layers: Sequence[R2VReferenceLayer],
) -> list[tuple[str, str, frozenset[str]]]:
    """Classify each utterance clause as `'object'`, `'kept'`, `'limb'`, `'look'`, or `'plain'`
    alongside limb sides, resolving omitted objects or pronouns after a limb clause as lowering that
    limb unless sent to an external object destination."""

    readings: list[tuple[str, str, frozenset[str]]] = []
    previous_kind, previous_sides = "", frozenset()
    for clause in _SPOKEN_PLACEMENT_CLAUSE_SPLIT_RE.split(r2v_intent_text(speech)):
        if not clause or not clause.strip():
            continue
        names_object = _names_a_held_kind(clause, layers)
        points_at_object = bool(_PLACEABLE_WORD_RE.search(clause))
        if names_object and _gazes_at_what_it_names(clause, layers):
            kind = "look"
        elif (
            names_object
            or (
                points_at_object
                and (
                    previous_kind != "limb"
                    or _PLACEABLE_WORD_RE.search(_PLACEABLE_ANAPHOR_RE.sub(" ", clause))
                    or _sends_beyond_the_moved_limb(clause)
                )
            )
        ):
            kind = (
                "kept"
                if _KEPT_HOLD_CLAUSE_RE.search(clause)
                and not _KEPT_HOLD_MOTION_RE.search(clause)
                else "object"
            )
        else:
            kind = (
                r2v_body_gesture_kind(clause)
                or ("kept" if _keeps_what_its_hand_holds(clause, layers) else None)
                or ("limb" if previous_kind == "limb" else "plain")
            )
        sides: frozenset[str] = frozenset()
        if kind == "limb":
            sides = _limb_sides(clause) or (
                previous_sides
                if previous_kind == "limb"
                else frozenset({"left", "right"})
            )
        readings.append((kind, clause.strip(), sides))
        previous_kind, previous_sides = kind, sides
    return readings


def _spoken_placement_text(speech: str, layers: Sequence[R2VReferenceLayer]) -> str:
    """Extract the object-placing clauses of an utterance, omitting body-movement and keep-holding
    clauses unless the placing clauses rely on the kept clause to identify their target object."""

    text = str(speech or "")
    readings = _spoken_clause_readings(text, layers)
    kinds = _spoken_placement_kinds(readings, layers)
    if all(kind in kinds for kind, _clause, _sides in readings):
        return text
    kept = [clause for kind, clause, _sides in readings if kind in kinds]
    return ", ".join(kept)


def _spoken_placement_kinds(
    readings: Sequence[tuple[str, str, frozenset[str]]],
    layers: Sequence[R2VReferenceLayer],
) -> tuple[str, ...]:
    """The clause kinds that may place a held object; see ``_spoken_placement_text``."""

    placing = [
        clause
        for kind, clause, _sides in readings
        if kind in ("object", "plain") and names_held_object_destination(clause)
    ]
    elided = (
        any(kind == "kept" for kind, _clause, _sides in readings)
        and bool(placing)
        and not any(
            _names_a_held_kind(clause, layers)
            for clause in placing
        )
    )
    return ("object", "plain", "kept") if elided else ("object", "plain")


def _keeps_what_its_hand_holds(
    clause: str, layers: Sequence[R2VReferenceLayer]
) -> bool:
    """Return whether a clause merely continues holding an already occupied hand's object rather than
    placing something into an empty hand."""

    if not _KEPT_HOLD_CLAUSE_RE.search(clause) or _KEPT_HOLD_MOTION_RE.search(clause):
        return False
    occupied = _occupied_object_hands(layers)
    return bool(occupied) and _limb_sides(clause) <= occupied


def _spoken_kept_only_ids(
    speech: str, layers: Sequence[R2VReferenceLayer]
) -> frozenset[str]:
    """Return IDs of held objects mentioned only in keep-holding clauses (by name or occupied hand),
    unless those clauses identify the target of the placement request."""

    readings = _spoken_clause_readings(speech, layers)
    kept = [clause for kind, clause, _sides in readings if kind == "kept"]
    if not kept or "kept" in _spoken_placement_kinds(readings, layers):
        return frozenset()
    placement = _spoken_placement_text(speech, layers)
    kept_ids: set[str] = set()
    for clause in kept:
        named = [layer for layer in layers if names_r2v_reference_entity(clause, layer)]
        sides = {
            side for side, pattern in _NAMED_SIDE_RES.items() if pattern.search(clause)
        }
        if not named and len(sides) == 1:
            named = [
                layer
                for layer in layers
                if layer.application_kind == "object"
                and r2v_slot_occupied_hands(layer.semantic_slot) == frozenset(sides)
            ]
        kept_ids.update(
            layer.id
            for layer in named
            if not names_r2v_reference_entity(placement, layer)
        )
    return frozenset(kept_ids)


def _spoken_placing_clauses(
    speech: str,
    layers: Sequence[R2VReferenceLayer],
) -> dict[str, tuple[str, ...]]:
    """Map each held object to the utterance clauses that assign it a destination, attributing unnamed
    placement clauses to the sole held object when only one exists."""

    held = [layer for layer in layers if layer.application_kind == "object"]
    placing: dict[str, list[str]] = {}
    for kind, clause, _sides in _spoken_clause_readings(speech, layers):
        if kind not in ("object", "plain") or not names_held_object_destination(clause):
            continue
        named = [
            layer.id for layer in layers if names_r2v_reference_entity(clause, layer)
        ]
        if not named and len(held) == 1 and not _names_a_held_kind(clause, layers):
            named = [held[0].id]
        for reference_id in named:
            placing.setdefault(reference_id, []).append(clause)
    return {reference_id: tuple(clauses) for reference_id, clauses in placing.items()}


def _arm_lowered_slot(
    speech: str,
    layer: R2VReferenceLayer,
    layers: Sequence[R2VReferenceLayer],
) -> str | None:
    """Return the lowered hand slot for an overhead object when the last clause moving its holding arm
    lowers that arm."""

    if layer.semantic_slot not in _ARM_RAISED_SLOTS:
        return None
    hands = r2v_slot_occupied_hands(layer.semantic_slot)
    lowered = False
    for kind, clause, sides in _spoken_clause_readings(speech, layers):
        if kind == "limb" and hands <= sides:
            lowered = bool(_ARM_LOWERING_RE.search(clause))
    if not lowered:
        return None
    return _lowered_hand_slot(
        layer.semantic_slot, tuple(other for other in layers if other.id != layer.id)
    )


def _r2v_queue_stage_context(
    layers: Sequence[R2VReferenceLayer],
    *,
    stage: Literal["subject", "performance", "item"],
    accessory_feedback: AccessoryFeedback | None = None,
    maintain_active_objects: bool = False,
) -> str:
    if stage not in {"subject", "performance", "item"}:
        raise ValueError(f"unsupported R2V queue stage: {stage!r}")
    if not isinstance(maintain_active_objects, bool):
        raise TypeError("maintain_active_objects must be bool")
    if not layers:
        return ""
    feedback = accessory_feedback or AccessoryFeedback()
    visible_layers = _visible_reference_layers(layers, feedback)
    manifest = ", ".join(
        f"{index}:{layer.id}/{layer.application_kind}/{layer.semantic_slot}/"
        f"{'dormant-removed' if _reference_layer_is_dormant(layer, feedback) else 'visible'}"
        for index, layer in enumerate(layers, start=2)
    )
    contracts = [
        reference_stage_context(
            materialize_r2v_application(layer.reference),
            stage=stage,
        )
        for layer in visible_layers
        if not (maintain_active_objects and layer.application_kind == "object")
    ]
    object_placements = [
        _object_placement_contract(layer)
        for layer in visible_layers
        if layer.application_kind == "object"
    ]
    dormant = _dormant_reference_constraint(layers, feedback)
    return "\n\n".join(
        [
            "Active ordered R2V queue "
            f"(Image index/reference/application/slot): {manifest}. "
            "Satisfy every visible non-conflicting layer simultaneously; "
            "references absent from this manifest have no authority. This queue snapshot "
            "and its visible/dormant status are the final visual-state authority. User "
            "Speech may add compatible motion or emotion, but it cannot remove, ignore, "
            "reclassify, restyle, or relocate a visible object/background or a wearable "
            "slot not selected by the appearance-persistence policy.",
            *([dormant] if dormant else []),
            *(
                [
                    "Immutable object placements for this queue snapshot: "
                    + "; ".join(object_placements)
                    + ". Do not choose a different hand in Subject or Performance."
                ]
                if object_placements
                else []
            ),
            *contracts,
            *(
                [_active_object_maintenance_context(visible_layers, stage)]
                if maintain_active_objects and object_placements
                else []
            ),
        ]
    )


def _active_object_maintenance_context(
    layers: Sequence[R2VReferenceLayer], stage: str
) -> str:
    facts = [
        f"{layer.id} [{layer.semantic_slot}]: {layer.reference.description}"
        for layer in layers
        if layer.application_kind == "object"
    ]
    context = (
        "Active object maintenance: These queued objects are already present in their "
        "assigned slots. The queue supplies their complete appearance and holding state. "
        "This turn starts from that state; acquiring, revealing, replacing or releasing "
        "them is not a setup step for ordinary motion. Preserve each identity, supporting "
        "contact and occupied hand throughout compatible gaze, facial or body motion.\n"
        + "\n".join(facts)
    )
    if stage == "subject":
        context += (
            "\nWrite the current expression and requested compatible actions as numbered "
            "(D) sentences. The queue supplies the final holding state of these references; "
            "omit their redundant (H) sentences. An independent non-reference item still "
            "follows the original single-item (D)/(H) transaction: preserve its explicitly "
            "requested pickup, release or transfer and its one valid final (H) when held. "
            "A request to mutate an active reference is handled by its reference boundary; "
            "preserve the compatible current action without replaying that boundary."
        )
    elif stage == "performance":
        context += (
            "\nExpand only this turn's compatible action from the supplied current state. "
            "Preserve its actor, anatomical side, target, count and endpoint, including a "
            "requested return of gaze. A held reference keeps its existing support while "
            "the requested body part moves; write no unsolicited acquisition or exchange."
        )
    else:
        context += (
            "\nThe queue already supplies these references' appearance. Describe an "
            "independent non-reference held item only when a valid final (H) authorizes it; "
            "keep that item's identity separate from the queued references."
        )
    return context


def compose_r2v_queue_multimodal_description(
    initial_prompt: Mapping[str, object],
    layers: Sequence[R2VReferenceLayer],
    *,
    accessory_feedback: AccessoryFeedback | None = None,
) -> str:
    """Bind Image1 identity and Image2..4 to the current ordered queue."""

    if len(layers) > MAX_ACTIVE_R2V_REFERENCES:
        raise ValueError("R2V queue exceeds package capacity")
    feedback = accessory_feedback or AccessoryFeedback()
    visible_layers = _visible_reference_layers(layers, feedback)
    descriptions = [
        (
            "<Image1>: Sole authority for the subject's exact identity, anatomy, head "
            "silhouette, face geometry, facial features, eye count, eye shape and color, "
            "mouth or beak, hair, skin or fur colors and markings, unaffected base "
            "appearance, camera scale and framing. Those identity traits come from "
            "Image1 alone."
        )
    ]
    if visible_layers:
        occupied_slots = ", ".join(layer.semantic_slot for layer in visible_layers)
        descriptions[0] += (
            f" In the occupied target slots ({occupied_slots}) its prior appearance is "
            "replaceable context, and the named reference owns those slots instead."
        )
    for index, layer in enumerate(layers, start=2):
        reference = layer.reference
        application = layer.application_kind
        if _reference_layer_is_dormant(layer, feedback):
            descriptions.append(
                f"<Image{index}> [reference_id={reference.id}; "
                f"semantic_slot={layer.semantic_slot}]: Dormant queued {application} "
                f"reference: {reference.description.rstrip('. ')}. The committed appearance "
                "state says this wearable is removed, so it stays off the body and out "
                "of frame; retain it only as a source for a later explicit put-on action. "
                f"{_donor_exclusion(application)}"
            )
            continue
        descriptions.append(
            f"<Image{index}> [reference_id={reference.id}; "
            f"semantic_slot={layer.semantic_slot}]: Authoritative {application} "
            f"reference: {reference.description.rstrip('. ')}. "
            f"{_donor_exclusion(application)}"
        )
    if layers:
        visible_ids = ", ".join(layer.id for layer in visible_layers) or "(none)"
        dormant_ids = ", ".join(
            layer.id for layer in layers if _reference_layer_is_dormant(layer, feedback)
        )
        descriptions.append(
            f"Queued references, oldest to newest: {', '.join(layer.id for layer in layers)}. "
            f"Visible targets: {visible_ids}. Apply every visible target simultaneously; "
            + (f"dormant removed wearables: {dormant_ids}. " if dormant_ids else "")
            + "visual authority rests with the visible targets."
        )
    return "## Multimodal Input Description\n" + "\n\n".join(descriptions)


def encode_r2v_queue_prompt(
    source: (R2VReferenceQueueState | R2VReferenceQueueSnapshot | R2VQueueMutationPlan),
    *,
    speech_phase: SpeechPromptPhase | str,
    transition: bool = False,
    neutral_body: bool = False,
    prompt_format: R2VQueuePromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
) -> dict[str, Any]:
    """Encode one queue-aware wire prompt entirely inside the package."""

    return dict(
        prepare_r2v_queue_prompt(
            source,
            speech_phase=speech_phase,
            transition=transition,
            neutral_body=neutral_body,
            prompt_format=prompt_format,
            caption_profile=caption_profile,
            caption_window_seconds=caption_window_seconds,
            input_aspect_ratio=input_aspect_ratio,
        ).wire_prompt
    )


def prepare_r2v_queue_prompt(
    source: (R2VReferenceQueueState | R2VReferenceQueueSnapshot | R2VQueueMutationPlan),
    *,
    speech_phase: SpeechPromptPhase | str,
    transition: bool = False,
    neutral_body: bool = False,
    prompt_format: R2VQueuePromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
) -> PreparedReferencePrompt:
    """Encode one queue-aware wire prompt entirely inside the package."""

    caption_window_seconds = validate_caption_window_seconds(caption_window_seconds)
    if isinstance(source, R2VReferenceQueueState):
        source = source.snapshot()
    if isinstance(source, R2VReferenceQueueSnapshot):
        caption_window_seconds = _default_caption_window_seconds(
            source.active_prompt, caption_window_seconds
        )
        prompt = public_r2v_motion_prompt(
            _revalidate_held_motion(source.active_prompt, source)
        )
        accessory_feedback = source.accessory_feedback
        if transition:
            raise ValueError("transition=True requires an R2VQueueMutationPlan")
    elif isinstance(source, R2VQueueMutationPlan):
        validate_r2v_main_cache_policy(source.main_cache_policy)
        prompt = source.transition_prompt if transition else source.settled_prompt
        accessory_feedback = source.accessory_feedback
    else:
        raise TypeError(
            "source must be an R2VReferenceQueueState, "
            "R2VReferenceQueueSnapshot, or R2VQueueMutationPlan"
        )
    if not transition:
        current_layers = (
            (*source.layers, *source.held_over_layers)
            if isinstance(source, R2VReferenceQueueSnapshot)
            else (
                *source.next_layers,
                *(
                    layer
                    for layer in source.previous_layers
                    if layer.id in source.held_over_reference_ids
                    and layer.id not in source.departing_reference_ids
                ),
            )
        )
        prompt = _constrain_reference_hand_waves(prompt, current_layers)
    profile = parse_r2v_caption_profile(caption_profile)
    prompt = dict(prompt)
    if "Subject" in prompt:
        prompt["Subject"] = clean_subject_roles(prompt["Subject"])
    if prompt_format != "markdown":
        raise ValueError(f"{profile} captions require markdown wire prompts")
    from ..caption.reference_caption import prepare_s3_ri2v_caption

    return prepare_s3_ri2v_caption(
        prompt,
        layers=source.next_layers
        if isinstance(source, R2VQueueMutationPlan)
        else source.layers,
        accessory_feedback=accessory_feedback,
        speech_phase=speech_phase,
        transition=transition,
        appended_reference_ids=(
            tuple(m.reference.id for m in source.mutations if m.reference is not None)
            if isinstance(source, R2VQueueMutationPlan)
            else ()
        ),
        removed_reference_ids=(
            (*source.removed_reference_ids, *source.released_held_over_ids)
            if isinstance(source, R2VQueueMutationPlan)
            else ()
        ),
        previous_layers=source.previous_layers
        if isinstance(source, R2VQueueMutationPlan)
        else source.held_over_layers,
        held_over_reference_ids=(
            source.held_over_reference_ids
            if isinstance(source, R2VQueueMutationPlan)
            else tuple(layer.id for layer in source.held_over_layers)
        ),
        reference_replacements=(
            source.reference_replacements
            if isinstance(source, R2VQueueMutationPlan)
            else ()
        ),
        departing_reference_ids=(
            source.departing_reference_ids
            if isinstance(source, R2VQueueMutationPlan)
            else ()
        ),
        neutral_body=neutral_body,
        input_aspect_ratio=input_aspect_ratio,
        reference_history=(
            True if isinstance(source, R2VQueueMutationPlan) else source.revision > 0
        ),
        caption_window_seconds=caption_window_seconds,
        garment_source_prompt=(
            source.transition_source_prompt
            if transition and isinstance(source, R2VQueueMutationPlan)
            else None
        ),
    )


def _without_retired_sentences(text: str, retired: Sequence[str]) -> str:
    """Remove exact baseline hold sentences from a first-frame Subject once an action has ended those
    holds."""

    out = " ".join(str(text or "").split())
    for sentence in retired:
        clean = " ".join(str(sentence or "").split())
        if clean and clean in out:
            out = out.replace(clean, " ")
    return " ".join(out.split()).strip()


def _compose_r2v_queue_baseline(
    initial_prompt: Mapping[str, object],
    layers: Sequence[R2VReferenceLayer],
    *,
    accessory_feedback: AccessoryFeedback,
    preserve_transient: bool = False,
    first_frame_environment: str | None = None,
    held_over_layers: Sequence[R2VReferenceLayer] = (),
    adaptive_hand_placement: bool = False,
    first_frame_subject: str | None = None,
    retired_props: Sequence[str] = (),
) -> dict[str, str]:
    visible_layers = _visible_reference_layers(layers, accessory_feedback)
    prompt = dict(initial_prompt)
    role_source = str(prompt.get("Subject") or "")
    prompt["Subject"] = clean_subject_roles(role_source)
    if first_frame_subject is not None:
        first_frame_subject = clean_subject_roles(first_frame_subject)
    if retired_props:
        prompt["Subject"] = _without_retired_sentences(
            str(prompt.get("Subject") or ""), retired_props
        )
        if first_frame_subject is not None:
            first_frame_subject = _without_retired_sentences(
                first_frame_subject, retired_props
            )
    original_environment = (
        first_frame_environment
        if first_frame_environment is not None
        else str(initial_prompt.get("Environment") or "")
    )
    if not preserve_transient:
        prompt.pop("Performance", None)
        prompt.pop("Emotion", None)
    prompt["Additional Information"] = _without_queue_state_constraint(
        prompt.get("Additional Information", "")
    )

    background = next(
        (
            layer
            for layer in reversed(visible_layers)
            if layer.application_kind == "background"
        ),
        None,
    )
    carried_background = next(
        (layer for layer in held_over_layers if layer.application_kind == "background"),
        None,
    )
    image_indices = {layer.id: index for index, layer in enumerate(layers, start=2)}
    if background is not None:
        transient = (
            {
                field: prompt[field]
                for field in ("Performance", "Emotion")
                if field in prompt
            }
            if preserve_transient
            else {}
        )
        rendered = materialize_r2v_application(background.reference)
        prompt = apply_reference_to_video_prompt(prompt, rendered)
        prompt["Environment"] = (
            f"The complete Image{image_indices[background.id]} referenced environment: "
            f"{background.reference.description.rstrip('. ')}."
        )
        prompt["Lighting"] = (
            f"Lighting comes coherently from the complete Image{image_indices[background.id]} "
            "referenced environment while preserving the exact Image1 subject identity and "
            "every active referenced target's colors and materials."
        )
        if preserve_transient:
            prompt.update(transient)
        else:
            prompt.pop("Performance", None)
    elif carried_background is not None:
        prompt["Environment"] = carried_background.reference.description
        prompt["Lighting"] = (
            "Lighting remains consistent with the currently visible environment "
            "from the preceding generated frames."
        )

    garments = [
        layer for layer in visible_layers if layer.application_kind == "garment"
    ]
    objects = [layer for layer in visible_layers if layer.application_kind == "object"]
    carried_objects = [
        layer for layer in held_over_layers if layer.application_kind == "object"
    ]
    subject = str(prompt.get("Subject") or "").strip()
    gone_props = [_gone_prop_sentence(sentence) for sentence in retired_props]
    other_occupied_hands: frozenset[str] = frozenset()
    if objects or carried_objects:
        camera_state = r2v_camera_holding_state(prompt)
        camera_holding = camera_state.subject
        first_frame = {
            **prompt,
            "Subject": first_frame_subject
            if first_frame_subject is not None
            else subject,
        }
        native_props = (
            r2v_native_held_props(first_frame) if adaptive_hand_placement else ()
        )
        set_aside = (
            _native_props_set_aside(first_frame, objects) if native_props else ()
        )
        other_occupied_hands = camera_state.hands.union(
            *(prop.hands for prop in native_props if prop not in set_aside)
        )
        subject = _NATIVE_PROP_SENTENCE_RE.sub("", subject).strip()
        subject = GONE_PROP_SENTENCE_RE.sub("", subject).strip()
        if not adaptive_hand_placement:
            gone_props.extend(
                _gone_prop_sentence(prop.sentence)
                for prop in _native_props_set_aside(
                    first_frame, (*objects, *carried_objects)
                )
            )
        subject = _without_composed_queue_layers(subject)
        subject = remove_initial_visual_props(subject)
        visible_hands = {
            hand
            for layer in objects
            if not r2v_object_placement(layer.semantic_slot).occluded
            for hand in r2v_slot_occupied_hands(layer.semantic_slot)
        }
        actors = {
            match.group(1).casefold()
            for match in re.finditer(
                r"(?:^|[.!?]\s+)(he|she|they)\s+",
                first_frame_subject if first_frame_subject is not None else subject,
                re.I,
            )
        }
        owner = _actor_possessive(
            next(iter(actors)) if len(actors) == 1 else "", ""
        )
        subject = _without_superseded_hand_visibility(
            subject, visible_hands, actor_owner=owner, preserve_arm_visibility=True
        )
        for sentence in _SENTENCE_SPLIT_RE.split(camera_holding):
            if sentence and sentence not in subject:
                subject = f"{subject} {sentence}".strip()
        native_state = " ".join(
            _set_aside_sentence(prop)
            if prop in set_aside
            else _still_held_sentence(prop)
            for prop in native_props
        )
        if native_state:
            subject = f"{subject} {native_state}".strip()
    else:
        native_state = ""
    gone_state = " ".join(
        dict.fromkeys(sentence for sentence in gone_props if sentence)
    )
    if gone_state:
        subject = f"{subject} {gone_state}".strip()
    subject = _without_composed_queue_layers(subject)
    if background is not None or carried_background is not None:
        scene_tokens = _scene_content_tokens(original_environment)
        subject = _without_replaced_scene_language(
            subject, scene_tokens, preserve_subject_attributes=True
        )
        style = _without_replaced_scene_language(
            str(prompt.get("Style") or ""),
            scene_tokens,
        )
        if style:
            prompt["Style"] = style
    subject_sentences = [subject.rstrip(". ")] if subject else []
    for layer in garments:
        subject_sentences.append(
            _layer_subject_sentence(layer, image_index=image_indices[layer.id])
        )
    for layer in objects:
        subject_sentences.append(
            _layer_subject_sentence(layer, image_index=image_indices[layer.id])
        )
    for layer in held_over_layers:
        if layer.application_kind != "background":
            subject_sentences.append(_held_over_layer_sentence(layer))
    if subject_sentences:
        prompt["Subject"] = ". ".join(subject_sentences) + "."
    carried = (
        *objects,
        *(layer for layer in held_over_layers if layer.application_kind == "object"),
    )
    if carried:
        prompt["Item"] = "; ".join(
            layer.reference.description.rstrip(". ") for layer in carried
        )
    else:
        prompt.pop("Item", None)

    if layers:
        continuity = _active_reference_continuity_instruction(visible_layers)
        dormant = _dormant_reference_constraint(layers, accessory_feedback)
        constraint = (
            f"{_QUEUE_STATE_MARKER} {_QUEUE_VISUAL_CONSTRAINT} "
            f"{continuity} {dormant} {_QUEUE_ARTIFACT_CONSTRAINT}"
        )
        if native_state:
            constraint = f"{constraint} {native_state}"
        existing = str(prompt.get("Additional Information") or "").strip()
        prompt["Additional Information"] = (
            f"{existing.rstrip('.')}. {constraint}"
            if existing and existing.casefold() != "none"
            else constraint
        )
    if preserve_transient and (visible_layers or held_over_layers):
        performance = str(prompt.get("Performance") or "").strip()
        performance = _without_generated_reference_conflicts(
            performance,
            (*visible_layers, *held_over_layers),
            preserve_unsided_waves=True,
            actor_owner=owner if objects else "",
            other_occupied_hands=other_occupied_hands,
        )
        if background is not None or carried_background is not None:
            scene_tokens = _scene_content_tokens(original_environment) - _MOTION_HOMOGRAPHS
            performance = _without_replaced_scene_language(performance, scene_tokens)
            emotion = str(prompt.get("Emotion") or "").strip()
            if emotion:
                cleaned_emotion = _without_replaced_scene_language(
                    emotion, scene_tokens
                )
                if cleaned_emotion:
                    prompt["Emotion"] = cleaned_emotion
                else:
                    prompt.pop("Emotion", None)
        if performance:
            prompt["Performance"] = performance
        else:
            prompt.pop("Performance", None)
    resolved = apply_active_accessory_state(
        prompt,
        accessory_feedback,
    )
    resolved["Subject"] = retain_subject_roles(
        role_source, str(resolved.get("Subject") or "")
    )
    return ordered_prompt(resolved)


def _compose_r2v_queue_transition(
    settled_prompt: Mapping[str, str],
    *,
    next_layers: Sequence[R2VReferenceLayer],
    removed_layers: Sequence[R2VReferenceLayer],
    instruction_continues: bool = False,
    reasserted_ids: Collection[str] = (),
) -> dict[str, str]:
    transition = dict(settled_prompt)
    transition["Performance"] = _positive_recomposition_instruction(
        next_layers,
        removed_layers=removed_layers,
        instruction_continues=instruction_continues,
        reasserted_ids=reasserted_ids,
        camera_holding=r2v_camera_holding_state(settled_prompt),
    )
    return ordered_prompt(transition)


def _positive_recomposition_instruction(
    layers: Sequence[R2VReferenceLayer],
    *,
    removed_layers: Sequence[R2VReferenceLayer] = (),
    instruction_continues: bool = False,
    reasserted_ids: Collection[str] = (),
    camera_holding: R2VCameraHoldingState = _NO_CAMERA_HOLDING,
) -> str:
    if instruction_continues:
        return (
            "Carry the current visible state into the first output frame after this boundary "
            "and hold it unchanged through this chunk. The complete target state arrives at "
            "the next boundary."
        )
    if not layers:
        empty_hands = _vacated_object_instruction(
            layers, removed_layers, camera_holding
        )
        if empty_hands and not camera_holding.hands:
            empty_hands = " Keep both hands naturally empty."
        return (
            "Immediately recompose the first output frame after this boundary to show only "
            f"the restored Image1 visual baseline.{empty_hands} That baseline is the complete "
            "visual state from that first frame onward."
        )
    background = next(
        (
            (index, layer)
            for index, layer in enumerate(layers, start=2)
            if layer.application_kind == "background"
        ),
        None,
    )
    background_recomposition = ""
    if background is not None:
        image_index, _ = background
        background_recomposition = (
            " Isolate the exact Image1 foreground subject and composite it naturally into "
            f"the complete Image{image_index} referenced environment. From the first output "
            f"frame onward, Image{image_index} supplies every non-subject pixel edge-to-edge, "
            "including floor, walls, depth, lighting, and contact shadows."
        )
    headwear_recomposition = "".join(
        (
            f" Place the complete Image{index} headwear only on the Image1 subject's head "
            "from that first frame: its crown surrounds the top of the hair and its brim sits "
            "above the forehead at natural worn scale, as the single instance of that "
            "headwear in the frame."
        )
        for index, layer in enumerate(layers, start=2)
        if layer.application_kind == "garment" and layer.semantic_slot == "headwear"
    )
    role_recomposition = _same_reference_reposition_instruction(
        layers,
        removed_layers,
        reasserted_ids,
    )
    vacated_recomposition = _vacated_object_instruction(
        layers, removed_layers, camera_holding
    )
    return (
        "Immediately recompose the first output frame after this boundary into the complete "
        "active target state specified by the Image1 subject and every active Image2 through "
        f"Image{len(layers) + 1} target.{background_recomposition}"
        f"{headwear_recomposition}{role_recomposition}{vacated_recomposition}"
        " Apply all replacements simultaneously, "
        "so that first frame already shows the finished state. Keep the completed state "
        "unchanged and fully visible through every later frame."
    )


def _vacated_object_instruction(
    layers: Sequence[R2VReferenceLayer],
    removed_layers: Sequence[R2VReferenceLayer],
    camera_holding: R2VCameraHoldingState = _NO_CAMERA_HOLDING,
) -> str:
    """Retire an object that left the queue so it cannot survive into the new state."""

    target_ids = {layer.id for layer in layers}
    if not any(
        layer.application_kind == "object" and layer.id not in target_ids
        for layer in removed_layers
    ):
        return ""
    held = [
        index
        for index, layer in enumerate(layers, start=2)
        if layer.application_kind == "object"
    ]
    if camera_holding.hands:
        object_hands = _occupied_hands(layers)
        free = camera_holding.empty_hands - object_hands
        empty = "".join(
            f" The {side} hand is naturally empty." for side in sorted(free)
        )
        return (
            " Keep the confirmed camera grip and its supporting arm pose unchanged."
            f"{empty} Removed reference objects are absent from the frame."
        )
    if not held:
        return (
            " Both hands are naturally empty from that first frame, and every object the "
            "subject held before this boundary is absent from the whole frame."
        )
    targets = " and ".join(f"Image{index}" for index in held)
    return (
        f" From that first frame the subject holds only the {targets} target described above, "
        "and every object it held before this boundary is absent from the whole frame."
    )


def _same_reference_reposition_instruction(
    layers: Sequence[R2VReferenceLayer],
    removed_layers: Sequence[R2VReferenceLayer],
    reasserted_ids: Collection[str] = (),
) -> str:
    """Make a same-image role or slot replacement visually exclusive."""

    previous_by_id = {layer.id: layer for layer in removed_layers}
    constraints = []
    for index, layer in enumerate(layers, start=2):
        previous = previous_by_id.get(layer.id)
        if previous is None:
            continue
        if (
            previous.application_kind == layer.application_kind
            and previous.semantic_slot == layer.semantic_slot
        ):
            if layer.id not in reasserted_ids:
                continue
            constraints.append(
                f" Image{index} is already specified {_exclusive_target_destination(layer)}, "
                "and the frame does not show it there yet: recompose that first output frame "
                "so it actually is, moving the subject into whatever pose the placement "
                "requires, and render exactly one physical instance of it."
            )
            continue
        constraints.append(
            f" Reposition Image{index} atomically: render exactly one physical instance only "
            f"{_exclusive_target_destination(layer)} from the first output frame, so that "
            "single destination is the only place it appears and its previous semantic slot "
            "is completely empty."
        )
    return "".join(constraints)


def _exclusive_target_destination(layer: R2VReferenceLayer) -> str:
    if layer.application_kind == "object":
        return r2v_object_placement(layer.semantic_slot).destination
    destinations = {
        "headwear": "fitted on the head as worn headwear",
        "eyewear": "fitted over the eyes as worn eyewear",
        "face-mask": "fitted over the face as a worn mask",
        "watch": "fitted on the wrist as a worn watch",
        "bracelet": "fitted on the wrist as a worn bracelet",
        "necklace": "fitted around the neck as a worn necklace",
        "earrings": "fitted on the ears as worn earrings",
        "ring": "fitted on the finger as a worn ring",
        "hair-accessory": "fitted in the hair as a worn accessory",
        "gloves": "fitted on both hands as worn gloves",
        "footwear": "fitted on both feet as worn footwear",
        "shoulder-carry": "fitted to both shoulders as a worn bag",
    }
    return destinations.get(
        layer.semantic_slot,
        f"fitted to the {layer.semantic_slot} body slot as a worn garment",
    )


def _single_clause_description(description: str) -> str:
    """Flatten a multi-sentence reference caption into a single clause so downstream sentence-level
    Subject filters keep it bound to its appositive."""

    clauses = [
        clause.strip().rstrip(".!?。！？ ")
        for clause in _SENTENCE_SPLIT_RE.split(str(description or "").strip())
        if clause.strip()
    ]
    clauses = [clause for clause in clauses if clause]
    return "; ".join(
        clause if index == 0 else _lowered_clause_opener(clause)
        for index, clause in enumerate(clauses)
    )


_CLAUSE_OPENERS = frozenset(
    "the a an it its this that these those they their there "
    "he his she her one both each every no".split()
)


def _lowered_clause_opener(clause: str) -> str:
    head, _, _rest = clause.partition(" ")
    if head.lower() in _CLAUSE_OPENERS:
        return clause[0].lower() + clause[1:]
    return clause


def _object_appearance_authority(image_index: int) -> str:
    """Keep a held object's color and material on ImageN, not on Image1 clothes."""

    return (
        f"Image{image_index} pixels alone supply that object's color, material, "
        "and surface finish, independent of Image1 clothing and environment colors"
    )


def _held_over_layer_sentence(layer: R2VReferenceLayer) -> str:
    """Build a Subject sentence without an image index for a held-over object whose image is omitted
    during a mutation boundary chunk so it remains visible on screen."""

    description = _lowered_clause_opener(
        _single_clause_description(layer.reference.description)
    )
    if layer.application_kind == "garment":
        return (
            f"The subject also still wears {description}, in the same position and with "
            "the same design as in the preceding generated frames"
        )
    if r2v_slot_is_surface_borne(layer.semantic_slot):
        return (
            f"The subject also still has {description} in that same place, exactly as the "
            "frames before this boundary already show it: resting on that surface under "
            "its own weight rather than carried by a hand, with the same position, scale "
            "and visible contact it already has on screen, and no reference image of its "
            "own attached to this chunk"
        )
    return (
        f"The subject also still holds {description}, exactly as the frames before this "
        "boundary already show it: the same place on the body, the same scale, the same "
        "hand contact and weight support, and the same colors and materials it already "
        "has on screen, with no reference image of its own attached to this chunk"
    )


def _layer_subject_sentence(
    layer: R2VReferenceLayer,
    *,
    image_index: int,
) -> str:
    from ..caption.reference_caption import _without_display_support

    description = _single_clause_description(
        _without_display_support(layer.reference.description)
    )
    target = f"the Image{image_index} referenced target, {description},"
    if layer.application_kind == "object":
        return r2v_object_placement(layer.semantic_slot).sentence.format(
            target=target,
            appearance=_object_appearance_authority(image_index),
        )
    if layer.semantic_slot == "shoulder-carry":
        return (
            f"The exact Image1 subject carries {target} securely on both shoulders "
            "with continuous natural strap contact"
        )
    placement = _WORN_LAYER_PLACEMENTS.get(
        layer.semantic_slot, "as the authoritative upper-body garment"
    )
    return f"The exact Image1 subject continuously wears {target} {placement}"


_WORN_LAYER_PLACEMENTS = {
    "footwear": "on both feet",
    "headwear": (
        "only on top of the head, with its crown fitted around the top of the hair and its "
        "brim above the forehead at natural worn scale, resting on the head as its single "
        "instance"
    ),
    "eyewear": "securely over the eyes",
    "face-mask": "securely over the face",
    "watch": "securely on the wrist",
    "bracelet": "securely on the wrist",
    "necklace": "securely around the neck",
    "earrings": "securely on the ears",
    "ring": "securely on the finger",
    "hair-accessory": "securely in the hair",
    "gloves": "securely on both hands",
    "lower-body-garment": "as the lower-body garment",
    "full-body-garment": "as the full-body garment",
    "outerwear": (
        "as the complete visible outermost garment, and the product photograph, its "
        "mannequin, hanger, stand and backdrop are not worn and do not appear in the frame"
    ),
    "apron": (
        "as the outermost layer over the original Image1 clothing, which stays worn and "
        "visible around it"
    ),
}


def _object_placement_contract(layer: R2VReferenceLayer) -> str:
    if layer.semantic_slot == "left-hand":
        return (
            "the left-hand referenced object stays securely supported by the left hand "
            "in front of the torso"
        )
    if layer.semantic_slot == "right-hand":
        return (
            "the right-hand referenced object stays securely supported by the right hand "
            "in front of the torso"
        )
    if layer.semantic_slot == "left-hand-overhead":
        return "the left-hand referenced object stays gripped by the raised left hand above the head"
    if layer.semantic_slot == "right-hand-overhead":
        return "the right-hand referenced object stays gripped by the raised right hand above the head"
    if layer.semantic_slot == "head-top":
        return (
            "the head-top referenced object stays balanced on the hair above the crown while "
            "the face and complete head stay visible below it"
        )
    if layer.semantic_slot in _BOTH_HAND_OBJECT_SLOTS - {"behind-back"}:
        return "the referenced object stays securely supported by both hands at chest center"
    return f"the referenced object stays {r2v_object_placement(layer.semantic_slot).destination}"


def _without_generated_object_placement(performance: str) -> str:
    """Drop generated hand-placement prose before adding queue-authoritative placement."""

    without_holds = remove_restated_prop_holds(performance)
    return " ".join(
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(without_holds)
        if sentence.strip() and not _DIRECTIONAL_KEEP_RE.search(sentence)
    )


_SIDED_LIMB_PATTERNS = {"left": _LEFT_LIMB_RE, "right": _RIGHT_LIMB_RE}
_HAND_WAVE_WORD = re.compile(r"\bwav(?:e|es|ed|ing)\b", re.I)
_NEGATED_WAVE_LEAD = re.compile(
    r"\b(?:not|never|without|no(?:\s+longer)?|[a-z]+n['’]t)\s+(?:\w+\s+){0,3}$",
    re.I,
)
_WAVE_CLAUSE_JOIN = re.compile(
    r"\s*,?\s+\b(?:as|while|and|then|but)\s+"
    r"(?=(?:she|he|they|it|her|his|their|its)\s+|(?:wav|smil|nod|look|hold|grip)\w*\b)",
    re.I,
)
_WAVE_HAND = re.compile(
    r"\b(?:(?:her|his|their|its|(?:that|this)(?:\s+same)?|the(?:\s+same)?)\s+)?(?:free\s+)?"
    r"(?:(?P<side>left|right|both|two)\s+(?:open\s+)?"
    r"(?:hands?|arms?|palms?|wrists?|fingers?|thumbs?)|(?:open\s+)?(?:hands?|arms?|palms?))\b",
    re.I,
)
_WAVED_TARGET = re.compile(
    r"\bwav(?:e|es|ed|ing)\s+(?P<target>.*?)"
    r"(?=\s+\b(?:with|using|while|as|and|beside|near|toward|towards|above|below|in|on|to|at|for)\b"
    r"|[,.;!?]|$)",
    re.I,
)
_NON_GESTURE_WAVES_RE = re.compile(
    r"\b(?:hair|curls?|locks|tresses|strands)\b[^.!?;]{0,40}?"
    r"\b(?:in|into|with|of|has|have|had|forms?|forming)\s+"
    r"(?:(?!(?:she|he|they|it|and|then|as|while|but|before|after|when|her|his|their)\b)"
    r"[a-z][\w-]*,?\s+){0,3}waves?\b"
    r"|\bwaves?\s+of\s+(?:[a-z][\w-]*\s+){0,2}(?:hair|curls)\b",
    re.I,
)
_STATIC_SUBJECT_SENTENCE_RE = re.compile(
    r"^\s*(?:\(\d+\)\s*)?(?:\d+\(S\)|\(S\d*\))", re.I
)
_SUBJECTLESS_WAVE_CLAUSE_RE = re.compile(r"(?:wav|smil|nod|look|hold|grip)\w*\b", re.I)
_WAVE_SENTENCE_SUBJECT_RE = re.compile(
    rf"^\s*(?P<lead>{_RECAP_PREFIX})"
    r"(?P<intro>(?:\w+(?:ing|ly)|with|as|while)\b[^,.;!?]{0,60},\s+)?"
    r"(?P<subject>(?:she|he|they)\b|<Subject\d+>"
    r"|(?:the|a|an)\s+(?:[a-z][\w-]*\s+){0,2}?(?:character|woman|man|girl|boy|presenter|host|"
    r"person|lady|figure|avatar|speaker)\b"
    r"|(?!(?:then|now|next|finally|still|again|also|meanwhile|here|there|it|this|that)\b)"
    r"(?-i:[A-Z][a-z]+)(?<!ing)(?<!ly)"
    r"(?=\s+(?:wav|smil|nod|look|rais|lift|hold|grip|turn|tilt|lower|tuck|brush|keep|reach|"
    r"extend|bring|put|plac|show|point|clap|glanc|gestur|grin|laugh|lean)\w*\b))",
    re.I,
)
_LEADING_GERUND_FORMS = {
    "waving": ("waves", "wave"),
    "smiling": ("smiles", "smile"),
    "nodding": ("nods", "nod"),
    "looking": ("looks", "look"),
    "holding": ("holds", "hold"),
    "gripping": ("grips", "grip"),
}


def _gesture_wave_view(text: str) -> str:
    """The text with every wave no hand makes blanked out, offsets unchanged."""

    return _NON_GESTURE_WAVES_RE.sub(lambda match: " " * len(match.group()), text)


def _sentence_start(text: str) -> str:
    """Capitalize the first word after any Subject role markers."""

    lead = re.match(_RECAP_PREFIX, text)
    start = lead.end() if lead else 0
    return text[:start] + text[start : start + 1].upper() + text[start + 1 :]


def _rejoined_wave_clauses(
    clauses: Sequence[str],
    joins: Sequence[str],
    kept: Sequence[tuple[int, str]],
    *,
    separate: bool,
) -> list[str]:
    """Rejoin surviving clauses of a split wave sentence with their original conjunctions, restoring
    the leading subject, role markers, and introductory phrase when a clause starts a new sentence."""

    if not kept:
        return []
    subject = _WAVE_SENTENCE_SUBJECT_RE.match(clauses[0])
    sentences: list[str] = []
    for index, clause in kept:
        text = clause.strip()
        if sentences and (not separate or subject is None):
            sentences[-1] = sentences[-1].rstrip(" ,.。") + joins[index - 1] + text
            continue
        if index and subject is not None:
            lead = "" if sentences else subject["lead"] + (subject["intro"] or "")
            if _SUBJECTLESS_WAVE_CLAUSE_RE.match(text):
                verb, rest = re.match(r"(\w+)(.*)", text, re.S).groups()
                singular, plural = _LEADING_GERUND_FORMS.get(
                    verb.casefold(), (verb, verb)
                )
                if verb.casefold() in _LEADING_GERUND_FORMS:
                    verb = (
                        plural if subject["subject"].casefold() == "they" else singular
                    )
                text = f"{lead}{subject['subject']} {verb}{rest}"
            else:
                text = lead + text
        sentences.append(_sentence_start(text) if index else text)
    return sentences


def _reference_caption_spans(
    text: str, layers: Sequence[R2VReferenceLayer]
) -> list[tuple[int, int]]:
    """Where a field quotes a reference caption verbatim."""

    spans = []
    for layer in layers:
        description = layer.reference.description
        for caption in {
            description.strip().rstrip(". "),
            " ".join(description.split()).rstrip(". "),
        }:
            if len(caption) < 12:
                continue
            start = text.find(caption)
            while start != -1:
                spans.append((start, start + len(caption)))
                start = text.find(caption, start + 1)
    return spans


def _constrain_reference_hand_waves(
    prompt: Mapping[str, object], layers: Sequence[R2VReferenceLayer]
) -> dict[str, str]:
    """Constrain bare-hand waving to available hand support while preserving independent facial prose,
    held-object waves, and reference placement sentences."""

    result = dict(prompt)
    booked = _occupied_hands(layers)
    support = {
        **prompt,
        "Subject": _without_composed_queue_layers(str(prompt.get("Subject") or "")),
    }
    camera_hands = r2v_camera_holding_state(support).hands
    booked |= camera_hands | _native_prop_hands(support, camera_hands=camera_hands)
    native_names = [
        re.sub(
            r"^(?:a|an|the|her|his|their|its)\s+", "", match.group("noun"), flags=re.I
        )
        for prop in r2v_native_held_props(support)
        if (match := _HELD_PROP_NOUN_RE.search(prop.sentence)) is not None
    ]
    for name, side in re.findall(
        r"The ([^.]{1,80}?) from the first frame stays in the subject's (left|right|other) hand",
        support["Subject"],
    ):
        booked |= frozenset({side}) if side != "other" else frozenset({"left", "right"})
        native_names.append(name)
    if not booked:
        return result
    free = {"left", "right"} - booked
    actor_owner = _rest_actor_owner(support["Subject"])
    for field in ("Subject", "Emotion", "Performance"):
        text = str(result.get(field) or "")
        retained = []
        changed = False
        captions = _reference_caption_spans(text, layers)
        end = 0
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            start = text.find(sentence, end)
            end = start + len(sentence)
            if (
                not _HAND_WAVE_WORD.search(_gesture_wave_view(sentence))
                or _REFERENCE_GUIDANCE_LEAD_RE.match(sentence)
                or any(first < end and start < last for first, last in captions)
                or (
                    field == "Subject"
                    and (
                        _QUEUE_LAYER_SUBJECT_RE.search(sentence)
                        or _STATIC_SUBJECT_SENTENCE_RE.match(sentence)
                    )
                )
            ):
                retained.append(sentence)
                continue
            compound = _FREE_WAVE_COMPOUND_MOTION_RE.fullmatch(sentence.strip())
            if compound is not None and _gaze_actor_owner(sentence) == actor_owner:
                if compound["side"].casefold() in free:
                    retained.append(sentence)
                else:
                    changed = True
                continue
            clauses = _WAVE_CLAUSE_JOIN.split(sentence)
            joins = [match.group() for match in _WAVE_CLAUSE_JOIN.finditer(sentence)]
            separate = len(clauses) > 1 and any(
                _is_visible_prop_hold(clause) for clause in clauses
            )
            if separate:
                changed = True
            kept: list[tuple[int, str]] = []
            for index, clause in enumerate(clauses):
                if "wave" not in _hand_action_families(clause):
                    kept.append((index, clause))
                    continue
                wave = _HAND_WAVE_WORD.search(_gesture_wave_view(clause))
                if (
                    wave is None
                    or _NEGATED_WAVE_LEAD.search(clause[: wave.start()])
                    or re.match(r"\s+of\b", clause[wave.end() :], re.I)
                ):
                    kept.append((index, clause))
                    continue
                target = _WAVED_TARGET.search(clause)
                target_text = target.group("target") if target else ""
                target_words = set(re.findall(r"[a-z]+", target_text.casefold())) - {
                    "a",
                    "an",
                    "the",
                    "this",
                    "that",
                    "his",
                    "her",
                    "its",
                    "their",
                    "gently",
                    "softly",
                    "slowly",
                    "quickly",
                    "steadily",
                    "briefly",
                    "little",
                    "bit",
                    "lot",
                    "once",
                    "twice",
                }
                director_target = target_words and any(
                    target_words
                    <= set(
                        re.findall(r"[a-z]+", layer.reference.description.casefold())
                    )
                    for layer in layers
                    if layer.application_kind == "object"
                )
                if (
                    target_text
                    and not re.search(
                        r"\b(?:hands?|arms?|palms?|wrists?|fingers?)\b",
                        target_text,
                        re.I,
                    )
                    and (
                        _object_layers_named(target_text, layers)
                        or director_target
                        or re.match(r"(?:it|them)\b", target_text, re.I)
                        or any(
                            re.search(
                                rf"\b{re.escape(name.strip())}\b", target_text, re.I
                            )
                            for name in native_names
                        )
                    )
                ):
                    kept.append((index, clause))
                    continue
                actor = _WAVE_HAND.search(clause, wave.end())
                if actor and re.search(
                    r"[,;]|\b(?:while|as|and|then|keep\w*|hold\w*|support\w*)\b",
                    clause[wave.end() : actor.start()],
                    re.I,
                ):
                    actor = None
                if actor is None:
                    preceding = list(_WAVE_HAND.finditer(clause, 0, wave.start()))
                    if preceding and re.fullmatch(
                        r"\s*(?:(?:is|are|was|were)\s+)?(?:\w+ly\s+){0,2}",
                        clause[preceding[-1].end() : wave.start()],
                        re.I,
                    ):
                        actor = preceding[-1]
                actor_side = (actor.group("side") or "").casefold() if actor else ""
                sides = (
                    {"left", "right"}
                    if actor_side in {"both", "two"}
                    else {actor_side}
                    if actor_side
                    else set()
                )
                if sides and not sides & booked:
                    kept.append((index, clause))
                    continue
                changed = True
                if not free or len(sides) == 1:
                    continue
                side = next(iter(free))
                hand = f"the free {side} hand"
                adapted = (
                    clause[: actor.start()] + hand + clause[actor.end() :]
                    if actor
                    else clause[: wave.end()] + f" with {hand}" + clause[wave.end() :]
                )
                adapted = re.sub(r"\bwrists\b", "wrist", adapted, flags=re.I)
                kept.append((index, adapted))
            retained.extend(
                _rejoined_wave_clauses(clauses, joins, kept, separate=separate)
            )
        if changed:
            result[field] = " ".join(
                clause.strip(" ,.。") + "."
                for clause in retained
                if clause.strip(" ,.。")
            )
    return result


_SIDED_HAND_PART = re.compile(
    r"\b(?P<side>left|right)\s+(?:(?:index|middle|ring|little|pinky)\s+)?"
    r"(?:hand|arm|palm|finger|thumb)\b",
    re.I,
)
_DEMONSTRATIVE_HAND = re.compile(r"\b(?:that|this|the same)\s+hand\b", re.I)
_HAND_PLACING_VERB = (
    r"(?:put(?:s|ting)?|rest(?:s|ed|ing)?|set(?:s|ting)?|plac(?:e|es|ed|ing)|lay(?:s|ing)?|"
    r"laid|lower(?:s|ed|ing)?|plant(?:s|ed|ing)?|park(?:s|ed|ing)?|bring(?:s|ing)?|brought|"
    r"return(?:s|ed|ing)?|drop(?:s|ped|ping)?|settl(?:e|es|ed|ing))"
)
_PLACED_HAND = (
    r"(?:(?:(?:her|his|their|its|the)\s+)?(?P<side>left|right)\s+(?:hand|arm)"
    r"|(?P<same>(?:(?:that|this)(?:\s+same)?|the\s+same)\s+(?:hand|arm))"
    r"|(?P<pronoun>it))\b"
)
_PLACED_HAND_MANNER = (
    r"(?:\s+(?:back|slowly|gently|softly|smoothly|naturally|calmly|steadily|carefully|"
    r"loosely|all\s+the\s+way))*"
)
_PLACED_HAND_TARGET = re.compile(
    rf"(?P<verb>{_HAND_PLACING_VERB})\s+{_PLACED_HAND}{_PLACED_HAND_MANNER}"
    r"\s+(?:on|onto|against|down|to|toward|towards|at|by|in|into|beside)\b",
    re.I,
)
_PLACED_HAND_LEAD = re.compile(
    rf"(?:\b(?P<verb>{_HAND_PLACING_VERB})\s+{_PLACED_HAND}"
    r"|\b(?:her|his|their)\s+(?P<resting>left|right)\s+(?:hand|arm)\s+"
    r"(?:rests?|hangs?|stays?|remains?|settles?|drops?|falls?|returns?|comes?\s+to\s+rest))"
    rf"{_PLACED_HAND_MANNER}(?:\s+down)?(?:\s+to\s+rest)?\s*$",
    re.I,
)
_HAND_PRONOUN_VERB_RE = re.compile(
    r"lower(?:s|ed|ing)?|rest(?:s|ed|ing)?|return(?:s|ed|ing)?|bring(?:s|ing)?|brought|"
    r"drop(?:s|ped|ping)?|settl(?:e|es|ed|ing)",
    re.I,
)
_HAND_RETURN_RE = re.compile(r"\b(?:back|return(?:s|ed|ing)?)\b", re.I)
_HAND_OUTWARD_MOTION_RE = re.compile(
    r"\b(?:rais|lift|wav|extend|reach|stretch|swing|swung|open|point|gestur)\w*\b", re.I
)
_PRONOUN_ANTECEDENT_START_RE = re.compile(
    r"\b(?:(?P<pronoun>it)\b|(?:the|a|an|this|that|these|those|her|his|their|its|my|your)\s+)",
    re.I,
)
_HAND_GOVERNS_PRONOUN_RE = re.compile(
    r"\b(?:hands?|arms?)\s+(?:\w+ly\s+)?\w+\s*$", re.I
)
_PREPOSITION_BEFORE_RE = re.compile(
    r"\b(?:from|at|to|toward|towards|with|using|in|into|on|onto|near|by|above|over|under|"
    r"beside|behind|across|around|through|along|against|of|for|between|below|beneath|past|"
    r"within|without|until|after|before)\s+$",
    re.I,
)
_PRONOUN_SKIPPED_NOUN_RE = re.compile(
    r"(?:(?:open|raised|free|left|right|small|little|quick|brief|friendly|gentle|"
    r"cheerful|single|short)\s+)*"
    r"(?:palms?|fingers?|fingertips?|wrists?|thumbs?|knuckles|waves?|gestures?|greetings?|"
    r"salutes?|thumbs[- ]up|peace\s+signs?)\b",
    re.I,
)
_SIDED_HAND_NOUN_RE = re.compile(
    r"(?:(?:raised|lifted|free|open|extended)\s+)*(?P<side>left|right)\s+(?:hand|arm|forearm)\b",
    re.I,
)


def _resolve_sided_hand_for_guard(sentence: str) -> str:
    """Resolve only an explicit same-sentence hand antecedent, for validation."""

    parts = list(_SIDED_HAND_PART.finditer(sentence))
    sides = {part.group("side").casefold() for part in parts}
    if len(sides) == 1:
        side = next(iter(sides))
        first_end = parts[0].end()
        sentence = _DEMONSTRATIVE_HAND.sub(
            lambda match: (
                f"{side} hand" if match.start() >= first_end else match.group()
            ),
            sentence,
        )
    return sentence


_CONTINUED_HAND_RE = re.compile(
    r"\b(?:(?:that|this)(?:\s+same)?|the\s+same|her|his|their)\s+(?P<noun>hand|arm|wrist|palm)\b",
    re.I,
)
_ENDPOINT_SIDE_RE = re.compile(r"\b(?P<side>left|right)\s+side\b", re.I)
_CONTINUED_PRONOUN_RE = re.compile(r"\bit\b", re.I)
_PLURAL_LIMBS_RE = re.compile(r"\b(?:hands|arms)\b", re.I)
_LEADING_TIME_CLAUSE_RE = re.compile(
    r"^(?:after|once|when|then|next|finally|afterwards?)\b[^,.;]{0,80},\s*", re.I
)
_OWNER_SUBJECTS = {"her": "She", "his": "He", "their": "They"}


_CONTINUATION_VERB = (
    r"wav(?:e|es|ed|ing)|lower(?:s|ed|ing)?|rest(?:s|ed|ing)?|return(?:s|ed|ing)?|"
    r"settl(?:e|es|ed|ing)|mov(?:e|es|ed|ing)|open(?:s|ed|ing)?|lift(?:s|ed|ing)?|"
    r"rais(?:e|es|ed|ing)|bring(?:s|ing)?|brought"
)
_CONTINUATION_LEAD_RE = re.compile(
    r"^(?:(?:after|once)\s+(?:completing|finishing)\s+(?:(?:the|her|his|their)\s+)?"
    r"(?:\w+\s+){0,2}waves?|then|next|finally),\s*",
    re.I,
)
_CONTINUATION_SUBJECT_RE = re.compile(r"^(?:she|he|they)\s+(?:then\s+)?", re.I)
_CONTINUATION_CLAUSE_SPLIT_RE = re.compile(
    rf",?\s+(?:and\s+)?then\s+|,\s+and\s+|\s+and\s+(?=(?:\w+ly\s+)?(?:{_CONTINUATION_VERB})\b)"
    r"|,\s+(?=(?:\w+ly\s+)?\w+ing\b)",
    re.I,
)
_CONTINUATION_CLAUSE_RE = re.compile(
    rf"^(?:\w+ly\s+)?(?P<verb>{_CONTINUATION_VERB})\b", re.I
)
_CONTINUATION_FORBIDDEN_RE = re.compile(
    r"\b(?:other|opposite|another|both|each|while|whilst|as|after|before|"
    r"hold\w*|grip\w*|handle\w*|take|takes|took|taking|pass\w*|transfer\w*|switch\w*|"
    r"swap\w*|give\w*|gave|offer\w*|throw\w*|threw|toss\w*|drop\w*|releas\w*|let|lets|"
    r"letting|set|sets|setting|put\w*|plac\w*|sip\w*|drink\w*|clap\w*|tighten\w*|grab\w*|"
    r"pick\w*|catch\w*|handing)\b",
    re.I,
)
_CONTINUATION_OWN_IT_RE = re.compile(
    rf"\b(?:{_CONTINUATION_VERB})\s+it\b|\bit\s+(?:\w+ly\s+)?(?:rests?|returns?|settles?|"
    r"comes?\s+to\s+rest)\b",
    re.I,
)


def _moves_only_the_free_hand(sentence: str) -> bool:
    """Whether a continuation does nothing but wave, lower or return one hand."""

    text = _CONTINUATION_LEAD_RE.sub("", sentence.strip().rstrip(".!"), count=1)
    subject = _CONTINUATION_SUBJECT_RE.match(text)
    if subject is None:
        return False
    text = text[subject.end() :]
    if _CONTINUATION_FORBIDDEN_RE.search(text) or re.search(
        r"\bit\b", _CONTINUATION_OWN_IT_RE.sub(" ", text), re.I
    ):
        return False
    for clause in _CONTINUATION_CLAUSE_SPLIT_RE.split(text):
        clause = clause.strip()
        verb = _CONTINUATION_CLAUSE_RE.match(clause)
        if verb is None or (
            verb["verb"].casefold().startswith(("bring", "brought"))
            and not re.search(r"\bback\b", clause, re.I)
        ):
            return False
    return True


def _clause_owner(sentence: str) -> str | None:
    """The acting subject's possessive, past a leading time clause ("After the wave, she ...")."""

    return _gaze_actor_owner(_LEADING_TIME_CLAUSE_RE.sub("", sentence.strip()))


def _accepted_lift_side(accepted: Sequence[str], owner: str) -> str | None:
    """The one hand the latest accepted hand sentence lifted, if it lifted exactly one."""

    for sentence in reversed(accepted):
        sides = {
            part.group("side").casefold()
            for part in _SIDED_HAND_PART.finditer(sentence)
        }
        if not sides:
            continue
        if (
            len(sides) != 1
            or _BOTH_HANDS_RE.search(sentence)
            or not _HAND_OUTWARD_MOTION_RE.search(sentence)
            or _clause_owner(sentence) != owner
        ):
            return None
        return next(iter(sides))
    return None


def _continued_free_hand(
    sentence: str,
    previous: str,
    occupied: Collection[str],
    accepted: Sequence[str],
    layers: Sequence[R2VReferenceLayer],
) -> str:
    """Resolve unsided or returning hand continuation clauses against the single free hand lifted in
    the preceding accepted sentence for validation, leaving plural, two-handed, object-holding, or
    multi-actor clauses unchanged."""

    owner = _clause_owner(sentence)
    if (
        owner is None
        or _BOTH_HANDS_RE.search(sentence)
        or _PLURAL_LIMBS_RE.search(sentence)
        or _object_layers_named(sentence, layers)
        or not _moves_only_the_free_hand(sentence)
    ):
        return sentence
    named = {
        side for side, pattern in _NAMED_SIDE_RES.items() if pattern.search(sentence)
    }
    if named:
        if len(named) != 1 or not _HAND_RETURN_RE.search(sentence):
            return sentence
        side = next(iter(named))
        if _accepted_lift_side(accepted, owner) != side:
            return sentence
        resolved = sentence
    else:
        if (
            not previous
            or _BOTH_HANDS_RE.search(previous)
            or not _HAND_OUTWARD_MOTION_RE.search(previous)
            or not (
                _CONTINUED_HAND_RE.search(sentence)
                or _CONTINUED_PRONOUN_RE.search(sentence)
            )
        ):
            return sentence
        sides = {
            part.group("side").casefold()
            for part in _SIDED_HAND_PART.finditer(previous)
        }
        if len(sides) != 1 or owner != _clause_owner(previous):
            return sentence
        side = next(iter(sides))
        resolved = _CONTINUED_HAND_RE.sub(
            lambda found: f"{owner} {side} {found['noun']}", sentence
        )
    if side in occupied:
        return sentence
    endpoints = {
        found.group("side").casefold() for found in _ENDPOINT_SIDE_RE.finditer(sentence)
    }
    if endpoints - {side}:
        return sentence
    lifted = f"{_OWNER_SUBJECTS[owner]} lifts {owner} {side} hand"
    return f"{lifted}, then {resolved[:1].lower()}{resolved[1:]}"


def _pronoun_hand_side(before: str) -> str | None:
    """Resolve the hand side referred to by `'it'` from `before` as the last non-prepositional noun
    phrase (ignoring gestures and hands acting on `'it'`, and treating hand parts as the hand),
    falling back to the sole named hand."""

    if _HAND_GOVERNS_PRONOUN_RE.search(before):
        return None
    in_phrases = set()
    for start in reversed(list(_PRONOUN_ANTECEDENT_START_RE.finditer(before))):
        if start.group("pronoun"):
            if _PREPOSITION_BEFORE_RE.search(before[: start.start()]):
                continue
            return _pronoun_hand_side(before[: start.start()])
        rest = before[start.end() :]
        if _PRONOUN_SKIPPED_NOUN_RE.match(rest):
            continue
        sided = _SIDED_HAND_NOUN_RE.match(rest)
        if _PREPOSITION_BEFORE_RE.search(before[: start.start()]):
            if sided:
                in_phrases.add(sided["side"].casefold())
            continue
        return sided["side"].casefold() if sided else None
    return next(iter(in_phrases)) if len(in_phrases) == 1 else None


def _placed_hand_side(sentence: str, match: re.Match[str]) -> str | None:
    """Return the hand side moved by a matched put-down clause (requiring prior outward motion in the
    same sentence for in-phrase returns and resolving `'that same hand'` to the sole earlier side),
    or `None` if unknown."""

    hand = _PLACED_HAND_TARGET.match(sentence, match.start())
    if hand is None:
        verb = re.match(r"\w+", sentence[match.start() :])
        hand = _PLACED_HAND_LEAD.search(sentence, 0, match.start()) or (
            _PLACED_HAND_LEAD.search(sentence, 0, match.start() + verb.end())
            if verb
            else None
        )
        if hand is None:
            return None
    before = sentence[: hand.start()]
    named = hand.group("side") or hand.groupdict().get("resting")
    if named:
        side = named.casefold()
    elif hand.group("same"):
        sides = {
            part.group("side").casefold() for part in _SIDED_HAND_PART.finditer(before)
        }
        side = next(iter(sides)) if len(sides) == 1 else None
    elif hand.group("verb") and _HAND_PRONOUN_VERB_RE.fullmatch(hand.group("verb")):
        side = _pronoun_hand_side(sentence[: hand.start("pronoun")])
    else:
        side = None
    if side is None:
        return None
    if _HAND_RETURN_RE.search(hand.group()) and not (
        _HAND_OUTWARD_MOTION_RE.search(before)
        and any(
            part.group("side").casefold() == side
            for part in _SIDED_HAND_PART.finditer(before)
        )
    ):
        return None
    return side


def _has_reference_placement(
    pattern: re.Pattern[str],
    sentence: str,
    booked_hands: Collection[str],
    layers: Sequence[R2VReferenceLayer],
) -> bool:
    """Return True if the sentence places a held reference on a surface rather than resting a resolved
    free hand."""

    names_reference = bool(_object_layers_named(sentence, layers))
    for match in pattern.finditer(sentence):
        side = None if names_reference else _placed_hand_side(sentence, match)
        if side is None or side in booked_hands:
            return True
    return False


def _commands_a_booked_limb(
    sentence: str,
    booked_hands: Collection[str],
    layers: Sequence[R2VReferenceLayer] = (),
) -> bool:
    """Return True if an action sentence moves a hand currently holding a queued object, treating
    unsided limb clauses as affecting all booked hands while exempting pure overhead raises when the
    queue places the object overhead."""

    if not booked_hands:
        return False
    if _raises_a_held_object(
        sentence, layers
    ) and not _LOWERING_A_HELD_OBJECT_RE.search(sentence):
        return False
    if _BOTH_HANDS_RE.search(sentence):
        return True
    if any(_SIDED_LIMB_PATTERNS[hand].search(sentence) for hand in booked_hands):
        return True
    named_sides = {
        side for side, pattern in _NAMED_SIDE_RES.items() if pattern.search(sentence)
    }
    if named_sides and not named_sides & set(booked_hands):
        return False
    unsided = sentence
    for pattern in _SIDED_LIMB_PATTERNS.values():
        unsided = pattern.sub(" ", unsided)
    return bool(_ANY_UPPER_LIMB_RE.search(unsided))


_RAISING_VERB_RE = re.compile(
    r"\b(?:lifts?|lifting|raises?|raising|hoists?|hoisting)\b",
    re.IGNORECASE,
)
_CARRYING_THE_OBJECT_RE = re.compile(
    r"\bextend\w*\b[^.]{0,40}\bupward|\bheld\s+high\b|\babove\s+(?:her|his|their)\s+head\b|\bhug\w*\b|\bwrap\w*\s+(?:her|his|their|both)\s+(?:arms|hands)\s+around\b|\bembrac\w*\b|\bcradl\w*\b|\bclutch\w*\b|\bpress\w*\b[^.]{0,30}\bagainst\b",
    re.IGNORECASE,
)
_LOWERING_A_HELD_OBJECT_RE = re.compile(
    r"\b(?:lowers|lowering|lowered|lower(?=\s+(?:it|them|the|her|his|their|both|one)\b)"
    r"|set(?:s|ting)?\s+(?:it\s+|them\s+|the\s+\w+\s+)?down"
    r"|put(?:s|ting)?\s+(?:it\s+|them\s+|the\s+\w+\s+)?down|releas(?:e|es|ing)|drops?|dropping"
    r"|lets?\s+(?:go|it\s+fall|the\s+\w+\s+fall)|letting\s+(?:go|it\s+fall)"
    r"|hand(?:s|ing)?\s+(?:it|them|the\s+\w+)\s+(?:to|over)"
    r"|toss(?:es|ing)?|throw(?:s|ing)?|put(?:s|ting)?\s+(?:it|them|the\s+\w+)\s+aside"
    r"|spread(?:s|ing)?\s+both\s+arms|opens?\s+(?:her|his|their)\s+(?:left\s+|right\s+)?hand"
    r"|clap(?:s|ping|ped)?\b[^.]{0,20}\bhands)\b",
    re.IGNORECASE,
)


def _raises_a_held_object(
    sentence: str,
    layers: Sequence[R2VReferenceLayer],
) -> bool:
    """Return True if the sentence explicitly names and raises a queue-held object."""

    if not (
        _RAISING_VERB_RE.search(sentence) or _CARRYING_THE_OBJECT_RE.search(sentence)
    ):
        return False
    return any(
        layer.application_kind == "object"
        and names_r2v_reference_entity(sentence, layer)
        for layer in layers
    )


def _placement_family(slot: str) -> str:
    """Return the side-independent placement family for a slot name."""

    for side in ("left-", "right-"):
        if slot.startswith(side):
            return slot[len(side) :]
    return slot


def _object_layers_named(
    sentence: str,
    layers: Sequence[R2VReferenceLayer],
) -> list[R2VReferenceLayer]:
    """Return the queue-held object layers explicitly named in the sentence."""

    return [
        layer
        for layer in layers
        if layer.application_kind == "object"
        and names_r2v_reference_entity(sentence, layer)
    ]


_HELD_MOTION_NEGATION_RE = re.compile(
    r"\b(?:not|never|stop|cancel|don't|instead|replace|exchange|new|another|different|avoid\w*|refus\w*|without)\b",
    re.IGNORECASE,
)
_HELD_MOTION_MULTIPLE_TARGETS_RE = re.compile(
    r"\bboth\b|\band\s+(?:the|an?)\b", re.IGNORECASE
)
_HELD_RAISE_TARGET_RE = re.compile(
    r"\b(?:lift(?:s|ing)?|rais(?:e|es|ing)|hoist(?:s|ing)?)\s+"
    r"(?P<target>[^.!?;,]+?)(?=\s+\b(?:in|to|toward|towards|closer|while|with|and)\b|[.!?;,]|$)",
    re.IGNORECASE,
)


def _raises_named_target(text: str, layer: R2VReferenceLayer) -> bool:
    return any(
        names_r2v_reference_entity(
            next(value for value in match.groups() if value), layer
        )
        for match in _HELD_RAISE_TARGET_RE.finditer(text)
    )


def recover_r2v_held_object_motion(
    user_speech: str,
    dynamic_sentences: Sequence[str],
    performance: str,
    snapshot: R2VReferenceQueueSnapshot,
) -> str:
    """Recover an unambiguous request-backed raise of an already-held object lost during the
    Performance stage."""

    layers = (*snapshot.layers, *snapshot.held_over_layers)
    requested = _object_layers_named(user_speech, layers)
    if (
        len(requested) != 1
        or not _raises_a_held_object(user_speech, requested)
        or _HELD_MOTION_NEGATION_RE.search(user_speech)
        or _LOWERING_A_HELD_OBJECT_RE.search(user_speech)
        or _HELD_MOTION_MULTIPLE_TARGETS_RE.search(user_speech)
    ):
        return performance
    layer = requested[0]
    if not _raises_named_target(user_speech, layer):
        return performance
    occupied = set(r2v_slot_occupied_hands(layer.semantic_slot))
    if not occupied:
        return performance

    def compatible(sentence: str) -> bool:
        sides = {
            side
            for side, pattern in _NAMED_SIDE_RES.items()
            if pattern.search(sentence)
        }
        return not sides - occupied and not (
            _BOTH_HANDS_RE.search(sentence) and occupied != {"left", "right"}
        )

    if not compatible(user_speech):
        return performance

    def raises_held_target(sentence: str) -> bool:
        return (
            _object_layers_named(sentence, layers) == requested
            and _raises_a_held_object(sentence, requested)
            and _raises_named_target(sentence, layer)
            and compatible(sentence)
            and not _HELD_MOTION_NEGATION_RE.search(sentence)
            and not _LOWERING_A_HELD_OBJECT_RE.search(sentence)
            and _without_generated_reference_conflicts(sentence, layers) == sentence
        )

    candidates = [
        sentence
        for dynamic in dynamic_sentences
        for sentence in _SENTENCE_SPLIT_RE.split(dynamic)
        if raises_held_target(sentence)
    ]
    if len(candidates) != 1:
        return performance
    if any(map(raises_held_target, _SENTENCE_SPLIT_RE.split(performance))):
        return performance
    independent = " ".join(
        sentence
        for sentence in _SENTENCE_SPLIT_RE.split(performance)
        if not names_r2v_reference_entity(sentence, layer)
    )
    retained = _without_generated_reference_conflicts(independent, layers)
    return " ".join(part for part in (candidates[0], retained) if part)


_HELD_MOTION_TEXT_KEY = "_r2v_held_motion_text"
_HELD_MOTION_SOURCE_KEY = "_r2v_held_motion_source"
_HELD_MOTION_CONTROL_KEYS = (_HELD_MOTION_TEXT_KEY, _HELD_MOTION_SOURCE_KEY)


def public_r2v_motion_prompt(prompt: Mapping[str, object]) -> dict:
    """Remove internal recovery control data at public/model prompt boundaries."""

    return {
        key: value
        for key, value in prompt.items()
        if key not in _HELD_MOTION_CONTROL_KEYS
    }


def bind_r2v_held_motion(
    prompt: Mapping[str, str], motion: str, snapshot: R2VReferenceQueueSnapshot
) -> dict[str, str]:
    """Bind the recovered clause, without binding other independently valid actions."""

    layers = _object_layers_named(
        motion, (*snapshot.layers, *snapshot.held_over_layers)
    )
    if len(layers) != 1 or motion not in prompt.get("Performance", ""):
        return dict(prompt)
    layer = layers[0]
    return {
        **prompt,
        _HELD_MOTION_TEXT_KEY: motion,
        _HELD_MOTION_SOURCE_KEY: json.dumps(
            {
                "id": layer.id,
                "slot": layer.semantic_slot,
                "text": motion,
                "sha256": _held_motion_digest(motion),
            },
            sort_keys=True,
        ),
    }


def _held_motion_digest(motion: str) -> str:
    return hashlib.sha256(motion.encode("utf-8")).hexdigest()


def _revalidate_held_motion(
    prompt: Mapping[str, object], snapshot: R2VReferenceQueueSnapshot
) -> dict:
    if not any(key in prompt for key in _HELD_MOTION_CONTROL_KEYS):
        return dict(prompt)
    cleaned = public_r2v_motion_prompt(prompt)
    try:
        source = json.loads(prompt.get(_HELD_MOTION_SOURCE_KEY, ""))
    except (TypeError, ValueError):
        source = None
    authored_motion = prompt.get(_HELD_MOTION_TEXT_KEY)
    bound_motion = source.get("text") if isinstance(source, dict) else None
    performance = str(cleaned.get("Performance") or "")
    present = [
        text
        for text in (authored_motion, bound_motion)
        if isinstance(text, str) and text and text in performance
    ]
    if not present:
        return cleaned
    motion = next(
        (
            text
            for text in present
            if isinstance(source, dict)
            and source.get("sha256") == _held_motion_digest(text)
        ),
        present[0],
    )
    layers = (*snapshot.layers, *snapshot.held_over_layers)
    if isinstance(source, dict) and source.get("kind") == "closed-cycle":
        valid_cycle = (
            set(source) == {"kind", "queue_revision", "bindings", "text", "sha256"}
            and source["queue_revision"] == snapshot.revision
            and source["text"] == authored_motion
            and source["sha256"] == _held_motion_digest(motion)
            and any(
                cycle.text == motion
                and [list(pair) for pair in cycle.bindings] == source["bindings"]
                for cycle in _current_held_cycles(motion, layers)
            )
        )
        if valid_cycle:
            return dict(prompt)
        cleaned["Performance"] = performance.replace(motion, "").strip()
        if not layers:
            for field in ("Subject", "Item", "Additional Information"):
                cleaned[field] = str(snapshot.active_prompt.get(field) or "")
        return cleaned
    valid = (
        isinstance(source, dict)
        and set(source) == {"id", "slot", "text", "sha256"}
        and all(isinstance(value, str) and value for value in source.values())
        and source["text"] == authored_motion
        and source["sha256"] == _held_motion_digest(motion)
        and any(
            layer.id == source["id"]
            and layer.semantic_slot == source["slot"]
            and _raises_named_target(motion, layer)
            for layer in layers
        )
        and _without_generated_reference_conflicts(motion, layers) == motion
    )
    if valid:
        return dict(prompt)
    cleaned["Performance"] = performance.replace(motion, "").strip()
    if not layers:
        for field in ("Subject", "Item", "Additional Information"):
            cleaned[field] = str(snapshot.active_prompt.get(field) or "")
    return cleaned


def _sends_the_object_elsewhere(
    sentence: str,
    layers: Sequence[R2VReferenceLayer],
) -> bool:
    """Return True if an action sentence names a held object and places it at a conflicting known
    destination."""

    for layer in layers:
        if layer.application_kind != "object":
            continue
        if not names_r2v_reference_entity(sentence, layer):
            continue
        own_family = _placement_family(layer.semantic_slot)
        for slot in r2v_named_placement_slots():
            pattern = r2v_object_placement(slot).pattern
            family = _placement_family(slot)
            if family in _REACHABLE_FROM_ANY_HOLD or family == own_family:
                continue
            if family == "shoulder" and not _OBJECT_ONTO_SHOULDER_RE.search(sentence):
                continue
            if pattern and pattern.search(sentence):
                return True
    return False


_OBJECT_ONTO_SHOULDER_RE = re.compile(
    r"\b(?:on|onto|to|over|atop|across)\s+(?:her|his|their|the|one)\s+(?:left\s+|right\s+)?shoulders?\b",
    re.IGNORECASE,
)


_REACHABLE_FROM_ANY_HOLD = frozenset({"hand-extended"})


_ARMS_AT_SIDES_CLAUSE_RE = re.compile(
    r",?\s*(?:keeping|with)\s+(?:her|his|their)\s+(?:both\s+)?arms?\s+"
    r"(?:relaxed|resting|hanging|loose|down|straight)[^.,;]*"
    r"|,?\s*while\s+(?:her|his|their|the)\s+(?:(?:other|free|left|right)\s+)?arm\s+"
    r"(?:hangs?|rests?|stays?|remains?|is|falls?)\s+[^.,;]*",
    re.IGNORECASE,
)
_BODY_PART_LOWERED_RE = re.compile(
    r"\blower(?:s|ing|ed)?\s+(?:both\s+)?(?:(?:her|his|their)\s+)?"
    r"(?:shoulders?|head|chin|gaze|eyes?|brows?|eyelids?|face)\b",
    re.IGNORECASE,
)


def _eye_level_raise(booked_hands: Collection[str]) -> str:
    """A raise of the held object the stage placed overhead, kept as a raise to show it."""

    side = f"{next(iter(booked_hands))} " if len(booked_hands) == 1 else ""
    return (
        f"The character raises the object in her {side}hand a little higher, to eye level in "
        "front of her face, and holds it steady there so it is clearly visible."
    )


_REFERENCE_GAZE_RE = re.compile(
    r"\b(?:gaze|eyes?|look(?:s|ing)?|focus(?:es|ing)?)\b", re.I
)
_DIRECT_REFERENCE_GAZE_START_RE = re.compile(
    r"^(?:he|she|they|the character|the man|the woman)\s+"
    r"(?:(?:gently|slowly|smoothly)\s+)?(?:begins?\s+by\s+)?"
    r"(?:look(?:s|ing)?(?:\s+down)?\s+at|lowers?\s+(?:his|her|their)\s+gaze"
    r"(?:\s+to\s+look)?(?:\s+from\s+the\s+camera)?\s+(?:at|to))\s+",
    re.I,
)
_FORWARD_CAMERA_HEAD_STATE_RE = re.compile(
    r"(?P<owner>his|her|their)\s+head\s+is\s+(?:positioned\s+)?upright\s+and\s+"
    r"facing\s+forward,\s+with\s+(?P=owner)\s+gaze\s+directed\s+straight\s+"
    r"at\s+the\s+camera\.[ ]*",
    re.I,
)
_TILTED_HEAD_FORWARD_EYES_STATE_RE = re.compile(
    r"(?P<tilt>(?P<owner>his|her|their)\s+head\s+is\s+tilted\s+slightly\s+to\s+"
    r"(?P=owner)\s+(?:left|right)),\s+and\s+(?P=owner)\s+"
    r"(?P<color>dark)\s+eyes\s+are\s+directed\s+forward\.[ ]*",
    re.I,
)
_OBSERVED_TILTED_LENS_STATE_RE = re.compile(
    r"(?P<owner>her|his|their)\s+head\s+is\s+(?:(?:visibly|slightly|gently)\s+)?tilted"
    r"(?:,\s+and\s+(?P<actor>she|he|they)\s+looks?\s+directly\s+toward\s+the\s+lens)?[.!]?",
    re.I,
)
_GAZE_HOLD_RELATION_RE = re.compile(
    r"\b(?:at|on|towards?|to|keeping)\s+"
    r"(?P<target>\b(?:the|this|that)\s+"
    r"(?:(?!(?:and|while|then|before|after|in|with|on|to)\b)[\w-]+\s+){0,8}?[\w-]+)"
    r"(?P<hold>\s+(?:(?:securely|firmly|gently)\s+)?"
    r"(?:(?:held|supported)(?:\s+(?:securely|firmly|gently))?\s+)?)"
    r"(?P<relation>(?:in|by|with)\s+"
    r"(?:(?:both|two)\s+(?:of\s+)?)?(?:(?:his|her|their|the)\s+)?"
    r"(?:(?:left|right|both|two)\s+)?(?:hands?|palms?))\b",
    re.I,
)
_GAZE_REFERENCE_CHANGE_RE = re.compile(
    r"\b(?:replac\w*|exchang\w*|switch\w*|transfer\w*|pass\w*|giv\w*|"
    r"releas\w*|drop\w*|throw\w*|toss\w*|pick\w*|put\w*|set\w*)\b",
    re.I,
)
_GAZE_MOTION_VERB_RE = re.compile(
    r"\b(?:lift(?:s|ed|ing)?|rais(?:e|es|ed|ing)|mov(?:e|es|ed|ing)|"
    r"rotat(?:e|es|ed|ing)|turn(?:s|ed|ing)?|shift(?:s|ed|ing)?|"
    r"return(?:s|ed|ing)?|bring(?:s|ing)?|brought)\s+",
    re.I,
)
_GAZE_BODY_TARGET_RE = re.compile(
    r"(?:only\s+)?(?:(?:his|her|their|the)\s+)?(?:(?:upper|lower)\s+)?"
    r"(?:head|neck|eyes?|gaze|face|torso|body)\b",
    re.I,
)
_GAZE_TARGET_JOIN_RE = re.compile(
    r"[,;]\s*(?:and\s+)?|\b(?:and|together with|along with|as well as|plus|with)\s+",
    re.I,
)
_REFERENCE_ACTOR_OWNERS = {
    "he": "his",
    "she": "her",
    "they": "their",
    "the man": "his",
    "the woman": "her",
}
_REFERENCE_ACTORS = frozenset((*_REFERENCE_ACTOR_OWNERS, "the character"))
_REFERENCE_ACTOR_PHRASE = r"(?P<actor>[a-z]+(?:\s+[a-z]+){0,5}?)"
_GAZE_STATIC_HOLD_PREFIX = (
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+(?:holds?|keeps?)\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)"
    r"(?:\s+(?:securely|firmly|gently))?"
    r"(?:\s+(?:held|supported)(?:\s+(?:securely|firmly|gently))?)?\s+in\s+"
    r"(?P<owner>his|her|their)\s+(?P<side>left|right)\s+hand"
)
_GAZE_STATIC_HOLD_LEAD_RE = re.compile(
    _GAZE_STATIC_HOLD_PREFIX + r"(?:\s+at\s+chest\s+level)?[,]\s+"
    r"(?=(?:keeping\s+)?(?P=owner)\s+(?:gaze|eyes)\b|"
    r"(?:then\s+)?(?:(?:smoothly|slowly|gently)\s+)?(?:shifts?|moves?|returns?)\s+"
    r"(?:his|her|their)\s+(?:gaze|eyes)\b)",
    re.I,
)
_GAZE_STATIC_HOLD_TOKEN_CONFLICT_RE = re.compile(
    _GAZE_STATIC_HOLD_PREFIX + r"(?=[^\s.,;:!?])", re.I
)
_GAZE_STATIC_HOLD_CONTEXT = (
    r",?\s+(?:while\s+)?(?:keeping|maintaining)\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)"
    r"\s+(?:securely\s+)?(?:steady\s+)?in\s+(?P<owner>his|her|their)\s+"
    r"(?:(?P<side>left|right)\s+)?hand\b"
)
_GAZE_STATIC_HOLD_CONTEXT_RE = re.compile(_GAZE_STATIC_HOLD_CONTEXT, re.I)
_GAZE_STATIC_HOLD_TAIL_RE = re.compile(
    _GAZE_STATIC_HOLD_CONTEXT
    + r"(?:\s+throughout\s+(?:the|this)\s+transition)?[.!?]?$",
    re.I,
)
_GAZE_POSITION_HOLD_CONTEXT = (
    r",?\s+maintaining\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)['’]s\s+position"
    r"\s+in\s+(?P<owner>his|her|their)\s+(?:(?P<side>left|right)\s+)?hand\b"
)
_GAZE_POSITION_HOLD_CONTEXT_RE = re.compile(_GAZE_POSITION_HOLD_CONTEXT, re.I)
_GAZE_POSITION_HOLD_TAIL_RE = re.compile(
    _GAZE_POSITION_HOLD_CONTEXT
    + r"(?:\s+throughout\s+(?:the|this)\s+transition)?[.!?]?$",
    re.I,
)
_STATIC_REFERENCE_GAZE_RE = re.compile(
    r"(?:keeping\s+)?(?:his|her|their)\s+(?:gaze|eyes)\s+(?:(?:is|are)\s+)?"
    r"(?:directed|focused|fixed)\s+(?:(?:downward|down)"
    r"(?:\s+to\s+(?:inspect|view)\s+the\s+object['’]s\s+surface)?"
    r"|on\s+the\s+object['’]s\s+surface)[.!?]?",
    re.I,
)
_STATIC_NAMED_GAZE_RE = re.compile(
    r"(?:keeping\s+)?(?:his|her|their)\s+(?:gaze|eyes)\s+"
    r"(?:(?:is|are)\s+)?(?:directed|focused|fixed)\s+"
    r"(?:(?:downward|down)\s+(?:at|on|toward|towards)|on)\s+"
    r"the\s+(?P<detail>[\w-]+(?:\s+[\w-]+){0,8})[.!?]?",
    re.I,
)
_HELD_GAZE_TO_CAMERA_RE = re.compile(
    r"(?:then\s+)?(?:(?:smoothly|slowly|gently)\s+)?(?:shifts?|moves?|returns?)\s+"
    r"(?:his|her|their)\s+(?:gaze|eyes)\s+from\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)\s+"
    r"to\s+look\s+(?:directly\s+)?(?:at|into|towards?)\s+"
    r"(?:the\s+)?camera(?:\s+lens)?[.!?]?",
    re.I,
)
_HEAD_RETURN_TO_CAMERA_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:lifts?|raises?)\s+"
    r"(?:his|her|their)\s+head(?:\s+(?:back\s+)?up)?"
    r"(?:,\s*(?:shifting|returning)\s+(?:his|her|their)\s+(?:eyes|gaze)"
    r"(?:\s+(?:upward|up)(?:\s+and\s+forward)?)?)?"
    r"\s+(?:to\s+look|until\s+(?:he|she|they)\s+looks?)\s+"
    r"(?:directly\s+)?(?:at|into|towards?)\s+"
    r"(?:the\s+)?(?:camera(?:\s+lens)?|lens)[.!?]?",
    re.I,
)
_HEAD_AND_EYES_TO_CAMERA_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:shifts?|turns?)\s+"
    r"(?:his|her|their)\s+(?:head and eyes|eyes and head)\s+(?:(?:upward|up)\s+)?to\s+look\s+"
    r"(?:directly\s+)?(?:forward\s+)?(?:at|into|towards?)\s+"
    r"(?:the\s+)?camera(?:\s+lens)?[.!?]?",
    re.I,
)
_HEAD_CAMERA_COORDINATED_RETURN_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:lifts?|raises?)\s+"
    r"(?:his|her|their)\s+head(?:\s+(?:smoothly|slowly|gently))?[,]\s+"
    r"(?:shifting|returning)\s+(?:his|her|their)\s+(?:eyes and face|face and eyes)\s+"
    r"to\s+look\s+(?:directly\s+)?(?:forward\s+)?(?:at|into|towards?)\s+"
    r"(?:the\s+)?camera(?:\s+lens)?[.!?]?",
    re.I,
)
_GAZE_CAMERA_RETURN_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:turns?|shifts?|returns?|directs?)\s+"
    r"(?:his|her|their)\s+gaze\s+(?:back\s+)?(?:directly\s+)?"
    r"(?:towards?|to)\s+(?:the\s+)?camera(?:\s+lens)?[.!?]?",
    re.I,
)
_HEAD_UPRIGHT_CAMERA_RETURN_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?returns?\s+(?:his|her|their)\s+head\s+"
    r"to\s+an\s+upright\s+position,\s+(?:aligning|directing)\s+"
    r"(?:his|her|their)\s+gaze\s+(?:directly\s+)?(?:towards?|to)\s+"
    r"(?:the\s+)?camera(?:\s+lens)?[.!?]?",
    re.I,
)
_HEAD_AND_GAZE_CAMERA_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?turns?\s+(?:his|her|their)\s+"
    r"(?:head and gaze|gaze and head)\s+to\s+face\s+(?:the\s+)?camera"
    r"(?:\s+lens)?(?:\s+directly)?[.!?]?",
    re.I,
)
_HEAD_FACE_CAMERA_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:rotates?|turns?)\s+"
    r"(?:his|her|their)\s+head\s+to\s+face\s+(?:the\s+)?camera"
    r"(?:\s+lens)?(?:\s+directly)?[.!?]?",
    re.I,
)
_HEAD_INITIAL_ORIENTATION_RE = re.compile(
    rf"{_REFERENCE_ACTOR_PHRASE}\s+(?:begins?|starts?)\s+with\s+"
    r"(?:his|her|their)\s+head\s+(?:slightly\s+)?"
    r"(?:turned\s+away\s+from\s+(?:the\s+)?camera|tilted)[.!?]?",
    re.I,
)
_HEAD_COORDINATED_GAZE_RE = re.compile(
    rf"{_REFERENCE_ACTOR_PHRASE}\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:rotates?|turns?|lifts?|raises?)\s+"
    r"(?:his|her|their)\s+head\s+and\s+(?:shifts?|turns?|directs?)\s+"
    r"(?:his|her|their)\s+gaze\s+(?:upward\s+)?to\s+face\s+(?:the\s+)?camera"
    r"(?:\s+lens)?(?:\s+directly)?[.!?]?",
    re.I,
)
_AFTER_NOD_RE = re.compile(r"^(?:following|after)\s+the\s+nod,\s*(?P<action>.+)$", re.I)
_HEAD_NOD_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:performs?|executes?|gives?|initiates?)\s+(?:one|a)\s+(?:small,?\s+)?(?:gentle\s+)?nod"
    r"(?:(?:,\s*|\s+by\s+)flexing\s+(?:his|her|their)\s+neck\s+"
    r"(?:(?:slightly\s+)?downward|to\s+lower\s+(?:his|her|their)\s+chin\s+slightly)"
    r"(?:\s+toward\s+(?:his|her|their)\s+chest)?"
    r"\s+and\s+(?:then\s+)?returning\s+(?:his|her|their)\s+head"
    r"\s+to\s+(?:an|its)\s+upright(?:,\s*forward-facing)?\s+position)?[.!?]?",
    re.I,
)
_HEAD_UP_GAZE_CAMERA_RE = re.compile(
    r"(?:he|she|they|the character|the man|the woman)\s+(?:then\s+)?"
    r"(?:lifts?|raises?)\s+(?:his|her|their)\s+head\s+(?:back\s+)?up,\s*"
    r"(?:returning|directing)\s+(?:his|her|their)\s+gaze\s+to\s+face\s+"
    r"(?:the\s+)?camera(?:\s+lens)?(?:\s+directly)?[.!?]?",
    re.I,
)
_REFERENCE_OBSERVATION_LEAD = (
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+(?:(?:smoothly|slowly|gently)\s+)?"
    r"(?:lowers?\s+(?:his|her|their)\s+head,\s*"
    r"(?:directing|tilting|bringing)\s+(?:his|her|their)\s+gaze\s+(?:downward|down)\s+"
    r"(?:towards?|to(?:\s+look\s+(?:directly\s+)?at)?)|"
    r"lowers?\s+(?:his|her|their)\s+head,\s*tilting\s+it\s+downward\s+"
    r"so\s+that\s+(?:his|her|their)\s+eyes\s+focus\s+on|"
    r"lowers?\s+(?:his|her|their)\s+head\s+to\s+(?:glance|look)\s+at|"
    r"(?:begins?|starts?)\s+with\s+(?:his|her|their)\s+gaze\s+directed\s+"
    r"(?:downward|down),\s*(?:focusing\s+on|looking\s+at))\s+"
)
_REFERENCE_OBSERVATION_LEAD_RE = re.compile(_REFERENCE_OBSERVATION_LEAD, re.I)
_HEAD_REFERENCE_OBSERVATION_RE = re.compile(
    _REFERENCE_OBSERVATION_LEAD
    + r"(?:the\s+(?P<surface>[\w-]+(?:\s+[\w-]+){0,5})\s+surface\s+of\s+)?"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:[, ]+[\w-]+){0,14}?)\s+"
    r"(?:held\s+(?:(?:securely|steadily)\s+)?)?in\s+(?P<owner>his|her|their)\s+"
    r"(?P<side>left|right)\s+hand"
    r"(?:\s+in\s+front\s+of\s+(?P=owner)\s+torso)?[.!?]?$",
    re.I,
)
_BARE_REFERENCE_GLANCE_RE = re.compile(
    _REFERENCE_OBSERVATION_LEAD
    + r"(?P<target>(?:the|this|that)\s+[\w-]+(?:[, ]+[\w-]+){0,14}?)"
    r"(?:,\s+directing\s+(?P<owner>his|her|their)\s+eyes\s+toward\s+"
    r"the\s+object\s+(?P<holder>he|she|they)\s+(?:is|are)\s+holding)?[.!?]?",
    re.I,
)
_AFTER_REFERENCE_OBSERVATION_RE = re.compile(
    r"^After\s+(?:a|one)\s+(?:(?:brief|short)\s+)?moment\s+of\s+"
    r"(?:looking|gazing)\s+at\s+(?P<target>(?:the|this|that)\s+"
    r"[\w-]+(?:\s+[\w-]+){0,8}),\s*(?P<action>.+)$",
    re.I,
)
_AFTER_OBSERVATION_MOMENT_RE = re.compile(
    r"^After\s+(?:a|one)\s+(?:(?:brief|short)\s+)?moment"
    r"(?:\s+of\s+observation)?,\s*(?P<action>.+)$",
    re.I,
)
_THEN_GAZE_RETURN_RE = re.compile(r"^Then,\s*(?P<action>.+)$", re.I)
_HEAD_RETURN_FROM_REFERENCE_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+(?:lifts?|raises?)\s+"
    r"(?P<owner>his|her|their)\s+head\s+(?:back\s+)?up,\s*"
    r"(?:shifting|returning)\s+(?P=owner)\s+gaze\s+from\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)\s+"
    r"(?P<endpoint>to\s+look\s+(?:directly\s+)?(?:at|into|towards?)\s+"
    r"(?:the\s+)?(?:camera(?:\s+lens)?|lens))[.!?]?",
    re.I,
)
_HEAD_HOLD_APPOSITION_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE},\s*(?=(?:holding|with)\b)", re.I
)
_HEAD_CONTEXT_ACTION_LEAD_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+(?:then\s+)?"
    r"(?:(?:smoothly|slowly|gently)\s+)?(?:"
    r"(?:turns?|rotates?|lowers?|returns?|raises?|lifts?|shifts?|directs?)\s+"
    r"(?:his|her|their)\s+(?:head|gaze|eyes)\b|"
    r"(?:performs?|executes?|gives?|initiates?)\s+(?:one|a)\s+(?:small,?\s+)?(?:gentle\s+)?nod\b|"
    r"(?:begins?|starts?)\s+with\s+(?:his|her|their)\s+head\b)",
    re.I,
)
_GAZE_CONTEXT_START_RE = re.compile(
    r"(?:,\s*(?:while\s+)?|\s+while\s+)(?=(?:keeping|maintaining|supporting)\b|"
    r"with\s+both\s+hands\b|(?:his|her|their)\s+(?:left|right)\s+hand\s+remains\s+"
    r"(?:steady|stable),\s*(?:keeping|maintaining)\b)",
    re.I,
)
_GAZE_CONTEXT_FAMILY_RE = re.compile(
    r"\b(?:positions?\s+of\s+(?:his|her|their)\s+hands|existing\s+hand\s+positions|"
    r"(?:keeping|maintaining)\s+both\s+hands|with\s+both\s+hands)\b",
    re.I,
)
_GAZE_OWNED_HAND_CONTEXT_RE = re.compile(
    r"\b(?:(?:keeping|maintaining)\s+(?:his|her|their)\s+(?:(?:left|right)\s+)?hands?|"
    r"(?:his|her|their)\s+hands\s+remain\w*\s+(?:steady|stable)|"
    r"(?:his|her|their)\s+(?:left|right)\s+hand\s+remains\s+(?:steady|stable),\s*"
    r"(?:keeping|maintaining))\b",
    re.I,
)
_GAZE_SUPPORT_FAMILY_RE = re.compile(r"\bsupporting\s+(?:the|this|that)\b", re.I)
_GAZE_CONTEXT_JOIN_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+|while\s+)?|\s+(?:and|while)\s+)", re.I
)
_GAZE_CURRENT_HANDS_ATOM_RE = re.compile(
    r"(?:maintaining|keeping)\s+the\s+positions?\s+of\s+(?P<owner>his|her|their)\s+"
    r"hands\s+and\s+the\s+(?P<objects>objects?)\s+they\s+hold\b",
    re.I,
)
_GAZE_HAND_STATE_ATOM_RE = re.compile(
    r"(?:(?:maintaining|keeping)\s+)?the\s+existing\s+hand\s+positions\b|"
    r"(?:keeping|maintaining)\s+both\s+hands\s+(?:steady|stable)"
    r"(?:\s+in\s+their\s+(?:respective|current|existing)\s+positions)?\b",
    re.I,
)
_GAZE_OWNED_HAND_STATE_ATOM_RE = re.compile(
    r"(?:(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+hands\s+"
    r"(?:steady|stable)|(?P<finite_owner>his|her|their)\s+hands\s+"
    r"remain\s+(?:steady|stable))\b",
    re.I,
)
_GAZE_SIDED_HAND_STATE_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+"
    r"hand\s+(?:steady|stable)\b",
    re.I,
)
_GAZE_FINITE_SIDED_HAND_STATE_ATOM_RE = re.compile(
    r"(?P<owner>his|her|their)\s+(?P<side>left|right)\s+hand\s+"
    r"remains\s+(?:steady|stable)\b",
    re.I,
)
_GAZE_OBJECT_POSITION_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<target>(?:the|this|that)\s+"
    r"[\w-]+(?:\s+[\w-]+){0,8}?)\s+supported\s+and\s+(?:stable|steady)\s+"
    r"in\s+its\s+(?:original|current)\s+position\b",
    re.I,
)
_GAZE_JOINT_HAND_OBJECT_STATE_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+"
    r"hand\s+and\s+(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)\s+"
    r"(?:completely\s+)?stable\s+and\s+secure\s+in\s+their\s+original\s+position\b",
    re.I,
)
_GAZE_HANDLE_GRIP_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+grip\s+on\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}?)['’]s\s+handle\b",
    re.I,
)
_GAZE_HAND_HANDLE_CONTACT_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+"
    r"hand\s+on\s+the\s+handle\b",
    re.I,
)
_GAZE_GROUP_SUPPORT_ATOM_RE = re.compile(
    r"(?:the\s+objects\s+(?:securely\s+)?supported|"
    r"supporting\s+their\s+respective\s+objects)\s+in\s+front\s+of\s+"
    r"(?P<owner>his|her|their)\s+torso\b",
    re.I,
)
_GAZE_COLLECTIVE_SUPPORT_ATOM_RE = re.compile(
    r"with\s+both\s+hands\s+(?:(?:securely|steadily|firmly)\s+)?holding\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,20}?)\s+"
    r"in\s+front\s+of\s+(?P<owner>his|her|their)\s+torso\b",
    re.I,
)
_OBSERVATION_CONTINUATION_START_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+maintains?\s+this\s+downward\s+orientation\b", re.I
)
_OBSERVATION_CONTINUATION_RE = re.compile(
    _OBSERVATION_CONTINUATION_START_RE.pattern
    + r"(?:\s+for\s+(?:a|one)\s+(?:(?:brief|short)\s+)?moment)?"
    r"(?:,\s*allowing\s+a\s+clear\s+view\s+of\s+"
    r"(?P<target>(?:the|this|that)\s+[\w-]+(?:\s+[\w-]+){0,8}))?,\s*"
    r"(?:before|then)\s+(?P<action>.+)$",
    re.I,
)
_NOD_MAINTENANCE_START_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+maintains?\s+(?:his|her|their)\s+gaze\b", re.I
)
_NOD_MAINTENANCE_RE = re.compile(
    r"(?P<independent>"
    + _NOD_MAINTENANCE_START_RE.pattern.removeprefix("^")
    + r"\s+directly\s+at\s+the\s+camera\s+throughout\s+the\s+movement,\s*"
    r"keeping\s+(?:his|her|their)\s+upper\s+body\s+stable\s+and\s+balanced)"
    r"(?P<support>\s+while\s+the\s+objects\s+remain\s+(?:firmly\s+)?supported\s+"
    r"in\s+their\s+respective\s+hands)?[.!?]?",
    re.I,
)
_GAZE_FORWARD_STATE_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+gaze\s+fixed\s+forward\b",
    re.I,
)
_GAZE_POSTURE_ATOM_RE = re.compile(
    r"(?:maintaining|keeping)\s+(?P<owner>his|her|their)\s+(?:stable|steady)\s+posture\b",
    re.I,
)
_STATIC_GAZE_AFFECT = (
    r"(?:calm|pensive|neutral|composed|soft|gentle|warm|friendly|serene|attentive|"
    r"focused|relaxed|serious|cheerful|natural|pleasant|thoughtful)"
)
_GAZE_EXPRESSION_ATOM_RE = re.compile(
    r"(?:maintaining|keeping)\s+(?P<owner>his|her|their)\s+"
    rf"{_STATIC_GAZE_AFFECT}(?:\s+and\s+{_STATIC_GAZE_AFFECT}){{0,3}}\s+expression\b",
    re.I,
)
_GAZE_SUPPORT_ATOM_RE = re.compile(
    r"(?:supporting|holding)\s+(?P<target>(?:the|this|that|a|an)\s+"
    r"[\w-]+(?:\s+[\w-]+){0,8}?)\s+"
    r"in\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+hand\b",
    re.I,
)
_GAZE_SUPPORT_CONTINUATION_RE = re.compile(
    _GAZE_SUPPORT_ATOM_RE.pattern.removeprefix(r"(?:supporting|holding)\s+"), re.I
)
_GAZE_HAND_SUPPORT_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+"
    r"hand\s+supporting\s+(?P<target>(?:the|this|that)\s+[\w-]+"
    r"(?:\s+[\w-]+){0,8}?)\s+(?:stable|steady)\s+at\s+(?P=owner)\s+side\b",
    re.I,
)
_GAZE_HAND_HOLD_POSITION_ATOM_RE = re.compile(
    r"(?:keeping|maintaining)\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+"
    r"hand\s+holding\s+(?P<target>(?:the|this|that)\s+[\w-]+"
    r"(?:\s+[\w-]+){0,8}?)\s+(?:securely\s+)?in\s+its\s+"
    r"(?:original|current)\s+position\b",
    re.I,
)
_GAZE_FREE_HAND_REST_ATOM_RE = re.compile(
    r"(?P<owner>his|her|their)\s+(?P<side>left|right)\s+hand\s+resting\s+near\s+"
    r"(?P=owner)\s+(?:crossed\s+)?ankles\b",
    re.I,
)


@dataclass(frozen=True)
class _GazeContextClause:
    kind: str
    span: tuple[int, int]
    owner: str = ""
    target: str = ""
    side: str = ""
    object_count: int | None = None


@dataclass(frozen=True)
class _CurrentHandGazeContext:
    authored: str
    guard: str
    independent: str
    bindings: tuple[tuple[str, str, str], ...]
    action_bindings: tuple[tuple[str, str, str], ...] = ()


_HEAD_GAZE_CONTEXT_ACTIONS = (
    _GAZE_CAMERA_RETURN_RE,
    _HEAD_UPRIGHT_CAMERA_RETURN_RE,
    _HEAD_AND_GAZE_CAMERA_RE,
    _HEAD_RETURN_TO_CAMERA_RE,
    _HEAD_AND_EYES_TO_CAMERA_RE,
    _HEAD_CAMERA_COORDINATED_RETURN_RE,
    _HEAD_FACE_CAMERA_RE,
    _HEAD_INITIAL_ORIENTATION_RE,
    _HEAD_COORDINATED_GAZE_RE,
    _HEAD_NOD_RE,
    _HEAD_UP_GAZE_CAMERA_RE,
)


def _current_gaze_target(
    target: str, layers: Sequence[R2VReferenceLayer]
) -> R2VReferenceLayer | None:
    """A compound observation names one container and its explicitly owned contents."""

    parts = re.split(r"\s+(?:with|containing)\s+", target, flags=re.I)
    if len(parts) == 1:
        return _gaze_target_layer(target, layers, strict_context=True)
    if len(parts) != 2:
        return None
    primary = _gaze_target_layer(parts[0], layers, strict_context=True)
    component = _gaze_target_layer(parts[1], layers, strict_context=True)
    if primary is None or component != primary:
        return None

    def words(value: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", value.casefold())) - {
            "the",
            "this",
            "that",
            "a",
            "an",
        }

    head = re.split(r"\bcontaining\b", _reference_entity_head(primary), maxsplit=1)[
        0
    ].strip()
    if not words(parts[0]) <= words(head):
        head = re.split(
            r"[;.!?\n]|\b(?:with|without|in|on|at|against|near|beside|behind|under|above|"
            r"holding|held|wearing|featuring|containing|that|which|whose|and|or)\b",
            primary.reference.description.casefold(),
            maxsplit=1,
        )[0].strip()
        if not re.fullmatch(r"(?:a|an|the)\s+(?:[\w-]+,?\s+){0,12}[\w-]+", head):
            return None
        if words(head) & {"another", "other", "second"} or re.search(
            r"\s(?:a|an|the)\s", re.sub(r"^(?:a|an|the)\s+", "", head), re.I
        ):
            return None
    if not words(parts[0]) <= words(head):
        return None
    noun = re.findall(r"[a-z0-9]+", head)[-1]
    relation = re.search(
        rf"(?:^|[.!?;]\s+)The\s+{re.escape(noun)}\s+contains\s+"
        r"(?P<contents>[^,.;!?]+)",
        primary.reference.description,
        re.I,
    )
    components = None
    if relation is not None:
        contents = re.split(
            r"\b(?:with|in|on|at|beside|behind|near|against|and|or)\b",
            relation["contents"],
            maxsplit=1,
            flags=re.I,
        )[0]
    else:
        description = re.split(r"[.!?;\n]", primary.reference.description, maxsplit=1)[
            0
        ]
        relation = re.search(r"\bcontaining\s+(?P<contents>.+)$", description, re.I)
        if relation is None:
            return None
        prefix = description[: relation.start()].strip(" ,")
        primary_noun = re.findall(r"[a-z0-9]+", parts[0].casefold())[-1]
        primary_name = re.match(
            rf"(?:a|an|the)\s+(?:[\w-]+,?\s+){{0,12}}?{re.escape(primary_noun)}\b",
            prefix,
            re.I,
        )
        if primary_name is None or not words(parts[0]) <= words(primary_name[0]):
            return None
        modifiers = prefix[primary_name.end() :].strip(" ,")
        property_modifiers = (
            r"(?:(?!(?:with|of|in|on|at|and|or|a|an|the|containing)\b)[\w-]+,?\s+){0,8}"
        )
        if modifiers and not re.fullmatch(
            rf"with\s+(?:a|an|the)\s+{property_modifiers}"
            r"(?:surface|finish|texture|rim|base|handle|lid)"
            rf"(?:\s+and\s+(?:a|an|the)\s+{property_modifiers}"
            r"(?:surface|finish|texture|rim|base|handle|lid))*",
            modifiers,
            re.I,
        ):
            return None
        contents = relation["contents"]
        if re.search(
            r"\b(?:another|other|second|drawing|image|picture)\b", prefix, re.I
        ):
            return None
        descriptor = (
            r"(?!(?:a|an|the|of|with|in|on|at|to|from|and|or|that|which|who|whose|"
            r"below|above|under|over|outside|inside|near|beside|behind|next)\b)"
            r"(?![\w-]*ing\b)[\w-]+"
        )
        simple_np = rf"(?:(?:a|an|the)\s+)?{descriptor}(?:[, ]+{descriptor}){{0,10}}"
        morphology = (
            rf"\s+with\s+(?:{descriptor}[, ]+){{0,10}}(?:leaves|petals|stems|roots|spines)"
            rf"(?:\s+that\s+have\s+(?:{descriptor}[, ]+){{0,8}}(?:tips|edges|veins))?"
        )
        components = []
        for item in re.split(r",?\s+and\s+", contents, flags=re.I):
            match = re.fullmatch(
                rf"(?P<name>{simple_np})(?:{morphology})?", item.strip(), re.I
            )
            if match is None:
                return None
            components.append(match["name"])
    if re.search(
        r"\b(?:not|no|without|beside|behind|near|against|outside|photograph|photo|next\s+to)\b",
        contents,
        re.I,
    ):
        return None
    if components is None:
        components = [
            re.split(r"\b(?:with|in|on|at|of|or)\b", item, maxsplit=1, flags=re.I)[0]
            for item in re.split(r"\s+and\s+", contents, flags=re.I)
        ]
    return (
        primary if any(words(parts[1]) <= words(item) for item in components) else None
    )


def _head_gaze_action_view(
    action: str, layers: Sequence[R2VReferenceLayer], *, actor_owner: str | None = None
) -> tuple[str, str, tuple[R2VReferenceLayer, ...]] | None:
    """Consume one bounded body action and bind any observed reference independently."""

    following_nod = _AFTER_NOD_RE.fullmatch(action)
    if following_nod:
        action = following_nod["action"]
    observed = _AFTER_REFERENCE_OBSERVATION_RE.fullmatch(action)
    target = _current_gaze_target(observed["target"], layers) if observed else None
    core = observed["action"] if observed else action
    owner = _gaze_actor_owner(core)
    if (
        owner is None
        and actor_owner is not None
        and re.match(r"^the character\s+", core, re.I)
        and not re.search(r"\b(?:his|her|their|he|she|they)\b", core, re.I)
    ):
        owner = actor_owner
    if owner is None or (observed and target is None):
        return None
    sequence = re.fullmatch(
        r"(?P<observation>.+?),\s*then\s+(?P<return>.+)", core, re.I
    )
    if sequence is not None:
        observation = _HEAD_REFERENCE_OBSERVATION_RE.fullmatch(sequence["observation"])
        if observation is None:
            return None
        returning = observation["actor"] + " " + sequence["return"]
        if (
            _HEAD_RETURN_TO_CAMERA_RE.fullmatch(returning) is None
            or _gaze_actor_owner(returning) != owner
        ):
            return None
        beginning = _head_gaze_action_view(
            sequence["observation"], layers, actor_owner=owner
        )
        if beginning is None:
            return None
        return owner, beginning[1].rstrip(".!? ") + ". " + returning, beginning[2]
    for grammar in _HEAD_GAZE_CONTEXT_ACTIONS:
        matched = grammar.fullmatch(core)
        if matched is not None and (
            "actor" not in matched.groupdict()
            or matched["actor"].casefold() in _REFERENCE_ACTORS
        ):
            return owner, core, ((target,) if target else ())
    gaze = _HEAD_REFERENCE_OBSERVATION_RE.fullmatch(core)
    if gaze is None or observed or gaze["actor"].casefold() not in _REFERENCE_ACTORS:
        return None
    target = _current_gaze_target(gaze["target"], layers)
    primary_target = re.split(
        r"\s+(?:with|containing)\s+", gaze["target"], maxsplit=1, flags=re.I
    )[0]
    if (
        target is None
        or target.semantic_slot != gaze["side"].casefold() + "-hand"
        or not _primary_reference_target_matches(primary_target, target)
    ):
        return None
    return owner, f"{gaze['actor']} looks at the current reference.", (target,)


# The fixed atom grammar one gaze span is consumed by, in match priority order.
# Hoisted so the bounded suffix loop never rebuilds it per iteration.
_GAZE_ATOM_PATTERNS = (
    ("current-hands", _GAZE_CURRENT_HANDS_ATOM_RE),
    ("hand-state", _GAZE_HAND_STATE_ATOM_RE),
    ("hand-state", _GAZE_OWNED_HAND_STATE_ATOM_RE),
    ("sided-hand-state", _GAZE_SIDED_HAND_STATE_ATOM_RE),
    ("sided-hand-state", _GAZE_FINITE_SIDED_HAND_STATE_ATOM_RE),
    ("object-position", _GAZE_OBJECT_POSITION_ATOM_RE),
    ("joint-support", _GAZE_JOINT_HAND_OBJECT_STATE_ATOM_RE),
    ("handle-support", _GAZE_HANDLE_GRIP_ATOM_RE),
    ("handle-contact", _GAZE_HAND_HANDLE_CONTACT_ATOM_RE),
    ("group-support", _GAZE_GROUP_SUPPORT_ATOM_RE),
    ("collective-support", _GAZE_COLLECTIVE_SUPPORT_ATOM_RE),
    ("forward-gaze", _GAZE_FORWARD_STATE_ATOM_RE),
    ("posture", _GAZE_POSTURE_ATOM_RE),
    ("expression", _GAZE_EXPRESSION_ATOM_RE),
    ("side-support", _GAZE_HAND_SUPPORT_ATOM_RE),
    ("hand-hold-position", _GAZE_HAND_HOLD_POSITION_ATOM_RE),
    ("free-hand-rest", _GAZE_FREE_HAND_REST_ATOM_RE),
    ("support", _GAZE_SUPPORT_ATOM_RE),
)


def _gaze_context_clauses(
    text: str, start: int, end: int, owner: str
) -> list[_GazeContextClause] | None:
    """Return typed static spans only after exhaustive bounded suffix consumption."""

    duration = re.search(
        r"\s+throughout\s+(?:the|this)\s+(?:movement|transition)$",
        text[start:end],
        re.I,
    )
    if duration:
        end = start + duration.start()
    clauses = []
    position = start
    while position < end and len(clauses) < 8:
        if clauses and clauses[-1].kind == "support":
            patterns = (*_GAZE_ATOM_PATTERNS, ("support", _GAZE_SUPPORT_CONTINUATION_RE))
        else:
            patterns = _GAZE_ATOM_PATTERNS
        parsed = next(
            (
                (kind, match)
                for kind, pattern in patterns
                if (match := pattern.match(text, position, end))
            ),
            None,
        )
        if parsed is None:
            return None
        kind, match = parsed
        values = match.groupdict()
        clause_owner = str(
            values.get("owner") or values.get("finite_owner") or owner
        ).casefold()
        if clause_owner != owner:
            return None
        clauses.append(
            _GazeContextClause(
                kind,
                match.span(),
                clause_owner,
                str(values.get("target") or ""),
                str(values.get("side") or "").casefold(),
                (2 if values["objects"].casefold() == "objects" else 1)
                if "objects" in values
                else None,
            )
        )
        position = match.end()
        if position == end:
            break
        join = _GAZE_CONTEXT_JOIN_RE.match(text, position, end)
        if join is None:
            return None
        position = join.end()
    return clauses if position == end else None


def _static_support_names_reference(target: str, layer: R2VReferenceLayer) -> bool:
    """Return whether a static support target references this layer by ID or alias."""

    label = re.sub(r"^(?:the|this|that)\s+", "", target, flags=re.I).casefold()
    return label == layer.id.casefold() or label in {
        alias.casefold() for alias in layer.reference.aliases
    }


def _current_hand_gaze_context(
    sentence: str, layers: Sequence[R2VReferenceLayer]
) -> _CurrentHandGazeContext | None:
    """Parse a hand-and-gaze sentence into body actions, support, and target bindings; return None for
    unrelated prose or empty tuples if invalid."""

    apposition = _HEAD_HOLD_APPOSITION_RE.match(sentence)
    temporal = _AFTER_REFERENCE_OBSERVATION_RE.match(sentence)
    generic = _GAZE_CONTEXT_FAMILY_RE.search(sentence)
    head_start = _HEAD_CONTEXT_ACTION_LEAD_RE.match(sentence)
    direct_observation = _HEAD_REFERENCE_OBSERVATION_RE.fullmatch(sentence)
    observation_start = (
        _REFERENCE_OBSERVATION_LEAD_RE.match(sentence)
        and re.search(r"\b(?:begins?|starts?)\s+with\b", sentence, re.I)
        and re.search(
            r"\bheld\s+(?:(?:securely|steadily)\s+)?in\s+"
            r"(?:his|her|their)\s+(?:left|right)\s+hand\b",
            sentence,
            re.I,
        )
    )
    if not (
        apposition
        or temporal
        or generic
        or direct_observation
        or observation_start
        or (
            head_start
            and (
                _GAZE_SUPPORT_FAMILY_RE.search(sentence)
                or _GAZE_OWNED_HAND_CONTEXT_RE.search(sentence)
            )
        )
    ):
        return None
    invalid = _CurrentHandGazeContext("", "", "", ())
    static_spans = []
    action = sentence
    if apposition:
        split = next(
            (
                match.start()
                for match in re.finditer(",", sentence)
                if match.start() >= apposition.end()
                and _HEAD_CONTEXT_ACTION_LEAD_RE.match(
                    apposition["actor"] + " " + sentence[match.end() :].lstrip()
                )
            ),
            None,
        )
        if split is None:
            return None
        static_spans.append((apposition.end(), split))
        action = apposition["actor"] + " " + sentence[split + 1 :].lstrip()
        start = _GAZE_CONTEXT_START_RE.search(sentence, split + 1)
        if start:
            static_spans.append((start.end(), len(sentence.rstrip(".!? "))))
            action = (
                apposition["actor"] + " " + sentence[split + 1 : start.start()].strip()
            )
    else:
        if temporal:
            if temporal["target"].casefold() in {
                "the object",
                "the item",
                "the arrangement",
            }:
                return None
            if not any(
                grammar.match(temporal["action"])
                for grammar in _HEAD_GAZE_CONTEXT_ACTIONS
            ):
                return None
        start = _GAZE_CONTEXT_START_RE.search(sentence)
        if start:
            static_spans.append((start.end(), len(sentence.rstrip(".!? "))))
            action = sentence[: start.start()].strip()
        elif not (temporal or direct_observation or observation_start):
            return invalid
    parsed_action = _head_gaze_action_view(
        action, layers, actor_owner=_gaze_actor_owner(sentence)
    )
    if parsed_action is None:
        return invalid
    owner, guard, action_targets = parsed_action
    clauses = []
    for start, end in static_spans:
        parsed = _gaze_context_clauses(sentence, start, end, owner)
        if not parsed:
            return invalid
        clauses.extend(parsed)
    held = [layer for layer in layers if layer.application_kind == "object"]
    bound = {}
    named_ids = set()
    named_sides = set()
    stated_sides = {
        clause.side for clause in clauses if clause.kind == "sided-hand-state"
    }
    for clause in clauses:
        if clause.kind in {
            "current-hands",
            "hand-state",
            "group-support",
            "collective-support",
        }:
            group_support = clause.kind in {"group-support", "collective-support"}
            hands = [
                set(r2v_slot_occupied_hands(layer.semantic_slot)) for layer in held
            ]
            if (
                not held
                or (
                    clause.object_count is not None and len(held) != clause.object_count
                )
                or (group_support and len(held) != 2)
                or (
                    group_support
                    and any(
                        layer.semantic_slot not in {"left-hand", "right-hand"}
                        for layer in held
                    )
                )
                or not all(hands)
                or set().union(*hands) != {"left", "right"}
                or sum(len(sides) for sides in hands) != 2
            ):
                return invalid
            if clause.kind == "collective-support":
                targets = re.split(r"\s+and\s+", clause.target, flags=re.I)
                named = [
                    _gaze_target_layer(target, held, strict_context=True)
                    for target in targets
                ]
                if (
                    len(named) != 2
                    or None in named
                    or {layer.id for layer in named} != {layer.id for layer in held}
                ):
                    return invalid
                for target, layer in zip(targets, named):
                    label = re.sub(
                        r"^(?:the|this|that)\s+", "", target, flags=re.I
                    ).casefold()
                    if not (
                        label in {alias.casefold() for alias in layer.reference.aliases}
                        or _qualified_gaze_alias_matches(label, layer, r"[a-z0-9]+")
                        or set(re.findall(r"[a-z0-9]+", label))
                        <= set(
                            re.findall(
                                r"[a-z0-9]+",
                                re.split(
                                    r"\bcontaining\b", _reference_entity_head(layer)
                                )[0],
                            )
                        )
                    ):
                        return invalid
            bound.update({layer.id: layer for layer in held})
        elif clause.kind == "sided-hand-state":
            supporting = [
                layer for layer in held if layer.semantic_slot == clause.side + "-hand"
            ]
            if len(supporting) != 1:
                return invalid
            bound[supporting[0].id] = supporting[0]
        elif clause.kind == "free-hand-rest":
            if any(
                clause.side in r2v_slot_occupied_hands(layer.semantic_slot)
                for layer in held
            ):
                return invalid
        elif clause.kind == "handle-contact":
            return invalid
        elif clause.kind in {"handle-support", "object-position"}:
            layer = _gaze_target_layer(clause.target, held, strict_context=True)
            if (
                layer is None
                or layer.semantic_slot not in {side + "-hand" for side in stated_sides}
                or layer.id in named_ids
                or not _static_support_names_reference(clause.target, layer)
            ):
                return invalid
            named_ids.add(layer.id)
            bound[layer.id] = layer
        elif clause.kind == "forward-gaze":
            if "camera" not in action.casefold():
                return invalid
        elif clause.kind in {
            "support",
            "side-support",
            "joint-support",
            "hand-hold-position",
        }:
            target = re.sub(r"^(?:a|an)\s+", "the ", clause.target, flags=re.I)
            layer = _gaze_target_layer(target, layers, strict_context=True)
            if (
                layer is None
                or layer.id in named_ids
                or clause.side in named_sides
                or set(r2v_slot_occupied_hands(layer.semantic_slot)) != {clause.side}
                or (
                    clause.kind
                    in {"side-support", "joint-support", "hand-hold-position"}
                    and layer.semantic_slot != clause.side + "-hand"
                )
                or (
                    clause.kind in {"joint-support", "hand-hold-position"}
                    and not _static_support_names_reference(target, layer)
                )
            ):
                return invalid
            named_ids.add(layer.id)
            named_sides.add(clause.side)
            bound[layer.id] = layer
    if not bound and not action_targets:
        return invalid
    independent = action.rstrip(".!? ")
    retained = [
        sentence[c.span[0] : c.span[1]]
        for c in clauses
        if c.kind in {"expression", "forward-gaze"}
    ]
    if retained:
        independent += ", " + " and ".join(retained)

    def identity(layer: R2VReferenceLayer) -> tuple[str, str, str]:
        return layer.id, layer.application_kind, layer.semantic_slot

    return _CurrentHandGazeContext(
        sentence,
        guard,
        independent + ".",
        tuple(identity(v) for v in bound.values()),
        tuple(identity(v) for v in action_targets),
    )


def _head_gaze_continuation_context(
    sentence: str, previous: str, layers: Sequence[R2VReferenceLayer]
) -> _CurrentHandGazeContext | None:
    """Bind anaphoric head-state continuations to an accepted action and its references."""

    after = _AFTER_OBSERVATION_MOMENT_RE.fullmatch(
        sentence
    ) or _THEN_GAZE_RETURN_RE.fullmatch(sentence)
    if after is not None:
        prior = _current_hand_gaze_context(previous, layers)
        if prior is not None and prior.action_bindings:
            returning = after["action"]
            named = _HEAD_RETURN_FROM_REFERENCE_RE.fullmatch(returning)
            if named is not None:
                target = _current_gaze_target(named["target"], layers)
                if (
                    target is None
                    or (target.id, target.application_kind, target.semantic_slot)
                    not in prior.action_bindings
                ):
                    return _CurrentHandGazeContext("", "", "", ())
                returning = f"{named['actor']} raises {named['owner']} head {named['endpoint']}."
            if (
                len(prior.action_bindings) != 1
                or not any(
                    grammar.fullmatch(returning)
                    for grammar in (_HEAD_UP_GAZE_CAMERA_RE, _HEAD_RETURN_TO_CAMERA_RE)
                )
                or _gaze_actor_owner(after["action"]) != _gaze_actor_owner(previous)
            ):
                return _CurrentHandGazeContext("", "", "", ())
            return _CurrentHandGazeContext(
                sentence, returning, sentence, (), prior.action_bindings
            )

    if _NOD_MAINTENANCE_START_RE.match(sentence) and re.search(
        r"\bthroughout\s+the\s+movement\b", sentence, re.I
    ):
        invalid = _CurrentHandGazeContext("", "", "", ())
        maintenance = _NOD_MAINTENANCE_RE.fullmatch(sentence)
        prior = _current_hand_gaze_context(previous, layers)
        if (
            maintenance is None
            or maintenance["actor"].casefold() not in _REFERENCE_ACTORS
            or not _HEAD_NOD_RE.fullmatch(prior.guard if prior else previous)
            or _gaze_actor_owner(maintenance["independent"])
            != _gaze_actor_owner(previous)
            or (
                maintenance["support"]
                and (
                    prior is None
                    or len(prior.bindings) != 2
                    or {binding[2] for binding in prior.bindings}
                    != {"left-hand", "right-hand"}
                )
            )
        ):
            return invalid
        independent = maintenance["independent"] + "."
        bindings = prior.bindings if maintenance["support"] else ()
        return _CurrentHandGazeContext(sentence, independent, independent, bindings)

    if not _OBSERVATION_CONTINUATION_START_RE.match(sentence):
        return None
    invalid = _CurrentHandGazeContext("", "", "", ())
    continuation = _OBSERVATION_CONTINUATION_RE.fullmatch(sentence)
    prior = _current_hand_gaze_context(previous, layers)
    if (
        continuation is None
        or continuation["actor"].casefold() not in _REFERENCE_ACTORS
        or prior is None
        or len(prior.action_bindings) != 1
    ):
        return invalid
    action = re.sub(
        r"\b(lifting|raising|turning|rotating|shifting|directing)\b",
        lambda match: {
            "lifting": "lifts",
            "raising": "raises",
            "turning": "turns",
            "rotating": "rotates",
            "shifting": "shifts",
            "directing": "directs",
        }[match[1].casefold()],
        continuation["action"],
        flags=re.I,
    )
    action = continuation["actor"] + " " + action
    parsed = _head_gaze_action_view(action, layers)
    if parsed is None or parsed[2] or _gaze_actor_owner(previous) != parsed[0]:
        return invalid
    if continuation["target"]:
        target = _current_gaze_target(continuation["target"], layers)
        if (
            target is None
            or (target.id, target.application_kind, target.semantic_slot)
            not in prior.action_bindings
        ):
            return invalid
    return _CurrentHandGazeContext(
        sentence, parsed[1], sentence, (), prior.action_bindings
    )


_LOWER_GAZE_TO_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+lowers?\s+"
    r"(?:his|her|their)\s+gaze(?:\s+from\s+the\s+camera)?\s+to\s+$",
    re.I,
)
_LOWER_GAZE_START_RE = re.compile(_LOWER_GAZE_TO_RE.pattern.removesuffix("$"), re.I)
_DIRECTED_GAZE_TO_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+(?:(?:slowly|gently|smoothly)\s+)?"
    r"(?:begins?\s+by\s+(?:(?:slowly|gently|smoothly)\s+)?)?"
    r"(?:directs?|directing)\s+(?:his|her|their)\s+gaze\s+(?:downward|down)\s+"
    r"(?:towards?|to)\s+$",
    re.I,
)
_DIRECTED_GAZE_START_RE = re.compile(
    _DIRECTED_GAZE_TO_RE.pattern.removesuffix("$"), re.I
)
_LOWER_GAZE_DETAIL_RE = re.compile(
    r",\s*tilting\s+(?:his|her|their)\s+head\s+(?:slightly\s+)?"
    r"(?:forward\s+and\s+down|downward|down)\s+to\s+(?:view|inspect|focus on)\s+"
    r"the\s+(?P<target>[\w-]+(?:\s+[\w-]+){0,12})[.!?]?",
    re.I,
)
_LOWER_GAZE_STABLE_BODY_RE = re.compile(
    r",\s*keeping\s+(?:his|her|their)\s+(?:head|torso|head and torso)\s+stable"
    r"\s+as\s+(?:he|she|they)\s+(?:directs?\s+(?:his|her|their)\s+attention\s+"
    r"(?:downward|down)|looks?\s+(?:downward|down)\s+at\s+the\s+"
    r"(?P<detail>[\w-]+(?:\s+[\w-]+){0,12}))[.!?]?",
    re.I,
)


def _gaze_actor_owner(sentence: str) -> str | None:
    actor = re.match(
        r"^(?:after\s+(?:a|one)\s+(?:(?:brief|short)\s+)?moment\s+of\s+"
        r"(?:looking|gazing)\s+at\s+the\s+object,\s*)?"
        r"(he|she|they|the character|the man|the woman)\b",
        sentence,
        re.I,
    )
    if actor is None:
        return None
    owner = _REFERENCE_ACTOR_OWNERS.get(actor[1].casefold())
    owners = set(re.findall(r"\b(?:his|her|their)\b", sentence.casefold()))
    if owner is None and len(owners) == 1:
        owner = next(iter(owners))
    pronouns = set(re.findall(r"\b(?:he|she|they)\b", sentence.casefold()))
    if (
        owner is None
        or not owners <= {owner}
        or not pronouns <= {{"his": "he", "her": "she", "their": "they"}[owner]}
    ):
        return None
    return owner


def _gaze_target_layer(
    target: str, layers: Sequence[R2VReferenceLayer], *, strict_context: bool = False
) -> R2VReferenceLayer | None:
    target = re.sub(r"^(?:the|this|that)\s+", "", target, flags=re.I).casefold()
    word_pattern = r"[a-z0-9]+"
    words = set(re.findall(word_pattern, target))
    if strict_context and words & {
        "and",
        "or",
        "new",
        "another",
        "other",
        "with",
        "in",
        "on",
        "to",
    }:
        return None
    named = [
        layer
        for layer in layers
        if layer.application_kind == "object"
        and (
            layer.id.casefold() == target
            or target in {alias.casefold() for alias in layer.reference.aliases}
            or _qualified_gaze_alias_matches(target, layer, word_pattern)
            or words
            and words
            <= set(re.findall(word_pattern, layer.reference.description.casefold()))
        )
    ]
    return named[0] if len(named) == 1 else None


def _primary_reference_target_matches(target: str, layer: R2VReferenceLayer) -> bool:
    """Ground a named observation/display on the first entity, not its parts or neighbors."""

    label = re.sub(r"^(?:the|this|that)\s+", "", target, flags=re.I).casefold()
    aliases = {
        layer.id.casefold(),
        *(alias.casefold() for alias in layer.reference.aliases),
    }
    if label in aliases:
        return True
    primary = re.split(
        r"[;.!?\n]|,\s*(?=(?:a|an|the)\s)|"
        r"\b(?:with|without|of|in|on|at|against|near|beside|behind|under|above|"
        r"holding|held|wearing|shown|presented|featuring|containing|filled|sealed|"
        r"sitting|standing|sits|stands|that|which|whose|and|or|plus)\b",
        layer.reference.description.casefold(),
        maxsplit=1,
    )[0]
    primary_words = re.findall(r"[a-z0-9]+", primary)
    words = re.findall(r"[a-z0-9]+", label)
    if (
        words
        and primary_words
        and words[-1] == primary_words[-1]
        and set(words) <= set(primary_words)
    ):
        return True
    for alias in aliases:
        if label.endswith(" " + alias):
            qualifiers = re.findall(r"[a-z0-9]+", label[: -len(alias)])
            if qualifiers and set(qualifiers) <= set(primary_words):
                return True
    return False


def _qualified_gaze_alias_matches(
    target: str, layer: R2VReferenceLayer, word_pattern: str
) -> bool:
    """Return True if a gaze target's qualifiers match the leading entity phrase of a confirmed alias
    description without inferring names from shape."""

    if not r2v_reference_alias_match(target, layer.reference):
        return False
    grounded = set(re.findall(word_pattern, _reference_entity_head(layer)))
    for alias in layer.reference.aliases:
        match = re.search(rf"\b{re.escape(alias.casefold())}$", target)
        if match is None:
            continue
        qualifier = target[: match.start()].strip()
        words = set(re.findall(word_pattern, qualifier))
        if (
            words
            and words <= grounded
            and not words & {"and", "or", "new", "another", "other"}
        ):
            return True
    return False


def _reference_entity_head(layer: R2VReferenceLayer) -> str:
    """The reference's own leading name, before its parts or surroundings."""

    return re.split(
        r"[,;.!?\n]|\b(?:with|without|in|on|at|against|near|beside|behind|under|above|"
        r"holding|held|wearing|shown|presented|featuring|that|which|whose|"
        r"and|or|plus|as well as)\b",
        layer.reference.description.casefold(),
        maxsplit=1,
    )[0]


_OBSERVATION_DURATION_RE = re.compile(
    r"\s+(?:for\s+(?:(?:a|one)\s+(?:(?:brief|short)\s+)?moment|"
    r"(?:one|two|three|\d+(?:\.\d+)?)\s+seconds?)|briefly)(?P<end>[.!?]?)$",
    re.I,
)


def _without_observation_duration(text: str) -> str:
    """Separate an observation's temporal adjunct from the inspected property."""

    return _OBSERVATION_DURATION_RE.sub(lambda match: match["end"], text)


def _composite_gaze_maintenance_views(
    sentence: str, layers: Sequence[R2VReferenceLayer]
) -> tuple[str, str] | None:
    maintenance = _parse_static_maintenance_tail(sentence)
    if maintenance is None:
        return None
    start, clauses = maintenance
    if not any(clause.kind == "support" for clause in clauses):
        return None
    owner = _gaze_actor_owner(sentence)
    if owner is None:
        return "", ""
    for clause in clauses:
        if clause.owner.casefold() != owner or clause.kind not in {
            "support",
            "posture",
            "body-state",
        }:
            return "", ""
        if clause.kind in {"posture", "body-state"}:
            continue
        layer = _gaze_target_layer(clause.target, layers, strict_context=True)
        if layer is None:
            return "", ""
        side = clause.side.casefold() or layer.semantic_slot.removesuffix("-hand")
        if side not in {"left", "right"} or layer.semantic_slot != side + "-hand":
            return "", ""
    guard = _without_observation_duration(sentence[:start].strip())
    if not any(
        grammar.fullmatch(guard)
        for grammar in (
            _HEAD_RETURN_TO_CAMERA_RE,
            _HEAD_AND_EYES_TO_CAMERA_RE,
            _HEAD_CAMERA_COORDINATED_RETURN_RE,
        )
    ):
        return "", ""
    if not any(
        clause.kind == "body-state" and "head" in clause.target.casefold()
        for clause in clauses
    ):
        return sentence, guard
    maintained = []
    for clause in clauses:
        source = sentence[clause.span[0] : clause.span[1]]
        if clause.kind == "body-state" and clause.target.casefold() == "head":
            continue
        if clause.kind == "body-state" and clause.target.casefold() == "head and torso":
            source = re.sub(r"\bhead and\s+", "", source, flags=re.I)
        maintained.append(source)
    output = (
        sentence[: clauses[0].span[0]]
        + " and ".join(maintained)
        + sentence[clauses[-1].span[1] :]
    )
    return output, guard


_GAZE_LOW_HAND_OBSERVATION_RE = re.compile(
    r"(?P<owner>her|his|their)\s+(?:anatomical\s+)?(?P<side>left|right)\s+"
    r"(?:hand\s+rests\s+near\s+(?P=owner)\s+(?:crossed\s+)?ankles|"
    r"forearm\s+extends\s+downward\s+from\s+its\s+(?:ruffled\s+)?sleeve\s+cuff\s+"
    r"toward\s+(?P=owner)\s+(?P=side)\s+hand\s+near\s+(?P=owner)\s+"
    r"(?:crossed\s+)?ankles)[.!]?",
    re.I,
)


def _without_unsupported_gaze_rest(
    performance: str, layers: Sequence[R2VReferenceLayer], subject: str
) -> str:
    """Remove ungrounded static free-hand rest conjuncts from a gaze sentence while preserving
    validated gaze and held-object relations."""

    if not _GAZE_FREE_HAND_REST_ATOM_RE.search(performance):
        return performance
    current = re.split(r"(?<=[.!?])\s+", clean_subject_roles(subject))
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", performance):
        accepted = _current_hand_gaze_context(sentence, layers)
        start = _GAZE_CONTEXT_START_RE.search(sentence)
        owner = _gaze_actor_owner(sentence)
        if accepted is None or not accepted.authored or start is None or owner is None:
            sentences.append(sentence)
            continue
        clauses = _gaze_context_clauses(
            sentence, start.end(), len(sentence.rstrip(".!? ")), owner
        )
        kept = []
        for clause in clauses or ():
            if clause.kind == "free-hand-rest":
                mentioned = [
                    state
                    for state in current
                    if re.search(
                        rf"\b{owner}\s+(?:anatomical\s+)?{clause.side}\s+(?:hand|forearm)\b",
                        state,
                        re.I,
                    )
                ]
                if not mentioned or not all(
                    _GAZE_LOW_HAND_OBSERVATION_RE.fullmatch(state.strip())
                    for state in mentioned
                ):
                    continue
            kept.append(clause)
        if clauses and kept and len(kept) != len(clauses):
            sentence = (
                sentence[: clauses[0].span[0]]
                + " and ".join(
                    sentence[clause.span[0] : clause.span[1]] for clause in kept
                )
                + sentence[clauses[-1].span[1] :]
            )
        sentences.append(sentence)
    return " ".join(sentences)


def _current_role_aligned_emotion(
    emotion: str,
    *,
    source_subject: str,
    current_subject: str,
    performance: str,
    layers: Sequence[R2VReferenceLayer],
) -> str:
    """Return the Emotion gaze sequence only if its ordered head operations, target, and grounded hand
    conjuncts match the accepted Performance."""

    sources = [current_subject, performance]
    steps = owned_body_motion_steps(performance)
    observed_target = None
    pieces = re.split(r"(?<=[.!?])\s+", performance)
    if len(pieces) == 2:
        observation = _BARE_REFERENCE_GLANCE_RE.fullmatch(pieces[0])
        temporal = _AFTER_OBSERVATION_MOMENT_RE.fullmatch(pieces[1])
        returning = temporal["action"] if temporal else pieces[1]
        owner = _gaze_actor_owner(pieces[0])
        if (
            observation
            and owner is not None
            and _HEAD_RETURN_TO_CAMERA_RE.fullmatch(returning)
            and _gaze_actor_owner(returning) == owner
            and (
                observation["owner"] is None
                or (
                    observation["owner"].casefold() == owner
                    and {"she": "her", "he": "his", "they": "their"}.get(
                        observation["holder"].casefold()
                    )
                    == owner
                )
            )
        ):
            observed_target = _current_gaze_target(observation["target"], layers)
    for sentence in re.split(r"(?<=[.!?])\s+", clean_subject_roles(source_subject)):
        parsed = _current_hand_gaze_context(sentence, layers)
        if (
            parsed is not None
            and parsed.authored == sentence
            and steps
            and owned_body_motion_steps(sentence) == steps
            and steps
            == ((steps[0][0], "head", "lower"), (steps[0][0], "head", "raise"))
            and observed_target is not None
            and {layer.id for layer in _object_layers_named(sentence, layers)}
            == {observed_target.id}
            and _without_unsupported_gaze_rest(sentence, layers, current_subject)
            == sentence
        ):
            sources.append(sentence)
    return without_copied_body_emotion(emotion, body_sources=sources)


def _without_incompatible_gaze_maintenance(
    performance: str, layers: Sequence[R2VReferenceLayer], posture: BodyPostureState
) -> str:
    """Remove only an upright-state conjunct conflicting with the accepted posture."""

    if not posture.horizontal and posture.posture != "crouch":
        return performance
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", performance):
        maintenance = _parse_static_maintenance_tail(sentence)
        accepted = _composite_gaze_maintenance_views(sentence, layers)
        if maintenance is not None and accepted and accepted[0]:
            _, clauses = maintenance
            kept = [clause for clause in clauses if clause.kind != "posture"]
            if kept and len(kept) != len(clauses):
                sentence = (
                    sentence[: clauses[0].span[0]]
                    + " and ".join(
                        sentence[clause.span[0] : clause.span[1]] for clause in kept
                    )
                    + sentence[clauses[-1].span[1] :]
                )
        sentences.append(sentence)
    return " ".join(sentences)


def _static_gaze_context_views(
    sentence: str, layers: Sequence[R2VReferenceLayer]
) -> tuple[str, str] | None:
    """Validate unchanged hand support before inspecting the authored gaze operation, returning None
    for unrecognized prose or empty strings if inconsistent."""

    current_hands = _current_hand_gaze_context(sentence, layers)
    if current_hands is not None:
        return current_hands.authored, current_hands.guard
    composite = _composite_gaze_maintenance_views(sentence, layers)
    if composite is not None:
        return composite
    lead = _GAZE_STATIC_HOLD_LEAD_RE.match(sentence)
    if lead is None and _GAZE_STATIC_HOLD_TOKEN_CONFLICT_RE.match(sentence):
        return "", ""
    support_context = _GAZE_STATIC_HOLD_CONTEXT_RE.search(
        sentence
    ) or _GAZE_POSITION_HOLD_CONTEXT_RE.search(sentence)
    tail = _GAZE_STATIC_HOLD_TAIL_RE.search(
        sentence
    ) or _GAZE_POSITION_HOLD_TAIL_RE.search(sentence)
    if (support_context is not None and tail is None) or (
        lead is not None and lead["actor"].casefold() not in _REFERENCE_ACTORS
    ):
        return "", ""
    if lead is None and tail is None:
        return ("", "") if _has_static_reference_support(sentence) else None
    owner = _gaze_actor_owner(sentence)
    support_layer = None
    for match in (lead, tail):
        if match is None:
            continue
        layer = _gaze_target_layer(match["target"], layers, strict_context=True)
        if layer is None or owner is None or match["owner"].casefold() != owner:
            return "", ""
        side = (match["side"] or layer.semantic_slot.removesuffix("-hand")).casefold()
        if layer.semantic_slot != side + "-hand" or side not in {"left", "right"}:
            return "", ""
        support_layer = layer
    start, end = lead.end() if lead else 0, tail.start() if tail else len(sentence)
    guard = _without_observation_duration(sentence[start:end].strip())
    grammars = (
        (_STATIC_REFERENCE_GAZE_RE,)
        if lead and not tail
        else (
            _HEAD_RETURN_TO_CAMERA_RE,
            _HEAD_AND_EYES_TO_CAMERA_RE,
            _HEAD_CAMERA_COORDINATED_RETURN_RE,
        )
    )
    if lead and not tail and support_layer is not None:
        returning = _HELD_GAZE_TO_CAMERA_RE.fullmatch(guard)
        if returning is not None:
            source = _gaze_target_layer(
                returning["target"], layers, strict_context=True
            )
            return (sentence, guard) if source == support_layer else ("", "")
        named = _STATIC_NAMED_GAZE_RE.fullmatch(guard)
        if named is not None:
            return (
                (sentence, guard)
                if _grounded_reference_detail(named["detail"], support_layer)
                else ("", "")
            )
    if (lead and tail) or not any(grammar.fullmatch(guard) for grammar in grammars):
        return "", ""
    return sentence, guard


def _grounded_reference_detail(detail: str, layer: R2VReferenceLayer) -> bool:
    """Return True if an inspected detail matches a grounded geometry, arrangement, or surface property
    in the reference description without inferring new nouns."""
    inflections = {
        "spherical": "sphere",
        "textured": "texture",
        "arranged": "arrangement",
    }

    def tokens(value: str) -> set[str]:
        return {
            inflections.get(word, word)
            for word in re.findall(r"[a-z0-9]+", value.casefold())
            if word not in {"the", "of", "and", "a", "an"}
        }

    described = re.split(
        r"\b(?:against|behind|beside|next to|alongside|near|in front of|background|backdrop)\b",
        layer.reference.description,
        maxsplit=1,
        flags=re.I,
    )[0]
    requested = tokens(detail)
    return bool(requested) and requested <= tokens(described)


def _gaze_has_prop_motion(sentence: str) -> bool:
    """Keep the local exception from authorizing a separate or shared prop move."""

    for motion in _GAZE_MOTION_VERB_RE.finditer(sentence):
        tail = sentence[motion.end() :]
        if not _GAZE_BODY_TARGET_RE.match(tail):
            return True
        for join in _GAZE_TARGET_JOIN_RE.finditer(tail):
            following = tail[join.end() :]
            if not (
                _GAZE_BODY_TARGET_RE.match(following)
                or _GAZE_MOTION_VERB_RE.match(following)
            ):
                return True
    return False


def _reference_gaze_hold_views(
    sentence: str, layers: Sequence[R2VReferenceLayer]
) -> tuple[str, str] | None:
    """Separate a named gaze target's static hand relation from limb commands, stripping incompatible
    modifiers while keeping compatible ones in the rendered text."""

    parsed_context = _current_hand_gaze_context(sentence, layers)
    if parsed_context is not None:
        return parsed_context.authored, parsed_context.guard
    if not _REFERENCE_GAZE_RE.search(sentence):
        return None
    context = _static_gaze_context_views(sentence, layers)
    local_reference_gaze = (
        _LOWER_GAZE_START_RE.match(sentence) is not None
        or _DIRECTED_GAZE_START_RE.match(sentence) is not None
    )
    invalid = ("", "") if local_reference_gaze or context is not None else None
    if _GAZE_REFERENCE_CHANGE_RE.search(sentence):
        return invalid
    if context is not None:
        return context
    if _gaze_has_prop_motion(sentence):
        return invalid
    output, guard = sentence, sentence
    matches = list(_GAZE_HOLD_RELATION_RE.finditer(sentence))
    if not matches:
        return invalid
    for match in reversed(matches):
        preceding = sentence[: match.start("target")]
        keeping = re.search(r"\bkeeping\s+$", preceding, re.I)
        if keeping and _gaze_actor_owner(sentence) is None:
            return "", ""
        if not _REFERENCE_GAZE_RE.search(preceding) or (
            not keeping
            and not re.search(r"\b(?:at|on|towards?|to)\s+$", preceding, re.I)
        ):
            return invalid
        strict_gaze_relation = (
            re.search(r"\bto\s+$", preceding, re.I) is not None
            or _DIRECTED_GAZE_START_RE.match(sentence) is not None
        )
        if strict_gaze_relation:
            lower = _LOWER_GAZE_TO_RE.fullmatch(
                preceding
            ) or _DIRECTED_GAZE_TO_RE.fullmatch(preceding)
            if (
                lower is None
                or lower["actor"].casefold() not in _REFERENCE_ACTORS
                or _gaze_actor_owner(sentence) is None
            ):
                return invalid
        named = _gaze_target_layer(match["target"], layers)
        if named is None:
            return invalid
        if strict_gaze_relation:
            tail = _without_observation_duration(sentence[match.end() :])
            detail = _LOWER_GAZE_DETAIL_RE.fullmatch(tail)
            stable_observation = _LOWER_GAZE_STABLE_BODY_RE.fullmatch(tail)
            stable_observation_valid = stable_observation is not None and (
                stable_observation["detail"] is None
                or _grounded_reference_detail(stable_observation["detail"], named)
            )
            maintenance = _parse_static_maintenance_tail(tail)
            stable_body = (
                maintenance is not None
                and maintenance[0] == 0
                and all(
                    clause.kind == "body-state"
                    and clause.owner.casefold() == _gaze_actor_owner(sentence)
                    for clause in maintenance[1]
                )
            )
            if (
                tail not in {"", ".", "!", "?"}
                and not stable_body
                and (
                    not stable_observation_valid
                    and (
                        detail is None
                        or not _grounded_reference_detail(detail["target"], named)
                    )
                )
            ):
                return invalid
        occupied = r2v_slot_occupied_hands(named.semantic_slot)
        if not occupied:
            return invalid
        relation = match["relation"]
        sides = {
            side
            for side in ("left", "right")
            if re.search(rf"\b{side}\b", relation, re.I)
        }
        if not sides:
            sides = (
                {"left", "right"}
                if re.search(r"\b(?:both|two|hands|palms)\b", relation, re.I)
                else set(occupied)
                if len(occupied) == 1
                else set()
            )
        if strict_gaze_relation and sides != set(occupied):
            return "", ""
        if keeping and not re.search(r"\b(?:held|supported)\b", match["hold"], re.I):
            return invalid
        start = match.start("relation") - 1 if keeping else match.start("hold")
        guard = guard[:start] + guard[match.end() :]
        if sides != set(occupied):
            output = output[:start] + output[match.end() :]
    if (
        _ANY_UPPER_LIMB_RE.search(guard)
        or _hand_action_families(guard)
        or _without_generated_object_placement(guard) != guard
    ):
        return invalid
    return output, guard


def _without_conflicting_reference_gaze_state(
    subject: str, performance: str, layers: Sequence[R2VReferenceLayer]
) -> str:
    """Remove obsolete pure head-state clauses when superseded by accepted owned head motion or a
    validated reference glance."""

    moving_owners = {
        owner
        for owner, part, _verb in owned_body_motion_steps(performance)
        if part == "head"
    }
    owners = set()
    for sentence in _SENTENCE_SPLIT_RE.split(performance):
        sentence = sentence.strip()
        direct = _DIRECT_REFERENCE_GAZE_START_RE.match(
            sentence
        ) or _DIRECTED_GAZE_START_RE.match(sentence)
        static_context = _static_gaze_context_views(sentence, layers)
        if not (direct or (static_context and static_context[0])) or re.search(
            r"\b(?:not|never|without|if|unless|might|could|would|should|stops?|avoids?)\b",
            sentence,
            re.I,
        ):
            continue
        views = _reference_gaze_hold_views(sentence, layers)
        owner = _gaze_actor_owner(sentence)
        if owner is not None and views is not None and views[0] == sentence:
            owners.add(owner)
    if not owners and not moving_owners:
        return subject
    retained = []
    for sentence in _SENTENCE_SPLIT_RE.split(subject):
        observed = _OBSERVED_TILTED_LENS_STATE_RE.fullmatch(sentence.strip())
        if observed and observed["owner"].casefold() in moving_owners:
            actor = observed["actor"]
            if (
                actor is None
                or {"she": "her", "he": "his", "they": "their"}.get(actor.casefold())
                == observed["owner"].casefold()
            ):
                continue
        state = _FORWARD_CAMERA_HEAD_STATE_RE.fullmatch(sentence.strip())
        if state and state["owner"].casefold() in owners:
            continue
        tilted = _TILTED_HEAD_FORWARD_EYES_STATE_RE.fullmatch(sentence.strip())
        if tilted and tilted["owner"].casefold() in owners:
            sentence = f"{tilted['tilt']}. {tilted['owner'].capitalize()} eyes are {tilted['color']}."
        retained.append(sentence)
    return " ".join(retained)


_ORDERED_ACTION_SUCCESSOR_RE = re.compile(
    r"^(?:(?:he|she|they|the character|the man|the woman)\s+)?"
    r"(?:then|next|finally|afterwards|subsequently|after that|following that|"
    r"(?:following|after)\s+the\s+nod|"
    r"after\s+(?:a|one)\s+(?:(?:brief|short)\s+)?(?:moment|pause)|"
    r"after\s+reaching\b|throughout\s+this\s+movement\b|"
    r"as\s+(?:he|she|they)\s+completes?\s+this\s+\w+\s+action\b|"
    r"(?:immediately\s+)?(?:after|once|when)\s+(?:the\s+)?(?:first|second|third|final|last|that)\s+\w+|"
    r"once\s+(?:he|she|they|the character)\s+(?:has|have)\s+(?:looked|gazed))\b",
    re.I,
)
_PREPARED_HAIR_ACTION_RE = re.compile(
    r"^(?:he|she|they|the character|the man|the woman)\s+"
    r"(?:twists?|coils?|ties?|secures?)\s+(?:the|his|her|their)\s+"
    r"(?:gathered|collected|twisted)\s+hair\b",
    re.I,
)


_FREE_WAVE_SUPPORT_START_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+starts?\s+with\s+(?P<owner>his|her|their)\s+"
    r"(?P<holding_side>left|right)\s+hand\s+securely\s+holding\s+",
    re.I,
)
_FREE_WAVE_SUPPORT_RE = re.compile(
    _FREE_WAVE_SUPPORT_START_RE.pattern
    + r"(?P<target>the\s+[a-z0-9-]+(?:\s+[a-z0-9-]+){0,8}?)\s+by\s+its\s+handle\s+"
    r"in\s+front\s+of\s+(?P=owner)\s+torso,\s*while\s+(?P=owner)\s+"
    r"(?P<moving_side>left|right)\s+hand\s+rests?\s+naturally\s+at\s+(?P=owner)\s+side[.!]?",
    re.I,
)
_FREE_WAVE_MOTION_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+lifts?\s+(?P<owner>his|her|their)\s+"
    r"(?P<side>left|right)\s+hand\s+away\s+from\s+(?P=owner)\s+body\s+toward\s+"
    r"shoulder\s+height\s+and\s+opens?\s+its\s+palm\s+toward\s+the\s+lens\s+"
    r"to\s+wave\s+once[.!]?",
    re.I,
)
_FREE_WAVE_RETURN_START_RE = re.compile(
    r"^After\s+completing\s+the\s+single\s+wave,", re.I
)
_FREE_WAVE_RETURN_RE = re.compile(
    _FREE_WAVE_RETURN_START_RE.pattern
    + rf"\s*(?P<action>{_REFERENCE_ACTOR_PHRASE}\s+lowers?\s+(?P<owner>his|her|their)\s+"
    r"(?P<side>left|right)\s+hand\s+back\s+down\s+along\s+its\s+return\s+path\s+"
    r"until\s+it\s+rests?\s+naturally\s+at\s+(?P=owner)\s+(?P=side)\s+side\s+again)[.!]?",
    re.I,
)
_FREE_WAVE_SUPPORT_END_START_RE = re.compile(
    r"^Throughout\s+this\s+entire\s+sequence,", re.I
)
_FREE_WAVE_SUPPORT_END_RE = re.compile(
    _FREE_WAVE_SUPPORT_END_START_RE.pattern
    + r"\s*(?P<owner>his|her|their)\s+(?P<side>left|right)\s+hand\s+continues?\s+"
    r"to\s+firmly\s+support\s+(?P<target>the\s+[a-z0-9-]+(?:\s+[a-z0-9-]+){0,8}?)\s+"
    r"in\s+its\s+original\s+position\s+without\s+moving\s+or\s+releasing\s+it[.!]?",
    re.I,
)
_FREE_WAVE_COMPOUND_START_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+starts?\s+with\s+(?P<owner>his|her|their)\s+"
    r"(?P<holding_side>left|right)\s+hand\s+holding\s+"
    r"(?P<target>the\s+[a-z0-9-]+(?:\s+[a-z0-9-]+){0,8}?)\s+by\s+its\s+handle\s+"
    r"in\s+front\s+of\s+(?P=owner)\s+torso\s+and\s+(?P=owner)\s+"
    r"(?P<moving_side>left|right)\s+hand\s+resting\s+at\s+(?P=owner)\s+side[.!]?",
    re.I,
)
_FREE_WAVE_COMPOUND_MOTION_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+lifts?\s+(?P<owner>his|her|their)\s+"
    r"(?P<side>left|right)\s+hand\s+away\s+from\s+(?P=owner)\s+body,\s*"
    r"opens?\s+its\s+palm\s+toward\s+the\s+lens,\s*and\s+waves?\s+once\s+"
    r"from\s+the\s+wrist[.!]?",
    re.I,
)
_FREE_WAVE_COMPOUND_RETURN_RE = re.compile(
    rf"^(?P<action>{_REFERENCE_ACTOR_PHRASE}\s+then\s+lowers?\s+"
    r"(?P<return_target>that\s+(?:same\s+)?hand|(?:his|her|their)\s+(?:left|right)\s+hand|"
    r"the\s+[a-z-]+(?:\s+[a-z-]+){0,5})\s+"
    r"along\s+its\s+return\s+path\s+until\s+it\s+rests?\s+naturally\s+at\s+"
    r"(?P<owner>his|her|their)\s+(?P<side>left|right)\s+side\s+again)[.!]?",
    re.I,
)
_FREE_WAVE_COMPOUND_SUPPORT_RE = re.compile(
    r"^(?P<owner>His|Her|Their)\s+(?P<side>left|right)\s+hand\s+continues?\s+to\s+"
    r"support\s+(?P<target>(?:the|another)\s+[a-z-]+(?:\s+[a-z-]+){0,5})\s+securely\s+"
    r"throughout\s+the\s+movement[.!]?",
    re.I,
)


_FREE_WAVE_OPEN_PALM_RE = re.compile(
    rf"^{_REFERENCE_ACTOR_PHRASE}\s+lifts?\s+(?P<owner>his|her|their)\s+"
    r"(?P<side>left|right)\s+hand\s+away\s+from\s+(?P=owner)\s+body\s+toward\s+"
    r"shoulder\s+height\s+and\s+opens?\s+its\s+palm\s+toward\s+the\s+(?:camera\s+)?lens[.!]?",
    re.I,
)
_FREE_WAVE_CONTINUED_RETURN_RE = re.compile(
    rf"^(?P<action>{_REFERENCE_ACTOR_PHRASE}\s+waves?\s+once\s+"
    r"(?:with\s+a\s+clear\s+movement\s+)?from\s+the\s+wrist,\s*then\s+lowers?\s+"
    r"(?P<return_target>that\s+(?:same\s+)?hand)\s+along\s+(?:its\s+return|a\s+natural)\s+"
    r"path\s+until\s+it\s+(?:rests?\s+(?:naturally\s+|back\s+)?|(?:returns?|comes?)\s+to\s+rest\s+)"
    r"at\s+(?P<owner>his|her|their)\s+(?P<side>left|right)\s+side(?:\s+again)?)[.!]?",
    re.I,
)
_FREE_WAVE_STEADY_SUPPORT_RE = re.compile(
    r"^(?:Throughout\s+this\s+(?:entire\s+)?(?:movement|sequence),\s*)?"
    r"(?P<owner>His|Her|Their)\s+(?P<side>left|right)\s+"
    r"hand\s+continues?\s+to\s+(?:firmly\s+|steadily\s+|securely\s+)?support\s+"
    r"(?P<target>the\s+[a-z-]+(?:\s+[a-z-]+){0,5}?)(?:\s+by\s+its\s+handle)?"
    r"(?:\s+in\s+its\s+original\s+position|\s+(?:steadily|securely|firmly)\s+"
    r"throughout\s+the\s+entire\s+(?:sequence|movement))?"
    r"(?:,\s*keeping\s+it\s+(?:raised|steady|stable)(?:\s+and\s+visible)?"
    r"(?:\s+in\s+front\s+of\s+(?P=owner)\s+torso)?)?"
    r"(?:\s+without\s+(?:any\s+change\s+in\s+grip\s+or\s+position|moving\s+or\s+releasing\s+it))?"
    r"[.!]?",
    re.I,
)


def _current_free_hand_wave_guards(
    sentences: Sequence[str],
    layers: Sequence[R2VReferenceLayer],
    actor_owner: str,
    other_occupied_hands: Collection[str],
) -> dict[int, str]:
    """Bind the recorded one-wave return to its free hand and unchanged cup grip."""

    guards = {}
    for index, sentence in enumerate(sentences):
        support = _FREE_WAVE_SUPPORT_END_RE.match(sentence)
        if support is not None:
            bound = _gaze_target_layer(support["target"], layers, strict_context=True)
            if (
                bound is not None
                and bound.semantic_slot != support["side"].casefold() + "-hand"
            ):
                guards[index] = ""
    if len(sentences) != 4:
        return guards
    versions = (
        (
            _FREE_WAVE_SUPPORT_RE,
            _FREE_WAVE_MOTION_RE,
            _FREE_WAVE_RETURN_RE,
            _FREE_WAVE_SUPPORT_END_RE,
        ),
        (
            _FREE_WAVE_COMPOUND_START_RE,
            _FREE_WAVE_COMPOUND_MOTION_RE,
            _FREE_WAVE_COMPOUND_RETURN_RE,
            _FREE_WAVE_COMPOUND_SUPPORT_RE,
        ),
        (
            _FREE_WAVE_SUPPORT_RE,
            _FREE_WAVE_OPEN_PALM_RE,
            _FREE_WAVE_CONTINUED_RETURN_RE,
            _FREE_WAVE_STEADY_SUPPORT_RE,
        ),
    )
    for patterns in versions:
        parsed = [
            pattern.fullmatch(sentence)
            for pattern, sentence in zip(patterns, sentences)
        ]
        if all(part is not None for part in parsed):
            anaphoric_return = patterns[2] in (
                _FREE_WAVE_COMPOUND_RETURN_RE,
                _FREE_WAVE_CONTINUED_RETURN_RE,
            )
            break
    else:
        return guards
    guards = dict.fromkeys(range(4), "")
    if not actor_owner:
        return guards
    start, wave, returning, support = parsed
    if (
        any(
            part["actor"].casefold() not in _REFERENCE_ACTORS
            for part in (start, wave, returning)
        )
        or _gaze_actor_owner(sentences[0]) != actor_owner
        or _gaze_actor_owner(sentences[1]) != actor_owner
        or _gaze_actor_owner(returning["action"]) != actor_owner
        or support["owner"].casefold() != actor_owner
    ):
        return guards
    holding = start["holding_side"].casefold()
    moving = start["moving_side"].casefold()
    occupied = _occupied_object_hands(layers)
    bound = _gaze_target_layer(start["target"], layers, strict_context=True)
    if anaphoric_return and (
        returning["return_target"].casefold()
        not in {
            "that same hand",
            "that hand",
            "the same hand",
            f"{actor_owner} {moving} hand",
        }
        or bound is None
        or _gaze_target_layer(support["target"], layers, strict_context=True) != bound
    ):
        return guards
    if (
        moving in occupied
        or wave["side"].casefold() != moving
        or returning["side"].casefold() != moving
        or support["side"].casefold() != holding
        or bound is None
        or bound.semantic_slot != holding + "-hand"
        or any(
            _gaze_target_layer(part["target"], layers, strict_context=True) != bound
            or not _primary_reference_target_matches(part["target"], bound)
            for part in ((start,) if anaphoric_return else (start, support))
        )
    ):
        return guards
    if moving in other_occupied_hands:
        return {index: "" for index in range(4)}
    return {
        0: "The current reference remains supported.",
        1: sentences[1],
        2: f"{returning['actor']} moves {actor_owner} {moving} hand.",
        3: "The current reference remains supported.",
    }


_ACTOR_POSSESSIVES = {"he": "his", "she": "her", "they": "their"}


def _actor_possessive(actor: str, fallback: str) -> str:
    """Map 'he', 'she', or 'they' case-insensitively to 'his', 'her', or 'their', returning the caller-provided fallback otherwise."""

    return _ACTOR_POSSESSIVES.get(actor.casefold(), fallback)


def _resolve_held_target(
    target: str, side: str, handle: str | None, layers: Sequence[R2VReferenceLayer]
) -> str | None:
    layer = _gaze_target_layer(target, layers, strict_context=True)
    if layer is None or layer.semantic_slot != side + "-hand":
        return None
    if handle and not _grounded_reference_detail(handle, layer):
        return None
    geometric_name = bool(
        re.fullmatch(r"(?:[a-z]+ )*(?:sphere|ball)", target, re.I)
        and re.match(
            r"(?:a|an)\s+(?:[a-z]+\s+)*spherical object\b",
            layer.reference.description,
            re.I,
        )
        and re.search(
            r"\b" + re.escape(target.split()[-1]) + r"\b",
            layer.reference.description,
            re.I,
        )
    )
    if not (
        _primary_reference_target_matches(target.split()[-1], layer) or geometric_name
    ):
        return None
    if target.casefold() not in {
        alias.casefold() for alias in layer.reference.aliases
    } and not _grounded_reference_detail(target, layer):
        return None
    return layer.id


def _current_held_cycles(
    performance: str, layers: Sequence[R2VReferenceLayer]
) -> tuple[HeldActionCycle, ...]:
    def resolve(target: str, side: str, handle: str | None) -> str | None:
        return _resolve_held_target(target, side, handle, layers)

    cycles = held_action_cycles(performance, resolve)
    return cycles if len(cycles) == 1 else ()


def _without_generated_reference_conflicts(
    performance: str,
    layers: Sequence[R2VReferenceLayer],
    *,
    preserve_unsided_waves: bool = False,
    actor_owner: str = "",
    other_occupied_hands: Collection[str] = (),
) -> str:
    """Keep only action sentences compatible with every queue-owned visual slot."""

    object_slots = {
        layer.semantic_slot for layer in layers if layer.application_kind == "object"
    }
    booked_hands = {
        hand for slot in object_slots for hand in r2v_object_placement(slot).hands
    }
    has_garment = any(layer.application_kind == "garment" for layer in layers)
    has_background = any(layer.application_kind == "background" for layer in layers)
    retained = []
    predecessor_complete = True
    sentences = [
        sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(performance)
    ]
    cycles = _current_held_cycles(performance, layers)
    rejected_cycle_ends = {
        cycle.rejected_end for cycle in cycles if cycle.rejected_end is not None
    }
    cycle_indices = {
        index for cycle in cycles for index in range(cycle.start, cycle.stop)
    }
    free_wave_guards = (
        _current_free_hand_wave_guards(
            sentences, layers, actor_owner, other_occupied_hands
        )
        if object_slots
        else {}
    )
    for index, sentence in enumerate(sentences):
        if not sentence:
            continue
        if index in rejected_cycle_ends:
            predecessor_complete = False
            continue
        if index in cycle_indices:
            retained.append(sentence)
            predecessor_complete = True
            continue
        if (
            object_slots
            and not predecessor_complete
            and (
                _ORDERED_ACTION_SUCCESSOR_RE.match(sentence)
                or (booked_hands and _PREPARED_HAIR_ACTION_RE.match(sentence))
            )
        ):
            continue
        previous = (
            sentences[index - 1]
            if index
            and predecessor_complete
            and retained
            and retained[-1] == sentences[index - 1]
            else ""
        )
        predecessor_complete = False
        free_wave_guard = free_wave_guards.get(index)
        if free_wave_guard == "":
            continue
        observation = (
            _head_gaze_continuation_context(sentence, previous, layers)
            if object_slots
            else None
        )
        gaze = (
            (observation.authored, observation.guard)
            if observation is not None
            else _reference_gaze_hold_views(sentence, layers)
            if object_slots
            else None
        )
        if free_wave_guard is not None:
            guard_sentence = free_wave_guard
        elif gaze is not None:
            sentence, guard_sentence = gaze
        else:
            if object_slots:
                sentence = _without_generated_object_placement(sentence)
            guard_sentence = sentence
        if not sentence:
            continue
        if has_garment and _GARMENT_TRANSITION_RE.search(sentence):
            continue
        if has_background and _BACKGROUND_TRANSITION_RE.search(sentence):
            continue
        if booked_hands:
            sentence = _ARMS_AT_SIDES_CLAUSE_RE.sub("", sentence).strip()
            guard_sentence = _ARMS_AT_SIDES_CLAUSE_RE.sub("", guard_sentence).strip()
        guard_sentence = _resolve_sided_hand_for_guard(guard_sentence)
        if booked_hands and free_wave_guard is None:
            guard_sentence = _continued_free_hand(
                guard_sentence,
                previous,
                booked_hands | set(other_occupied_hands),
                retained,
                layers,
            )
        deferred_wave = (
            preserve_unsided_waves
            and _hand_action_families(sentence) == {"wave"}
            and not _BOTH_HANDS_RE.search(sentence)
            and not any(
                pattern.search(sentence) for pattern in _NAMED_SIDE_RES.values()
            )
            and not _DEMONSTRATIVE_HAND.search(sentence)
            and not _LOWERING_A_HELD_OBJECT_RE.search(sentence)
        )
        if (
            booked_hands
            and not deferred_wave
            and _commands_a_booked_limb(guard_sentence, booked_hands, layers)
        ):
            continue
        named = _object_layers_named(sentence, layers)
        scope = named or [
            layer for layer in layers if layer.application_kind == "object"
        ]
        if (
            object_slots
            and scope
            and HEAD_TOP_PLACEMENT_RE.search(sentence)
            and not any(
                r2v_object_placement(layer.semantic_slot).overhead for layer in scope
            )
        ):
            if _raises_a_held_object(
                sentence, layers
            ) and not _LOWERING_A_HELD_OBJECT_RE.search(sentence):
                retained.append(_eye_level_raise(booked_hands))
            continue
        if any(
            layer.semantic_slot == "head-top" for layer in scope
        ) and _HELD_AGAINST_BODY_RE.search(sentence):
            continue
        if (
            object_slots
            and _declares_a_put_down(guard_sentence)
            and (
                _has_reference_placement(
                    _OBJECT_PUT_DOWN_RE, guard_sentence, booked_hands, layers
                )
                or _has_reference_placement(
                    _END_HELD_CONTACT_RE, guard_sentence, booked_hands, layers
                )
            )
        ):
            continue
        if (
            object_slots
            and not any(
                r2v_object_placement(slot).surface_borne for slot in object_slots
            )
            and _has_reference_placement(
                _OBJECT_TOWARD_SURFACE_RE, guard_sentence, booked_hands, layers
            )
        ):
            continue
        if object_slots and _sends_the_object_elsewhere(
            guard_sentence if gaze is not None else sentence, layers
        ):
            continue
        retained.append(sentence)
        predecessor_complete = True
    return " ".join(retained)


_RETURNS_TO_THE_HOLD_RE = re.compile(
    r"\bin\s+front\s+of\s+(?:her|his|its|their|the)\s+(?:torso|chest|body|face)\b|\b(?:at|to)\s+chest\s+(?:height|level)\b|\b(?:keeping|maintaining|keeps?|maintains?)\b[^.!?]{0,32}\b(?:grip|hold|hold(?:ing)?\s+it)\b|\band\s+holds?\s+(?:it|the\s+\w+)\s+there\b|\b(?:takes?|taking)\s+a\s+(?:sip|drink|swig|gulp)\b|\b(?:sips?|drinks?)\b|\bstill\s+(?:held|in\s+(?:her|his|their)\s+(?:(?:left|right)\s+)?hand)\b|\bremains?\s+(?:held|in\s+(?:her|his|their)\s+(?:(?:left|right)\s+)?hand)\b|\bends?\s+with\b[^.!?]{0,40}\bheld\b",
    re.I,
)


_END_HELD_CONTACT_RE = re.compile(
    r"\b(?:releas(?:es|ing)\s+(?:it|them|the\s+[a-z-]+|(?:her|his|their)\s+grip)|"
    r"lets? go|puts?\b[^.!?]{0,50}\bdown|sets?\b[^.!?]{0,50}\bdown|"
    r"hands?\s+(?:it|them|the\s+[a-z-]+)\s+(?:to|over))\b",
    re.I,
)
_NEGATED_CONTACT_LEAD_RE = re.compile(
    r"\b(?:without|never|not|doesn't|don't)\s+(?:[a-z-]+\s+){0,2}$",
    re.I,
)


def _declares_a_put_down(sentence: str) -> bool:
    """Whether a sentence retires the hold rather than returning the object to it."""

    sentence = _BODY_PART_LOWERED_RE.sub("", sentence)
    if _OBJECT_DISCARD_RE.search(sentence) or any(
        not _NEGATED_CONTACT_LEAD_RE.search(sentence[: match.start()])
        for match in _END_HELD_CONTACT_RE.finditer(sentence)
    ):
        return True
    return bool(
        _OBJECT_PUT_DOWN_RE.search(sentence)
    ) and not _RETURNS_TO_THE_HOLD_RE.search(sentence)


def _scene_offers_a_surface(
    snapshot: R2VReferenceQueueSnapshot,
    scene_layers: Sequence[R2VReferenceLayer],
    *,
    environment: str,
) -> bool:
    from ..motion.camera import _ENVIRONMENT_SCOPES

    baseline = snapshot.scene_baseline()
    camera_scope = next(
        (
            scope
            for current in (
                snapshot.stable_scene.get("Environment", ""),
                snapshot.active_prompt.get("Environment", ""),
                baseline.get("Environment", ""),
            )
            for scope in _ENVIRONMENT_SCOPES.values()
            if scope in current
        ),
        "",
    )
    background = next(
        (
            layer
            for layer in reversed(scene_layers)
            if layer.application_kind == "background"
        ),
        None,
    )
    if background is not None:
        return _visible_scene_has_surface(
            background.reference.description, "", camera_scope=camera_scope
        )
    subject = (
        snapshot.stable_scene.get("Subject", "")
        if snapshot.stable_scene.get("Environment")
        or environment != str(baseline.get("Environment") or "")
        else baseline.get("Subject", "")
    )
    return _visible_scene_has_surface(environment, subject, camera_scope=camera_scope)


def _visible_scene_has_surface(
    environment: str, subject: str, *, camera_scope: str = ""
) -> bool:
    from ..motion.camera import _ENVIRONMENT_SCOPES

    if (
        camera_scope == _ENVIRONMENT_SCOPES["close-up"]
        or _ENVIRONMENT_SCOPES["close-up"] in environment
    ):
        return False
    upper_body = (
        camera_scope == _ENVIRONMENT_SCOPES["upper-body"]
        or _ENVIRONMENT_SCOPES["upper-body"] in environment
    )
    for scope in _ENVIRONMENT_SCOPES.values():
        environment = environment.replace(scope, "")
    ground_surfaces = {
        "floor",
        "ground",
        "pavement",
        "sidewalk",
        "deck",
        "patio",
        "rug",
        "carpet",
        "mat",
        "step",
        "stairs",
        "staircase",
    }
    return any(
        not upper_body or match.group().casefold() not in ground_surfaces
        for text in (environment, subject)
        for match in _SCENE_SURFACE_RE.finditer(text)
    )


def _rehomed_off_absent_surfaces(
    snapshot: R2VReferenceQueueSnapshot,
    target: tuple[R2VReferenceLayer, ...],
    *,
    instruction_continues: bool = False,
    departing_reference_ids: Sequence[str] = (),
) -> tuple[tuple[R2VReferenceLayer, ...], tuple[str, ...]]:
    """Rehome surface-placed objects to a free hand when the scene background offers no flat surface."""

    stranded = [
        layer
        for layer in target
        if layer.application_kind == "object"
        and r2v_slot_is_surface_borne(layer.semantic_slot)
    ]
    if not stranded:
        return target, ()
    carried_backgrounds = tuple(
        layer
        for layer in (*snapshot.held_over_layers, *snapshot.layers)
        if instruction_continues
        and layer.application_kind == "background"
        and layer.id not in departing_reference_ids
    )
    if _scene_offers_a_surface(
        snapshot,
        (*carried_backgrounds, *target),
        environment=str(snapshot.scene_baseline().get("Environment") or ""),
    ):
        return target, ()
    before = {layer.id: layer.semantic_slot for layer in snapshot.layers}
    taken = [
        layer.semantic_slot
        for layer in target
        if layer.application_kind == "object" and layer not in stranded
    ]
    rehomed: list[R2VReferenceLayer] = []
    for layer in target:
        if layer not in stranded:
            rehomed.append(layer)
            continue
        previous = before.get(layer.id)
        slot = (
            previous
            if previous
            and previous not in taken
            and not r2v_slot_is_surface_borne(previous)
            else _first_free_object_slot([*taken, *r2v_surface_borne_slots()])
        )
        taken.append(slot)
        rehomed.append(R2VReferenceLayer(layer.reference, slot))
    return _in_fifo_order(snapshot, rehomed), tuple(layer.id for layer in stranded)


def _in_fifo_order(
    snapshot: R2VReferenceQueueSnapshot,
    target: Sequence[R2VReferenceLayer],
) -> tuple[R2VReferenceLayer, ...]:
    """Restore FIFO queue ordering for references whose slot did not change after rehoming."""

    base = {layer.id: layer for layer in snapshot.layers}
    unmoved = {layer.id for layer in target if base.get(layer.id) == layer}
    return (
        *(layer for layer in snapshot.layers if layer.id in unmoved),
        *(layer for layer in target if layer.id not in unmoved),
    )


def r2v_source_reference_context(
    snapshot: R2VReferenceQueueSnapshot,
) -> dict[str, object]:
    """Build internal text-only reference identity metadata for revalidating a concurrent turn at
    delivery."""

    def layer_context(layer: R2VReferenceLayer) -> dict[str, object]:
        return {
            "id": layer.id,
            "kind": layer.reference.kind,
            "application_kind": layer.application_kind,
            "description": layer.reference.description,
            "aliases": list(layer.reference.aliases),
            "semantic_slot": layer.semantic_slot,
        }

    return {
        "schema": "vidu-s3.director.r2v-source-reference/v1",
        "revision": snapshot.revision,
        "layers": [layer_context(layer) for layer in snapshot.layers],
        "held_over_layers": [
            layer_context(layer) for layer in snapshot.held_over_layers
        ],
    }


_BODY_PART_ANTECEDENT_RE = re.compile(
    r"\b(?P<owner>her|his|their)\s+(?:(?:left|right|raised|lowered|free|open|other)\s+)*"
    r"(?:hands?|arms?|forearms?|palms?|wrists?|fingers?|head|chin|elbows?)\b",
    re.I,
)
_INTERVENING_ANTECEDENT_RE = re.compile(
    r"\b(?:the|a|an|this|that|these|those)\s+(?!(?:camera|lens|viewer|audience)\b)[a-z]",
    re.I,
)
_BODY_PART_PRONOUN_VERB_RE = re.compile(
    r"\b(?:wav(?:e|es|ed|ing)|lower(?:s|ed|ing)?|rest(?:s|ed|ing)?)\s+$",
    re.I,
)
_OBJECT_USE_CUE_RE = re.compile(
    r"\b(?:contents?|show(?:s|ed|ing)?\s+off)\b",
    re.I,
)
_POSED_HOLD_BEFORE_RE = re.compile(
    r"\b(?:hold|holds|holding|held|keep|keeps|keeping)\s+$", re.I
)
_POSED_HOLD_AFTER_RE = re.compile(
    r"^\s+(?:there|still|steady|steadily|in\s+place|upright|level|aloft)\b", re.I
)
_BODY_SUBPART_AFTER_ITS_RE = re.compile(
    r"^\s+(?:palms?|fingers?|fingertips?|back|wrist|thumb|knuckles)\b", re.I
)
_OBJECT_WORD_RE = re.compile(r"\b(?:objects?|items?|props?|things?)\b", re.I)


def _body_part_pronoun(sentence: str, pronoun: re.Match[str]) -> bool:
    """Return True if an 'it' or 'its' pronoun unambiguously refers to a body part moved by the same
    actor in an object-free sentence."""

    word = pronoun.group().casefold()
    if word not in {"it", "its"}:
        return False
    owner = _gaze_actor_owner(sentence)
    if owner is None or _OBJECT_WORD_RE.search(sentence):
        return False
    if any(pattern.search(sentence) for pattern in _PORTABLE_ENTITY_PATTERNS):
        return False
    before, after = sentence[: pronoun.start()], sentence[pronoun.end() :]
    parts = list(_BODY_PART_ANTECEDENT_RE.finditer(before))
    if not parts or parts[-1]["owner"].casefold() != owner:
        return False
    if _INTERVENING_ANTECEDENT_RE.search(before[parts[-1].end() :]):
        return False
    if word == "its":
        return bool(_BODY_SUBPART_AFTER_ITS_RE.match(after))
    if _OBJECT_USE_CUE_RE.search(sentence):
        return False
    if _BODY_PART_PRONOUN_VERB_RE.search(before):
        return True
    return bool(
        _POSED_HOLD_BEFORE_RE.search(before) and _POSED_HOLD_AFTER_RE.match(after)
    )


def rebase_r2v_turn_prompt(
    prompt: Mapping[str, object],
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> dict[str, str]:
    """Rebase a transient turn prompt onto a destination reference context, dropping actions and
    pronouns tied to removed objects."""

    previous_layers = (*previous.layers, *previous.held_over_layers)
    current_layers = (*current.layers, *current.held_over_layers)
    live_contexts = {
        (layer.id, layer.application_kind, layer.semantic_slot)
        for layer in current_layers
    }
    removed = tuple(
        layer
        for layer in previous_layers
        if (layer.id, layer.application_kind, layer.semantic_slot) not in live_contexts
    )
    motion_control = {
        key: prompt[key] for key in _HELD_MOTION_CONTROL_KEYS if key in prompt
    }
    if not removed:
        return {**ordered_prompt(prompt), **motion_control}
    removed_object_support = any(
        layer.application_kind == "object" for layer in removed
    )

    def reference_targets(sentence: str) -> tuple[str, ...]:
        phrases = re.finditer(
            r"\b(?:the|this|that|a|an|his|her|their)\s+"
            r"(?P<target>(?:(?!(?:in|on|at|to|from|with|and|or|then|while|"
            r"held|is|are|was|were|remains?|stays?|keeps?|around|under|above)\b|"
            rf"{_GAZE_MOTION_VERB_RE.pattern})"
            r"[\w-]+\s*){1,8})",
            sentence,
            re.I,
        )
        bound_targets: tuple[str, ...] = ()
        return bound_targets + tuple(
            match["target"].strip()
            for match in phrases
            if match["target"].strip().casefold() not in {"object", "item", "target"}
        )

    def retired(sentence: str) -> bool:
        if _HEAD_NOD_RE.fullmatch(sentence) and _gaze_actor_owner(sentence) is not None:
            return False
        specific_current = False
        id_context = sentence
        for target in reference_targets(sentence):
            old = _gaze_target_layer(target, removed, strict_context=True)
            new = _gaze_target_layer(target, current_layers, strict_context=True)
            if old is not None:
                return True
            specific_current |= new is not None
            if new is not None:
                id_context = re.sub(
                    rf"\b{re.escape(target)}\b",
                    " " * len(target),
                    id_context,
                    flags=re.I,
                )
        if any(_names_reference_id(id_context, layer.id) for layer in removed):
            return True
        if not any(names_r2v_reference_entity(sentence, layer) for layer in removed):
            return False
        if specific_current:
            return False
        for layer in current_layers:
            if any(
                r2v_reference_alias_match(sentence, old.reference) for old in removed
            ):
                continue
            if r2v_reference_alias_match(sentence, layer.reference):
                return False
        return True

    def transient(text: str) -> str:
        kept = []
        lost_target = False
        current_antecedent = False
        previous_sentence = ""
        for sentence in _SENTENCE_SPLIT_RE.split(clean_subject_roles(text)):
            sentence = sentence.strip()
            if not sentence:
                continue
            source_predecessor, previous_sentence = previous_sentence, sentence
            if _QUEUE_LAYER_SUBJECT_RE.search(sentence):
                continue
            if removed_object_support:
                context = _head_gaze_continuation_context(
                    sentence, source_predecessor, previous_layers
                )
                if context is None:
                    context = _current_hand_gaze_context(sentence, previous_layers)
                if context is not None and not context.authored:
                    lost_target = True
                    current_antecedent = False
                    continue
                if context is not None and any(
                    (layer.id, layer.application_kind, layer.semantic_slot)
                    in context.action_bindings
                    for layer in removed
                ):
                    lost_target = True
                    current_antecedent = False
                    continue
                if context is not None and any(
                    (layer.id, layer.application_kind, layer.semantic_slot)
                    in context.bindings
                    for layer in removed
                ):
                    sentence = context.independent
            if retired(sentence):
                independent = re.fullmatch(
                    r"(?P<kept>(?:he|she|they|the character)\s+"
                    r"(?:smiles?|nods?|blinks?)\s*(?:(?:warmly|gently|softly|briefly|"
                    r"once|twice|slowly|cheerfully|naturally)\s*)*)"
                    r"(?:,?\s+(?:while|as)\s+(?:looking|holding|watching)|"
                    r"\s+and\s+(?:looks?|holds?|watches))\s+(?P<dependent>.+)",
                    sentence,
                    re.I,
                )
                if independent is not None and retired(independent["dependent"]):
                    kept.append(independent["kept"].rstrip(" ,.") + ".")
                lost_target = True
                current_antecedent = False
                continue
            named_current = any(
                _gaze_target_layer(target, current_layers, strict_context=True)
                is not None
                for target in reference_targets(sentence)
            )
            pronouns = tuple(
                re.finditer(
                    r"\b(?:it|its|that object|the object|the item)\b", sentence, re.I
                )
            )
            local_body_turns = tuple(_LOCAL_PRONOUN_TURN_PATTERN.finditer(sentence))
            local_head_positions = (
                tuple(re.finditer(r"\bits(?=\s+upright\s+position\b)", sentence, re.I))
                if _HEAD_NOD_RE.fullmatch(sentence)
                and _gaze_actor_owner(sentence) is not None
                else ()
            )
            unresolved_pronouns = any(
                not any(
                    local.start("turn")
                    <= pronoun.start()
                    < pronoun.end()
                    <= local.end("turn")
                    for local in local_body_turns
                )
                and not any(
                    local.span() == pronoun.span() for local in local_head_positions
                )
                and not _body_part_pronoun(sentence, pronoun)
                for pronoun in pronouns
            )
            if unresolved_pronouns and not (current_antecedent or named_current):
                lost_target = True
                continue
            independent_gesture = re.match(
                r"^(?:he|she|they|the character)\s+(?:then\s+)?(?:smiles?|nods?|blinks?)\b",
                sentence,
                re.I,
            )
            if lost_target and (
                (
                    _ORDERED_ACTION_SUCCESSOR_RE.match(sentence)
                    and not independent_gesture
                )
                or unresolved_pronouns
            ):
                continue
            kept.append(sentence)
            lost_target = False
            current_antecedent = current_antecedent or named_current
        return " ".join(kept)

    clean = dict(current.active_prompt)
    for field in ("Emotion", "Performance"):
        clean.pop(field, None)
        value = transient(str(prompt.get(field) or ""))
        if value:
            clean[field] = value
    old_static = {
        sentence.strip()
        for baseline in (
            previous.active_prompt,
            previous.scene_baseline(),
            current.active_prompt,
        )
        for sentence in _SENTENCE_SPLIT_RE.split(
            clean_subject_roles(str(baseline.get("Subject") or ""))
        )
    }
    additions = []
    for role, span in subject_role_segments(str(prompt.get("Subject") or "")):
        if role in {"S", "H"}:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(transient(span)):
            if sentence and sentence not in old_static and sentence not in additions:
                additions.append(sentence)
    resolved = current.compose_turn_prompt({**clean, **motion_control})
    if additions:
        resolved["Subject"] = retain_subject_roles(
            str(prompt.get("Subject") or ""),
            " ".join((clean_subject_roles(resolved["Subject"]), *additions)),
        )
    for field in ("Item", "Additional Information"):
        if field in current.active_prompt:
            resolved[field] = current.active_prompt[field]
        else:
            resolved.pop(field, None)
    return {
        **ordered_prompt(resolved),
        **{key: resolved[key] for key in _HELD_MOTION_CONTROL_KEYS if key in resolved},
    }


def _without_composed_queue_layers(subject: str) -> str:
    """Remove an older queue overlay before rebuilding it from the active snapshot."""

    return " ".join(
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(subject.strip())
        if sentence.strip() and not _QUEUE_LAYER_SUBJECT_RE.search(sentence)
    )


_GARMENT_SLOT_TEXT_PATTERNS = (
    ("footwear", _FOOTWEAR_RE),
    ("full-body-garment", _FULL_BODY_GARMENT_RE),
    ("lower-body-garment", _LOWER_GARMENT_RE),
    ("outerwear", _OUTERWEAR_RE),
    ("upper-body-garment", _UPPER_GARMENT_RE),
    ("apron", _APRON_RE),
    ("headwear", _HEADWEAR_RE),
    *_ACCESSORY_SLOT_PATTERNS,
)


def _authored_garment_slots(fragment: str) -> set[str]:
    """Which garment slots a stretch of authored Subject text describes."""

    return {
        slot
        for slot, pattern in _GARMENT_SLOT_TEXT_PATTERNS
        if pattern.search(fragment)
    }


def _split_worn_garment_items(object_text: str) -> list[str]:
    """Split one wears-list into per-item fragments without cutting modifiers."""

    parts = [
        _LEADING_GARMENT_CONNECTOR_RE.sub("", part).strip(" .")
        for part in _GARMENT_LIST_SPLIT_RE.split(
            object_text.strip().rstrip(".!?。！？")
        )
        if _LEADING_GARMENT_CONNECTOR_RE.sub("", part).strip(" .")
    ]
    items: list[str] = []
    for part in parts:
        slots = _authored_garment_slots(part)
        if len(slots) <= 1:
            items.append(part)
            continue
        pieces = [
            piece.strip()
            for piece in _GARMENT_AND_SPLIT_RE.split(part)
            if piece.strip()
        ]
        if len(pieces) > 1 and any(
            _authored_garment_slots(left) != _authored_garment_slots(right)
            for left, right in zip(pieces, pieces[1:])
        ):
            items.extend(pieces)
            continue
        items.append(part)
    return items


def _join_worn_garment_items(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def r2v_source_garment_description(
    prompt: Mapping[str, object] | None, semantic_slot: str
) -> str | None:
    """Extract a worn garment description from the current appearance text for a wearable transition,
    ignoring held items and background prose."""
    if not prompt or semantic_slot in _GARMENT_OVERLAY_SLOTS:
        return None
    invalidated = _GARMENT_SLOT_INVALIDATIONS.get(
        semantic_slot, frozenset({semantic_slot})
    )
    selected = []
    for role, span in subject_role_segments(str(prompt.get("Subject") or "")):
        if role not in {"S", None}:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(span):
            if re.search(
                r"\b(?:another|other|second|photo(?:graph)?|picture|poster|screen|reflection|"
                r"if|will|would|might|could|not|never|was|wore|previously|formerly|"
                r"earlier|yesterday|Image\d+)\b",
                sentence,
                re.I,
            ):
                continue
            direct = _WEAR_LEAD_RE.match(sentence)
            if direct:
                body = direct.group(2)
            else:
                embedded = _EMBEDDED_WEAR_LIST_RE.match(sentence)
                if embedded is None or not re.match(
                    r"^(?:a|the)\s+(?:(?:young|adult)\s+)?(?:woman|man|girl|boy|person)\b",
                    embedded["prefix"],
                    re.I,
                ):
                    continue
                if (
                    len(
                        re.findall(
                            r"\b(?:woman|man|girl|boy|person|child|someone|somebody|people|women|men)\b",
                            embedded["prefix"],
                            re.I,
                        )
                    )
                    != 1
                ):
                    continue
                body = embedded["body"]
            body, _pose_tail = _wear_list_and_pose_tail(body)
            body = re.split(
                r"(?:,\s*|\s+and\s+)(?:carrying|carries|holding|holds)\b",
                body,
                maxsplit=1,
                flags=re.I,
            )[0]
            retain_details = False
            for fragment in _split_worn_garment_items(body):
                slots = _authored_garment_slots(fragment)
                if re.search(
                    r"\b(?:background|room|cafe|studio|wall|table|window|curtain|standing|seated|sitting|holding|carrying|carries|holds|beside|behind|smil\w*|look\w*|gaz\w*)\b",
                    fragment,
                    re.I,
                ):
                    retain_details = False
                    continue
                if slots:
                    retain_details = slots <= invalidated
                    if retain_details:
                        selected.append(fragment.strip(" ,.。"))
                elif retain_details and re.match(
                    r"^(?:with|featuring|adorned with|decorated with|trimmed with|made of)\b",
                    fragment,
                    re.I,
                ):
                    selected[-1] += ", " + fragment.strip(" ,.。")
    return _join_worn_garment_items(tuple(dict.fromkeys(selected))) or None


def _wear_list_and_pose_tail(body: str) -> tuple[str, str]:
    """Peel a following pose/scene verb off a wears-list so it is not dropped."""

    text = str(body or "").strip()
    match = _WEAR_POSE_TAIL_RE.fullmatch(text)
    if match and match.group("list").strip():
        return match.group("list").strip(), match.group("tail")
    return text, ""


_INDEPENDENT_HAND_REST_RE = re.compile(
    r"(?P<owner>His|Her|Their)\s+(?:anatomical\s+)?(?P<side>left|right)\s+(?:hand|arm)\s+"
    r"(?:(?:is|remains)\s+)?(?:rests?|resting|hangs?|hanging|placed|lowered)\s+"
    r"(?:(?:naturally|gently|loosely)\s+|open,\s+palms?\s+down,\s+)?"
    r"(?:on|at|near|against|beside)\s+"
    r"(?P<support_owner>his|her|their)\s+(?:(?:left|right|crossed)\s+)?"
    r"(?:lap|thighs?|hips?|sides?|knees?|ankles?|jeans|trousers|pants)[.!]?",
    re.I,
)

_REQUESTED_FREE_HAND_REST_RE = re.compile(
    r"(?P<owner>Her|His|Their) anatomical (?P<side>left|right) hand "
    r"(?:rests naturally at (?P=owner) (?P=side) side|hangs naturally at (?P=owner) (?P=side) side"
    r"|rests open, palm down, on (?P=owner) (?P=side) knee)\.",
    re.I,
)
_FREE_HAND_DESTINATION_EN = re.compile(
    r"(?:please\s+)?(?:let\s+)?(?P<owner>your|her|his|their)\s+(?:anatomical\s+)?"
    r"(?P<side>left|right)\s+(?:hand|arm)\s+(?:hang|rest)\s+naturally\s+"
    r"(?:at|by)\s+(?P=owner)\s+(?P=side)\s+side[.!]?",
    re.I,
)


def _rest_actor_owner(subject: str) -> str:
    owners = {
        {"she": "her", "he": "his", "they": "their"}[match[1].casefold()]
        for match in re.finditer(
            r"\b(she|he|they)\b", clean_subject_roles(subject), re.I
        )
    }
    return next(iter(owners)) if len(owners) == 1 else ""


def _free_hand_destination(clause: str, owner: str) -> str | None:
    match = _FREE_HAND_DESTINATION_EN.fullmatch(clause.strip())
    if match and match["owner"].casefold() in {owner, "your"}:
        return match["side"].casefold()
    return None


def r2v_reference_placement_intent(text: str, prompt: Mapping[str, str]) -> str:
    """A free-hand destination is not the hand that takes the new object."""
    owner = _rest_possessive(str(prompt.get("Subject") or ""))
    if not owner:
        return text
    return ", ".join(
        clause for clause, side in _free_hand_goal_clauses(text, owner) if side is None
    )


def _free_hand_goal_clauses(text: str, owner: str) -> list[tuple[str, str | None]]:
    clauses = [
        clause.strip() for clause in re.split(r"[，,；;。]\s*", text) if clause.strip()
    ]
    result = []
    for index, clause in enumerate(clauses):
        side = _free_hand_destination(clause, owner)
        continuation = clauses[index + 1] if index + 1 < len(clauses) else ""
        if continuation and not _INDEPENDENT_HAND_CLAUSE_RE.search(continuation):
            side = None
        if side is not None:
            mentions = re.findall(rf"\b{side}\s+(?:hand|arm)\b", text, re.I)
            if len(mentions) != 1:
                side = None
        result.append((clause, side))
    return result


def r2v_requested_body_rest(prompt: Mapping[str, object] | None) -> dict[str, str]:
    """Return only bounded accepted free-hand destinations for internal replay."""
    if not prompt:
        return {}
    if not isinstance(prompt, Mapping) or any(
        not isinstance(value, str) for value in prompt.values()
    ):
        raise ValueError("current body prompt must be a string mapping")
    subject = clean_subject_roles(str(prompt.get("Subject") or ""))
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(subject)
        if _REQUESTED_FREE_HAND_REST_RE.fullmatch(sentence.strip())
    ]
    return {"Subject": " ".join(dict.fromkeys(sentences))} if sentences else {}


def _with_requested_free_hand_rest(
    prompt: Mapping[str, str], source: Mapping[str, object] | None
) -> dict[str, str]:
    destination = r2v_requested_body_rest(source).get("Subject", "")
    if not destination:
        return dict(prompt)
    owner = _rest_possessive(str(prompt.get("Subject") or ""))
    accepted = [
        match
        for sentence in _SENTENCE_SPLIT_RE.split(destination)
        if (match := _REQUESTED_FREE_HAND_REST_RE.fullmatch(sentence))
        and match["owner"].casefold() == owner
    ]
    if not accepted:
        return dict(prompt)
    sides = {match["side"].casefold() for match in accepted}
    subject = str(prompt.get("Subject") or "")
    kept = []
    for sentence in _SENTENCE_SPLIT_RE.split(clean_subject_roles(subject)):
        rest = _INDEPENDENT_HAND_REST_RE.fullmatch(sentence.strip())
        forearm = _LOW_FOREARM_ENDPOINT_RE.fullmatch(sentence.strip())
        if any(
            match is not None
            and match["owner"].casefold() == owner
            and match["side"].casefold() in sides
            for match in (rest, forearm)
        ):
            continue
        kept.append(sentence)
    current = retain_subject_roles(subject, " ".join(kept))
    segments = subject_role_segments(current)
    segments.extend(("D", match[0]) for match in accepted)
    return {
        **prompt,
        "Subject": " ".join(
            f"({index}){'(' + role + ')' if role else ''} {text}"
            for index, (role, text) in enumerate(segments, 1)
        ),
    }


def _free_hands_rest_seated(snapshot: R2VReferenceQueueSnapshot) -> bool:
    """Return True if a freed hand should rest on the knee because the subject is seated in committed
    posture or the first frame."""

    posture = snapshot.posture_state.posture
    if posture is not None:
        return posture == "sit"
    return _frame_is_seated(snapshot.scene_baseline())


def _hands_a_departure_empties(
    snapshot: R2VReferenceQueueSnapshot,
    target: Sequence[R2VReferenceLayer],
    carried: Sequence[R2VReferenceLayer],
    departing_reference_ids: Collection[str],
) -> frozenset[str]:
    """Return the hand sides left empty when held objects are removed from the queue, excluding hands
    still occupied by surviving objects, native props, or camera grips."""

    if not departing_reference_ids:
        return frozenset()
    before = _occupied_hands((*snapshot.layers, *snapshot.held_over_layers))
    after = _occupied_hands((*target, *carried))
    return frozenset(
        before - after - _current_visual_grip_hands(snapshot.active_prompt)
    )


_DEPARTURE_HAND_REST_RE = re.compile(
    r"(?:Her|His|Their) anatomical (?:left|right) hand (?:rests open, palm down, on "
    r"(?:her|his|their) (?:left|right) knee|hangs naturally at (?:her|his|their) "
    r"(?:left|right) side)\.",
    re.I,
)


def _with_last_hands_resting(
    prompt: Mapping[str, str], owner: str, emptied: Collection[str], *, seated: bool
) -> dict[str, str]:
    """Append a one-shot clause resting the hands emptied by the final departing object, preserving any
    existing rest on the other hand."""

    subject = str(prompt.get("Subject") or "")
    plain = " ".join(
        sentence
        for sentence in _SENTENCE_SPLIT_RE.split(clean_subject_roles(subject))
        if not _DEPARTURE_HAND_REST_RE.fullmatch(sentence.strip())
    )
    kept = plain
    other = {"left", "right"} - set(emptied)
    other_stated = any(
        (
            rest := _INDEPENDENT_HAND_REST_RE.fullmatch(sentence.strip())
            or _REQUESTED_FREE_HAND_REST_RE.fullmatch(sentence.strip())
        )
        is not None
        and rest["side"].casefold() in other
        for sentence in _SENTENCE_SPLIT_RE.split(kept)
    )
    if other_stated:
        rests = [
            f"{owner.capitalize()} empty anatomical {side} hand "
            f"{_free_hand_rest(side, owner, seated=seated)}."
            for side in sorted(emptied)
        ]
    else:
        rests = [_both_free_hands_rest(owner, seated=seated)]
    segments = subject_role_segments(retain_subject_roles(subject, kept))
    segments.extend(("D", rest) for rest in rests)
    return {
        **prompt,
        "Subject": " ".join(
            f"({index}){'(' + role + ')' if role else ''} {text}"
            for index, (role, text) in enumerate(segments, 1)
        ),
    }


def with_r2v_requested_body_rest(
    snapshot: R2VReferenceQueueSnapshot,
    plan: R2VQueueMutationPlan,
    intent_texts: Sequence[str],
) -> R2VQueueMutationPlan:
    """Bind explicit free-hand goals without releasing any occupied hand."""
    owner = _rest_possessive(str(snapshot.active_prompt.get("Subject") or ""))
    if not owner:
        return plan
    sides = set()
    for text in intent_texts:
        for _clause, side in _free_hand_goal_clauses(text, owner):
            if side is not None:
                sides.add(side)
    if not sides:
        return plan
    camera_hands = r2v_camera_holding_state(snapshot.active_prompt).hands
    occupied = camera_hands | _native_prop_hands(
        snapshot.active_prompt, camera_hands=camera_hands
    )
    occupied |= _occupied_hands(
        (*snapshot.layers, *snapshot.held_over_layers, *plan.next_layers)
    )
    if conflict := sides & occupied:
        raise ValueError(
            f"{', '.join(sorted(conflict))} hand is occupied; cannot apply free-hand rest"
        )
    source = {
        "Subject": " ".join(
            f"{owner.capitalize()} anatomical {side} hand rests naturally at {owner} {side} side."
            for side in sorted(sides)
        )
    }
    return replace(
        plan,
        settled_prompt=_with_requested_free_hand_rest(plan.settled_prompt, source),
        transition_prompt=_with_requested_free_hand_rest(
            plan.transition_prompt, source
        ),
        settled_before_posture=(
            _with_requested_free_hand_rest(plan.settled_before_posture, source)
            if plan.settled_before_posture is not None
            else None
        ),
    )


def _without_moving_free_hand_rest(prompt: Mapping[str, str]) -> dict[str, str]:
    performance = str(prompt.get("Performance") or "")
    owner = _rest_possessive(str(prompt.get("Subject") or ""))
    steps = owned_body_motion_steps(performance)
    moving = {
        part.split()[0]
        for actor, part, _verb in steps
        if actor == owner
        and part in {"left hand", "right hand", "left arm", "right arm"}
    }
    if any(
        actor == owner and part in {"both hands", "both arms"}
        for actor, part, _verb in steps
    ):
        moving.update(("left", "right"))
    if not moving:
        return dict(prompt)
    subject = str(prompt.get("Subject") or "")
    kept = [
        sentence
        for sentence in _SENTENCE_SPLIT_RE.split(clean_subject_roles(subject))
        if not (
            (rest := _REQUESTED_FREE_HAND_REST_RE.fullmatch(sentence.strip()))
            and rest["side"].casefold() in moving
        )
    ]
    return {**prompt, "Subject": retain_subject_roles(subject, " ".join(kept))}


_LOW_FOREARM_ENDPOINT_RE = re.compile(
    r"(?P<owner>His|Her|Their)\s+(?:anatomical\s+)?(?P<side>left|right)\s+forearm\s+"
    r"extends?\s+downward\s+(?:from\s+its\s+(?:ruffled\s+)?sleeve\s+cuff\s+)?"
    r"towards?\s+(?P<hand_owner>his|her|their)\s+(?P<hand_side>left|right)\s+hand\s+"
    r"(?:near|at|beside)\s+(?P<endpoint_owner>his|her|their)\s+(?:crossed\s+)?"
    r"(?:ankles?|knees?|lap|thighs?)[.!]?",
    re.I,
)


_SCENE_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "into",
        "onto",
        "over",
        "than",
        "then",
        "them",
        "they",
        "their",
        "there",
        "these",
        "those",
        "some",
        "such",
        "very",
        "more",
        "most",
        "also",
        "just",
        "filled",
        "across",
        "through",
        "around",
        "about",
        "after",
        "before",
        "between",
        "during",
        "while",
        "where",
        "which",
        "whose",
        "have",
        "been",
        "being",
        "were",
        "would",
        "could",
        "should",
        "almost",
        "still",
        "each",
        "every",
        "other",
        "another",
        "woman",
        "women",
        "person",
        "people",
        "presenter",
        "character",
        "subject",
        "complete",
        "referenced",
        "environment",
        "exact",
        "image",
        "soft",
        "pale",
        "warm",
        "cool",
        "dark",
        "bright",
        "light",
        "white",
        "black",
        "grey",
        "gray",
    }
)
_SCENE_COLOR_WORDS = frozenset(
    {
        "gold",
        "rose",
        "blue",
        "indigo",
        "violet",
        "purple",
        "green",
        "red",
        "yellow",
        "orange",
        "pink",
        "brown",
        "beige",
        "navy",
        "teal",
        "cyan",
        "silver",
        "amber",
        "ivory",
        "cream",
    }
)
_LOCATIVE_PP_RE = re.compile(
    r"(?:,\s*)?\b(?:beneath|underneath|under|beside|against|among|amongst|inside|behind|along|across|amid|amidst|overlooking|in\s+front\s+of|next\s+to|(?:at|by|in|on)\s+(?:the|a|an|this|that|her|his|its|their)\b)[^,.;，。；]*",
    re.IGNORECASE,
)
_SCENE_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]{3,}")


def _normalize_scene_word(word: str) -> str:
    folded = word.casefold().strip("'")
    if folded.endswith("'s"):
        folded = folded[:-2]
    return folded


_MOTION_HOMOGRAPHS = frozenset(
    {
        "left",
        "right",
        "front",
        "back",
        "center",
        "centre",
        "side",
        "sides",
        "wave",
        "waves",
        "gentle",
        "gently",
        "open",
        "flat",
        "wide",
        "warm",
        "soft",
        "slow",
        "still",
        "upright",
        "upper",
        "lower",
        "visible",
        "smooth",
        "smoothly",
        "bottom",
        "stands",
        "standing",
        "against",
        "surface",
        "corner",
        "edge",
        "level",
        "frame",
        "uniform",
        "plain",
        "objects",
    }
)


def _scene_content_tokens(*texts: str) -> frozenset[str]:
    tokens: set[str] = set()
    for text in texts:
        for match in _SCENE_WORD_RE.findall(str(text or "")):
            folded = _normalize_scene_word(match)
            if (
                folded
                and folded not in _SCENE_STOPWORDS
                and folded not in _SCENE_COLOR_WORDS
                and len(folded) >= 4
            ):
                tokens.add(folded)
    return frozenset(tokens)


def _names_replaced_scene(fragment: str, tokens: Collection[str]) -> bool:
    words = {_normalize_scene_word(match) for match in _SCENE_WORD_RE.findall(fragment)}
    return bool(words & set(tokens))


def _without_replaced_scene_language(
    text: str,
    tokens: Collection[str],
    *,
    preserve_subject_attributes: bool = False,
) -> str:
    """Drop Subject/Style clauses that still name a replaced first-frame scene."""

    if not str(text).strip() or not tokens:
        return str(text or "").strip()

    def drop_pp(match: re.Match[str]) -> str:
        body_location = re.match(
            r"[,\s]*(?:in|on|at|by)\s+(?:(?:the|his|her|their|its|left|right|both)\s+)*"
            r"(?:hands?|arms?|wrists?|fingers?|neck|ears?|head|shoulders?|chest|waist|legs?|feet)\b",
            match.group(0),
            re.I,
        )
        if preserve_subject_attributes and body_location:
            tail = match.group(0)[body_location.end() :]
            return body_location.group(0) + _LOCATIVE_PP_RE.sub(drop_pp, tail)
        return "" if _names_replaced_scene(match.group(0), tokens) else match.group(0)

    def retained_attribute(fragment: str) -> bool:
        if not preserve_subject_attributes:
            return False
        return bool(
            _is_visible_prop_hold(fragment)
            or _authored_garment_slots(fragment)
            or any(pattern.search(fragment) for _, pattern in _ACCESSORY_SLOT_PATTERNS)
            or re.search(
                r"\b(?:face|hair|eyes?|skin|nose|lips?|brows?|eyebrows|build|complexion)\b",
                fragment,
                re.I,
            )
        )

    kept_sentences: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(" ".join(str(text).split())):
        sentence = sentence.strip()
        if not sentence:
            continue
        stripped = _LOCATIVE_PP_RE.sub(drop_pp, sentence).strip()
        if not stripped:
            continue
        if not _names_replaced_scene(stripped, tokens):
            kept_sentences.append(re.sub(r"\s{2,}", " ", stripped).strip(" ,，"))
            continue
        closing = stripped[-1] if stripped[-1] in ".!?。！？" else ""
        clauses = [
            re.sub(r"^(?:and|and\s+)\s+", "", clause.strip(), flags=re.IGNORECASE)
            for clause in re.split(r"[,，;；]", stripped)
            if clause.strip()
        ]
        kept = [
            clause
            for clause in clauses
            if not _names_replaced_scene(clause, tokens) or retained_attribute(clause)
        ]
        if not kept:
            continue
        rebuilt = ", ".join(kept)
        if closing:
            rebuilt = rebuilt.rstrip(".!?。！？") + closing
        kept_sentences.append(rebuilt)
    cleaned = " ".join(kept_sentences)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;!?。！？])", r"\1", cleaned)
    cleaned = re.sub(r"([,，])\s*([,，.;。；])", r"\2", cleaned)
    return cleaned.strip(" ,，")


def _active_reference_continuity_instruction(
    layers: Sequence[R2VReferenceLayer],
) -> str:
    """Build positive, per-layer persistence constraints for ordinary actions."""

    clauses = []
    if any(layer.application_kind == "background" for layer in layers):
        clauses.append(
            "the complete referenced environment replaces every part of the Image1 "
            "environment edge-to-edge, including floor, walls, depth, and lighting, "
            "with grounded contact shadows and no Image1 background element remaining"
        )
    if any(layer.application_kind == "garment" for layer in layers):
        clauses.append(
            "each referenced garment stays fully worn and continuously visible while "
            "its cloth follows body motion with natural deformation"
        )
    objects = [layer for layer in layers if layer.application_kind == "object"]
    if objects:
        placements = "; ".join(_object_placement_contract(layer) for layer in objects)
        on_surface = [
            r2v_slot_is_surface_borne(layer.semantic_slot) for layer in objects
        ]
        if all(on_surface):
            support = "continuous contact with the surface beneath it"
        elif any(on_surface):
            support = (
                "continuous contact with whichever body part or surface carries it"
            )
        else:
            support = "continuous slot-appropriate body contact"
        clauses.append(
            "each referenced object keeps its exact shape, color, material, and details "
            f"at natural placement scale while {support} and "
            "gravity support keep it physically grounded; "
            f"{placements}"
        )
    if not clauses:
        return ""
    return "Throughout the entire interval, " + "; ".join(clauses) + "."


def _reference_layer_is_dormant(
    layer: R2VReferenceLayer,
    feedback: AccessoryFeedback,
) -> bool:
    kind = _ACCESSORY_FEEDBACK_KIND_BY_SLOT.get(layer.semantic_slot)
    return kind is not None and feedback.as_dict().get(kind) is False


def is_r2v_reference_layer_visible(
    layer: R2VReferenceLayer,
    feedback: AccessoryFeedback,
) -> bool:
    """Return whether one queued reference is currently rendered as applied."""

    if not isinstance(layer, R2VReferenceLayer):
        raise TypeError("layer must be an R2VReferenceLayer")
    if not isinstance(feedback, AccessoryFeedback):
        raise TypeError("feedback must be an AccessoryFeedback")
    return not _reference_layer_is_dormant(layer, feedback)


def _visible_reference_layers(
    layers: Sequence[R2VReferenceLayer],
    feedback: AccessoryFeedback,
) -> tuple[R2VReferenceLayer, ...]:
    """Keep references queued while excluding explicitly removed wearables."""

    return tuple(
        layer for layer in layers if not _reference_layer_is_dormant(layer, feedback)
    )


def _feedback_for_queue_wearables(
    feedback: AccessoryFeedback,
    *,
    appended_layers: Sequence[R2VReferenceLayer],
    removed_layers: Sequence[R2VReferenceLayer],
    target_layers: Sequence[R2VReferenceLayer],
) -> AccessoryFeedback:
    """Synchronize wearable feedback state with queue additions, replacements, and removals so retired
    garment slots revert to baseline state."""

    states = feedback.as_dict()
    phrases = feedback.phrase_dict()
    surviving = {
        _ACCESSORY_FEEDBACK_KIND_BY_SLOT.get(layer.semantic_slot)
        for layer in target_layers
    }
    for layer in removed_layers:
        kind = _ACCESSORY_FEEDBACK_KIND_BY_SLOT.get(layer.semantic_slot)
        if kind is not None and kind not in surviving:
            states.pop(kind, None)
            phrases.pop(kind, None)
    for layer in appended_layers:
        kind = _ACCESSORY_FEEDBACK_KIND_BY_SLOT.get(layer.semantic_slot)
        if kind is not None:
            states[kind] = True
    return AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))


def _dormant_reference_constraint(
    layers: Sequence[R2VReferenceLayer],
    feedback: AccessoryFeedback,
) -> str:
    dormant = [
        f"Image{index} ({layer.id})"
        for index, layer in enumerate(layers, start=2)
        if _reference_layer_is_dormant(layer, feedback)
    ]
    if not dormant:
        return ""
    return (
        "These queued wearable references are dormant because the committed appearance "
        f"state says they are removed: {', '.join(dormant)}. Do not render, wear, or "
        "restore them until a later explicit put-on action commits them as present."
    )


def _donor_exclusion(application: str) -> str:
    if application == "background":
        return "Ignore any donor person, foreground object, label, or text."
    return "Ignore its donor person, pose, background, labels, and unrelated content."


_REFERENCE_GUIDANCE_LEAD_RE = re.compile(r"\s*establish and then maintain\b", re.I)

_SELF_REFERENTIAL_REFERENCE_RE = re.compile(
    r"(?:the complete |the )?referenced (?:environment|target):\s+"
    r"(the (?:complete )?Image\d+ referenced (?:environment|target))",
    re.I,
)


def _without_inlined_reference_description(
    performance: str,
    layers: Sequence[R2VReferenceLayer],
) -> str:
    """Replace inlined reference captions in dynamic motion text with their short reference names."""

    text = " ".join(str(performance or "").split())
    if not text:
        return ""
    for index, layer in enumerate(layers, start=2):
        description = " ".join(layer.reference.description.split()).rstrip(". ")
        if len(description) < 40:
            continue
        noun = (
            f"the complete Image{index} referenced environment"
            if layer.application_kind == "background"
            else f"the Image{index} referenced target"
        )
        text = text.replace(f"{description}.—", f"{noun}—")
        text = text.replace(f"{description}—", f"{noun}—")
        for candidate in (f"{description}.", description):
            if candidate in text:
                text = text.replace(candidate, f"{noun}.")
    text = _SELF_REFERENTIAL_REFERENCE_RE.sub(r"\1", text)
    return " ".join(text.split())


def _compact_active_wire_subject(subject: str) -> str:
    """Keep identity and queue bindings while dropping low-authority baseline poses."""

    return " ".join(
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(subject.strip())
        if sentence.strip()
        and (
            not _BASELINE_POSE_STATE_RE.search(sentence)
            or _is_visible_prop_hold(sentence)
        )
    )


def _without_queue_state_constraint(value: str) -> str:
    text = str(value or "").strip()
    marker_index = text.find(_QUEUE_STATE_MARKER)
    if marker_index >= 0:
        text = text[:marker_index]
    return text.rstrip(" .")


def normalize_r2v_target_layers(
    layers: Sequence[R2VReferenceLayer],
    *,
    max_size: int = MAX_ACTIVE_R2V_REFERENCES,
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
) -> tuple[R2VReferenceLayer, ...]:
    """Apply same-kind last-writer-wins policy while preserving survivor order."""

    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("target layers must be a sequence")
    candidates = tuple(layers)
    if any(not isinstance(layer, R2VReferenceLayer) for layer in candidates):
        raise TypeError("target layers must contain R2VReferenceLayer values")
    ids = tuple(layer.id for layer in candidates)
    if len(set(ids)) != len(ids):
        raise ValueError("R2V target snapshot contains duplicate reference ids")

    max_size, max_held_objects = _validate_queue_limits(max_size, max_held_objects)
    normalized = _normalize_same_kind_layers(candidates)
    if len(normalized) > max_size:
        raise ValueError("R2V target snapshot exceeds package capacity")
    if (
        sum(layer.application_kind == "object" for layer in normalized)
        > max_held_objects
    ):
        raise ValueError("R2V target snapshot exceeds configured held-object capacity")
    return normalized


def _normalize_same_kind_layers(
    layers: Sequence[R2VReferenceLayer],
) -> tuple[R2VReferenceLayer, ...]:
    normalized: list[R2VReferenceLayer] = []
    for incoming in layers:
        normalized = [
            active
            for active in normalized
            if not _same_kind_layers_conflict(active, incoming)
        ]
        normalized.append(incoming)
    return tuple(normalized)


def _same_kind_layers_conflict(
    active: R2VReferenceLayer,
    incoming: R2VReferenceLayer,
) -> bool:
    if active.application_kind != incoming.application_kind:
        return False
    if incoming.application_kind == "background":
        return True
    if incoming.application_kind == "garment":
        return (
            active.semantic_slot == incoming.semantic_slot
            or r2v_referenced_outfits_conflict(
                active.semantic_slot, incoming.semantic_slot
            )
        )
    if incoming.application_kind != "object":
        return active.semantic_slot == incoming.semantic_slot

    return r2v_object_slots_conflict(active.semantic_slot, incoming.semantic_slot)


def r2v_object_slots_conflict(active_slot: str, incoming_slot: str) -> bool:
    """Whether two held objects can occupy these placements at the same time."""

    if active_slot == incoming_slot:
        return not r2v_slot_is_shared(incoming_slot)
    if r2v_slot_contacts_crown(active_slot) and r2v_slot_contacts_crown(incoming_slot):
        return True
    return bool(
        r2v_slot_occupied_hands(active_slot) & r2v_slot_occupied_hands(incoming_slot)
    )


_DISPLACEMENT_SLOT_ORDER = (
    "left-hand",
    "right-hand",
    "left-shoulder",
    "right-shoulder",
    "head-top",
    "on-surface",
)


def displace_r2v_slot_conflicts(
    moved: R2VReferenceLayer,
    others: Sequence[R2VReferenceLayer],
    *,
    vacated_slot: str = "",
) -> tuple[R2VReferenceLayer, ...]:
    """Relocate an incumbent held object when a new placement targets its slot, preferring the slot
    vacated by the moving object."""

    if not isinstance(moved, R2VReferenceLayer):
        raise TypeError("moved must be an R2VReferenceLayer")
    taken = [moved.semantic_slot]
    staying = [
        layer.semantic_slot
        for layer in others
        if layer.application_kind != "object"
        or not r2v_object_slots_conflict(layer.semantic_slot, moved.semantic_slot)
    ]
    displaced: list[R2VReferenceLayer] = []
    for layer in others:
        if layer.application_kind != "object" or not r2v_object_slots_conflict(
            layer.semantic_slot, moved.semantic_slot
        ):
            displaced.append(layer)
            taken.append(layer.semantic_slot)
            continue
        slot = _mirrored_free_slot(
            layer.semantic_slot, (*taken, *staying)
        ) or _first_free_object_slot(taken, preferred=vacated_slot)
        displaced.append(R2VReferenceLayer(layer.reference, slot))
        taken.append(slot)
    return tuple(displaced)


def _mirrored_free_slot(slot: str, taken: Sequence[str]) -> str | None:
    """Return the opposite-side slot within the same placement family if it is unoccupied and does not
    conflict with held hands."""

    mirrored = r2v_mirrored_placement(slot)
    if mirrored is None or any(
        taken_slot == mirrored.slot
        or r2v_slot_occupied_hands(taken_slot) & mirrored.hands
        for taken_slot in taken
    ):
        return None
    return register_r2v_object_placement(mirrored).slot


def _infer_attached_slot(
    reference: R2VReference,
    *,
    active_layers: Sequence[R2VReferenceLayer],
    max_held_objects: int,
    intent_text: str = "",
    baseline_prompt: Mapping[str, object] | None = None,
    adaptive_hand_placement: bool = False,
) -> str:
    """Infer the semantic slot for a newly attached object after accounting for hands freed by capacity
    eviction."""

    if r2v_application_kind(reference) == "object":
        trimmed = trim_r2v_held_objects(
            active_layers,
            max_held_objects=max(max_held_objects - 1, 0),
        )
        trimmed_ids = {layer.id for layer in trimmed}
        evicted = [layer for layer in active_layers if layer.id not in trimmed_ids]
        if any(r2v_slot_occupied_hands(layer.semantic_slot) for layer in evicted):
            active_layers = trimmed
    return infer_r2v_semantic_slot(
        reference,
        intent_text=intent_text,
        active_layers=active_layers,
        max_held_objects=max_held_objects,
        baseline_prompt=baseline_prompt,
        adaptive_hand_placement=adaptive_hand_placement,
    )


def _automatic_object_placement(
    reference: R2VReference,
    *,
    intent_text: str,
    active_layers: Sequence[R2VReferenceLayer],
) -> bool:
    """Return True if an attached object's placement was chosen by queue default rather than an
    explicit destination in the request."""

    if r2v_application_kind(reference) != "object":
        return False
    cleaned = _placement_without_other_reference_holds(
        reference, intent_text, active_layers
    )
    return (
        _named_held_object_slot(cleaned, current_slot="", active_layers=active_layers)
        is None
    )


def _attached_layers(
    layers: Sequence[R2VReferenceLayer],
    attached: R2VReferenceLayer,
    *,
    max_size: int,
    max_held_objects: int,
) -> tuple[R2VReferenceLayer, ...]:
    """Compute the updated reference queue layers after attaching a new reference, enforcing capacity
    limits and resolving slot collisions."""

    next_layers = list(
        _normalize_same_kind_layers(
            (*_rehomed_for_attachment(attached, layers), attached)
        )
    )
    while len(next_layers) > max_size:
        next_layers.pop(0)
    kept = trim_r2v_held_objects(
        next_layers,
        max_held_objects=max_held_objects,
        protected_ids=(attached.id,),
    )
    original = {layer.id: layer for layer in layers}
    return (
        *(layer for layer in kept if original.get(layer.id) == layer),
        *(
            layer
            for layer in kept
            if layer.id in original and original[layer.id] != layer
        ),
        *(layer for layer in kept if layer.id not in original),
    )


def _rehomed_for_attachment(
    attached: R2VReferenceLayer,
    others: Sequence[R2VReferenceLayer],
) -> tuple[R2VReferenceLayer, ...]:
    """Rehome existing objects displaced by a newly attached reference on non-hand slots while allowing
    same-hand attachments to replace the holder."""

    disputed = r2v_slot_occupied_hands(attached.semantic_slot)
    taken = [attached.semantic_slot]
    rehomed: list[R2VReferenceLayer] = []
    for layer in others:
        if (
            layer.application_kind != "object"
            or r2v_slot_occupied_hands(layer.semantic_slot) & disputed
            or not r2v_object_slots_conflict(
                layer.semantic_slot, attached.semantic_slot
            )
        ):
            rehomed.append(layer)
            taken.append(layer.semantic_slot)
            continue
        slot = _first_free_object_slot(taken)
        rehomed.append(R2VReferenceLayer(layer.reference, slot))
        taken.append(slot)
    return tuple(rehomed)


def _first_free_object_slot(
    taken: Sequence[str], *, preferred: str = "", allow_head: bool = True
) -> str:
    for candidate in (preferred, *_DISPLACEMENT_SLOT_ORDER):
        if not candidate or (not allow_head and "head-top" in candidate):
            continue
        if any(r2v_object_slots_conflict(candidate, slot) for slot in taken):
            continue
        return candidate
    return _DISPLACEMENT_SLOT_ORDER[-1]


def _validate_queue_limits(max_size: int, max_held_objects: int) -> tuple[int, int]:
    for name, value in (
        ("max_size", max_size),
        ("max_held_objects", max_held_objects),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if not 1 <= max_size <= MAX_ACTIVE_R2V_REFERENCES:
        raise ValueError(f"max_size must be within [1,{MAX_ACTIVE_R2V_REFERENCES}]")
    if not 1 <= max_held_objects <= MAX_HELD_R2V_OBJECTS:
        raise ValueError(f"max_held_objects must be within [1,{MAX_HELD_R2V_OBJECTS}]")
    if max_held_objects > max_size:
        raise ValueError("max_held_objects cannot exceed max_size")
    return max_size, max_held_objects


def _validate_provided_model_prompt(
    prompt: Mapping[str, Any] | None,
) -> None:
    if not isinstance(prompt, Mapping) or not prompt:
        raise ValueError("provided prompt input requires a non-empty model_prompt")
    if "text" in prompt:
        if len(prompt) != 1 or not isinstance(prompt["text"], str):
            raise ValueError("wire model_prompt must contain only a string text field")
        if not prompt["text"].strip():
            raise ValueError("wire model_prompt text cannot be blank")
        return
    if any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, str)
        or not value.strip()
        for key, value in prompt.items()
    ):
        raise ValueError(
            "canonical model_prompt keys and values must be non-blank strings"
        )


def _encode_snapshot_prompt(
    snapshot: R2VReferenceQueueSnapshot,
    prompt: Mapping[str, object],
    *,
    speech_phase: SpeechPromptPhase | str,
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
) -> dict[str, Any]:
    return encode_r2v_queue_prompt(
        replace(snapshot, active_prompt=dict(prompt)),
        speech_phase=speech_phase,
        prompt_format="markdown",
        caption_profile=caption_profile,
        caption_window_seconds=caption_window_seconds,
        input_aspect_ratio=input_aspect_ratio,
    )


__all__ = [
    "DEFAULT_MAX_HELD_R2V_OBJECTS",
    "MAX_ACTIVE_R2V_REFERENCES",
    "MAX_HELD_R2V_OBJECTS",
    "R2VBoundaryPromptInput",
    "R2VBoundaryPromptMode",
    "R2VQueueAcknowledgement",
    "R2VQueueMutation",
    "R2VQueueMutationAction",
    "R2VQueueMutationPlan",
    "R2VReferenceLayer",
    "R2VReferenceReplacement",
    "R2VReferenceQueueSnapshot",
    "R2VReferenceQueueState",
    "R2VStatelessBoundaryPlan",
    "build_r2v_queue_snapshot",
    "build_r2v_stateless_boundary",
    "compose_r2v_queue_multimodal_description",
    "encode_r2v_queue_prompt",
    "infer_r2v_semantic_slot",
    "is_r2v_reference_layer_visible",
    "normalize_r2v_target_layers",
    "plan_r2v_target_snapshot",
    "r2v_baseline_context_digest",
    "r2v_source_reference_context",
    "rebase_r2v_turn_prompt",
    "resolve_r2v_queue_intent",
]
