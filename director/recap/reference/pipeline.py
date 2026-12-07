"""Public package facade for R2V analysis, routing, and baseline transitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..caption.reference_caption import _current_visual_grip_hands, prepare_s3_ri2v_caption
from ..state.accessories import AccessoryFeedback
from .fusion import FusionRequest, fusion_request_for_slot, is_fusible_slot
from .placement import r2v_crown_placement_endpoint, r2v_placement_clause_scopes
from .placement_table import r2v_assigned_placement, r2v_crown_contact_clauses
from .queue import (
    _CLAUSE_SPLIT_RE,
    R2VQueueMutationPlan,
    R2VReferenceLayer,
    R2VReferenceQueueSnapshot,
    R2VReferenceQueueState,
    R2VReferenceReplacement,
    _arm_lowered_slot,
    _attached_layers,
    _automatic_object_placement,
    _automatic_placement_hands,
    _automatic_placement_in_a_freed_hand,
    _held_over_objects_to_restore,
    _index_ordered_hands,
    _infer_attached_slot,
    _kept_reference_ids,
    _spoken_kept_only_ids,
    _spoken_placement_text,
    _spoken_placing_clauses,
    displace_r2v_slot_conflicts,
    infer_r2v_semantic_slot,
    names_held_object_destination,
    names_r2v_reference_entity,
    plan_r2v_target_snapshot,
    r2v_reference_placement_intent,
    r2v_speech_names_absent_object,
    resolve_r2v_queue_intent_target,
    resolve_r2v_queue_placement_targets,
    with_r2v_requested_body_rest,
)
from .references import (
    R2VIntentDecision,
    R2VReference,
    R2VReferenceCandidate,
    analyze_r2v_reference,
    materialize_r2v_application,
    r2v_user_intent_text,
    resolve_r2v_intent,
    with_r2v_application_kind,
)


@dataclass(frozen=True)
class R2VRoutedReference:
    """Pixel-grounded reference plus the package-owned application decision."""

    reference: R2VReference
    decision: R2VIntentDecision


def route_r2v_candidate(
    candidate: R2VReferenceCandidate,
    chat_client,
    *,
    intent_text: str = "",
    system_prompt: str | None = None,
) -> R2VRoutedReference:
    """Analyze candidate image pixels and route placement intent using ``intent_text``, falling back to
    ``candidate.user_description`` and then to the visual kind's default action."""

    reference = analyze_r2v_reference(
        candidate,
        chat_client,
        system_prompt=system_prompt,
    )
    route_text = r2v_user_intent_text(candidate.user_description, intent_text)
    return route_r2v_reference(reference, intent_text=route_text)


def route_r2v_reference(
    reference: R2VReference,
    *,
    intent_text: str = "",
) -> R2VRoutedReference:
    """Route an already analyzed reference through the same intent policy."""

    if not isinstance(reference, R2VReference):
        raise TypeError("reference must be an R2VReference")
    route_text = str(intent_text or "").strip()
    decision = resolve_r2v_intent(route_text, reference)
    return R2VRoutedReference(
        reference=with_r2v_application_kind(
            reference,
            decision.application_kind,
        ),
        decision=decision,
    )


def r2v_placement_intent_text(decision: R2VIntentDecision) -> str:
    """Return user-authored placement intent text only, excluding canned presentation defaults so empty
    appends preserve left-then-right FIFO slot inference."""

    if decision.source != "user-speech" or decision.status == "correct":
        return ""
    return decision.effective_action


def _active_semantic_slot(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    reference_id: str,
) -> str | None:
    """The slot ``reference_id`` occupies right now, if it is already active."""

    for layer in queue_state.layers:
        if layer.id == reference_id:
            return layer.semantic_slot
    return None


def _baseline_outfit_clause(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
) -> str:
    """Name what the host already wears, so an edit layers instead of replacing."""

    if isinstance(queue_state, R2VReferenceQueueSnapshot):
        subject = queue_state.initial_prompt.get("Subject", "")
    else:
        subject = queue_state.static_subject
    return " ".join(str(subject).split()) or "the clothing already visible in image 1"


def plan_first_frame_fusion(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    routed: R2VRoutedReference,
    base_image: bytes,
    *,
    base_content_type: str = "image/png",
) -> FusionRequest | None:
    """Build the first-frame :class:`FusionRequest` matching the planned append slot for a reference,
    or return ``None`` if no edit is defined."""

    plan = build_r2v_append_transition(queue_state, routed)
    layer = next(
        (layer for layer in plan.next_layers if layer.id == routed.reference.id),
        None,
    )
    if layer is None or not is_fusible_slot(layer.semantic_slot):
        return None
    if not routed.reference.image:
        return None
    return fusion_request_for_slot(
        semantic_slot=layer.semantic_slot,
        description=routed.reference.description,
        base_image=base_image,
        base_content_type=base_content_type,
        reference_image=routed.reference.image,
        reference_id=routed.reference.id,
        base_outfit_clause=_baseline_outfit_clause(queue_state),
    )


def build_r2v_append_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    routed: R2VRoutedReference,
    *,
    semantic_slot: str | None = None,
) -> R2VQueueMutationPlan:
    """Build one append plan, including package-owned slot conflict pops."""

    if not isinstance(routed, R2VRoutedReference):
        raise TypeError("routed must be an R2VRoutedReference")
    intent_text = r2v_placement_intent_text(routed.decision)
    placement_text = r2v_reference_placement_intent(intent_text, queue_state.prompt())
    if routed.reference.id in queue_state.reference_ids:
        return build_r2v_apply_transition(
            queue_state,
            (routed,),
            semantic_slots=(
                semantic_slot
                or infer_r2v_semantic_slot(
                    routed.reference,
                    intent_text=placement_text,
                    active_layers=queue_state.layers,
                    max_held_objects=queue_state.max_held_objects,
                    adaptive_hand_placement=queue_state.adaptive_hand_placement,
                    current_slot=_active_semantic_slot(queue_state, routed.reference.id),
                    baseline_prompt=queue_state.prompt(),
                ),
            ),
        )
    return build_r2v_apply_transition(queue_state, (routed,), semantic_slots=(semantic_slot,))


def build_r2v_apply_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    routed_batch: Sequence[R2VRoutedReference],
    *,
    semantic_slots: Sequence[str | None] | None = None,
) -> R2VQueueMutationPlan:
    """Plan a batch reference append by folding single-image appends sequentially with FIFO eviction
    and diffing against the committed queue, including physical hand-carry layers
    (``reachable_layers``) when placement is automatic or carried over."""

    batch = tuple(routed_batch)
    if not batch:
        raise ValueError("R2V apply batch cannot be empty")
    for routed in batch:
        if not isinstance(routed, R2VRoutedReference):
            raise TypeError("routed_batch entries must be R2VRoutedReference")
    slots: tuple[str | None, ...] = (
        tuple(semantic_slots) if semantic_slots is not None else (None,) * len(batch)
    )
    if len(slots) != len(batch):
        raise ValueError("semantic_slots must match the routed batch length")

    if isinstance(queue_state, R2VReferenceQueueState):
        snapshot = queue_state.snapshot()
    elif isinstance(queue_state, R2VReferenceQueueSnapshot):
        snapshot = queue_state
    else:
        raise TypeError("queue_state must be an R2V reference queue state or snapshot")
    if len(batch) > snapshot.max_size:
        raise ValueError("R2V apply batch exceeds package capacity")

    base_by_id = {layer.id: layer for layer in snapshot.layers}
    canonical_batch: list[R2VRoutedReference] = []
    for routed in batch:
        active = base_by_id.get(routed.reference.id)
        if active is not None:
            incoming = routed.reference
            same_visual_donor = (
                active.reference.kind == incoming.kind
                and active.reference.transition == incoming.transition
                and active.reference.garment_change_mode == incoming.garment_change_mode
                and active.reference.content_type == incoming.content_type
                and active.reference.image is not None
                and active.reference.image == incoming.image
            )
            if not same_visual_donor and active.reference != incoming:
                raise ValueError(
                    f"active reference id {incoming.id!r} cannot change its "
                    "image or description; use a new id for different visual content"
                )
            if same_visual_donor:
                routed = replace(
                    routed,
                    reference=replace(
                        active.reference,
                        application_kind=incoming.application_kind,
                    ),
                )
        canonical_batch.append(routed)
    batch = tuple(canonical_batch)
    incoming_ids = {routed.reference.id for routed in batch}
    seen: set[str] = set()
    for routed in batch:
        if routed.reference.id in seen:
            raise ValueError(
                f"reference id {routed.reference.id!r} appears twice in one apply batch"
            )
        seen.add(routed.reference.id)

    start = tuple(layer for layer in snapshot.layers if layer.id not in incoming_ids)
    layers, automatic = _folded_apply_layers(snapshot, batch, slots, start)
    plan = with_r2v_requested_body_rest(
        snapshot,
        plan_r2v_target_snapshot(snapshot, layers),
        tuple(r2v_placement_intent_text(item.decision) for item in batch),
    )
    restored = _held_over_objects_to_restore(snapshot, incoming_ids)
    if not automatic and not restored:
        return plan
    reachable, _ = _folded_apply_layers(
        snapshot,
        batch,
        slots,
        (*start, *restored),
        reachable_hands=_automatic_placement_hands(snapshot, plan.settled_prompt),
    )
    if reachable == layers:
        return plan
    return replace(plan, reachable_layers=tuple(reachable))


def _folded_apply_layers(
    snapshot: R2VReferenceQueueSnapshot,
    batch: Sequence[R2VRoutedReference],
    slots: Sequence[str | None],
    start: Sequence[R2VReferenceLayer],
    *,
    reachable_hands: tuple[frozenset[str], frozenset[str]] | None = None,
) -> tuple[list[R2VReferenceLayer], list[str]]:
    """Sequentially place a batch of images onto ``start`` with capacity eviction, returning the
    resulting layers and unplaced IDs while shifting automatic placements into newly freed
    ``reachable_hands`` and ordering dual handheld objects left-to-right by image index."""

    layers = list(start)
    automatic: list[str] = []
    named: list[str] = []
    grips = _current_visual_grip_hands(snapshot.active_prompt)
    for routed, requested_slot in zip(batch, slots):
        reference = routed.reference
        intent_text = r2v_reference_placement_intent(
            r2v_placement_intent_text(routed.decision), snapshot.prompt()
        )
        current_slot = _active_semantic_slot(snapshot, reference.id)
        placed_automatically = False
        named.extend(_kept_reference_ids(reference, intent_text, layers))
        if requested_slot:
            slot = requested_slot
        elif current_slot is not None:
            slot = infer_r2v_semantic_slot(
                reference,
                intent_text=intent_text,
                active_layers=layers,
                max_held_objects=snapshot.max_held_objects,
                adaptive_hand_placement=snapshot.adaptive_hand_placement,
                current_slot=current_slot,
                baseline_prompt=snapshot.prompt(),
            )
        else:
            slot = _infer_attached_slot(
                reference,
                intent_text=intent_text,
                active_layers=layers,
                max_held_objects=snapshot.max_held_objects,
                adaptive_hand_placement=snapshot.adaptive_hand_placement,
                baseline_prompt=snapshot.prompt(),
            )
            placed_automatically = _automatic_object_placement(
                reference, intent_text=intent_text, active_layers=layers
            )
        layers = list(
            _attached_layers(
                layers,
                R2VReferenceLayer(reference, slot),
                max_size=snapshot.max_size,
                max_held_objects=snapshot.max_held_objects,
            )
        )
        if placed_automatically:
            automatic.append(reference.id)
            if reachable_hands is not None:
                held, spoken_for = reachable_hands
                layers = list(
                    _automatic_placement_in_a_freed_hand(
                        layers, reference.id, grips=held, spoken_for=spoken_for
                    )
                )
            layers = list(
                _index_ordered_hands(layers, reference.id, requested_ids=named, grips=grips)
            )
        else:
            named.append(reference.id)
    return layers, automatic


def plan_spoken_reference_role_change(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    user_text: str,
) -> tuple[R2VIntentDecision | None, R2VQueueMutationPlan | None]:
    """Evaluate a spoken utterance against committed references to plan valid slot relocations (such as
    hand-to-hand or hand-to-head) while refusing drops or undressing and returning any spoken
    refusal notice."""

    snapshot = (
        queue_state.snapshot() if isinstance(queue_state, R2VReferenceQueueState) else queue_state
    )
    decision, plan = _planned_spoken_role_change(snapshot, user_text)
    if plan is not None and r2v_assigned_placement(user_text, snapshot.layers) == ():
        plan = None
    if plan is not None and (
        r2v_speech_names_absent_object(user_text, snapshot.layers)
        or r2v_speech_names_absent_object(
            _spoken_placement_text(user_text, snapshot.layers), snapshot.layers
        )
    ):
        plan = None
    return _kept_off_furniture_the_scene_lacks(snapshot, decision, plan, user_text)


def _planned_spoken_role_change(
    snapshot: R2VReferenceQueueSnapshot,
    user_text: str,
) -> tuple[R2VIntentDecision | None, R2VQueueMutationPlan | None]:
    """Route object-placing clauses of an utterance to the placement planners while ignoring
    non-placing arm, head, gaze, or hold-maintenance clauses."""

    placement_text = _spoken_placement_text(user_text, snapshot.layers)
    crown_contact = (
        _plan_scoped_crown_contact(snapshot, placement_text, user_text)
        if placement_text.strip()
        else None
    )
    if crown_contact is not None:
        return crown_contact
    proposed = _plan_assigned_object_placements(snapshot, user_text)
    if proposed is not None:
        return proposed
    if not placement_text.strip():
        return _planned_arm_lowering(snapshot, user_text)
    named = resolve_r2v_queue_placement_targets(placement_text, snapshot)
    if len(named) > 1:
        return named[0][1], _plan_named_object_placements(snapshot, named, placement_text)
    targeted = _spoken_placement_target(snapshot, user_text, placement_text)
    if targeted is None:
        return None, None
    layer, decision = targeted
    if decision.status != "apply" or not decision.detected_intents:
        return decision, None
    routed = route_r2v_reference(layer.reference, intent_text=user_text)
    semantic_slot = infer_r2v_semantic_slot(
        routed.reference,
        intent_text=placement_text,
        active_layers=tuple(active for active in snapshot.layers if active.id != layer.id),
        max_held_objects=snapshot.max_held_objects,
        adaptive_hand_placement=snapshot.adaptive_hand_placement,
        current_slot=layer.semantic_slot,
        baseline_prompt=snapshot.prompt(),
    )
    return _planned_layer_move(snapshot, layer, routed, decision, semantic_slot, placement_text)


def _spoken_placement_target(
    snapshot: R2VReferenceQueueSnapshot,
    user_text: str,
    placement_text: str,
) -> tuple[R2VReferenceLayer, R2VIntentDecision] | None:
    """Identify the held object targeted by the placing clauses of an utterance, ignoring objects
    mentioned only in hold-maintenance clauses."""

    kept_only = _spoken_kept_only_ids(user_text, snapshot.layers)
    candidates = snapshot
    if kept_only:
        remaining = tuple(layer for layer in snapshot.layers if layer.id not in kept_only)
        if not remaining:
            return None
        candidates = replace(snapshot, layers=remaining)
    return resolve_r2v_queue_intent_target(placement_text, candidates)


def _planned_arm_lowering(
    snapshot: R2VReferenceQueueSnapshot,
    user_text: str,
) -> tuple[R2VIntentDecision | None, R2VQueueMutationPlan | None]:
    """Return lowerings for every held object whose raised arm is brought down by an all-body
    utterance."""

    targeted = resolve_r2v_queue_intent_target(user_text, snapshot)
    if targeted is None:
        return None, None
    targeted_layer, decision = targeted
    if decision.status != "apply" or not decision.detected_intents:
        return decision, None
    lowered: list[tuple[R2VReferenceLayer, str]] = []
    for layer in snapshot.layers:
        slot = _arm_lowered_slot(user_text, layer, snapshot.layers)
        if slot is not None:
            lowered.append((layer, slot))
    if not lowered:
        return decision, None
    first, first_slot = lowered[0]
    if first.id != targeted_layer.id:
        decision = resolve_r2v_intent(user_text, first.reference)
    if len(lowered) == 1:
        routed = route_r2v_reference(first.reference, intent_text=user_text)
        return _planned_layer_move(snapshot, first, routed, decision, first_slot, "")
    lowered_ids = {layer.id for layer, _slot in lowered}
    untouched = tuple(layer for layer in snapshot.layers if layer.id not in lowered_ids)
    placed: list[R2VReferenceLayer] = []
    for layer, slot in lowered:
        moved = R2VReferenceLayer(
            route_r2v_reference(layer.reference, intent_text=user_text).reference, slot
        )
        untouched = displace_r2v_slot_conflicts(moved, untouched, vacated_slot=layer.semantic_slot)
        placed.append(moved)
    return decision, plan_r2v_target_snapshot(snapshot, (*untouched, *placed))


def _planned_layer_move(
    snapshot: R2VReferenceQueueSnapshot,
    layer: R2VReferenceLayer,
    routed: R2VRoutedReference,
    decision: R2VIntentDecision,
    semantic_slot: str,
    placement_text: str,
) -> tuple[R2VIntentDecision, R2VQueueMutationPlan | None]:
    """Move one held object to the slot its utterance resolved to."""

    other_layers = tuple(active for active in snapshot.layers if active.id != layer.id)
    if decision.application_kind == layer.application_kind and semantic_slot == layer.semantic_slot:
        if not names_held_object_destination(placement_text):
            return decision, None
        target = (*other_layers, layer)
        return decision, plan_r2v_target_snapshot(
            snapshot,
            target,
            reasserted_ids=(layer.id,),
        )
    moved = R2VReferenceLayer(routed.reference, semantic_slot)
    kept = displace_r2v_slot_conflicts(
        moved,
        other_layers,
        vacated_slot=layer.semantic_slot,
    )
    if kept != other_layers:
        return decision, plan_r2v_target_snapshot(snapshot, (*kept, moved))
    return (
        decision,
        build_r2v_apply_transition(snapshot, (routed,), semantic_slots=(semantic_slot,)),
    )


def _plan_scoped_crown_contact(snapshot, placement_text, user_text):
    """Plan an explicit head-contact object placement while ignoring maintenance clauses for other
    objects and preserving free-hand rest requests from the full utterance."""

    scopes = r2v_placement_clause_scopes(placement_text, snapshot.layers)
    if scopes is None or not any(r2v_crown_contact_clauses(scope) for scope in scopes.values()):
        return None
    scopes = {
        reference_id: r2v_crown_placement_endpoint(scope) for reference_id, scope in scopes.items()
    }
    named = []
    for layer in snapshot.layers:
        scope = scopes.get(layer.id)
        if scope is None or not names_held_object_destination(scope):
            continue
        decision = resolve_r2v_intent(scope, layer.reference)
        if decision.status == "apply" and decision.detected_intents:
            named.append((layer, decision))
    if not named:
        return None, None
    return named[0][1], with_r2v_requested_body_rest(
        snapshot,
        _plan_named_object_placements(snapshot, named, placement_text, scoped_texts=scopes),
        (user_text,),
    )


def _kept_off_furniture_the_scene_lacks(
    snapshot: R2VReferenceQueueSnapshot,
    decision: R2VIntentDecision | None,
    plan: R2VQueueMutationPlan | None,
    user_text: str,
) -> tuple[R2VIntentDecision | None, R2VQueueMutationPlan | None]:
    """Generate a spoken notice explaining that an object remains in hand because the current scene
    lacks a surface to set it on."""

    if plan is None or decision is None or not plan.rehomed_off_absent_surface_ids:
        return decision, plan
    return (
        replace(
            decision,
            spoken_notice=_no_surface_notice(user_text),
            effective_action=_no_surface_action(user_text),
        ),
        plan,
    )


def _no_surface_notice(user_text: str) -> str:
    """Tell the speaker the scene has nowhere to put it."""

    return "There is no surface in this scene to set it on, so I am keeping it in hand."


def _no_surface_action(user_text: str) -> str:
    """What the renderer does instead."""

    return "keep the object in hand rather than placing it on any surface"


def _clause_destinations(
    user_text: str,
    named: Sequence[tuple[R2VReferenceLayer, R2VIntentDecision]],
) -> dict[str, str] | None:
    """Map each held object to its dedicated placement clause in a multi-clause utterance, or return
    None if clauses do not individually assign destinations to every object."""

    clauses = [clause for clause in _CLAUSE_SPLIT_RE.split(user_text) if clause.strip()]
    if len(clauses) < 2:
        return None
    owned: dict[str, str] = {}
    claimed: set[int] = set()
    for layer, _decision in named:
        naming = [
            index
            for index, clause in enumerate(clauses)
            if names_r2v_reference_entity(clause, layer)
        ]
        if len(naming) != 1 or naming[0] in claimed:
            return None
        clause = clauses[naming[0]]
        if not names_held_object_destination(clause):
            return None
        claimed.add(naming[0])
        owned[layer.id] = clause
    return owned


def _plan_assigned_object_placements(
    snapshot: R2VReferenceQueueSnapshot,
    user_text: str,
) -> tuple[R2VIntentDecision, R2VQueueMutationPlan | None] | None:
    """Apply validated model-proposed object placements without retiring omitted or displaced
    references. Treats same-slot assignments as no-ops unless the utterance explicitly restates that
    single slot without round-trip motion, and never falls back to the word table when the model
    proposes no moves."""

    assigned = r2v_assigned_placement(user_text, snapshot.layers)
    if not assigned:
        return None
    by_id = {layer.id: layer for layer in snapshot.layers}
    if any(reference_id not in by_id for reference_id, _slot in assigned):
        return None
    placing = _spoken_placing_clauses(user_text, snapshot.layers)
    moving = tuple(
        (reference_id, slot)
        for reference_id, slot in assigned
        if slot != by_id[reference_id].semantic_slot
        or _only_restates_its_slot(snapshot, by_id[reference_id], placing.get(reference_id, ()))
    )
    if not moving:
        return resolve_r2v_intent(user_text, by_id[assigned[0][0]].reference), None
    moved_ids = {reference_id for reference_id, _slot in moving}
    untouched = tuple(layer for layer in snapshot.layers if layer.id not in moved_ids)
    placed: list[R2VReferenceLayer] = []
    reasserted: list[str] = []
    decision: R2VIntentDecision | None = None
    for reference_id, slot in moving:
        layer = by_id[reference_id]
        if decision is None:
            decision = resolve_r2v_intent(user_text, layer.reference)
        moved = R2VReferenceLayer(layer.reference, slot)
        untouched = displace_r2v_slot_conflicts(
            moved,
            untouched,
            vacated_slot=layer.semantic_slot,
        )
        placed.append(moved)
        if slot == layer.semantic_slot:
            reasserted.append(layer.id)
    if decision is None:
        return None
    return decision, plan_r2v_target_snapshot(
        snapshot,
        (*untouched, *placed),
        reasserted_ids=tuple(reasserted),
    )


def _only_restates_its_slot(
    snapshot: R2VReferenceQueueSnapshot,
    layer: R2VReferenceLayer,
    clauses: Sequence[str],
) -> bool:
    """Whether every clause that sends this object somewhere names where it already is."""

    others = tuple(active for active in snapshot.layers if active.id != layer.id)
    return bool(clauses) and all(
        infer_r2v_semantic_slot(
            layer.reference,
            intent_text=clause,
            active_layers=others,
            max_held_objects=snapshot.max_held_objects,
            adaptive_hand_placement=snapshot.adaptive_hand_placement,
            current_slot=layer.semantic_slot,
            baseline_prompt=snapshot.prompt(),
        )
        == layer.semantic_slot
        for clause in clauses
    )


def _plan_named_object_placements(
    snapshot: R2VReferenceQueueSnapshot,
    named: Sequence[tuple[R2VReferenceLayer, R2VIntentDecision]],
    user_text: str,
    *,
    scoped_texts: Mapping[str, str] | None = None,
) -> R2VQueueMutationPlan:
    """Send every object one utterance names to its own destination."""

    named_ids = {layer.id for layer, _ in named}
    untouched = tuple(layer for layer in snapshot.layers if layer.id not in named_ids)
    clauses = scoped_texts or _clause_destinations(user_text, named)
    placed: list[R2VReferenceLayer] = []
    for layer, _decision in named:
        slot = infer_r2v_semantic_slot(
            layer.reference,
            intent_text=clauses[layer.id] if clauses else user_text,
            active_layers=(*untouched, *placed),
            max_held_objects=snapshot.max_held_objects,
            adaptive_hand_placement=snapshot.adaptive_hand_placement,
            current_slot=layer.semantic_slot,
            baseline_prompt=snapshot.prompt(),
        )
        moved = R2VReferenceLayer(layer.reference, slot)
        boundary = len(untouched)
        settled = displace_r2v_slot_conflicts(
            moved,
            (*untouched, *placed),
            vacated_slot=layer.semantic_slot,
        )
        untouched = settled[:boundary]
        placed = [*settled[boundary:], moved]
    target = (*untouched, *placed)
    settled_slots = {layer.id: layer.semantic_slot for layer in target}
    return plan_r2v_target_snapshot(
        snapshot,
        target,
        reasserted_ids=tuple(
            layer.id
            for layer, _decision in named
            if settled_slots.get(layer.id) == layer.semantic_slot
        ),
    )


def build_r2v_pop_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    reference_id: str,
    *,
    opening_image: bytes | None = None,
    opening_content_type: str | None = None,
) -> R2VQueueMutationPlan:
    """Build a pop transition plan for the specified reference IDs without mutating package state,
    appending ``opening_image`` as the garment reference if the last referenced outfit is removed."""

    from .queue import restore_opening_outfit_layers

    if isinstance(queue_state, R2VReferenceQueueState):
        snapshot = queue_state.snapshot()
    elif isinstance(queue_state, R2VReferenceQueueSnapshot):
        snapshot = queue_state
    else:
        raise TypeError("queue_state must be an R2V reference queue state or snapshot")
    leaving = next((layer for layer in snapshot.layers if layer.id == reference_id), None)
    if isinstance(queue_state, R2VReferenceQueueState):
        if leaving is None:
            return queue_state.plan_pop(reference_id)
    elif leaving is None:
        raise KeyError(reference_id)
    survivors = tuple(layer for layer in snapshot.layers if layer.id != reference_id)
    target = restore_opening_outfit_layers(
        survivors,
        leaving,
        image=opening_image,
        content_type=opening_content_type,
        prompt=snapshot.initial_prompt,
    )
    if target == survivors and isinstance(queue_state, R2VReferenceQueueState):
        return queue_state.plan_pop(reference_id)
    return plan_r2v_target_snapshot(snapshot, target)


def build_r2v_replace_all_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    routed: R2VRoutedReference,
    *,
    semantic_slot: str | None = None,
) -> R2VQueueMutationPlan:
    """Adapt legacy set into one package-planned pop-all-plus-append batch."""

    if not isinstance(routed, R2VRoutedReference):
        raise TypeError("routed must be an R2VRoutedReference")
    slot = semantic_slot or infer_r2v_semantic_slot(
        routed.reference,
        intent_text=r2v_reference_placement_intent(
            r2v_placement_intent_text(routed.decision), queue_state.prompt()
        ),
        max_held_objects=queue_state.max_held_objects,
        adaptive_hand_placement=queue_state.adaptive_hand_placement,
        baseline_prompt=queue_state.prompt(),
    )
    if isinstance(queue_state, R2VReferenceQueueState):
        return with_r2v_requested_body_rest(
            queue_state.snapshot(),
            queue_state.plan_replace_all(routed.reference, semantic_slot=slot),
            (r2v_placement_intent_text(routed.decision),),
        )
    if not isinstance(queue_state, R2VReferenceQueueSnapshot):
        raise TypeError("queue_state must be an R2V reference queue state or snapshot")
    plan = plan_r2v_target_snapshot(
        queue_state,
        (R2VReferenceLayer(routed.reference, slot),),
    )
    return with_r2v_requested_body_rest(
        queue_state, plan, (r2v_placement_intent_text(routed.decision),)
    )


def build_r2v_replace_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
    routed: R2VRoutedReference,
    *,
    replaces: str,
    semantic_slot: str | None = None,
) -> R2VQueueMutationPlan:
    """Build a transition plan that replaces an active reference's image while preserving its current
    placement slot."""

    if not isinstance(routed, R2VRoutedReference):
        raise TypeError("routed must be an R2VRoutedReference")
    superseded = str(replaces or "").strip()
    if not superseded:
        raise ValueError("replaces must name the reference being swapped out")
    if isinstance(queue_state, R2VReferenceQueueState):
        return with_r2v_requested_body_rest(
            queue_state.snapshot(),
            queue_state.plan_replace(
                routed.reference, replaces=superseded, semantic_slot=semantic_slot
            ),
            (r2v_placement_intent_text(routed.decision),),
        )
    if not isinstance(queue_state, R2VReferenceQueueSnapshot):
        raise TypeError("queue_state must be an R2V reference queue state or snapshot")
    superseded_layer = next(
        (layer for layer in queue_state.layers if layer.id == superseded), None
    )
    if superseded_layer is None:
        raise ValueError(f"no active reference named {superseded!r} to replace")
    inherited = semantic_slot or superseded_layer.semantic_slot
    plan = plan_r2v_target_snapshot(
        queue_state,
        tuple(layer for layer in queue_state.layers if layer.id != superseded)
        + (R2VReferenceLayer(routed.reference, inherited),),
        reference_replacements=(
            (R2VReferenceReplacement(superseded, routed.reference.id, superseded_layer.semantic_slot),)
            if routed.reference.id != superseded
            else ()
        ),
    )
    return with_r2v_requested_body_rest(
        queue_state, plan, (r2v_placement_intent_text(routed.decision),)
    )


def build_r2v_pop_all_transition(
    queue_state: R2VReferenceQueueState | R2VReferenceQueueSnapshot,
) -> R2VQueueMutationPlan:
    """Adapt legacy clear into one package-planned pop-all batch."""

    if isinstance(queue_state, R2VReferenceQueueState):
        return queue_state.plan_pop_all()
    if not isinstance(queue_state, R2VReferenceQueueSnapshot):
        raise TypeError("queue_state must be an R2V reference queue state or snapshot")
    return plan_r2v_target_snapshot(queue_state, ())


def r2v_analysis_payload(routed: R2VRoutedReference) -> dict[str, object]:
    """Return stable API-safe analysis and routing metadata."""

    reference = routed.reference
    decision = routed.decision
    return {
        "reference": {
            "id": reference.id,
            "kind": reference.kind,
            "description": reference.description,
            "confidence": reference.analysis_confidence,
            "application_kind": decision.application_kind,
            "transition": reference.transition,
            **(
                {"garment_change_mode": reference.garment_change_mode}
                if reference.garment_change_mode != "instant"
                else {}
            ),
        },
        "intent": {
            "status": decision.status,
            "reference_kind": decision.reference_kind,
            "application_kind": decision.application_kind,
            "detected_intents": list(decision.detected_intents),
            "source": decision.source,
            "reason": decision.reason,
            "effective_action": decision.effective_action,
            "spoken_notice": decision.spoken_notice,
        },
    }


def build_r2v_generation_metadata(
    routed: R2VRoutedReference,
    *,
    video_prompt: Mapping[str, str],
    baseline: Mapping[str, str],
) -> dict[str, Any]:
    """Build the shared stateless API metadata and Vidu prompt variants."""

    payload = r2v_analysis_payload(routed)
    # The single s3-ri2v variant is the complete canonical caption with the
    # analysed reference bound.
    reference = materialize_r2v_application(routed.reference)
    intent = " ".join(
        part
        for part in (
            str(routed.decision.effective_action or ""),
            str(video_prompt.get("Performance") or ""),
            str(video_prompt.get("Item") or ""),
        )
        if part.strip()
    )
    layer = R2VReferenceLayer(
        reference=reference,
        semantic_slot=infer_r2v_semantic_slot(
            reference,
            intent_text=intent,
            baseline_prompt=baseline,
        ),
    )
    # Provided turn fields win, including an explicit empty value: a cleared
    # field must not silently fall back to the stale baseline text.
    merged = {**baseline, **{k: v for k, v in video_prompt.items() if v is not None}}
    bound = prepare_s3_ri2v_caption(
        {str(k): str(v) for k, v in merged.items() if str(v).strip()},
        layers=[layer],
        accessory_feedback=AccessoryFeedback(),
        speech_phase="speaking",
    ).wire_prompt["text"]
    return {
        "r2v_intent": payload["intent"],
        "r2v_reference_analysis": {
            "source": "vlm",
            **payload["reference"],
        },
        "r2v_prompt_variants": {"s3-ri2v": bound},
    }


__all__ = [
    "R2VRoutedReference",
    "build_r2v_append_transition",
    "build_r2v_apply_transition",
    "build_r2v_generation_metadata",
    "build_r2v_pop_all_transition",
    "build_r2v_pop_transition",
    "build_r2v_replace_all_transition",
    "r2v_analysis_payload",
    "route_r2v_candidate",
    "route_r2v_reference",
]
