# Six-Section Output Contract

Deliver the six `#` headings in the exact order below. Each heading must appear once and contain substantive content. Place explanations, translations, and timing metadata outside the English prompt body.

| Section | Content |
| --- | --- |
| Multimodal Input Description | Declare `<Video1>` and describe each reference image actually used, scoped to its target attributes |
| Visual Style | Specify global visual treatment, or preserve source style and state local visual blending within each edited scope |
| Static Description | Define characters, objects, and environments using only visible or text-specified appearance |
| Retention Analysis | Detail attribute transfer, concrete edits, effects, timing conditions, and out-of-scope preservation boundaries per label |
| Shot Overview | State the new actions introduced in this request or segment, followed by the unified preservation sentence below |
| Frame Overlays | Use the fixed preservation sentence below |

## Declarations and Label Numbering

Every non-empty line in `Multimodal Input Description`, `Static Description`, and `Retention Analysis` must follow `<Label>: English description`. Declare each label only once per section; keep additional sentences for that label on the same line. Other sections may cite declared labels.

- **Multimodal Input Description**: Declare `<Video1>: The reference source video.` on the first line, then declare the reference images used in this request or segment in ascending numeric order (at most **2** reference images per run). When one image serves multiple edits, describe each edit's transferable attributes separately on that image's line (for example, `<Image2>: Character appearance for <Subject1>. Environment appearance for <Scene1>.`).
- **Static Description**: Declare at least one `<SubjectN>` and one `<SceneN>`. List subjects and local objects first, then scenes, each in ascending numeric order. Define target entities or source entities that need anchoring here; leave actions, preservation rules, and timing to `Retention Analysis`.
- **Retention Analysis**: Re-list images in the same order as `Multimodal Input Description`, then re-list subjects/objects and scenes in the same order as `Static Description`, and finish with `<Video1>`. On each label's line, state the concrete edit, transferred and excluded reference attributes, preservation boundaries, and timing. Write global source-video constraints and global timing on the `<Video1>` line.
- **Global numbering**: Filter to the reference images actually used across the request, keep attachment order, and number them sequentially as `<Image1>`, `<Image2>`, etc. Use user-cited image numbers to establish bindings and preserve that mapping if unused attachments are dropped. Keep `<SubjectN>` and `<SceneN>` labels fixed across the entire request. In segmented prompts, declare only the images and entities active in the current segment; label numbers may contain gaps across segments (for example, declaring `<Image2>` without `<Image1>`).
- **Strict references**: Reference only labels declared in `Multimodal Input Description` or `Static Description`. `TV2V` prompts must not contain `<ImageN>` labels or reference-image claims. Any label numbers shown in guides are illustrative placeholders; substitute actual labels before delivery.

## Fixed Preservation Sentences

Append the exact sentence below after the action sentence(s) in `Shot Overview`:

```text
Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.
```

Use the exact text below for `Frame Overlays`:

```text
Preserve existing screen overlays outside the declared edit scope.
```

When a segment has no active edit, still define and preserve the source subjects and environment:

- `Static Description`:
  ```text
  <Subject1>: The original subjects in <Video1>.
  <Scene1>: The original environment and scene content in <Video1>.
  ```
- `Retention Analysis`:
  ```text
  <Subject1>: Preserve the original subjects, their identities and appearance.
  <Scene1>: Preserve the original environment, scene content and layout.
  <Video1>: fully_preserved for source positions, poses, motion, camera movement, framing, action order and timing.
  ```
- `Shot Overview`: Use `Preserve the source video in <Video1>.` followed by the unified preservation sentence.

## Style and Non-Empty Content Rules

- Do not leave unresolved template placeholders (`{{...}}`), empty strings, punctuation-only text, bare labels, or placeholder tokens (`None`, `N/A`, `TBD`, etc.) in descriptions or section bodies.
- When a global visual treatment applies, specify target medium, palette, lighting, texture, or material rendering strictly from input evidence while respecting its declared scope.
- When no global treatment applies, include the style preservation sentence below in `Visual Style`, adding local lighting, occlusion, contact shadow, or edge-blending guidance as needed (when a background replacement or scoped relighting changes ambient lighting while preserving overall rendering style, you may omit `and scene lighting` and specify how foreground lighting integrates with the new environment). Put concrete object, environment, and effect appearances in their entity definitions or `Retention Analysis`:
  ```text
  Preserve the source video's overall visual style and scene lighting outside the declared edits.
  ```
- Local objects, subjects, backgrounds, or effects may carry their own specified visual treatment within their respective scopes. In background replacement, preserve the source foreground's visual rendering while allowing lighting adjustments required for integration.
- For `IV2V` style transfer, state concrete transferred visual attributes and explicit exclusions on the image line in `Retention Analysis`:
  ```text
  <Image1>: attribute_transfer for dry brush strokes and a muted ochre palette; no transfer of character identity, specific objects, spatial layout or static pose.
  ```

## Multi-Edit Composition and Timing

> Note: Single-run offline inference in Vidu S3-Editing takes one static prompt and up to two reference images. Use segmented prompts when delivering per-interval prompts across timed runs or multi-segment workflows.

- **Unified composition**: Always combine multiple edits into one coherent six-section prompt rather than concatenating separate task templates. Give each active target its own appearance definition and preservation boundary, ensuring preservation clauses cover only objects and attributes untouched by other active edits (for example, when replacing a character and also changing that character's outfit, identity comes from subject replacement while the garment comes from virtual try-on).
- **Binding and overrides**: Bind local edits and effects by explicit reference. An unspecified subject effect may bind to a replaced character when only one active subject replacement exists in that segment; otherwise bind it to the applicable source subject, or ask for clarification if ambiguous. Let one edit override another edit's same attribute only when the relationship is explicit. Clarify priority or boundaries when mutually exclusive targets overlap in space and time.

### Timing and Dependencies

| User request | Representation |
| --- | --- |
| Lists edits in conceptual order only | Keep separate edits in semantic order without inventing video timestamps |
| Gives explicit timestamps, intervals, or durations | Keep start time, end time, and duration consistent and within known video length |
| "Add fog after the background change finishes" | Bind the follow-up edit to the predecessor's completion time when known, or its start time for an instantaneous edit |
| "Lasts 4 seconds after the transition" or "until the end" | Keep the trigger, duration, or end condition in natural language; do not invent absolute seconds when the start time is unknown |
| "Dissolves over 4 seconds" | State the transformation duration and preserve the resulting end state; interval expiration means an active edit stops applying |

Dependencies must be explicit and acyclic. Keep textual trigger conditions when a predecessor's completion time is unknown; ask for actual timestamps only if delivery requires numeric boundaries. When an active duration is given with no other start condition, it may start from `0` seconds and should state so explicitly in the prompt.

### Segmented Prompts

Split a prompt into timed segments only when numeric boundaries are known; otherwise write conditional or relative ordering in `Retention Analysis`. Place timing metadata outside the six sections. When delivering multi-segment prompts as JSON, use the Vidu S3 timeline format—a chronological, non-overlapping array of objects containing only `time_range` (`[start_seconds, end_seconds]` with `start >= 0` and `end > start`) and `prompt` (the segment's six-section English prompt):

```json
[
  {"time_range": [0.0, 5.0], "prompt": "# Multimodal Input Description\n..."},
  {"time_range": [5.0, 10.0], "prompt": "# Multimodal Input Description\n..."}
]
```

If the final segment's end time is unknown, leave it open in plain-text delivery (or confirm the total duration before serializing to timeline JSON).

Restate all currently active targets and preservation constraints in every segment. In the opening segment, present already-active untimed edits as new events. Defer edits that have not started yet to their corresponding segments, and remove edits whose active window has ended so their scope returns to the source state at that time (or to the user-specified next state) while keeping other still-active edits. In `Shot Overview`, describe the actions starting or occurring in that segment; for pure continuation with no new event, use `Continue the current edit state in <Video1>.`. Check each segment's `prompt` independently against that segment's actual reference-image mode.
