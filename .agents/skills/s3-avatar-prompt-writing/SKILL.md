---
name: s3-avatar-prompt-writing
description: "Write seven-section English video-generation prompts for Vidu S3-Avatar I2V or IR2V (initial portrait plus optional reference images) from user instructions, a first frame, and optional reference images."
---

# Vidu S3-Avatar Prompt Writing

## Identifying the Task and Reference Images

Use the same seven-section English Markdown structure for every segment, whether it is pure `I2V` or `IR2V`:

- **I2V (image-to-video)**: Continuing motion from the initial portrait or the previous segment with no newly active reference image. Write `None` in both `Multimodal Input Description` and `Retention Analysis`.
- **IR2V (image + reference-to-video)**: Introducing clothing, props, or backgrounds from **1–3** simultaneously active reference images.

The initial character portrait establishes the opening state and character identity; define that character only in `Static Description` (never as `<Image1>`). In `Multimodal Input Description`, list each additional reference image active in the current segment starting from `<Image1>`, preserving any numbering already specified by the caller. When the task and image roles are already clear, proceed directly.

For each IR2V reference image, establish two facts:
1. What visual element to borrow from it (character identity, specific garment, handheld prop, or background).
2. The global video timestamp (in seconds) when it takes effect. "From the start" or "throughout" means `0` seconds. Preserve action and timing semantics—distinguish "starts picking it up at 5 seconds" from "is already holding it at 5 seconds".

If the initial request has missing details, ask once in a single combined message covering only unclear image roles, target elements, or timestamps (for example: "Should Image 2 supply the jacket or the handbag, and at what second should it appear?"). Wait for the user's reply before writing. If the reply still leaves items unspecified or asks you to decide, fill in the gaps naturally from the first frame, action sequence, and pacing, generate the prompt directly, and record the chosen bindings and timestamps in the corresponding sections.

## Segmentation and Timing

Preserve the total duration whenever the user supplies it. When no duration is given, choose a duration that fits the natural pace of the actions, sequential or simultaneous events, and any speech or pauses. When only a reference-event timestamp is specified, leave enough time after that event for the ensuing action to play out.

- **Single vs. multi-segment**: Write one segment for durations of `5` seconds or less. Above `5` seconds, split into consecutive `3–5` second segments summing to the full duration. Place boundaries at natural action transitions and rebalance any short trailing tail with the preceding segment (for example, `11` seconds splits as `4 + 4 + 3` seconds; `15` seconds splits as `5 + 5 + 5` seconds).
- **5–6 second edge case**: Because two segments require at least `6` seconds, if the user specifies a duration strictly between `5` and `6` seconds, ask whether to keep the original duration as one segment or adjust to `6` seconds across two segments. When estimating duration yourself, pick a duration that already satisfies the segmentation rules.
- **Delivery format**: Output segments in playback order, stating each segment's full-video start and end time before its seven sections. Reset local time to `0.0` seconds inside every segment, continuing seamlessly from the previous segment's ending posture. A single camera shot may span multiple segments. When JSON timeline output is requested, return a chronological, non-overlapping array of objects containing only `time_range` (`[start_seconds, end_seconds]` with `start >= 0` and `end > start`) and `prompt` (the segment's seven-section English prompt):

  ```json
  [
    {"time_range": [0.0, 5.0], "prompt": "# Multimodal Input Description\n..."},
    {"time_range": [5.0, 10.0], "prompt": "# Multimodal Input Description\n..."}
  ]
  ```

### Planning Around Reference Events

- **Pre-event segments**: Each reference image participates only from its effective timestamp onward. Omit it from all fields of any segment that ends before that timestamp; if no other reference image is active in that segment, write `None` in both `Multimodal Input Description` and `Retention Analysis` while completing the remaining five sections normally.
- **Active event segments**: Declare only the images and target entities used in that segment, and mark the event in `Dynamic Description` with `At X seconds, ...`, where `X = global event time - segment start time`.
- **Timed replacement lead-in**: When segment length allows, start a replacement segment `0.5` seconds before the event so it displays the original state first and executes the replacement at local `0.5` seconds. When boundaries are already fixed, use the actual offset; an event landing directly on a boundary belongs to the following segment at local time `0`.
- **Bring-in followed by removal**: Place bringing an item in and removing it in separate segments. Write the bring-in segment as IR2V. Write the removal segment as pure I2V continuing from the item already visible at segment start—put `None` in both `Multimodal Input Description` and `Retention Analysis`, define the item in `Static Description`, and describe in `Dynamic Description` where it is taken from, when it exits the frame, and what remains afterward.

## Output Sections

For each segment, output the seven English `#` headings in the exact order below, with body text underneath each heading. Preserve visible on-screen text in its original language.

| Heading | Guidelines |
| --- | --- |
| Multimodal Input Description | List each reference image active in this segment on its own line as `<Image1>: ...`, `<Image2>: ...` in input order or caller-assigned numbering, describing visible content (at most 3 active reference images per segment). Write `None` when no reference image is active. |
| Visual Style | Describe the imaging style, lighting, and overall atmosphere in one sentence. |
| Static Description | Define target subjects and environments on separate lines using `<Subject1>: ...`, `<Scene1>: ...`, subjects first then scenes in ascending numeric order, including identifying appearance, attire, and spatial relationships (without transient actions). Never use `<ObjectN>` or `<VideoN>` labels. When replacing clothing or a prop, define the bearer, original item, and replacement item separately (for a replacement with one person, original item, and new item, number them `<Subject1>`, `<Subject2>`, `<Subject3>`). For background replacement, define both the original and new scenes. Ordinary furnishings may stay inside the scene description. |
| Retention Analysis | List each new garment, prop, or scene as its own line, binding it back to its source image and specifying which visible features carry over (for example, `<Subject3>: <Image1> partially_preserved — ...`). Note what the shot will actually display (front details, buttons, pockets) and call out parts altered or occluded by wearing or framing. Use `fully_preserved` for faithful full-appearance carry-over, `partially_preserved` when only selected features transfer, and `weak_reference` when borrowing only a broad style. Write `None` when no reference image is active. |
| Shot Overview | Summarize the segment's subjects, actions, and outcome in one or two sentences using the declared entity labels. |
| Dynamic Description | Write roughly **200 English words** in present tense, either as one cohesive paragraph or as short consecutive paragraphs (camera framing, emotion, opening-pose release, physical action, and mouth/speech articulation). Always open with `At 0.0-T seconds, `, replacing `T` with the segment's actual duration to one decimal place (for example, `At 0.0-4.0 seconds, ` or `At 0.0-4.5 seconds, `). |
| Frame Overlays | Describe subtitles, watermarks, or graphic overlays; if the frame is clean, state so in one sentence. Keep signage or packaging text inside the scene or object description. |

### Segment Continuity, Entity Numbering, and Mouth Articulation

- **Per-segment numbering**: Number entities independently inside every segment. List all entities appearing at the opening, during the transition, or at the end of the segment, numbering subjects sequentially from `<Subject1>` and scenes independently from `<Scene1>`. Continuity across segments is maintained through character identity, attire, and carry-over state. Use the current segment's numbering consistently across all sections while preserving the caller's input numbering for `<ImageN>`. Reserve `<SubjectN>`, `<SceneN>`, and `<ImageN>` strictly for declared entities and images.
- **Opening-pose release and state handoff**: Across consecutive segments, carry only persistent changes (such as a newly worn outfit, a still-present prop, or a replaced background) into the next segment's `Static Description`—do not write transient gestures, temporary poses, or fleeting expressions from the previous segment into `Static Description`, as that can lock the character in place. Instead, open the next segment's `Dynamic Description` by anchoring the camera from the previous ending framing (holding steady or smoothly returning/reframing) and explicitly releasing any residual pose before starting the next action (for example, lowering a raised hand, leveling a tilted head, or letting a broad grin relax), unless the previous posture is meant to remain held.
- **Outfit changes**: In both `Shot Overview` and `Dynamic Description`, use the declared labels to state who wears which original garment and which garment replaces it. Show the character in the original garment before the event, execute the change at the local event timestamp, and describe how the new garment sits and moves afterward. When layering an outer garment on top, preserve the inner layer and describe the dressing motion; when introducing a new prop, define only objects that actually appear.
- **Mouth articulation**: S3-Avatar lip sync is driven by the input audio rather than text cues, so do not write spoken transcripts, music cues, or sound-effect tags into the prompt. In `Dynamic Description`, match the mouth state to the segment's speech phase: while speaking, describe natural, fluid mouth and jaw articulation without freezing into a single shape; when silent, describe relaxed closed lips while keeping the body and hands free to move. Weave facial expressions and concurrent physical actions together.

For concrete motion craft, reference-binding patterns, and worked seven-section examples (including pure `I2V` and `IR2V`), read [Detailed Writing Guide](references/prompt-writing.md).
