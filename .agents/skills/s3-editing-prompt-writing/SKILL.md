---
name: s3-editing-prompt-writing
description: "Write or revise six-section English video-editing prompts for Vidu S3-Editing. Supports text-guided (TV2V) and reference-image-guided (IV2V) editing across style transfer, color grading, relighting, subject replacement, background replacement, virtual try-on, local object editing, visual effects, and multi-edit composition."
---

# Vidu S3-Editing Prompt Writing

Identify the existing source video with `<Video1>`. Writing an editing prompt requires only identifying the source video (by path, URL, asset ID, or `<Video1>`) and stating the intended edits, with up to **2** reference images per run. By default, preserve source identities, unedited appearance, placement, motion, camera movement, framing, action order, and timing. If a request adds new motion, changes camera work, or introduces dialogue, note what falls outside the editing contract. Describe appearance strictly from actual inputs.

Read [Output Contract](references/output-contract.md) for the six-section structure, label rules, multi-edit composition, and timing. Read [Task Guides](references/task-guides.md) for task-specific rules:

| Edit intent | Guide section |
| --- | --- |
| Change overall rendering style, color grade, or lighting | [Style Transfer, Color Grading, and Relighting](references/task-guides.md#style-transfer-color-grading-and-relighting) |
| Replace a selected character | [Subject Replacement](references/task-guides.md#subject-replacement) |
| Replace the environment or background | [Background Replacement](references/task-guides.md#background-replacement) |
| Replace specified clothing | [Virtual Try-On](references/task-guides.md#virtual-try-on) |
| Add, replace, or remove a local object, or edit its surface in place | [Local Object Editing](references/task-guides.md#local-object-editing) |
| Add glow, surface coverage, particle dispersion, or dissipation | [Visual Effects](references/task-guides.md#visual-effects) |

For full worked prompts and edge cases, read [Examples](references/examples.md).

## Workflow

1. **Decompose the request.** Split the request into concrete edits, each bound to a specific target object or region, desired target state, and timing condition. Ask for clarification only when the target object, image binding, or edit scope is ambiguous. Mutually exclusive edits overlapping in space and time require explicit scope, priority, or timing separation.
2. **Choose the input mode per edit.** Select reference-image-guided (`IV2V`, where an attached image supplies target attributes) or text-guided (`TV2V`, where text supplies target attributes) for each edit; modes may be mixed (`mixed`) within one request. Always use `TV2V` for removal. For `IV2V`, inspect each image directly, extract only the attributes allowed for its role, and honor explicit text overrides. If an image is unreadable or its target is unclear, report what is missing and ask whether to proceed with text instead.
3. **Audit scope and evidence.** Describe static target appearance and edit-specific style using only that edit's own text and image evidence. Verify that no description leaks across edits, no unrelated people, backgrounds, poses, or camera framing are copied from reference images, no source-side locator cues are written as target appearance, and no source object is guessed from a reference image.
4. **Assemble and check.** Produce a single unified six-section English prompt (never concatenate separate templates) with substantive content in every section. Verify six-section ordering, label declarations and references, fixed preservation lines, affected targets, preservation boundaries, start/end timing, and edit dependencies before delivery. Deliver English prompts by default, placing notes, translations, or timing metadata outside the prompt body.
