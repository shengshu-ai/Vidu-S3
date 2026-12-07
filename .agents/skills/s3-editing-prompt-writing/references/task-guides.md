# Task-Specific Editing Guides

All six editing tasks below follow the shared rules in [SKILL.md](../SKILL.md) and [Output Contract](output-contract.md): every task supports reference-image-guided (`IV2V`) and text-guided (`TV2V`) editing except **removal**, which uses `TV2V` only. For `IV2V`, transfer only attributes permitted by the edit role and exclude unrelated people, backgrounds, poses, lighting, or camera framing from the reference image. Outside the declared edit scope, preserve source identities, appearance, placement, motion, camera work, and timing while allowing the local lighting, contact shadows, occlusion, and edge blending required for natural integration.

## Style Transfer, Color Grading, and Relighting

Distinguish three global visual treatments and keep the style description grounded strictly in evidence for the chosen treatment:

- **Style transfer**: Changes the rendering medium or overall visual idiom (linework, color palette, visual texture, material rendering, tonal contrast) while preserving source character identities, clothing design, scene content, geometry, and layout.
- **Color grading**: Adjusts only the specified color temperature, color balance, saturation, contrast, and hue while preserving the rendering medium, surface materials, and lighting structure outside the declared scope.
- **Relighting**: Adjusts only the specified light color, direction, intensity, shadows, highlights, reflections, and associated color cast while preserving the rendering medium, surface materials, and existing environment structure. Requests such as "change to golden-hour lighting" belong under relighting; plan a separate background replacement only when the location or environment content itself changes.

For `IV2V`, bind the reference image in `Retention Analysis` with concrete transferable visual attributes and explicitly exclude reference character identity, specific objects, scene layout, static poses, camera angles, and composition. Put any scoped region constraints in `Retention Analysis`.

## Subject Replacement

Replaces only the identity and appearance of the selected character:

- Identify the source character using the clothing, placement, or identity cues given by the user (or "the main/sole person" when stated explicitly). Separately locate the target character inside the reference image when using `IV2V` (for example, replacing the man in the black jacket in the source video with the person wearing a grey chef's coat and black headband in the reference image).
- Describe the target character strictly as static appearance: face, hair, build, clothing, and accessories. For `IV2V`, rely only on visible evidence and exclude the reference environment, its lighting, pose, actions, camera angle, and framing.
- Define the target character with `<SubjectN>`. In `Retention Analysis`, identify the source character and restrict replacement to shots where that character appears, preserving source placement, posture, facing direction, motion trajectory, interactions, timing, and all other unedited characters.
- When combined with virtual try-on on the same character, subject replacement supplies identity while virtual try-on supplies the specified clothing region.

## Background Replacement

Replaces the environment or background; its content, geometry, and layout may change. (When changing only color grading or lighting of the existing environment, use Color Grading or Relighting above.)

- Describe the target scene as a single static state visible in the reference image or specified in text: spatial layers, objects, materials, colors, lighting, and recognizable markings. Exclude incidental people, camera angles, object motion, weather progression, and unfolding events.
- Keep grounded objects and spatial relationships static in both `IV2V` and `TV2V`—for example, write "a rocket rises above the launch tower" as "a rocket in the air above the launch tower". Describe smoke by its current form and position, leaving movement or dispersion to an explicitly declared effect or timing constraint.
- Define the target environment with `<SceneN>` and specify the replacement boundary in `Retention Analysis`. Preserve unedited foreground identities, appearance, source placement, motion, and timing; when combined with subject replacement, restrict identity preservation to unedited foreground subjects.

## Virtual Try-On

Replaces a specified garment (distinguishing bottoms/trousers from other garments where needed):

- Identify the wearer, the original garment (using the name supplied by the user—never guess the source garment from the reference image), the body region, the exact editable scope (keeping qualifiers such as left/right or cuffs-only), and any explicitly preserved underlayers, layers, or parts.
- For `IV2V`, locate only the target garment in the reference image and extract its visible cut, color, material, length, pattern, and design details, excluding the reference model's identity, body shape, other garments, background, and pose. For `TV2V`, keep garment details strictly within what the text specifies.
- Define the target garment with `<SubjectN>`. In `Retention Analysis`, state the original garment, wearer, replacement scope, and preserved layers, applying the edit only in shots where the selected wearer and garment region are visible. Preserve the wearer's identity, face, hairstyle, body shape, posture, motion, and out-of-scope clothing while allowing natural fabric drape, occlusion, contact shadows, and edge blending.

## Local Object Editing

Covers person-attached items (clothing, pants, accessories, handheld objects, hair) and scene props. (For garment replacement, use Virtual Try-On above.)

- **Add**: Insert the target object at the declared location while preserving other objects. Treat each added instance as its own edit, matching any user-specified count and placement.
- **Replace**: Substitute the named source object with the target object (never guess the source object from the reference image).
- **Remove (`TV2V` only)**: Identify the removed source object in the entity definition and state the reconstruction boundary so only the skin, remaining clothing, hair, or background naturally revealed by removal is reconstructed, strictly from known evidence. Omit reference images, replacement objects, and target appearance.
- **In-place surface modification**: Locate the existing object and restrict changes strictly to the specified surface attributes (such as recoloring, changing finish/material, or removing a marking), preserving the original object, geometry, scale, placement, motion, and unedited parts.
- **Person-attached edits vs. scene props**:
  - For person-attached items, specify the wearer or holder, anatomical location, exact editable region, and any preserved layers/parts; apply only in shots where that person and region are visible.
  - For scene props, record original location cues (no body site). Specify new placement when requested for add/replace; if omitted on replace, keep the source placement. Maintain perspective, occlusion, and lighting across applicable shots, adjusting only necessary contact shadows and adjacent surfaces while preserving the surrounding layout and other objects.
- **Handheld objects and accessories**: Adding or replacing a handheld object preserves arm, wrist, and palm pose, making only minimal finger adjustments required for grip. Removing a handheld object preserves visible finger pose and reconstructs only the newly exposed occluded zone. Accessories maintain natural wearing contact, scale, and occlusion while moving with the designated body site.

## Visual Effects

Applies visual effects (glow, surface coverage, particle dispersion, dissipation, etc.) to a bound target:

- Bind the effect explicitly to a source character, named source prop or vehicle, replaced character or object (using the resulting entity label when the user targets another edit's output), source scene, or target scene. Record the affected region, where the effect originates, and its coverage scope separately (subject-only, scene-only, or subject and scene described separately).
- For `IV2V`, extract only the effect material, overlay, attachment, lighting, and occlusion visible in the reference image, excluding reference character identity, original clothing design, layout, pose, framing, and unrelated objects. A static image provides visual evidence only; write temporal progression strictly from user instructions or observed text.
- **Steady vs. evolving effects**: For steady effects, describe visible appearance, edges, and integration. For evolving effects, describe visible starting, intermediate, and final stages as requested, keeping timestamps, speed, direction, and body motion strictly within provided information.
- **Non-destructive vs. destructive effects**: Keep the effect non-destructive whenever it fades out, attaches flame, or tints a surface while leaving the underlying entity intact (preserving underlying identity, clothing, geometry, parts, placement, and motion). Use destructive transformation only when the request consumes, removes, or transforms an underlying region, explicitly naming the allowed destructive region (for example, the left forearm gradually turning into particles while preserving identity, body, and clothing outside that region).
- In `Retention Analysis`, write the affected entity, appearance, progression, coverage, origin, and preservation boundaries; summarize concisely with action sentences in `Shot Overview`.
