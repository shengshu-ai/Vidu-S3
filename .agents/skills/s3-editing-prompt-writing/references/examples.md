# Examples and Edge Cases

The examples below are synthetic illustrations. Image attributes are assumed for demonstration only; during real prompt writing, derive all visual details from actual user inputs.

## Example 1: Virtual Try-On + Background Replacement (`IV2V`)

User request: Dress the presenter in the hiking shell jacket from Image 1 and replace the studio backdrop with the mountain campsite from Image 2, preserving the presenter's identity and movements. Assume Image 1 shows a matte olive-green waterproof hiking shell with a high collar, black front zipper, and dark shoulder panels, and Image 2 shows an alpine meadow campsite with a tan dome tent, pine trees, and rocky mountain peaks under cool overcast daylight.

```text
# Multimodal Input Description
<Video1>: The reference source video.
<Image1>: A matte olive-green waterproof hiking shell jacket with a high collar, full-length black front zipper, and dark charcoal shoulder panels for <Subject2>.
<Image2>: An alpine meadow campsite with a tan dome tent, dark green pine trees, and rocky mountain peaks under cool overcast daylight for <Scene1>.

# Visual Style
Preserve the source video's overall visual style and natural camera rendering outside the declared edits. Match the presenter and new jacket to the cool overcast outdoor lighting, soft contact shadows, and edge blending of the mountain campsite.

# Static Description
<Subject1>: The presenter in <Video1>, retaining original face, hair, build, posture, and hands, wearing <Subject2>.
<Subject2>: A matte olive-green waterproof hiking shell jacket with a high collar, full-length black front zipper, and dark charcoal shoulder panels.
<Scene1>: An alpine meadow campsite with a tan dome tent in the midground, pine trees along the ridge, and rocky mountain peaks under a cool overcast sky.

# Retention Analysis
<Image1>: attribute_transfer for the olive-green hiking shell jacket's cut, color, material, high collar, black zipper, and dark charcoal shoulder panels only. Exclude any reference wearer, pose, other garments, and background.
<Image2>: attribute_transfer for the mountain campsite's terrain, tan dome tent, pine trees, mountain peaks, and cool overcast lighting only. Exclude incidental people and reference camera framing.
<Subject1>: Preserve the presenter's identity, face, hair, build, unedited clothing outside the jacket, placement, and movements across all shots.
<Subject2>: Replace only the presenter's original jacket on the upper torso and arms with the hiking shell from <Image1> wherever visible, preserving natural fabric drape, occlusion, and contact shadows.
<Scene1>: Replace the original studio backdrop with the mountain campsite from <Image2>, allowing matching ambient lighting and clean foreground-background blending.
<Video1>: fully_preserved for source identities, unedited clothing and props, source motion, camera movement, framing, action order, and timing.

# Shot Overview
Replace the presenter's jacket on <Subject1> with the olive-green hiking shell <Subject2> from <Image1>, and replace the studio background with the mountain campsite <Scene1> from <Image2>. Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.

# Frame Overlays
Preserve existing screen overlays outside the declared edit scope.
```

## Example 2: In-Place Scene Object Edit + Conditional Scene Effect (`mixed`)

User request: Change the casing of the piano beside the window to the walnut wood finish in Image 1 while keeping the piano structure and keys intact, and add golden light beams in the air near the window after the curtains open in the source video without affecting any people. Assume Image 1 shows a warm walnut color with fine, elongated wood grain. Because the exact timestamp when the curtains open is unknown, preserve the trigger condition in text.

```text
# Multimodal Input Description
<Video1>: The reference source video.
<Image1>: A warm walnut finish with fine, elongated wood grain for the piano casing in <Subject1>.

# Visual Style
Preserve the source video's overall visual style and scene lighting outside the declared edits. Match the piano finish to existing local shadows and integrate the light beams with the window area.

# Static Description
<Subject1>: The existing piano beside the window in <Video1>, with a warm walnut finish and fine, elongated wood grain on its casing.
<Scene1>: The existing room and window area in <Video1>.

# Retention Analysis
<Image1>: attribute_transfer for the walnut color and wood grain on the piano casing only. Exclude the reference object's geometry and surroundings.
<Subject1>: Change only the finish of the existing piano casing. Preserve the same piano, geometry, scale, placement, keys and hardware.
<Scene1>: Apply soft golden light beams in the air near the window after the existing curtains open. Keep the window, curtains and room layout intact. Keep the effect off people and the piano.
<Video1>: fully_preserved for source identities, scene content and object appearance outside the declared edits, source motion, camera movement, framing, action order and timing.

# Shot Overview
Apply the walnut finish from <Image1> to the piano casing in <Subject1>. When the source curtains open, add golden light beams in the window area of <Scene1>. Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.

# Frame Overlays
Preserve existing screen overlays outside the declared edit scope.
```

## Example 3: Text-Only Object Removal + Cooler Color Grade (`TV2V`)

User request: Remove the patterned rug under the sofa and shift the overall color grade slightly cooler while keeping the existing lighting direction and surface materials unchanged.

```text
# Multimodal Input Description
<Video1>: The reference source video.

# Visual Style
Apply a slightly cooler color grade across the frame by shifting color temperature toward cool blue-grey tones while preserving the original rendering medium, surface materials, and lighting structure.

# Static Description
<Subject1>: The patterned rug beneath the sofa in <Video1>, targeted for removal.
<Scene1>: The existing living room in <Video1>, with continuous bare flooring revealed beneath the sofa where <Subject1> is removed.

# Retention Analysis
<Subject1>: Remove the patterned rug under the sofa completely across all visible shots without adding any replacement object.
<Scene1>: Reconstruct only the bare floor naturally exposed beneath the sofa after removing <Subject1>, matching surrounding floor texture and shadows while keeping the sofa and all other furnishings intact.
<Video1>: fully_preserved for source identities, remaining objects, room layout, source motion, camera movement, framing, action order, and timing.

# Shot Overview
Remove the patterned rug <Subject1> beneath the sofa in <Scene1> and apply a cooler overall color grade. Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.

# Frame Overlays
Preserve existing screen overlays outside the declared edit scope.
```

## Composition and Timing Edge Cases

| User request | Handling |
| --- | --- |
| "Use Image 1 to replace both the person and the background, and put the necklace from Image 2 on the replaced person." | Bind both the subject and background edits to `<Image1>`, describing transferable character and environment attributes separately on that line. Add a necklace edit attached to the replaced character. |
| "Switch the background to a beach at 3 seconds, then add a blue aura after the background change finishes." | Bind the aura to the background edit. If the switch is instantaneous at 3 seconds, both take effect at that boundary; if the background edit has an explicit completion time, start the aura there. |
| "Replace the person from the start, and add a blue aura from 3 to 7 seconds in a 10-second video." | Split into 0–3 s (subject replacement only), 3–7 s (replaced subject plus aura), and 7–10 s (aura removed while retaining the replaced subject). Deliver a full six-section prompt for each segment. |
| "After the transition, turn the left forearm into blue particles over 4 seconds until it disappears." | Write the transition trigger and 4-second destructive progression in the entity's `Retention Analysis` and preserve the vanished end state. Do not invent an absolute timestamp for the transition or restore the forearm afterward. |

## Scope Edge Cases

| User request | Handling |
| --- | --- |
| "Remove the rug under the sofa." | `TV2V` scene-object removal. Identify the existing rug, reconstruct only the exposed floor, and preserve all surrounding furnishings. |
| "Replace the floor lamp to the left of the fireplace with the paper lamp in the image." | `IV2V` scene-object replacement. Identify the source floor lamp, transfer the paper lamp's appearance, and preserve the original placement and room layout. |
| "Make the overall color tone cooler while keeping the materials and lighting direction." | Use color grading to adjust hue and color balance within the declared scope while preserving rendering medium, materials, and lighting structure. |
| "Replace the outfit with the reference image", but the image is unreadable. | Report that no readable reference image is available. Proceed with `TV2V` only if the user chooses to supply a text target. |
| "Change the same coat to both red and blue at the same time." | Because target scope and timing completely overlap, ask the user to clarify the color split, region boundary, or sequence before writing. |
