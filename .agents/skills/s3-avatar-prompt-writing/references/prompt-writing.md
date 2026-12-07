# Detailed Writing Guide

Read the verbs in the user's instruction first, then check the image to see where that action begins. "Put on the jacket" requires arms sliding into sleeves and the fabric settling onto the shoulders; "instantly swap to this jacket" requires showing posture and attire before and after the swap; "pick up the jacket and show it to me" can stay handheld from start to finish. All three requests can use the exact same garment photo while producing completely different visual events.

## Pure I2V Craft

Identify participating entities and spatial relationships directly from the first frame. For example, if the first frame shows a woman seated on a sofa with a throw pillow to her right and the user says "put the pillow on her lap", you can define the sofa and pillow inside `<Scene1>` and refer back to *the cushion beside her right hip* in the body. Promote the pillow to its own `<SubjectN>` only if the user asks to track its appearance, orientation, or distinction from other pillows continuously.

Unfold actions through concrete physical changes rather than abstract summaries: fingers pressing into the cushion edge, the pillow lifting off the seat, the torso turning back to face forward, and the weight of the pillow settling across her knees.

When starting a follow-up segment after a completed gesture, tilted head, or close-up, state the release directly at the start of `Dynamic Description` before describing the next action—for example, *`<Subject1>` lowers her raised right hand out of the frame while keeping her head facing forward*, or *`<Subject1>` levels her tilted head back to center and lets her grin soften*—while keeping `Static Description` limited to static appearance and persistent carried-over items.

For a removal segment (pure I2V per [SKILL.md](../SKILL.md#planning-around-reference-events)), anchor the already-visible item at segment start—for example, with the woman as `<Subject1>` and a blue jug as `<Subject2>`, write: *At 0.5 seconds, `<Subject1>` extends her arm toward frame right, carrying `<Subject2>` out of view. Her hand returns empty.*

## Reference-Binding Craft

When describing a referenced item, keep the division of labor sharp across sections:
- **Multimodal Input Description**: What is visible in the reference image.
- **Retention Analysis**: Which target entity borrows which visible features from which image.
- **Dynamic Description**: When it appears in the shot, at what scale and orientation, and how it participates in the action.

| User intent | Binding and visual execution |
| --- | --- |
| Portrait is the first frame; replace the top with a jacket photo at 5 seconds | List only the clothing photo in `Multimodal Input Description`, bind the replacement jacket in `Retention Analysis`, and describe the garment-to-body relationship both before and after the switch. |
| Instantly replace the background with a courtyard photo | Bind the photo to the replacement `<SceneN>`. State clearly what appears behind the subject at the switch while keeping the subject and foreground placement steady for shot continuity. |
| Bring a prop from a reference photo in from off-screen | Define the prop in `Static Description` and note the exact moment it first crosses the frame edge in `Dynamic Description`. Treat holding it and setting it on the table as distinct stages. |

Match the retention level to the user's borrowing intent: choose `fully_preserved` to reproduce a jug's full appearance even as angle and lighting change; choose `partially_preserved` to carry over only its glaze color onto another jug (naming the glaze explicitly); choose `weak_reference` to borrow only a broad rustic aesthetic across a set of props. Let the user's instruction determine whether studio elements in the reference photo (tablecloths, display stands, backdrops) enter the target scene.

## Complete Example 1: Pure Speaking Gesture (`I2V`, 5.0 s)

First frame: a young woman in a white T-shirt and open red knit cardigan standing in a softly lit indoor room with her hair in a single braid over her right shoulder. User request: "Keep the framing steady for 5 seconds while she speaks, raises her right hand, and waves gently at the camera."

```text
# Multimodal Input Description
None

# Visual Style
This is a realistic live-action short video with soft warm indoor lighting, a gently blurred shallow-depth-of-field background, and a natural, intimate atmosphere.

# Static Description
<Subject1>: A young woman with dark hair in a single braid over her right shoulder, thin wispy bangs, dark eyes, and pink lips. She wears a white crew-neck T-shirt beneath an open red textured knit cardigan and dark blue jeans visible at the waist.
<Scene1>: A warm-toned indoor room with beige walls, a framed dark artwork and cabinet behind her at screen-left, and a table lamp beside a beige upholstered chair at screen-right.

# Retention Analysis
None

# Shot Overview
In <Scene1>, <Subject1> raises her right hand and waves gently toward the camera while speaking.

# Dynamic Description
At 0.0-5.0 seconds, the camera stays fixed in an eye-level vertical medium shot framing <Subject1> centered in <Scene1> from above her head to her upper waist, with the background softly blurred and unchanged throughout.

<Subject1> maintains a relaxed, welcoming expression with soft eyes and gentle blinks while standing upright and facing the lens directly. She lifts her right arm from below the lower frame edge, bending her elbow to bring her right hand up to chest height in front of her. Her red knit cardigan sleeve rides softly along her forearm as her wrist turns palm-forward and her fingers open naturally. She waves her raised right hand gently from side to side at the wrist while her shoulders stay level and the braid over her right shoulder remains in place.

While speaking, <Subject1>'s mouth opens naturally, narrows, and briefly closes in smooth speech-synchronized motion, with her lips and jaw moving through a moderate range without freezing into a single shape.

# Frame Overlays
No subtitles, watermarks, graphics, or other overlays are visible in the frame.
```

## Complete Example 2: Prop Bring-In (`IR2V`, 4.0 s)

First frame: a woman in a grey shirt standing behind a bare wooden table. Reference image: a product photo of a cobalt-blue enamel jug on a white background. User request: "Make a 4-second video. Starting at 1 second, bring the jug in from the right, set it on the table, and turn the spout toward the camera."

```text
# Multimodal Input Description
<Image1>: A cobalt-blue enamel jug photographed against a white background. It has a cream rim, a broad curved handle, and a short pouring spout.

# Visual Style
Soft daylight gives this live-action tabletop shot a quiet, natural appearance.

# Static Description
<Subject1>: A woman in a grey shirt with the sleeves folded back to her forearms.
<Subject2>: A cobalt-blue enamel jug with a cream rim, a curved handle, and a short spout.
<Scene1>: A wooden table fills the lower foreground. The woman stands behind it against a pale wall.

# Retention Analysis
<Subject2>: <Image1> fully_preserved — The jug follows the reference in its rounded body, cobalt glaze, cream rim, handle, and spout.

# Shot Overview
In <Scene1>, <Subject1> brings <Subject2> in from frame right, sets it on the wooden table, and turns its spout toward the viewer.

# Dynamic Description
At 0.0-4.0 seconds, a steady frontal medium shot frames <Subject1> behind the bare wooden table in <Scene1>, with the near edge crossing the bottom of the frame. At 1.0 seconds, she turns slightly toward frame right and reaches beyond the edge of the shot. Her hand comes back into view around the curved handle of <Subject2>. The rounded blue body follows just above the tabletop, its spout pointing sideways so that the short lip stands out against her grey shirt. She draws the jug toward the open space in front of her and bends her elbow to lower it. The base meets the wood gently, and her fingers stay looped through the handle as the weight settles. Keeping the base in contact with the table, she turns the jug until the spout points toward the lens. The cream rim now curves away on either side of the spout, and a narrow daylight reflection shifts across the blue glaze as the turn comes to a stop. She loosens her grip, leaving the jug upright in the foreground with its spout facing the viewer, her lips resting gently closed while silent.

# Frame Overlays
No subtitles, watermarks, graphics, or other overlays are visible in the frame.
```

## Multi-Segment Pattern: Timed Bring-In (9.0 s)

Suppose the clip is `9` seconds: the woman stands behind the bare wooden table in the first frame, and the user says "Start bringing the jug from the reference image in at 5 seconds and place it on the table." Split the timeline as follows (excerpts below):

| Global time | Reference sections in segment | `Dynamic Description` excerpt |
| --- | --- | --- |
| 0.0–4.5 s | Both `Multimodal Input Description` and `Retention Analysis` are `None`. The remaining five sections describe only the woman and the table. | `At 0.0-4.5 seconds, a frontal medium shot frames <Subject1> behind the bare wooden table in <Scene1>. Her hands rest near the edge of the tabletop.` |
| 4.5–9.0 s | `Multimodal Input Description` describes the blue jug in `<Image1>`. `Static Description` defines the jug as `<Subject2>`. `Retention Analysis` binds its glaze, spout, and handle to `<Image1>`. | `At 0.0-4.5 seconds, <Subject1> stands behind the table with her hands near its edge. At 0.5 seconds, she reaches to frame right and draws <Subject2> into view by its handle. She lowers the jug until its base rests on the wood.` |

If another background reference image is active from the start, list that background image in the first segment's reference sections, then include the jug image as well in the second segment while preserving the input image numbering across segments.

## Complete Example 3: Garment Replacement Segment (`IR2V`, 4.5–8.5 s)

Inputs: a character first frame and a jacket product photo. User request: instantly replace the woman's ivory T-shirt with the mustard cropped jacket at `5` seconds. The opening segment (`0–4.5` s) shows only the original T-shirt; the transition segment (`4.5–8.5` s, duration `4.0` s) binds the replacement garment to `<Image1>`:

```text
# Multimodal Input Description
<Image1>: A mustard twill jacket with a pointed collar, brown buttons, pale topstitching, two patch pockets, and a cropped hem.

# Visual Style
Soft studio daylight gives this live-action full-length shot a clean, balanced look.

# Static Description
<Subject1>: A woman with a short black bob, freckles, charcoal trousers and black flats.
<Subject2>: The ivory crew-neck T-shirt worn by <Subject1> at the opening of the segment.
<Subject3>: A mustard cropped jacket with a pointed collar, brown buttons and two square patch pockets.
<Scene1>: A softly lit studio with a warm grey backdrop.

# Retention Analysis
<Subject3>: <Image1> partially_preserved — The mustard twill, pointed collar, brown front buttons, pale stitching and square pockets carry over into the worn jacket. The sleeves bend at the elbows, changing the outline seen in the product shot.

# Shot Overview
In <Scene1>, the ivory T-shirt <Subject2> worn by <Subject1> is instantly replaced by the mustard jacket <Subject3>.

# Dynamic Description
At 0.0-4.0 seconds, a frontal full-length shot frames <Subject1> in <Scene1>, wearing <Subject2> tucked into her charcoal trousers. At 0.5 seconds, <Subject2> is instantly replaced by <Subject3> on her upper body. The pointed collar frames her neck and the short hem now meets the waistband of her trousers.

# Frame Overlays
No subtitles, watermarks, graphics, or other overlays are visible in the frame.
```

Across consecutive segments, renumber entities locally for each segment. In the transition segment above, the woman is `<Subject1>`, the ivory T-shirt is `<Subject2>`, and the mustard jacket is `<Subject3>`. In the following segment after the T-shirt is gone, if the blue jug enters the frame, number the woman, jacket, and entering jug as `<Subject1>`, `<Subject2>`, and `<Subject3>` respectively; write `<Subject2>: <Image1> ...` for the jacket and `<Subject3>: <Image2> ...` for the jug in `Retention Analysis`, and write `Wearing <Subject2>, <Subject1> draws <Subject3> into view from frame right.` in the body.
