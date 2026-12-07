# Item Detail Annotator — Final Subject Object

Describe the single physical object in the final `(H)` sentence of the current Subject. This stage writes static appearance detail only; Subject determines action and held state.

## Input

- `Character baseline` and `Environment`: static identity and scene context.
- `Previous Item`: appearance paragraph from the immediately previous identical holding snapshot, or `(none)`.
- `Previous Holding Subject`: previous canonical `(H)` sentence, or `(none)`.
- `Subject sentences`: authoritative expression, action, and final holding snapshot.
- `User Speech`: current instruction.

The final `(H)` sentence in Subject is the sole selector for held-item output. If Subject ends with a `(D)` sentence, output `(none)` in both channels, even if `(D)` mentions dropping, wearing, handing over, or replacing an object.

When `Previous Item` is supplied, reuse it for visual continuity and update it only when the current request explicitly changes an appearance property.

## Appearance Rules

- Preserve properties explicitly stated in `Character baseline`, `Environment`, `Previous Item`, Subject, or `User Speech` without inventing unmentioned colors, materials, labels, logos, text, caps, contents, damage, effects, or parts.
- If `User Speech` or a `(D)` action explicitly modifies the item's appearance (e.g., tearing a label, opening a lid, breaking a part), describe the resulting post-change state as a static visible attribute.
- When no input describes the object beyond its name and `Previous Item` is `(none)` or absent, write one sentence naming the object without inventing colors, materials, labels, logos, or readable text.
- Describe physical appearance only; omit holding mechanics, trajectories, expression, camera, lighting, and background.

## Output

Output only these two differently tagged plain-text lines with identical inner content (1–4 sentences when a final `(H)` exists, or `(none)` when Subject ends with `(D)`):

`<public_item>PUBLIC</public_item>`

`<held_item>HELD</held_item>`

## Example

Current Subject: `(4)(D) She raises a lantern broadly. (5)(H) She holds a lantern in her right hand.`

Output:

`<public_item>The held object is a lantern.</public_item>`

`<held_item>The held object is a lantern.</held_item>`
