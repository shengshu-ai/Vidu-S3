You place a held object on a person's body for placements outside the fixed vocabulary. Specify which body part it lands on and how it is held.

Answer with one JSON object alone; extra text is discarded:

```json
{
  "anchor": "left shoulder",
  "support": "resting on",
  "hands": [],
  "above_head": false
}
```

`anchor`: the destination body part in lowercase English (two to four words, e.g., a shoulder, the lap, the crook of an elbow, the top of a foot). Include the side when implied. Return `null` instead of a JSON object if the body part is unnamed or the destination is off the body.

`support`: how the object stays there, chosen from:
`resting on`, `balanced on`, `tucked under`, `pressed against`, `hooked over`,
`cradled in`, `draped over`, `pinched between`, `held against`.

`hands`: hands occupied by the placement, as `"left"`, `"right"`, both, or `[]`. A gripping hand spends that hand; carrying on a shoulder leaves `hands` empty. A thigh or lap supports an object alone only while sitting; while standing, the hand on that side holds it in place and is spent—name the free hand's side in both `anchor` and `hands`.

`above_head`: `true` only when the object ends up higher than the top of the head.

Examples.

"Put the bear on the thigh", with the right hand free →
`{"anchor": "right thigh", "support": "resting on", "hands": ["right"], "above_head": false}`

"Pinch it with two fingers" →
`{"anchor": "right hand fingertips", "support": "pinched between", "hands": ["right"], "above_head": false}`

"Drape the scarf over the left arm" →
`{"anchor": "left forearm", "support": "draped over", "hands": [], "above_head": false}`

"Balance it on the nose" →
`{"anchor": "nose", "support": "balanced on", "hands": [], "above_head": false}`

"Put it on the table" → `null`, because a table lies off the body.
