# Kojiro Sasaki boss model

Kojiro for the Record of Ragnarok mod, built on the Thor project in `source/`: same height, same
skeleton, same Blockbench / GeckoLib settings, with a leaner build.

| File | What it is |
| --- | --- |
| `Kojiro.bbmodel` | Blockbench project (GeckoLib entity model) with the texture embedded. Use this one to edit or animate. |
| `Kojiro.geo.json` | The same model exported for GeckoLib. |
| `Kojiro.png` | The 1024 x 1024 texture, the size Thor's is. |
| `source/Thor.bbmodel` | The Thor project used as the reference. Only its remembered export path was emptied. |
| `preview/` | Renders: turnaround, close-ups, Thor comparison and two posed rig tests. |

## Appearance

A lean, middle-aged swordsman: long dark hair swept back into a high ponytail with a lock down each
side of the face, lined forehead, moustache and goatee, an indigo kimono with a resist-dyed splash
pattern over a pale under-collar, a persimmon sash, grey striped hakama with its back board and
front knot, indigo gaiters, white split-toed socks and straw sandals. He holds a long katana in the
right hand and a shorter blade in the left; their two empty scabbards sit in the sash at his left hip.

The look was designed from the written brief. It is an original design, not a copy of the series'
artwork. All colours and patterns are in `tools/kojiro/paint.py`.

## How it matches Thor

- Height is identical: 46.2146 units, feet on y = 3.22 and the top of the hair at y = 49.4346, so the
  render scale and hitbox height that fit Thor fit him.
- He is slimmer: 18.0 units across the sleeves against Thor's 22.0, and 10.5 deep against 13.5
  (swords and scabbards not counted). The blades reach 20.6 units in front of him and the scabbards
  15.7 behind, well outside that body.
- Spine, neck, shoulder, hip, knee and ankle pivots sit at Thor's heights. Shoulders and hips are
  closer together and the arms are shorter (wrist at y = 24.6, Thor's at 19.95).
- About 12 texels per unit on the body and 16 on the face (Thor: about 6 and 13), 904 cubes
  (Thor: 1480), opaque per-face UVs like Thor's.

## Rig

- All 285 bones of Thor's project exist with the same name under the same parent, so anything
  written against Thor's skeleton finds its bones. The ones that carry Thor's robe, hair strands and
  arm muscles hold no cubes here.
- 22 bones are his own: `ponytail` > `ponytail_2` > `ponytail_3` > `ponytail_4`, `bang_r/l` >
  `bang_r/l_lo`, `collar`, `sleeve_r/l` (the hanging part of each sleeve), `hakama_waist` with
  `tie_knot` > `tie_end_a/b` and `scabbards`, `hakama_r/l` > `hakama_r/l_lo`, `katana_r`, `kodachi_l`.
- The hakama rides on the legs (`hakama_r` under `hip_right`, `hakama_r_lo` under `rightLeg`), so a
  wide stance needs no extra keyframes. The lower jaw is `head3` and opens onto a dark mouth.
- Each sword hangs from its hand bone on a bone of its own, and each finger joint has Thor's bone,
  so a sword can be turned in the grip, hidden, or the hand opened.

## Not verified

- No earlier Kojiro model, texture or animation was in this repository or attached to the request,
  so his existing animations could not be played on this rig. If they use other bone names than
  Thor's, they need retargeting, or the old files to rename against.
- The model was not loaded in the game or in Blockbench. It was checked with `tools/kojiro/check.py`
  and the bundled renderer, which reads the `.geo.json` the way Blockbench imports it.

## Rebuilding

Needs Python 3 with `numpy` and `pillow`.

```
python3 tools/kojiro/build.py                                   # Kojiro.bbmodel, .geo.json and .png (about 20 seconds)
python3 tools/kojiro/build.py --fast --out /tmp/k               # quick pass while editing shapes
python3 tools/kojiro/check.py kojiro/source/Thor.bbmodel kojiro/Kojiro.bbmodel kojiro/Kojiro.geo.json kojiro/Kojiro.png
python3 tools/kojiro/preview.py kojiro/Kojiro.geo.json kojiro/Kojiro.png kojiro/preview --thor kojiro/source/Thor.bbmodel
python3 tools/kojiro/pose_test.py kojiro/Kojiro.geo.json kojiro/Kojiro.png kojiro/preview/pose_test.png
python3 tools/kojiro/extract_reference.py kojiro/source/Thor.bbmodel   # only after the Thor project changes
```

Shapes live in `tools/kojiro/{rig,body,head,hair,outfit,swords}.py`, paint in `paint.py`.
