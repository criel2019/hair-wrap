# Setting up a hairwrap job (for coding agents)

The user gives you two files and asks you to fit the hair from one onto the other:

- the **source**: a hairstyle model that includes the head it was made on (often an AI-generated model split into
  parts);
- the **target**: the user's character.

You do the setup. Look at every part of both files, decide what each part is, find the heights and windows the job
needs, write `job.json`, run it and report. Do not ask the user to name parts or read numbers for you: part names such
as `tripo_part_12` or `Object_3` say nothing, so decide from the pictures and tables below. Ask only when a file cannot
be read, or when the source has no head (hairwrap needs the head the hair was made on; tell the user so).

Every command is `python -m hairwrap ...`, run from this folder or with this folder on `PYTHONPATH`. Read `README.md`
for the meaning of every job field.

## 1. Pictures and tables of both files

```
python -m hairwrap inspect hairstyle.glb --views views/source
python -m hairwrap inspect character.glb --views views/target
```

For FBX add `--blender <blender executable>`. Each folder gets:

- `parts.txt`: one numbered row per part with its selector (the name to write in the job), node, material, vertex and
  triangle counts and bounding box in the pipeline frame (z up, the character faces -y, +x is the character's left),
  in file units.
- `overview.png`: the whole model from the front, the left side and the back, each part in its own colour with its
  number, and a grid in file units.
- `parts_01.png`, `parts_02.png`, ...: every part highlighted in orange in the same three views, with the rest of the
  model in grey around it. Blue is the part where something else covers it; a pink ring marks a small part.

Open the PNG files and look at them. Use the numbers to match pictures to rows of `parts.txt`. That number only
finds the row; in the job you write the selector, whose `#k` (submesh k of a node) is a different number.

## 2. Check the axes

In `overview.png` the FRONT view must show the face, upright, and the LEFT SIDE view must show the face on the left.
glTF/GLB files are +y up and face +z, the default. If a model lies down, faces away or faces sideways, find the
`--up` and `--front` that make the views right, rerun step 1 with them and write the same values into the job. Give
a value that starts with a minus with an equals sign (`--front=-y`); otherwise the command line takes it for an option.

## 3. Sort the source parts

Put every part of the source into exactly one of these lists:

| List | What goes in it |
| --- | --- |
| `head` | The head the hair was made on: face, skull and ears. If the neck or body is the same part, that is fine. If the head skin is split into several parts, list all of them. Required. |
| `eyes` | Separate eye parts: eyeballs, irises, eye whites, lashes. Each listed part must lie on one side (left or right of the centre line). If the eyes are only sculpted into the head (closed or painted eyes, no eye parts), leave `eyes` out and use `closed_eyes` (step 5). |
| `hair` | Everything that is hair: the main mass, bangs, side locks, strands, ahoge, buns, ponytails, braids. Accessories fixed in the hair (clips, ribbons, hair ties) also go here, since they must move with it. One output mesh per entry. |
| `exclude` | Everything else: body, clothes, eyebrows, mouth, teeth, tongue, small face pieces (eyelids, lash or brow fragments when the eyes are sculpted), stands, floating debris. |

Write `hair` and `exclude` both, so the job states a decision for every part. Use the selector exactly as `parts.txt`
gives it. When unsure whether a small part is hair, look at where it sits: on the hair surface or hanging from it is
hair; on the face below the hairline, or inside the head, is not.

Often the source has only two parts: the head (perhaps with the neck) and all of the hair merged into one part. Then
`overview.png` is enough: `head` is the head part, `hair` is the hair part, `exclude` is empty. Nothing else changes;
the merged hair runs as one entry and comes out as one mesh. The eyes are then usually sculpted into the head, so you
still need `closed_eyes` (step 5).

## 4. Sort the target parts

| Field | What goes in it |
| --- | --- |
| `head_skin` | Every skin surface of the head and face, including ears and separate face patches (eyelid skin, face details). A whole-body skin part is fine: it is cut at `neck_cut`. Not eyes, lashes, brows, mouth interior or teeth. |
| `eyes` | Eyeballs, irises, pupils, eye whites, eye highlights, lashes: whatever marks both eye openings. |
| `face_overlays` | Thin surfaces on the face that bangs must stay in front of: lashes, brows, eyelid lines and creases, lid shadows, eye highlights, iris and sclera cards. |
| `body_skin` | All of the skin, uncut: head, neck, torso, arms. |

The target's own hair, clothes and accessories are not listed anywhere.

`unit` is metres per file unit. glTF/GLB is in metres (`1.0`). For FBX or OBJ, read the character's height in
`parts.txt`: about 1.5 to 1.9 means metres, about 150 to 190 means centimetres (`0.01`). It only changes the
millimetre figures in the report.

## 5. Numbers from close views

`--only` draws chosen parts large from the front and the left side, with a labelled grid, concave creases in red, and
a table of horizontal sections (`detail_*.txt`: for each height z, the x range and the front-most and back-most y).
`--range ZMIN ZMAX` keeps only the triangles between two heights, to look at the head of a whole-body part.

```
python -m hairwrap inspect character.glb --views views/target --only "Body#0" "Face" --range 1.3 1.8
```

**`neck_cut`** (target, required). A height in the pipeline frame (z, file units) a little below the chin. Look at the
target's `head_skin` parts with `--only`, using `--range` around the head when they include the body. In the section
table, going down from the top, the chin ends where the front-most y (`y min`) jumps backwards: below the chin the
front surface is the neck. Below that the neck widens into the shoulders (`x min`/`x max` grow quickly). Put `neck_cut`
between the two: below the whole chin and jaw, above the shoulders. Too high cuts off the chin; too low takes in the
shoulders and makes the head too wide.

**`closed_eyes`** (source, only without eye parts). A search window in the pipeline frame, in file units:
`{"x": [min, max], "z": [min, max], "y": max}`. Look at the source `head` with `--only`. In the front view the lids
are red crease lines, one curve on each side at eye height. Open eyes sculpted into the head work the same way: use
the upper lid line.

- `x`: distance from the centre line, the same for both sides: from a little inside the inner end of the lid line to
  a little outside its outer end.
- `z`: a band around the lid lines, tight enough to leave out the brows above and the nose below.
- `y`: how far back the creases may lie. Use the front-most y at eye height from the section table plus about a third
  of the head depth there (`y min + (y max - y min) / 3`). This keeps out creases at the ears and the hairline.

## 6. Write the job and run it

Write `job.json` (paths are relative to the job file), with `"output"` set to a new folder, then:

```
python -m hairwrap run --config job.json
```

A run takes a few minutes. `prepare.json` in the output folder lists the hair parts it used: they must be the ones you
put in `hair`. The other JSON files hold diagnostic numbers without pass or fail limits; you need not read them.

If the run stops with a one-line error, fix the named field and run again; `--from <stage>` restarts from a later stage
when the earlier ones are unchanged. For example:

- `source.closed_eyes: no lid crease found in the window on the ... side`: widen `x` or `z`, or raise `y`, on that
  side's evidence in the detail view.
- `target.neck_cut ... no head-skin triangle lies above it`: the height is above the head; read it again from the
  section table.

## 7. Report

Tell the user:

- the job file and the output file (`<output>/hair.glb`, already in the character's axes and units);
- which source parts you took as hair, by number and a few words each, and which you left out and why;
- any part you were unsure about and what you decided;
- when the hairstyle has locks or braids that hang over the shoulders, chest or back: hairwrap does not push hair out
  of the body, so those may pass through it until spring bones or cloth in the game engine handle them.
