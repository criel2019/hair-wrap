# hairwrap

hairwrap moves a 3D hairstyle from the head it was made for onto another character's head.

![Two generated hairstyles moved onto one character](docs/media/hook.gif)

[Full video (38 s)](docs/media/hair_wrap.mp4)

You give it two files:

- the **source**: a hairstyle model that includes the head it was sculpted on;
- the **target**: your character.

hairwrap then:

1. finds matching parts on both heads (eyes, nose, mouth, chin, ears, skull);
2. fits the source head onto the target head;
3. carries the hair along with the head while keeping its volume above the scalp;
4. moves bangs in front of the eyes, lashes and brows.

The pipeline ends there. The result is the hair mesh in the target file's own axes and units, ready to import next
to the character. Hair-to-body collision (shoulders, back, chest) is intentionally left to the game engine's spring
bones or cloth/physics, which handle it while the hair moves.

| Matching parts on both heads | The source head wraps onto the target; the hair rides along |
| --- | --- |
| ![Correspondences between the source and target heads](docs/media/correspondences.png) | ![The source head and its hair wrapping onto the target head](docs/media/wrap.gif) |

![The original hair and two moved hairstyles on one character](docs/media/results.png)

Hair colours in the video were painted separately; hairwrap moves the mesh.

## Requirements

- Python 3.10 or newer.
- `numpy` (1.26 or newer) and `scipy` (1.11 or newer).
- Blender 4.0 or newer, only for FBX input. hairwrap runs it in the background to read the file. GLB, glTF and OBJ
  are read directly.

## Install

```
git clone https://github.com/criel2019/hair-wrap.git
cd hair-wrap
pip install -e .                # installs numpy and scipy too
```

Or run it in place without installing (numpy and scipy must already be installed):

```
set PYTHONPATH=C:\path\to\hair_wrap        (Windows)
export PYTHONPATH=/path/to/hair_wrap       (Linux, macOS)
```

## Let a coding agent set it up

AI-generated models come split into parts with names like `tripo_part_12`, so someone has to look at each part and
decide what it is: head, eye, hair or something else. A coding agent (Claude Code, Codex or similar) can do that for
you. Open the agent in this folder and ask, for example:

```
Fit the hair from meshes/hairstyle.glb onto my character meshes/character.glb.
```

The agent follows `AGENTS.md` (Claude Code reads it through `CLAUDE.md`): it draws every part of both files, sorts
the parts into head, eyes, hair and everything else, reads the neck height and other numbers off close views, writes
the job file, runs it and tells you which parts it took as hair. The agent needs to read images.

Setup is fastest when the source comes in two parts: the head as one part (the neck may come with it) and all of the
hair merged into one other part. Then there is almost nothing to sort; the overview picture alone shows which part is
which. The merged hair goes through the same pipeline with no extra settings and comes out as one hair mesh. Keep the
head a separate part from the hair: hairwrap needs the head on its own.

The rest of this page describes the same steps by hand.

## Walkthrough

### 1. Look at both files

```
python -m hairwrap inspect meshes/hairstyle.glb
python -m hairwrap inspect meshes/character.fbx --up +y --front +z --blender "C:/Program Files/Blender Foundation/Blender 4.2/blender.exe"
```

`inspect` lists every part with its vertex count, triangle count and bounding box. With `--up` and `--front` the
boxes are shown in the pipeline frame (z up, the character faces -y), which makes heights easy to read.

Pictures help when part names say nothing:

```
python -m hairwrap inspect meshes/hairstyle.glb --views views/source
python -m hairwrap inspect meshes/character.glb --views views/target --only "Body#0" --range 1.3 1.8
```

- `--views DIR` writes a numbered table of the parts (`parts.txt`), `overview.png` with every part in its own colour
  and number, and sheets `parts_NN.png` that show each part highlighted on the model from the front, the left side and
  the back.
- `--only SEL...` draws the chosen parts large from the front and the left side, with a grid in file units and concave
  creases (such as closed eyelids) in red. It also writes a table of horizontal sections, which shows where the chin
  ends and the neck begins.
- `--range ZMIN ZMAX` keeps only the triangles between two heights, for example the head of a whole-body skin.

Views and heights are in the pipeline frame, with `--up`/`--front` defaulting to `+y`/`+z` as in the job file.

A part is a mesh node. Each submesh (material group) of a node can also be picked on its own:

| Selector | Picks |
| --- | --- |
| `"Body"` | every submesh of the node `Body` |
| `"Body#2"` | submesh 2 of `Body` |
| `"material:Skin"` | every submesh that uses the material `Skin` |

### 2. Write a job file

`examples/job.example.json`:

```json
{
  "source": {
    "file": "meshes/hairstyle.glb",
    "up": "+y",
    "front": "+z",
    "head": ["Head"],
    "eyes": ["Eye_L", "Eye_R"],
    "exclude": ["Body", "Teeth"]
  },
  "target": {
    "file": "meshes/character.fbx",
    "up": "+y",
    "front": "+z",
    "unit": 0.01,
    "head_skin": ["Body#0"],
    "neck_cut": 145.0,
    "eyes": ["Eye_L", "Eye_R", "Eyelashes"],
    "face_overlays": ["Eyelashes", "Brows", "material:Eye_Highlight"],
    "body_skin": ["Body"]
  },
  "output": "out/character_hairstyle",
  "blender": "C:/Program Files/Blender Foundation/Blender 4.2/blender.exe"
}
```

Relative paths are resolved from the job file's folder.

**source**

| Field | Meaning |
| --- | --- |
| `file` | The hairstyle model (`.glb`, `.gltf`, `.obj`, `.fbx`). |
| `up`, `front` | The file's up axis and the direction the face looks, e.g. `"+y"` and `"+z"` (the glTF convention, the default). A 3-vector also works. |
| `head` | The head mesh the hair was made on. |
| `eyes` | Eye or lash parts of both eyes. They are split into left and right by their centres. |
| `closed_eyes` | For a head with sculpted, closed eyes and no eye parts. A search window in the pipeline frame, in file units: `{"x": [min, max], "z": [min, max], "y": max}`. `x` is the distance from the centre line, the same on both sides. The lid creases inside the window give the eye corners. Use either `eyes` or `closed_eyes`. |
| `hair` | Optional. The hair parts, one output mesh each. By default every part not used as head or eyes and not excluded is hair. |
| `exclude` | Optional. Parts that are neither head, eyes nor hair (a body, teeth, a stand). |
| `markers` | Optional. A `markers.json` written by an earlier run, edited by hand, to use instead of the automatic correspondences. |

**target**

| Field | Meaning |
| --- | --- |
| `file` | The character (`.glb`, `.gltf`, `.obj`, `.fbx`). |
| `up`, `front` | As for the source. |
| `unit` | Metres per file unit: `1.0` for metres, `0.01` for centimetres. It is used for the millimetre figures in the report. |
| `head_skin` | The skin of the head and face, including the ears. Several parts are merged by position. |
| `neck_cut` | A height along `up`, in file units, a little below the jaw. The head skin is cut there and the largest piece above it is the head shell. |
| `scale_parts` | Optional. The parts whose width and depth set the scale (see below). Default: the head shell (`head_skin` cut at `neck_cut`). |
| `eyes` | Eye, iris, sclera or lash parts of both eyes. They are split by the sign of x. |
| `face_overlays` | Optional. Surfaces the bangs must stay in front of: lashes, brows, eye cards, eyelid lines. Default: `eyes`. |
| `body_skin` | Optional. The whole skin, uncut (head, neck, shoulders, torso). The fit report measures penetration against it, and face_clear uses it to leave strands that sit behind the face skin. Default: `head_skin`. |

**job**

| Field | Meaning |
| --- | --- |
| `output` | The output folder. Default: `hairwrap_out` next to the job file. |
| `blender` | Optional. The Blender executable, for FBX input. Otherwise the `HAIRWRAP_BLENDER` environment variable or `blender` on `PATH` is used. |

### 3. Run it

```
python -m hairwrap run --config job.json
```

Each stage reads what the previous stages wrote to the output folder, so a run can start or stop anywhere:

```
python -m hairwrap run --config job.json --from fit --to shell
python -m hairwrap landmarks --config job.json
python -m hairwrap export --config job.json --key hair_C
```

Input problems, such as a missing file, a selector that matches nothing or a missing config field, stop the run with
a one-line message. The message names the field to fix.

### 4. Use the result

`out/character_hairstyle/hair.glb` (or `hair.obj`) is already in the character's frame and units. Import it next to
the character. No transform is needed.

## Stages

| Stage | Command | Writes |
| --- | --- | --- |
| prepare | `prepare` | `target.npz`, `source.npz`, `prepare.json` |
| landmarks | `landmarks` | `corr.npz`, `markers.json`, `landmarks.json` |
| fit | `fit` | `fit.npz` (`hair_A`, `hair_B`, `hair_C`), `fit.json` |
| shell | `shell` | `hair_D` in `fit.npz`, `shell.json` |
| face_clear | `face-clear` | `hair_E` in `fit.npz`, `face_clear.json` |
| export | `export` | `hair.glb`, `hair.obj`, `report.json` |

1. **prepare** reads both files and maps them into the pipeline frame. It builds the target head shell: the head skin
   cut at `neck_cut`, with the faces visible from outside marked. It scales the target into reference-head units.
2. **landmarks** aligns the source head to the target by a similarity transform (eyes, crown, back of the head, nose).
   It then pairs part with part on both heads:
   - the midline profile (bridge, nose, mouth, chin) and the eye corners;
   - a front grid laid out from the eye, nose, mouth and chin levels;
   - each ear, found on both heads and matched over its side outline (top with top, lobe with lobe, front with front,
     back with back);
   - the skull dome.

   The pairs are saved in `markers.json`. You can edit this file and pass it back as `source.markers`.
3. **fit** fits the source head surface onto the target head shell and carries the hair with it, in three versions:
   - `hair_A`: the landmark warp alone;
   - `hair_B`: the local motion of the fitted head;
   - `hair_C`: `hair_B` near the head, blending into `hair_A` farther out.
4. **shell** repeats the scalp pairs on offset layers (12, 28, 50 and 80 mm) along the normals of both heads. The warp
   then carries the space the hair occupies, so the hair keeps its height above a larger or smaller skull (`hair_D`).
   Hair farther from every pair than the outermost layer, such as long hair below the jaw, follows the head's overall
   similarity transform plus the offset of the place where that lock hangs from the head, so the squash near the
   lowest pairs does not pull it up and shorten it, and buns or ponytails stay joined to their roots.
5. **face_clear** brings bang strands that sit behind a face overlay (lashes, brows, eye cards) in front of it, with a
   smooth falloff along the strand (`hair_E`).
6. **export** writes the chosen version (default `hair_E`, the face-cleared hair) in the target's frame and units.

The pipeline ends after face_clear. There is no body-collision stage: give the hair spring bones with body colliders,
or cloth/physics, in the game engine.

## Outputs

- `hair.glb`: one mesh per source hair part, with positions and smooth normals. Vertices that coincide in the source
  share one normal, so split seams stay smooth.
- `hair.obj`: the same meshes as OBJ objects.
- `report.json`:
  - the exported key;
  - the scale `K` and `unit_m`;
  - `target_mm_per_reference_unit`;
  - vertex, triangle and part counts;
  - the bounding box in target units;
  - the report of every stage: landmark residuals, fit error, scalp height ratio and face-clear passes.
- `markers.json`: the correspondences, for hand editing.
- `fit.npz`: every intermediate version (`hair_A` to `hair_E`) in reference-head units. To export any of them, run
  `export --key`.

## Coordinates and scale

- **Pipeline frame.** z is up, the character faces -y, and +x is the character's left. `up` and `front` map a file
  into this frame: e_z = up, e_y = -front, e_x = e_y x e_z. This is a proper rotation, so triangle winding is
  kept. For glTF files (+y up, facing +z), a point (x, y, z) becomes (x, -z, y).
- **Centring.** The target should be centred left to right at x = 0. Eye parts are split into left and right by the
  sign of x.
- **Reference-head units.** All stages work at the size of one reference head (`hairwrap/reference.py`). The target
  is scaled by K so that its scale parts get the reference head's width and depth:

  K = sqrt(HEAD_WIDTH / width x HEAD_DEPTH / depth)

  Because of this, every distance rule in the stages has the same meaning on any character: search radii, the 12 to
  80 mm shell layers and the 0.8 mm face clearance. The source is brought to the same size by the similarity transform
  in the landmarks stage.
- **Export.** Positions are divided by K and mapped back through `up` and `front`. The hair comes out in the target
  file's own axes and units.
- **Millimetres.** Figures in the reports are reference-head millimetres. To convert them to the target's real size,
  multiply by `target_mm_per_reference_unit / 1000` from `report.json`, which equals unit / K.

## License

MIT. See `LICENSE`.
