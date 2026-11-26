# Restore your own EBSD maps

Use the trained model on your own EBSD maps: denoise the indexed pixels and fill the
unindexed ones. Maps can be `.ctf` files or NumPy arrays
(`.npy`, `.npz`). A `.ctf` comes back as a restored `.ctf`.

Two steps, both run from the repo root:

1. **`make_model_input.py`** converts `.ctf`, `.npy` or `.npz` maps to model input (`.npz`).
2. **`restore.py`** runs the model and writes the restored maps.

You need the trained model `runs/final/l1_0.10_l2_0.03125_bf16/best.pt` (see
[`runs/README.md`](../runs/README.md)).

### Example

`input_maps/` holds the measured titanium map:
`Ti_sample24_c11.ctf` (400 × 400 px, step 2.5 µm, 8.6 % unindexed) and
`Ti_sample24_c11_256_by_256.ctf`, its top-left 256 × 256 px, the part used in the paper.

```bash
python restore_your_maps/make_model_input.py restore_your_maps/input_maps/Ti_sample24_c11_256_by_256.ctf
python restore_your_maps/restore.py --input restore_your_maps/model_input \
    --ckpt runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```

This writes `restore_your_maps/restored_maps/Ti_sample24_c11_256_by_256_restored.ctf`.
To restore the full map, use `input_maps/Ti_sample24_c11.ctf` instead (or the whole
`input_maps/` folder for both).

## Folder layout

```
restore_your_maps/
├── input_maps/       # your maps: .ctf, .npy or .npz
├── model_input/      # model input (.npz), written by make_model_input.py
├── restored_maps/    # restored maps (.npz, and .ctf for .ctf input), written by restore.py
├── make_model_input.py
└── restore.py
```

---

### Input formats

| Format | Euler angles | Unindexed pixels |
|---|---|---|
| `.ctf` | read from the file (degrees) | `Phase = 0` |
| `.npy` | one array (H × W × 3), Bunge, **radians** | pixels with all three angles exactly 0 |
| `.npz` | array `noisy` (or `euler`), H × W × 3, Bunge, **radians** | array `mask` (True = unindexed) if present, otherwise all-zero pixels |

For `.npy` / `.npz` in degrees, add `--degrees`.

---

## Step 1: make the model input

```bash
python restore_your_maps/make_model_input.py restore_your_maps/input_maps/map.ctf
```

You can pass several files, or a folder (searched recursively for `.ctf`, `.npy` and `.npz`).
Output goes to `restore_your_maps/model_input/<name>.npz` (change with `--out_dir`).

Each `.npz` holds `noisy` (H × W × 3 Bunge Euler angles in radians, unindexed pixels set to 0),
`mask` (True = unindexed) and the path of the input file.

## Step 2: restore

```bash
python restore_your_maps/restore.py \
    --input restore_your_maps/model_input \
    --ckpt  runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```

`--input` can be one `.npz` or a folder. For each map, `restore_your_maps/restored_maps/`
(change with `--out_dir`) gets:

| File | Contents |
|---|---|
| `<name>_restored.npz` | `restored` (H × W × 3 Bunge Euler, radians), `mask` (filled pixels), `noisy` (input) |
| `<name>_restored.ctf` | only for `.ctf` input: the original `.ctf` with the restored orientations |

It also prints how many pixels were filled and the mean change on the measured pixels
(the average disorientation between the input and the restored map on indexed pixels).
