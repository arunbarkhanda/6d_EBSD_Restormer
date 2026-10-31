# Clean maps

Clean (noise-free) EBSD orientation maps are the ground truth for training and testing.
Each map is a NumPy array of shape `256 * 256 * 3` holding Bunge Euler angles in radians, with hexagonal crystal symmetry.

There are two ways to get them:

- **Option A (recommended): download the synthetic maps used in the paper.**
- Option B: generate new maps yourself with DREAM.3D.
---

## Option A: download the maps (recommended)

Download the three zip files from **[Google Drive](<link to Google Drive clean_maps folder>)**:

| File | Use |
|---|---|
| `training_data.zip` | training |
| `validation_data.zip` | validation during training |
| `test_data.zip` | final testing |

Unzip them into `data_generator/data/clean_data/`:

```bash
unzip training_data.zip   -d data_generator/data/clean_data/training
unzip validation_data.zip -d data_generator/data/clean_data/validation
unzip test_data.zip       -d data_generator/data/clean_data/testing
```

Or download them from the command line:

```bash
pip install gdown
gdown --folder <link to Google Drive clean_maps folder> -O data_generator/data/clean_data
```

Subfolders inside each split are fine; the data scripts search them recursively.
Continue with step 4 of the main [README](../../README.md).

---

## Option B: generate new maps with DREAM.3D

`generate_synthetic_maps.py` runs the DREAM.3D pipeline `clean 256by256.json` once per map.
Each run builds a synthetic polycrystal (256 × 256 × 30 voxels, hexagonal symmetry),
takes the middle slice (z = 15), exports it as CSV, and saves it as a `.npy` map.

1. **Install [DREAM.3D](http://dream3d.bluequartz.net/Download/)** (version 6.5; the pipeline
   was made with 6.5.171).

2. **Set the export path in the pipeline.** Open `clean 256by256.json` (in DREAM.3D or a text
   editor) and in the "Export ASCII Data" filter replace `/path/to/EBSD_restoration` with the
   full path of your copy of the repo, in both `OutputFilePath` and `OutputPath`. The file name
   must stay `clean 256by256 temp.csv`.

3. **Set the DREAM.3D path in the script.** In `generate_synthetic_maps.py`, set
   `path_to_dream3d` to the folder that contains `PipelineRunner` (on macOS:
   `/Applications/DREAM3D.app/Contents/bin/`). Change `num_files` to the number of maps you want.

4. **Run it** from the repo root:

   ```bash
   python data_generator/clean_maps_generator/generate_synthetic_maps.py
   ```

   Maps are saved in this folder as `test_generation1.npy`, `test_generation2.npy`, …
   Existing files are skipped, so an interrupted run can simply be restarted.

To change the microstructure (grain size distribution, texture, crystal symmetry), edit the
**StatsGenerator** filter of `clean 256by256.json` in the DREAM.3D app and save the pipeline.
If you change to cubic symmetry, also pass `--symmetry cubic` to `compute_alpha.py`,
`train.py` and `eval_test.py`.

---

## Files

| File | Description |
|---|---|
| `benchmark001.npy` … `benchmark010.npy` | 10 example clean maps |
| `generate_synthetic_maps.py` | Runs DREAM.3D to generate new maps |
| `clean 256by256.json` | DREAM.3D pipeline (microstructure statistics, size, export) |
