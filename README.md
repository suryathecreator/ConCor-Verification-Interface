# ConCor Wildlife Verification Interface

A small CPU-only local web app for reviewing wildlife mask proposals from a parquet file, saving accept/delete decisions to JSON, resuming later, and exporting a filtered parquet with rejected masks removed.

## Quickstart

From the cloned repo root, put your parquet and unpacked images under `data/`, install the small CPU-only dependencies, and start the server:

```bash
/usr/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data edits exports
python server.py --parquet data/masks.parquet --image-root data/images --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

In the interface:

- **Prev Image / Next Image** moves between images.
- **Prev Mask / Next Mask** moves between mask proposals for the current image.
- In editable review mode, **Accept** marks the current mask as kept.
- In editable review mode, **Delete** marks the current mask as removed from the exported parquet.
- In editable review mode, press `1` to accept the current mask and automatically advance to the next mask.
- In editable review mode, press `2` to delete the current mask and automatically advance to the next mask.
- In editable review mode, **Save JSON** writes the current decisions to `edits/decisions.json` as a local checkpoint.
- In editable review mode, **Download JSON** saves first, then downloads only `decisions.json`.
- In editable review mode, **Export + Download Bundle** first saves `edits/decisions.json`, then writes `exports/updated_masks.parquet`, then downloads `exports/review_outputs.zip` containing both files.
- In read-only viewer/diff modes, the edit/export buttons are hidden and the status badge shows whether a mask is just being viewed, kept, removed, or added.

The app does not autosave each accept/delete click to JSON. Decisions live in server memory until **Save JSON**, **Download JSON**, or **Export + Download Bundle** writes `edits/decisions.json`. Use **Save JSON** periodically, **Download JSON** when you only need the edit log, and **Export + Download Bundle** when you want the JSON and updated parquet together.

Minimum parquet requirements:

- A COCO-style RLE mask column, default `mask_rle_counts`.
- Dimensions for rendering masks: either `mask_rle_height` + `mask_rle_width`, or fallback `image_height` + `image_width`.
- An image path column, default `file_name`, if you want photos behind the overlay. Without it, masks can still render on a blank background.

Decision keys are hashes. The required ingredient is the RLE mask value. The app also includes `image_id`, `file_name`, `bbox`, and `mask_score` when present, which makes keys more stable and unique. In practice, Snapshot Serengeti has all of these.

If your parquet uses different column names, specify them in the CLI:

```bash
python server.py \
  --parquet data/new_masks.parquet \
  --image-root data/images \
  --file-name-column image_path \
  --image-id-column image_uuid \
  --mask-rle-column segmentation_rle \
  --mask-height-column mask_h \
  --mask-width-column mask_w \
  --image-height-column height \
  --image-width-column width \
  --mask-score-column confidence \
  --bbox-column box \
  --label-column class_name
```

Path rule: `--image-root` plus the row's image path should point to the real image.

```text
--image-root data/images
file_name S5/H03/H03_R1/S5_H03_R1_IMAG0056.JPG
= data/images/S5/H03/H03_R1/S5_H03_R1_IMAG0056.JPG
```

If the parquet path includes `images/`, point at the parent folder:

```text
--image-root data
file_name images/S5/H03/H03_R1/S5_H03_R1_IMAG0056.JPG
= data/images/S5/H03/H03_R1/S5_H03_R1_IMAG0056.JPG
```

To compare an original parquet against an exported parquet:

```bash
python server.py \
  --original-parquet data/masks.parquet \
  --exported-parquet exports/updated_masks.parquet \
  --image-root data/images
```

This starts read-only diff mode:

- Diff mode shows changed masks first: **Removed** and **Added** masks appear before **Kept** masks.
- **Kept** means the mask row exists in both parquets.
- **Removed** means the mask row exists in the original parquet but not the exported parquet.
- **Added** means the mask row exists in the exported parquet but not the original parquet.

If you pass only one of `--original-parquet` or `--exported-parquet`, the app starts as a read-only dataset viewer:

```bash
python server.py --original-parquet data/masks.parquet --image-root data/images
python server.py --exported-parquet exports/updated_masks.parquet --image-root data/images
```

## Overview

The interface opens a parquet file, groups masks by image, and lets you review one image and one mask at a time. In editable review mode, you can accept or delete each mask. You can restart the app with the same parquet and JSON to resume from the stored cursor and see all previous decisions. In read-only viewer mode, you can inspect a single parquet without editing. In read-only diff mode, you can compare an original parquet against an exported parquet and inspect which masks were kept, removed, or added.

The original parquet is never overwritten. You can download just the current JSON at any point. When you export, the app saves the current JSON, writes a new parquet to `exports/updated_masks.parquet`, and downloads `exports/review_outputs.zip` with both outputs. Rows marked `deleted` are removed, while accepted and undecided masks remain unchanged.

## Features

- Navigate images.
- Navigate masks within each image.
- Accept or delete each mask.
- Use keyboard fast review: `1` accepts and advances, `2` deletes and advances.
- Revisit masks and see prior decisions.
- Resume from an existing parquet plus JSON.
- Save decisions to JSON checkpoints.
- Download decisions as JSON only.
- Export an updated parquet with deleted masks removed.
- Download the saved JSON and updated parquet together as one bundle.
- View a single parquet without editing via `--original-parquet` or `--exported-parquet`.
- Compare original and exported parquets via `--original-parquet` plus `--exported-parquet`.
- Run fully on CPU on a laptop or Hyak compute node.
- Resolve images from exact parquet paths, nested unpacked folders, or flat folders when filenames are unambiguous.
- Show a blank/mask-only view when an image is missing or ambiguous.

## Data Layout

Recommended local layout from the repo root:

```text
ConCor-Wildlife-Verification-Interface/
  server.py
  static/
  requirements.txt
  data/
    masks.parquet
    images/
      S1/...
      S2/...
  edits/
    decisions.json
  exports/
    updated_masks.parquet
```

`data/`, `masks.parquet`, `edits/`, and `exports/` are ignored by Git. The sample/debug parquet and copied image data are local working files and should not be committed.

Python 3.11+ is sufficient. The commands below use Python 3.12 when available.

For the current local debug setup, the image data comes from:

```text
../SpeciesDataset/datasets/SnapshotSerengeti/data
```

The current Snapshot Serengeti image tree already uses parquet-compatible relative paths under `data/images/...`, so no filename changes are expected. If a future dataset is unpacked differently, point `--image-root` at the folder containing images. The app first tries exact relative paths, then recursively searches for path suffix matches, then tries basename matches for flat folders. If a basename appears more than once, the app marks that image ambiguous rather than guessing.

## Parquet Columns

The app uses canonical internal names, but you can map different parquet column names with CLI arguments.

Required for mask overlays:

- `mask_rle_counts`, or another column passed with `--mask-rle-column`.
- `mask_rle_height` and `mask_rle_width`, or fallback `image_height` and `image_width`.

Required for showing photos:

- `file_name`, or another column passed with `--file-name-column`.

Useful for grouping, display, and stable decision keys:

- `image_id`
- `image_width`
- `image_height`
- `mask_score`
- `bbox`
- `label`
- `species`
- `common_name`
- metadata columns such as `category`, `prompt_class`, `image_metadata`, and annotation metadata

The app reads available optional columns and ignores optional columns that are missing. Mask overlays are generated from the COCO-style RLE stored in the configured mask RLE column.

For Snapshot Serengeti, no column mapping flags are needed because the parquet already uses the default names:

```text
image_id, file_name, image_width, image_height,
mask_rle_counts, mask_rle_height, mask_rle_width,
mask_score, bbox, label, species, common_name
```

## Decision JSON

By default, decisions are saved to:

```text
edits/decisions.json
```

The JSON stores:

- `source_parquet`: the parquet path used when the decisions were saved.
- `updated_at`: the last save time.
- `cursor`: the current image and mask index for resuming.
- `decisions`: accept/delete decisions keyed by a stable hash derived from the canonical values for `image_id`, `file_name`, `mask_rle_counts`, `bbox`, and `mask_score`.

Each mask decision records `accepted` or `deleted`, plus useful row and image metadata such as `row_index`, `image_id`, `file_name`, `mask_score`, `bbox`, `label`, `species`, and `common_name`.

Clicking **Download JSON** saves this JSON and downloads only `decisions.json`. Clicking **Export + Download Bundle** also saves this JSON before writing the parquet, so the bundled JSON and parquet describe the same review state.

## Export Semantics

- The original parquet is never overwritten.
- Rows marked `deleted` are removed.
- Rows marked `accepted` remain unchanged.
- Undecided rows remain unchanged.
- No extra decision columns are added to the exported parquet.
- The updated parquet is written to `exports/updated_masks.parquet`.
- Export also writes `edits/decisions.json`.
- The downloadable bundle is written to `exports/review_outputs.zip` and contains `decisions.json` plus `updated_masks.parquet`.

## Diff And Viewer Modes

Use the original/exported flags when you want read-only inspection instead of editing:

```bash
python server.py --original-parquet data/masks.parquet --image-root data/images
python server.py --exported-parquet exports/updated_masks.parquet --image-root data/images
```

Passing one parquet this way opens a dataset viewer. You can flip through images and masks, but there are no accept/delete/save/export controls.

Passing both opens a diff viewer:

```bash
python server.py \
  --original-parquet data/masks.parquet \
  --exported-parquet exports/updated_masks.parquet \
  --image-root data/images
```

Diff mode compares masks using the same stable mask hash used by decision JSON: canonical `image_id`, `file_name`, `mask_rle_counts`, `bbox`, and `mask_score`. If `bbox` or `mask_score` are missing, the hash still works with the available values. The RLE value is the most important part.

Diff mode orders the review queue so changed masks are shown first. Rows removed from the exported parquet appear first, rows added to the exported parquet appear next, and rows kept in both files appear after the changed masks.

Diff statuses:

- `Kept in exported parquet`: the mask exists in both files.
- `Removed from exported parquet`: the mask exists in the original but not in the exported file.
- `Added in exported parquet`: the mask exists in the exported file but not in the original file.

If your original and exported files use non-default column names, pass the same column mapping flags you would use for editable review mode.

## Laptop / Local CPU Quick Start

Run these commands from the directory where you want to clone the repo:

```bash
git clone git@github.com:suryathecreator/ConCor-Wildlife-Verification-Interface.git
cd ConCor-Wildlife-Verification-Interface
/usr/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data edits exports
python server.py --parquet data/masks.parquet --image-root data/images --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## Current Local Snapshot Serengeti Debug Setup

From the repo root:

```bash
mkdir -p data edits exports
rsync -a ../SpeciesDataset/datasets/SnapshotSerengeti/data/ data/
cp ../SpeciesDataset/datasets/SnapshotSerengeti/outputs/fixed3/masks.parquet data/masks.parquet
python server.py --parquet data/masks.parquet --image-root data/images --host 127.0.0.1 --port 8000
```

No filename updates are expected for this dataset because the copied `data/images/...` paths already match the parquet `file_name` values. If validation ever requires a compatibility mirror or filename adjustment, document exactly what changed before sharing the run.

## Future Unpacked-Image Setup

For future datasets, place the parquet and unpacked images under a data-like folder:

```bash
mkdir -p data
cp /path/to/masks.parquet data/masks.parquet
cp -R /path/to/unpacked/images data/images
python server.py --parquet data/masks.parquet --image-root data/images
```

The images do not need to be flattened. The app walks `data/images` recursively when exact parquet paths do not resolve.

If the new parquet uses non-default column names, pass the relevant mapping flags:

```bash
python server.py \
  --parquet data/masks.parquet \
  --image-root data/images \
  --file-name-column image_path \
  --mask-rle-column rle \
  --mask-height-column rle_height \
  --mask-width-column rle_width
```

## Resume A Review

```bash
python server.py --parquet data/masks.parquet --image-root data/images --decisions edits/decisions.json
```

## Hyak Interactive CPU Run

This app does not need a GPU. Run it on a CPU compute node, then tunnel the port to your laptop.

On your laptop:

```bash
ssh <uw-netid>@klone.hyak.uw.edu
```

On Hyak:

```bash
salloc --account=<account> --partition=<cpu-partition> --cpus-per-task=2 --mem=8G --time=02:00:00
hostname -f
cd /gscratch/<group>/<uw-netid>/ConCor-Wildlife-Verification-Interface
/usr/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py --parquet data/masks.parquet --image-root data/images --host 0.0.0.0 --port 8000
```

If `/usr/bin/python3.12` on Hyak cannot bootstrap `pip`, use a module-provided Python 3.11+ instead. On this machine, the following path worked for validation:

```bash
/mmfs1/sw/contrib/coenv-src/python/3.11.9/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py --parquet data/masks.parquet --image-root data/images --host 0.0.0.0 --port 8000
```

Leave the server running. From a new terminal on your laptop:

```bash
ssh -N -L 8000:<compute-node-hostname>:8000 <uw-netid>@klone.hyak.uw.edu
```

Open:

```text
http://127.0.0.1:8000
```

Replace `<compute-node-hostname>` with the value printed by `hostname -f` inside the allocation.

## Technical Details

- Backend: small FastAPI app in `server.py`.
- Frontend: static HTML/CSS/JS served by the backend.
- Parquet: read with PyArrow using row-group chunks for indexing and lazy row access where possible.
- Image resolution: exact relative path lookup first, recursive suffix lookup second, basename lookup third.
- Mask rendering: the server decodes COCO-style RLE masks and serves transparent PNG overlays.
- File safety: the server only serves images found under the configured `--image-root`.
- Runtime: CPU only; no GPU, CUDA, model weights, or training dependencies are required.

## Useful Commands

Save decisions from the UI with **Save JSON** for a local checkpoint.

Download just the edit log with **Download JSON**. It saves first, then downloads `decisions.json`.

Export from the UI with **Export + Download Bundle**. This saves `edits/decisions.json`, writes `exports/updated_masks.parquet`, and downloads `exports/review_outputs.zip` containing both files.

Run with a different port:

```bash
python server.py --parquet data/masks.parquet --image-root data/images --port 8010
```

Run against an unpacked folder whose images are not nested exactly like the parquet:

```bash
python server.py --parquet data/masks.parquet --image-root /path/to/unpacked/images
```

Run a read-only diff:

```bash
python server.py --original-parquet data/masks.parquet --exported-parquet exports/updated_masks.parquet --image-root data/images
```

## Git Notes

Commit only source, docs, and configuration files. Do not commit:

- `masks.parquet`
- `data/`
- `.venv/`
- `edits/*.json`
- `exports/*.parquet`
