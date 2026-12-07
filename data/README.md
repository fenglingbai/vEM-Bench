# Data preparation

The archive contains manifests, not image/label arrays. `sources.json` records known upstream provenance and the status of data redistribution terms. `asset_manifest.json` lists each required array or file, its portable asset ID, shape and dtype, and its location in a prepared data tree.

## Supported import routes

1. **Prepared dataset tree:** use `--source-root PATH`. Each `prepared_source_locator` is resolved relative to this path. Standard datasets use `<dataset>/<store>/<volume>/0`-style paths. Derived inputs use `derived/<asset_id>`.
2. **Explicit asset mapping:** use `--asset-map mapping.json`, where the JSON object maps asset IDs to local prepared arrays/files. This is useful when upstream layouts differ. Keep local absolute-path mappings out of published archives.
3. **Deterministic constant assets:** the preparation tool creates the explicitly declared zero-valued axon reference from its shape/dtype specification when needed. It does not alter the source image or original annotation.

The default import creates links; `--copy` makes independent copies. Existing assets are verified and not overwritten. Arrays are checked for shape and dtype. Non-array files have content checksums. An array metadata digest is not a content checksum; this release does not claim a full chunk-content checksum for external datasets.

Data-dependent tasks require the prepared assets specified in the manifest. Obtain source data under the provider terms and match the declared shapes, data types, and coordinate conventions before importing. This repository provides prepared-data import; universal raw-source conversion is not included.

## Task input workspaces

```bash
python scripts/prepare_data.py --task TASK_ID --workspace /path/to/new-input-workspace --copy
```

For a fold-based task, specify `--fold train_sample3_vol0` (or another declared fold). Linux users with bubblewrap installed can run `python scripts/run_fold.py --fold train_sample3_vol0 --program participant.py --python-environment /path/to/venv --output-dir /path/to/new-fold-run` to mount only that fold in an offline namespace. The standalone program reads `/work/task.yaml` and writes `/output`. This runner does not mount previous fold artifacts or provide a GPU device. Each workspace contains only the input mappings declared by that task/fold, its task card and measurement protocol. Never expose the complete asset directory or the administrator distribution to a participant. Symlinks alone are not an access-control boundary: use isolated runtime mounts or independent copied inputs.

## Coordinates and physical units

Task cards provide the authoritative ZYX axis order and physical calibration. Array names are identifiers, not sufficient proof of spatial independence. Dataset metadata from another version must not silently override the task calibration. All inputs must match the declared spatial shape; scoring does not crop or pad an invalid submission.

## Rights

Do not mirror third-party arrays until their applicable data terms have been confirmed. Code and task-document licenses do not relicense images, annotations, derived labels or model weights. Consult the source manifest for the applicable terms and their documented scope.

## Hosted asset downloads

See [Data hosting](../docs/hosting.md) for task-selective downloads from a pinned Hugging Face revision. Run `python scripts/download_data.py --list` to inspect availability. The published AxonEM, WTAD, and MitoEM v2 subsets are available from Hugging Face; other entries use prepared-data import.
