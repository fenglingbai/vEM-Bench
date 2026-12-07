# Data access

The supported data preparation route is to import prepared datasets with `scripts/prepare_data.py`. See [Data preparation](../data/README.md) for the expected layout and task workspace commands. Source terms and attribution are recorded in `data/sources.json`.

## Asset availability

```bash
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001 --list
```

This command lists the required inputs and any distributed local references without downloading data. Hosted downloads are not currently enabled. Use prepared-data import for data-dependent runs.

## Versioned downloads

The download interface uses `data/hosting.json` to identify a Hugging Face dataset repository, an immutable commit, and the SHA-256 of each complete asset archive. When a hosted asset is available, `scripts/download_data.py --task TASK_ID` verifies its archive before installing it under `data/assets/`. Existing assets are not overwritten.

A metadata hash describes array layout; an archive SHA-256 verifies file content. For fold-based tasks, use the task workspace tool with `--fold` or the isolated fold runner to expose only the inputs allowed in that evaluation run.
