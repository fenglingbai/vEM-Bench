# Data access

All **274 prepared assets** required by the 100 public tasks are hosted on [Hugging Face](https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench). The code pins an immutable dataset revision in `data/hosting.json` and verifies every downloaded archive by SHA-256.

```bash
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001 --list
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001
python scripts/prepare_data.py --task axonem_human_axon_instance_segmentation_001 --workspace /path/to/new-workspace --copy
```

Use `--asset ASSET_ID` to select individual downloads. Existing assets are not overwritten. For fold-based tasks, create the appropriate workspace with `--fold` to expose only permitted inputs. Source conversion recipes are optional reproducibility tools; obtaining upstream archives is not a prerequisite for using the public tasks.

See the source manifests and attribution notices for data terms, publications, and preparation details. The task cards define physical calibration and permitted label access.
