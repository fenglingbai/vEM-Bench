# Data access

The [Hugging Face dataset](https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench) provides **62 prepared assets: 26 AxonEM, 9 WTAD, and 27 MitoEM v2 assets**. The code distribution pins their immutable dataset commit in `data/hosting.json` and verifies the SHA-256 of every downloaded archive.

## Download a task's data

```bash
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001 --list
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001
python scripts/prepare_data.py --task axonem_human_axon_instance_segmentation_001 \
  --workspace /path/to/new-human-workspace --copy
```

The first command lists inputs and available local references. The second downloads and installs them under `data/assets/`; the third creates a workspace containing only permitted task inputs. Choose a new workspace directory. Existing data assets are not overwritten.

## Coverage

Hosted downloads currently cover the published AxonEM, WTAD, and MitoEM v2 subsets. Other datasets use prepared-data import as described in [Data preparation](../data/README.md). Use `--list` to inspect availability before running a task. The downloader rejects a selected task if any required asset is unavailable.

## Reproducibility

The hosting manifest records the repository, fixed commit, archive path, and complete-file hash for each available asset. A metadata hash describes array layout; an archive SHA-256 verifies file content. Consult `data/sources.json` for source terms and attribution.

For fold-based tasks, use the task workspace tool with `--fold` or the isolated fold runner to expose only the inputs allowed in that evaluation run.
