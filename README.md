# vEM-ScienceBench

vEM-ScienceBench evaluates agents performing scientific analysis of volume electron microscopy data: segmentation, instance reconstruction, quantitative measurements, scientific interpretation and input validation.

Version **1.0.0** is the first public edition. The benchmark comprises **235 tasks** across ten capability axes. The public distribution contains **30 fully open tasks** and **70 task-open tasks**. The remaining task definitions are maintained by the benchmark administrator.

This distribution contains **100 task definitions**. Local scoring is available for the 30 fully open tasks. The other 70 tasks use administrator-held reference answers; their input contracts can be validated locally. Image and label arrays are managed separately through the data manifests.

## Install

Clone the repository, then use Python 3.10 or 3.11 in a fresh environment:

```bash
git clone https://github.com/fenglingbai/vEM-Bench.git
cd vEM-Bench
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python examples/run_example.py --output-dir /tmp/vem-example-run
```

The example generates synthetic data; it is not a benchmark performance result. Choose a new output directory for each run.

## Prepare data

All **274 prepared public data assets** are available on [Hugging Face](https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench). No upstream dataset download is required for the public tasks.

```bash
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001
```

See [Data preparation](data/README.md), [Upstream conversion](docs/upstream_data.md), and [Data licenses](DATA_LICENSES.md). Obtain the required datasets under their upstream terms, then supply the prepared arrays in `data/asset_manifest.json`:

```bash
python scripts/prepare_data.py --source-root /path/to/prepared-datasets
python scripts/prepare_data.py --check
```

The preparation tool validates array shapes and data types, installs the supplied assets, and reports missing inputs.

See [Data hosting](docs/hosting.md) for asset availability and the version-pinned download interface.

## Use a task

```bash
python scripts/prepare_data.py --task axonem_human_axon_instance_segmentation_001 \
  --workspace /tmp/vem-human-input --copy
python evaluation/validation/validate_submission.py \
  --task-card tasks/axonem_human_axon_instance_segmentation_001/task.yaml \
  --submission /path/to/run/submission.json --submission-root /path/to/run --check-values full
python evaluation/evaluate.py --submission /path/to/run/submission.json \
  --submission-root /path/to/run --output-dir /path/to/new-score-directory
```

Expose only the task input workspace to the participant. Keep reference arrays and the scoring installation outside that workspace. Open reference answers enable reproducibility; they do not remove the label-access restrictions in each task.

The task catalog is in `release_manifest.json`. See [Submission and scoring](docs/submissions.md), [Measurement conventions](docs/measurements.md) and [Package layout](docs/layout.md).

## Licenses and citation

Project code is licensed under MIT (`LICENSE`). Project-authored task cards and documentation are licensed under CC BY 4.0 (`LICENSE-TASKS`). Third-party data and derived reference assets retain their upstream terms; see `DATA_LICENSES.md`. Citation metadata are provided in `CITATION.cff`.
