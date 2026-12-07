<p align="center">
  <img src="docs/assets/hero.png" alt="vEM-Bench: From voxels to conclusions. An end-to-end agent benchmark for cellular ultrastructure." width="100%">
</p>

<p align="center">
  <a href="https://github.com/fenglingbai/vEM-Bench/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-6257c9?style=flat-square" alt="Release v1.0.0"></a>
  <a href="https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench"><img src="https://img.shields.io/badge/Hugging_Face-274_data_assets-f0bc49?style=flat-square" alt="274 prepared data assets on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-319c88?style=flat-square" alt="Code license: MIT"></a>
  <a href="LICENSE-TASKS"><img src="https://img.shields.io/badge/Task_cards-CC_BY_4.0-438bd1?style=flat-square" alt="Task cards and documentation: CC BY 4.0"></a>
</p>

<p align="center">
  <a href="#why-look-beyond-reconstruction"><b>Overview</b></a> ·
  <a href="#the-benchmark"><b>Benchmark</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench/tree/v1.0.0"><b>Data</b></a> ·
  <a href="https://github.com/fenglingbai/vEM-Bench/releases/tag/v1.0.0"><b>Download release</b></a> ·
  <a href="#citation-and-credits"><b>Citation</b></a>
</p>

**How well can AI agents connect three-dimensional reconstruction, quantitative measurements, and analytical conclusions?**

**vEM-Bench** evaluates this long workflow in volume electron microscopy (vEM). Given a research query, volumetric images, metadata, and permitted support annotations, an agent must organize the processing steps and return verifiable outputs. The benchmark measures performance across the workflow and examines how reconstruction quality relates to downstream measurements and conclusions.

The complete benchmark comprises **235 tasks from 16 data sources**, spanning **five structural categories** and **ten capability axes**.

| Public task cards | Locally scorable tasks | Prepared data assets |
| :---: | :---: | :---: |
| **100** | **30** | **274** |

## Why look beyond reconstruction?

Segmentation and instance-reconstruction metrics describe important aspects of a prediction. Downstream tasks also depend on object counts, physical measurements, distributions, and the evidence supporting a conclusion. Similar segmentation scores can accompany different measurement errors.

<a href="docs/assets/reconstruction-and-measurements.png"><img src="docs/assets/reconstruction-and-measurements.png" alt="Paper example: three mitochondrial predictions with similar Dice scores yield different counts, volume distributions, and volume–skeleton-length correlations." width="100%"></a>

*An example from the paper: Dice scores of 0.951–0.955 accompany volume–skeleton-length correlations of 0.339–0.900. The example motivates joint evaluation of structures, measurements, and conclusions; it does not imply that all reconstruction metrics are identical. Click any figure to inspect it at full resolution.*

## The benchmark

Each task defines a query, permitted inputs, constraints, required outputs, and reference-based scoring. End-to-end tasks and component diagnostics examine different parts of the workflow.

<a href="docs/assets/benchmark-overview.png"><img src="docs/assets/benchmark-overview.png" alt="Benchmark overview: volumetric inputs and task requirements, agent reconstruction and measurement workflows, and the three scientific evaluation levels plus operational reliability." width="100%"></a>

| Evaluation level | Capability axes | What is assessed |
| --- | --- | --- |
| **I · Structural reconstruction** | Segmentation · Reconstruction | Foreground recovery and instance structure |
| **II · Measurement fidelity** | Scalar statistics · Distribution | Counts, physical measurements, and instance-level distributions |
| **III · Evidence judgment** | Reasoning · Boundary · Vetting | Supported conclusions, interpretation limits, and input assessment |
| **Operational reliability** | Format · Integrity · Efficiency | Valid submissions, compliance with task constraints, and runtime |

The resulting profile supports both comparison and diagnosis. Measurements and conclusions are evaluated alongside their required upstream outputs, while runtime and submission validity are reported separately.

### Diverse data, shared task contracts

The full benchmark covers **neurons, mitochondria, synapses, vesicle clusters, and nuclei**, across four imaging modalities and seven species. Task cards specify axis order, physical calibration, annotation type, and permitted inputs.

<p align="center">
  <a href="docs/assets/data-diversity.png"><img src="docs/assets/data-diversity.png" alt="Data diversity: spatial sampling conditions and electron microscopy examples from the benchmark's 16 data sources, grouped by modality and target structure." width="780"></a>
</p>

*Data coverage in the full benchmark. The public task catalog and asset manifests specify the released subset.*

### What is available?

This distribution contains **100 task definitions**. Local scoring is available for the 30 fully open tasks. The other 70 tasks use administrator-held reference answers; their input contracts can be validated locally. Image and label arrays are managed separately through the data manifests.

| Task tier | Tasks | Availability |
| --- | ---: | --- |
| Fully open | **30** | Task cards, permitted inputs, reference assets, and local scoring |
| Task-open | **70** | Task cards and permitted inputs; reference answers held by the administrator |
| Administrator-held | **135** | Task definitions and evaluation materials retained by the administrator |

All **274 assets** required by the public distribution are available as prepared downloads on [Hugging Face](https://huggingface.co/datasets/JinyueGuo1998/vEM-Bench). The download tool pins an immutable dataset revision and verifies archive SHA-256 hashes. No upstream download or conversion is required.

Hosted evaluation submissions are not currently accepted. The 70 task-open contracts can be validated locally; local scoring is provided for the 30 fully open tasks.

## Quick start

### 1 · Install and try the example

Use Python **3.10 or 3.11** in a fresh environment.

```bash
git clone https://github.com/fenglingbai/vEM-Bench.git
cd vEM-Bench
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python examples/run_example.py --output-dir /tmp/vem-example-run
```

The example uses synthetic data to demonstrate the submission workflow. Choose a new output directory for each run.

### 2 · Download a task and prepare its inputs

```bash
python scripts/download_data.py --task axonem_human_axon_instance_segmentation_001

python scripts/prepare_data.py \
  --task axonem_human_axon_instance_segmentation_001 \
  --workspace /tmp/vem-human-input --copy
```

Give the participant the task-specific workspace. Keep scoring references outside that workspace; a label's public availability does not make it a permitted input to every task. Fold-based tasks use `--fold` to select the appropriate input package.

<details>
<summary><b>3 · Validate and score a submission</b></summary>

For a fully open task, validate the submitted outputs and run the local evaluator:

```bash
python evaluation/validation/validate_submission.py \
  --task-card tasks/axonem_human_axon_instance_segmentation_001/task.yaml \
  --submission /path/to/run/submission.json \
  --submission-root /path/to/run --check-values full

python evaluation/evaluate.py \
  --submission /path/to/run/submission.json \
  --submission-root /path/to/run \
  --output-dir /path/to/new-score-directory
```

See [Submission and scoring](docs/submissions.md) for output schemas and scoring behavior.

</details>

## Documentation

| Start here | Reference |
| --- | --- |
| [Data access](docs/hosting.md) | Download prepared assets and inspect availability |
| [Data preparation](data/README.md) | Create workspaces or import existing prepared arrays |
| [Submission and scoring](docs/submissions.md) | Submit outputs, validate contracts, and evaluate fully open tasks |
| [Measurement conventions](docs/measurements.md) | Understand physical units and measurement protocols |
| [Task catalog](release_manifest.json) | Browse the 100 public task definitions |
| [Package layout](docs/layout.md) | Navigate code, task cards, and data manifests |
| [Release v1.0.0](https://github.com/fenglingbai/vEM-Bench/releases/tag/v1.0.0) | Download the versioned code archive and checksum |

## Citation and credits

**vEM-Bench: An End-to-End Agent Benchmark for Cellular Ultrastructure Analysis from Voxels to Conclusions**

Use the repository's **Cite this repository** action or [CITATION.cff](CITATION.cff) for release citation metadata. Please also cite the original datasets used in your work; source publications and notices are listed in [data/sources.json](data/sources.json) and [data/attribution](data/attribution).

The overview figures above are adapted for web display from the accompanying vEM-Bench manuscript.

Project code is licensed under [MIT](LICENSE). Project-authored task cards and documentation use [CC BY 4.0](LICENSE-TASKS). Third-party images, annotations, and derived assets retain their source-specific terms; see [Data licenses](DATA_LICENSES.md).
