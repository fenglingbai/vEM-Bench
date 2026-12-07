# Package layout

- `tasks/<task_id>/`: English task card, input manifest and versioned measurement protocol.
- `data/`: upstream-source and asset manifests; external arrays are installed under `data/assets/`.
- `evaluation/configs/`: the task configurations that this distribution may score locally.
- `evaluation/ground_truth/`: reference-cache fields consumed by those configurations, extracted separately per task.
- `evaluation/metrics/`: mathematical scoring implementations.
- `evaluation/validation/`: public submission validation.
- `scripts/`: data import and task-workspace preparation.
- `examples/`: self-contained synthetic examples.
- `checksums.sha256`: hashes of distributed files, excluding this checksum file itself and external runtime assets.

