# MitoEM v1 image attribution

Source: Donglai Wei and colleagues. *MitoEM Dataset: Large-Scale 3D Mitochondria Instance Segmentation from EM Images*. DOI: https://doi.org/10.1007/978-3-030-59722-1_7.

The public assets here contain human and rat training/validation **images only**. Their source is the official [pytc/EM30](https://huggingface.co/datasets/pytc/EM30) mirror, whose dataset card declares MIT. Both original image archives match the mirror's SHA-256 values at revision `63519706548316c1f00863cbea0ece40358a759a`.

Prepared arrays select slices 0–399 for training and 400–499 for validation. Human images retain the source-aligned upper-left 4096 × 4096 region; rat images retain their 4096 × 4096 plane. This package does not mirror MitoEM v1 instance annotations. Physical calibration and task-specific inputs are defined by the task cards.
