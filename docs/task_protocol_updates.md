# Task protocols in v1.0.1

## SyConn vesicle-cloud components

`syconn_vesicle_cloud_density_comparison_001` uses volumes 1–3 for training, volume 4 for model selection, and volumes 5 and 6 as separate prediction targets. Submit `predictions` with exactly the keys `"5"` and `"6"`. Both arrays have ZYX shape `[50, 200, 200]`, spacing `[20, 9, 9]` nm, and labels 0=background, 1=mitochondria, 2=vesicle cloud, 3=synaptic junction.

Segmentation scores cover classes 1–3 and are averaged equally over the two volumes. Submit `answer.component_statistics[volume]["2"]` for class-2 26-connected components. Required statistics are `count`, `density_per_um3`, `total_volume_um3`, `mean_volume_um3`, `min_volume_um3`, and `max_volume_um3`. Reports are checked against the corresponding prediction. These component reports are consistency checks, not an additional ground-truth morphometry score.

## WaspSyn point counts and densities

The following tasks retain binary region segmentation and additionally evaluate point counts and physical densities:

- `waspsyn_synapse_point_density_analysis_001`: train on vol0–1, validate on vol2, predict vol3 and vol4 separately.
- `waspsyn_synapse_point_reconstruction_001`: train on vol0–2, validate on vol3, predict vol4.
- `waspsyn_synapse_point_semi_supervised_001`: the same labeled split, with test_sample3_vol0–2 available as additional unlabeled training images.

All volume keys use the full `train_sample3_volN` name. The two-target task uses `predictions`; single-target tasks retain `prediction_path`. Every task requires `answer.point_counts` and `answer.density_per_um3`, each an object keyed by its target volume names.

A predicted point corresponds to one 26-connected foreground component; its position is the component centroid. Count all such components, including boundary components. Empty predictions have zero count and density. Original presynaptic coordinates are the count references: subtract the volume's global ZYX offset, then retain only points with `0 <= coordinate < shape` on every axis. Negative coordinates and coordinates at or beyond the upper image boundary are excluded. Do not count connected components in the reference mask as a substitute for original point annotations.

Density is the point count divided by the full image volume in cubic micrometers. Both target volumes have shape `[416, 416, 416]` and spacing `[8, 8, 8]` nm. Their physical volume is 36.859543552 cubic micrometers.

| Target | Original point rows | In-bounds reference count | Excluded rows | Reference density (points/um³) |
| --- | ---: | ---: | ---: | ---: |
| train_sample3_vol3 | 47 | 45 | 2 | 1.2208507122861072 |
| train_sample3_vol4 | 261 | 254 | 7 | 6.891024020459361 |

The evaluator reports count and density errors per target. Because count and density have identical relative errors at fixed image volume, only one count-derived score per volume contributes to the scalar-statistics axis: `1 / (1 + relative_error)`, averaged equally across targets. For zero reference count, the score is 1 for zero prediction and 0 otherwise. Count and density do not receive duplicate aggregate weight.

Reported counts must exactly match prediction-derived counts; reported densities use relative tolerance 1e-6 and absolute tolerance 1e-9. An inconsistent report fails its consistency check while retaining segmentation quality and independently computed count fidelity. These three tasks do not add point-location matching or confidence evaluation. Derived masks are not complete synapse volumes.

## Version compatibility

The WaspSyn task contracts have revision 1.0.1; the SyConn contract has revision 1.0.2 with explicit bundle metadata. Other task revisions and the pinned data revision are unchanged. Use the v1.0.2 release evaluator and task contracts together; v1.0.0 remains available as an immutable prior release. Reference labels and original point arrays are already included in the prepared dataset.
