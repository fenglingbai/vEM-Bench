# Measurement conventions

The task card is the authority for scope, classes, physical units and required outputs. The bundled `protocols/scientific_morphometry.py` and its dependency versions specify reproducible measurements. The implementation hash in each task contract identifies the exact code.

Instance tasks count distinct positive instance IDs unless their protocol explicitly defines connected components. Semantic proportions use the stated class voxel count and declared full-volume denominator. Component tasks specify class IDs and connectivity. Lists, ranking direction, ties, boundary truncation, empty predictions and negative reference volumes follow their individual contracts.

For presynaptic point matching, the protocol uses region centroids, physical ZYX coordinates, one-to-one assignment and an 80 nm threshold. Only original reference centers inside half-open image bounds enter the point count and matching scope; density uses the full image volume. Fold-specific training inputs must be isolated from the held-out reference and other fold outputs.

Calibration is task-specific and expressed in nanometers per voxel along ZYX. Publication of a reference answer does not change the original model-development split.
