"""Anisotropy-aware morphometry used by private scientific-analysis scorers.

The definitions in this module are deliberately explicit and deterministic.
They are not intended to replace domain-specific tracing software; they provide
a reproducible bridge between a label volume and benchmark-level scientific
measurements.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable
import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

def _slice(source: Any, z: int) -> np.ndarray:
    return np.asarray(source[z])

def _summary(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {'n': 0, 'mean': 0.0, 'median': 0.0, 'p05': 0.0, 'p95': 0.0}
    return {'n': int(array.size), 'mean': float(np.mean(array)), 'median': float(np.median(array)), 'p05': float(np.percentile(array, 5)), 'p95': float(np.percentile(array, 95))}

def connected_components(binary: np.ndarray) -> np.ndarray:
    """Return 26-connected component IDs for a semantic foreground mask."""
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    (labeled, _) = ndimage.label(np.asarray(binary, dtype=bool), structure=structure)
    return labeled.astype(np.uint32, copy=False)

def _add_by_label(output: np.ndarray, values: np.ndarray, label_ids: np.ndarray, weights: float | np.ndarray) -> None:
    values = np.asarray(values)
    keep = values > 0
    if not np.any(keep):
        return
    dense = np.searchsorted(label_ids, values[keep])
    if np.isscalar(weights):
        output += np.bincount(dense, weights=np.full(dense.shape, float(weights)), minlength=label_ids.size)
    else:
        output += np.bincount(dense, weights=np.asarray(weights)[keep], minlength=label_ids.size)

def _skeleton_length(skeleton: np.ndarray, spacing_um: np.ndarray) -> float:
    """Measure a 26-neighbour skeleton graph using physical edge lengths."""
    length = 0.0
    shifts = [(dz, dy, dx) for dz in (0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dz > 0 or (dz == 0 and dy > 0) or (dz == 0 and dy == 0 and (dx > 0))]
    for (dz, dy, dx) in shifts:
        first = []
        second = []
        for (shift, size) in zip((dz, dy, dx), skeleton.shape):
            if shift > 0:
                first.append(slice(0, size - shift))
                second.append(slice(shift, size))
            elif shift < 0:
                first.append(slice(-shift, size))
                second.append(slice(0, size + shift))
            else:
                first.append(slice(None))
                second.append(slice(None))
        edges = int(np.logical_and(skeleton[tuple(first)], skeleton[tuple(second)]).sum())
        edge_length = float(np.linalg.norm(spacing_um * np.asarray((dz, dy, dx))))
        length += edges * edge_length
    return length

def measure_instances(source: Any, voxel_size_nm_zyx: Iterable[float], *, include_skeleton: bool=False, valid_mask: Any | None=None, progress_label: str | None=None) -> dict[str, Any]:
    """Measure labeled 3-D instances without assuming contiguous instance IDs.

    Surface area is the sum of exposed anisotropic voxel faces. Equivalent
    ellipsoid axes are ``2*sqrt(5*lambda)`` from physical-coordinate covariance.
    Skeleton radius is the physical EDT value at skeleton voxels.
    """
    shape = tuple((int(v) for v in source.shape))
    if len(shape) != 3:
        raise ValueError('morphometry requires a 3-D label array')
    spacing_um = np.asarray(list(voxel_size_nm_zyx), dtype=np.float64) / 1000.0
    if spacing_um.shape != (3,) or np.any(spacing_um <= 0):
        raise ValueError('voxel_size_nm_zyx must contain three positive values')
    unique: set[int] = set()
    for z in range(shape[0]):
        plane = _slice(source, z)
        if valid_mask is not None:
            plane = np.where(_slice(valid_mask, z) > 0, plane, 0)
        unique.update((int(v) for v in np.unique(plane) if v > 0))
    label_ids = np.asarray(sorted(unique), dtype=np.int64)
    n = int(label_ids.size)
    if n == 0:
        return {'voxel_size_nm_zyx': list(map(float, spacing_um * 1000.0)), 'shape_zyx': list(shape), 'summary': {'instance_count': 0, 'complete_instance_count': 0, 'foreground_fraction': 0.0, 'total_foreground_volume_um3': 0.0}, 'instances': [], 'distributions': {name: [] for name in ('volume_um3', 'surface_area_um2', 'major_axis_um', 'intermediate_axis_um', 'minor_axis_um', 'centroid_nearest_neighbor_um', 'instance_id', 'boundary_truncated', 'skeleton_length_um', 'skeleton_radius_mean_um', 'skeleton_radius_variance_um2')}, 'complete_distributions': {name: [] for name in ('volume_um3', 'surface_area_um2', 'major_axis_um', 'intermediate_axis_um', 'minor_axis_um', 'centroid_nearest_neighbor_um', 'skeleton_length_um', 'skeleton_radius_mean_um', 'skeleton_radius_variance_um2')}}
    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros((n, 3), dtype=np.float64)
    second = np.zeros((n, 6), dtype=np.float64)
    surface = np.zeros(n, dtype=np.float64)
    minimum = np.full((n, 3), np.iinfo(np.int32).max, dtype=np.int32)
    maximum = np.full((n, 3), -1, dtype=np.int32)
    boundary = np.zeros(n, dtype=bool)
    previous: np.ndarray | None = None
    previous_valid: np.ndarray | None = None
    face_area = np.asarray([spacing_um[1] * spacing_um[2], spacing_um[0] * spacing_um[2], spacing_um[0] * spacing_um[1]], dtype=np.float64)
    for z in range(shape[0]):
        raw_plane = _slice(source, z)
        valid = np.ones(raw_plane.shape, dtype=bool) if valid_mask is None else _slice(valid_mask, z) > 0
        plane = np.where(valid, raw_plane, 0)
        nz = np.nonzero(plane)
        if nz[0].size:
            values = plane[nz].astype(np.int64, copy=False)
            dense = np.searchsorted(label_ids, values)
            count = np.bincount(dense, minlength=n)
            counts += count
            coordinates = (np.full(values.shape, z * spacing_um[0], dtype=np.float64), nz[0].astype(np.float64) * spacing_um[1], nz[1].astype(np.float64) * spacing_um[2])
            for axis in range(3):
                sums[:, axis] += np.bincount(dense, weights=coordinates[axis], minlength=n)
            products = (coordinates[0] ** 2, coordinates[1] ** 2, coordinates[2] ** 2, coordinates[0] * coordinates[1], coordinates[0] * coordinates[2], coordinates[1] * coordinates[2])
            for (index, product) in enumerate(products):
                second[:, index] += np.bincount(dense, weights=product, minlength=n)
            np.minimum.at(minimum[:, 0], dense, z)
            np.maximum.at(maximum[:, 0], dense, z)
            np.minimum.at(minimum[:, 1], dense, nz[0])
            np.maximum.at(maximum[:, 1], dense, nz[0])
            np.minimum.at(minimum[:, 2], dense, nz[1])
            np.maximum.at(maximum[:, 2], dense, nz[1])
        for (left, right, area) in ((plane[:, :-1], plane[:, 1:], face_area[2]), (plane[:-1, :], plane[1:, :], face_area[1])):
            changed = left != right
            _add_by_label(surface, left[changed], label_ids, area)
            _add_by_label(surface, right[changed], label_ids, area)
        if previous is not None:
            changed = previous != plane
            _add_by_label(surface, previous[changed], label_ids, face_area[0])
            _add_by_label(surface, plane[changed], label_ids, face_area[0])
        _add_by_label(surface, plane[:, 0], label_ids, face_area[2])
        _add_by_label(surface, plane[:, -1], label_ids, face_area[2])
        _add_by_label(surface, plane[0, :], label_ids, face_area[1])
        _add_by_label(surface, plane[-1, :], label_ids, face_area[1])
        if z == 0:
            _add_by_label(surface, plane, label_ids, face_area[0])
        if z == shape[0] - 1:
            _add_by_label(surface, plane, label_ids, face_area[0])
        if valid_mask is not None:
            invalid_neighbour = ndimage.binary_dilation(~valid, structure=np.ones((3, 3), dtype=bool))
            touched = plane[np.logical_and(plane > 0, invalid_neighbour)]
            if touched.size:
                boundary[np.searchsorted(label_ids, np.unique(touched))] = True
            if previous is not None and previous_valid is not None:
                touched_z = np.concatenate((previous[np.logical_and(previous > 0, ~valid)], plane[np.logical_and(plane > 0, ~previous_valid)]))
                if touched_z.size:
                    boundary[np.searchsorted(label_ids, np.unique(touched_z))] = True
        previous = plane
        previous_valid = valid
    boundary |= np.any(minimum == 0, axis=1)
    boundary |= minimum[:, 0] == 0
    boundary |= maximum[:, 0] == shape[0] - 1
    boundary |= maximum[:, 1] == shape[1] - 1
    boundary |= maximum[:, 2] == shape[2] - 1
    volume_um3 = counts.astype(np.float64) * float(np.prod(spacing_um))
    centroids_um = sums / counts[:, None]
    if n > 1:
        nearest_neighbor_um = cKDTree(centroids_um).query(centroids_um, k=2)[0][:, 1]
    else:
        nearest_neighbor_um = np.zeros(n, dtype=np.float64)
    major = np.zeros(n, dtype=np.float64)
    intermediate = np.zeros(n, dtype=np.float64)
    minor = np.zeros(n, dtype=np.float64)
    for index in range(n):
        mean = sums[index] / counts[index]
        covariance = np.asarray([[second[index, 0] / counts[index] - mean[0] ** 2, second[index, 3] / counts[index] - mean[0] * mean[1], second[index, 4] / counts[index] - mean[0] * mean[2]], [second[index, 3] / counts[index] - mean[0] * mean[1], second[index, 1] / counts[index] - mean[1] ** 2, second[index, 5] / counts[index] - mean[1] * mean[2]], [second[index, 4] / counts[index] - mean[0] * mean[2], second[index, 5] / counts[index] - mean[1] * mean[2], second[index, 2] / counts[index] - mean[2] ** 2]])
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)[::-1]
        axes = 2.0 * np.sqrt(5.0 * eigenvalues)
        (major[index], intermediate[index], minor[index]) = axes
    skeleton_length = np.full(n, np.nan, dtype=np.float64)
    skeleton_radius_mean = np.full(n, np.nan, dtype=np.float64)
    skeleton_radius_variance = np.full(n, np.nan, dtype=np.float64)
    if include_skeleton:
        for (index, label_id) in enumerate(label_ids):
            lo = minimum[index]
            hi = maximum[index] + 1
            crop = np.asarray(source[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) == label_id
            if valid_mask is not None:
                crop &= np.asarray(valid_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) > 0
            skel = skeletonize(crop)
            skeleton_length[index] = _skeleton_length(skel, spacing_um)
            radii = ndimage.distance_transform_edt(crop, sampling=spacing_um)[skel]
            skeleton_radius_mean[index] = float(np.mean(radii)) if radii.size else 0.0
            skeleton_radius_variance[index] = float(np.var(radii)) if radii.size else 0.0
            if progress_label and (index + 1) % 100 == 0:
                print(f'{progress_label}: skeleton {index + 1}/{n}', flush=True)
    fields: dict[str, np.ndarray] = {'volume_um3': volume_um3, 'surface_area_um2': surface, 'major_axis_um': major, 'intermediate_axis_um': intermediate, 'minor_axis_um': minor, 'centroid_nearest_neighbor_um': nearest_neighbor_um}
    if include_skeleton:
        fields.update({'skeleton_length_um': skeleton_length, 'skeleton_radius_mean_um': skeleton_radius_mean, 'skeleton_radius_variance_um2': skeleton_radius_variance})
    instances = []
    for (index, label_id) in enumerate(label_ids):
        record: dict[str, Any] = {'instance_id': int(label_id), 'boundary_truncated': bool(boundary[index]), 'voxel_count': int(counts[index])}
        record.update({name: float(values[index]) for (name, values) in fields.items()})
        instances.append(record)
    distributions = {name: [float(v) for v in values] for (name, values) in fields.items()}
    distributions['instance_id'] = [int(v) for v in label_ids]
    distributions['boundary_truncated'] = [bool(v) for v in boundary]
    complete = ~boundary
    complete_distributions = {name: [float(v) for v in values[complete]] for (name, values) in fields.items()}
    summary: dict[str, Any] = {'instance_count': n, 'complete_instance_count': int(complete.sum()), 'foreground_fraction': float(counts.sum() / np.prod(shape)), 'total_foreground_volume_um3': float(volume_um3.sum())}
    for (name, values) in fields.items():
        summary[name] = _summary(values)
        summary[f'complete_{name}'] = _summary(values[complete])
    return {'voxel_size_nm_zyx': [float(v) for v in spacing_um * 1000.0], 'shape_zyx': list(shape), 'metric_definitions': {'surface_area_um2': 'sum of exposed anisotropic voxel-face areas', 'axis_lengths_um': 'equivalent ellipsoid full axes: 2*sqrt(5*physical_coordinate_covariance_eigenvalue)', 'skeleton_length_um': '26-neighbour Lee skeleton graph length in physical coordinates', 'skeleton_radius': 'anisotropic Euclidean distance-to-background sampled at skeleton voxels'}, 'summary': summary, 'instances': instances, 'distributions': distributions, 'complete_distributions': complete_distributions}

def compare_groups(first: dict[str, Any], second: dict[str, Any], field: str) -> dict[str, Any]:
    """Return distribution-level descriptive comparison for two morphometry groups."""
    a = np.asarray(first['distributions'][field], dtype=np.float64)
    b = np.asarray(second['distributions'][field], dtype=np.float64)
    ks = stats.ks_2samp(a, b, alternative='two-sided', method='auto')
    mw = stats.mannwhitneyu(a, b, alternative='two-sided', method='auto')
    median_a = float(np.median(a))
    median_b = float(np.median(b))
    return {'field': field, 'n_first': int(a.size), 'n_second': int(b.size), 'median_first': median_a, 'median_second': median_b, 'median_ratio_first_over_second': float(median_a / median_b) if median_b else None, 'median_percent_difference_first_vs_second': float((median_a - median_b) / median_b * 100.0) if median_b else None, 'ks_statistic': float(ks.statistic), 'ks_pvalue': float(ks.pvalue), 'mannwhitney_u': float(mw.statistic), 'mannwhitney_pvalue': float(mw.pvalue), 'instance_level_significant_alpha_0_05': bool(ks.pvalue < 0.05 and mw.pvalue < 0.05), 'biological_inference_verdict': 'descriptive_only_non_independent_instances'}

def welch_ttest(first: Iterable[float], second: Iterable[float]) -> dict[str, float | int | bool]:
    """Welch two-sample t-test (no equal-variance assumption) for two value sets."""
    a = np.asarray(list(first), dtype=np.float64)
    b = np.asarray(list(second), dtype=np.float64)
    result = stats.ttest_ind(a, b, equal_var=False)
    return {'n_first': int(a.size), 'n_second': int(b.size), 'mean_first': float(np.mean(a)), 'mean_second': float(np.mean(b)), 'ttest_statistic': float(result.statistic), 'ttest_pvalue': float(result.pvalue), 'significant_alpha_0_05': bool(result.pvalue < 0.05)}

def instance_density_per_um3(measurement: dict[str, Any]) -> float:
    """Instance count divided by the physical volume of the measured block (um^3)."""
    shape = np.asarray(measurement['shape_zyx'], dtype=np.float64)
    voxel_nm = np.asarray(measurement['voxel_size_nm_zyx'], dtype=np.float64)
    block_volume_um3 = float(np.prod(shape) * np.prod(voxel_nm / 1000.0))
    return float(measurement['summary']['instance_count']) / block_volume_um3
