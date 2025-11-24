"""Utility helpers for building normalized graph features."""

import os
from pathlib import Path

import numpy as np

_XYZ_MEAN = None
_XYZ_STD = None
_REFL_MIN = None
_REFL_RANGE = None
_GLOBAL_STATS_AVAILABLE = False


def _load_global_stats():
    """Load dataset-level statistics lazily."""
    global _XYZ_MEAN, _XYZ_STD, _REFL_MIN, _REFL_RANGE, _GLOBAL_STATS_AVAILABLE
    if _XYZ_MEAN is not None:
        return

    default_stats = Path(__file__).resolve().parent.parent / 'stats'
    stats_dir = Path(os.environ.get('POINTGNN_STATS_DIR', str(default_stats)))
    mean_path = stats_dir / 'kitti_xyz_mean.npy'
    std_path = stats_dir / 'kitti_xyz_std.npy'
    refl_min_path = stats_dir / 'kitti_reflect_min.npy'
    refl_max_path = stats_dir / 'kitti_reflect_max.npy'
    try:
        _XYZ_MEAN = np.load(mean_path).astype(np.float32)
        _XYZ_STD = np.maximum(np.load(std_path).astype(np.float32), 1e-6)
        _REFL_MIN = np.load(refl_min_path).astype(np.float32)
        _REFL_RANGE = np.maximum(
            np.load(refl_max_path).astype(np.float32) - _REFL_MIN, 1e-6)
        _GLOBAL_STATS_AVAILABLE = True
    except FileNotFoundError:
        _GLOBAL_STATS_AVAILABLE = False


def _normalize_array(arr, eps=1e-6):
    """Fallback normalization using per-frame statistics."""
    mean = np.mean(arr, axis=0, keepdims=True)
    std = np.std(arr, axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (arr - mean) / std


def _min_max_scale(arr, eps=1e-6):
    """Fallback scaling to [0, 1] using per-frame stats."""
    arr_min = np.min(arr, axis=0, keepdims=True)
    arr_max = np.max(arr, axis=0, keepdims=True)
    denom = arr_max - arr_min
    denom = np.where(denom < eps, 1.0, denom)
    return (arr - arr_min) / denom


def build_graph_features(points_xyz, reflectance):
    """
    Construct per-point features for graph construction.

    Args:
        points_xyz: np.ndarray of shape (N, 3)
        reflectance: np.ndarray of shape (N, 1)

    Returns:
        np.ndarray of shape (N, 4) concatenating normalized xyz with
        scaled reflectance so each channel has comparable magnitude.
    """
    if reflectance is None:
        raise ValueError('Reflectance array is required to build graph features.')

    points_xyz = points_xyz.astype(np.float32)
    reflectance = reflectance.astype(np.float32)
    _load_global_stats()

    if _GLOBAL_STATS_AVAILABLE:
        xyz_norm = (points_xyz - _XYZ_MEAN) / _XYZ_STD
        refl_norm = (reflectance - _REFL_MIN) / _REFL_RANGE
    else:
        xyz_norm = _normalize_array(points_xyz)
        refl_norm = _min_max_scale(reflectance)

    return np.hstack([xyz_norm, refl_norm])
