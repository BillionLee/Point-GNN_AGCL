"""Lightweight stub of open3d covering the subset used in Point-GNN training.

This stub avoids heavyweight GUI / GPU dependencies that are unavailable in
this environment. Only the minimal geometry helpers required by the training
pipeline are implemented. Visualization-related APIs are provided as no-ops so
existing code can import them without modification.
"""

from __future__ import annotations

import numpy as np


class _Geometry(object):
    def __init__(self):
        self.points = None
        self.lines = None
        self.colors = None


class PointCloud(_Geometry):
    """Very small subset of the Open3D PointCloud API used by the repo."""

    def __init__(self):
        super(PointCloud, self).__init__()


class LineSet(_Geometry):
    pass


class _ViewControl(object):
    def rotate(self, *_args, **_kwargs):
        return None


class Visualizer(object):
    def create_window(self, *_args, **_kwargs):
        return None

    def add_geometry(self, *_args, **_kwargs):
        return None

    def get_view_control(self):
        return _ViewControl()

    def run(self):
        return None

    def destroy_window(self):
        return None


class _Mesh(object):
    pass


def create_mesh_cylinder(*_args, **_kwargs):
    return _Mesh()


def Vector3dVector(arr):
    return np.asarray(arr, dtype=np.float64)


def Vector2iVector(arr):
    return np.asarray(arr, dtype=np.int32)


def voxel_down_sample(point_cloud, voxel_size):
    """Simple numpy-based voxel grid downsampling."""
    pts = np.asarray(point_cloud.points, dtype=np.float64)
    if pts.size == 0:
        downsampled = PointCloud()
        downsampled.points = Vector3dVector(pts)
        return downsampled
    voxel_size = float(voxel_size)
    if voxel_size <= 0:
        raise ValueError('voxel_size must be positive')
    voxel_indices = np.floor(pts / voxel_size).astype(np.int64)
    unique_idx, inverse, counts = np.unique(
        voxel_indices, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((unique_idx.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inverse, pts)
    averaged = sums / counts[:, None]
    downsampled = PointCloud()
    downsampled.points = Vector3dVector(averaged)
    return downsampled


def draw_geometries(*_args, **_kwargs):
    return None

