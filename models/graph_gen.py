"""The file defines functions to generate graphs with optional feature-based edge weighting."""

import time
import random
import os

import numpy as np
from sklearn.neighbors import NearestNeighbors
import open3d
import tensorflow as tf

def multi_layer_downsampling(points_xyz, base_voxel_size, levels=[1],
    add_rnd3d=False):
    """Downsample the points using base_voxel_size at different scales."""
    xmax, ymax, zmax = np.amax(points_xyz, axis=0)
    xmin, ymin, zmin = np.amin(points_xyz, axis=0)
    xyz_offset = np.asarray([[xmin, ymin, zmin]])
    xyz_zeros = np.asarray([0, 0, 0], dtype=np.float32)
    downsampled_list = [points_xyz]
    last_level = 0
    for level in levels:
        if np.isclose(last_level, level):
            downsampled_list.append(np.copy(downsampled_list[-1]))
        else:
            if add_rnd3d:
                xyz_idx = (points_xyz - xyz_offset +
                           base_voxel_size*level*np.random.random((1,3))) // \
                           (base_voxel_size*level)
                xyz_idx = xyz_idx.astype(np.int32)
                dim_x, dim_y, dim_z = np.amax(xyz_idx, axis=0) + 1
                keys = xyz_idx[:, 0]+xyz_idx[:, 1]*dim_x+ xyz_idx[:, 2]*dim_y*dim_x
                sorted_order = np.argsort(keys)
                sorted_keys = keys[sorted_order]
                sorted_points_xyz = points_xyz[sorted_order]
                _, lens = np.unique(sorted_keys, return_counts=True)
                indices = np.hstack([[0], lens[:-1]]).cumsum()
                downsampled_xyz = np.add.reduceat(
                    sorted_points_xyz, indices, axis=0)/lens[:, np.newaxis]
                downsampled_list.append(np.array(downsampled_xyz))
            else:
                pcd = open3d.PointCloud()
                pcd.points = open3d.Vector3dVector(points_xyz)
                downsampled_xyz = np.asarray(open3d.voxel_down_sample(
                    pcd, voxel_size=base_voxel_size*level).points)
                downsampled_list.append(downsampled_xyz)
        last_level = level
    return downsampled_list

def multi_layer_downsampling_select(points_xyz, base_voxel_size, levels=[1],
    add_rnd3d=False):
    """
    Downsample the points at different scales and match the downsampled
    points to original points by a nearest neighbor search.

    returns: vertex_coord_list, keypoint_indices_list
    """
    # Voxel downsampling
    vertex_coord_list = multi_layer_downsampling(
        points_xyz, base_voxel_size, levels=levels, add_rnd3d=add_rnd3d)
    num_levels = len(vertex_coord_list)
    assert num_levels == len(levels) + 1
    # Match downsampled vertices to original by NN
    keypoint_indices_list = []
    last_level = 0
    for i in range(1, num_levels):
        current_level = levels[i-1]
        base_points = vertex_coord_list[i-1]
        current_points = vertex_coord_list[i]
        if np.isclose(current_level, last_level):
            vertex_coord_list[i] = base_points
            keypoint_indices_list.append(
                np.expand_dims(np.arange(base_points.shape[0]), axis=1))
        else:
            nbrs = NearestNeighbors(n_neighbors=1,
                                    algorithm='kd_tree', n_jobs=1).fit(base_points)
            indices = nbrs.kneighbors(current_points, return_distance=False)
            vertex_coord_list[i] = base_points[indices[:, 0], :]
            keypoint_indices_list.append(indices)
        last_level = current_level
    return vertex_coord_list, keypoint_indices_list

def multi_layer_downsampling_random(points_xyz, base_voxel_size, levels=[1],
    add_rnd3d=False):
    """
    Downsample the points at different scales by randomly select a point
    within a voxel cell.
    returns: vertex_coord_list, keypoint_indices_list
    """
    xmax, ymax, zmax = np.amax(points_xyz, axis=0)
    xmin, ymin, zmin = np.amin(points_xyz, axis=0)
    xyz_offset = np.asarray([[xmin, ymin, zmin]])
    xyz_zeros = np.asarray([0, 0, 0], dtype=np.float32)
    vertex_coord_list = [points_xyz]
    keypoint_indices_list = []
    last_level = 0
    for level in levels:
        last_points_xyz = vertex_coord_list[-1]
        if np.isclose(last_level, level):
            vertex_coord_list.append(np.copy(last_points_xyz))
            keypoint_indices_list.append(
                np.expand_dims(np.arange(len(last_points_xyz)), axis=1))
        else:
            if not add_rnd3d:
                xyz_idx = (last_points_xyz - xyz_offset) // (base_voxel_size*level)
            else:
                xyz_idx = (last_points_xyz - xyz_offset +
                           base_voxel_size*level*np.random.random((1,3))) // \
                           (base_voxel_size*level)
            xyz_idx = xyz_idx.astype(np.int32)
            dim_x, dim_y, dim_z = np.amax(xyz_idx, axis=0) + 1
            keys = xyz_idx[:, 0] + xyz_idx[:, 1]*dim_x + xyz_idx[:, 2]*dim_y*dim_x

            voxels_idx = {}
            for pidx in range(len(last_points_xyz)):
                key = keys[pidx]
                if key in voxels_idx:
                    voxels_idx[key].append(pidx)
                else:
                    voxels_idx[key] = [pidx]

            downsampled_xyz = []
            downsampled_xyz_idx = []
            for key in voxels_idx:
                center_idx = random.choice(voxels_idx[key])
                downsampled_xyz.append(last_points_xyz[center_idx])
                downsampled_xyz_idx.append(center_idx)
            vertex_coord_list.append(np.array(downsampled_xyz))
            keypoint_indices_list.append(
                np.expand_dims(np.array(downsampled_xyz_idx), axis=1))
        last_level = level

    return vertex_coord_list, keypoint_indices_list

def gen_multi_level_local_graph_v3(
    points_xyz,           # shape=(N,3)
    base_voxel_size,
    level_configs,
    add_rnd3d=False,
    downsample_method='center',
    # 以下为新加参数: 是否启用特征边权、M文件、以及各点的K维特征
    feature_graph_weight=False,
    feature_graph_diagM_path=None,
    points_attr=None
):
    """
    Generating graphs at multiple scale. This function enforces output
    vertices of a graph matches the input vertices of next graph so that
    GNN layers can be applied sequentially.

    Returns:
        vertex_coord_list, keypoint_indices_list, edges_list, edges_weight_list
    """
    if isinstance(base_voxel_size, list):
        base_voxel_size = np.array(base_voxel_size)

    # Gather the downsample scale for each graph
    scales = [config['graph_scale'] for config in level_configs]

    # Generate vertex coordinates
    if downsample_method=='center':
        vertex_coord_list, keypoint_indices_list = multi_layer_downsampling_select(
            points_xyz, base_voxel_size, scales, add_rnd3d=add_rnd3d)
    elif downsample_method=='random':
        vertex_coord_list, keypoint_indices_list = multi_layer_downsampling_random(
            points_xyz, base_voxel_size, scales, add_rnd3d=add_rnd3d)
    else:
        raise ValueError("downsample_method must be 'center' or 'random'")

    # 如果启用 feature_graph_weight, 就加载 diagM
    diagM = None
    if feature_graph_weight and feature_graph_diagM_path is not None \
       and os.path.isfile(feature_graph_diagM_path):
        diagM = np.load(feature_graph_diagM_path)  # shape=(K,)

    # Downsample attributes to match each level if provided
    attr_per_level = None
    if points_attr is not None:
        attr_per_level = [points_attr]
        prev_attr = points_attr
        for indices in keypoint_indices_list:
            prev_attr = prev_attr[indices[:, 0], :]
            attr_per_level.append(prev_attr)
    else:
        attr_per_level = [None] * len(vertex_coord_list)

    # Create edges
    edges_list = []
    edges_weight_list = []  # 新增: 存放每层的边权 w_ij

    for config in level_configs:
        graph_level = config['graph_level']
        gen_graph_fn = get_graph_generate_fn(config['graph_gen_method'])
        method_kwarg = config['graph_gen_kwargs']

        # 取本层要用的XYZ
        points_xyz_level = vertex_coord_list[graph_level]
        center_xyz_level = vertex_coord_list[graph_level+1]

        # 调用底层函数, 返回 (vertices, weights)
        # 其中 vertices.shape=(E,2), weights.shape=(E,) or None
        points_attr_level = attr_per_level[graph_level]
        center_attr_level = attr_per_level[graph_level+1]

        vertices, weights = gen_graph_fn(
            points_xyz_level,
            center_xyz_level,
            diagM=diagM,
            points_attr=points_attr_level,
            center_points_attr=center_attr_level,
            **method_kwarg
        )

        edges_list.append(vertices)
        edges_weight_list.append(weights if weights is not None else
                                 np.ones(len(vertices), dtype=np.float32))

    return vertex_coord_list, keypoint_indices_list, edges_list, edges_weight_list

def gen_disjointed_rnn_local_graph_v3(
    points_xyz,
    center_xyz,
    radius,
    num_neighbors,
    neighbors_downsample_method='random',
    scale=None,
    # 新增: 用于计算边权
    diagM=None,
    points_attr=None,
    center_points_attr=None
):
    """
    Generate a local graph by radius neighbors. Return:
        vertices: shape=(E,2), each row is (v, i)
        weights: shape=(E,), each is w_{v,i}, or None if no weighting.
    """
    # 如果 scale 不为None, 说明需要对xyz做缩放
    # 对 attr 是否缩放取决于你的需求, 这里默认不缩放 attr
    if scale is not None:
        scale = np.array(scale)
        points_xyz = points_xyz / scale
        center_xyz = center_xyz / scale
        # (points_attr 不一定要缩放, 取决于你业务逻辑, 此处暂不处理)

    nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree', n_jobs=1
                           ).fit(points_xyz)
    indices_list = nbrs.radius_neighbors(center_xyz, return_distance=False)

    # 如果要限制 neighbor 数量
    if num_neighbors > 0:
        if neighbors_downsample_method == 'random':
            new_indices_list = []
            for neighbors in indices_list:
                if neighbors.size <= num_neighbors:
                    new_indices_list.append(neighbors)
                else:
                    new_indices_list.append(
                        np.random.choice(neighbors, num_neighbors, replace=False))
            indices_list = new_indices_list

    # 生成 (E,2)
    vertices_v = np.concatenate(indices_list)
    vertices_i = np.concatenate(
        [i*np.ones(len(neighbors), dtype=np.int32)
         for i, neighbors in enumerate(indices_list)]
    )
    vertices = np.stack([vertices_v, vertices_i], axis=-1)  # shape=(E,2)

    # 如果 diagM 和 points_attr 都有, 则计算 w_ij
    # 否则返回 None 表示默认 w=1
    weights = None
    if (diagM is not None) and (points_attr is not None) and (
            center_points_attr is not None):
        feat_v = points_attr[vertices[:, 0]]  # (E, K)
        feat_i = center_points_attr[vertices[:, 1]]  # (E, K)
        diff = feat_v - feat_i
        weights = np.exp(-np.sum(diff * diff * diagM.reshape(1, -1), axis=1))

    return vertices, weights

def get_graph_generate_fn(method_name):
    method_map = {
        'disjointed_rnn_local_graph_v3': gen_disjointed_rnn_local_graph_v3,
        'multi_level_local_graph_v3': gen_multi_level_local_graph_v3,
    }
    return method_map[method_name]
