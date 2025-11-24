"""Compute dataset-wide XYZ mean/std and reflectance min/max for KITTI splits."""

import argparse
from pathlib import Path

import numpy as np

from dataset.kitti_dataset import KittiDataset


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compute KITTI point cloud statistics.')
    parser.add_argument('--dataset_root', type=str, required=True,
                        help='Path to KITTI_pointgnn_datasets root.')
    parser.add_argument('--split_file', type=str, required=True,
                        help='Path to split txt file (e.g., train_car_1_3.txt).')
    parser.add_argument('--output_dir', type=str, default='stats',
                        help='Directory to store the npy stats.')
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = KittiDataset(
        f'{args.dataset_root}/image/training/image_2',
        f'{args.dataset_root}/velodyne/training/velodyne/',
        f'{args.dataset_root}/calib/training/calib/',
        f'{args.dataset_root}/labels/training/label_2',
        args.split_file,
        num_classes=4)

    sum_xyz = np.zeros(3, dtype=np.float64)
    sum_xyz_sq = np.zeros(3, dtype=np.float64)
    min_refl = np.full((1,), np.inf)
    max_refl = np.full((1,), -np.inf)
    total_points = 0

    for frame_idx in range(dataset.num_files):
        cam_points = dataset.get_cam_points_in_image_with_rgb(frame_idx)
        xyz = cam_points.xyz.astype(np.float64)
        refl = cam_points.attr[:, [0]].astype(np.float64)
        sum_xyz += xyz.sum(axis=0)
        sum_xyz_sq += np.square(xyz).sum(axis=0)
        total_points += xyz.shape[0]
        min_refl = np.minimum(min_refl, refl.min(axis=0))
        max_refl = np.maximum(max_refl, refl.max(axis=0))

    mean_xyz = sum_xyz / total_points
    var_xyz = sum_xyz_sq / total_points - np.square(mean_xyz)
    std_xyz = np.sqrt(np.maximum(var_xyz, 1e-6))

    stats_dir = Path(args.output_dir)
    stats_dir.mkdir(exist_ok=True)
    np.save(stats_dir / 'kitti_xyz_mean.npy', mean_xyz)
    np.save(stats_dir / 'kitti_xyz_std.npy', std_xyz)
    np.save(stats_dir / 'kitti_reflect_min.npy', min_refl)
    np.save(stats_dir / 'kitti_reflect_max.npy', max_refl)
    print('XYZ mean', mean_xyz)
    print('XYZ std', std_xyz)
    print('Reflect min/max', min_refl, max_refl)


if __name__ == '__main__':
    main()
