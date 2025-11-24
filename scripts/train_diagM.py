"""Offline training script to re-learn the Mahalanobis diagM vector.

The script builds graphs on the KITTI training split, collects edge-wise
attribute differences, and optimizes a simple logistic objective that
encourages edges connecting two foreground points to stay close in the
learned metric. The resulting positive coefficients are saved to a .npy file
that can be loaded by models/graph_gen.py.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from dataset.kitti_dataset import KittiDataset
from models.graph_gen import get_graph_generate_fn
from util.config_util import load_config, load_train_config
from util.feature_utils import build_graph_features


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def parse_args():
    parser = argparse.ArgumentParser(description='Offline training for diagM')
    parser.add_argument('train_config', type=str,
                        help='Path to train_config JSON.')
    parser.add_argument('model_config', type=str,
                        help='Path to model config JSON.')
    parser.add_argument('--dataset_root_dir', type=str,
                        default='../dataset/kitti/',
                        help='KITTI dataset root directory.')
    parser.add_argument('--dataset_split_file', type=str, default='',
                        help=('Optional path to split file. Defaults to '
                              'DATASET_ROOT/3DOP_splits/train_dataset.'))
    parser.add_argument('--output_path', type=str, default='learned_diagM.npy',
                        help='Destination .npy file for the learned diag.')
    parser.add_argument('--max_pairs', type=int, default=400000,
                        help=('Maximum number of sampled edge pairs '
                              '(balanced foreground/background).'))
    parser.add_argument('--batch_size', type=int, default=4096,
                        help='Mini-batch size for the logistic optimizer.')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='Number of passes over the sampled dataset.')
    parser.add_argument('--learning_rate', type=float, default=0.1,
                        help='Learning rate for the optimizer.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed.')
    parser.add_argument('--max_frames', type=int, default=-1,
                        help='Optional limit on the number of frames to scan.')
    return parser.parse_args()


def load_dataset(args, train_cfg, model_cfg):
    dataset_dir = args.dataset_root_dir
    if args.dataset_split_file:
        split_file = args.dataset_split_file
    else:
        split_file = os.path.join(dataset_dir, '3DOP_splits',
                                  train_cfg['train_dataset'])

    dataset = KittiDataset(
        os.path.join(dataset_dir, 'image/training/image_2'),
        os.path.join(dataset_dir, 'velodyne/training/velodyne/'),
        os.path.join(dataset_dir, 'calib/training/calib/'),
        os.path.join(dataset_dir, 'labels/training/label_2'),
        split_file,
        num_classes=model_cfg['num_classes'])
    return dataset


def collect_edge_pairs(dataset, model_cfg, train_cfg, max_pairs, seed,
                       max_frames=-1):
    rng = random.Random(seed)
    graph_gen_fn = get_graph_generate_fn(model_cfg['graph_gen_method'])
    graph_kwargs = json.loads(json.dumps(model_cfg['graph_gen_kwargs']))
    graph_kwargs['feature_graph_weight'] = False
    graph_kwargs.pop('feature_graph_diagM_path', None)

    expend_factor = tuple(train_cfg.get('expend_factor', (1.0, 1.0, 1.0)))
    pos_samples = []
    neg_samples = []
    pos_limit = max_pairs // 2
    neg_limit = max_pairs - pos_limit

    num_frames = dataset.num_files if max_frames < 0 else min(
        dataset.num_files, max_frames)
    for frame_idx in range(num_frames):
        if len(pos_samples) >= pos_limit and len(neg_samples) >= neg_limit:
            break

        cam_rgb = dataset.get_cam_points_in_image_with_rgb(
            frame_idx, model_cfg['downsample_by_voxel_size'])
        labels = dataset.get_label(frame_idx)

        if cam_rgb.xyz.shape[0] == 0:
            continue

        reflectance = cam_rgb.attr[:, [0]] if hasattr(cam_rgb, 'attr') else None
        points_attr = build_graph_features(cam_rgb.xyz.astype(np.float32),
                                           reflectance)

        (vertex_coord_list, keypoint_indices_list, edges_list,
         _) = graph_gen_fn(cam_rgb.xyz, points_attr=points_attr,
                           **graph_kwargs)

        # Downsampled attributes per level
        attr_per_level = [points_attr]
        prev_attr = points_attr
        for indices in keypoint_indices_list:
            prev_attr = prev_attr[indices[:, 0], :]
            attr_per_level.append(prev_attr)

        # Class labels per level (1 => foreground car)
        level_labels = []
        for coords in vertex_coord_list:
            cls_labels, _, _, _ = dataset.assign_classaware_car_label_to_points(
                labels, coords, expend_factor=expend_factor)
            level_labels.append(cls_labels.reshape(-1))

        for level_cfg, edges in zip(
                model_cfg['graph_gen_kwargs']['level_configs'], edges_list):
            graph_level = level_cfg['graph_level']
            src_attr = attr_per_level[graph_level]
            dst_attr = attr_per_level[graph_level + 1]
            src_cls = level_labels[graph_level]
            dst_cls = level_labels[graph_level + 1]

            if edges.size == 0:
                continue

            src_idx = edges[:, 0]
            dst_idx = edges[:, 1]
            diffs = src_attr[src_idx] - dst_attr[dst_idx]
            diff_sq = diffs * diffs
            labels_fg = ((src_cls[src_idx] > 0) &
                         (dst_cls[dst_idx] > 0)).astype(np.bool_)

            pos_idx = np.where(labels_fg)[0]
            neg_idx = np.where(~labels_fg)[0]

            if len(pos_idx) > 0 and len(pos_samples) < pos_limit:
                rng.shuffle(pos_idx)
                take = min(pos_limit - len(pos_samples), len(pos_idx))
                pos_samples.append(diff_sq[pos_idx[:take]])

            if len(neg_idx) > 0 and len(neg_samples) < neg_limit:
                rng.shuffle(neg_idx)
                take = min(neg_limit - len(neg_samples), len(neg_idx))
                neg_samples.append(diff_sq[neg_idx[:take]])

        if frame_idx % 50 == 0:
            print(f'Processed frame {frame_idx}/{num_frames}, '
                  f'pos={sum(len(x) for x in pos_samples)}, '
                  f'neg={sum(len(x) for x in neg_samples)}')

    if not pos_samples or not neg_samples:
        raise RuntimeError('Insufficient samples collected for diagM training.')

    pos_arr = np.vstack(pos_samples)
    neg_arr = np.vstack(neg_samples)
    X = np.vstack([pos_arr, neg_arr]).astype(np.float32)
    y = np.concatenate([
        np.ones(pos_arr.shape[0], dtype=np.float32),
        np.zeros(neg_arr.shape[0], dtype=np.float32)
    ])

    print(f'Total samples: {X.shape[0]} (pos {pos_arr.shape[0]}, '
          f'neg {neg_arr.shape[0]})')
    return X, y


def train_diagm(features, labels, batch_size, num_epochs, lr, seed):
    rng = np.random.default_rng(seed)
    num_samples, num_features = features.shape
    theta = np.zeros(num_features, dtype=np.float64)
    bias = 0.0

    for epoch in range(num_epochs):
        perm = rng.permutation(num_samples)
        features = features[perm]
        labels = labels[perm]
        epoch_loss = 0.0
        num_batches = int(np.ceil(num_samples / batch_size))

        for b in range(num_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, num_samples)
            x_batch = features[start:end]
            y_batch = labels[start:end]

            diag = _softplus(theta)
            scores = -(x_batch @ diag) - bias
            probs = _sigmoid(scores)

            eps = 1e-6
            loss = -np.mean(y_batch * np.log(probs + eps) +
                            (1.0 - y_batch) * np.log(1.0 - probs + eps))
            epoch_loss += loss

            grad_score = (probs - y_batch)
            grad_diag = -(x_batch.T @ grad_score) / x_batch.shape[0]
            grad_theta = grad_diag * _sigmoid(theta)
            grad_bias = -np.mean(grad_score)

            theta -= lr * grad_theta
            bias -= lr * grad_bias

        epoch_loss /= num_batches
        diag = _softplus(theta)
        print(f'Epoch {epoch+1}/{num_epochs} loss={epoch_loss:.4f} '
              f'diag={diag}')

    return _softplus(theta)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    train_cfg = load_train_config(args.train_config)
    full_cfg = load_config(args.model_config)
    model_cfg = full_cfg['train'] if 'train' in full_cfg else full_cfg

    dataset = load_dataset(args, train_cfg, model_cfg)
    X, y = collect_edge_pairs(dataset, model_cfg, train_cfg,
                              max_pairs=args.max_pairs,
                              seed=args.seed,
                              max_frames=args.max_frames)
    diag = train_diagm(X, y,
                       batch_size=args.batch_size,
                       num_epochs=args.num_epochs,
                       lr=args.learning_rate,
                       seed=args.seed)

    output_path = Path(args.output_path)
    np.save(output_path, diag.astype(np.float32))
    print(f'Saved diagM to {output_path} with values {diag}')


if __name__ == '__main__':
    main()
