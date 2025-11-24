"""This file defines the training process of Point-GNN object detection."""

import os
import time
import argparse
from sys import getsizeof
from multiprocessing import Pool

import numpy as np

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# 显式创建一个 tf.Session (若你用Estimator等可不需要)
sess = tf.Session()
variable = tf.Variable(initial_value=1.0)

from dataset.kitti_dataset import KittiDataset
from models.graph_gen import get_graph_generate_fn
from models.models import get_model
from models.box_encoding import get_box_decoding_fn, get_box_encoding_fn,\
    get_encoding_len
from models.crop_aug import CropAugSampler
from models import preprocess
from util.tf_util import average_gradients
from util.config_util import save_config, save_train_config, \
    load_train_config, load_config
from util.summary_util import write_summary_scale
from util.feature_utils import build_graph_features


tf.config.experimental.list_physical_devices()

parser = argparse.ArgumentParser(description='Training of PointGNN')
parser.add_argument('train_config_path', type=str,
                   help='Path to train_config')
parser.add_argument('config_path', type=str,
                   help='Path to config')
parser.add_argument('--dataset_root_dir', type=str, default='../dataset/kitti/',
                   help='Path to KITTI dataset. Default="../dataset/kitti/"')
parser.add_argument('--dataset_split_file', type=str,
                    default='',
                   help='Path to KITTI dataset split file.'
                   'Default="DATASET_ROOT_DIR/3DOP_splits'
                   '/train_config["train_dataset"]"')

args = parser.parse_args()
train_config = load_train_config(args.train_config_path)
os.makedirs(train_config['train_dir'], exist_ok=True)
os.makedirs(os.path.join(train_config['train_dir'], 'eval'), exist_ok=True)
DATASET_DIR = args.dataset_root_dir
if args.dataset_split_file == '':
    DATASET_SPLIT_FILE = os.path.join(
        DATASET_DIR,
        './3DOP_splits/' + train_config['train_dataset']
    )
else:
    DATASET_SPLIT_FILE = args.dataset_split_file

config_complete = load_config(args.config_path)
if 'train' in config_complete:
    config = config_complete['train']
else:
    config = config_complete

# --------------------------------------------------------------------------
# 1) 构建Dataset / 准备相关函数
# --------------------------------------------------------------------------
dataset = KittiDataset(
    os.path.join(DATASET_DIR, 'image/training/image_2'),
    os.path.join(DATASET_DIR, 'velodyne/training/velodyne/'),
    os.path.join(DATASET_DIR, 'calib/training/calib/'),
    os.path.join(DATASET_DIR, 'labels/training/label_2'),
    DATASET_SPLIT_FILE,
    num_classes=config['num_classes'])

NUM_CLASSES = dataset.num_classes

if 'NUM_TEST_SAMPLE' not in train_config:
    NUM_TEST_SAMPLE = dataset.num_files
else:
    if train_config['NUM_TEST_SAMPLE'] < 0:
        NUM_TEST_SAMPLE = dataset.num_files
    else:
        NUM_TEST_SAMPLE = train_config['NUM_TEST_SAMPLE']

BOX_ENCODING_LEN = get_encoding_len(config['box_encoding_method'])
box_encoding_fn = get_box_encoding_fn(config['box_encoding_method'])
box_decoding_fn = get_box_decoding_fn(config['box_encoding_method'])

aug_fn = preprocess.get_data_aug(train_config['data_aug_configs'])

if 'crop_aug' in train_config:
    sampler = CropAugSampler(train_config['crop_aug']['crop_filename'])


def fetch_data(frame_idx):
    """
    从数据集中取出 idx 对应的点云, 标注, 做数据增强, 构图, 并返回
    (input_v, vertex_coord_list, keypoint_indices_list, edges_list, edges_weight_list,
     cls_labels, encoded_boxes, valid_boxes).
    """
    # 获取点, label
    cam_rgb_points = dataset.get_cam_points_in_image_with_rgb(
        frame_idx, config['downsample_by_voxel_size'])
    box_label_list = dataset.get_label(frame_idx)

    # 如果有 crop_aug
    if 'crop_aug' in train_config:
        cam_rgb_points, box_label_list = sampler.crop_aug(
            cam_rgb_points,
            box_label_list,
            sample_rate=train_config['crop_aug']['sample_rate'],
            parser_kwargs=train_config['crop_aug']['parser_kwargs'])

    # 常规 augment
    cam_rgb_points, box_label_list = aug_fn(cam_rgb_points, box_label_list)

    # 调用 graph_gen, 
    # 注意: 这里假设 graph_gen_fn返回4个值, 其中 edges_weight_list 第4项
    graph_generate_fn = get_graph_generate_fn(config['graph_gen_method'])
    gen_kwargs = config['graph_gen_kwargs'].copy()
    # 你要保证 "graph_gen_kwargs" 里如果启用 feature_graph_weight，就会返回 edges_weight_list
    # 同时若 graph_gen 需要 attr, 你要把 cam_rgb_points.attr 传过去. 
    # 视你的实际 graph_gen.py 而定. 这里假设:
    #   (vertex_coord_list, keypoint_indices_list, edges_list, edges_weight_list)
    # 
    # 如果你的 graph_gen.py 还是老版本(只返回3个值), 
    # 你需要先在 graph_gen.py 里加 edges_weight_list 逻辑
    # 
    # 下面是示例:
    if hasattr(cam_rgb_points, 'attr'):
        reflectance = cam_rgb_points.attr[:, [0]]
        points_attr = build_graph_features(
            cam_rgb_points.xyz.astype(np.float32),
            reflectance
        )
    else:
        points_attr = None

    vertex_coord_list, keypoint_indices_list, edges_list, edges_weight_list = \
        graph_generate_fn(
            cam_rgb_points.xyz,
            points_attr=points_attr,
            **gen_kwargs
        )

    feature_mode = config['input_features']
    if feature_mode == 'irgb':
        input_v = cam_rgb_points.attr
    elif feature_mode == '0rgb':
        input_v = np.hstack([
            np.zeros((cam_rgb_points.attr.shape[0], 1)),
            cam_rgb_points.attr[:, 1:]
        ])
    elif feature_mode == '0000':
        input_v = np.zeros_like(cam_rgb_points.attr)
    elif feature_mode == 'i000':
        input_v = np.hstack([
            cam_rgb_points.attr[:, [0]],
            np.zeros((cam_rgb_points.attr.shape[0], 3))
        ])
    elif feature_mode == 'i':
        input_v = cam_rgb_points.attr[:, [0]]
    elif feature_mode == '0':
        input_v = np.zeros((cam_rgb_points.attr.shape[0], 1))
    elif feature_mode == 'xyzr':
        reflectance = cam_rgb_points.attr[:, [0]]
        input_v = np.hstack([cam_rgb_points.xyz, reflectance])
    else:
        raise ValueError('Unsupported input_features %s' % feature_mode)

    # 准备labels, boxes
    last_layer_graph_level = config['model_kwargs']['layer_configs'][-1]['graph_level']
    last_layer_points_xyz = vertex_coord_list[last_layer_graph_level+1]

    if config['label_method'] == 'yaw':
        cls_labels, boxes_3d, valid_boxes, label_map = dataset.assign_classaware_label_to_points(
            box_label_list, last_layer_points_xyz,
            expend_factor=train_config.get('expend_factor', (1.0, 1.0, 1.0)))
    elif config['label_method'] == 'Car':
        cls_labels, boxes_3d, valid_boxes, label_map = dataset.assign_classaware_car_label_to_points(
            box_label_list, last_layer_points_xyz,
            expend_factor=train_config.get('expend_factor', (1.0, 1.0, 1.0)))
    elif config['label_method'] == 'Pedestrian_and_Cyclist':
        (cls_labels, boxes_3d, valid_boxes, label_map) = dataset.assign_classaware_ped_and_cyc_label_to_points(
            box_label_list, last_layer_points_xyz,
            expend_factor=train_config.get('expend_factor', (1.0, 1.0, 1.0)))

    encoded_boxes = box_encoding_fn(
        cls_labels, last_layer_points_xyz, boxes_3d, label_map)

    # 转为 float32 / int32
    input_v = input_v.astype(np.float32)
    vertex_coord_list = [p.astype(np.float32) for p in vertex_coord_list]
    keypoint_indices_list = [e.astype(np.int32) for e in keypoint_indices_list]
    edges_list = [e.astype(np.int32) for e in edges_list]
    edges_weight_list = [w.astype(np.float32) for w in edges_weight_list]
    cls_labels = cls_labels.astype(np.int32)
    encoded_boxes = encoded_boxes.astype(np.float32)
    valid_boxes = valid_boxes.astype(np.float32)

    return (
        input_v,
        vertex_coord_list,
        keypoint_indices_list,
        edges_list,
        edges_weight_list,
        cls_labels,
        encoded_boxes,
        valid_boxes
    )


def batch_data(batch_list):
    """
    将若干 sample 合并到同一个batch中.
    batch_list 里每项是:
       (input_v, vertex_coord_list, keypoint_indices_list,
        edges_list, edges_weight_list,
        cls_labels, encoded_boxes, valid_boxes)
    返回拼接后的 batch 数据
    """
    # 拆包
    (N_input_v,
     N_vertex_coord_list,
     N_keypoint_indices_list,
     N_edges_list,
     N_edges_weight_list,
     N_cls_labels,
     N_encoded_boxes,
     N_valid_boxes) = zip(*batch_list)

    batch_size = len(batch_list)
    level_num = len(N_vertex_coord_list[0])

    # 对 keypoint/edges/edges_weight 做拼接
    batched_keypoint_indices_list = []
    batched_edges_list = []
    batched_edges_weight_list = []

    for level_idx in range(level_num - 1):
        centers = []
        vertices = []
        weights = []
        point_counter = 0
        center_counter = 0
        for batch_idx in range(batch_size):
            # 这里 keypoint_indices
            centers.append(
                N_keypoint_indices_list[batch_idx][level_idx] + point_counter
            )
            # 这里 edges
            edges_curr = N_edges_list[batch_idx][level_idx]
            # shape=(E,2)
            # 其中 edges_curr[:,0]是point idx, edges_curr[:,1]是center idx
            edges_this = np.hstack([
                edges_curr[:, [0]] + point_counter,
                edges_curr[:, [1]] + center_counter
            ])
            vertices.append(edges_this)

            # edges weight
            w_curr = N_edges_weight_list[batch_idx][level_idx]
            weights.append(w_curr)

            point_counter += N_vertex_coord_list[batch_idx][level_idx].shape[0]
            center_counter += N_keypoint_indices_list[batch_idx][level_idx].shape[0]

        batched_keypoint_indices_list.append(np.vstack(centers))
        batched_edges_list.append(np.vstack(vertices))
        batched_edges_weight_list.append(np.concatenate(weights, axis=0))

    # 对 vertex_coord_list 做拼接
    batched_vertex_coord_list = []
    for level_idx in range(level_num):
        points = []
        for batch_idx in range(batch_size):
            points.append(N_vertex_coord_list[batch_idx][level_idx])
        batched_vertex_coord_list.append(np.vstack(points))

    # input_v, labels, etc. 直接 vstack
    batched_input_v = np.vstack(N_input_v)
    batched_cls_labels = np.vstack(N_cls_labels)
    batched_encoded_boxes = np.vstack(N_encoded_boxes)
    batched_valid_boxes = np.vstack(N_valid_boxes)

    return (batched_input_v,
            batched_vertex_coord_list,
            batched_keypoint_indices_list,
            batched_edges_list,
            batched_edges_weight_list,
            batched_cls_labels,
            batched_encoded_boxes,
            batched_valid_boxes
           )

# --------------------------------------------------------------------------
# 2) 构建模型, 占位符等
# --------------------------------------------------------------------------
if 'COPY_PER_GPU' in train_config:
    COPY_PER_GPU = train_config['COPY_PER_GPU']
else:
    COPY_PER_GPU = 1

NUM_GPU = train_config['NUM_GPU']
input_tensor_sets = []

# 针对多GPU多拷贝
for gi in range(NUM_GPU):
    with tf.device('/gpu:%d' % gi):
        for cp_idx in range(COPY_PER_GPU):
            # 构造 placeholders
            # 2.1 t_initial_vertex_features
            feature_mode = config['input_features']
            if feature_mode == 'irgb':
                t_initial_vertex_features = tf.placeholder(
                    dtype=tf.float32, shape=[None, 4])
            elif feature_mode == 'rgb':
                t_initial_vertex_features = tf.placeholder(
                    dtype=tf.float32, shape=[None, 3])
            elif feature_mode in ['0000', 'i000']:
                t_initial_vertex_features = tf.placeholder(
                    dtype=tf.float32, shape=[None, 4])
            elif feature_mode in ['i', '0']:
                t_initial_vertex_features = tf.placeholder(
                    dtype=tf.float32, shape=[None, 1])
            elif feature_mode == 'xyzr':
                t_initial_vertex_features = tf.placeholder(
                    dtype=tf.float32, shape=[None, 4])
            else:
                raise ValueError('Unsupported input_features %s'
                                 % feature_mode)

            # 2.2 顶点坐标 placeholders
            t_vertex_coord_list = [
                tf.placeholder(dtype=tf.float32, shape=[None, 3])
            ]
            for _ in range(len(config['graph_gen_kwargs']['level_configs'])):
                t_vertex_coord_list.append(
                    tf.placeholder(dtype=tf.float32, shape=[None, 3])
                )

            # 2.3 edges_list placeholders
            t_edges_list = []
            for _ in range(len(config['graph_gen_kwargs']['level_configs'])):
                # 形状 (E,2) => 但 TF placeholder 需要固定 rank => shape=[None, 2]
                # 但原始代码 -> shape=[None, None]? 可能是为了不定 shape
                # 建议用 shape=[None,2], 这里示例
                t_edges_list.append(
                    tf.placeholder(dtype=tf.int32, shape=[None, 2])
                )

            # 2.3.1 edges_weight_list placeholders (本次关键改动)
            t_edges_weight_list = []
            for _ in range(len(config['graph_gen_kwargs']['level_configs'])):
                # 每个边 e 都有一个 scalar weight => shape=[None]
                t_edges_weight_list.append(
                    tf.placeholder(dtype=tf.float32, shape=[None])
                )

            # 2.4 keypoint_indices_list
            t_keypoint_indices_list = []
            for _ in range(len(config['graph_gen_kwargs']['level_configs'])):
                t_keypoint_indices_list.append(
                    tf.placeholder(dtype=tf.int32, shape=[None, 1])
                )

            # 2.5 label placeholders
            t_class_labels = tf.placeholder(dtype=tf.int32, shape=[None, 1])
            t_encoded_gt_boxes = tf.placeholder(
                dtype=tf.float32, shape=[None, 1, BOX_ENCODING_LEN])
            t_valid_gt_boxes = tf.placeholder(
                dtype=tf.float32, shape=[None, 1, 1])

            # 2.6 is_training
            t_is_training = tf.placeholder(dtype=tf.bool, shape=[])

            # 2.7 构建model并得到loss
            model = get_model(config['model_name'])(
                num_classes=NUM_CLASSES,
                box_encoding_len=BOX_ENCODING_LEN,
                mode='train',
                **config['model_kwargs']
            )

            # 传入 t_edges_weight_list 到 predict:
            t_logits, t_pred_box = model.predict(
                t_initial_vertex_features,
                t_vertex_coord_list,
                t_keypoint_indices_list,
                t_edges_list=t_edges_list,
                t_edges_weight_list=t_edges_weight_list,  # 新增
                is_training=t_is_training
            )

            t_probs = model.postprocess(t_logits)
            t_predictions = tf.argmax(t_probs, axis=-1, output_type=tf.int32)

            t_loss_dict = model.loss(
                t_logits,
                t_class_labels,
                t_pred_box,
                t_encoded_gt_boxes,
                t_valid_gt_boxes,
                **config['loss']
            )
            t_cls_loss = t_loss_dict['cls_loss']
            t_loc_loss = t_loss_dict['loc_loss']
            t_reg_loss = t_loss_dict['reg_loss']
            t_num_endpoint = t_loss_dict['num_endpoint']
            t_num_valid_endpoint = t_loss_dict['num_valid_endpoint']
            t_classwise_loc_loss = t_loss_dict['classwise_loc_loss']
            t_total_loss = t_cls_loss + t_loc_loss + t_reg_loss

            # 收集
            input_tensor_sets.append({
                't_initial_vertex_features': t_initial_vertex_features,
                't_vertex_coord_list': t_vertex_coord_list,
                't_edges_list': t_edges_list,
                't_edges_weight_list': t_edges_weight_list,  # 新增
                't_keypoint_indices_list': t_keypoint_indices_list,
                't_class_labels': t_class_labels,
                't_encoded_gt_boxes': t_encoded_gt_boxes,
                't_valid_gt_boxes': t_valid_gt_boxes,
                't_is_training': t_is_training,
                't_logits': t_logits,
                't_pred_box': t_pred_box,
                't_probs': t_probs,
                't_predictions': t_predictions,
                't_cls_loss': t_cls_loss,
                't_loc_loss': t_loc_loss,
                't_reg_loss': t_reg_loss,
                't_num_endpoint': t_num_endpoint,
                't_num_valid_endpoint': t_num_valid_endpoint,
                't_classwise_loc_loss': t_classwise_loc_loss,
                't_total_loss': t_total_loss
            })

# unify copies (如原代码)
if 'unify_copies' in train_config and train_config['unify_copies']:
    print('Set to unify copies in different GPU as if it is a single copy')
    total_num_endpoints = tf.reduce_sum(
        [t['t_num_endpoint'] for t in input_tensor_sets])
    total_num_valid_endpoints = tf.reduce_sum(
        [t['t_num_valid_endpoint'] for t in input_tensor_sets])
    for ti in range(len(input_tensor_sets)):
        weight = tf.div_no_nan(
            tf.cast(len(input_tensor_sets)*input_tensor_sets[ti]['t_num_endpoint'], tf.float32),
            tf.cast(total_num_endpoints, tf.float32))
        valid_weight = tf.div_no_nan(
            tf.cast(len(input_tensor_sets)*input_tensor_sets[ti]['t_num_valid_endpoint'], tf.float32),
            tf.cast(total_num_valid_endpoints, tf.float32))
        input_tensor_sets[ti]['t_cls_loss'] *= weight
        input_tensor_sets[ti]['t_loc_loss'] *= valid_weight
        input_tensor_sets[ti]['t_total_loss'] = \
            input_tensor_sets[ti]['t_cls_loss'] + \
            input_tensor_sets[ti]['t_loc_loss'] + \
            input_tensor_sets[ti]['t_reg_loss']

t_cls_loss_cross_gpu = tf.reduce_mean([t['t_cls_loss'] for t in input_tensor_sets])
t_loc_loss_cross_gpu = tf.reduce_mean([t['t_loc_loss'] for t in input_tensor_sets])
t_reg_loss_cross_gpu = tf.reduce_mean([t['t_reg_loss'] for t in input_tensor_sets])
t_total_loss_cross_gpu = tf.reduce_mean([t['t_total_loss'] for t in input_tensor_sets])

t_class_labels = input_tensor_sets[0]['t_class_labels']
t_predictions = input_tensor_sets[0]['t_predictions']
t_probs = input_tensor_sets[0]['t_probs']

# 准备metrics
t_classwise_loc_loss_update_ops = {}
for class_idx in range(NUM_CLASSES):
    for bi in range(BOX_ENCODING_LEN):
        classwise_loc_loss_ind = tf.reduce_sum(
            [input_tensor_sets[gi]['t_classwise_loc_loss'][class_idx][bi]
             for gi in range(len(input_tensor_sets))]
        )
        t_mean_loss, t_mean_loss_op = tf.metrics.mean(
            classwise_loc_loss_ind,
            name=('loc_loss_cls_%d_box_%d' % (class_idx, bi))
        )
        t_classwise_loc_loss_update_ops[('loc_loss_cls_%d_box_%d' % (class_idx, bi))] = t_mean_loss_op

    classwise_loc_loss = tf.reduce_sum(
        [input_tensor_sets[gi]['t_classwise_loc_loss'][class_idx]
         for gi in range(len(input_tensor_sets))]
    )
    t_mean_loss, t_mean_loss_op = tf.metrics.mean(
        classwise_loc_loss,
        name=('loc_loss_cls_%d' % class_idx)
    )
    t_classwise_loc_loss_update_ops[('loc_loss_cls_%d' % class_idx)] = t_mean_loss_op

# recall, precision, mAP
t_recall_update_ops = {}
for class_idx in range(NUM_CLASSES):
    t_recall, t_recall_update_op = tf.metrics.recall(
        tf.equal(t_class_labels, tf.constant(class_idx, tf.int32)),
        tf.equal(t_predictions, tf.constant(class_idx, tf.int32)),
        name=('recall_%d' % class_idx)
    )
    t_recall_update_ops[('recall_%d' % class_idx)] = t_recall_update_op

t_precision_update_ops = {}
for class_idx in range(NUM_CLASSES):
    t_precision, t_precision_update_op = tf.metrics.precision(
        tf.equal(t_class_labels, tf.constant(class_idx, tf.int32)),
        tf.equal(t_predictions, tf.constant(class_idx, tf.int32)),
        name=('precision_%d' % class_idx)
    )
    t_precision_update_ops[('precision_%d' % class_idx)] = t_precision_update_op

t_mAP_update_ops = {}
for class_idx in range(NUM_CLASSES):
    t_mAP, t_mAP_update_op = tf.metrics.auc(
        tf.equal(t_class_labels, tf.constant(class_idx, tf.int32)),
        t_probs[:, class_idx],
        num_thresholds=200,
        curve='PR',
        name=('mAP_%d' % class_idx),
        summation_method='careful_interpolation'
    )
    t_mAP_update_ops[('mAP_%d' % class_idx)] = t_mAP_update_op

t_mean_cls_loss, t_mean_cls_loss_op = tf.metrics.mean(
    t_cls_loss_cross_gpu, name='mean_cls_loss')
t_mean_loc_loss, t_mean_loc_loss_op = tf.metrics.mean(
    t_loc_loss_cross_gpu, name='mean_loc_loss')
t_mean_reg_loss, t_mean_reg_loss_op = tf.metrics.mean(
    t_reg_loss_cross_gpu, name='mean_reg_loss')
t_mean_total_loss, t_mean_total_loss_op = tf.metrics.mean(
    t_total_loss_cross_gpu, name='mean_total_loss')

metrics_update_ops = {
    'cls_loss': t_mean_cls_loss_op,
    'loc_loss': t_mean_loc_loss_op,
    'reg_loss': t_mean_reg_loss_op,
    'total_loss': t_mean_total_loss_op,
}
metrics_update_ops.update(t_recall_update_ops)
metrics_update_ops.update(t_precision_update_ops)
metrics_update_ops.update(t_mAP_update_ops)
metrics_update_ops.update(t_classwise_loc_loss_update_ops)

# 优化器
global_step = tf.Variable(0, dtype=tf.int32, trainable=False)
t_learning_rate = tf.train.exponential_decay(
    train_config['initial_lr'],
    global_step,
    train_config['decay_step'],
    train_config['decay_factor'],
    staircase=train_config.get('is_staircase', True))

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)

optimizer_dict = {
    'sgd': tf.train.GradientDescentOptimizer,
    'momentum': tf.train.MomentumOptimizer,
    'rmsprop':  tf.train.RMSPropOptimizer,
    'adam': tf.train.AdamOptimizer,
}
optimizer_kwargs_dict = {
    'sgd': {},
    'momentum': {'momentum': 0.9},
    'rmsprop':  {'momentum': 0.9, 'decay': 0.9, 'epsilon': 1.0},
    'adam': {}
}
optimizer_class = optimizer_dict[train_config['optimizer']]
optimizer_kwargs = optimizer_kwargs_dict[train_config['optimizer']]
if 'optimizer_kwargs' in train_config:
    optimizer_kwargs.update(train_config['optimizer_kwargs'])

optimizer = optimizer_class(t_learning_rate, **optimizer_kwargs)
grads_cross_gpu = []

with tf.control_dependencies(update_ops):
    for gi in range(NUM_GPU):
        with tf.device('/gpu:%d' % gi):
            grads = optimizer.compute_gradients(
                input_tensor_sets[gi]['t_total_loss'])
            grads_cross_gpu.append(grads)

grads_cross_gpu = average_gradients(grads_cross_gpu)
train_op = optimizer.apply_gradients(grads_cross_gpu, global_step=global_step)

fetches = {
    'train_op': train_op,
    'step': global_step,
    'learning_rate': t_learning_rate,
}
fetches.update(metrics_update_ops)

# --------------------------------------------------------------------------
# 3) 数据提供类
# --------------------------------------------------------------------------
class DataProvider(object):
    """This class provides input data to training."""
    def __init__(self, fetch_data, batch_data,
                 load_dataset_to_mem=True,
                 load_dataset_every_N_time=1,
                 capacity=1, num_workers=1, preload_list=[],
                 async_load_rate=1.0, result_pool_limit=10000):
        self._fetch_data = fetch_data
        self._batch_data = batch_data
        self._buffer = {}
        self._results = {}
        self._load_dataset_to_mem = load_dataset_to_mem
        self._load_every_N_time = load_dataset_every_N_time
        self._capacity = capacity
        self._worker_pool = Pool(processes=num_workers)
        self._preload_list = preload_list
        self._async_load_rate = async_load_rate
        self._result_pool_limit = result_pool_limit
        if len(self._preload_list) > 0:
            self.preload(self._preload_list)

    def preload(self, frame_idx_list):
        """async load dataset into memory."""
        for frame_idx in frame_idx_list:
            result = self._worker_pool.apply_async(
                self._fetch_data, (frame_idx,))
            self._results[frame_idx] = result

    def async_load(self, frame_idx):
        """async load a data into memory"""
        if frame_idx in self._results:
            data = self._results[frame_idx].get()
            del self._results[frame_idx]
        else:
            data = self._fetch_data(frame_idx)

        if np.random.random() < self._async_load_rate:
            if len(self._results) < self._result_pool_limit:
                result = self._worker_pool.apply_async(
                    self._fetch_data, (frame_idx,))
                self._results[frame_idx] = result
        return data

    def provide(self, frame_idx):
        if self._load_dataset_to_mem:
            if self._load_every_N_time >= 1:
                extend_frame_idx = frame_idx + \
                    np.random.choice(self._capacity)*NUM_TEST_SAMPLE
                if extend_frame_idx not in self._buffer:
                    data = self.async_load(frame_idx)
                    self._buffer[extend_frame_idx] = (data, 0)
                data, ctr = self._buffer[extend_frame_idx]
                if ctr == self._load_every_N_time:
                    data = self.async_load(frame_idx)
                    self._buffer[extend_frame_idx] = (data, 0)
                data, ctr = self._buffer[extend_frame_idx]
                self._buffer[extend_frame_idx] = (data, ctr+1)
                return data
            else:
                # do not buffer
                return self.async_load(frame_idx)
        else:
            return self._fetch_data(frame_idx)

    def provide_batch(self, frame_idx_list):
        batch_list = []
        for frame_idx in frame_idx_list:
            batch_list.append(self.provide(frame_idx))
        return self._batch_data(batch_list)


data_provider = DataProvider(
    fetch_data,
    batch_data,
    load_dataset_to_mem=train_config['load_dataset_to_mem'],
    load_dataset_every_N_time=train_config['load_dataset_every_N_time'],
    capacity=train_config['capacity'],
    num_workers=train_config['num_load_dataset_workers'],
    preload_list=list(range(NUM_TEST_SAMPLE))
)

# --------------------------------------------------------------------------
# 4) 训练循环
# --------------------------------------------------------------------------
batch_size = train_config.get('batch_size', 1)
print('batch size=', batch_size)
saver = tf.train.Saver()
graph = tf.get_default_graph()
if train_config['gpu_memusage'] < 0:
    gpu_options = tf.GPUOptions(allow_growth=True)
else:
    if train_config['gpu_memusage'] < -10:
        gpu_options = tf.GPUOptions()
    else:
        gpu_options = tf.GPUOptions(
            per_process_gpu_memory_fraction=train_config['gpu_memusage']
        )

batch_ctr = 0
batch_gradient_list = []

with tf.Session(graph=graph,
                config=tf.ConfigProto(
                    allow_soft_placement=True,
                    gpu_options=gpu_options)) as sess:
    sess.run(tf.variables_initializer(tf.global_variables()))
    states = tf.train.get_checkpoint_state(train_config['train_dir'])
    if states is not None:
        print('Restore from checkpoint %s' % states.model_checkpoint_path)
        saver.restore(sess, states.model_checkpoint_path)
        saver.recover_last_checkpoints(states.all_model_checkpoint_paths)
    previous_step = sess.run(global_step)
    local_variables_initializer = tf.variables_initializer(tf.local_variables())

    for epoch_idx in range((previous_step*batch_size)//NUM_TEST_SAMPLE,
                           train_config['max_epoch']):
        sess.run(local_variables_initializer)
        start_time = time.time()
        frame_idx_list = np.random.permutation(NUM_TEST_SAMPLE)

        # 每个 epoch 内部按 batch_size 取
        for batch_idx in range(0, NUM_TEST_SAMPLE - batch_size + 1, batch_size):
            device_batch_size = batch_size // (COPY_PER_GPU*NUM_GPU)
            total_feed_dict = {}

            # 逐 GPU+拷贝 填充 feed_dict
            for gi in range(COPY_PER_GPU*NUM_GPU):
                # 拿这个device的子batch
                batch_frame_idx_list = frame_idx_list[
                    batch_idx + gi*device_batch_size :
                    batch_idx + (gi+1)*device_batch_size
                ]

                (input_v,
                 vertex_coord_list,
                 keypoint_indices_list,
                 edges_list,
                 edges_weight_list,
                 cls_labels,
                 encoded_boxes,
                 valid_boxes) = data_provider.provide_batch(batch_frame_idx_list)

                # 取对应 placeholders
                tens = input_tensor_sets[gi]
                feed_dict = {}

                feed_dict[tens['t_initial_vertex_features']] = input_v
                feed_dict[tens['t_class_labels']] = cls_labels
                feed_dict[tens['t_encoded_gt_boxes']] = encoded_boxes
                feed_dict[tens['t_valid_gt_boxes']] = valid_boxes
                feed_dict[tens['t_is_training']] = True

                # 顶点坐标
                for lv in range(len(vertex_coord_list)):
                    feed_dict[tens['t_vertex_coord_list'][lv]] = vertex_coord_list[lv]

                # edges + edges_weight
                for lv in range(len(edges_list)):
                    feed_dict[tens['t_edges_list'][lv]] = edges_list[lv]
                    feed_dict[tens['t_edges_weight_list'][lv]] = edges_weight_list[lv]

                # keypoint
                for lv in range(len(keypoint_indices_list)):
                    feed_dict[tens['t_keypoint_indices_list'][lv]] = keypoint_indices_list[lv]

                # 合并到 total_feed_dict
                total_feed_dict.update(feed_dict)

            if train_config.get('is_pseudo_batch', False):
                # 若你想多次累加梯度再一起更新, 这里做
                # 仅示例
                tf_gradient = [g for g, v in grads_cross_gpu]
                batch_gradient = sess.run(tf_gradient, feed_dict=total_feed_dict)
                batch_gradient_list.append(batch_gradient)
                # ...
                # (省略) 之后再 apply
            else:
                results = sess.run(fetches, feed_dict=total_feed_dict)

            if 'max_steps' in train_config and train_config['max_steps'] > 0:
                if results['step'] >= train_config['max_steps']:
                    checkpoint_path = os.path.join(
                        train_config['train_dir'],
                        train_config['checkpoint_path']
                    )
                    config_path = os.path.join(
                        train_config['train_dir'],
                        train_config['config_path']
                    )
                    train_config_path = os.path.join(
                        train_config['train_dir'],
                        'train_config'
                    )
                    print('save checkpoint at step %d to %s'
                          % (results['step'], checkpoint_path))
                    saver.save(sess, checkpoint_path,
                               latest_filename='checkpoint',
                               global_step=results['step'])
                    save_config(config_path, config_complete)
                    save_train_config(train_config_path, train_config)
                    raise SystemExit

        print('STEP: %d, epoch_idx: %d, lr: %f, time cost: %f'
              % (results['step'], epoch_idx, results['learning_rate'],
                 time.time() - start_time))
        print('cls:%f, loc:%f, reg:%f, loss: %f'
              % (results['cls_loss'], results['loc_loss'],
                 results['reg_loss'], results['total_loss']))
        for class_idx in range(NUM_CLASSES):
            print('Class_%d: recall=%f, prec=%f, mAP=%f, loc=%f'
                  % (class_idx,
                     results['recall_%d' % class_idx],
                     results['precision_%d' % class_idx],
                     results['mAP_%d' % class_idx],
                     results['loc_loss_cls_%d' % class_idx]))
            print("         x=%.4f y=%.4f z=%.4f l=%.4f h=%.4f w=%.4f y=%.4f"
                  % (results['loc_loss_cls_%d_box_%d' % (class_idx, 0)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 1)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 2)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 3)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 4)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 5)],
                     results['loc_loss_cls_%d_box_%d' % (class_idx, 6)],
                    ))

        # add summaries
        for key in metrics_update_ops:
            write_summary_scale(key, results[key],
                                results['step'],
                                train_config['train_dir'])
        write_summary_scale('learning rate', results['learning_rate'],
                            results['step'], train_config['train_dir'])

        # save checkpoint
        if (epoch_idx + 1) % train_config['save_every_epoch'] == 0:
            checkpoint_path = os.path.join(train_config['train_dir'],
                                           train_config['checkpoint_path'])
            config_path = os.path.join(train_config['train_dir'],
                                       train_config['config_path'])
            train_config_path = os.path.join(train_config['train_dir'],
                                             'train_config')
            print('save checkpoint at step %d to %s'
                  % (epoch_idx, checkpoint_path))
            saver.save(sess, checkpoint_path,
                       latest_filename='checkpoint',
                       global_step=results['step'])
            save_config(config_path, config_complete)
            save_train_config(train_config_path, train_config)

    # 完成所有 epoch, 最后一次保存
    checkpoint_path = os.path.join(
        train_config['train_dir'],
        train_config['checkpoint_path']
    )
    config_path = os.path.join(
        train_config['train_dir'],
        train_config['config_path']
    )
    train_config_path = os.path.join(
        train_config['train_dir'],
        'train_config'
    )
    saver.save(sess, checkpoint_path,
               latest_filename='checkpoint',
               global_step=results['step'])
    save_config(config_path, config_complete)
    save_train_config(train_config_path, train_config)
