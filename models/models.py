"""This file implements models for object detection. """

from functools import partial
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import tf_slim as slim

from models.loss import focal_loss_sigmoid, focal_loss_softmax
from models import gnn

regularizer_dict = {
    'l2': slim.l2_regularizer,
    'l1': slim.l1_regularizer,
    'l1_l2': slim.l1_l2_regularizer,
}

class MultiLayerFastLocalGraphModelV2(object):
    """General multiple layer GNN model. The graphs are generated outside this
    model and then fed into this model. This model applies a list of layers
    sequentially, while each layer chooses the graph they operate on.
    """

    def __init__(self, num_classes, box_encoding_len,
                 regularizer_type=None,
                 regularizer_kwargs=None,
                 layer_configs=None,
                 mode=None):
        """
        Args:
            num_classes: int, number of object classes.
            box_encoding_len: int, length of encoded bounding box.
            regularizer_type: string, one of 'l2','l1','l1_l2' or None.
            regularizer_kwargs: dict, arguments passed to the chosen regularizer.
            layer_configs: a list of layer configurations (dicts).
            mode: string, in ['train', 'eval', 'test'].
        """
        self.num_classes = num_classes
        self.box_encoding_len = box_encoding_len

        if regularizer_type is None:
            assert regularizer_kwargs is None, 'No regularizer => no kwargs'
            self._regularizer = None
        else:
            self._regularizer = regularizer_dict[regularizer_type](
                **regularizer_kwargs)

        self._layer_configs = layer_configs

        # Default layer types
        self._default_layers_type = {
            'scatter_max_point_set_pooling': gnn.PointSetPooling(
                point_feature_fn=gnn.multi_layer_neural_network_fn,
                aggregation_fn=gnn.graph_scatter_max_fn,
                output_fn=gnn.multi_layer_neural_network_fn
            ),
            'scatter_max_graph_auto_center_net': gnn.GraphNetAutoCenter(
                edge_feature_fn=gnn.multi_layer_neural_network_fn,
                aggregation_fn=gnn.graph_scatter_max_fn,
                update_fn=gnn.multi_layer_neural_network_fn,
                auto_offset_fn=gnn.multi_layer_neural_network_fn
            ),
            'classaware_predictor': gnn.ClassAwarePredictor(
                cls_fn=partial(gnn.multi_layer_fc_fn, Ks=(64,), num_layer=2),
                loc_fn=partial(gnn.multi_layer_fc_fn, Ks=(64, 64,), num_layer=3)
            ),
            'classaware_predictor_128': gnn.ClassAwarePredictor(
                cls_fn=partial(gnn.multi_layer_fc_fn, Ks=(128,), num_layer=2),
                loc_fn=partial(gnn.multi_layer_fc_fn, Ks=(128,128), num_layer=3)
            ),
            'classaware_separated_predictor': gnn.ClassAwareSeparatedPredictor(
                cls_fn=partial(gnn.multi_layer_fc_fn, Ks=(64,), num_layer=2),
                loc_fn=partial(gnn.multi_layer_fc_fn, Ks=(64,64,), num_layer=3)
            ),
        }
        assert mode in ['train', 'eval', 'test'], 'Unsupported mode'
        self._mode = mode

    def predict(self,
                t_initial_vertex_features,
                t_vertex_coord_list,
                t_keypoint_indices_list,
                t_edges_list,
                t_edges_weight_list=None,
                # ^^^ 新增: 每层边的权重 [E,], 与 t_edges_list 对应
                is_training=False):
        """
        Predict objects with initial vertex features and a list of graphs.
        The model applies layers sequentially, each layer chooses the graph
        it operates on.

        Args:
            t_initial_vertex_features: [N, M] float tensor, the initial features
                of N vertices (e.g., intensity).
            t_vertex_coord_list: list of [Ni, 3] float tensors, the coordinates
                for each graph level.
            t_keypoint_indices_list: list of [Nj, 1] int tensors or None. For
                a pooling layer, it indicates which vertices are kept.
            t_edges_list: list of [Ki, 2] int tensors, edges for each graph.
            t_edges_weight_list: list of [Ki] float tensors or None. If not None,
                each item is w_{i,j} for that edge. Must match t_edges_list in
                length.
            is_training: boolean, if True, batch_norm etc are in training mode.

        Returns:
            logits: [N_output, num_classes] float tensor, classification logits
            box_encodings: [N_output, num_classes, box_encoding_len] float tensor
        """

        with slim.arg_scope([slim.batch_norm], is_training=is_training), \
             slim.arg_scope([slim.fully_connected],
                            weights_regularizer=self._regularizer):

            # tfeatures 是在各层间传递的顶点特征
            tfeatures = t_initial_vertex_features

            # 逐层执行
            for idx in range(len(self._layer_configs) - 1):
                layer_config = self._layer_configs[idx]
                layer_scope = layer_config['scope']
                layer_type = layer_config['type']
                layer_kwargs = layer_config['kwargs']
                graph_level = layer_config['graph_level']

                # 取本层图的顶点坐标、keypoint(可选)、边索引
                t_vertex_coordinates = t_vertex_coord_list[graph_level]
                t_keypoint_indices = t_keypoint_indices_list[graph_level]
                t_edges = t_edges_list[graph_level]

                # 如果用户传了 edges_weight_list, 取相应的
                if (t_edges_weight_list is not None
                    and len(t_edges_weight_list) > graph_level):
                    t_weights = t_edges_weight_list[graph_level]
                else:
                    t_weights = None

                # 选定layer的GNN实现
                flgn = self._default_layers_type[layer_type]

                print('@ level %d Graph, Add layer: %s, type: %s'
                      % (graph_level, layer_scope, layer_type))

                with tf.variable_scope(layer_scope, reuse=tf.AUTO_REUSE):
                    # 如果你想让 layer 用到 t_weights，需要在 flgn.apply_regular() 中支持
                    # 例如 flgn.apply_regular(tfeatures, t_vertex_coordinates, t_keypoint_indices,
                    #                         t_edges, edge_weights=t_weights, **layer_kwargs)
                    # 这取决于 gnn.Xxx 类如何定义
                    tfeatures = flgn.apply_regular(
                        tfeatures,
                        t_vertex_coordinates,
                        t_keypoint_indices,
                        t_edges,
                        edge_weights=t_weights,
                        **layer_kwargs
                    )

                print('Feature Dim:' + str(tfeatures.shape[-1]))

            # 最后一层是 predictor
            predictor_config = self._layer_configs[-1]
            predictor_type = predictor_config['type']
            assert predictor_type in [
                'classaware_predictor',
                'classaware_predictor_128',
                'classaware_separated_predictor'
            ], "The last layer must be a known predictor type"

            predictor = self._default_layers_type[predictor_type]
            print('Final Feature Dim:' + str(tfeatures.shape[-1]))

            with tf.variable_scope(predictor_config['scope'], reuse=tf.AUTO_REUSE):
                logits, box_encodings = predictor.apply_regular(
                    tfeatures,
                    num_classes=self.num_classes,
                    box_encoding_len=self.box_encoding_len,
                    **predictor_config['kwargs']
                )
                print("Prediction %d classes" % self.num_classes)

        return logits, box_encodings

    def postprocess(self, logits):
        """Convert logits -> probability."""
        prob = tf.nn.softmax(logits, axis=-1)
        return prob

    def loss(self,
             logits,       # [N, num_classes]
             labels,       # [N, 1]
             pred_box,     # [N, num_classes, box_encoding_len]
             gt_box,       # [N, 1, box_encoding_len]
             valid_box,    # [N, 1, 1]
             cls_loss_type='focal_sigmoid',
             cls_loss_kwargs={},
             loc_loss_type='huber_loss',
             loc_loss_kwargs={},
             loc_loss_weight=1.0,
             cls_loss_weight=1.0):
        """
        Compute classification + localization loss.

        Args:
            logits: [N, num_classes] float tensor
            labels: [N, 1] int, class labels
            pred_box: [N, num_classes, box_encoding_len]
            gt_box: [N, 1, box_encoding_len]
            valid_box: [N, 1, 1] float, indicates if box is valid
            cls_loss_type: e.g. 'softmax', 'focal_sigmoid', ...
            loc_loss_type: e.g. 'huber_loss'
            loc_loss_weight, cls_loss_weight: float
        Returns:
            dict: {'cls_loss', 'loc_loss', 'reg_loss',
                   'num_endpoint', 'num_valid_endpoint',
                   'classwise_loc_loss' (optional)}
        """
        # handle dict config
        if isinstance(loc_loss_weight, dict):
            loc_loss_weight = loc_loss_weight[self._mode]
        if isinstance(cls_loss_weight, dict):
            cls_loss_weight = cls_loss_weight[self._mode]
        if isinstance(cls_loss_type, dict):
            cls_loss_type = cls_loss_type[self._mode]
            cls_loss_kwargs = cls_loss_kwargs[self._mode]
        if isinstance(loc_loss_type, dict):
            loc_loss_type = loc_loss_type[self._mode]
            loc_loss_kwargs = loc_loss_kwargs[self._mode]

        loss_dict = {}
        assert cls_loss_type in ['softmax', 'top_k_softmax',
                                 'focal_sigmoid', 'focal_softmax']

        # Classification loss
        if cls_loss_type == 'softmax':
            point_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=tf.squeeze(labels, axis=1),
                logits=logits
            )
            num_endpoint = tf.shape(point_loss)[0]

        elif cls_loss_type == 'focal_sigmoid':
            point_loss = focal_loss_sigmoid(labels, logits, **cls_loss_kwargs)
            num_endpoint = tf.shape(point_loss)[0]

        elif cls_loss_type == 'focal_softmax':
            point_loss = focal_loss_softmax(labels, logits, **cls_loss_kwargs)
            num_endpoint = tf.shape(point_loss)[0]

        elif cls_loss_type == 'top_k_softmax':
            point_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=tf.squeeze(labels, axis=1),
                logits=logits
            )
            num_endpoint = tf.shape(point_loss)[0]
            k = cls_loss_kwargs['k']
            top_k_cls_loss, _ = tf.math.top_k(point_loss, k=k, sorted=True)
            point_loss = top_k_cls_loss

        cls_loss = cls_loss_weight * tf.reduce_mean(point_loss)

        # Localization loss
        batch_idx = tf.range(tf.shape(pred_box)[0])
        batch_idx = tf.expand_dims(batch_idx, axis=1)
        batch_idx = tf.concat([batch_idx, labels], axis=1)  # gather [N,1]
        # gather predicted boxes for the label
        pred_box = tf.gather_nd(pred_box, batch_idx)
        pred_box = tf.expand_dims(pred_box, axis=1)  # shape [N,1,box_enc_len]

        if loc_loss_type == 'huber_loss':
            all_loc_loss = loc_loss_weight*tf.losses.huber_loss(
                gt_box,
                pred_box,
                delta=1.0,
                weights=valid_box,
                reduction=tf.losses.Reduction.NONE)
            # shape [N,1,box_enc_len], we reduce it below
            all_loc_loss = tf.squeeze(all_loc_loss, axis=1)

            if 'classwise_loc_loss_weight' in loc_loss_kwargs and self._mode=='train':
                classwise_loc_loss_weight = loc_loss_kwargs['classwise_loc_loss_weight']
                classwise_loc_loss_weight = tf.gather(classwise_loc_loss_weight, labels)
                all_loc_loss = all_loc_loss * classwise_loc_loss_weight

            num_valid_endpoint = tf.reduce_sum(valid_box)
            mean_loc_loss = tf.reduce_mean(all_loc_loss, axis=1)
            loc_loss = tf.div_no_nan(tf.reduce_sum(mean_loc_loss), num_valid_endpoint)

            # classwise
            classwise_loc_loss = []
            for class_idx in range(self.num_classes):
                class_mask = tf.where(tf.equal(tf.squeeze(labels, axis=1),
                                    tf.constant(class_idx, tf.int32)))
                l = tf.reduce_sum(tf.gather(all_loc_loss, class_mask), axis=0)
                l = tf.squeeze(l, axis=0)
                is_nan_mask = tf.is_nan(l)
                l = tf.where(is_nan_mask, tf.zeros_like(l), l)
                classwise_loc_loss.append(l)
            loss_dict['classwise_loc_loss'] = classwise_loc_loss

        elif loc_loss_type == 'top_k_huber_loss':
            k = loc_loss_kwargs['k']
            all_loc_loss = loc_loss_weight*tf.losses.huber_loss(
                gt_box,
                pred_box,
                delta=1.0,
                weights=valid_box,
                reduction=tf.losses.Reduction.NONE)
            all_loc_loss = tf.squeeze(all_loc_loss, axis=1)

            if 'classwise_loc_loss_weight' in loc_loss_kwargs and self._mode=='train':
                classwise_loc_loss_weight = loc_loss_kwargs['classwise_loc_loss_weight']
                classwise_loc_loss_weight = tf.gather(classwise_loc_loss_weight, labels)
                all_loc_loss = all_loc_loss * classwise_loc_loss_weight

            loc_loss = tf.reduce_mean(all_loc_loss, axis=1)
            top_k_loc_loss, top_k_indices = tf.math.top_k(loc_loss, k=k, sorted=True)
            valid_box_squeeze = tf.squeeze(valid_box, axis=[1,2])
            top_k_valid_box = tf.gather(valid_box_squeeze, top_k_indices)
            num_valid_endpoint = tf.reduce_sum(top_k_valid_box)
            loc_loss = tf.div_no_nan(tf.reduce_sum(top_k_loc_loss), num_valid_endpoint)

            top_k_labels = tf.gather(labels, top_k_indices)
            all_top_k_loc_loss = tf.gather(all_loc_loss, top_k_indices)

            classwise_loc_loss = []
            for class_idx in range(self.num_classes):
                class_mask = tf.where(tf.equal(tf.squeeze(top_k_labels),
                                    tf.constant(class_idx, tf.int32)))
                l = tf.reduce_sum(tf.gather(all_top_k_loc_loss, class_mask), axis=0)
                l = tf.squeeze(l, axis=0)
                is_nan_mask = tf.is_nan(l)
                l = tf.where(is_nan_mask, tf.zeros_like(l), l)
                classwise_loc_loss.append(l)
            loss_dict['classwise_loc_loss'] = classwise_loc_loss

        # regularization loss
        with tf.control_dependencies([tf.assert_equal(tf.is_nan(loc_loss), False)]):
            reg_loss = tf.reduce_sum(tf.losses.get_regularization_losses())

        loss_dict.update({
            'cls_loss': cls_loss,
            'loc_loss': loc_loss,
            'reg_loss': reg_loss,
            'num_endpoint': tf.shape(logits)[0],
            'num_valid_endpoint': tf.reduce_sum(valid_box)
        })
        return loss_dict


def get_model(model_name):
    """Fetch a model class by name."""
    model_map = {
        'multi_layer_fast_local_graph_model_v2': MultiLayerFastLocalGraphModelV2,
    }
    return model_map[model_name]
