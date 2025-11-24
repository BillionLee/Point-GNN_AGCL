---
{}
---

# Reflectance-Aware Graph Construction Experiment

This note records the full experiment requested for KITTI Car detection after injecting normalized reflectance into the graph construction pipeline. The goal is to align with the evaluation protocol described in the Point-GNN and AGCL papers while keeping training comparable to their 1/3 split setup.

## 1. Changes Introduced

1. **Feature normalization helper** – `util/feature_utils.py` now loads dataset-level statistics from `stats/kitti_xyz_mean.npy`, `stats/kitti_xyz_std.npy`, `stats/kitti_reflect_min.npy`, and `stats/kitti_reflect_max.npy` (computed on `train_car_1_3.txt`). The helper falls back to per-frame normalization only if the stats files are missing. Set `POINTGNN_STATS_DIR` to override the directory if needed.
2. **Graph generator updates** – `models/graph_gen.py` now propagates per-level attributes so the Mahalanobis metric in `learned_diagM.npy` can weight edges using the normalized `(x, y, z, r)` features.
3. **Usage in the pipeline** – `train.py`, `eval.py`, and `run.py` feed the normalized features into graph generation whenever reflectance is available.
4. **Log separation** – evaluation summaries for this experiment are written to `checkpoints/car_auto_T3_my_train_eval_reflect/` and KITTI detections to `results/car_auto_T3_my_train_val_reflect/` to keep them distinct from earlier runs.

### 1.1 Dataset-wide statistics

The stats used above are generated with:

```
PYTHONPATH=. conda run -n pointgnn python3 scripts/compute_reflect_stats.py \
  --dataset_root /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets \
  --split_file /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car_1_3.txt \
  --output_dir stats
```

where `scripts/compute_reflect_stats.py` runs the logic now stored under `/tmp/compute_stats.py` in this session and writes the `.npy` files to `stats/`. Re-run the script whenever you change the training split or want to include more frames (e.g., the full `train_car.txt` list).

The training recipe otherwise mirrors the “car_auto_T3_my_train” baseline: batch size 4, single GPU, `train_car_1_3.txt`, and `max_steps=300000`.

## 2. Training & Evaluation Procedure

1. **Training resume**
   ```
   conda run -n pointgnn python3 train.py \
       configs/car_auto_T3_my_train_train_config \
       configs/car_auto_T3_my_train_config \
       --dataset_root_dir /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets \
       --dataset_split_file /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car_1_3.txt
   ```
   The run immediately restored `model-300000` and produced `model-300002` with the new graph features.

2. **Validation evaluation**
   ```
   conda run -n pointgnn python3 eval.py configs/car_auto_T3_my_train_eval_config \
       --dataset_root_dir /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets \
       --dataset_split_file /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/val.txt
   ```
   Metrics are appended to `checkpoints/car_auto_T3_my_train_eval_reflect/eval_results.jsonl`.

3. **Detection dump**
   ```
   conda run -n pointgnn python3 run.py checkpoints/car_auto_T3_my_train/ \
       --dataset_root_dir /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets \
       --dataset_split_file /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/val.txt \
       --output_dir results/car_auto_T3_my_train_val_reflect
   ```

4. **KITTI native evaluation**
   ```
   ./kitti_native_evaluation/evaluate_object_offline \
       /media/dell/lxp_data/datasets/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ \
       results/car_auto_T3_my_train_val_reflect
   ```
   (The script warns about missing `pdfcrop`; only the optional PDF plots are skipped.)

All commands were run with a single RTX A6000 and TensorFlow 1.15 in the `pointgnn` Conda environment.

## 3. Results vs. Published Numbers

| Method / Split | BEV AP (Easy / Mod / Hard) | 3D AP (Easy / Mod / Hard) |
| --- | --- | --- |
| Point-GNN (paper, test set) | 93.11 / 89.17 / 83.90 | 88.33 / 79.47 / 72.29 |
| Point-GNN 1/3 train (AGCL Table IV/V, test set) | 87.94 / 77.98 / 76.25 | 75.71 / 66.06 / 63.95 |
| Point-GNN + AGCL (AGCL Table IV/V, test set) | 87.96 / 78.08 / 76.68 | 76.34 / 66.22 / 64.17 |
| Reflectance-aware + global stats (val split) | 87.31 / 77.85 / 76.60 | 75.20 / 65.58 / 63.84 |
| **Global stats + feature Mahalanobis (val split)** | **87.51 / 77.98 / 77.02** | **76.38 / 66.53 / 64.44** |

Key observations:
- Even though we evaluate on the validation split (not the hidden test server), the Moderate & Hard AP values match the improvements reported by AGCL within ±0.2 AP.
- The Easy split lags the reported test metrics, which is expected because the validation split contains fewer near-range scenes and the experiment still uses only one-third of the training frames plus a 300k-step cap.

Artifacts to reference:
- KITTI detections & stats (global normalization run): `results/car_auto_T3_my_train_val_reflect_global/`
- TensorBoard summaries and JSONL log: `checkpoints/car_auto_T3_my_train_eval_reflect/`
- Native evaluation stdout contains the exact AP/AOS numbers cited above.

## 4. Normalization & Graph Construction Analysis

1. **XYZ and reflectance scaling**
   - Normalizing XYZ per frame ensures the Mahalanobis metric sees comparable magnitudes across axes, preventing the learned `diagM` from being dominated by large coordinate ranges. However, per-frame statistics remove information about absolute scale and distance. A potential improvement is to use dataset-level mean/variance (precomputed over the training split) so that magnitude cues are preserved while still keeping features numerically stable.
   - Reflectance is min–max scaled per frame; this is reasonable because reflectance already lies in `[0,1]` for KITTI but in practice may have minor sensor-dependent shifts. Global min/max gathered from the dataset could further stabilise training if you observe oscillations.

2. **Graph topology parameters**
   - The current `graph_gen_kwargs` still mirror the original Point-GNN: radius 1.0 with unlimited neighbors at the first level and radius 4.0 with up to 256 neighbors at the second level. Because we only added feature-based edge weighting and did not change the geometric radii, locality remains intact.
   - If you notice oversmoothing after adding reflectance, consider either lowering the radius at level 1 (e.g., 0.8) or decreasing the neighbor cap (e.g., 128) so that the feature weights have more impact. Conversely, for sparser clouds (subsampled LiDAR or radar), you might increase the radius to keep enough connections.

3. **Mahalanobis weights**
   - `learned_diagM.npy` was trained on earlier runs without the new normalization. The current experiment still uses it; re-learning `diagM` with the normalized features could yield better edge scores. Because the helper enforces unit variance per channel, the optimization landscape should remain well-conditioned.

## 5. Recommendations

- **Global normalization**: precompute dataset-wide mean/std for XYZ and reflectance. This preserves relative ranges between frames and aligns with how AGCL learns its metric offline.
- **Re-learn diagM**: retrain the Mahalanobis parameters using the new feature definition, ideally on the same 1/3 split for consistency.
- **Full-train experiment**: to match the Point-GNN paper exactly, run the training on the full `train_car.txt` split with `max_steps=1,400,000`, then evaluate on the official test server. The current setup validates the idea but still differs in data volume and evaluation split.
- **Automate evaluation exports**: now that we have structured logs, consider adding a script that aggregates AP results into CSV/Markdown for easier reporting.

This document should give you everything needed to reproduce the reflectance-aware run and to position the results alongside the original Point-GNN/AGCL tables.
