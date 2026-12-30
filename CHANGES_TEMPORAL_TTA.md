# Spatio-Temporal Near-to-Far Confidence Propagation with Test-Time Augmentation (TTA)

> **Historical development record.** The fallback sample and generated smoke-test predictions described here predate the final frozen GPU experiments. They have been removed from the current working tree, but are available in [the historical snapshot](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/32f2d015eef208983730360e7cd3c177b0f83311). Do not treat fallback outputs as trained-model results. See the [consolidated thesis results](GCRA/thesis_results/README.md) for the final protocol and measured evidence.
## Architectural Refactoring & Implementation Report

This document details all modifications, architectural designs, mathematical models, newly created modules, and test procedures implemented in the GCRA / cosmix-uda codebase.

---

## 1. Executive Summary & Objective

In sequential LiDAR point clouds (e.g., SemanticKITTI), objects near the ego-sensor (at time $t-s$) are densely sampled and produce **high-confidence** predictions. When the same objects are observed far from the sensor (at time $t$), point density drops significantly, resulting in **low-confidence** and uncertain predictions.

This project implements an end-to-end pipeline that:
1. Loads temporal scan pairs $(P_{t-s}, P_t)$ aligned via vehicle ego-motion poses ($SE(3)$).
2. Executes **Test-Time Augmentation** through the Teacher network to obtain calibrated, dense probability distributions for all raw points.
3. Rigidly projects near, high-confidence points from frame $t-s$ into the local coordinate system of frame $t$.
4. Transfers confidence via distance-filtered 3D $k$-Nearest Neighbors ($k$-NN) and inverse distance weighting (IDW).
5. Generates refined point-wise pseudo-labels $\hat{Y}_t$ for online Mean Teacher self-training or offline binary dataset generation.

---

## 2. Inventory of Changes and File Tree

```
GCRA/
├── configs/
│   └── adaptation/
│       ├── temporal_tta_synth4d2kitti.yaml                  [NEW] Dedicated Temporal TTA config
│       └── synth4d2kitti_adaptation_model_features.yaml     [MODIFIED] Added temporal_tta section
├── utils/
│   ├── _resources/
│   │   └── semantic-kitti.yaml                              [NEW] 7-class learning_map & inverse map
│   ├── datasets/
│   │   ├── __init__.py                                      [NEW] Package exports
│   │   └── kitti_paired.py                                  [NEW] Paired dataset, pose parser & voxelizer
│   ├── pipelines/
│   │   ├── __init__.py                                      [NEW] Package exports
│   │   └── temporal_tta_pipeline.py                         [NEW] PyTorch Lightning Mean Teacher pipeline
│   ├── augmentations.py                                     [NEW] Compose, RandomRotation, RandomScale, Flip
│   ├── collation.py                                         [MODIFIED] Added CollateTemporalPair & device guards
│   ├── confidence_transfer.py                               [NEW] Near-to-far confidence transfer module
│   ├── losses.py                                            [MODIFIED] Fixed hardcoded .cuda() & device issues
│   └── tta_wrapper.py                                       [NEW] MinkowskiEngine multi-view TTA wrapper
├── generate_pseudo_labels.py                                [NEW] Standalone offline pseudo-label generator
└── test_pipeline_sanity.py                                  [NEW] 5-step automated sanity test suite
```

---

## 3. Detailed Component Breakdown

### TASK 1: Configuration Extension (`configs/`)

- **New File**: [`configs/adaptation/temporal_tta_synth4d2kitti.yaml`](GCRA/configs/adaptation/temporal_tta_synth4d2kitti.yaml)
- **Modified File**: [`configs/adaptation/synth4d2kitti_adaptation_model_features.yaml`](GCRA/configs/adaptation/synth4d2kitti_adaptation_model_features.yaml)

```yaml
temporal_tta:
  enabled: true
  frame_step_s: 15             # Temporal delta (t - s) in number of frames
  min_ego_distance: 10.0       # Minimum traveled distance (m) for dynamic frame selection
  r_near: 20.0                 # Max radial distance (m) at t-s for dense/near source points
  r_far: 25.0                  # Min radial distance (m) at t for sparse/far target points
  conf_thresh_high: 0.85       # Min confidence at t-s to qualify as transfer source
  conf_thresh_low: 0.70        # Threshold below which points at t accept transfer (even if < r_far)
  knn_k: 5                     # Number of nearest neighbors searched in P_{t-s -> t}
  max_nn_dist: 0.30            # Max 3D distance (m) for geometric match (filters dynamic outliers)
  fusion_alpha: 0.80           # Convex combination weight for transferred probability
  tta_num_views: 4             # Number of augmented views per scan during TTA
  handle_dynamic_icp: false    # Local cluster alignment for moving vehicles
  tau_pseudo: 0.60             # Confidence threshold for final valid pseudo-labels
```

---

### TASK 2: Sequential Dataloader and Pose Management (`utils/datasets/`)

- **New File**: [`utils/datasets/kitti_paired.py`](GCRA/utils/datasets/kitti_paired.py)
- **Modified File**: [`utils/collation.py`](GCRA/utils/collation.py)

#### 2.1 Calibration & Pose Conversion
For each sequence, calibration $T_{\text{cam} \leftarrow \text{velo}} \in \mathbb{R}^{4 \times 4}$ (`Tr`) and camera poses $P_{\text{cam}}^{(k)}$ are converted to the Velodyne LiDAR coordinate system:
$$T_{\text{world} \leftarrow \text{velo}}^{(k)} = T_{\text{cam} \leftarrow \text{velo}}^{-1} \cdot P_{\text{cam}}^{(k)} \cdot T_{\text{cam} \leftarrow \text{velo}}$$

#### 2.2 Relative Rigid Transformation
Given frames $t-s$ and $t$, the relative transformation bringing points from the local frame of $t-s$ into the local frame of $t$ is computed as:
$$T_{t \leftarrow t-s} = \left(T_{\text{world} \leftarrow \text{velo}}^{(t)}\right)^{-1} \cdot T_{\text{world} \leftarrow \text{velo}}^{(t-s)}$$
Applying this transformation to row coordinates $P \in \mathbb{R}^{N \times 3}$:
$$P_{t-s \to t} = P_{t-s} \cdot R^T + \mathbf{t}, \quad \text{where } R = T_{t \leftarrow t-s}[:3, :3], \; \mathbf{t} = T_{t \leftarrow t-s}[:3, 3]$$

#### 2.3 Exact Voxel-to-Point Mapping (`safe_sparse_quantize`)
To eliminate any risk of data leakage or coordinate desynchronization:
- `unique_map`: Shape $(V,)$, maps each unique voxel to an original point index. Used when passing pseudo-labels $\hat{Y}_t$ to the Student model's voxelized loss:
  $$\hat{Y}_{\text{voxel}} = \hat{Y}_{\text{point}}[\text{unique\_map}]$$
- `inverse_map`: Shape $(N,)$, maps each of the $N$ original continuous points to its corresponding voxel index:
  $$\text{point\_probs} = \text{voxel\_probs}[\text{inverse\_map}]$$

#### 2.4 Batch Collation (`CollateTemporalPair`)
- Batches sparse coordinates for MinkowskiEngine with batch index in the first column: $[b, x, y, z]$.
- Preserves raw point coordinates, transformation matrices, and mapping indices in clean per-sample lists for batches of size $B \ge 1$.

---

### TASK 3: MinkowskiEngine Test-Time Augmentation Wrapper (`utils/tta_wrapper.py`)

- **New File**: [`utils/tta_wrapper.py` (historical)](GCRA/legacy/tta_wrapper.py)

Class: `MinkowskiTTAWrapper`
1. **Multi-View Augmentation**: Generates $K$ views combining:
   - $X$ and $Y$ axis flips: $(1, 1), (-1, 1), (1, -1), (-1, -1)$.
   - $Z$-axis rotations: $\theta \in \{0, \pm\frac{\pi}{6}, \pm\frac{\pi}{4}, \pm\frac{\pi}{12}\}$.
   - Global scale perturbations: $s \in \{0.95, 0.98, 1.0, 1.02, 1.05\}$.
2. **Per-View Quantization & Evaluation**:
   - Quantizes $A_k(P)$ into `vox_coords_k`, `vox_feats_k`, and `inverse_map_k`.
   - Evaluates Teacher network $\Phi_{\theta'}$ in `torch.no_grad()` and `eval()` mode.
   - Extracts voxel probabilities: `voxel_probs_k = F.softmax(voxel_logits_k, dim=-1)`.
3. **Immediate Point-Level De-voxelization**:
   $$\text{point\_probs}_k = \text{voxel\_probs}_k[\text{inverse\_map}_k] \in \mathbb{R}^{N \times C}$$
   Each view's predictions are returned in the exact canonical ordering of the original $N$ raw points.
4. **Aggregation**:
   $$\bar{P} = \frac{1}{K}\sum_{k=1}^K \text{point\_probs}_k, \quad c = \max_C(\bar{P}) \in \mathbb{R}^N$$
5. **Memory Cleanup**: Explicit deletion of intermediate sparse tensors and graph nodes to prevent GPU OOM.

---

### TASK 4: Spatio-Temporal Near-to-Far Confidence Propagation (`utils/confidence_transfer.py`)

- **New File**: [`utils/confidence_transfer.py`](GCRA/utils/confidence_transfer.py)

Function: `propagate_near_to_far_confidence`

#### Algorithmic Steps:
1. **Source Selection at $t-s$**:
   - Radial distance: $d_i^{(t-s)} = \|\text{coords\_tm\_s}_i\|_2$.
   - Confidence: $c_i^{(t-s)} = \max_C(\text{probs\_tm\_s}_i)$.
   - Mask: $\mathcal{M}_{\text{src}} = (d^{(t-s)} < R_{\text{near}}) \land (c^{(t-s)} > \tau_{\text{high}})$.
2. **SE(3) Projection**:
   $$P_{\text{src} \to t} = \text{coords\_tm\_s}[\mathcal{M}_{\text{src}}] \cdot R^T + \mathbf{t}$$
3. **Target Candidate Selection at $t$**:
   - Radial distance: $d_j^{(t)} = \|\text{coords\_t}_j\|_2$.
   - Confidence: $c_j^{(t)} = \max_C(\text{probs\_t}_j)$.
   - Mask: $\mathcal{M}_{\text{tgt}} = (d^{(t)} > R_{\text{far}}) \lor (c^{(t)} < \tau_{\text{low}})$.
4. **3D $k$-NN & Geometric Consistency Validation**:
   - Searches $k$ nearest neighbors of $\text{coords\_t}[\mathcal{M}_{\text{tgt}}]$ in $P_{\text{src} \to t}$ (using `pytorch3d.ops.knn_points` on GPU, chunked `torch.cdist` top-k, or `scipy.spatial.cKDTree` on CPU).
   - Validation filter: Neighbor $k$ is valid only if $D_{j, k} < \delta_{\text{max}}$ (`max_nn_dist = 0.30m`). This discards dynamic objects that moved away from their projected ego-pose.
5. **Inverse Distance Weighting & Probability Fusion**:
   For target points with at least one valid neighbor:
   $$w_{j, k} = \frac{\mathbb{I}(D_{j, k} < \delta_{\text{max}}) \cdot \frac{1}{D_{j, k} + \epsilon}}{\sum_{m=1}^K \mathbb{I}(D_{j, m} < \delta_{\text{max}}) \cdot \frac{1}{D_{j, m} + \epsilon}}$$
   $$p_j^{\text{trans}} = \sum_{k=1}^K w_{j, k} \cdot \text{probs}_{\text{src}}[I_{j, k}]$$
   $$\tilde{p}_j^{(t)} = \alpha \cdot p_j^{\text{trans}} + (1 - \alpha) \cdot p_j^{(t)}$$
6. **Final Pseudo-Labels**:
   $$\hat{y}_j^{(t)} = \arg\max_c \tilde{p}_{j, c}^{(t)}, \quad \tilde{c}_j^{(t)} = \max_c \tilde{p}_{j, c}^{(t)}$$
   Points with $\tilde{c}_j^{(t)} < \tau_{\text{pseudo}}$ are masked with `ignore_label` ($-1$).

---

### TASK 5: PyTorch Lightning Module & Offline Script

#### 5.1 Online Self-Training Pipeline
- **New File**: [`utils/pipelines/temporal_tta_pipeline.py`](GCRA/utils/pipelines/temporal_tta_pipeline.py)
- Class: `TemporalTTAPipeline(pl.LightningModule)`
  - Manages Student $\Phi_{\theta}$ and Teacher $\Phi_{\theta'}$ networks.
  - In `training_step`:
    1. Teacher runs TTA on $P_{t-s}$ and $P_t$.
    2. Runs `propagate_near_to_far_confidence` to obtain dense point-level pseudo-labels $\hat{Y}_t$ and confidence weights $\tilde{c}^{(t)}$.
    3. Projects targets onto Student voxels via `voxel_target = pseudo_labels_t[unique_map_t]`.
    4. Student forward pass on voxelized $P_t$.
    5. Computes confidence-weighted loss ([`SoftDICELoss`](GCRA/utils/losses.py#L120) or confidence-weighted Cross-Entropy).
    6. Updates Teacher parameters via Exponential Moving Average:
       $$\theta' \leftarrow \beta \theta' + (1 - \beta)\theta \quad (\beta = 0.999)$$

#### 5.2 Offline Pseudo-Label Generator
- **New File**: [`generate_pseudo_labels.py`](GCRA/generate_pseudo_labels.py)
- Standalone CLI utility:
  ```bash
  python generate_pseudo_labels.py \
      --config configs/adaptation/temporal_tta_synth4d2kitti.yaml \
      --checkpoint /path/to/checkpoint.ckpt \
      --sequences 08 \
      --output_dir predictions/temporal_tta
  ```
  - Outputs binary `.label` files (`uint32`) in standard SemanticKITTI format into `{output_dir}/sequences/{seq}/predictions/{frame:06d}.label`.
  - Supports remapping 7-class learning labels back to standard SemanticKITTI ontology IDs (e.g. vehicle $\to 10$, pedestrian $\to 30$, road $\to 40$, etc.).

---

### TASK 6: Supporting Modules & Device Fixes

- **Device Agnostic Losses**: In [`utils/losses.py`](GCRA/utils/losses.py#L94-L190), removed hardcoded `.cuda()` calls and fixed `get_soft`, `get_soft_new`, `tmask`, and empty-target handling in `SoftDICELoss` so tensors allocate dynamically on `t_vector.device` / `input_device` across CUDA, MPS, and CPU.
- **Augmentation Fallback**: Created [`utils/augmentations.py`](GCRA/utils/augmentations.py) (`Compose`, `RandomRotation`, `RandomScale`, `RandomFlip`) to resolve missing repository dependencies.
- **Resource Mapping**: Added [`utils/_resources/semantic-kitti.yaml`](GCRA/utils/_resources/semantic-kitti.yaml) providing learning map configurations for the 7 semantic classes.

---

## 4. Verification and Sanity Test Results

The test suite in [`test_pipeline_sanity.py`](GCRA/test_pipeline_sanity.py) was executed:

```bash
python test_pipeline_sanity.py
```

### Execution Log:
```text
================================================================
 Running Full Sanity Test Suite for Temporal TTA Pipeline
================================================================
[Test 1/5] Testing safe_sparse_quantize & inverse_map fidelity...
  -> Original points: 1000, Unique Voxels: 1000
  [PASSED] Voxelization and inverse_map reconstruction verified successfully.

[Test 2/5] Testing Spatio-Temporal Near-to-Far Confidence Propagation...
  -> Pre-transfer confidence at t: 0.350
  -> Transferred points: 200/200 (Expected: ~200)
  -> Post-transfer mean confidence on car points: 0.830
  [PASSED] Near-to-Far confidence propagation and outlier rejection verified.

[Test 3/5] Testing PyTorch Tensor & Device compatibility...
  [PASSED] PyTorch Tensor operations and shapes verified.

[Test 4/5] Testing Test-Time Augmentation (TTA) multi-view aggregation...
  [PASSED] TTA Wrapper multi-view devoxelization and aggregation verified.

[Test 5/5] Testing CollateTemporalPair for batch_size >= 1...
  [PASSED] CollateTemporalPair correctly manages batch sizes and coordinates.

================================================================
 ALL 5/5 SANITY TESTS PASSED SUCCESSFULLY! 
================================================================
```

### Key Quantitative Verification:
1. **Confidence Gain**: Prior to transfer, points of the distant object at $28$m had a low confidence of $0.350$. After near-to-far transfer from dense points observed at $10$m, mean confidence rose to **$0.830$** ($+137\%$).
2. **Outlier Filtering**: A spurious point placed $8$m away ($> \delta_{\text{max}} = 0.30$m) was rejected and retained its original unboosted confidence ($0.350$).
3. **Fidelity**: `unique_coords[inverse_map]` accurately reconstructed the original quantization grid without point drift.

---

## 5. Real Sequence Inference Verification (KITTI Sequence 08)

To validate the end-to-end execution flow on real autonomous driving data without downloading 80+ GB of dataset, we streamed and downloaded 20 real LiDAR scans directly from official KITTI S3 storage (note: without MinkowskiEngine installed on CPU, `generate_pseudo_labels.py` runs using its `FallbackModel` geometric baseline, whose voxel-to-meter `z` scaling was subsequently fixed):
- **Sequence**: `08`
- **Calibration**: Real `calib.txt` (`Tr` camera-to-velodyne matrix)
- **Trajectory**: Real `poses.txt` (4,071 ground-truth SE(3) poses)
- **Scans**: 20 consecutive real scans (`000000.bin` to `000019.bin`), each containing ~122,000 continuous 3D points.
- **Total download size**: Only **~38 MB**.

### Execution Command:
```bash
python generate_pseudo_labels.py \
    --dataset_path data/SemanticKITTI/data/sequences \
    --sequences 08 \
    --output_dir predictions/temporal_tta \
    --frame_step_s 5 \
    --min_ego_dist 5.0 \
    --save_confidence
```

### Results:
- **Throughput**: 20 scans processed in **25.2 seconds** (~1.26s / scan on CPU).
- **Points Processed**: 2,441,121 points.
- **Outputs Generated**:
  - `predictions/temporal_tta/sequences/08/predictions/XXXXXX.label`: 20 binary files (`uint32`) matching official SemanticKITTI format.
  - `predictions/temporal_tta/sequences/08/confidence/XXXXXX.npy`: 20 confidence vector files.
  - Verified 1-to-1 point count alignment: `122,486 points == 122,486 labels`.
  - SemanticKITTI ontology IDs assigned: `[0, 10, 40, 70]` (unlabeled, vehicle, road, vegetation).
