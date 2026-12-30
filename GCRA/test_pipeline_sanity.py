import os
import sys
import numpy as np

# Ensure project root is in python path
WORKSPACE_ROOT = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from utils.datasets.kitti_paired import safe_sparse_quantize
from utils.confidence_transfer import propagate_near_to_far_confidence
from utils.collation import CollateTemporalPair
from utils.single_view import SingleViewInference


def test_voxelization_inverse_map():
    print("[Test 1/5] Testing safe_sparse_quantize & inverse_map fidelity...")
    N = 1000
    np.random.seed(42)
    raw_coords = np.random.uniform(-30, 30, size=(N, 3)).astype(np.float32)
    raw_feats = np.random.uniform(0, 1, size=(N, 1)).astype(np.float32)
    voxel_size = 0.05

    vox_coords, vox_feats, _, unique_map, inverse_map = safe_sparse_quantize(
        raw_coords, raw_feats, voxel_size=voxel_size
    )

    V = vox_coords.shape[0]
    print(f"  -> Original points: {N}, Unique Voxels: {V}")
    assert V <= N, f"Unique voxels {V} should be <= total points {N}"
    assert len(unique_map) == V, f"unique_map length {len(unique_map)} must equal {V}"
    assert len(inverse_map) == N, f"inverse_map length {len(inverse_map)} must equal {N}"

    # Verify that mapping voxels back via inverse_map reconstructs original grid coords
    expected_grid = np.floor(raw_coords / voxel_size).astype(np.int32)
    reconstructed_grid = vox_coords[inverse_map]
    if torch is not None and isinstance(reconstructed_grid, torch.Tensor):
        reconstructed_grid = reconstructed_grid.cpu().numpy()
    assert np.all(reconstructed_grid == expected_grid), "Voxel reconstruction mismatch!"
    print("  [PASSED] Voxelization and inverse_map reconstruction verified successfully.")


def test_ego_motion_and_confidence_propagation():
    print("\n[Test 2/5] Testing Spatio-Temporal Near-to-Far Confidence Propagation...")
    # Scenario:
    # At t-s: Ego sensor is at (0, 0, 0).
    # Static car is at world (X=10.0, Y=2.0, Z=0.0).
    # Distance at t-s: sqrt(10^2 + 2^2) = 10.2m (< r_near = 20.0m).
    # Points are dense (high confidence: 0.95 for class 0).
    np.random.seed(42)
    num_pts_car = 200
    car_offsets = np.random.uniform(-0.8, 0.8, size=(num_pts_car, 3)).astype(np.float32)
    pts_car_world = np.array([[10.0, 2.0, 0.0]], dtype=np.float32) + car_offsets

    # At t: Ego sensor moves forward along X to (X=-18.0, Y=0.0, Z=0.0) in sensor frame,
    # or sensor moved away so car is now at local distance sqrt(28^2 + 2^2) = 28.07m (> r_far = 25.0m).
    # In world coordinates: car is at (10, 2, 0).
    # Pose t-s: World <- Velo_(t-s) = Identity
    # Pose t:   World <- Velo_t: Sensor moved by (-18, 0, 0), so car in local frame t is at (28, 2, 0).
    T_world_from_tm_s = np.eye(4, dtype=np.float32)
    T_world_from_t = np.eye(4, dtype=np.float32)
    T_world_from_t[0, 3] = -18.0  # Sensor moved backwards 18m

    # Relative transformation T_{t <- t-s} = (T_{world <- t})^-1 * T_{world <- t-s}
    T_t_from_tm_s = np.linalg.inv(T_world_from_t) @ T_world_from_tm_s
    # Translates by +18 in X: [10, 2, 0] -> [28, 2, 0]

    # Ground truth local coordinates
    coords_tm_s = pts_car_world.copy()  # centered at (10, 2, 0)
    coords_t = pts_car_world @ T_t_from_tm_s[:3, :3].T + T_t_from_tm_s[:3, 3]  # centered at (28, 2, 0)

    # Add a distant spurious outlier at t (distance > max_nn_dist from any car point)
    outlier_t = np.array([[28.0, 10.0, 0.0]], dtype=np.float32)
    coords_t_full = np.concatenate([coords_t, outlier_t], axis=0)
    M = coords_t_full.shape[0]

    # Probabilities at t-s: High confidence (0.95) for class 0 (vehicle)
    C = 7
    probs_tm_s = np.full((num_pts_car, C), 0.05 / (C - 1), dtype=np.float32)
    probs_tm_s[:, 0] = 0.95  # Confident car prediction

    # Probabilities at t: Low confidence (0.35) for class 0 due to sparsity/distance
    probs_t = np.full((M, C), (1.0 - 0.35) / (C - 1), dtype=np.float32)
    probs_t[:, 0] = 0.35  # Uncertain prediction

    print(f"  -> Pre-transfer confidence at t: {np.mean(probs_t[:, 0]):.3f}")

    # Run Confidence Propagation
    res = propagate_near_to_far_confidence(
        coords_tm_s=coords_tm_s,
        probs_tm_s=probs_tm_s,
        coords_t=coords_t_full,
        probs_t=probs_t,
        T_t_from_tm_s=T_t_from_tm_s,
        r_near=20.0,
        r_far=25.0,
        conf_thresh_high=0.85,
        conf_thresh_low=0.70,
        knn_k=5,
        max_nn_dist=0.30,
        fusion_alpha=0.80,
        tau_pseudo=0.60
    )

    refined_probs = res['refined_probs']
    pseudo_labels = res['pseudo_labels']
    refined_conf = res['confidence']
    transfer_mask = res['transfer_mask']
    num_transferred = res['num_transferred']

    print(f"  -> Transferred points: {num_transferred}/{num_pts_car} (Expected: ~{num_pts_car})")
    print(f"  -> Post-transfer mean confidence on car points: {np.mean(refined_conf[:num_pts_car]):.3f}")

    # Assertions
    assert num_transferred > 0, "No points were transferred!"
    assert np.mean(refined_conf[:num_pts_car]) > 0.80, "Confidence did not increase significantly!"
    assert np.all(pseudo_labels[:num_pts_car] == 0), "Pseudo labels on car points should be class 0!"

    # Outlier rejection check: The point at (28, 10, 0) is 8 meters away (> 0.30m)
    assert not transfer_mask[-1], "Outlier point should NOT have received confidence transfer!"
    assert np.isclose(refined_conf[-1], 0.35, atol=1e-3), "Outlier confidence should remain unchanged!"
    print("  [PASSED] Near-to-Far confidence propagation and outlier rejection verified.")


def test_torch_tensor_compatibility():
    if torch is None:
        print("\n[Test 3/5] Skipping PyTorch tensor test (torch not installed in this environment).")
        return
    print("\n[Test 3/5] Testing PyTorch Tensor & Device compatibility...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    N = 100
    M = 120
    C = 7
    coords_tm_s = torch.randn(N, 3, device=device)
    probs_tm_s = F.softmax(torch.randn(N, C, device=device), dim=-1)
    coords_t = torch.randn(M, 3, device=device)
    probs_t = F.softmax(torch.randn(M, C, device=device), dim=-1)
    T_rel = torch.eye(4, device=device)

    res = propagate_near_to_far_confidence(
        coords_tm_s=coords_tm_s,
        probs_tm_s=probs_tm_s,
        coords_t=coords_t,
        probs_t=probs_t,
        T_t_from_tm_s=T_rel,
        r_near=20.0,
        r_far=25.0
    )

    assert isinstance(res['refined_probs'], torch.Tensor)
    assert res['refined_probs'].shape == (M, C)
    assert res['pseudo_labels'].shape == (M,)
    assert res['confidence'].shape == (M,)
    print("  [PASSED] PyTorch Tensor operations and shapes verified.")


def test_single_view_inference():
    print("\n[Test 4/5] Testing single-view inference and devoxelization...")
    N = 150
    C = 7
    raw_coords = np.random.uniform(-15, 15, size=(N, 3)).astype(np.float32)
    raw_feats = np.ones((N, 1), dtype=np.float32)

    # Dummy model returning fixed logits
    class MockModel:
        def __init__(self, out_classes=7):
            self.out_classes = out_classes
        def __call__(self, sparse_or_coords, vox_feats=None):
            features = sparse_or_coords.F if vox_feats is None else vox_feats
            shape = (features.shape[0], self.out_classes)
            if torch is not None and isinstance(features, torch.Tensor):
                logits = features.new_zeros(shape)
            else:
                logits = np.zeros(shape, dtype=np.float32)
            logits[:, 0] = 3.0  # bias towards class 0
            return logits
        def eval(self):
            pass

    mock = MockModel(out_classes=C)
    infer = SingleViewInference(model=mock, voxel_size=0.1)

    mean_probs, conf = infer(raw_coords, raw_feats)
    assert mean_probs.shape == (N, C), f"Single-view probability shape mismatch: {mean_probs.shape}"
    assert conf.shape == (N,), f"Single-view confidence shape mismatch: {conf.shape}"
    if torch is not None and isinstance(mean_probs, torch.Tensor):
        mean_probs = mean_probs.detach().cpu().numpy()
    assert np.allclose(np.sum(mean_probs, axis=1), 1.0, atol=1e-4), "Probabilities must sum to 1.0"
    print("  [PASSED] Single-view inference and devoxelization verified.")


def test_collation():
    print("\n[Test 5/5] Testing CollateTemporalPair for batch_size >= 1...")
    # Create two synthetic items
    def make_item(n, m):
        return {
            "coordinates_t": np.random.randint(-100, 100, size=(m // 2, 3)).astype(np.int32),
            "features_t": np.ones((m // 2, 1), dtype=np.float32),
            "labels_t": np.zeros(m // 2, dtype=np.int64),
            "coordinates_tm_s": np.random.randint(-100, 100, size=(n // 2, 3)).astype(np.int32),
            "features_tm_s": np.ones((n // 2, 1), dtype=np.float32),
            "labels_tm_s": np.zeros(n // 2, dtype=np.int64),
            "raw_coords_t": np.random.randn(m, 3).astype(np.float32),
            "raw_feats_t": np.ones((m, 1), dtype=np.float32),
            "raw_coords_tm_s": np.random.randn(n, 3).astype(np.float32),
            "raw_feats_tm_s": np.ones((n, 1), dtype=np.float32),
            "unique_map_t": np.arange(m // 2),
            "inverse_map_t": np.zeros(m, dtype=np.int64),
            "unique_map_tm_s": np.arange(n // 2),
            "inverse_map_tm_s": np.zeros(n, dtype=np.int64),
            "rel_pose_tm_s_to_t": np.eye(4, dtype=np.float32),
            "pose_t": np.eye(4, dtype=np.float32),
            "pose_tm_s": np.eye(4, dtype=np.float32),
            "seq_id": "08",
            "frame_t": 15,
            "frame_tm_s": 0,
        }

    batch_items = [make_item(200, 300), make_item(180, 250)]
    collate = CollateTemporalPair()
    batch = collate(batch_items)

    assert batch['batch_size'] == 2
    assert len(batch['raw_coords_t']) == 2
    assert len(batch['raw_coords_tm_s']) == 2
    assert batch['coordinates_t'].shape[1] == 4  # [batch_idx, x, y, z]
    assert np.all(batch['coordinates_t'][:150, 0] == 0)  # batch 0
    assert np.all(batch['coordinates_t'][150:, 0] == 1)  # batch 1
    print("  [PASSED] CollateTemporalPair correctly manages batch sizes and coordinates.")


if __name__ == '__main__':
    print("================================================================")
    print(" Running Full Sanity Test Suite for Temporal Confidence Transfer")
    print("================================================================")
    test_voxelization_inverse_map()
    test_ego_motion_and_confidence_propagation()
    test_torch_tensor_compatibility()
    test_single_view_inference()
    test_collation()
    print("\n================================================================")
    print(" ALL 5/5 SANITY TESTS PASSED SUCCESSFULLY! " if torch is not None else " 4 SANITY TESTS PASSED; PYTORCH TEST SKIPPED ")
    print("================================================================")
