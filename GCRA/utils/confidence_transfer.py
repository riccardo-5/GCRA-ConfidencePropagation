import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    from pytorch3d.ops import knn_points as pytorch3d_knn
except ImportError:
    pytorch3d_knn = None

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


def compute_knn(query_pts, ref_pts, k=5, chunk_size=4096):
    """
    Computes K nearest neighbors from query_pts to ref_pts.
    Prioritizes GPU-native computation:
    1. pytorch3d.ops.knn_points if available
    2. PyTorch chunked cdist / topk
    3. scipy.spatial.cKDTree fallback for CPU/NumPy
    Returns:
        dists: Euclidean distances of shape (M_query, K)
        indices: Indices into ref_pts of shape (M_query, K)
    """
    k = min(k, ref_pts.shape[0])
    if k == 0 or query_pts.shape[0] == 0:
        if torch is not None and isinstance(query_pts, torch.Tensor):
            return (
                torch.empty((query_pts.shape[0], 0), dtype=torch.float32, device=query_pts.device),
                torch.empty((query_pts.shape[0], 0), dtype=torch.long, device=query_pts.device),
            )
        return np.empty((query_pts.shape[0], 0), dtype=np.float32), np.empty((query_pts.shape[0], 0), dtype=np.int64)

    use_torch_knn = (
        torch is not None
        and isinstance(query_pts, torch.Tensor)
        and isinstance(ref_pts, torch.Tensor)
        and (query_pts.device.type != 'cpu' or cKDTree is None)
    )
    if use_torch_knn:
        device = query_pts.device
        ref_pts = ref_pts.to(device)

        # 1. PyTorch3D native op
        if pytorch3d_knn is not None:
            try:
                knn_res = pytorch3d_knn(query_pts.unsqueeze(0), ref_pts.unsqueeze(0), K=k)
                # knn_res.dists is squared distance: clamp and sqrt
                sq_dists = knn_res.dists.squeeze(0).clamp(min=1e-12)
                dists = torch.sqrt(sq_dists)
                indices = knn_res.idx.squeeze(0).long()
                return dists, indices
            except Exception:
                pass

        # 2. Native PyTorch chunked topk (memory efficient for large point clouds)
        num_queries = query_pts.shape[0]
        dists_list = []
        indices_list = []

        for start in range(0, num_queries, chunk_size):
            end = min(start + chunk_size, num_queries)
            q_chunk = query_pts[start:end]  # (B_chunk, 3)

            # Compute Euclidean distances via cdist
            # q_chunk: (B_chunk, 3), ref_pts: (N_ref, 3) -> dist_mat: (B_chunk, N_ref)
            dist_mat = torch.cdist(q_chunk, ref_pts, p=2.0)
            chunk_dists, chunk_idx = torch.topk(dist_mat, k=k, dim=1, largest=False, sorted=True)

            dists_list.append(chunk_dists)
            indices_list.append(chunk_idx)

        dists = torch.cat(dists_list, dim=0)
        indices = torch.cat(indices_list, dim=0)
        return dists, indices

    # 3. CPU / NumPy cKDTree fallback
    q_np = query_pts.detach().cpu().numpy() if torch and isinstance(query_pts, torch.Tensor) else np.asarray(query_pts)
    r_np = ref_pts.detach().cpu().numpy() if torch and isinstance(ref_pts, torch.Tensor) else np.asarray(ref_pts)

    if cKDTree is not None:
        tree = cKDTree(r_np)
        dists_np, indices_np = tree.query(q_np, k=k)
        if k == 1:
            dists_np = dists_np[:, np.newaxis]
            indices_np = indices_np[:, np.newaxis]
    else:
        # Pure numpy naive fallback (for tests without scipy)
        dist_mat = np.linalg.norm(q_np[:, np.newaxis, :] - r_np[np.newaxis, :, :], axis=2)
        indices_np = np.argpartition(dist_mat, kth=min(k - 1, dist_mat.shape[1] - 1), axis=1)[:, :k]
        # Sort top-k
        row_idx = np.arange(indices_np.shape[0])[:, np.newaxis]
        sub_dists = dist_mat[row_idx, indices_np]
        sort_order = np.argsort(sub_dists, axis=1)
        indices_np = indices_np[row_idx, sort_order]
        dists_np = sub_dists[row_idx, sort_order]

    if torch is not None and isinstance(query_pts, torch.Tensor):
        return torch.from_numpy(dists_np).to(query_pts.device).float(), torch.from_numpy(indices_np).to(query_pts.device).long()
    return dists_np, indices_np


def propagate_near_to_far_confidence(
    coords_tm_s,
    probs_tm_s,
    coords_t,
    probs_t,
    T_t_from_tm_s,
    r_near=20.0,
    r_far=25.0,
    conf_thresh_high=0.85,
    conf_thresh_low=0.70,
    knn_k=5,
    max_nn_dist=0.30,
    fusion_alpha=0.80,
    handle_dynamic_icp=False,
    tau_pseudo=0.60,
    ignore_label=-1,
    adaptive_alpha=False
):
    """
    Spatio-Temporal Near-to-Far Confidence Propagation.
    Transfers calibrated high-confidence probability distributions from dense, close-range
    points in frame (t - s) to sparse, distant points in frame t via SE(3) ego-motion projection
    and distance-validated k-Nearest Neighbors interpolation.

    Args:
        coords_tm_s: (N, 3) continuous 3D coordinates at t-s
        probs_tm_s: (N, C) probability distributions from TTA at t-s
        coords_t: (M, 3) continuous 3D coordinates at t
        probs_t: (M, C) probability distributions from TTA at t
        T_t_from_tm_s: (4, 4) relative SE(3) rigid transformation matrix from t-s to t
        r_near: maximum radial distance (m) at t-s for dense/near points
        r_far: minimum radial distance (m) at t for sparse/far points
        conf_thresh_high: minimum confidence at t-s to be a transfer source
        conf_thresh_low: threshold below which points at t accept transfer (even if < r_far)
        knn_k: number of nearest neighbors
        max_nn_dist: maximum 3D distance (m) to validate geometric correspondence
        fusion_alpha: weight of transferred probability vs current prediction
        handle_dynamic_icp: align moving vehicle centroids before KNN
        tau_pseudo: minimum confidence for final valid pseudo-labels
        ignore_label: label assigned to low-confidence points
        adaptive_alpha: weight alpha dynamically by confidence ratio

    Returns:
        dict containing:
            'refined_probs': (M, C) refined probability distributions
            'pseudo_labels': (M,) hard pseudo-labels with ignore_label masking
            'confidence': (M,) maximum refined probability
            'transfer_mask': (M,) boolean mask of points that received confidence transfer
            'num_transferred': int count of transferred points
    """
    is_torch = torch is not None and isinstance(coords_t, torch.Tensor)

    # -------------------------------------------------------------
    # Step 1: Select Source Points at t - s (Near & High Confidence)
    # -------------------------------------------------------------
    if is_torch:
        dist_tm_s = torch.norm(coords_tm_s, p=2, dim=1)
        conf_tm_s, _ = torch.max(probs_tm_s, dim=1)
        src_mask = (dist_tm_s < r_near) & (conf_tm_s > conf_thresh_high)
        num_src = torch.sum(src_mask).item()
    else:
        dist_tm_s = np.linalg.norm(coords_tm_s, axis=1)
        conf_tm_s = np.max(probs_tm_s, axis=1)
        src_mask = (dist_tm_s < r_near) & (conf_tm_s > conf_thresh_high)
        num_src = int(np.sum(src_mask))

    # Fallback if no source points pass criteria
    if num_src == 0:
        if is_torch:
            conf_t, pred_y = torch.max(probs_t, dim=1)
            final_y = pred_y.clone()
            final_y[conf_t < tau_pseudo] = ignore_label
            return {
                'refined_probs': probs_t.clone(),
                'pseudo_labels': final_y,
                'confidence': conf_t,
                'transfer_mask': torch.zeros_like(conf_t, dtype=torch.bool),
                'num_transferred': 0
            }
        else:
            conf_t = np.max(probs_t, axis=1)
            pred_y = np.argmax(probs_t, axis=1)
            final_y = pred_y.copy()
            final_y[conf_t < tau_pseudo] = ignore_label
            return {
                'refined_probs': np.copy(probs_t),
                'pseudo_labels': final_y,
                'confidence': conf_t,
                'transfer_mask': np.zeros(len(conf_t), dtype=bool),
                'num_transferred': 0
            }

    # -------------------------------------------------------------
    # Step 2: Project P_{t-s} Source Points into Frame t Local System
    # -------------------------------------------------------------
    P_src = coords_tm_s[src_mask]
    probs_src = probs_tm_s[src_mask]

    if is_torch:
        T_t_from_tm_s = T_t_from_tm_s.to(device=coords_tm_s.device, dtype=coords_tm_s.dtype)
    R = T_t_from_tm_s[:3, :3]
    t_vec = T_t_from_tm_s[:3, 3]

    # P_{src -> t} = P_{src} * R^T + t
    P_src_to_t = P_src @ R.T + t_vec

    # -------------------------------------------------------------
    # Step 3: Select Target Points at t (Far OR Low Confidence)
    # -------------------------------------------------------------
    if is_torch:
        dist_t = torch.norm(coords_t, p=2, dim=1)
        conf_t, _ = torch.max(probs_t, dim=1)
        tgt_mask = (dist_t > r_far) | (conf_t < conf_thresh_low)
        num_tgt = torch.sum(tgt_mask).item()
    else:
        dist_t = np.linalg.norm(coords_t, axis=1)
        conf_t = np.max(probs_t, axis=1)
        tgt_mask = (dist_t > r_far) | (conf_t < conf_thresh_low)
        num_tgt = int(np.sum(tgt_mask))

    if num_tgt == 0:
        if is_torch:
            final_y = torch.argmax(probs_t, dim=1)
            final_y[conf_t < tau_pseudo] = ignore_label
            return {
                'refined_probs': probs_t.clone(),
                'pseudo_labels': final_y,
                'confidence': conf_t,
                'transfer_mask': torch.zeros_like(conf_t, dtype=torch.bool),
                'num_transferred': 0
            }
        else:
            final_y = np.argmax(probs_t, axis=1)
            final_y[conf_t < tau_pseudo] = ignore_label
            return {
                'refined_probs': np.copy(probs_t),
                'pseudo_labels': final_y,
                'confidence': conf_t,
                'transfer_mask': np.zeros(len(conf_t), dtype=bool),
                'num_transferred': 0
            }

    Q_tgt = coords_t[tgt_mask]
    probs_tgt_orig = probs_t[tgt_mask]

    # -------------------------------------------------------------
    # Step 4 (Optional): Dynamic ICP / Centroid Alignment for Moving Objects
    # -------------------------------------------------------------
    if handle_dynamic_icp:
        raise NotImplementedError(
            "handle_dynamic_icp used to perform centroid translation, not ICP. "
            "Disable it until per-instance rigid alignment is implemented."
        )
        # Align vehicle foreground class (class 0 in GCRA) if detected
        if is_torch:
            veh_src = torch.argmax(probs_src, dim=1) == 0
            veh_tgt = torch.argmax(probs_tgt_orig, dim=1) == 0
            if torch.sum(veh_src) >= 10 and torch.sum(veh_tgt) >= 10:
                c_src = torch.mean(P_src_to_t[veh_src], dim=0)
                c_tgt = torch.mean(Q_tgt[veh_tgt], dim=0)
                shift = c_tgt - c_src
                if torch.norm(shift) <= 3.0:
                    P_src_to_t[veh_src] = P_src_to_t[veh_src] + shift
        else:
            veh_src = np.argmax(probs_src, axis=1) == 0
            veh_tgt = np.argmax(probs_tgt_orig, axis=1) == 0
            if np.sum(veh_src) >= 10 and np.sum(veh_tgt) >= 10:
                c_src = np.mean(P_src_to_t[veh_src], axis=0)
                c_tgt = np.mean(Q_tgt[veh_tgt], axis=0)
                shift = c_tgt - c_src
                if np.linalg.norm(shift) <= 3.0:
                    P_src_to_t[veh_src] = P_src_to_t[veh_src] + shift

    # -------------------------------------------------------------
    # Step 5: 3D k-NN Search & Distance Validation Filter
    # -------------------------------------------------------------
    dists, indices = compute_knn(Q_tgt, P_src_to_t, k=knn_k)

    # -------------------------------------------------------------
    # Step 6: Inverse Distance Weighting & Probability Fusion
    # -------------------------------------------------------------
    eps = 1e-6
    if is_torch:
        valid_mask = (dists < max_nn_dist)  # (M_tgt, K)
        has_valid = torch.sum(valid_mask, dim=1) > 0  # (M_tgt,)

        # Initialize output tensors
        refined_probs = probs_t.clone()
        transfer_mask_full = torch.zeros(coords_t.shape[0], dtype=torch.bool, device=coords_t.device)

        if torch.sum(has_valid) > 0:
            # Mask valid target points
            valid_idx = torch.nonzero(has_valid).squeeze(1)
            sub_dists = dists[valid_idx]        # (V, K)
            sub_indices = indices[valid_idx]    # (V, K)
            sub_valid = valid_mask[valid_idx]   # (V, K)

            # Inverse distance weights
            inv_dists = 1.0 / (sub_dists + eps)
            inv_dists = inv_dists * sub_valid.float()
            sum_weights = torch.sum(inv_dists, dim=1, keepdim=True) + 1e-12
            norm_weights = inv_dists / sum_weights  # (V, K)

            # Gather source probabilities: (V, K, C)
            gathered_probs = probs_src[sub_indices]

            # Weighted sum: p_trans = sum_k w_k * p_src_k
            p_trans = torch.sum(norm_weights.unsqueeze(-1) * gathered_probs, dim=1)  # (V, C)

            # Convex combination
            p_tgt_curr = probs_tgt_orig[valid_idx]
            if adaptive_alpha:
                c_trans, _ = torch.max(p_trans, dim=-1, keepdim=True)
                c_curr, _ = torch.max(p_tgt_curr, dim=-1, keepdim=True)
                alpha_eff = fusion_alpha * (c_trans / (c_trans + c_curr + 1e-12))
            else:
                alpha_eff = fusion_alpha

            p_fused = alpha_eff * p_trans + (1.0 - alpha_eff) * p_tgt_curr

            # Scatter back into full tensor
            tgt_global_indices = torch.nonzero(tgt_mask).squeeze(1)
            transferred_indices = tgt_global_indices[valid_idx]
            refined_probs[transferred_indices] = p_fused
            transfer_mask_full[transferred_indices] = True

        # Extract final pseudo-labels and confidence
        refined_conf, pseudo_y = torch.max(refined_probs, dim=1)
        pseudo_labels = pseudo_y.clone()
        pseudo_labels[refined_conf < tau_pseudo] = ignore_label
        num_transferred = torch.sum(transfer_mask_full).item()

        return {
            'refined_probs': refined_probs,
            'pseudo_labels': pseudo_labels,
            'confidence': refined_conf,
            'transfer_mask': transfer_mask_full,
            'num_transferred': num_transferred
        }

    else:
        # NumPy Implementation
        valid_mask = (dists < max_nn_dist)
        has_valid = np.sum(valid_mask, axis=1) > 0

        refined_probs = np.copy(probs_t)
        transfer_mask_full = np.zeros(coords_t.shape[0], dtype=bool)

        if np.sum(has_valid) > 0:
            valid_idx = np.where(has_valid)[0]
            sub_dists = dists[valid_idx]
            sub_indices = indices[valid_idx]
            sub_valid = valid_mask[valid_idx]

            inv_dists = 1.0 / (sub_dists + eps)
            inv_dists = inv_dists * sub_valid.astype(np.float32)
            sum_weights = np.sum(inv_dists, axis=1, keepdims=True) + 1e-12
            norm_weights = inv_dists / sum_weights

            gathered_probs = probs_src[sub_indices]  # (V, K, C)
            p_trans = np.sum(norm_weights[:, :, np.newaxis] * gathered_probs, axis=1)

            p_tgt_curr = probs_tgt_orig[valid_idx]
            if adaptive_alpha:
                c_trans = np.max(p_trans, axis=-1, keepdims=True)
                c_curr = np.max(p_tgt_curr, axis=-1, keepdims=True)
                alpha_eff = fusion_alpha * (c_trans / (c_trans + c_curr + 1e-12))
            else:
                alpha_eff = fusion_alpha

            p_fused = alpha_eff * p_trans + (1.0 - alpha_eff) * p_tgt_curr

            tgt_global_indices = np.where(tgt_mask)[0]
            transferred_indices = tgt_global_indices[valid_idx]
            refined_probs[transferred_indices] = p_fused
            transfer_mask_full[transferred_indices] = True

        refined_conf = np.max(refined_probs, axis=1)
        pseudo_labels = np.argmax(refined_probs, axis=1)
        pseudo_labels[refined_conf < tau_pseudo] = ignore_label
        num_transferred = int(np.sum(transfer_mask_full))

        return {
            'refined_probs': refined_probs,
            'pseudo_labels': pseudo_labels,
            'confidence': refined_conf,
            'transfer_mask': transfer_mask_full,
            'num_transferred': num_transferred
        }
