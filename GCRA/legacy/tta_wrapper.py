import os
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

from contextlib import nullcontext
from utils.datasets.kitti_paired import safe_sparse_quantize


def clean_checkpoint_state_dict(state_dict, prefer_prefix='teacher.'):
    """
    Strips wrapper prefixes ('teacher.', 'student.', 'model.', 'seg_model.') from
    checkpoint state_dict keys without cross-branch overwriting.
    """
    prefixes = ('teacher.', 'student.', 'model.', 'seg_model.')
    has_preferred = any(k.startswith(prefer_prefix) for k in state_dict)
    other_branch = 'student.' if prefer_prefix == 'teacher.' else 'teacher.'

    cleaned = {}
    for k, v in state_dict.items():
        if has_preferred and k.startswith(other_branch):
            continue
        clean_k = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if clean_k.startswith(p):
                    clean_k = clean_k[len(p):]
                    changed = True
        cleaned[clean_k] = v
    return cleaned


class MinkowskiTTAWrapper:
    """
    Test-Time Augmentation (TTA) Wrapper for 3D Sparse MinkowskiEngine Models.
    Generates K augmented spatial views of a single point cloud, evaluates them through
    the Teacher network in eval mode with torch.no_grad(), devoxelizes back to original
    continuous point indices using inverse_map, and averages the probability distributions.
    """
    def __init__(self,
                 model,
                 voxel_size=0.05,
                 num_views=4,
                 device=None):
        self.model = model
        self.voxel_size = voxel_size
        self.num_views = num_views
        self.device = device
        self.views_config = self._build_views_config(num_views)

    def _build_views_config(self, num_views):
        """
        Creates a list of deterministic transformations combining:
        - X/Y flips: (1, 1), (-1, 1), (1, -1), (-1, -1)
        - Z-rotations: 0, ±pi/6, ±pi/4, ±pi/12
        - Global scaling: 1.0, 0.95, 1.05, 0.98, 1.02
        """
        base_views = [
            # view 0: Canonical identity
            {'flip': (1.0, 1.0), 'angle': 0.0, 'scale': 1.0},
            # view 1: Flip X + rotation pi/6 + mild scale
            {'flip': (-1.0, 1.0), 'angle': math.pi / 6.0, 'scale': 1.02},
            # view 2: Flip Y + rotation -pi/6 + mild scale
            {'flip': (1.0, -1.0), 'angle': -math.pi / 6.0, 'scale': 0.98},
            # view 3: Flip XY + rotation pi/4
            {'flip': (-1.0, -1.0), 'angle': math.pi / 4.0, 'scale': 1.0},
            # view 4: Rotation -pi/4 + scale 1.05
            {'flip': (1.0, 1.0), 'angle': -math.pi / 4.0, 'scale': 1.05},
            # view 5: Flip X + rotation pi/12 + scale 0.95
            {'flip': (-1.0, 1.0), 'angle': math.pi / 12.0, 'scale': 0.95},
            # view 6: Flip Y + rotation -pi/12 + scale 1.02
            {'flip': (1.0, -1.0), 'angle': -math.pi / 12.0, 'scale': 1.02},
            # view 7: Flip XY + scale 0.98
            {'flip': (-1.0, -1.0), 'angle': 0.0, 'scale': 0.98},
        ]
        if num_views <= len(base_views):
            return base_views[:num_views]
        
        # Extend deterministically if num_views > 8
        extended = list(base_views)
        for i in range(len(base_views), num_views):
            flip_x = -1.0 if (i % 2 == 1) else 1.0
            flip_y = -1.0 if ((i // 2) % 2 == 1) else 1.0
            angle = ((i * 37) % 360 - 180) * (math.pi / 180.0) * 0.5
            scale = 0.95 + ((i * 13) % 11) * 0.01
            extended.append({'flip': (flip_x, flip_y), 'angle': angle, 'scale': scale})
        return extended

    @staticmethod
    def apply_transform(coords, flip=(1.0, 1.0), angle=0.0, scale=1.0):
        """
        Applies flip, z-axis rotation, and global scaling to coordinates.
        Supports both PyTorch Tensors and NumPy arrays.
        """
        if torch is not None and isinstance(coords, torch.Tensor):
            transformed = coords.clone()
            # Flips
            transformed[:, 0] *= flip[0]
            transformed[:, 1] *= flip[1]
            # Rotation around Z
            if angle != 0.0:
                cos_a = math.cos(angle)
                sin_a = math.sin(angle)
                rot = torch.tensor([
                    [cos_a, -sin_a, 0.0],
                    [sin_a, cos_a, 0.0],
                    [0.0, 0.0, 1.0]
                ], dtype=transformed.dtype, device=transformed.device)
                transformed = transformed @ rot.T
            # Scale
            if scale != 1.0:
                transformed = transformed * scale
            return transformed
        else:
            transformed = np.array(coords, copy=True, dtype=np.float32)
            transformed[:, 0] *= flip[0]
            transformed[:, 1] *= flip[1]
            if angle != 0.0:
                cos_a = math.cos(angle)
                sin_a = math.sin(angle)
                rot = np.array([
                    [cos_a, -sin_a, 0.0],
                    [sin_a, cos_a, 0.0],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)
                transformed = transformed @ rot.T
            if scale != 1.0:
                transformed = transformed * scale
            return transformed

    def __call__(self, coords, feats):
        """
        Runs Test-Time Augmentation over coords and feats.
        coords: (N, 3) raw 3D continuous point coordinates
        feats: (N, C_in) raw point features (e.g. intensity or dummy 1.0)
        Returns:
            mean_probs: (N, C) aggregated probability distribution per point
            confidence: (N,) max probability per point
        """
        num_points = coords.shape[0]
        device = self.device
        if device is None and torch is not None:
            if isinstance(coords, torch.Tensor):
                device = coords.device
            elif ME is not None:
                if hasattr(self.model, 'parameters'):
                    try:
                        device = next(self.model.parameters()).device
                    except StopIteration:
                        device = torch.device('cpu')
                else:
                    device = torch.device('cpu')
        
        # Put model in eval mode
        if hasattr(self.model, 'eval'):
            self.model.eval()

        # Storage for aggregated point-level probabilities
        probs_accum = None
        num_views_actual = len(self.views_config)

        for view_idx, cfg in enumerate(self.views_config):
            # 1. Transform raw continuous points
            coords_k = self.apply_transform(
                coords, flip=cfg['flip'], angle=cfg['angle'], scale=cfg['scale']
            )

            # 2. Voxelize the augmented coordinates
            (vox_coords_k, vox_feats_k, _,
             unique_map_k, inverse_map_k) = safe_sparse_quantize(
                coords_k, feats, voxel_size=self.voxel_size
            )

            # Ensure proper devices and types
            if torch is not None and (isinstance(coords, torch.Tensor) or device is not None):
                if not isinstance(vox_coords_k, torch.Tensor):
                    vox_coords_k = torch.from_numpy(vox_coords_k)
                    vox_feats_k = torch.from_numpy(vox_feats_k)
                    inverse_map_k = torch.from_numpy(inverse_map_k)
                vox_coords_k = vox_coords_k.to(device).int()
                vox_feats_k = vox_feats_k.to(device).float()
                inverse_map_k = inverse_map_k.to(device).long()

            # 3. Forward pass through network in torch.no_grad()
            if torch is not None and ME is not None:
                with torch.no_grad():
                    # Batch index 0 prepended for MinkowskiEngine
                    b_col = torch.zeros((vox_coords_k.shape[0], 1), dtype=vox_coords_k.dtype, device=device)
                    batched_coords_k = torch.cat([b_col, vox_coords_k], dim=1)
                    
                    sparse_input = ME.SparseTensor(
                        features=vox_feats_k,
                        coordinates=batched_coords_k,
                        device=device
                    )
                    
                    out = self.model(sparse_input)
                    if hasattr(out, 'F'):
                        voxel_logits_k = out.F
                    elif isinstance(out, (tuple, list)):
                        voxel_logits_k = out[0].F if hasattr(out[0], 'F') else out[0]
                    else:
                        voxel_logits_k = out

                    # Softmax probabilities on voxels: (V_k, C)
                    voxel_probs_k = F.softmax(voxel_logits_k, dim=-1)

                    # 4. Immediate de-voxelization via inverse_map_k back to all N original points: (N, C)
                    point_probs_k = voxel_probs_k[inverse_map_k]

                    if probs_accum is None:
                        probs_accum = point_probs_k.clone()
                    else:
                        probs_accum += point_probs_k

                    # Clean memory
                    del sparse_input, out, voxel_logits_k, voxel_probs_k, point_probs_k
            else:
                # Standalone fallback for testing/environments without MinkowskiEngine
                if hasattr(self.model, '__call__'):
                    with torch.no_grad() if torch else nullcontext():
                        voxel_logits_k = self.model(vox_coords_k, vox_feats_k)
                        if torch and isinstance(voxel_logits_k, torch.Tensor):
                            voxel_probs_k = F.softmax(voxel_logits_k, dim=-1)
                            point_probs_k = voxel_probs_k[inverse_map_k]
                        else:
                            exp_l = np.exp(voxel_logits_k - np.max(voxel_logits_k, axis=-1, keepdims=True))
                            voxel_probs_k = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
                            point_probs_k = voxel_probs_k[inverse_map_k]
                else:
                    # Uniform default
                    num_classes = getattr(self.model, 'out_classes', 7)
                    point_probs_k = np.full((num_points, num_classes), 1.0 / num_classes, dtype=np.float32)

                if probs_accum is None:
                    probs_accum = point_probs_k.copy() if not (torch and isinstance(point_probs_k, torch.Tensor)) else point_probs_k.clone()
                else:
                    probs_accum += point_probs_k

        # 5. Arithmetic mean over all K views
        mean_probs = probs_accum / float(num_views_actual)

        # 6. Point-wise confidence
        if torch is not None and isinstance(mean_probs, torch.Tensor):
            confidence, _ = torch.max(mean_probs, dim=-1)
        else:
            confidence = np.max(mean_probs, axis=-1)

        return mean_probs, confidence
