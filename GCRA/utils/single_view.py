"""Identity-only sparse inference, extracted from the frozen one-view protocol.

No spatial augmentations or view aggregation. The original input conversion,
quantization, logits handling, softmax and inverse-map indexing are retained.
The fallback is for synthetic tests only; real weights require MinkowskiEngine.
"""
from contextlib import nullcontext
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

from utils.datasets.kitti_paired import safe_sparse_quantize


def identity_view_metadata():
    """Historical manifest descriptor, not a configurable transformation."""
    return [{"flip": [1.0, 1.0], "angle": 0.0, "scale": 1.0}]


class SingleViewInference:
    def __init__(self, model, voxel_size=0.05, device=None):
        self.model = model
        self.voxel_size = voxel_size
        self.device = device

    def __call__(self, coords, feats):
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

        if hasattr(self.model, 'eval'):
            self.model.eval()

        # Preserve the identity path's dtype/copy behavior (including NumPy
        # float32 conversion) rather than changing the quantization inputs.
        if torch is not None and isinstance(coords, torch.Tensor):
            canonical = coords.clone()
        else:
            canonical = np.array(coords, copy=True, dtype=np.float32)

        vox_coords, vox_feats, _, _, inverse_map = safe_sparse_quantize(
            canonical, feats, voxel_size=self.voxel_size
        )
        if torch is not None and (isinstance(coords, torch.Tensor) or device is not None):
            if not isinstance(vox_coords, torch.Tensor):
                vox_coords = torch.from_numpy(vox_coords)
                vox_feats = torch.from_numpy(vox_feats)
                inverse_map = torch.from_numpy(inverse_map)
            vox_coords = vox_coords.to(device).int()
            vox_feats = vox_feats.to(device).float()
            inverse_map = inverse_map.to(device).long()

        if torch is not None and ME is not None:
            with torch.no_grad():
                batch = torch.zeros((vox_coords.shape[0], 1), dtype=vox_coords.dtype, device=device)
                sparse_input = ME.SparseTensor(
                    features=vox_feats, coordinates=torch.cat([batch, vox_coords], dim=1), device=device
                )
                out = self.model(sparse_input)
                if hasattr(out, 'F'):
                    voxel_logits = out.F
                elif isinstance(out, (tuple, list)):
                    voxel_logits = out[0].F if hasattr(out[0], 'F') else out[0]
                else:
                    voxel_logits = out
                point_probs = F.softmax(voxel_logits, dim=-1)[inverse_map]
        elif callable(self.model):
            with torch.no_grad() if torch else nullcontext():
                logits = self.model(vox_coords, vox_feats)
                if torch and isinstance(logits, torch.Tensor):
                    voxel_probs = F.softmax(logits, dim=-1)
                else:
                    exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                    voxel_probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
                point_probs = voxel_probs[inverse_map]
        else:
            num_classes = getattr(self.model, 'out_classes', 7)
            point_probs = np.full((coords.shape[0], num_classes), 1.0 / num_classes, dtype=np.float32)

        if torch is not None and isinstance(point_probs, torch.Tensor):
            confidence = torch.max(point_probs, dim=-1).values
        else:
            confidence = np.max(point_probs, axis=-1)
        return point_probs, confidence
