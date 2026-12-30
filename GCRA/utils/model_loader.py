"""Frozen model loading; identical checkpoint cleaning and loading policy."""
import os

try:
    import torch
except ImportError:
    torch = None

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

try:
    import models
except ImportError:
    models = None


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


def load_model(config, checkpoint_path, device, voxel_size=0.05):
    if torch is None:
        raise RuntimeError("PyTorch is required for pseudo-label generation.")
    if ME is None or models is None:
        raise RuntimeError(
            "MinkowskiEngine and the GCRA models package are required. "
            "Refusing to generate pseudo-labels with a geometric fallback."
        )
    if not checkpoint_path:
        raise ValueError("A pretrained checkpoint is required (--checkpoint or pipeline.source_model).")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")

    model_cfg = config.get('model', {})
    model_name = model_cfg.get('name', 'MinkUNet18')
    in_channels = model_cfg.get('in_feat_size', 1)
    out_channels = model_cfg.get('out_classes', 7)
    if not hasattr(models, model_name):
        raise ValueError(f"Unknown model '{model_name}' in configuration.")
    model_cls = getattr(models, model_name)
    model = model_cls(in_channels=in_channels, out_channels=out_channels)

    print(f"[Generator] Loading weights from {checkpoint_path}")
    try:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = clean_checkpoint_state_dict(state, prefer_prefix='teacher.')
    incompatible = model.load_state_dict(cleaned, strict=False)
    total = len(model.state_dict())
    loaded = total - len(incompatible.missing_keys)
    coverage = loaded / max(total, 1)
    if coverage < 0.90 or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch: loaded {}/{} parameter tensors ({:.1%}); "
            "missing={}, unexpected={}. Check architecture and checkpoint branch."
            .format(loaded, total, coverage,
                    incompatible.missing_keys[:10], incompatible.unexpected_keys[:10])
        )
    model = model.to(device)
    model.eval()
    return model
