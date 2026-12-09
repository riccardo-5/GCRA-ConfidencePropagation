import os
import argparse
from pathlib import Path
from contextlib import nullcontext
import yaml
import numpy as np
from tqdm import tqdm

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

from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
from utils.tta_wrapper import MinkowskiTTAWrapper, clean_checkpoint_state_dict
from utils.confidence_transfer import propagate_near_to_far_confidence


def parse_args():
    parser = argparse.ArgumentParser(description="Offline Spatio-Temporal TTA & Confidence Transfer Pseudo-Label Generator")
    parser.add_argument('--config', type=str, default='configs/adaptation/temporal_tta_synth4d2kitti.yaml',
                        help='Path to YAML configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to pretrained teacher model checkpoint (overrides config)')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Path to SemanticKITTI dataset sequences folder')
    parser.add_argument('--sequences', nargs='+', default=['08'],
                        help='List of sequence IDs to process (e.g. 08 or 00 01 08)')
    parser.add_argument('--output_dir', type=str, default='predictions/temporal_tta',
                        help='Directory to save output binary .label files')
    parser.add_argument('--voxel_size', type=float, default=None,
                        help='Voxel quantization size in meters')
    parser.add_argument('--tta_views', type=int, default=None,
                        help='Number of TTA views per scan')
    parser.add_argument('--frame_step_s', type=int, default=None,
                        help='Delta s for temporal frame pairing')
    parser.add_argument('--min_ego_dist', type=float, default=None,
                        help='Minimum ego-motion distance for past frame selection')
    parser.add_argument('--remap_to_kitti_id', action='store_true', default=True,
                        help='Remap 7-class learning labels back to standard SemanticKITTI IDs')
    parser.add_argument('--no_remap_to_kitti_id', action='store_false', dest='remap_to_kitti_id',
                        help='Keep 7-class learning IDs instead of remapping to SemanticKITTI IDs')
    parser.add_argument('--save_confidence', action='store_true', default=False,
                        help='Also save float32 confidence vector .npy per scan')
    parser.add_argument('--device', type=str, default='cuda' if (torch and torch.cuda.is_available()) else 'cpu',
                        help='Compute device (cuda or cpu)')
    return parser.parse_args()


def _resolve_path(path, config_path):
    """Resolve relative paths against the config directory, then the working directory."""
    if not path:
        return None
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    config_candidate = (Path(config_path).resolve().parent / candidate).resolve()
    if config_candidate.exists():
        return str(config_candidate)
    return str(candidate.resolve())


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


def main():
    args = parse_args()

    # 1. Load config
    config = {}
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Configuration file not found: {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f) or {}

    tta_cfg = config.get('temporal_tta', {})
    pipeline_cfg = config.get('pipeline', {})

    dataset_cfg = config.get('dataset', {})
    checkpoint = args.checkpoint if args.checkpoint is not None else pipeline_cfg.get('source_model')
    checkpoint = _resolve_path(checkpoint, args.config)
    dataset_path = args.dataset_path if args.dataset_path is not None else dataset_cfg.get('dataset_path', 'data/SemanticKITTI/data/sequences')
    voxel_size = args.voxel_size if args.voxel_size is not None else dataset_cfg.get('voxel_size', 0.05)
    num_views = args.tta_views if args.tta_views is not None else tta_cfg.get('tta_num_views', 4)
    frame_step_s = args.frame_step_s if args.frame_step_s is not None else tta_cfg.get('frame_step_s', 15)
    min_ego_distance = args.min_ego_dist if args.min_ego_dist is not None else tta_cfg.get('min_ego_distance', 10.0)

    # 2. Setup Device and Model
    device = torch.device(args.device) if torch else None
    model = load_model(config, checkpoint, device, voxel_size=voxel_size)

    # 3. Setup TTA Wrapper
    tta_wrapper = MinkowskiTTAWrapper(
        model=model,
        voxel_size=voxel_size,
        num_views=num_views,
        device=device
    )

    # Label inverse mapping
    # 7-class learning map to SemanticKITTI IDs:
    # 0: vehicle (10), 1: pedestrian (30), 2: road (40), 3: sidewalk (48), 4: terrain (72), 5: manmade (50), 6: vegetation (70), -1: unlabeled (0)
    learning_map_inv = {
        -1: 0,
        0: 10,
        1: 30,
        2: 40,
        3: 48,
        4: 72,
        5: 50,
        6: 70
    }

    # 4. Iterate over sequences
    for seq in args.sequences:
        seq_str = f"{int(seq):02d}" if str(seq).isdigit() else str(seq)
        print(f"\n=======================================================")
        print(f" Processing Sequence {seq_str} ...")
        print(f"=======================================================")

        dataset = SemanticKITTIPairedDataset(
            dataset_path=dataset_path,
            sequence=seq_str,
            phase='all',
            frame_step_s=frame_step_s,
            min_ego_distance=min_ego_distance,
            voxel_size=voxel_size,
            use_intensity=config.get('dataset', {}).get('use_intensity', False)
        )

        if len(dataset) == 0:
            print(f"[Warning] Sequence {seq_str} has 0 scans found in {dataset_path}. Skipping.")
            continue

        pred_dir = os.path.join(args.output_dir, 'sequences', seq_str, 'predictions')
        conf_dir = os.path.join(args.output_dir, 'sequences', seq_str, 'confidence')
        os.makedirs(pred_dir, exist_ok=True)
        if args.save_confidence:
            os.makedirs(conf_dir, exist_ok=True)

        total_points = 0
        total_transferred = 0

        pbar = tqdm(range(len(dataset)), desc=f"Seq {seq_str}")
        for idx in pbar:
            sample = dataset[idx]
            frame_t = sample['frame_t']

            coords_t = sample['raw_coords_t']
            feats_t = sample['raw_feats_t']
            coords_tm_s = sample['raw_coords_tm_s']
            feats_tm_s = sample['raw_feats_tm_s']
            rel_pose = sample['rel_pose_tm_s_to_t']

            if torch is not None and device is not None:
                coords_t = coords_t.to(device)
                feats_t = feats_t.to(device)
                coords_tm_s = coords_tm_s.to(device)
                feats_tm_s = feats_tm_s.to(device)
                rel_pose = rel_pose.to(device)

            with torch.no_grad() if torch else nullcontext():
                # 1. TTA on P_{t-s} and P_t
                probs_tm_s, conf_tm_s = tta_wrapper(coords_tm_s, feats_tm_s)
                probs_t, conf_t = tta_wrapper(coords_t, feats_t)

                # 2. Spatio-temporal near-to-far confidence transfer
                if sample.get('temporal_pair_valid', False):
                    transfer_res = propagate_near_to_far_confidence(
                        coords_tm_s=coords_tm_s,
                        probs_tm_s=probs_tm_s,
                        coords_t=coords_t,
                        probs_t=probs_t,
                        T_t_from_tm_s=rel_pose,
                        r_near=tta_cfg.get('r_near', 20.0),
                        r_far=tta_cfg.get('r_far', 25.0),
                        conf_thresh_high=tta_cfg.get('conf_thresh_high', 0.85),
                        conf_thresh_low=tta_cfg.get('conf_thresh_low', 0.70),
                        knn_k=tta_cfg.get('knn_k', 5),
                        max_nn_dist=tta_cfg.get('max_nn_dist', 0.30),
                        fusion_alpha=tta_cfg.get('fusion_alpha', 0.80),
                        handle_dynamic_icp=tta_cfg.get('handle_dynamic_icp', False),
                        tau_pseudo=tta_cfg.get('tau_pseudo', 0.60),
                        ignore_label=config.get('dataset', {}).get('ignore_label', -1)
                    )
                else:
                    conf_t, pred_t = torch.max(probs_t, dim=1) if torch is not None and isinstance(probs_t, torch.Tensor) else (np.max(probs_t, axis=1), np.argmax(probs_t, axis=1))
                    if torch is not None and isinstance(probs_t, torch.Tensor):
                        labels_t = pred_t.clone()
                        labels_t[conf_t < tta_cfg.get('tau_pseudo', 0.60)] = config.get('dataset', {}).get('ignore_label', -1)
                        transfer_res = {'pseudo_labels': labels_t, 'confidence': conf_t, 'num_transferred': 0}
                    else:
                        labels_t = pred_t.copy()
                        labels_t[conf_t < tta_cfg.get('tau_pseudo', 0.60)] = config.get('dataset', {}).get('ignore_label', -1)
                        transfer_res = {'pseudo_labels': labels_t, 'confidence': conf_t, 'num_transferred': 0}

            pseudo_labels = transfer_res['pseudo_labels']
            conf = transfer_res['confidence']
            n_trans = transfer_res['num_transferred']

            total_points += coords_t.shape[0]
            total_transferred += n_trans

            # Convert to NumPy for saving
            if torch is not None and isinstance(pseudo_labels, torch.Tensor):
                pseudo_labels_np = pseudo_labels.detach().cpu().numpy()
                conf_np = conf.detach().cpu().numpy()
            else:
                pseudo_labels_np = np.asarray(pseudo_labels)
                conf_np = np.asarray(conf)

            # Map to standard SemanticKITTI IDs if requested
            if args.remap_to_kitti_id:
                remapped_labels = np.zeros_like(pseudo_labels_np, dtype=np.uint32)
                for c_learn, c_kitti in learning_map_inv.items():
                    remapped_labels[pseudo_labels_np == c_learn] = c_kitti
                out_labels = remapped_labels
            else:
                out_labels = np.maximum(0, pseudo_labels_np).astype(np.uint32)

            # Save in SemanticKITTI uint32 binary format
            save_path = os.path.join(pred_dir, f"{frame_t:06d}.label")
            out_labels.astype(np.uint32).tofile(save_path)

            if args.save_confidence:
                conf_save_path = os.path.join(conf_dir, f"{frame_t:06d}.npy")
                np.save(conf_save_path, conf_np.astype(np.float32))

            pbar.set_postfix({'transferred': f"{n_trans} pts"})

        trans_pct = (100.0 * total_transferred / total_points) if total_points > 0 else 0.0
        print(f"[Done] Seq {seq_str}: Saved predictions to {pred_dir}")
        print(f"       Transferred confidence to {total_transferred}/{total_points} points ({trans_pct:.2f}%)\n")


if __name__ == '__main__':
    main()
