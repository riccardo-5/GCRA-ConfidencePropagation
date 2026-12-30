import os
import copy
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
    import pytorch_lightning as pl
    BaseModule = pl.LightningModule
except ImportError:
    class BaseModule(nn.Module if nn else object):
        pass

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

from utils.losses import SoftDICELoss
from legacy.tta_wrapper import MinkowskiTTAWrapper, clean_checkpoint_state_dict
from utils.confidence_transfer import propagate_near_to_far_confidence

try:
    import models
except ImportError:
    models = None


class TemporalTTAPipeline(BaseModule):
    """
    PyTorch Lightning Module for Spatio-Temporal Near-to-Far Confidence Propagation
    with Mean Teacher and Test-Time Augmentation.

    Workflow during training_step:
    1. Teacher model executes test-time augmentation on P_{t-s} and P_t in eval mode with torch.no_grad().
    2. propagate_near_to_far_confidence transfers confidence from dense, near points at t-s
       to sparse, far points at t using SE(3) ego-motion projection and distance-filtered KNN.
    3. Dense point-wise pseudo-labels are mapped to Student's voxel representation via unique_map_t.
    4. Student forward pass on P_t with confidence-weighted loss.
    5. Teacher weights updated via EMA.
    """
    def __init__(self, config, student_model=None):
        super().__init__()
        self.config = config
        self.save_hyperparameters(config) if hasattr(self, 'save_hyperparameters') else None

        # Config sections
        model_cfg = config.get('model', {})
        pipeline_cfg = config.get('pipeline', {})
        self.tta_cfg = config.get('temporal_tta', {})
        dataset_cfg = config.get('dataset', {})

        self.voxel_size = dataset_cfg.get('voxel_size', 0.05)
        self.ignore_label = dataset_cfg.get('ignore_label', -1)
        self.out_classes = model_cfg.get('out_classes', 7)
        self.in_feat_size = model_cfg.get('in_feat_size', 1)
        self.ema_decay = pipeline_cfg.get('ema_decay', 0.999)
        self.learning_rate = pipeline_cfg.get('optimizer', {}).get('lr', 0.0001)

        # 1. Build Student Model
        if student_model is not None:
            self.student = student_model
        elif models is not None and ME is not None:
            model_name = model_cfg.get('name', 'MinkUNet18')
            model_cls = getattr(models, model_name, getattr(models, 'MinkUNet18'))
            self.student = model_cls(in_channels=self.in_feat_size, out_channels=self.out_classes)
        else:
            raise ImportError(
                "MinkowskiEngine and models dependencies (including open3d) are required "
                "to build MinkUNet models when no custom student_model is provided."
            )

        # 2. Build Teacher Model (Frozen copy updated via EMA)
        self.teacher = copy.deepcopy(self.student)
        for param in self.teacher.parameters():
            param.requires_grad = False # the gradients are frozen
        self.teacher.eval()

        # 3. Load Pretrained Source Weights (if specified)
        source_model_path = pipeline_cfg.get('source_model')
        if source_model_path:
            if not os.path.isfile(source_model_path):
                raise FileNotFoundError(
                    f"Configured source checkpoint does not exist: {source_model_path}"
                )
            self._load_pretrained_weights(source_model_path)

        # 4. Initialize test-time augmentation Wrapper
        num_views = self.tta_cfg.get('tta_num_views', 4)
        self.tta_wrapper = MinkowskiTTAWrapper(
            model=self.teacher,
            voxel_size=self.voxel_size,
            num_views=num_views
        )

        # 5. Loss Function
        loss_type = pipeline_cfg.get('loss', 'SoftDICELoss')
        if loss_type == 'SoftDICELoss':
            eps = pipeline_cfg.get('eps', 0.25)
            self.criterion = SoftDICELoss(ignore_label=self.ignore_label, eps=eps)
        else:
            self.criterion = nn.CrossEntropyLoss(ignore_index=self.ignore_label, reduction='none')

    def _load_pretrained_weights(self, checkpoint_path):
        print(f"[TemporalTTAPipeline] Loading pretrained weights from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint.get('state_dict', checkpoint)

        student_state = clean_checkpoint_state_dict(state_dict, prefer_prefix='student.')
        teacher_state = clean_checkpoint_state_dict(state_dict, prefer_prefix='teacher.')

        # Load into Student and Teacher
        student_keys = self.student.load_state_dict(student_state, strict=False)
        teacher_keys = self.teacher.load_state_dict(teacher_state, strict=False)
        total = len(self.student.state_dict())
        loaded = total - len(student_keys.missing_keys)
        coverage = loaded / max(total, 1)
        if coverage < 0.90 or student_keys.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint/model mismatch: loaded {loaded}/{total} tensors ({coverage:.1%}); "
                f"missing={student_keys.missing_keys[:10]}, unexpected={student_keys.unexpected_keys[:10]}"
            )
        teacher_total = len(self.teacher.state_dict())
        teacher_loaded = teacher_total - len(teacher_keys.missing_keys)
        teacher_coverage = teacher_loaded / max(teacher_total, 1)
        if teacher_coverage < 0.90 or teacher_keys.unexpected_keys:
            raise RuntimeError(
                f"Teacher checkpoint mismatch: loaded {teacher_loaded}/{teacher_total} tensors "
                f"({teacher_coverage:.1%}); missing={teacher_keys.missing_keys[:10]}, "
                f"unexpected={teacher_keys.unexpected_keys[:10]}"
            )
        print(f"[TemporalTTAPipeline] Loaded Student={coverage:.1%}, Teacher={teacher_coverage:.1%}")

    @torch.no_grad()
    def update_teacher_ema(self):
        """
        Updates teacher weights via Exponential Moving Average:
        theta'_teacher = decay * theta'_teacher + (1 - decay) * theta_student
        """
        for param_t, param_s in zip(self.teacher.parameters(), self.student.parameters()):
            param_t.data.mul_(self.ema_decay).add_(param_s.data, alpha=1.0 - self.ema_decay)
        # Also sync batch norm running stats
        for buf_t, buf_s in zip(self.teacher.buffers(), self.student.buffers()):
            buf_t.data.copy_(buf_s.data)

    def forward(self, sparse_tensor):
        return self.student(sparse_tensor)

    def training_step(self, batch, batch_idx):
        device = self.device if hasattr(self, 'device') else batch['coordinates_t'].device
        batch_size = batch['batch_size']

        voxel_targets_list = []
        voxel_weights_list = []
        total_transferred = 0

        # Process each item in batch independently for TTA and Spatio-Temporal KNN
        for b in range(batch_size):
            coords_tm_s = batch['raw_coords_tm_s'][b].to(device)
            feats_tm_s = batch['raw_feats_tm_s'][b].to(device)
            coords_t = batch['raw_coords_t'][b].to(device)
            feats_t = batch['raw_feats_t'][b].to(device)
            rel_pose = batch['rel_pose_tm_s_to_t'][b].to(device)
            u_map_t = batch['unique_map_t'][b].to(device)

            # Step 1: Teacher TTA Inference on P_{t-s} and P_t
            with torch.no_grad():
                self.teacher.eval()
                probs_tm_s, conf_tm_s = self.tta_wrapper(coords_tm_s, feats_tm_s)
                probs_t, conf_t = self.tta_wrapper(coords_t, feats_t)

                # Step 2: Near-to-Far Spatio-Temporal Confidence Propagation
                temporal_valid = batch.get('temporal_pair_valid', [True] * batch_size)[b]
                if torch.is_tensor(temporal_valid):
                    temporal_valid = bool(temporal_valid.item())
                if temporal_valid:
                    transfer_res = propagate_near_to_far_confidence(
                        coords_tm_s=coords_tm_s,
                        probs_tm_s=probs_tm_s,
                        coords_t=coords_t,
                        probs_t=probs_t,
                        T_t_from_tm_s=rel_pose,
                        r_near=self.tta_cfg.get('r_near', 20.0),
                        r_far=self.tta_cfg.get('r_far', 25.0),
                        conf_thresh_high=self.tta_cfg.get('conf_thresh_high', 0.85),
                        conf_thresh_low=self.tta_cfg.get('conf_thresh_low', 0.70),
                        knn_k=self.tta_cfg.get('knn_k', 5),
                        max_nn_dist=self.tta_cfg.get('max_nn_dist', 0.30),
                        fusion_alpha=self.tta_cfg.get('fusion_alpha', 0.80),
                        handle_dynamic_icp=self.tta_cfg.get('handle_dynamic_icp', False),
                        tau_pseudo=self.tta_cfg.get('tau_pseudo', 0.60),
                        ignore_label=self.ignore_label
                    )
                else:
                    conf_t, pred_t = torch.max(probs_t, dim=1)
                    pred_t = pred_t.clone()
                    pred_t[conf_t < self.tta_cfg.get('tau_pseudo', 0.60)] = self.ignore_label
                    transfer_res = {
                        'pseudo_labels': pred_t,
                        'confidence': conf_t,
                        'num_transferred': 0,
                    }

                pseudo_labels_t = transfer_res['pseudo_labels']  # (M,)
                refined_conf_t = transfer_res['confidence']      # (M,)
                num_transferred = transfer_res['num_transferred']
                total_transferred += num_transferred

                # Step 3: Map dense pseudo-labels & confidence to Student's voxel grid
                voxel_target = pseudo_labels_t[u_map_t]
                voxel_weight = refined_conf_t[u_map_t]

                voxel_targets_list.append(voxel_target)
                voxel_weights_list.append(voxel_weight)

        all_voxel_targets = torch.cat(voxel_targets_list, dim=0).to(device)
        all_voxel_weights = torch.cat(voxel_weights_list, dim=0).to(device)

        # Step 4: Student Forward Pass on Voxelized P_t
        if ME is not None:
            student_sparse_input = ME.SparseTensor(
                features=batch['features_t'].to(device),
                coordinates=batch['coordinates_t'].to(device)
            )
            student_out = self.student(student_sparse_input)
            student_logits = student_out.F if hasattr(student_out, 'F') else student_out
        else:
            student_logits = self.student(batch['coordinates_t'].to(device), batch['features_t'].to(device))

        # Step 5: Compute Confidence-Weighted Loss
        if isinstance(self.criterion, SoftDICELoss):
            loss = self.criterion(
                output=student_logits,
                target=all_voxel_targets,
                score=all_voxel_weights,
                loss_method_num=2
            )
        else:
            raw_ce = self.criterion(student_logits, all_voxel_targets)
            valid_mask = (all_voxel_targets != self.ignore_label)
            if torch.sum(valid_mask) > 0:
                valid_weights = all_voxel_weights[valid_mask]
                loss = torch.sum(raw_ce[valid_mask] * valid_weights) / (torch.sum(valid_weights) + 1e-6)
            else:
                loss = student_logits.sum() * 0.0

        # Logging
        mean_conf = torch.mean(all_voxel_weights).item()
        if hasattr(self, 'log'):
            self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log('train/mean_confidence', mean_conf, on_step=True, prog_bar=True)
            self.log('train/transferred_points', float(total_transferred), on_step=True, prog_bar=True)

        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Update Teacher weights via EMA after optimizer.step()
        self.update_teacher_ema()

    def configure_optimizers(self):
        opt_cfg = self.config.get('pipeline', {}).get('optimizer', {})
        opt_name = opt_cfg.get('name', 'Adam')
        lr = opt_cfg.get('lr', self.learning_rate)
        if opt_name == 'Adam':
            optimizer = torch.optim.Adam(self.student.parameters(), lr=lr)
        elif opt_name == 'SGD':
            momentum = opt_cfg.get('momentum', 0.9)
            weight_decay = opt_cfg.get('weight_decay', 1e-4)
            optimizer = torch.optim.SGD(self.student.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(self.student.parameters(), lr=lr)
        scheduler_cfg = self.config.get('pipeline', {}).get('scheduler', {})
        opt_scheduler_enabled = opt_cfg.get('scheduler', False)
        scheduler_name = scheduler_cfg.get('scheduler_name')
        if opt_scheduler_enabled and scheduler_name == 'ExponentialLR':
            gamma = scheduler_cfg.get('gamma', 0.99)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
            return {'optimizer': optimizer, 'lr_scheduler': scheduler}
        return optimizer
