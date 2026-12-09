"""Regression tests for temporal pairing and confidence-weighted supervision.

Run from the GCRA directory with: python -m unittest test_reliability_fixes
"""
import unittest
import numpy as np

from utils.confidence_transfer import propagate_near_to_far_confidence

try:
    import torch
except ImportError:
    torch = None

from utils.datasets.kitti_paired import SemanticKITTIPairedDataset

if torch is not None:
    from utils.losses import SoftDICELoss


class TemporalPairingTests(unittest.TestCase):
    def test_first_frame_has_no_temporal_predecessor(self):
        dataset = SemanticKITTIPairedDataset.__new__(SemanticKITTIPairedDataset)
        dataset.poses = {"08": None}
        dataset.min_ego_distance = 0.0
        dataset.frame_step_s = 15
        self.assertIsNone(dataset.find_past_frame_idx("08", 0))

    def test_insufficient_history_does_not_self_pair(self):
        dataset = SemanticKITTIPairedDataset.__new__(SemanticKITTIPairedDataset)
        dataset.poses = {"08": None}
        dataset.min_ego_distance = 0.0
        dataset.frame_step_s = 15
        self.assertIsNone(dataset.find_past_frame_idx("08", 3))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ConfidenceWeightedDiceTests(unittest.TestCase):
    def test_zero_confidence_point_has_no_effect(self):
        criterion = SoftDICELoss(ignore_label=-1, eps=0.0)
        logits = torch.tensor([[3.0, 0.0], [0.0, 3.0]], requires_grad=True)
        targets = torch.tensor([0, 1])
        weighted = criterion(
            logits, targets, score=torch.tensor([1.0, 0.0]), loss_method_num=2
        )
        single = criterion(
            logits[:1], targets[:1], score=torch.tensor([1.0]), loss_method_num=2
        )
        self.assertTrue(torch.allclose(weighted, single, atol=1e-6))

    def test_weighted_loss_has_finite_gradients(self):
        criterion = SoftDICELoss(ignore_label=-1, eps=0.0)
        logits = torch.randn(4, 3, requires_grad=True)
        targets = torch.tensor([0, 1, 2, -1])
        scores = torch.tensor([0.9, 0.5, 0.2, 0.0])
        loss = criterion(logits, targets, score=scores, loss_method_num=2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())



class DynamicAlignmentGuardTests(unittest.TestCase):
    def test_dynamic_icp_flag_fails_explicitly_instead_of_running_centroid_shift(self):
        coords_src = np.tile(np.array([[10.0, 0.0, 0.0]], dtype=np.float32), (12, 1))
        coords_tgt = np.tile(np.array([[30.0, 0.0, 0.0]], dtype=np.float32), (12, 1))
        probs_src = np.tile(np.array([[0.95] + [0.05 / 6] * 6], dtype=np.float32), (12, 1))
        probs_tgt = np.tile(np.array([[0.35] + [0.65 / 6] * 6], dtype=np.float32), (12, 1))
        with self.assertRaises(NotImplementedError):
            propagate_near_to_far_confidence(
                coords_tm_s=coords_src,
                probs_tm_s=probs_src,
                coords_t=coords_tgt,
                probs_t=probs_tgt,
                T_t_from_tm_s=np.eye(4, dtype=np.float32),
                handle_dynamic_icp=True,
            )


if __name__ == "__main__":
    unittest.main()
