"""Regression checks against the archived identity-view implementation."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import yaml

from legacy import tta_wrapper as old
from utils import single_view as new
from utils.datasets import kitti_paired
from utils.model_loader import clean_checkpoint_state_dict

try:
    import torch
except ImportError:
    torch = None


class Model:
    def __init__(self):
        self.calls = 0

    def eval(self):
        pass

    def __call__(self, coords, feats=None):
        self.calls += 1
        if feats is None:
            feats, coords = coords.F, coords.C[:, 1:]
        if torch is not None and isinstance(coords, torch.Tensor):
            return torch.cat((coords.float()[:, :2] * .1, feats.float()), dim=1)
        return np.concatenate((coords[:, :2].astype(np.float32) * .1, feats), axis=1)


class SingleViewTests(unittest.TestCase):
    def setUp(self):
        self.coords = np.array([[.001, -.01, .02], [.004, -.02, .03],
                                [-.101, .2, 0], [.05, .02, -.05],
                                [1.01, -.2, 0]], dtype=np.float64)
        self.feats = np.array([[1.], [2.], [3.], [4.], [5.]], dtype=np.float32)

    def verify(self, coords, feats, engine=None, device=None):
        m1, m2 = Model(), Model()
        # Exercise the same quantization in both implementations, with duplicate
        # voxels and negative coordinates. Mocked sparse input is not real CUDA.
        with patch.object(kitti_paired, 'ME', None), patch.object(old, 'ME', engine), patch.object(new, 'ME', engine):
            expected = old.MinkowskiTTAWrapper(m1, voxel_size=.05, num_views=1, device=device)(coords, feats)
            actual = new.SingleViewInference(m2, voxel_size=.05, device=device)(coords, feats)
        self.assertEqual((m1.calls, m2.calls), (1, 1))
        for a,b in zip(actual,expected):
            if torch is not None and isinstance(a,torch.Tensor):
                self.assertTrue(torch.equal(a,b))
            else:
                np.testing.assert_array_equal(a,b)
        self.assertEqual(actual[0].shape, (5, 3))
        self.assertEqual(actual[1].shape, (5,))

    def test_numpy_identity_equivalence(self):
        before = self.coords.copy()
        self.verify(self.coords, self.feats)
        np.testing.assert_array_equal(self.coords, before)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_tensor_identity_equivalence(self):
        coords, feats = torch.tensor(self.coords).float(), torch.tensor(self.feats)
        before = coords.clone()
        self.verify(coords, feats, device=torch.device('cpu'))
        self.assertTrue(torch.equal(coords,before))

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_sparse_forward_identity_equivalence(self):
        class FakeSparseTensor:
            def __init__(self, features, coordinates, device):
                self.F, self.C = features, coordinates
        engine = SimpleNamespace(SparseTensor=FakeSparseTensor)
        self.verify(torch.tensor(self.coords).float(), torch.tensor(self.feats),
                    engine=engine, device=torch.device('cpu'))

    def test_frozen_configuration(self):
        root = Path(__file__).resolve().parent / "configs/adaptation"
        original = yaml.safe_load((root/"temporal_tta_synth4d2kitti.yaml").read_text())
        final = yaml.safe_load((root/"temporal_confidence_synth4d2kitti.yaml").read_text())
        params = dict(original["temporal_tta"])
        params.pop("tta_num_views")
        self.assertEqual(params, final["temporal_transfer"])
        self.assertEqual(original["model"], final["model"])
        self.assertEqual(original["dataset"], final["dataset"])
        self.assertEqual(original["pipeline"]["source_model"], final["pipeline"]["source_model"])
        self.assertNotIn("tta_num_views", final["temporal_transfer"])

    def test_checkpoint_cleaning(self):
        state = {"teacher.model.weight": 1, "student.model.weight": 2, "model.bias": 3}
        self.assertEqual(clean_checkpoint_state_dict(state), old.clean_checkpoint_state_dict(state))

    def test_identity_manifest(self):
        import json
        expected = old.MinkowskiTTAWrapper(Model(), num_views=1).views_config
        self.assertEqual(new.identity_view_metadata(), json.loads(json.dumps(expected)))


if __name__ == "__main__":
    unittest.main()
