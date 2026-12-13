"""Run from GCRA/scripts with the CPU audit dependencies."""
import unittest
import numpy as np
from validate_kiss import check, errors, geometry, pairs, relative


class PoseAudit(unittest.TestCase):
    def test_direction_and_world_invariance(self):
        a = np.eye(4)
        b = np.array([[0., -1, 0, 3], [1., 0, 0, 2],
                      [0., 0, 1, 0], [0., 0, 0, 1]])
        transform = relative([a, b], 0, 1)
        np.testing.assert_allclose(transform @ [3, 3, 0, 1], [1, 0, 0, 1])
        np.testing.assert_allclose(relative([b, b @ b], 0, 1), transform)
        self.assertAlmostEqual(errors(a, b)['deg'], 90.)
        self.assertAlmostEqual(errors(a, b)['m'], 13**.5)
        self.assertEqual(geometry(np.array([[3., 3., 0.]]),
                                  np.array([[1., 0., 0.]]), transform)['overlap'], 1.)

    def test_sampling(self):
        p = np.repeat(np.eye(4)[None], 17, axis=0)
        self.assertEqual(list(pairs(p)), [(0, 15), (1, 16)])
        p[1, 0, 3] = 10.
        self.assertEqual(list(pairs(p))[:2], [(0, 1), (1, 2)])

    def test_invalid(self):
        for x in (-1., np.nan, 2.):
            with self.assertRaises(ValueError):
                check(np.diag([x, 1., 1., 1.]))
