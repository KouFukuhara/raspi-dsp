import unittest

import numpy as np

from script.raspi_drc import robust_search as rs


class RobustSearchTest(unittest.TestCase):
    def test_limits_are_per_recording(self):
        baseline = np.ones((2, 2))
        candidates = [baseline, [[0, 0], [1.2, 0]], [[1, np.nan], [0, 0]], [[0, 1], [1, 1]]]
        scores = rs.loss(candidates, baseline, [1, 1], [1, 1], [.1, .1], .5)
        np.testing.assert_allclose(scores, [0, np.inf, np.inf, -.125])
        with self.assertRaises(ValueError):
            rs.loss(candidates, baseline, [1, 1], [1, 0], [.1, .1], .5)

    def test_holdout_used_once_and_never_reselected(self):
        history = []
        def train(x):
            self.assertLessEqual(abs(x).max(), 1)
            return np.sum((x-.4)**2, axis=1)-.32
        args = dict(dimensions=2, seed=7, batches=15, batch_size=32)
        trial = rs.refine(train, checkpoint=history.append, **args)
        self.assertLess(trial.loss, -.31)
        self.assertTrue(np.all(np.diff([v.loss for v in history]) < 0))
        np.testing.assert_array_equal(trial.parameters, rs.refine(train, **args).parameters)
        calls = []
        def reject(x):
            calls.append(len(x))
            return [np.inf]
        self.assertEqual(rs.confirm(trial, reject).loss, 0)
        self.assertEqual(calls, [1])
        self.assertIs(rs.confirm(trial, train), trial)

    def test_no_feasible_improvement_keeps_original(self):
        trial = rs.refine(lambda x: np.full(len(x), np.nan), 3, seed=0, batches=2, batch_size=8)
        np.testing.assert_array_equal(trial.parameters, np.zeros(3))
        self.assertEqual(trial.loss, 0)
        with self.assertRaises(ValueError):
            rs.refine(lambda x: [0], 2, seed=0, batches=1, batch_size=3)

    def test_delay_does_not_cross_invalid_bins(self):
        f = np.arange(100., 1200., 25.)
        h = np.exp(-2j*np.pi*f[None, :]*np.array([[.001], [.002]]))
        mask = np.ones(len(f), bool)
        mask[20] = False
        h[:, 20] = np.nan
        h[:, 21:] *= -1
        phase, delay = rs.phase_errors(f, h, mask, (150, 1150), 3)
        np.testing.assert_allclose(delay, [1., 2.])
        self.assertTrue(np.isfinite(phase).all())
        with self.assertRaises(ValueError):
            rs.phase_errors(f, h, mask, (590, 610), 3)
