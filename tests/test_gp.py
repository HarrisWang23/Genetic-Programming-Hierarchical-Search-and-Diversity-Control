import random
import unittest
from types import SimpleNamespace

import numpy as np

from gp.data import panel, simulate, target
from gp.metrics import backtest, daily_ic, signature
from gp.search import search
from gp.tree import breed, grow


class Tests(unittest.TestCase):
    def test_target_timing(self):
        a = np.arange(1., 10.)[:, None]
        for h in (1, 5):
            y = target(a, h)
            self.assertAlmostEqual(y[0, 0], (2+h)/2-1)
            self.assertTrue(np.isnan(y[-h-1:]).all())

    def test_no_future_inputs(self):
        _, x = panel(simulate(1, 80, 12))
        rng = random.Random(9)
        for _ in range(20):
            tree = grow(rng, 3)
            truncated = {k: a[:40] for k, a in x.items()}
            np.testing.assert_allclose(tree.evaluate(x)[:40], tree.evaluate(truncated))

    def test_crossover(self):
        rng = random.Random(8)
        for d in range(1, 5):
            for _ in range(20):
                a, b = grow(rng, d), grow(rng, d)
                self.assertTrue(all(c.depth == d for c in breed(rng, a, b, .5)))

    def test_similarity(self):
        a, b = np.random.default_rng(7).normal(size=(2, 60, 15))
        self.assertAlmostEqual(signature(a, "exact") @ signature(b, "exact"),
                               daily_ic(a, b).mean())
        z = signature(a, "pca")
        self.assertAlmostEqual(abs(z @ signature(-a, "pca")), 1.)

    def test_archive(self):
        _, x = panel(simulate(0, 80, 15))
        cfg = SimpleNamespace(seed=4, population=10, depth=2, mutation=.2,
                              rounds=8, warm=2)
        args = ({k: v[:-2] for k, v in x.items()}, target(x["open"], 1)[10:-2],
                10, cfg, "exact")
        pool, _ = search(*args)
        self.assertEqual(pool, search(*args)[0])
        self.assertGreater(len(pool), 1)
        z = np.stack([signature(c.tree.evaluate(x)[10:-2], "exact") for c in pool])
        self.assertLess(abs(z @ z.T - np.eye(len(z))).max(), .7)

    def test_costs_and_holding(self):
        scores = np.tile(np.arange(10.), (10, 1))
        df = backtest(scores, scores*0, np.arange(16), 5, 10)
        self.assertEqual(df.entry.tolist(), [1, 6])
        self.assertEqual(df.exit.tolist(), [6, 11])
        self.assertAlmostEqual(df.q5_nav.iloc[-1], .999**2)

    def test_missing_data(self):
        with self.assertRaises(ValueError):
            panel(simulate(2).iloc[1:])
