"""Deterministic boundary and conservation checks; run with unittest."""
import unittest
import importlib.util


class SimulationTests(unittest.TestCase):
    def test_implementation_exists(self):
        self.assertIsNotNone(importlib.util.find_spec('sim'))

    def test_horizon_includes_removal_and_clips_downtime(self):
        from sim import simulate, Config
        c = Config(n=1, alpha=1e-100, tau=10, hr=4.8)
        x = simulate(1, 10, 'new', 1, c)
        self.assertEqual(x['n_pm'], 1)
        self.assertEqual(x['A'], 1)
        x = simulate(1, 12, 'new', 1, c)
        self.assertAlmostEqual(x['A'], 10 / 12)
        self.assertEqual(x['mean_wait_h'], 0)

    def test_zero_spares_and_finite_buffer(self):
        from sim import simulate, Config
        x = simulate(0, 1000, 'new', 42,
                     Config(n=45, alpha=8760, tau=float('inf'), q=1), audit=True)
        self.assertEqual(x['frac_stockout'], 1)
        self.assertGreater(x['max_external'], 0)
        self.assertLessEqual(x['max_repair'], 1)
        self.assertGreater(x['mean_wait_h'], 240)

    def test_analytic_tails(self):
        from analytic import calculate
        x = calculate(0, 1)
        self.assertEqual(x['p_ge_fleet'], 1)
        self.assertLess(x['p_gt_fleet'], 1)
        self.assertGreater(x['A_gt_fleet'], x['A_ge_fleet'])


if __name__ == '__main__':
    unittest.main()
