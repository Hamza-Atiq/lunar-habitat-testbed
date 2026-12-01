import numpy as np
from des.claude.shops import Shop, shop_harness


def test_v2_mm1():
    lam, mu = 200 / 8760, 365 / 8760
    vals = [shop_harness(lam, mu, 1, 200 * 8760, np.random.default_rng([5, i])) for i in range(20)]
    m, se = np.mean(vals), np.std(vals, ddof=1) / np.sqrt(len(vals))
    assert abs(m - 8760 / (365 - 200)) <= 3 * se


def test_shop_accumulators():
    sh = Shop(servers=2, mu_per_h=1.0)
    rng = np.random.default_rng(0)
    assert sh.arrive(0.0, "a", rng) is not None      # server free -> (completion time, item)
    assert sh.arrive(0.0, "b", rng) is not None
    assert sh.arrive(0.0, "c", rng) is None          # both busy -> queued
    assert sh.n_in_system == 3
    sh.advance(2.0)
    assert sh.area_n == 6.0 and sh.area_busy == 4.0 and sh.peak == 3
