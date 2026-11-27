import numpy as np
import pandas as pd
import pytest

from imonet import window_checks as W


def test_near_zero_counts_days_and_runs():
    x = np.ones((1, 10, 3))
    ok = np.ones((1, 10), bool)
    x[0, [2, 5, 6]] = 0.0            # one isolated near-zero day, one run of two
    ok[0, 9] = False                 # a missing day is not counted
    x[0, 9] = 0.0
    day, run = W.near_zero(x, ok, 0.05)
    assert day == pytest.approx(3 / 9)
    assert run == pytest.approx(2 / 9)


def test_window_corr_needs_enough_days():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 100))
    b = a + 0.0
    b[1, 40:] = np.nan               # only 40 common days: still enough
    c = W.window_corr(a, b)
    assert c == pytest.approx([1.0, 1.0])
    b[1, 20:] = np.nan
    assert np.isnan(W.window_corr(a, b)[1])


def write_cell(root, label, d, correct, seed=0):
    rng = np.random.default_rng(seed)
    n = len(correct) // 2
    sta = np.repeat([f"S{i}" for i in range(n // 4)], 4)
    path = root / "C2ST" / label / d / "marginal" / "features"
    path.mkdir(parents=True)
    gen = np.r_[np.zeros(n, int), np.ones(n, int)]
    p = np.where(correct, gen, 1 - gen) * 0.6 + 0.2
    pd.DataFrame({"station": np.r_[sta, sta], "t0": np.r_[np.arange(n), np.arange(n)], "fold": 0,
                  "generated": gen, "p_generated": p}).to_csv(path / "examples.csv", index=False)
    x = rng.normal(size=(n, 64, 3)).astype(np.float32)
    np.savez(path.parents[1] / "windows.npz", real=x, fake=x[::-1].copy(), ok=np.ones((n, 64), bool),
             station=sta, t0=np.arange(n), test=np.ones(n, bool))


def test_compare_accuracy_and_check(tmp_path):
    n = 80
    write_cell(tmp_path, "a", "60km", np.arange(n) % 2 == 0)
    write_cell(tmp_path, "b", "60km", np.ones(n, bool))
    cmp = W.compare_accuracy(tmp_path, "a", "b")
    assert len(cmp) == 1
    assert cmp.accuracy_a[0] == pytest.approx(0.5) and cmp.accuracy_b[0] == pytest.approx(1.0)
    assert cmp.diff_lo[0] <= 0.5 <= cmp.diff_hi[0]
    gaps, corrs = W.check(tmp_path, ["a"], {f"S{i}" for i in range(9)})
    assert set(gaps.eps) == set(W.EPS) and len(corrs) == 6
    assert (gaps.windows == 36).all() and (gaps.stations == 9).all()     # S9 is not scored
