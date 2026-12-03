"""Step removal with postseismic motion after the step (docs/00-design.md
§6.4), on the synthetic cube of the amplitude scan's tests."""

import numpy as np
import pandas as pd
import pytest

from imonet import experiment_postseismic as PS
from imonet.baselines import IDW, Zero
from imonet.evaluate import Setup, network
from imonet.experiment_b import Predictor
from imonet.kriging import Covariance
from imonet.step_removal import StepRemoved

from test_data import synthetic_cube
from test_experiment_steps import L, STEPS, T0, step_event

LATER = dict(later=(20,), half_width=5)                     # a 64-day window holds no day 30
CASES = ((0.0, None), (0.3, 20.0), (0.3, 5.0))
COV = Covariance(s_cm=(1.0,) * 3, s_r=(1.0,) * 3, ell_km=(100.0,) * 3, s_n=(0.1,) * 3)


@pytest.fixture(scope="module")
def setup():
    return Setup(synthetic_cube(), STEPS)


def rows(setup, method, ev, amps=(0.3,), cases=CASES):
    pred = Predictor(method, setup, network(setup.cube, None, 0), length=L, k=6)
    return pd.DataFrame(PS.score(pred, setup.cube, ev, amps, cases, quiet_days=12, **LATER))


def test_decay_reaches_the_ratio_on_day_90_and_keeps_the_pattern(setup):
    cube = setup.cube
    assert PS.decay(200, 20.0)[[0, 90]] == pytest.approx([0.0, 1.0])
    assert PS.decay(200, 5.0)[10] > PS.decay(200, 20.0)[10]              # a short τ moves early
    ev = step_event(cube, np.linspace(1.0, 10.0, cube.n_sta))
    sta, plain = PS.signal(cube, ev)
    _, with_decay = PS.signal(cube, ev, 0.3, 20.0)
    extra = with_decay - plain
    assert np.allclose(extra[:, 90, 0], 0.3 * plain[:, -1, 0], rtol=1e-5) and np.abs(extra[:, 0]).max() == 0
    assert np.allclose(extra[:, 30, 0] / plain[:, -1, 0], extra[0, 30, 0] / plain[0, -1, 0], rtol=1e-5)
    pc = PS.planted(cube, ev, 0.3, 20.0)
    diff = np.where(np.isfinite(cube.r), pc.r - cube.r, 0.0)
    assert np.abs(diff[:, :T0]).max() == 0 and diff[sta[-1], T0 + 90, 0] == pytest.approx(13.0, rel=1e-3)
    assert PS.case_name(0.0, None) == "none" and PS.case_name(0.3, 5.0) == "r0.3_tau5"


def test_the_step_estimate_takes_in_part_of_the_decay(setup):
    cube = setup.cube
    ev = step_event(cube, np.full(cube.n_sta, 5.0))
    est = pd.DataFrame(PS.step_estimates(cube, ev, network(cube, None, 0), setup, CASES, length=L))
    med = est.groupby("case").est_ratio_h.median()
    assert med["none"] == pytest.approx(1.0, abs=1e-3)                  # a step alone is estimated exactly
    assert 1.0 < med["r0.3_tau20"] < med["r0.3_tau5"] < 1.3             # faster decay, more of it taken for step
    assert est[est.case == "none"].est_ratio_h.std() < 1e-3


def test_a_linear_method_passes_step_and_decay_on_alike(setup):
    cube = setup.cube
    ev = step_event(cube, np.full(cube.n_sta, 5.0))                     # everyone moves alike
    df = rows(setup, IDW(10.0), ev)
    assert set(df.case) == {"none", "r0.3_tau20", "r0.3_tau5"} and len(df) > 0
    assert df.groupby("case").rho_h.median().to_numpy() == pytest.approx(1.0, abs=0.05)
    assert np.allclose(df.noise_log2, 0.0, atol=1e-6)
    post = df[df.case != "none"]
    assert post.post_rho_20.notna().any() and post.post_rho_20.median() == pytest.approx(1.0, abs=0.05)
    assert df[df.case == "none"].get("post_rho_20", pd.Series(dtype=float)).isna().all()
    assert (rows(setup, Zero(), ev).rho_h.abs() < 1e-9).all()


def test_step_removal_is_scored_and_the_rule_reads_the_stored_tables(setup, tmp_path):
    cube = setup.cube
    ev = step_event(cube, np.full(cube.n_sta, 5.0))
    method = StepRemoved(Zero(), COV, step_days=(T0,))
    df = rows(setup, method, ev)
    med = df.groupby("case").rho_h.median()
    assert med["none"] > 0.5                                             # the kriged offset is passed on
    # zero generates nothing, so nothing of the decay is passed on beyond what the step estimate took in
    assert df[df.case != "none"].post_rho_20.abs().median() < 0.5

    out = tmp_path / PS.FOLDER / "m" / "full_s0"
    out.mkdir(parents=True)
    table = pd.DataFrame({"amplitude_m": [0.3] * 6 + [3.0] * 6, "case": ["none", "none", "a", "a", "b", "b"] * 2,
                          "rho_h": [1.0, 1.0, 0.9, 0.9, 0.7, 0.7, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0],
                          "noise_log2": [0.0] * 10 + [0.3, 0.3]})
    table.to_csv(out / "targets.csv", index=False)
    v = PS.verdict(tmp_path, "m", "full").set_index(["amplitude_m", "case"])
    assert list(v["pass"]) == [True, False, True, False]
    assert not v.loc[(0.3, "b"), "rho_ok"] and not v.loc[(3.0, "b"), "noise_ok"] and v.loc[(3.0, "b"), "rho_ok"]
    assert v.loc[(0.3, "a"), "rho_ratio"] == pytest.approx(0.9)
    s = PS.summarise(df, pd.DataFrame(PS.step_estimates(cube, ev, network(cube, None, 0), setup, CASES, length=L)))
    assert set(s["by_amplitude"]["0.3"]) == set(df.case) and "post_rho_20_median" in s["by_amplitude"]["0.3"]["r0.3_tau5"]
    assert s["step_estimate"]["none"]["est_ratio_h_median"] == pytest.approx(1.0, abs=1e-3)
