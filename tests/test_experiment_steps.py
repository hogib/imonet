import numpy as np
import pandas as pd
import pytest

from imonet import events as ev_mod
from imonet import experiment_steps as P2
from imonet.baselines import IDW, IDWNoise, Zero
from imonet.evaluate import Setup, network
from imonet.experiment_b import Event, Predictor, event_signal

from test_data import synthetic_cube

L = 64
T0 = 100
STEPS = pd.DataFrame(columns=["sta", "date", "kind", "info", "radius_km", "dist_km", "mag"])


def step_event(cube, east_mm: np.ndarray, t0: int = T0) -> Event:
    """An eastward step of east_mm (S) at day t0, as one unit-slip source."""
    tp = ev_mod.EventTemplate(name="test", slip_senses=("rlss",), length_km=1.0, top_km=0.0, bottom_km=1.0,
                              slip_m=1.0, time="ramp", duration_days=1.0)
    green = np.zeros((cube.n_sta, 3, 1))
    green[:, 0, 0] = east_mm / 1000.0
    moving = east_mm > 0
    placed = ev_mod.PlacedEvent(tp, "none", np.array([0]), np.array([1.0]), 180.0, np.zeros(1), green,
                                (float(cube.lon[moving].mean()), float(cube.lat[moving].mean())))
    return Event(0, placed, t0, t0 + 1, np.abs(east_mm), float("nan"))


@pytest.fixture(scope="module")
def setup():
    return Setup(synthetic_cube(), STEPS)


def rows(setup, method, ev, amps=(0.01, 0.1, 1.0)):
    pred = Predictor(method, setup, network(setup.cube, None, 0), length=L, k=6)
    return pd.DataFrame(P2.score(pred, setup.cube, ev, amps, quiet_days=12))


def test_scaling_sets_the_largest_offset(setup):
    cube = setup.cube
    ev = step_event(cube, np.linspace(1.0, 10.0, cube.n_sta))
    big = P2.scaled(ev, 2.0)
    assert big.peak_h.max() == pytest.approx(2000.0)
    _, s1 = event_signal(cube, ev)
    _, s2 = event_signal(cube, big)
    assert np.allclose(s2, s1 * 200.0, rtol=1e-5)


def test_a_linear_method_responds_the_same_at_every_amplitude(setup):
    cube = setup.cube
    ev = step_event(cube, np.full(cube.n_sta, 5.0))                       # everyone steps alike
    df = rows(setup, IDW(10.0), ev)
    seen = df[df.role == "seen"]
    assert len(seen) > 0
    by_amp = seen.pivot(index="station", columns="amplitude_m", values="rho_h")
    assert np.allclose(by_amp.to_numpy(), by_amp.iloc[:, :1].to_numpy(), atol=1e-4)
    assert seen.rho_h.median() == pytest.approx(1.0, abs=0.05)
    assert np.allclose(seen.noise_log2, 0.0, atol=1e-6)                   # the step leaves the rest unchanged


def test_zero_passes_nothing_on(setup):
    cube = setup.cube
    df = rows(setup, Zero(), step_event(cube, np.full(cube.n_sta, 5.0)))
    seen = df[df.role == "seen"]
    assert len(seen) > 0 and (seen.rho_h.abs() < 1e-9).all() and np.allclose(seen.err_rel_h, 1.0)


def test_outside_targets_get_a_leak_that_does_not_depend_on_amplitude(setup):
    cube = setup.cube
    east = np.where(np.arange(cube.n_sta) < 20, 10.0, 0.0)                 # southern rows only
    df = rows(setup, IDW(1000.0), step_event(cube, east))
    out = df[df.role == "outside"]
    assert len(out) > 0 and (out.leak > 0).all()                           # a wide average leaks the step
    assert set(out.station) & set(cube.sta[:20]) == set()
    by_amp = out.pivot(index="station", columns="amplitude_m", values="leak")
    assert np.allclose(by_amp.to_numpy(), by_amp.iloc[:, :1].to_numpy(), rtol=1e-3)


def test_noise_ratio_is_near_zero_for_a_paired_noisy_linear_method(setup):
    cube = setup.cube
    df = rows(setup, IDWNoise(10.0, n_samples=4), step_event(cube, np.full(cube.n_sta, 5.0)), amps=(0.01, 1.0))
    small = df[df.amplitude_m == 0.01]
    assert np.nanmedian(np.abs(small.noise_log2)) < 0.1
    summary = P2.summarise(df)
    assert set(summary) == {"0.01", "1"} and summary["1"]["seen"] > 0


def test_verdict_applies_the_decision_rule(tmp_path):
    def write(name, rho, noise, leak):
        rows = []
        for amp, r, n, l in zip((0.01, 0.03, 1.0, 3.0), rho, noise, leak):
            rows += [{"amplitude_m": amp, "role": "seen", "rho_h": r, "noise_log2": n, "leak": np.nan},
                     {"amplitude_m": amp, "role": "outside", "rho_h": np.nan, "noise_log2": n, "leak": l}]
        d = tmp_path / "P2" / name / "60km_s0"
        d.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(d / "targets.csv", index=False)
    write("gp", [0.4] * 4, [0.0] * 4, [0.05] * 4)
    write("good", [0.5, 0.5, 0.45, 0.42], [0.0, 0.01, 0.05, 0.1], [0.03] * 4)
    write("bad", [0.5, 0.5, 0.3, 0.1], [0.0, 0.0, 0.3, 0.6], [0.03, 0.03, 0.2, 0.4])
    assert P2.verdict(tmp_path, "good")["pass"].all()
    v = P2.verdict(tmp_path, "bad")
    assert not v["pass"].all() and list(v.loc[[1.0, 3.0], "rho_ok"]) == [False, False]
    assert list(v.loc[[1.0, 3.0], "leak_ok"]) == [False, False]


def test_offsets_are_estimated_through_the_detrending_tilt():
    from imonet.data import detrend
    from imonet.step_removal import estimate_offsets, heaviside
    rng = np.random.default_rng(1)
    length, t = 256, 128
    o = np.array([[50.0, -20.0, 5.0], [1.0, 2.0, 3.0]])
    raw = o[:, None, :] * heaviside(length, t)[None, :, None] + 0.05 * rng.normal(size=(2, length, 3))
    ok = np.ones((2, length), bool)
    ok[1, t - 40:t] = False                                                # too few days before
    y = detrend(raw, ok)
    est, have = estimate_offsets(y, ok, t)
    assert list(have) == [True, False]
    assert np.allclose(est[0], o[0], atol=0.1) and np.allclose(est[1], 0.0)


def test_step_removal_makes_the_response_linear_and_hides_the_step(setup):
    from imonet.kriging import Covariance
    from imonet.step_removal import StepRemoved
    cube = setup.cube
    cov = Covariance(s_cm=(1.0,) * 3, s_r=(1.0,) * 3, ell_km=(100.0,) * 3, s_n=(0.1,) * 3)
    seen_by = []

    class Spy(Zero):
        def sample(self, batch, rng):
            seen_by.append(batch["y"].copy())
            return super().sample(batch, rng)

    ev = step_event(cube, np.full(cube.n_sta, 5.0))
    method = StepRemoved(Spy(), cov, step_days=(T0,))
    assert not method.seeded_batches
    df = rows(setup, method, ev)
    seen = df[df.role == "seen"]
    by_amp = seen.pivot(index="station", columns="amplitude_m", values="rho_h")
    assert np.allclose(by_amp.to_numpy(), by_amp.iloc[:, :1].to_numpy(), atol=1e-3)
    assert seen.rho_h.median() > 0.5                                       # the kriged offset is added back
    y = seen_by[-1]                                                        # the largest amplitude, step removed
    jump = np.abs(y[..., L // 2 + 3:L // 2 + 13, 0].mean(-1) - y[..., L // 2 - 12:L // 2 - 2, 0].mean(-1))
    assert jump.max() < 0.05 * 1000.0 / setup.scale[0]                    # under 5% of the 1 m step
