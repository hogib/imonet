"""The test period (docs/00-design.md §6.7): experiment A and the classifier
test take their days from the split they are given."""

import json

import numpy as np
import pandas as pd

from imonet import c2st
from imonet.cube import HELD_OUT, NORMAL, TEST, TRAIN, VALIDATION, Cube
from imonet.data import WINDOW_DAYS
from imonet.evaluate import Setup, period_windows, run, run_dir

from test_network import grid

STEPS = pd.DataFrame(columns=["sta", "date", "kind", "info", "radius_km", "dist_km", "mag"])
N_TRAIN, N_VAL, N_TEST = 400, 300, 600


def long_cube(seed: int = 0) -> Cube:
    """A 6×6 grid 10 km apart; 400 training, 300 validation and 600 test
    days, so that every split holds a whole window. Every 5th station is
    held out."""
    rng = np.random.default_rng(seed)
    lat, lon = grid(6, 10.0)
    s, t = len(lat), N_TRAIN + N_VAL + N_TEST
    r = rng.normal(0, [2.0, 2.0, 6.0], (s, t, 3)).astype(np.float32)
    avail = rng.random((s, t)) > 0.05
    r[~avail] = np.nan
    return Cube(r=r, sigma=np.where(avail[..., None], 1.0, np.nan).astype(np.float32), avail=avail,
                sta=np.array([f"S{i:03d}" for i in range(s)]), lat=lat, lon=lon,
                days=np.datetime64("2015-01-01") + np.arange(t),
                split_day=np.repeat(np.array([TRAIN, VALIDATION, TEST], dtype=np.int8), [N_TRAIN, N_VAL, N_TEST]),
                split_sta=np.where(np.arange(s) % 5 == 0, HELD_OUT, NORMAL).astype(np.int8),
                exclude=np.zeros((s, t), dtype=bool))


def test_classifier_windows_come_from_the_split_asked_for():
    setup = Setup(long_cube(), STEPS)
    first = {VALIDATION: N_TRAIN, TEST: N_TRAIN + N_VAL}
    stop = {VALIDATION: N_TRAIN + N_VAL, TEST: N_TRAIN + N_VAL + N_TEST}
    for split in (VALIDATION, TEST):
        w = c2st.make_windows(setup, "zero", None, split=split)
        assert len(w["t0"]) > 0
        assert w["t0"].min() >= first[split] and w["t0"].max() + WINDOW_DAYS <= stop[split]
    assert c2st.make_windows(setup, "zero", None)["t0"].max() < N_TRAIN + N_VAL        # validation by default
    assert c2st.folder("validation") == "C2ST" and c2st.folder("test") == "C2ST-test"


def test_experiment_a_scores_the_test_days_only(tmp_path):
    cube = long_cube()
    setup = Setup(cube, STEPS)
    wins = period_windows(cube, TEST)
    assert wins[0][0] == N_TRAIN + N_VAL and wins[-1][0] + WINDOW_DAYS == cube.n_days
    summary = run(setup, "zero", TEST, "test", None, 0, root=tmp_path)[0]
    assert summary["split"] == "test" and summary["scored_stations"] == int((cube.split_sta == HELD_OUT).sum())
    out = run_dir("zero", "test", None, 0, tmp_path)
    assert json.loads((out / "summary.json").read_text())["split"] == "test"
    assert not run_dir("zero", "validation", None, 0, tmp_path).exists()
    # the scores come from the test days: a change of the validation days too small for the
    # scoring QC (which looks at every day after training) moves nothing, one of the test days does
    def crps(first, stop, name):
        other = long_cube()
        other.r[:, first:stop, 0] += 0.5 * np.sin(np.arange(stop - first) / 3.0)[None, :]
        return run(Setup(other, STEPS, scale=setup.scale), "zero", TEST, "test", None, 0,
                   root=tmp_path / name)[0]["crps_fast"]

    assert crps(N_TRAIN, N_TRAIN + N_VAL, "b") == summary["crps_fast"]
    assert crps(N_TRAIN + N_VAL, cube.n_days, "c") != summary["crps_fast"]
