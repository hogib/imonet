"""The Kahramanmaraş case study (docs/00-design.md §6.6) on a synthetic
cube: a grid of stations with a step on the mainshock day."""

import json

import numpy as np
import pandas as pd
import pytest

from imonet import case_study as P4
from imonet import rupture
from imonet.baselines import IDW, IDWNoise, Zero
from imonet.cube import NORMAL, Cube
from imonet.evaluate import Setup
from imonet.kriging import Covariance
from imonet.step_removal import StepRemoved

from test_network import grid

STEPS = pd.DataFrame(columns=["sta", "date", "kind", "info", "radius_km", "dist_km", "mag"])
FIRST = np.datetime64("2022-01-01")
COV = Covariance(s_cm=(1.0,) * 3, s_r=(1.0,) * 3, ell_km=(100.0,) * 3, s_n=(0.1,) * 3)


def case_cube(step_mm=200.0, seed=0, n=6, spacing=10.0) -> Cube:
    """An n×n grid `spacing` km apart from 2022-01-01 to 2024-03-31, with an
    eastward step on 2023-02-06 that falls off from the grid's western
    edge. Station 1 is offline for 13 days after the earthquake, station 2
    for 40 days; station 3 is flagged."""
    rng = np.random.default_rng(seed)
    lat, lon = grid(n, spacing)
    days = FIRST + np.arange(int((np.datetime64("2024-03-31") - FIRST).astype(int)) + 1)
    s, t = len(lat), len(days)
    r = rng.normal(0, [1.0, 1.0, 3.0], (s, t, 3)).astype(np.float32)
    quake = int(np.flatnonzero(days == P4.MAINSHOCK)[0])
    amp = step_mm * np.exp(-(lon - lon.min()) * 111.0 * np.cos(np.radians(lat.mean())) / 60.0)
    r[:, quake:, 0] += amp[:, None].astype(np.float32)
    avail = np.ones((s, t), bool)
    avail[1, quake:quake + 14] = False
    avail[2, quake:quake + 41] = False
    r[~avail] = np.nan
    flagged = np.zeros(s, bool)
    flagged[3] = True
    fit_end = np.datetime64("2023-01-06")
    cube = Cube(r=r, sigma=np.where(avail[..., None], 1.0, np.nan).astype(np.float32), avail=avail,
                sta=np.array([f"S{i:03d}" for i in range(s)]), lat=lat, lon=lon, days=days,
                split_day=np.where(days <= fit_end, 0, np.where(days <= np.datetime64(P4.WINDOW[1]), 1, 2)).astype(np.int8),
                split_sta=np.full(s, NORMAL, dtype=np.int8), exclude=np.zeros((s, t), bool),
                fallback_fit=flagged, country=np.array(["TUR"] * s))
    cube.step_mm = amp                                           # for the tests only
    return cube


@pytest.fixture(scope="module")
def setup():
    return Setup(case_cube(), STEPS)


def traces_for(cube):
    """A north–south trace along the grid's western edge, as the M7.8's."""
    line = np.array([[cube.lon.min(), cube.lat.min()], [cube.lon.min(), cube.lat.max()]])
    return {7.8: rupture.densify(line), 7.5: rupture.densify(line + [3.0, 0.0])}


def test_offset_days_take_the_nearest_days_with_data():
    ok = np.ones(256, bool)
    before, after = P4.offset_days(ok, 128)
    assert (before[0], before[-1], after[0], after[-1]) == (128 - 12, 128 - 3, 128 + 2, 128 + 11)   # as at Ridgecrest
    ok[128:128 + 14] = False                                      # back on day +14
    before, after = P4.offset_days(ok, 128)
    assert (after[0], after[-1], len(after)) == (128 + 14, 128 + 23, 10)
    ok[128 - 10:128] = False                                      # and off from day −10
    before, _ = P4.offset_days(ok, 128)
    assert (before[0], before[-1]) == (128 - 20, 128 - 11)
    ok[128:128 + 28] = False                                      # 4 days left by day +31: too few
    assert P4.offset_days(ok, 128) is None
    x = np.zeros((2, 256, 3))
    x[:, 128:] = 7.0
    assert P4.offset(x, np.arange(116, 126), np.arange(130, 140)) == pytest.approx(7.0)


def test_offsets_of_a_smooth_field_are_recovered_and_zero_recovers_nothing(setup, tmp_path):
    cube = setup.cube
    traces = traces_for(cube)
    idw = P4.run_offsets(setup, IDW(15.0), "idw", traces, tmp_path, extra={"kind": "idw"})
    zero = P4.run_offsets(setup, Zero(), "zero", traces, tmp_path)
    assert len(idw) == cube.n_sta - 1 and "S002" not in set(idw.station)      # offline for 40 days: no offset
    assert bool(idw.set_index("station").flagged["S003"]) and idw.flagged.sum() == 1   # flagged stations are scored
    late = idw.set_index("station").loc["S001"]
    assert (late.after_first, late.after_days) == (14, 10)
    big = idw[idw.observed_h_mm >= 20]
    assert len(big) > 10 and big.recovered_h.median() == pytest.approx(1.0, abs=0.15)
    assert zero.recovered_h.abs().max() < 1e-6 and (zero.error_h_mm - zero.observed_h_mm).abs().max() < 1e-4
    # the measured offset is the planted one, less what the window's detrending takes
    row = idw.set_index("station").loc["S000"]
    assert row.observed_undetrended_h_mm == pytest.approx(cube.step_mm[0], abs=1.5)
    assert 0.85 * cube.step_mm[0] < row.observed_h_mm < cube.step_mm[0]
    assert row.rupture_km == pytest.approx(0.0, abs=0.3) and row["rupture_km_7.8"] < row["rupture_km_7.5"]

    summary = json.loads((tmp_path / "P4" / "idw" / "offsets" / "summary.json").read_text())
    assert summary["kind"] == "idw" and summary["targets"] == len(idw)
    assert summary["all"]["stations"] == int((idw.observed_h_mm >= P4.MIN_OFFSET_MM).sum())
    assert sum(b["stations"] for b in summary["by_rupture_km"].values()) == summary["all"]["stations"]
    assert sum(b["stations"] for b in summary["by_nearest_km"].values()) == summary["all"]["stations"]
    assert [r["station"] for r in summary["near"]][0] in set(cube.sta[np.isclose(cube.lon, cube.lon.min())])

    with pytest.raises(FileExistsError):                          # a part that produced scores is not run again
        P4.run_offsets(setup, IDW(15.0), "idw", traces, tmp_path)

    cmp = P4.compare("idw", "zero", tmp_path)
    assert cmp["difference"] < 0 and cmp["a_better_stations"] == cmp["compared_stations"]
    assert (tmp_path / "P4" / "compare_idw_vs_zero.json").exists()


def test_step_removal_passes_the_kriged_offset_on(setup, tmp_path):
    cube = setup.cube
    method = StepRemoved(Zero(), COV, step_days=(P4.mainshock_day(cube),))
    df = P4.run_offsets(setup, method, "zero+sr", traces_for(cube), tmp_path)
    big = df[df.observed_h_mm >= 20]
    # zero generates nothing: all that is recovered is the offset kriged from the neighbours
    assert big.recovered_h.median() == pytest.approx(1.0, abs=0.2)
    assert df.set_index("station").loc["S001"].recovered_h == pytest.approx(1.0, abs=0.25)


def test_noise_part_leaves_out_flagged_stations_and_short_records(setup, tmp_path):
    summary = P4.run_noise(setup, IDWNoise(15.0, n_samples=4), "idw+noise", tmp_path)
    per = pd.read_csv(tmp_path / "P4" / "idw+noise" / "noise" / "stations.csv")
    assert "S003" not in set(per.station)                         # flagged: no normaliser outside the window
    assert summary["flagged_left_out"] == 1 and summary["stations"] == int((per.fast_days >= P4.MIN_NOISE_DAYS).sum())
    assert summary["stations"] > 0 and np.isfinite(summary["crps_fast"]) and summary["screened"] is not None
    assert summary["turkiye"]["stations"] == summary["stations"]
    with pytest.raises(FileExistsError):
        P4.run_noise(setup, IDWNoise(15.0, n_samples=4), "idw+noise", tmp_path)


def test_nothing_is_fitted_on_the_case_study_cube(setup, tmp_path):
    with pytest.raises(FileNotFoundError, match="fitted on California"):
        P4.method_of(setup, "krige", root=tmp_path)


def test_rupture_file_is_checked_and_distances_are_to_the_nearest_trace(tmp_path):
    bad = tmp_path / "x.geojson"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="sha256"):
        rupture.install(bad, tmp_path / "out.geojson")
    with pytest.raises(FileNotFoundError):
        rupture.load(tmp_path / "missing.geojson")
    gj = {"features": [
        {"properties": {"earthquake": 7.8}, "geometry": {"type": "MultiLineString",
                                                         "coordinates": [[[36.0, 37.0], [36.0, 38.0]]]}},
        {"properties": {"earthquake": 7.5}, "geometry": {"type": "LineString", "coordinates": [[37.0, 38.5], [38.0, 38.5]]}}]}
    path = tmp_path / "r.geojson"
    path.write_text(json.dumps(gj))
    traces = rupture.load(path, check=False)
    assert set(traces) == {7.8, 7.5}
    gaps = np.hypot(*np.diff(traces[7.8], axis=0).T) * 111.0
    assert gaps.max() <= rupture.SPACING_KM * 1.01
    d = rupture.distances(np.array([37.5, 38.5]), np.array([36.5, 37.5]), traces)
    assert d["km_7.8"][0] == pytest.approx(44.1, abs=0.5)         # 0.5° of longitude at 37.5° N
    assert d["km_7.5"][1] == pytest.approx(0.0, abs=0.3) and d["km"][1] == d["km_7.5"][1]
    assert d["km"][0] == d["km_7.8"][0]
