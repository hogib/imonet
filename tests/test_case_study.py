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


def test_destep_takes_out_the_tilt_a_step_leaves_in_a_detrended_window():
    from imonet.data import detrend
    length, centre = 256, 128
    d = np.arange(length)
    after = np.clip(d - centre, 0, None)
    transient = 30.0 * np.log1p(after / 10.0)                     # mm, the same in truth and sample
    ok = np.ones(length, bool)
    ok[centre + 20:centre + 26] = False

    def window(step):                                             # what a window holds: detrended over its days
        x = np.zeros((length, 3))
        x[:, 0] = step * (d >= centre) + transient
        return detrend(x[None], ok[None], zero_missing=False)[0]

    truth, sample = window(1000.0), window(300.0)                 # the sample passes on 30% of the step
    ref, span = np.arange(centre + 2, centre + 12), np.arange(centre + 85, centre + 96)
    tilted = P4.offset(sample, ref, span)[0] - P4.offset(truth, ref, span)[0]
    assert abs(tilted) > 250                                      # mm: the step's tilt, not postseismic motion
    a, b = P4.destep(truth, ok, centre), P4.destep(sample, ok, centre)
    assert P4.offset(a, ref, span)[0] == pytest.approx(P4.offset(b, ref, span)[0], abs=1e-3)   # float32 windows
    assert 5 < P4.offset(a, ref, span)[0] < 30.0 * np.log1p(9)    # some of the transient is left, less than all
    assert np.abs(P4.destep(window(1000.0) - window(0.0), ok, centre)[ok & ((d < centre) | (d >= centre + 2))]).max() < 1e-3
    with pytest.raises(ValueError):
        P4.destep(truth, d < centre, centre)                      # nothing after the step

    days = P4.later_days(ok, centre)
    assert len(days[0]) == 10 and set(days[1]) == {30, 60, 90} and (len(days[1][30]), len(days[1][60])) == (10, 11)   # the gap takes a day of the first
    off = ok.copy()
    off[centre:centre + 9] = False                                # 3 reference days left
    assert P4.later_days(off, centre) is None


def test_postseismic_part_uses_the_samples_of_the_offsets_part(tmp_path):
    cube = case_cube()
    quake = P4.mainshock_day(cube)
    after = np.clip(np.arange(cube.n_days) - quake, 0, None)
    cube.r[:, :, 0] += (0.2 * cube.step_mm[:, None] * np.log1p(after / 10.0)[None, :]).astype(np.float32)
    setup = Setup(cube, STEPS)
    traces = traces_for(cube)
    window = P4.Window(cube)
    assert 1 in window.offset_days and 1 not in window.later_days       # back on day +14: Part 1 only
    assert 2 not in window.offset_days and 2 not in window.later_days
    method = IDWNoise(15.0, n_samples=4)
    off = P4.run_offsets(setup, method, "m", traces, tmp_path, window=window)
    first = window.pred
    post = P4.run_postseismic(setup, method, "m", traces, tmp_path, window=window)
    assert window.pred is first                                   # generated once
    assert set(post.station) == set(off.station) - {"S001"} and set(post.day) == {30, 60, 90}
    big = post[(post.day == 90) & (post.observed_h_mm >= 10)]
    assert len(big) > 5 and big.recovered_h.median() == pytest.approx(1.0, abs=0.2)
    summary = json.loads((tmp_path / "P4" / "m" / "postseismic" / "summary.json").read_text())
    assert summary["day_90"]["all"]["stations"] == int(((post.day == 90) & (post.observed_h_mm >= P4.MIN_OFFSET_MM)).sum())
    assert summary["day_30"]["targets"] == post.station.nunique()
    # a method that passes on none of the step: its postseismic error is the real displacement, not the step's tilt
    zero = P4.run_postseismic(setup, Zero(), "zero", traces, tmp_path)
    z90 = zero[zero.day == 90]
    assert (z90.error_h_mm - z90.observed_h_mm).abs().max() < 2.0 and z90.observed_h_mm.max() < 0.5 * cube.step_mm.max()


class Noise(IDWNoise):
    """IDW with noise that ignores the days continuation imposes."""


def test_year_part_keeps_continuous_series_for_the_stations_near_the_rupture(setup, tmp_path):
    cube = setup.cube
    traces = traces_for(cube)
    targets = P4.year_targets(cube, rupture.distances(cube.lat, cube.lon, traces)["km"])
    assert len(targets) == cube.n_sta                              # all within 200 km, all record the year
    far = {7.8: traces[7.8] + [5.0, 0.0], 7.5: traces[7.5] + [5.0, 0.0]}
    assert len(P4.year_targets(cube, rupture.distances(cube.lat, cube.lon, far)["km"])) == 0
    summary = P4.run_year(setup, Noise(15.0, n_samples=2), "v3", traces, tmp_path)
    with np.load(tmp_path / "P4" / "v3" / "year" / "series.npz") as z:
        n_days = 128 + 365
        assert z["samples"].shape == (cube.n_sta, 2, n_days, 3) and z["truth"].shape == (cube.n_sta, n_days, 3)
        assert str(z["days"][0]) == "2022-10-01" and str(z["days"][-1]) == "2024-02-05"
        assert str(z["days"][int(z["mainshock_index"])]) == "2023-02-06"
        assert np.isfinite(z["samples"]).all() and np.isnan(z["truth"][1, 128:142]).all()
        assert list(z["window_starts"] - z["window_starts"][0]) == [0, 128, n_days - 256]
    assert summary["stitching"] == "continue" and len(summary["stations"]) == cube.n_sta
    assert P4.default_parts("diffusion", False) == P4.PARTS
    assert "year" not in P4.default_parts("diffusion", True) and "year" not in P4.default_parts("gp", False)
    with pytest.raises(ValueError, match="diffusion model without step removal"):
        P4.run(STEPS, "gp", parts=("year",), root=tmp_path)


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


def test_rehearsal_case_takes_held_out_stations_near_the_source_and_may_be_rerun(tmp_path):
    from imonet.cube import HELD_OUT
    cube = case_cube()
    cube.split_sta[::4] = HELD_OUT
    cube.fallback_fit[:] = False
    west = (float(cube.lon.min()), float(cube.lat.mean()), 7.1)
    case = P4.Case("rehearsal", "P4-rehearsal", P4.MAINSHOCK, P4.WINDOW, held_out_only=True, max_km=30.0,
                   epicentre=west, once=False)
    traces = P4.traces_of(case)
    assert list(traces) == [7.1] and traces[7.1].shape == (1, 2)
    allowed = P4.allowed_targets(cube, case, traces)
    near = rupture.distances(cube.lat, cube.lon, traces)["km"] <= 30.0
    assert allowed.sum() > 0 and (allowed == ((cube.split_sta == HELD_OUT) & near)).all()
    with pytest.raises(ValueError, match="distances are needed"):
        P4.allowed_targets(cube, case)
    assert P4.allowed_targets(cube).all()                          # the case study: every station

    setup = Setup(cube, STEPS)
    df = P4.run_offsets(setup, IDW(15.0), "idw", traces, tmp_path, case=case)
    assert set(df.station) == set(cube.sta[allowed]) and "rupture_km_7.1" in df
    assert (tmp_path / "P4-rehearsal" / "idw" / "offsets" / "summary.json").exists()
    assert not (tmp_path / "P4").exists()
    P4.run_offsets(setup, IDW(15.0), "idw", traces, tmp_path, case=case)          # a rehearsal may be run again
    # near the source the step is large and not in the step list: the scoring QC drops every station
    noise = P4.run_noise(setup, IDWNoise(15.0, n_samples=4), "idw", tmp_path, case=case, traces=traces)
    per = pd.read_csv(tmp_path / "P4-rehearsal" / "idw" / "noise" / "stations.csv")
    assert len(per) == 0 and list(per.columns) == ["station", "fast_days", "country"] and noise["stations"] == 0
    # with the earthquake listed, as NGL lists the real ones, they are scored away from it
    listed = pd.DataFrame([(str(s), pd.Timestamp("2023-02-06"), "quake", "", 500.0, 10.0, 7.8) for s in cube.sta],
                          columns=STEPS.columns)
    noise = P4.run_noise(Setup(cube, listed), IDWNoise(15.0, n_samples=4), "idw", tmp_path, case=case, traces=traces)
    per = pd.read_csv(tmp_path / "P4-rehearsal" / "idw" / "noise" / "stations.csv")
    assert 0 < len(per) and set(per.station) <= set(cube.sta[allowed]) and noise["case"] == "rehearsal"
    assert noise["stations"] == int((per.fast_days >= P4.MIN_NOISE_DAYS).sum()) > 0
    assert P4.RIDGECREST.once is False and P4.KAHRAMANMARAS.once is True
    assert (P4.RIDGECREST.held_out_only, P4.RIDGECREST.max_km, P4.RIDGECREST.folder) == (True, 300.0, "P4-rehearsal")


def test_offsets_with_complete_data_are_those_of_the_ridgecrest_check():
    from imonet import experiment_b as B
    assert P4.RIDGECREST.mainshock == B.RIDGECREST_DAY
    assert P4.RIDGECREST.epicentre[:2] == B.RIDGECREST_LONLAT
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (4, 256, 3))
    x[:, 128:] += 12.0
    ok = np.ones(256, bool)
    before, after = P4.offset_days(ok, 128)
    np.testing.assert_allclose(P4.offset(x, before, after), B.offset(x, np.broadcast_to(ok, (4, 256)), 128))


def test_postseismic_part_leaves_out_a_station_with_no_day_before_the_step(tmp_path):
    # the case study's first run stopped here (2026-12-03): KNY1 and SINP begin after the earthquakes
    cube = case_cube()
    quake = P4.mainshock_day(cube)
    cube.avail[4, :quake] = False
    cube.r[4, :quake] = np.nan
    setup = Setup(cube, STEPS)
    window = P4.Window(cube)
    assert 4 in window.later_days and 4 not in window.offset_days and 4 in window.targets
    ok = cube.avail[:, window.t0:window.t0 + 256]
    assert not P4.can_destep(ok[4], window.centre) and P4.can_destep(ok[0], window.centre)
    traces = traces_for(cube)
    method = IDWNoise(15.0, n_samples=4)
    off = P4.run_offsets(setup, method, "m", traces, tmp_path, window=window)
    post = P4.run_postseismic(setup, method, "m", traces, tmp_path, window=window)
    assert "S004" not in set(post.station) and "S004" not in set(off.station) and len(post) > 0
    summary = json.loads((tmp_path / "P4" / "m" / "postseismic" / "summary.json").read_text())
    assert summary["left_out_no_days_before_or_after_the_step"] == ["S004"]
    # Part 2 after an earlier run of Part 1: the same seed and stations give the stored offsets again
    again = P4.Window(cube)
    check = P4.same_samples(setup, method, again, pd.read_csv(tmp_path / "P4" / "m" / "offsets" / "targets.csv"))
    assert check["stations"] == len(off) == check["stored_stations"] and check["max_abs_diff_mm"] < 1e-4
    other = P4.same_samples(setup, method, P4.Window(cube), pd.read_csv(tmp_path / "P4" / "m" / "offsets" / "targets.csv"),
                            seed=1)
    assert other["max_abs_diff_mm"] > 1e-3                              # another seed is seen
