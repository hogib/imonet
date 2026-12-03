"""The Kahramanmaraş case study (work package P4, `imonet eval-case`;
docs/00-design.md §6.6). Run once, after the freeze.

Every station of the case-study cube (`turkiye-kahramanmaras`, §3.2) is
generated from all the others, at the network's own density, as in
experiment C. Nothing is fitted here: the models and their input scaling,
the kriging and space–time GP covariances and IDW's length scale come from
California (`run` refuses to start without the fitted files). With
`remove_steps` the method is wrapped in step removal (`imonet.
step_removal`) with 2023-02-06 as its one step day.

Parts:

- offsets (Part 1): one 256-day window centred on 2023-02-06. A station's
  offset is the mean of the first SPAN_DAYS days with data from day +2 on,
  within days +2 to +31, minus the mean of the last SPAN_DAYS days with
  data up to day −3, within days −32 to −3, with at least MIN_DAYS on each
  side; with complete data, the measure used at Ridgecrest (`experiment_b.
  offset`). Truth and every sample are measured on the same days of the
  same detrended window. Flagged stations (short fits) are scored and
  marked, and the scoring QC is not applied: the scores are in mm.
- postseismic (Part 2): in the same window and the same samples, the
  displacement 30, 60 and 90 days after the mainshocks (mean of 11 days
  centred there) relative to days +2 to +11. A step tilts the line that
  the window's detrending removes, by about 1.5 × step / 256 per day, so a
  method that passes on only part of the step would differ from the truth
  by that tilt alone. A least-squares line and step are therefore removed
  first (`destep`), from the truth and from every sample by the same fit on
  the same days. The fit also takes part of the real postseismic motion,
  from both alike.
- year (Part 3, descriptive, no score): the stations within YEAR_KM of the
  rupture with at least YEAR_MIN_DAYS days after the mainshocks, as
  continuous series by continuation (`imonet.stitching`), from the start of
  Part 1's window to the end of the case-study window, kept with the real
  series for drawing. Diffusion alone only: continuation was validated
  without step removal (§6.5), and the two were never tested together.
- noise (Part 4): the fast-part scores of experiment A on the window's days
  more than 30 days from an M ≥ 6 step of the station, for stations with at
  least MIN_NOISE_DAYS such days. These are normalised scores, so flagged
  stations are left out and the scoring QC applies, as in experiment A.

Parts 1 and 2 share one set of samples, generated for the same list of
stations whichever of the two is asked for.

Rehearsal (`--rehearsal`, `RIDGECREST`): the same code on the 2019
Ridgecrest earthquakes of the California cube, for the held-out stations
within 300 km, as experiment B's check of them. It exists to run the whole
path with the trained model before the freeze, on days that are not held
back for a single run; its results (runs/P4-rehearsal/) may be overwritten.
With complete data, Part 1's real offsets there are those of
`experiment_b.ridgecrest`.

Results under runs/P4/<label>/: offsets/{targets.csv, summary.json},
postseismic/{targets.csv, summary.json}, year/{series.npz, summary.json},
noise/{stations.csv, summary.json}; each summary has a provenance record.
A part that has a summary is not run again.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from imonet import rupture
from imonet.cube import HELD_OUT, NORMAL, Cube
from imonet.data import WINDOW_DAYS
from imonet.evaluate import RESULTS, Prediction, Setup, method_for, predict, range_windows, score, screened
from imonet.experiment_c import COUNTRY, CUBES, DENSITY_KM, reference
from imonet.metrics import summarise
from imonet.provenance import record
from imonet.significance import paired

FOLDER = "P4"
CUBE = "turkiye-kahramanmaras"
MAINSHOCK = np.datetime64("2023-02-06")
WINDOW = ("2023-01-07", "2024-02-05")          # 30 days before to 365 after, as the main cube's exclusion
BEFORE, AFTER = (-32, -3), (2, 31)             # days from the mainshock searched for the two means, inclusive
SPAN_DAYS, MIN_DAYS = 10, 5                    # days averaged on each side; fewest accepted
MIN_OFFSET_MM = 5.0                            # summaries use stations with at least this real horizontal offset
RUPTURE_BINS_KM = (0.0, 50.0, 100.0, 200.0, 400.0, np.inf)
NEIGHBOUR_BINS_KM = (0.0, 25.0, 50.0, 100.0, np.inf)
NEAR_KM = 100.0                                # stations listed one by one
MIN_NOISE_DAYS = 90
REFERENCE = (2, 11)                            # Part 2: days the later displacements are relative to, inclusive
LATER_DAYS, LATER_HALF = (30, 60, 90), 5       # Part 2: centres of the later means, and days either side
RAMP_DAYS = 2                                  # the mainshock day and the next are left out of the line-and-step fit
YEAR_KM, YEAR_MIN_DAYS = 200.0, 180            # Part 3: which stations are drawn
PARTS = ("offsets", "postseismic", "year", "noise")
FITTED = ("krige_covariance.json", "gp_model.json", "idw_tuning.json")   # runs/A, fitted on California


@dataclass(frozen=True)
class Case:
    """An earthquake the parts are run on. `KAHRAMANMARAS` is the case
    study; `RIDGECREST` rehearses the same code on the training cube, where
    nothing is held back for a single run."""
    name: str
    folder: str                                   # of the results, under the results root
    mainshock: np.datetime64
    window: tuple[str, str]                       # 30 days before to 365 after
    cube: str | None = None                       # a cube of `cubes` scored with California's scales; None: the cube given
    held_out_only: bool = False                   # targets: the held-out stations only
    max_km: float | None = None                   # targets: within this distance of the source
    epicentre: tuple[float, float, float] | None = None   # (lon, lat, magnitude): the source, where no traces are mapped
    once: bool = True                             # a part that has scores is not run again


KAHRAMANMARAS = Case("kahramanmaras", FOLDER, MAINSHOCK, WINDOW, cube=CUBE)
# The 2019 Ridgecrest earthquakes on the California cube, with the day, place and stations of
# experiment B's check (`experiment_b.ridgecrest`): held-out stations within 300 km.
RIDGECREST = Case("ridgecrest", "P4-rehearsal", np.datetime64("2019-07-05"), ("2019-06-05", "2020-07-04"),
                  held_out_only=True, max_km=300.0, epicentre=(-117.60, 35.77, 7.1), once=False)


# --------------------------------------------------------------------------- setup


def setup_for(steps: pd.DataFrame, root: Path = RESULTS, cubes: Path = CUBES, case: Case = KAHRAMANMARAS,
              cube_path: Path | None = None) -> Setup:
    """The case's cube. The case-study cube takes California's input scale
    and typical noise, and its scoring QC (Part 4) checks the days of the
    window; a rehearsal uses the cube given, as experiment A does."""
    if case.cube is None:
        if cube_path is None:
            raise ValueError(f"{case.name}: give the cube")
        return Setup(Cube.load(cube_path), steps)
    cube = Cube.load(cubes / f"{case.cube}.npz")
    ref = reference(root)
    days = pd.DatetimeIndex(cube.days)
    in_window = np.asarray((days >= pd.Timestamp(case.window[0])) & (days <= pd.Timestamp(case.window[1])))
    return Setup(cube, steps, scale=np.asarray(ref["scale"]), typical=np.asarray(ref["typical"]), qc_days=in_window)


def mainshock_day(cube: Cube, case: Case = KAHRAMANMARAS) -> int:
    hit = np.flatnonzero(cube.days == case.mainshock)
    if not len(hit):
        raise ValueError(f"the cube has no {case.mainshock}")
    return int(hit[0])


def traces_of(case: Case = KAHRAMANMARAS, rupture_path: Path = rupture.RUPTURE) -> dict[float, np.ndarray]:
    """What distances are measured to: the mapped traces, or the epicentre."""
    if case.epicentre is None:
        return rupture.load(rupture_path)
    lon, lat, mag = case.epicentre
    return {mag: np.array([[lon, lat]])}


def allowed_targets(cube: Cube, case: Case = KAHRAMANMARAS, traces: dict | None = None) -> np.ndarray:
    """S bool: the stations a case generates (the case study: all)."""
    ok = np.ones(cube.n_sta, dtype=bool)
    if case.held_out_only:
        ok &= cube.split_sta == HELD_OUT
    if case.max_km is not None:
        if not traces:
            raise ValueError(f"{case.name}: distances are needed to choose the stations")
        ok &= rupture.distances(cube.lat, cube.lon, traces)["km"] <= case.max_km
    return ok


def method_of(setup: Setup, method_name: str, n_samples: int = 16, root: Path = RESULTS,
              model_dir: Path | None = None, target_noise: str = "unknown", remove_steps: bool = False,
              case: Case = KAHRAMANMARAS):
    """(method, what to record about it). Refuses to fit anything on the
    case-study cube: the fitted files of experiment A must exist."""
    for name in FITTED:
        if not (root / "A" / name).exists():
            raise FileNotFoundError(f"{root / 'A' / name}: fitted on California by experiment A, needed here")
    method, extra = method_for(setup, method_name, DENSITY_KM, n_samples, root, model_dir, target_noise=target_noise)
    if remove_steps:
        from imonet.evaluate import kriging_covariance
        from imonet.step_removal import RAMP_DAYS, STEP_SPAN, StepRemoved
        method = StepRemoved(method, kriging_covariance(setup, root), step_days=(mainshock_day(setup.cube, case),))
        extra["step_removal"] = {"span_days": STEP_SPAN, "ramp_days": RAMP_DAYS, "step_days": [str(case.mainshock)]}
    return method, extra


def _provenance(root: Path, cube_file: Path, model_dir: Path | None, rupture_path: Path | None, parameters: dict,
                argv: list[str] | None) -> dict:
    inputs = [cube_file, root / "C" / "reference.json", *[root / "A" / n for n in FITTED]]
    if model_dir is not None:
        inputs += [Path(model_dir) / "checkpoint.pt", Path(model_dir) / "config.json"]
    if rupture_path is not None:
        inputs.append(rupture_path)
    return record(parameters, inputs, argv)


def _write(out: Path, summary: dict, tables: dict[str, pd.DataFrame]) -> None:
    """Tables first, the summary last and by renaming: it marks a finished part."""
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / name, index=False)
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1, default=str))
    tmp.replace(out / "summary.json")


def _refuse_rerun(out: Path, case: Case = KAHRAMANMARAS) -> None:
    if case.once and (out / "summary.json").exists():
        raise FileExistsError(f"{out / 'summary.json'} exists: a part that produced scores is not run again "
                              "(docs/00-design.md §6.6)")


# --------------------------------------------------------------------------- Part 1: coseismic offsets


def offset_days(ok: np.ndarray, centre: int, span: int = SPAN_DAYS, min_days: int = MIN_DAYS):
    """(days before, days after) averaged for the offset at `centre`, as
    indices into `ok` (L bool): the last `span` days with data in BEFORE and
    the first `span` in AFTER. None with fewer than `min_days` on a side."""
    d = np.arange(len(ok))
    before = np.flatnonzero(ok & (d >= centre + BEFORE[0]) & (d <= centre + BEFORE[1]))[-span:]
    after = np.flatnonzero(ok & (d >= centre + AFTER[0]) & (d <= centre + AFTER[1]))[:span]
    if len(before) < min_days or len(after) < min_days:
        return None
    return before, after


def offset(x: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Mean over the days `after` minus mean over the days `before` (…×L×3 → …×3)."""
    return x[..., after, :].mean(axis=-2) - x[..., before, :].mean(axis=-2)


def offset_rows(cube: Cube, pred: Prediction, t0: int, centre: int, days: dict[int, tuple], dist: dict | None,
                fit_kind: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per target of `pred` (one window from day t0): the real and
    the generated offset and how they compare."""
    nearest = {r["ti"]: (float(np.min(r["dist_km"])) if len(r["dist_km"]) else np.nan, int(len(r["nbr"])))
               for r in pred.windows}
    cols = slice(t0 - pred.days[0], t0 - pred.days[0] + WINDOW_DAYS)
    rows = []
    for ti, s in enumerate(pred.targets):
        s = int(s)
        if s not in days:                           # a target of Part 2 only
            continue
        before, after = days[s]
        truth, samples = pred.truth[ti, cols], pred.samples[:, ti, cols]
        obs, gen = offset(truth, before, after), offset(samples, before, after)        # 3, m×3
        if not (np.isfinite(obs).all() and np.isfinite(gen).all()):
            continue
        mean = gen.mean(axis=0)
        lo, hi = np.quantile(gen, [0.05, 0.95], axis=0, method="weibull") if len(gen) > 1 else (mean, mean)
        raw = offset(cube.r[s, t0:t0 + WINDOW_DAYS].astype(np.float64), before, after)
        name = str(cube.sta[s])
        row = {"station": name, "country": str(cube.country[s]) if len(cube.country) else "",
               "flagged": bool(cube.fallback_fit[s]) if len(cube.fallback_fit) else False,
               "fit": (fit_kind or {}).get(name, "standard")}
        if dist is not None:
            row |= {f"rupture_{k}": float(v[s]) for k, v in dist.items()}
        row |= {"nearest_km": nearest.get(ti, (np.nan, 0))[0], "neighbours": nearest.get(ti, (np.nan, 0))[1],
                "before_first": int(before[0] - centre), "before_last": int(before[-1] - centre),
                "after_first": int(after[0] - centre), "after_last": int(after[-1] - centre),
                "before_days": int(len(before)), "after_days": int(len(after)),
                **{f"observed_{c}": float(obs[k]) for k, c in enumerate("enu")},
                **{f"generated_{c}": float(mean[k]) for k, c in enumerate("enu")},
                "observed_h_mm": float(np.hypot(*obs[:2])),
                "observed_undetrended_h_mm": float(np.hypot(*raw[:2])),
                "recovered_h": float((mean[:2] @ obs[:2]) / max(obs[:2] @ obs[:2], 1e-9)),
                "error_h_mm": float(np.hypot(*(mean[:2] - obs[:2]))),
                "inside90_h": float(np.mean((obs[:2] >= lo[:2]) & (obs[:2] <= hi[:2])))}
        rows.append(row)
    return pd.DataFrame(rows)


def _medians(sub: pd.DataFrame) -> dict:
    return {"stations": int(len(sub)), "flagged": int(sub.flagged.sum()) if len(sub) else 0,
            "recovered_h_median": float(sub.recovered_h.median()) if len(sub) else None,
            "error_h_mm_median": float(sub.error_h_mm.median()) if len(sub) else None,
            "observed_h_mm_median": float(sub.observed_h_mm.median()) if len(sub) else None,
            "inside90_h": float(sub.inside90_h.mean()) if len(sub) else None}


def _by_bins(sub: pd.DataFrame, column: str, edges: tuple) -> dict:
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        name = f"{lo:g}-{hi:g}km" if np.isfinite(hi) else f"over{lo:g}km"
        out[name] = _medians(sub[(sub[column] >= lo) & (sub[column] < hi)]) if column in sub else _medians(sub.iloc[:0])
    return out


def summarise_offsets(df: pd.DataFrame) -> dict:
    """Medians over the stations with a real horizontal offset of at least
    MIN_OFFSET_MM: all of them, by distance to the rupture and by distance
    to the nearest neighbour; and the stations within NEAR_KM one by one."""
    out: dict = {"targets": int(len(df))}
    if df.empty:
        return out
    sub = df[df.observed_h_mm >= MIN_OFFSET_MM]
    out |= {"min_offset_mm": MIN_OFFSET_MM, "all": _medians(sub),
            "by_rupture_km": _by_bins(sub, "rupture_km", RUPTURE_BINS_KM),
            "by_nearest_km": _by_bins(sub, "nearest_km", NEIGHBOUR_BINS_KM)}
    if "rupture_km" in df:
        near = df[df.rupture_km < NEAR_KM].sort_values("rupture_km")
        out["near"] = near[["station", "rupture_km", "flagged", "after_first", "observed_h_mm", "recovered_h",
                            "error_h_mm", "inside90_h"]].to_dict("records")
    return out


class Window:
    """The window of Parts 1 and 2: 256 days centred on the mainshocks, the
    stations either part measures, and their samples (`generate`)."""

    def __init__(self, cube: Cube, case: Case = KAHRAMANMARAS, allowed: np.ndarray | None = None):
        t = mainshock_day(cube, case)
        allowed = np.ones(cube.n_sta, dtype=bool) if allowed is None else allowed
        self.t0, self.centre = t - WINDOW_DAYS // 2, WINDOW_DAYS // 2
        if self.t0 < 0 or self.t0 + WINDOW_DAYS > cube.n_days:
            raise ValueError("the cube does not hold a whole window around the mainshocks")
        ok = cube.avail[:, self.t0:self.t0 + WINDOW_DAYS]
        self.offset_days = {s: d for s in np.flatnonzero(allowed).tolist()
                            if (d := offset_days(ok[s], self.centre)) is not None}
        self.later_days = {s: d for s in np.flatnonzero(allowed).tolist()
                           if (d := later_days(ok[s], self.centre)) is not None}
        self.targets = np.array(sorted(set(self.offset_days) | set(self.later_days)), dtype=int)
        if not len(self.targets):
            raise ValueError("no station has data on both sides of the mainshocks")
        self.pred: Prediction | None = None

    def generate(self, setup: Setup, method, seed: int = 0, progress=None) -> Prediction:
        """The samples of every target, once: both parts read the same ones."""
        if self.pred is None:
            cube = setup.cube
            net = cube.stations(NORMAL)             # every station; predict leaves out the target
            self.pred = predict(method, cube, setup.scale, self.targets, net, None, seed,
                                noise_log=setup.noise_log, progress=progress, windows=[(self.t0, self.t0)])
        return self.pred


def run_offsets(setup: Setup, method, label: str, traces: dict | None, root: Path = RESULTS, seed: int = 0,
                extra: dict | None = None, fit_kind: dict[str, str] | None = None, provenance: dict | None = None,
                progress=None, window: Window | None = None, case: Case = KAHRAMANMARAS) -> pd.DataFrame:
    """Part 1. `traces` (`traces_of`) gives the distances to the rupture;
    without them the summaries by rupture distance are empty."""
    out = root / case.folder / label / "offsets"
    _refuse_rerun(out, case)
    t_start = time.time()
    cube = setup.cube
    window = window or Window(cube, case, allowed_targets(cube, case, traces))
    pred = window.generate(setup, method, seed, progress)
    dist = rupture.distances(cube.lat, cube.lon, traces) if traces else None
    df = offset_rows(cube, pred, window.t0, window.centre, window.offset_days, dist, fit_kind)
    summary = {"method": label, "part": "offsets", "case": case.name, "cube": case.cube,
               "mainshock": str(case.mainshock),
               "window_first_day": str(cube.days[window.t0]), "samples": method.n_samples, "seed": seed,
               "network_stations": int(len(cube.stations(NORMAL))), **(extra or {}), **summarise_offsets(df),
               "seconds": round(time.time() - t_start, 1), "provenance": provenance}
    _write(out, summary, {"targets.csv": df})
    return df


# --------------------------------------------------------------------------- Part 2: early postseismic motion


def later_days(ok: np.ndarray, centre: int, min_days: int = MIN_DAYS):
    """(reference days, {day → days averaged}) for Part 2, as indices into
    `ok`: the days with data in REFERENCE and within LATER_HALF of each of
    LATER_DAYS, where there are at least `min_days`. None without the
    reference or without any later span."""
    d = np.arange(len(ok))
    ref = np.flatnonzero(ok & (d >= centre + REFERENCE[0]) & (d <= centre + REFERENCE[1]))
    if len(ref) < min_days:
        return None
    later = {}
    for tau in LATER_DAYS:
        span = np.flatnonzero(ok & (d >= centre + tau - LATER_HALF) & (d <= centre + tau + LATER_HALF))
        if len(span) >= min_days:
            later[tau] = span
    return (ref, later) if later else None


def can_destep(ok: np.ndarray, centre: int, ramp: int = RAMP_DAYS, min_days: int = MIN_DAYS) -> bool:
    """Whether `destep` has days to fit: at least `min_days` with data before
    the step and as many from `centre + ramp` on. (Added 2026-12-03, after
    the freeze: the case study's first run stopped in Part 2 at two stations
    with no day before the earthquakes in the window, KNY1 and SINP. They
    are left out of Part 2; every other station of it has 30 days or more
    before the step. docs/00-design.md §6.6.)"""
    return bool(ok[:centre].sum() >= min_days and ok[centre + ramp:].sum() >= min_days)


def destep(x: np.ndarray, ok: np.ndarray, centre: int, ramp: int = RAMP_DAYS) -> np.ndarray:
    """x (…×L×3) minus its least-squares constant, line and step after day
    `centre`, fitted on the days in `ok` (L bool) outside [centre, centre +
    ramp) and removed on every day. One fit for every series: the same
    linear map of the truth and of each sample."""
    d = np.arange(x.shape[-2], dtype=np.float64)
    tau = (d - centre) / x.shape[-2]
    design = np.stack([np.ones_like(tau), tau, (d >= centre + ramp).astype(np.float64)], axis=1)   # L×3
    use = ok & ~((d >= centre) & (d < centre + ramp))
    if use.sum() < 3 or not design[use, 2].any() or design[use, 2].all():
        raise ValueError("too few days on one side of the step to fit a line and a step")
    coef = np.linalg.pinv(design[use]) @ x[..., use, :]            # …×3×3: constant, line and step per component
    return x - design @ coef


def postseismic_rows(cube: Cube, pred: Prediction, t0: int, centre: int, days: dict[int, tuple], dist: dict | None,
                     fit_kind: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per target and later day: the real and the generated
    displacement since the reference days, after `destep`."""
    nearest = {r["ti"]: float(np.min(r["dist_km"])) if len(r["dist_km"]) else np.nan for r in pred.windows}
    cols = slice(t0 - pred.days[0], t0 - pred.days[0] + WINDOW_DAYS)
    rows = []
    for ti, s in enumerate(pred.targets):
        s = int(s)
        if s not in days:
            continue
        ref, later = days[s]
        ok = cube.avail[s, t0:t0 + WINDOW_DAYS]
        if not can_destep(ok, centre):              # no line and step without days on both sides of the step
            continue
        truth = destep(pred.truth[ti, cols].astype(np.float64), ok, centre)
        samples = destep(pred.samples[:, ti, cols].astype(np.float64), ok, centre)
        name = str(cube.sta[s])
        for tau, span in later.items():
            obs, gen = offset(truth, ref, span), offset(samples, ref, span)
            if not (np.isfinite(obs).all() and np.isfinite(gen).all()):
                continue
            mean = gen.mean(axis=0)
            lo, hi = np.quantile(gen, [0.05, 0.95], axis=0, method="weibull") if len(gen) > 1 else (mean, mean)
            row = {"station": name, "day": int(tau), "country": str(cube.country[s]) if len(cube.country) else "",
                   "flagged": bool(cube.fallback_fit[s]) if len(cube.fallback_fit) else False,
                   "fit": (fit_kind or {}).get(name, "standard")}
            if dist is not None:
                row |= {f"rupture_{k}": float(v[s]) for k, v in dist.items()}
            row |= {"nearest_km": nearest.get(ti, np.nan), "reference_days": int(len(ref)), "days": int(len(span)),
                    **{f"observed_{c}": float(obs[k]) for k, c in enumerate("enu")},
                    **{f"generated_{c}": float(mean[k]) for k, c in enumerate("enu")},
                    "observed_h_mm": float(np.hypot(*obs[:2])),
                    "recovered_h": float((mean[:2] @ obs[:2]) / max(obs[:2] @ obs[:2], 1e-9)),
                    "error_h_mm": float(np.hypot(*(mean[:2] - obs[:2]))),
                    "inside90_h": float(np.mean((obs[:2] >= lo[:2]) & (obs[:2] <= hi[:2])))}
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_postseismic(df: pd.DataFrame) -> dict:
    """Per later day, the summaries of Part 1 over the stations with a real
    horizontal displacement of at least MIN_OFFSET_MM."""
    out: dict = {"targets": int(df.station.nunique()) if len(df) else 0, "min_offset_mm": MIN_OFFSET_MM}
    for tau in LATER_DAYS:
        day = df[df.day == tau] if len(df) else df
        sub = day[day.observed_h_mm >= MIN_OFFSET_MM] if len(day) else day
        out[f"day_{tau}"] = {"targets": int(len(day)), "all": _medians(sub) if len(day) else {},
                             "by_rupture_km": _by_bins(sub, "rupture_km", RUPTURE_BINS_KM) if len(day) else {},
                             "by_nearest_km": _by_bins(sub, "nearest_km", NEIGHBOUR_BINS_KM) if len(day) else {}}
    return out


def run_postseismic(setup: Setup, method, label: str, traces: dict | None, root: Path = RESULTS, seed: int = 0,
                    extra: dict | None = None, fit_kind: dict[str, str] | None = None,
                    provenance: dict | None = None, progress=None, window: Window | None = None,
                    case: Case = KAHRAMANMARAS) -> pd.DataFrame:
    """Part 2, on the samples of Part 1."""
    out = root / case.folder / label / "postseismic"
    _refuse_rerun(out, case)
    t_start = time.time()
    cube = setup.cube
    window = window or Window(cube, case, allowed_targets(cube, case, traces))
    pred = window.generate(setup, method, seed, progress)
    dist = rupture.distances(cube.lat, cube.lon, traces) if traces else None
    df = postseismic_rows(cube, pred, window.t0, window.centre, window.later_days, dist, fit_kind)
    ok = cube.avail[:, window.t0:window.t0 + WINDOW_DAYS]
    no_fit = [str(cube.sta[s]) for s in sorted(window.later_days) if not can_destep(ok[s], window.centre)]
    summary = {"method": label, "part": "postseismic", "case": case.name, "cube": case.cube,
               "mainshock": str(case.mainshock), "left_out_no_days_before_or_after_the_step": no_fit,
               "window_first_day": str(cube.days[window.t0]), "reference_days": list(REFERENCE),
               "later_days": list(LATER_DAYS), "later_half_width": LATER_HALF, "ramp_days": RAMP_DAYS,
               "samples": method.n_samples, "seed": seed, **(extra or {}), **summarise_postseismic(df),
               "seconds": round(time.time() - t_start, 1), "provenance": provenance}
    _write(out, summary, {"targets.csv": df})
    return df


# --------------------------------------------------------------------------- Part 3: the year after, for drawing


def year_targets(cube: Cube, dist_km: np.ndarray, case: Case = KAHRAMANMARAS,
                 allowed: np.ndarray | None = None) -> np.ndarray:
    """Stations within YEAR_KM of the rupture with at least YEAR_MIN_DAYS
    days of data from the day after the mainshocks to the window's end."""
    days = pd.DatetimeIndex(cube.days)
    after = np.asarray((days > pd.Timestamp(case.mainshock)) & (days <= pd.Timestamp(case.window[1])))
    ok = (dist_km < YEAR_KM) & (cube.avail[:, after].sum(axis=1) >= YEAR_MIN_DAYS)
    return np.flatnonzero(ok if allowed is None else ok & allowed)


def run_year(setup: Setup, method, label: str, traces: dict, root: Path = RESULTS, seed: int = 0,
             extra: dict | None = None, provenance: dict | None = None, progress=None,
             case: Case = KAHRAMANMARAS) -> dict:
    """Part 3: continuous series by continuation for `year_targets`, kept
    with the real series (series.npz: `samples` S×m×T×3 mm, in the frame of
    their first window, which is detrended; `truth` S×T×3 mm, the cube's
    residuals as they are, NaN where missing). No score."""
    from imonet import stitching
    out = root / case.folder / label / "year"
    _refuse_rerun(out, case)
    t_start = time.time()
    cube = setup.cube
    dist = rupture.distances(cube.lat, cube.lon, traces)
    targets = year_targets(cube, dist["km"], case, allowed_targets(cube, case, traces))
    if not len(targets):
        raise ValueError("no station near the rupture records the year after the mainshocks")
    first = mainshock_day(cube, case) - WINDOW_DAYS // 2
    stop = int(pd.DatetimeIndex(cube.days).searchsorted(pd.Timestamp(case.window[1]), side="right"))
    net = cube.stations(NORMAL)
    method.prepare(cube, setup.scale, net, cube.avail)
    st = stitching.generate(setup, method, targets, net, first, stop, seed, progress=progress)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "series.tmp.npz"
    np.savez_compressed(tmp, station=cube.sta[targets], lat=cube.lat[targets], lon=cube.lon[targets],
                        rupture_km=dist["km"][targets], days=cube.days[first:stop],
                        samples=(st.series["continue"] * setup.scale).astype(np.float32),
                        truth=cube.r[targets, first:stop], ok=cube.avail[targets, first:stop],
                        window_starts=np.array(st.starts), joins=np.array([a for a, _ in st.joins["continue"]]),
                        mainshock_index=np.array(mainshock_day(cube, case) - first))
    tmp.replace(out / "series.npz")
    summary = {"method": label, "part": "year", "case": case.name, "cube": case.cube, "stations": [str(s) for s in cube.sta[targets]],
               "rupture_km": [round(float(d), 1) for d in dist["km"][targets]], "first_day": str(cube.days[first]),
               "last_day": str(cube.days[stop - 1]), "window_starts": [str(cube.days[s]) for s in st.starts],
               "stitching": "continue", "samples": method.n_samples, "seed": seed, **(extra or {}),
               "seconds": round(time.time() - t_start, 1), "provenance": provenance}
    _write(out, summary, {})
    return summary


# --------------------------------------------------------------------------- Part 4: noise away from the earthquakes


def run_noise(setup: Setup, method, label: str, root: Path = RESULTS, seed: int = 0, extra: dict | None = None,
              provenance: dict | None = None, progress=None, case: Case = KAHRAMANMARAS,
              traces: dict | None = None) -> dict:
    """Part 4: experiment A's scores over the window, summarised over the
    stations with at least MIN_NOISE_DAYS days in the fast part (days more
    than 30 from an M ≥ 6 step of the station). Samples of a method with
    more than one are screened as the cube's series were, as in experiment C."""
    out = root / case.folder / label / "noise"
    _refuse_rerun(out, case)
    t_start = time.time()
    cube = setup.cube
    days = pd.DatetimeIndex(cube.days)
    first = int(days.searchsorted(pd.Timestamp(case.window[0])))
    stop = int(days.searchsorted(pd.Timestamp(case.window[1]), side="right"))
    net = cube.stations(NORMAL)                     # every station of the case study; predict leaves out the target
    targets = np.flatnonzero(allowed_targets(cube, case, traces))
    pred = predict(method, cube, setup.scale, targets, net, None, seed, noise_log=setup.noise_log,
                   progress=progress, windows=range_windows(first, stop))
    share = None
    if method.n_samples > 1:
        pred, share = screened(pred)
    per, _ = score(cube, pred, setup.station_scale, setup.skip, setup.keep, noise=setup.noise)
    pos = {int(s): ti for ti, s in enumerate(pred.targets)}
    index = {str(n): i for i, n in enumerate(cube.sta)}
    fast_days = []
    for name in per["station"].astype(str) if len(per) else []:
        s = index[name]
        cells = np.isfinite(pred.truth[pos[s]]).all(axis=1) & np.isfinite(pred.samples[0, pos[s]]).all(axis=1)
        fast_days.append(int((cells & ~setup.skip[s, pred.days]).sum()))
    if len(per):
        per = per.assign(fast_days=fast_days, country=[str(cube.country[index[n]]) if len(cube.country) else ""
                                                       for n in per["station"].astype(str)])
    else:                                           # no station passed the scoring QC: an empty table, with its columns
        per = pd.DataFrame(columns=["station", "fast_days", "country"])
    kept = per[per.fast_days >= MIN_NOISE_DAYS] if len(per) else per
    scores = kept.drop(columns=["fast_days", "country"]) if len(kept) else kept
    summary = {"method": label, "part": "noise", "case": case.name, "cube": case.cube,
               "window": list(case.window), "samples": method.n_samples,
               "seed": seed, "screened": share, "min_fast_days": MIN_NOISE_DAYS,
               "scorable_stations": int(setup.keep.sum()), "qc_dropped": int(len(setup.qc_dropped)),
               "flagged_left_out": setup.fallback_left_out, "scored_stations": int(len(per)),
               **(extra or {}), **summarise(scores),
               "turkiye": summarise(scores[(kept.country == COUNTRY).to_numpy()]) if len(kept) else {},
               "seconds": round(time.time() - t_start, 1), "provenance": provenance}
    _write(out, summary, {"stations.csv": per})
    return summary


# --------------------------------------------------------------------------- driver and comparison


def same_samples(setup: Setup, method, window: Window, stored: pd.DataFrame, seed: int = 0, progress=None) -> dict:
    """Part 2 run after Part 1 (a run that stopped in between) generates
    the samples again from the same seed and station list. This compares
    the generated offsets of Part 1 from the new samples with the stored
    ones; nothing stored is changed."""
    pred = window.generate(setup, method, seed, progress)
    again = offset_rows(setup.cube, pred, window.t0, window.centre, window.offset_days, None).set_index("station")
    stored = stored.set_index("station")
    both = again.index.intersection(stored.index)
    cols = [f"generated_{c}" for c in "enu"]
    diff = (again.loc[both, cols] - stored.loc[both, cols]).abs().to_numpy()
    return {"stations": int(len(both)), "stored_stations": int(len(stored)),
            "max_abs_diff_mm": float(diff.max()) if diff.size else None,
            "median_abs_diff_mm": float(np.median(diff)) if diff.size else None}


def default_parts(method_name: str, remove_steps: bool) -> tuple[str, ...]:
    """Every part the method can run: the year after (Part 3) is drawn for
    the diffusion model alone."""
    return tuple(p for p in PARTS if p != "year" or (method_name == "diffusion" and not remove_steps))


def run(steps: pd.DataFrame, method_name: str, label: str | None = None, parts: tuple[str, ...] | None = None,
        n_samples: int = 16, root: Path = RESULTS, cubes: Path = CUBES, model_dir: Path | None = None,
        target_noise: str = "unknown", remove_steps: bool = False, rupture_path: Path = rupture.RUPTURE,
        seed: int = 0, argv: list[str] | None = None, progress=None, case: Case = KAHRAMANMARAS,
        cube_path: Path | None = None) -> dict:
    """The parts asked for (default: `default_parts`), for one method;
    returns part → summary. With another `case` than the case study (a
    rehearsal), `cube_path` is the cube it runs on."""
    parts = default_parts(method_name, remove_steps) if parts is None else tuple(parts)
    if "year" in parts and "year" not in default_parts(method_name, remove_steps):
        raise ValueError("the year after (Part 3) is drawn for the diffusion model without step removal only: "
                         "continuation was validated for that alone (docs/00-design.md §6.5, §6.6)")
    label = label or (method_name + ("+step-removal" if remove_steps else ""))
    for part in parts:
        _refuse_rerun(root / case.folder / label / part, case)     # before anything is generated
    setup = setup_for(steps, root, cubes, case, cube_path)
    method, extra = method_of(setup, method_name, n_samples, root, model_dir, target_noise, remove_steps, case)
    extra = {"kind": method_name, "remove_steps": remove_steps, **extra}
    uses_file = case.epicentre is None and bool({"offsets", "postseismic", "year"} & set(parts))
    traces = traces_of(case, rupture_path) if uses_file or case.epicentre is not None else None
    cube_file = cubes / f"{case.cube}.npz" if case.cube else Path(cube_path)
    meta = cube_file.with_suffix(".json")
    fit_kind: dict[str, str] = {}
    if meta.exists():
        built = json.loads(meta.read_text())
        fit_kind = {s: "short" for s in built.get("short_fit", [])} | {s: "rate_only" for s in built.get("rate_only_fit", [])}
    prov = _provenance(root, cube_file, model_dir, rupture_path if uses_file else None,
                       {"case": case.name, "method": method_name, "label": label, "parts": list(parts),
                        "samples": n_samples,
                        "target_noise": target_noise, "remove_steps": remove_steps, "seed": seed}, argv)
    done = {}
    window = None
    if {"offsets", "postseismic"} & set(parts):
        window = Window(setup.cube, case, allowed_targets(setup.cube, case, traces))
    if "offsets" in parts:
        df = run_offsets(setup, method, label, traces, root, seed, extra, fit_kind, prov, progress, window, case)
        done["offsets"] = json.loads((root / case.folder / label / "offsets" / "summary.json").read_text())
        if progress:
            a = done["offsets"].get("all", {})
            progress(f"{label} offsets: {len(df)} stations, {a.get('stations')} with at least {MIN_OFFSET_MM:g} mm; "
                     f"recovered {a.get('recovered_h_median')}, error {a.get('error_h_mm_median')} mm")
    if "postseismic" in parts and "offsets" not in parts:
        stored = root / case.folder / label / "offsets" / "targets.csv"
        if stored.exists():                         # Part 1 was scored in an earlier run: are these its samples?
            check = same_samples(setup, method, window, pd.read_csv(stored), seed, progress)
            extra = {**extra, "offsets_regenerated": check}
            if progress:
                progress(f"{label}: offsets regenerated for {check['stations']} stations of Part 1, largest "
                         f"difference from the stored ones {check['max_abs_diff_mm']:.4g} mm")
    if "postseismic" in parts:
        df = run_postseismic(setup, method, label, traces, root, seed, extra, fit_kind, prov, progress, window,
                             case)
        done["postseismic"] = json.loads((root / case.folder / label / "postseismic" / "summary.json").read_text())
        if progress:
            progress(f"{label} postseismic: {df.station.nunique() if len(df) else 0} stations; " + "; ".join(
                f"day {tau}: {done['postseismic'][f'day_{tau}'].get('all', {}).get('stations')} with at least "
                f"{MIN_OFFSET_MM:g} mm" for tau in LATER_DAYS))
    if "year" in parts:
        done["year"] = run_year(setup, method, label, traces, root, seed, extra, prov, progress, case)
        if progress:
            progress(f"{label} year: {len(done['year']['stations'])} stations, {done['year']['first_day']} to "
                     f"{done['year']['last_day']}")
    if "noise" in parts:
        done["noise"] = run_noise(setup, method, label, root, seed, extra, prov, progress, case, traces)
        if progress:
            progress(f"{label} noise: {done['noise'].get('stations')} stations, "
                     f"crps_fast {done['noise'].get('crps_fast')}")
    return done


def compare(a: str, b: str, root: Path = RESULTS, seed: int = 0, case: Case = KAHRAMANMARAS) -> dict:
    """Paired comparison of the horizontal offset errors of two runs over
    the stations both scored with a real offset of at least MIN_OFFSET_MM
    (`significance.paired`: difference of medians with a station bootstrap,
    and the sign test). Negative differences mean `a` is better."""
    da, db = (pd.read_csv(root / case.folder / x / "offsets" / "targets.csv").set_index("station") for x in (a, b))
    both = da.index.intersection(db.index)
    both = both[(da.loc[both, "observed_h_mm"] >= MIN_OFFSET_MM).to_numpy()]
    if not len(both):
        raise ValueError(f"{a} and {b} share no station with an offset of {MIN_OFFSET_MM:g} mm")
    res = {"a": a, "b": b, "score": "error_h_mm", "min_offset_mm": MIN_OFFSET_MM,
           **paired(da.loc[both, "error_h_mm"].to_numpy()[:, None, None],
                    db.loc[both, "error_h_mm"].to_numpy()[:, None, None], seed)}
    (root / case.folder / f"compare_{a}_vs_{b}.json").write_text(json.dumps(res, indent=1))
    return res
