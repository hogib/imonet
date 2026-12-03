"""Step removal with postseismic motion after the step (`imonet
eval-postseismic`; docs/00-design.md §6.4, the check before the freeze).

Step removal (`imonet.step_removal`) estimates each neighbour's coseismic
offset by least squares of a line and a step over ±30 days. After a large
earthquake the first weeks hold fast postseismic motion, which that fit
was not tested against (the amplitude scan `imonet.experiment_steps` plants
steps alone). This check asks, on California's validation years, whether
such motion biases the step estimate and changes what step removal passes
on.

It reuses the amplitude scan's events (runs/P2/events_<split>_<n>.pkl),
targets, pairing and seeds. To each event's step is added a logarithmic
decay with the same spatial pattern,

    u(t) = u_step · [H(t) + ratio · log(1 + t/τ) / log(1 + 90/τ)],

so that `ratio` is the motion added by day 90 as a share of the coseismic
offset. Cases (CASES): no decay; ratio 0.1 and 0.3, each with τ = 20 days
(inside the range of the afterslip template, 17–34 days) and τ = 5 days (a
harder case). The ratios and time constants are chosen for the check and
are modelled on no earthquake; real afterslip also has another spatial
pattern than the coseismic slip, which this ignores to isolate the fit.

Per seen target, amplitude and case:

- rho_h, the share of the planted horizontal offset passed on, measured as
  in the amplitude scan (the planted signal now holds the decay up to the
  days averaged);
- noise_log2, as in the amplitude scan;
- post_rho_<d>, the share of the planted displacement d days after the
  step that is passed on, measured as Part 2 of the case study (`case_study.
  destep`, then the mean around day d minus the mean of days +2 to +11),
  on the paired difference; NaN below MIN_POST_MM.

Per station of the network and case, with no model (steps.csv):
est_ratio_h, step removal's estimate of the station's step from the
planted signal, as a share of the coseismic offset planted.

Rule, fixed before the results (2026-12-03): step removal goes into the
freeze unchanged if, at every amplitude and in every case with a decay,
the median rho_h is within RHO_TOL of its value without decay, and the
median noise_log2 is within NOISE_TOL_LOG2 of zero (the tolerances of the
amplitude scan). The step estimates and post_rho are reported without a
threshold.

Results: runs/P2-postseismic/<label>/<density>_s<seed>/{targets.csv,
steps.csv, summary.json}.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from imonet.case_study import LATER_DAYS, LATER_HALF, REFERENCE, destep
from imonet.case_study import offset as span_offset
from imonet.cube import Cube
from imonet.data import WINDOW_DAYS, detrend, target
from imonet.evaluate import RESULTS, Setup, density_name, method_for, network
from imonet.experiment_b import Event, Predictor, event_signal, offset
from imonet.experiment_steps import (NOISE_TOL_LOG2, QUIET_DAYS, RHO_TOL, SEEN_REL, has_offset_data, noise_log2, scaled,
                                     scored_targets)
from imonet.progress import progress_line
from imonet.provenance import record
from imonet.step_removal import estimate_offsets

FOLDER = "P2-postseismic"
AMPLITUDES_M = (0.3, 3.0)
REFERENCE_DAY = 90.0                         # `ratio` is the decay's displacement on this day over the step's
CASES = ((0.0, None), (0.1, 20.0), (0.3, 20.0), (0.1, 5.0), (0.3, 5.0))   # (ratio, τ in days)
MIN_POST_MM = 1.0                            # a planted later displacement below this is not scored
MIN_DAYS = 5


def case_name(ratio: float, tau: float | None) -> str:
    return "none" if not ratio else f"r{ratio:g}_tau{tau:g}"


def decay(n_days: int, tau: float) -> np.ndarray:
    """log(1 + t/τ) / log(1 + 90/τ) on days t = 0 … n_days − 1 from the step."""
    return np.log1p(np.arange(n_days) / tau) / np.log1p(REFERENCE_DAY / tau)


def signal(cube: Cube, ev: Event, ratio: float = 0.0, tau: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(stations moved, their displacement S'×(T − t0)×3 in mm from the step
    day on): the event's step and, with `ratio`, a logarithmic decay of the
    same pattern."""
    sta, s = event_signal(cube, ev)
    if ratio:
        final = s[:, -1].astype(np.float64)                        # the coseismic offset, S'×3
        s = s + (ratio * final[:, None, :] * decay(s.shape[1], tau)[None, :, None]).astype(np.float32)
    return sta, s


def planted(cube: Cube, ev: Event, ratio: float = 0.0, tau: float | None = None) -> Cube:
    """The cube with `signal` added."""
    sta, s = signal(cube, ev, ratio, tau)
    r = cube.r.copy()
    r[sta, ev.t0:] += s
    return replace(cube, r=r)


def later_spans(ok: np.ndarray, centre: int, later=LATER_DAYS, half_width: int = LATER_HALF):
    """(reference days, {day: days averaged}) with at least MIN_DAYS each, or None."""
    d = np.arange(len(ok))
    ref = np.flatnonzero(ok & (d >= centre + REFERENCE[0]) & (d <= centre + REFERENCE[1]))
    if len(ref) < MIN_DAYS:
        return None
    spans = {}
    for day in later:
        span = np.flatnonzero(ok & (d >= centre + day - half_width) & (d <= centre + day + half_width))
        if len(span) >= MIN_DAYS:
            spans[day] = span
    return (ref, spans) if spans else None


def step_estimates(cube: Cube, ev: Event, net: np.ndarray, setup: Setup, cases=CASES, length: int = WINDOW_DAYS) -> list[dict]:
    """For the network stations that see the step: step removal's estimate
    of the step from the planted signal, as a share of the coseismic offset.
    The estimator is linear, so this is the bias the decay adds, whatever the
    station's own noise; it does not depend on the amplitude."""
    half = length // 2
    w0 = ev.t0 - half
    rel = ev.peak_h / ev.peak_h.max()
    moved, step = signal(cube, ev)
    row_of = {int(m): i for i, m in enumerate(moved)}
    sta = np.array([s for s in net if rel[s] >= SEEN_REL and int(s) in row_of
                    and has_offset_data(cube, int(s), w0, half)], dtype=int)
    if not len(sta):
        return []
    pick = np.array([row_of[int(s)] for s in sta])
    ok = cube.avail[sta, w0:w0 + length]
    true = step[pick, -1].astype(np.float64) / setup.scale                          # the coseismic offset, scaled
    rows = []
    for ratio, tau in cases:
        sig = np.zeros((len(sta), length, 3))                                       # the planted signal alone, mm
        sig[:, half:] = signal(cube, ev, ratio, tau)[1][pick, :length - half]
        y = detrend(np.where(ok[..., None], sig / setup.scale, 0.0), ok)            # as the model's inputs
        est, have = estimate_offsets(y, ok, half)
        for i, s in enumerate(sta):
            den = float(true[i, :2] @ true[i, :2])
            if have[i] and den > 0:
                rows.append({"event": ev.id, "case": case_name(ratio, tau), "ratio": ratio, "tau_days": tau,
                             "station": str(cube.sta[s]), "rel_offset": float(rel[s]),
                             "est_ratio_h": float(est[i, :2] @ true[i, :2] / den)})
    return rows


def score(pred: Predictor, cube: Cube, ev: Event, amplitudes=AMPLITUDES_M, cases=CASES,
          quiet_days: int = QUIET_DAYS, later=LATER_DAYS, half_width: int = LATER_HALF) -> list[dict]:
    """Rows for the event's seen targets at every amplitude and case."""
    setup, length = pred.setup, pred.length
    half = length // 2
    w0 = ev.t0 - half
    rel = ev.peak_h / ev.peak_h.max()
    seen = [int(s) for s in scored_targets(cube, setup) if rel[s] >= SEEN_REL and has_offset_data(cube, s, w0, half)]
    jobs = [(s, w0) for s in seen]
    if not jobs:
        return []
    base = pred.predict(cube, jobs, use_cache=True)
    truth_o = {s: target(cube, setup.scale, s, w0, cube.avail, length)["x"] * setup.scale for s in seen}
    rows = []
    for amp in amplitudes:
        e_amp = scaled(ev, amp)
        for ratio, tau in cases:
            pc = planted(cube, e_amp, ratio, tau)
            plant = pred.predict(pc, jobs, use_cache=False)
            for s in seen:
                ok = cube.avail[s, w0:w0 + length]
                truth_p = target(pc, setup.scale, s, w0, pc.avail, length)["x"] * setup.scale
                planted_signal = (truth_p - truth_o[s]).astype(np.float64)         # what was planted, detrended
                sig = offset(planted_signal, ok, half)
                paired = (plant[(s, w0)] - base[(s, w0)]).mean(axis=0).astype(np.float64)   # L×3, what was passed on
                d = offset(paired, ok, half)
                den = float(sig[:2] @ sig[:2])
                row = {"event": ev.id, "amplitude_m": amp, "case": case_name(ratio, tau), "ratio": ratio,
                       "tau_days": tau, "station": str(cube.sta[s]), "rel_offset": float(rel[s]),
                       "target_mm": float(np.sqrt(den)),
                       "rho_h": float(d[:2] @ sig[:2] / den) if den > 0 else float("nan"),
                       "noise_log2": noise_log2(plant[(s, w0)], base[(s, w0)], ok, half, quiet_days)}
                spans = later_spans(ok, half, later, half_width)
                if spans is not None and ratio:
                    ref, by_day = spans
                    try:
                        a, b = destep(planted_signal, ok, half), destep(paired, ok, half)
                    except ValueError:                             # too few days on one side for a line and a step
                        by_day = {}
                    for day, span in by_day.items():
                        want, got = span_offset(a, ref, span), span_offset(b, ref, span)
                        size = float(np.hypot(*want[:2]))
                        row[f"post_mm_{day}"] = size
                        row[f"post_rho_{day}"] = float(got[:2] @ want[:2] / size ** 2) if size >= MIN_POST_MM \
                            else float("nan")
                rows.append(row)
    return rows


def summarise(df: pd.DataFrame, steps: pd.DataFrame | None = None) -> dict:
    """Per amplitude and case: the count and the medians of rho_h,
    noise_log2 and post_rho; per case, the median step estimate."""
    out: dict = {"by_amplitude": {}, "step_estimate": {}}
    for amp, g in df.groupby("amplitude_m") if len(df) else []:
        cases = {}
        for case, c in g.groupby("case", sort=False):
            row = {"seen": int(len(c)), "rho_h_median": float(c.rho_h.median()),
                   "noise_log2_median": float(c.noise_log2.median()) if c.noise_log2.notna().any() else None}
            for col in [x for x in c.columns if x.startswith("post_rho_")]:
                if c[col].notna().any():
                    row[f"{col}_median"] = float(c[col].median())
                    row[f"{col}_scored"] = int(c[col].notna().sum())
            cases[case] = row
        out["by_amplitude"][f"{amp:g}"] = cases
    if steps is not None and len(steps):
        for case, c in steps.groupby("case", sort=False):
            out["step_estimate"][case] = {"stations": int(len(c)), "est_ratio_h_median": float(c.est_ratio_h.median()),
                                          "est_ratio_h_q05": float(c.est_ratio_h.quantile(0.05)),
                                          "est_ratio_h_q95": float(c.est_ratio_h.quantile(0.95))}
    return out


def run(setup: Setup, method_name: str, density: float | None, seed: int, events: list[Event],
        amplitudes=AMPLITUDES_M, cases=CASES, n_samples: int = 16, root: Path = RESULTS,
        model_dir: Path | None = None, label: str | None = None, target_noise: str = "unknown",
        remove_steps: bool = True, argv: list[str] | None = None, cube_path: Path | None = None,
        progress=None) -> pd.DataFrame:
    """Score `events` at every amplitude and case; with `remove_steps` the
    method is wrapped in step removal with each event's day as its step."""
    t = time.time()
    method, extra = method_for(setup, method_name, density, n_samples, root, model_dir, target_noise=target_noise)
    if remove_steps:
        from imonet.evaluate import kriging_covariance
        from imonet.step_removal import RAMP_DAYS, STEP_SPAN, StepRemoved
        method = StepRemoved(method, kriging_covariance(setup, root))
        extra["step_removal"] = {"span_days": STEP_SPAN, "ramp_days": RAMP_DAYS}
    net = network(setup.cube, density, seed)
    pred = Predictor(method, setup, net, seed=seed)
    rows, est = [], []
    for i, ev in enumerate(events):
        if remove_steps:
            method.step_days = (ev.t0,)
        rows += score(pred, setup.cube, ev, amplitudes, cases)
        est += step_estimates(setup.cube, ev, net, setup, cases)
        if progress:
            progress(progress_line(i + 1, len(events), t, "events"))
    df, steps = pd.DataFrame(rows), pd.DataFrame(est)
    label = label or (method_name + ("+step-removal" if remove_steps else ""))
    out = root / FOLDER / label / f"{density_name(density)}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "targets.csv", index=False)
    steps.to_csv(out / "steps.csv", index=False)
    inputs = [root / "P2" / f"events_validation_{len(events)}.pkl", root / "A" / "krige_covariance.json"]
    inputs += [cube_path] if cube_path else []
    inputs += [Path(model_dir) / "checkpoint.pt"] if model_dir else []
    summary = {"method": label, "kind": method_name, "density": density_name(density), "seed": seed,
               "samples": n_samples, "events": len(events), "amplitudes_m": list(amplitudes),
               "cases": [{"case": case_name(r, tau), "ratio": r, "tau_days": tau} for r, tau in cases],
               "remove_steps": remove_steps, **extra, **summarise(df, steps),
               "seconds": round(time.time() - t, 1),
               "provenance": record({"method": method_name, "label": label, "density": density_name(density),
                                     "seed": seed, "samples": n_samples, "target_noise": target_noise,
                                     "remove_steps": remove_steps}, inputs, argv)}
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1, default=str))
    tmp.replace(out / "summary.json")
    return df


def verdict(root: Path, label: str, density: str = "60km", seed: int = 0) -> pd.DataFrame:
    """The rule for `label` at one density, per amplitude and case with a
    decay: (1) median rho_h within RHO_TOL of its value without decay;
    (2) median noise_log2 within NOISE_TOL_LOG2 of zero. The method passes
    if every row passes both."""
    df = pd.read_csv(root / FOLDER / label / f"{density}_s{seed}" / "targets.csv")
    med = df.groupby(["amplitude_m", "case"], sort=False).agg(rho_h=("rho_h", "median"),
                                                              noise_log2=("noise_log2", "median"),
                                                              seen=("rho_h", "size")).reset_index()
    base = med[med.case == "none"].set_index("amplitude_m").rho_h
    out = med[med.case != "none"].copy()
    out["rho_none"] = out.amplitude_m.map(base)
    out["rho_ratio"] = out.rho_h / out.rho_none
    out["rho_ok"] = (out.rho_ratio - 1).abs() <= RHO_TOL
    out["noise_ok"] = out.noise_log2.abs() <= NOISE_TOL_LOG2
    out["pass"] = out.rho_ok & out.noise_ok
    return out.reset_index(drop=True)
