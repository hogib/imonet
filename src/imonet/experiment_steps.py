"""Large coseismic offsets on validation data (work package P2, `imonet
eval-steps`; docs/00-design.md §6.3).

Kahramanmaraş's near-field offsets reach metres, while the largest
earthquake steps in the training data are about 0.2 m. Before the model is
frozen and run on Türkiye, this scan asks on California's validation years
whether a method's response to a step in its neighbours' series depends on
the step's size.

Events are instantaneous slip (a one-day ramp) on SCEC CFM faults, with a
generic geometry: they test amplitude and are not modelled on a published
earthquake. Each event is planted at every amplitude of AMPLITUDES_M, by
scaling its slip so that the largest horizontal offset at any station equals
that amplitude. Displacement is linear in slip, so the geometry, the
targets and the samples' seeds are the same at every amplitude; a linear
method (IDW, kriging, the Gaussian process) responds in proportion by
construction and is the reference.

Each target is generated over one 256-day window centred on the step, from
the planted and from the original network with identical noise (pairing as
in experiment B). Offsets are measured as at Ridgecrest (`experiment_b.
offset`: mean of 10 days after minus 10 before, skipping 2 either side).
Per target and amplitude:

- seen targets (horizontal offset ≥ SEEN_REL of the event's largest):
  rho_h, the share of the planted horizontal offset passed on (paired
  difference of the sample means, projected on the planted offset);
  err_rel_h, the error of that difference relative to the planted offset;
  cover90_h, whether the planted truth's offset lies in the 90% interval of
  the planted samples' offsets;
- outside targets (offset < OUTSIDE_REL of the largest, but a neighbour
  moves ≥ LEAK_NBR_REL, ten times as much): leak, the paired horizontal offset as a share of the
  largest offset among its neighbours;
- every target: noise_log2, the log2 ratio of the robust scale of the
  planted samples' short-period part to the original samples', on days
  more than `quiet_days` from the step (damage away from the step).

Geometry is recorded beside it (the target's offset relative to its
neighbours', the nearest station's distance), so that a target whose offset
its neighbours do not see is not read as an amplitude effect.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from imonet import events as ev_mod
from imonet.cube import HELD_OUT, Cube, offsets_km
from imonet.data import WINDOW_DAYS, context, target
from imonet.evaluate import RESULTS, Setup, density_name, method_for, network
from imonet.experiment_b import OFFSET_GAP, OFFSET_SPAN, Event, Predictor, offset, planted
from imonet.metrics import fast_part
from imonet.progress import progress_line

AMPLITUDES_M = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)   # largest horizontal offset at any station
SEEN_REL = 0.05             # a target sees the step above this share of the largest offset
OUTSIDE_REL = 0.01          # below this share a target is outside it ...
LEAK_NBR_REL = 0.1          # ... if a neighbour moves at least this share (a tenfold contrast)
MOVING_REL = 1e-4           # stations planted (a 3 m event moves them more than 0.3 mm)
MAX_OUTSIDE = 5             # outside targets scored per event (the nearest)
QUIET_DAYS = 30             # noise scale compared on days farther than this from the step
N_EVENTS = 40
SEED = 20261127

TEMPLATE = ev_mod.EventTemplate(
    name="coseismic-scan", slip_senses=("rlss", "llss", "r", "orlr", "ollr"),
    length_km=(20.0, 150.0), top_km=(0.0, 2.0), bottom_km=(10.0, 15.0), slip_m=1.0,
    time="ramp", duration_days=1.0,
    reference="generic geometry for an amplitude scan; not modelled on a published event")


def scaled(ev: Event, amplitude_m: float) -> Event:
    """The event with its slip scaled so that its largest horizontal offset
    at any station is `amplitude_m`."""
    k = amplitude_m * 1000.0 / float(ev.peak_h.max())
    return replace(ev, placed=replace(ev.placed, slip_m=ev.placed.slip_m * k), peak_h=ev.peak_h * k)


def has_offset_data(cube: Cube, s: int, w0: int, centre: int) -> bool:
    """At least 5 days with data in each span that `offset` averages."""
    ok = cube.avail[s, w0:w0 + 2 * centre]
    before = ok[centre - OFFSET_GAP - OFFSET_SPAN:centre - OFFSET_GAP].sum()
    after = ok[centre + OFFSET_GAP:centre + OFFSET_GAP + OFFSET_SPAN].sum()
    return before >= 5 and after >= 5


def scored_targets(cube: Cube, setup: Setup) -> np.ndarray:
    targets = cube.stations(HELD_OUT)
    return targets[setup.keep[targets]]


def plan(cube: Cube, setup: Setup, split: int, n: int = N_EVENTS, seed: int = SEED, length: int = WINDOW_DAYS,
         catalogue=None, max_tries: int = 5000) -> list[Event]:
    """`n` events on random CFM faults, each with its step in the split so
    that a window centred on it lies in the split, and seen by at least one
    scored held-out target with data on both sides of the step."""
    rng = np.random.default_rng(seed)
    catalogue = catalogue or ev_mod.fault_catalogue()
    days = np.flatnonzero(cube.split_day == split)
    half = length // 2
    targets = scored_targets(cube, setup)
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"only {len(out)} of {n} events seen by a held-out target")
        ev = ev_mod.random_event(TEMPLATE, catalogue, rng, cube.lon, cube.lat)
        u = ev.final_mm()
        peak = np.hypot(u[:, 0], u[:, 1])
        if peak.max() <= 0:
            continue
        t0 = int(days[rng.integers(half, len(days) - half)])
        seen = [s for s in targets if peak[s] >= SEEN_REL * peak.max() and has_offset_data(cube, s, t0 - half, half)]
        if not seen:
            continue
        moving = np.flatnonzero(np.linalg.norm(u, axis=1) > MOVING_REL * peak.max())
        light = replace(ev, green=ev.green[moving].astype(np.float32))
        out.append(Event(len(out), light, t0, t0 + 1, peak, float("nan"), moving))
    return out


def load_or_plan(cube: Cube, setup: Setup, split: int, split_name: str, n: int = N_EVENTS,
                 root: Path = RESULTS, log=print) -> list[Event]:
    """The planned events, from runs/P2/events_<split>_<n>.pkl, or planned
    (deterministically) and saved there with a readable table."""
    path = root / "P2" / f"events_{split_name}_{n}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    t = time.time()
    events = plan(cube, setup, split, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(events))
    rows = [{"event": ev.id, "fault": ev.placed.fault, "rake": ev.placed.rake, "day": str(cube.days[ev.t0]),
             "lon": ev.placed.centre[0], "lat": ev.placed.centre[1], **ev.placed.template.drawn_values()}
            for ev in events]
    pd.DataFrame(rows).to_csv(path.with_suffix(".csv"), index=False)
    log(f"{len(events)} events planned in {time.time() - t:.0f} s ({path})")
    return events


def _robust_scale(x: np.ndarray, axis) -> np.ndarray:
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def noise_log2(plant: np.ndarray, base: np.ndarray, ok: np.ndarray, centre: int, quiet_days: int) -> float:
    """Median over samples and components of log2(robust scale of the
    planted samples' fast part / the original samples'), on days with data
    farther than `quiet_days` from the step; NaN if fewer than 30 such days."""
    quiet = ok & (np.abs(np.arange(len(ok)) - centre) > quiet_days)
    if quiet.sum() < 30:
        return float("nan")
    scales = []
    for x in (plant, base):
        f = fast_part(np.moveaxis(np.where(ok[None, :, None], x, np.nan), 1, 0))   # L×m×3
        scales.append(_robust_scale(f[quiet], axis=0))                            # m×3
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log2(scales[0] / scales[1])
    r = r[np.isfinite(r)]                                                  # a flat component has no scale
    return float(np.median(r)) if r.size else float("nan")


def score(pred: Predictor, cube: Cube, ev: Event, amplitudes=AMPLITUDES_M, quiet_days: int = QUIET_DAYS) -> list[dict]:
    """Rows for the event's seen and outside targets at every amplitude."""
    setup, length = pred.setup, pred.length
    half = length // 2
    w0 = ev.t0 - half
    rel = ev.peak_h / ev.peak_h.max()
    targets = scored_targets(cube, setup)
    nbrs = {}

    def neighbours(s):
        if s not in nbrs:
            ctx = context(cube, setup.scale, cube.lat[s], cube.lon[s], w0, pred.net[pred.net != s], cube.avail,
                          length, pred.k)
            nbrs[s] = ctx["nbr"][ctx["valid"]]
        return nbrs[s]

    seen = [int(s) for s in targets if rel[s] >= SEEN_REL and has_offset_data(cube, s, w0, half)]
    outside = []
    moved_net = pred.net[rel[pred.net] >= LEAK_NBR_REL]
    if len(moved_net):
        still = np.array([s for s in targets if rel[s] < OUTSIDE_REL and has_offset_data(cube, s, w0, half)])
        if len(still):
            e, n = offsets_km(cube.lat[moved_net].mean(), cube.lon[moved_net].mean(), cube.lat[still], cube.lon[still])
            for s in still[np.argsort(np.hypot(e, n))]:
                nb = neighbours(int(s))
                if len(nb) and (rel[nb] >= LEAK_NBR_REL).any():
                    outside.append(int(s))
                if len(outside) >= MAX_OUTSIDE:
                    break
    jobs = [(s, w0) for s in seen + outside]
    if not jobs:
        return []
    base = pred.predict(cube, jobs, use_cache=True)
    truth_o = {s: target(cube, setup.scale, s, w0, cube.avail, length)["x"] * setup.scale for s, _ in jobs}
    rows = []
    for amp in amplitudes:
        e_amp = scaled(ev, amp)
        pc = planted(cube, e_amp)
        plant = pred.predict(pc, jobs, use_cache=False)
        for s, _ in jobs:
            ok = cube.avail[s, w0:w0 + length]
            okm = np.broadcast_to(ok, (len(plant[(s, w0)]), length))
            truth_p = target(pc, setup.scale, s, w0, pc.avail, length)["x"] * setup.scale
            sig = offset(truth_p - truth_o[s], ok, half)                       # planted offset, 3
            off_p, off_b = offset(plant[(s, w0)], okm, half), offset(base[(s, w0)], okm, half)
            d = (off_p - off_b).mean(0)
            nb = neighbours(s)
            nd = offsets_km(cube.lat[s], cube.lon[s], cube.lat[pred.net], cube.lon[pred.net])
            ec, nc = offsets_km(e_amp.placed.centre[1], e_amp.placed.centre[0], cube.lat[s:s + 1], cube.lon[s:s + 1])
            row = {"event": ev.id, "amplitude_m": amp, "station": str(cube.sta[s]),
                   "role": "seen" if s in seen else "outside", "rel_offset": float(rel[s]),
                   "target_mm": float(np.hypot(*sig[:2])), "target_u_mm": float(sig[2]),
                   "nbr_max_mm": float(e_amp.peak_h[nb].max()) if len(nb) else 0.0,
                   "nbr_median_mm": float(np.median(e_amp.peak_h[nb])) if len(nb) else 0.0,
                   "nearest_km": float(np.min(np.hypot(*nd))), "dist_km": float(np.hypot(ec, nc)[0]),
                   "noise_log2": noise_log2(plant[(s, w0)], base[(s, w0)], ok, half, quiet_days)}
            if s in seen:
                den = float(sig[:2] @ sig[:2])
                row["rho_h"] = float(d[:2] @ sig[:2] / den) if den > 0 else float("nan")
                row["err_rel_h"] = float(np.hypot(*(d[:2] - sig[:2])) / np.sqrt(den)) if den > 0 else float("nan")
                obs = offset(truth_p, ok, half)
                lo, hi = np.quantile(off_p, [0.05, 0.95], axis=0, method="weibull") if len(off_p) > 1 else (off_p[0], off_p[0])
                row["cover90_h"] = float(np.mean((obs[:2] >= lo[:2]) & (obs[:2] <= hi[:2])))
                big_u = abs(sig[2]) >= 0.2 * np.sqrt(den)
                row["rho_u"] = float(d[2] / sig[2]) if big_u else float("nan")
            else:
                row["leak"] = float(np.hypot(*d[:2]) / row["nbr_max_mm"]) if row["nbr_max_mm"] > 0 else float("nan")
            rows.append(row)
    return rows


def summarise(df: pd.DataFrame) -> dict:
    """Per amplitude: medians of rho_h, err_rel_h, noise_log2 (seen and
    outside targets) and leak, the mean of cover90_h, and the counts."""
    out = {}
    for amp, g in df.groupby("amplitude_m"):
        seen, outs = g[g.role == "seen"], g[g.role == "outside"]
        out[f"{amp:g}"] = {
            "seen": int(len(seen)), "outside": int(len(outs)),
            "rho_h_median": float(seen.rho_h.median()) if len(seen) else None,
            "err_rel_h_median": float(seen.err_rel_h.median()) if len(seen) else None,
            "cover90_h": float(seen.cover90_h.mean()) if len(seen) else None,
            "rho_u_median": float(seen.rho_u.median()) if len(seen) and seen.rho_u.notna().any() else None,
            "noise_log2_median": float(g.noise_log2.median()) if g.noise_log2.notna().any() else None,
            "leak_median": float(outs.leak.median()) if len(outs) else None}
    return out


def run(setup: Setup, method_name: str, density: float | None, seed: int, events: list[Event],
        amplitudes=AMPLITUDES_M, n_samples: int = 16, root: Path = RESULTS, model_dir: Path | None = None,
        label: str | None = None, target_noise: str = "unknown", remove_steps: bool = False,
        progress=None) -> pd.DataFrame:
    """Score `events` at every amplitude; with `remove_steps`, the method is
    wrapped in `StepRemoved` with each event's day as the catalogued step."""
    t = time.time()
    method, extra = method_for(setup, method_name, density, n_samples, root, model_dir, target_noise=target_noise)
    if remove_steps:
        from imonet.evaluate import kriging_covariance
        from imonet.step_removal import RAMP_DAYS, STEP_SPAN, StepRemoved
        method = StepRemoved(method, kriging_covariance(setup, root))
        extra["step_removal"] = {"span_days": STEP_SPAN, "ramp_days": RAMP_DAYS}
    net = network(setup.cube, density, seed)
    pred = Predictor(method, setup, net, seed=seed)
    rows = []
    for i, ev in enumerate(events):
        if remove_steps:
            method.step_days = (ev.t0,)
        rows += score(pred, setup.cube, ev, amplitudes)
        if progress:
            progress(progress_line(i + 1, len(events), t, "events"))
    df = pd.DataFrame(rows)
    out = root / "P2" / (label or method_name) / f"{density_name(density)}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "targets.csv", index=False)
    summary = {"method": label or method_name, "kind": method_name, "density": density_name(density), "seed": seed,
               "samples": n_samples, "events": len(events), "amplitudes_m": list(amplitudes), **extra,
               "by_amplitude": summarise(df) if len(df) else {}, "seconds": round(time.time() - t, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return df


RHO_TOL = 0.2               # decision rule, fixed before the results (P2 plan, 2026-11-27)
NOISE_TOL_LOG2 = float(np.log2(1.1))
SMALL_M = (0.01, 0.03)


def verdict(root: Path, label: str, reference: str = "gp", density: str = "60km", seed: int = 0) -> pd.DataFrame:
    """The P2 decision rule for `label` at one density, per amplitude:
    (1) median rho_h within RHO_TOL of its value at the smallest amplitudes
    (mean of the medians at SMALL_M); (2) median noise_log2 within
    NOISE_TOL_LOG2 of zero; (3) median leak no larger than `reference`'s.
    The method passes if every amplitude passes all three."""
    def load(name):
        return pd.read_csv(root / "P2" / name / f"{density}_s{seed}" / "targets.csv")
    df, ref = load(label), load(reference)
    seen = df[df.role == "seen"]
    med = seen.groupby("amplitude_m").rho_h.median()
    small = med[[a for a in SMALL_M if a in med.index]].mean()
    noise = df.groupby("amplitude_m").noise_log2.median()
    leak = df[df.role == "outside"].groupby("amplitude_m").leak.median()
    ref_leak = ref[ref.role == "outside"].groupby("amplitude_m").leak.median()
    out = pd.DataFrame({"rho_h": med, "rho_ratio": med / small, "noise_log2": noise,
                        "leak": leak, "leak_reference": ref_leak})
    out["rho_ok"] = (out.rho_ratio - 1).abs() <= RHO_TOL
    out["noise_ok"] = out.noise_log2.abs() <= NOISE_TOL_LOG2
    out["leak_ok"] = out.leak.isna() | (out.leak <= out.leak_reference)
    out["pass"] = out.rho_ok & out.noise_ok & out.leak_ok
    return out
