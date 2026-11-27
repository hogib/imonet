"""Checks on the generated windows stored by the classifier two-sample test
(`imonet check-windows`). Read-only: they use runs/C2ST/<label>/<density>/
windows.npz and examples.csv, and sample nothing.

- Near-zero days. In training, the target's missing days are zero before
  noise is added (`data.py`), which never happens at sampling. If the model
  had learned to imitate gaps, generated windows would hold more days, and
  more runs of days, on which every component is near zero than real ones.
- Correlation between components. For each window, the correlation of E-N,
  E-U and N-U, separately for its short-period (fast) and long-period (slow)
  part, real against generated; the difference of medians gets a 95%
  interval from a bootstrap over stations.
- Classifier accuracy of two generators on the same windows, with a 95%
  interval for the difference from a bootstrap over stations.

Every stored window of the stations the classifier test scores (QC and
fallback fits, as `c2st.filter_windows`) is used, the overlapping training
windows included; the bootstraps resample stations, so
the overlap does not narrow the intervals."""

from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from imonet.metrics import slow_part
from imonet.progress import progress_line

DENSITIES = ("full", "25km", "60km", "100km")
PAIRS = ((0, 1, "E-N"), (0, 2, "E-U"), (1, 2, "N-U"))
EPS = (0.02, 0.05, 0.1)            # near-zero thresholds, in units of the window's scale
MIN_DAYS = 30                      # days with data needed for a window's correlation
BOOT = 1000


def _rng(*key: str) -> np.random.Generator:
    """A generator seeded by the cell's name, so results do not depend on the
    order in which labels are checked."""
    return np.random.default_rng(zlib.crc32("/".join(key).encode()))


def load(root: Path, label: str, density: str, scored: set[str]) -> dict | None:
    """The stored windows of one classifier-test cell, restricted to the
    scored stations (QC and fallback fits, as `c2st.filter_windows`)."""
    path = root / "C2ST" / label / density / "windows.npz"
    if not path.exists():
        return None
    z = np.load(path)
    w = {k: z[k] for k in z.files}
    keep = np.isin(w["station"].astype(str), sorted(scored))
    return {k: v[keep] for k, v in w.items()}


def near_zero(x: np.ndarray, ok: np.ndarray, eps: float) -> tuple[float, float]:
    """x: windows × days × 3, ok: windows × days. Share of days with data on
    which every component is within eps of zero, and share of days with data
    that lie in a run of two or more such consecutive days."""
    near = (np.abs(x) < eps).all(-1) & ok
    prev = np.zeros_like(near)
    prev[:, 1:] = near[:, :-1]
    nxt = np.zeros_like(near)
    nxt[:, :-1] = near[:, 1:]
    run = near & (prev | nxt)
    n = ok.sum()
    return near.sum() / n, run.sum() / n


def window_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-window correlation of a and b (windows × days, NaN where missing);
    NaN for windows with fewer than MIN_DAYS common days or a constant series."""
    out = np.full(len(a), np.nan)
    both = np.isfinite(a) & np.isfinite(b)
    for i in range(len(a)):
        if both[i].sum() >= MIN_DAYS:
            u, v = a[i, both[i]], b[i, both[i]]
            if u.std() > 0 and v.std() > 0:
                out[i] = np.corrcoef(u, v)[0, 1]
    return out


def parts(x: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast and slow parts (windows × days × 3) of windows with gaps as NaN."""
    t = np.moveaxis(np.where(ok[..., None], x, np.nan).astype(float), 1, 0)   # days first
    slow = slow_part(t)
    return np.moveaxis(t - slow, 0, 1), np.moveaxis(slow, 0, 1)


def _blocks(station: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(station == s) for s in np.unique(station)]


def _boot(blocks: list[np.ndarray], stat, rng: np.random.Generator, n: int = BOOT) -> tuple[float, float]:
    """95% interval of stat(indices) over resamples of whole stations."""
    vals = [stat(np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]))
            for _ in range(n)]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def check(root: Path, labels: list[str], scored: set[str], log=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Near-zero days and component correlations for every stored density of
    each label, on the windows of the `scored` stations: (gaps, correlations).
    log, if given, gets a line per cell."""
    gaps, corrs = [], []
    cells = [(label, d) for label in labels for d in DENSITIES
             if (root / "C2ST" / label / d / "windows.npz").exists()]
    t_start = time.time()
    for done, (label, d) in enumerate(cells):
        if log:
            log(f"{label} {d}" + progress_line(done, len(cells), t_start, "cells"))
        w = load(root, label, d, scored)
        assert w is not None
        ok, sta = w["ok"], w["station"].astype(str)
        for eps in EPS:
            rd, rr = near_zero(w["real"], ok, eps)
            gd, gr = near_zero(w["fake"], ok, eps)
            gaps.append(dict(method=label, density=d, eps=eps, windows=len(ok), stations=len(set(sta)),
                             real_day=rd, gen_day=gd, real_run=rr, gen_run=gr))
        blocks = _blocks(sta)
        for part, real, gen in zip(("fast", "slow"), parts(w["real"], ok), parts(w["fake"], ok)):
            for i, j, pair in PAIRS:
                cr, cg = window_corr(real[..., i], real[..., j]), window_corr(gen[..., i], gen[..., j])
                lo, hi = _boot(blocks, lambda k: np.nanmedian(cg[k]) - np.nanmedian(cr[k]), _rng(label, d, part, pair))
                qr, qg = np.nanquantile(cr, [0.25, 0.5, 0.75]), np.nanquantile(cg, [0.25, 0.5, 0.75])
                corrs.append(dict(method=label, density=d, part=part, pair=pair,
                                  real_q25=qr[0], real_median=qr[1], real_q75=qr[2],
                                  gen_q25=qg[0], gen_median=qg[1], gen_q75=qg[2],
                                  diff_median=qg[1] - qr[1], diff_lo=lo, diff_hi=hi))
    if log and cells:
        log("all cells" + progress_line(len(cells), len(cells), t_start, "cells"))
    return pd.DataFrame(gaps), pd.DataFrame(corrs)


def compare_accuracy(root: Path, a: str, b: str, classifier: str = "features") -> pd.DataFrame:
    """Accuracy of the classifier test against generators b and a on the same
    windows, per density and variant, with a 95% station-bootstrap interval
    for b − a."""
    rows = []
    for d in DENSITIES:
        for variant in ("marginal", "conditional"):
            paths = [root / "C2ST" / m / d / variant / classifier / "examples.csv" for m in (a, b)]
            if not all(p.exists() for p in paths):
                continue
            ex = []
            for p in paths:
                e = pd.read_csv(p)
                e["correct"] = ((e.p_generated > 0.5) == e.generated).astype(float)
                ex.append(e[["station", "t0", "generated", "correct"]])
            m = ex[0].merge(ex[1], on=["station", "t0", "generated"], suffixes=("_a", "_b"))
            if len(m) != len(ex[0]) or len(m) != len(ex[1]):
                raise ValueError(f"{d} {variant}: {a} and {b} were not tested on the same windows")
            ca, cb = m.correct_a.to_numpy(), m.correct_b.to_numpy()
            lo, hi = _boot(_blocks(m.station.to_numpy()), lambda k: cb[k].mean() - ca[k].mean(),
                           _rng(a, b, d, variant), n=5 * BOOT)
            rows.append(dict(a=a, b=b, density=d, variant=variant, examples=len(m),
                             accuracy_a=ca.mean(), accuracy_b=cb.mean(), diff=cb.mean() - ca.mean(),
                             diff_lo=lo, diff_hi=hi))
    return pd.DataFrame(rows)


def write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return path
