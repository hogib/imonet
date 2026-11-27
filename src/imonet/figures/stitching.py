"""Table of the stitching test (work package P3, `imonet eval-stitch`)."""

from __future__ import annotations

import json
from pathlib import Path

from imonet.evaluate import RESULTS

LABEL = "diffusion-v3-unknown"
DENSITIES = ("full", "60km")
MODES = (("blend", "Blend"), ("continue", "Continuation"))
BANDS = ("2-8", "8-32", "32-128", "128-365", "365-731")


def load(root: Path = RESULTS, label: str = LABEL) -> dict[str, dict]:
    """Summary of each density run, by density."""
    out = {}
    for d in DENSITIES:
        p = root / "P3" / label / f"{d}_s0" / "summary.json"
        if p.exists():
            out[d] = json.loads(p.read_text())
    return out


def _pct(x: float) -> str:
    return f"{100 * x:+.2f}".replace("-", "$-$")


def _diff(c: dict) -> str:
    lo, hi = (f"{100 * v:+.0f}".replace("-", "$-$") for v in (c["diff_lo"], c["diff_hi"]))
    return f"{c['accuracy']:.2f} ({c['accuracy_reference']:.2f}; {lo}, {hi})"


def stitch_table(out: Path, root: Path = RESULTS, name: str = "p3_stitch_table") -> Path | None:
    """The four criteria per network and method, then the spectral ratios (context)."""
    runs = load(root)
    if not runs:
        return None
    lines = [r"\begin{tabular}{llrrrll}", r"\toprule",
             r" & & \multicolumn{2}{c}{Joins / elsewhere} & CRPS & \multicolumn{2}{c}{Classifier accuracy} \\",
             r"Network & Method & step & local & change (\%) & marginal & conditional \\", r"\midrule"]
    for i, (d, s) in enumerate(runs.items()):
        if i:
            lines.append(r"\addlinespace")
        for j, (m, label) in enumerate(MODES):
            v = s["modes"][m]
            net = ("full" if d == "full" else "60~km") if j == 0 else ""
            lines.append(f"{net} & {label} & {v['step_ratio']:.3f} & {v['local_ratio']:.3f} & "
                         f"{_pct(v['crps']['rel_diff'])} & {_diff(v['c2st']['marginal'])} & "
                         f"{_diff(v['c2st']['conditional'])} " + r"\\")
    lines += [r"\midrule",
              r" & & \multicolumn{5}{l}{Power over the truth's ($\log_2$, median), periods in days} \\",
              r" & & 2--8 & 8--32 & 32--128 & 128--365 & 365--731 \\", r"\midrule"]
    for i, (d, s) in enumerate(runs.items()):
        if i:
            lines.append(r"\addlinespace")
        sp = s["spectra_log2_median"]
        for j, (m, label) in enumerate((("independent", "Independent"),) + MODES):
            net = ("full" if d == "full" else "60~km") if j == 0 else ""
            vals = " & ".join(f"{sp[m][b]:+.2f}".replace("-", "$-$") for b in BANDS)
            lines.append(f"{net} & {label} & {vals} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n")
    return path
