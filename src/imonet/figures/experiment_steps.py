"""Figure and table of the amplitude scan (work package P2, `imonet eval-steps`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from imonet.evaluate import RESULTS
from imonet.figures.style import INK_2, STYLE, WIDTH, method_style, plt, save

METHODS = ("idw+noise", "gp", "diffusion-v3-unknown", "diffusion-v3-unknown-steprm")
DENSITIES = ("full", "60km")


def load(root: Path = RESULTS) -> pd.DataFrame:
    """Per-target rows of every method and density run, with method and density."""
    parts = []
    for m in METHODS:
        for d in DENSITIES:
            p = root / "P2" / m / f"{d}_s0" / "targets.csv"
            if p.exists():
                parts.append(pd.read_csv(p).assign(method=m, density=d))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def by_amplitude(df: pd.DataFrame) -> pd.DataFrame:
    """Medians per method, density and amplitude: rho_h (seen), noise ratio
    (all targets), leak (outside), and the mean coverage of seen targets."""
    seen, out = df[df.role == "seen"], df[df.role == "outside"]
    keys = ["method", "density", "amplitude_m"]
    return pd.concat({"rho_h": seen.groupby(keys).rho_h.median(),
                      "noise": df.groupby(keys).noise_log2.median().rpow(2.0),
                      "leak": out.groupby(keys).leak.median(),
                      "cover90": seen.groupby(keys).cover90_h.mean()}, axis=1).reset_index()


def amplitude_figure(out: Path, root: Path = RESULTS, name: str = "p2_amplitude") -> Path | None:
    df = load(root)
    if df.empty:
        return None
    s = by_amplitude(df)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.2), sharex=True)
        for j, d in enumerate(DENSITIES):
            for m in METHODS:
                g = s[(s.method == m) & (s.density == d)].sort_values("amplitude_m")
                if len(g):
                    axes[0, j].plot(g.amplitude_m, g.rho_h, **method_style(m))
                    axes[1, j].plot(g.amplitude_m, g.noise, **method_style(m))
            axes[0, j].set_title("full network" if d == "full" else "thinned to 60 km")
            axes[0, j].set_ylim(bottom=0)
            axes[1, j].axhline(1.0, color=INK_2, lw=0.8, ls=(0, (1, 2)))
            axes[1, j].axhspan(1 / 1.1, 1.1, color="#e1e0d9", lw=0, zorder=0)
            axes[1, j].set_yscale("log", base=2)
            axes[1, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axes[1, j].set_xscale("log")
            axes[1, j].set_xlabel("Largest horizontal offset of the event (m)")
        axes[0, 0].set_ylabel("Offset passed on, ρ (median)")
        axes[1, 0].set_ylabel("Noise scale ratio away\nfrom the step (median)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        return save(fig, out, name)


def amplitude_table(out: Path, root: Path = RESULTS, name: str = "p2_amplitude_table") -> Path | None:
    df = load(root)
    if df.empty:
        return None
    s = by_amplitude(df)
    amps = sorted(s.amplitude_m.unique())
    head = " & ".join(f"{a * 100:g}~cm" if a < 1 else f"{a:g}~m" for a in amps)
    lines = [r"\begin{tabular}{ll" + "r" * len(amps) + "rrr}", r"\toprule",
             rf" & & \multicolumn{{{len(amps)}}}{{c}}{{Offset passed on, $\rho$}} & Noise & "
             r"\multicolumn{2}{c}{Leak} \\",
             rf"Network & Method & {head} & 3~m & 1~cm & 3~m \\", r"\midrule"]
    for i, d in enumerate(DENSITIES):
        if i:
            lines.append(r"\addlinespace")
        for j, m in enumerate(METHODS):
            g = s[(s.method == m) & (s.density == d)].set_index("amplitude_m")
            if g.empty:
                continue
            rho = [f"{g.rho_h[a]:.2f}" if a in g.index else "--" for a in amps]
            noise = f"{g.noise[amps[-1]]:.2f}" if amps[-1] in g.index else "--"
            leak = [f"{g.leak[a]:.3f}" if a in g.index and np.isfinite(g.leak[a]) else "--" for a in (amps[0], amps[-1])]
            net = ("full" if d == "full" else "60~km") if j == 0 else ""
            label = method_style(m)["label"].replace("–", "--")
            lines.append(f"{net} & {label} & " + " & ".join(rho + [noise] + leak) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n")
    return path

