"""Step removal around catalogued earthquakes (work package P2's fallback;
docs/00-design.md §6.3).

The amplitude scan (`imonet.experiment_steps`) found that diffusion v3
passes on a shrinking share of a neighbour's offset once it exceeds about
0.1 m, the edge of the training data's steps. `StepRemoved` wraps a method
so that it never sees a large step: on each catalogued step day in the
window it

1. estimates every neighbour's offset by least squares of a line plus a
   step, a + b·τ + o·H, on its days within STEP_SPAN of the step (the line
   absorbs the window's detrending, which tilts a step; the RAMP_DAYS from
   the step day on are left out of the fit),
2. subtracts o·H from that neighbour and detrends it again over its days, as
   the model's inputs are detrended,
3. generates the target from the step-free neighbours with the wrapped
   method, and
4. adds back the target's offset, kriged from the neighbours' estimated
   offsets with the kriging covariance (`imonet.kriging`), as a step on the
   same day in every sample.

The added offset is the same in every sample: its spread is not modelled,
so the samples' offset intervals carry only the wrapped method's spread.
Displacement is linear in the offsets removed, so the method's response to a
step is linear by construction; what is left to judge is how much of the
offset kriging passes on and what the removal does elsewhere.
"""

from __future__ import annotations

import numpy as np

from imonet.baselines import Method
from imonet.data import detrend
from imonet.kriging import Covariance, krige

STEP_SPAN = 30      # days either side of the step used to estimate it
RAMP_DAYS = 2       # the step day and the next are left out of the fit
MIN_SIDE = 10       # days with data needed on each side


def heaviside(length: int, t: int) -> np.ndarray:
    """0 up to and including the step day t, 1 after (a one-day ramp is
    complete on day t + 1)."""
    return (np.arange(length) > t).astype(np.float32)


def estimate_offsets(y: np.ndarray, ok: np.ndarray, t: int, span: int = STEP_SPAN, ramp: int = RAMP_DAYS,
                     min_side: int = MIN_SIDE) -> tuple[np.ndarray, np.ndarray]:
    """Offset at day t of each series of y (K×L×3, used where ok K×L), by
    least squares of a + b·τ + o·H over the days within `span` of t, with
    [t, t + ramp) left out. (K×3 offsets, K bool: enough days on each side;
    0 where not)."""
    k, length, _ = y.shape
    d = np.arange(length)
    before = (d >= t - span) & (d < t)
    after = (d >= t + ramp) & (d < t + ramp + span)
    out, have = np.zeros((k, 3)), np.zeros(k, bool)
    for j in range(k):
        b, a = ok[j] & before, ok[j] & after
        if b.sum() < min_side or a.sum() < min_side:
            continue
        use = b | a
        tau = (d[use] - t) / span
        design = np.stack([np.ones_like(tau), tau, a[use].astype(float)], axis=1)
        coef, *_ = np.linalg.lstsq(design, y[j, use].astype(np.float64), rcond=None)
        out[j], have[j] = coef[2], True
    return out, have


class StepRemoved(Method):
    """`inner` run on neighbours with the steps at `step_days` (absolute
    cube days) removed, and the target's kriged offset added back."""

    def __init__(self, inner: Method, covariance: Covariance, step_days=()):
        self.inner, self.covariance, self.step_days = inner, covariance, tuple(step_days)
        self.name = f"{inner.name}+step-removal"
        self.n_samples = inner.n_samples

    @property
    def seeded_batches(self) -> bool:
        """Whether the wrapped method takes a whole batch with per-item seeds."""
        from imonet.model.methods import DiffusionMethod
        return isinstance(self.inner, DiffusionMethod) or getattr(self.inner, "seeded_batches", False)

    def prepare(self, cube, scale, network, ok):
        self.inner.prepare(cube, scale, network, ok)

    def remove(self, batch: dict) -> tuple[np.ndarray, np.ndarray]:
        """(neighbours with the steps removed B×K×L×3, the target's kriged
        offsets as series B×L×3), in scaled units."""
        y = batch["y"].copy()
        b, _, length, _ = y.shape
        add = np.zeros((b, length, 3), np.float32)
        for i in range(b):
            t0 = int(batch["t0"][i])
            ok = batch["y_ok"][i] & batch["valid"][i][:, None]
            changed = False
            for day in self.step_days:
                t = int(day) - t0
                if not 0 < t < length - 1:
                    continue
                o, have = estimate_offsets(y[i], ok, t)
                if not have.any():
                    continue
                h = heaviside(length, t)
                y[i, have] -= (o[have][:, None, :] * h[None, :, None]).astype(np.float32)
                one = {"y": np.where(have[:, None, None], o[:, None, :], 0.0)[None].astype(np.float32),
                       "y_ok": have[None, :, None], "valid": (batch["valid"][i] & have)[None],
                       "geom": batch["geom"][i][None]}
                add[i] += krige(one, self.covariance)[0][0, 0][None, :] * h[:, None]
                changed = True
            if changed:
                y[i] = detrend(y[i], batch["y_ok"][i])
        return y, add

    def sample(self, batch, rng):
        y, add = self.remove(batch)
        x = self.inner.sample(batch | {"y": y}, rng)
        return x + add[:, None]
