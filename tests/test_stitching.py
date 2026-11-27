import numpy as np
import pytest
import torch

from imonet import stitching as P3
from imonet.baselines import Method
from imonet.data import detrend
from imonet.evaluate import Setup, network
from imonet.model.edm import EDM, fit_line, impose
from imonet.model.net import Net

from test_data import synthetic_cube
from test_experiment_steps import STEPS
from test_model import TINY, B, L, batch, randomised


def test_impose_keeps_the_known_shape_and_leaves_the_frame_free():
    g = torch.Generator().manual_seed(0)
    d = torch.randn(B, L, 3, generator=g)
    known = torch.randn(B, L, 3, generator=g)
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[:, :12] = True
    out = impose(d, known, mask)
    r = (out - known)[:, :12]                                   # a line on the known days
    assert torch.allclose(r, fit_line(out - known, mask)[:, :12], atol=1e-5)
    assert torch.equal(out[:, 12:], d[:, 12:])
    t = torch.arange(L, dtype=torch.float32)[None, :, None]
    shifted = known + 0.3 + 0.02 * t                            # already the known shape: unchanged
    assert torch.allclose(impose(shifted, known, mask), shifted, atol=1e-5)


def test_continuation_sampler_returns_the_known_days_up_to_a_line():
    edm = EDM(randomised(Net(TINY)))
    b = batch()
    known = torch.randn(B, L, 3, generator=torch.Generator().manual_seed(3))
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[:, :16] = True
    x = edm.sample(b, L, torch.Generator().manual_seed(5), steps=6, known=known, known_mask=mask)
    r = x - known
    assert torch.allclose(r[:, :16], fit_line(r, mask)[:, :16], atol=1e-4)
    free = edm.sample(b, L, torch.Generator().manual_seed(5), steps=6)
    assert not torch.allclose(x[:, 16:], free[:, 16:])           # the known days steer the rest


def test_window_starts_cover_the_period():
    assert P3.window_starts(0, 731) == [0, 128, 256, 384, 475]
    assert P3.window_starts(10, 266) == [10]
    with pytest.raises(ValueError):
        P3.window_starts(0, 100)


class Slice(Method):
    """Returns a fixed global series over the window, detrended: a method
    whose windows are exact pieces of one series, up to a line each."""
    name = "slice"

    def __init__(self, g: np.ndarray, n_samples: int = 2):
        self.g, self.n_samples = g, n_samples

    def sample(self, batch, rng):
        b, _, length, _ = batch["y"].shape
        out = []
        for i in range(b):
            t0 = int(batch["t0"][i])
            w = self.g[t0:t0 + length]
            out.append(np.repeat(detrend(w[None], np.ones((1, length), bool))[0][None], self.n_samples, 0))
        return np.stack(out)


def test_both_stitchings_rebuild_a_series_cut_into_windows():
    cube = synthetic_cube()
    setup = Setup(cube, STEPS)
    g = np.cumsum(np.random.default_rng(0).normal(size=(cube.n_days, 3)), axis=0).astype(np.float32)
    net = network(cube, None, 0)
    targets = net[:2]
    first, stop = 10, 10 + 3 * L
    st = P3.generate(setup, Slice(g), targets, net, first, stop, length=L, stride=L // 2)
    ok = np.ones((1, stop - first), bool)
    truth = detrend(g[first:stop][None], ok)[0]
    for mode in P3.MODES:
        x = st.series[mode]
        assert np.allclose(detrend(x.reshape(-1, stop - first, 3), np.ones(x.shape[:-1], bool).reshape(-1, stop - first)),
                           truth[None], atol=1e-3), mode


def test_join_ratios_find_a_jump_and_not_a_continuous_series():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 8, 400, 3)).astype(np.float32)
    joins = [(150, 150), (250, 250)]
    _, calm = P3.join_ratios(x, joins)
    jumped = x.copy()
    for j, _ in joins:
        jumped[:, :, j:] += 6.0 * rng.choice([-1, 1], size=(20, 8, 1, 3))
    _, rough = P3.join_ratios(jumped, joins)
    assert abs(calm["step"] - 1) < 0.1 and rough["step"] > 2.5
    assert abs(calm["local"] - 1) < 0.1


def test_join_ratios_see_the_dip_of_a_blend():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 8, 400, 3)).astype(np.float32)
    a, b = 192, 208
    w = P3.cosine_fade(b - a)
    x2 = rng.normal(size=x.shape).astype(np.float32)
    x[:, :, a:b] = (1 - w[:, None]) * x[:, :, a:b] + w[:, None] * x2[:, :, a:b]    # two independent samples mixed
    _, r = P3.join_ratios(x, [(a, b)])
    assert r["local"] < 0.95
