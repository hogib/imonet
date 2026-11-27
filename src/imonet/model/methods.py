"""Trained models as evaluation methods (`imonet.baselines.Method`).

`sample(batch, rng)` takes a numpy batch of contexts and returns B×m×L×3 in
scaled units. The diffusion model encodes the neighbours once, repeats the
batch m times and runs the sampler; its initial noise comes from a torch
generator seeded from `rng`, so a run is repeatable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from imonet.baselines import MeanPlusNoise, Method
from imonet.model.edm import EDM, Regress
from imonet.train import load, to_torch

SAMPLE_CHUNK = 512           # sequences per sampler call (8 GB GPU)


class DiffusionMethod(Method):
    name = "diffusion"

    def __init__(self, model_dir: Path, n_samples: int = 32, steps: int = 32, guidance: float = 1.0,
                 target_noise: str = "unknown"):
        """target_noise: "given" passes the target station's noise level
        (`target_noise` in the batch) to a model trained with it; "unknown"
        withholds it."""
        kind, net, cfg, self.scale = load(model_dir)
        if kind != "diffusion":
            raise ValueError(f"{model_dir} is a {kind} model")
        if target_noise not in ("given", "unknown"):
            raise ValueError(f"target_noise must be given or unknown, not {target_noise}")
        if target_noise == "given" and not cfg.net.station_noise:
            raise ValueError(f"{model_dir} was trained without the target noise level")
        self.target_noise = target_noise
        self.edm, self.n_samples, self.steps, self.guidance = EDM(net, cfg.edm), n_samples, steps, guidance
        self.device = next(net.parameters()).device

    def sample(self, batch, rng):
        b, _, length, _ = batch["y"].shape
        cond = to_torch(batch, self.device)
        if self.target_noise == "unknown" or "target_noise" not in cond:
            cond.pop("target_noise", None)
            cond.pop("target_noise_ok", None)
        rep = {k: v.repeat_interleave(self.n_samples, dim=0) for k, v in cond.items()}   # B·m rows
        g = torch.Generator(device=self.device)
        g.manual_seed(int(rng.integers(2 ** 62)))
        noise = None
        if "item_seed" in batch:
            # Each item's initial noise from its own seed, whatever the batch
            # holds: paired runs (experiment B) get identical noise per item.
            noise = torch.cat([torch.randn((self.n_samples, length, 3),
                                           generator=torch.Generator().manual_seed(int(seed)))
                               for seed in batch["item_seed"]]).to(self.device)
        known = mask = None
        if "known" in batch:
            # Continuation (P3): per item and sample, B×m×L×3 known values
            # and a B×L mask of the days they hold, imposed up to a line.
            known = torch.as_tensor(np.asarray(batch["known"], dtype=np.float32), device=self.device)
            known = known.reshape(b * self.n_samples, length, 3)
            mask = torch.as_tensor(np.asarray(batch["known_ok"], dtype=bool), device=self.device)
            mask = mask.repeat_interleave(self.n_samples, dim=0)
        chunk = SAMPLE_CHUNK if self.guidance == 1.0 else SAMPLE_CHUNK // 2   # guidance runs the net twice
        out = []
        for a in range(0, b * self.n_samples, chunk):
            part = {k: v[a:a + chunk] for k, v in rep.items()}
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                part_noise = None if noise is None else noise[a:a + chunk]
                kw = {} if known is None else {"known": known[a:a + chunk], "known_mask": mask[a:a + chunk]}
                out.append(self.edm.sample(part, length, g, self.steps, self.guidance, part_noise, **kw).float())
        x = torch.cat(out).reshape(b, self.n_samples, length, 3)
        return x.cpu().numpy()


class RegressMethod(Method):
    name = "regress"

    def __init__(self, model_dir: Path, target_noise: str = "unknown"):
        """target_noise as for `DiffusionMethod`: "given" passes the target
        station's noise level to a model trained with it, "unknown" withholds
        it (a model trained without the level ignores it either way)."""
        kind, net, cfg, self.scale = load(model_dir)
        if kind != "regress":
            raise ValueError(f"{model_dir} is a {kind} model")
        if target_noise not in ("given", "unknown"):
            raise ValueError(f"target_noise must be given or unknown, not {target_noise}")
        if target_noise == "given" and not cfg.net.station_noise:
            raise ValueError(f"{model_dir} was trained without the target noise level")
        self.target_noise = target_noise
        self.model = Regress(net)
        self.device = next(net.parameters()).device

    @torch.no_grad()
    def sample(self, batch, rng):
        cond = to_torch(batch, self.device)
        if self.target_noise == "unknown":
            cond.pop("target_noise", None)
            cond.pop("target_noise_ok", None)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            x = self.model.predict(cond, batch["y"].shape[2])
        return x.float().cpu().numpy()[:, None]


class RegressNoise(MeanPlusNoise):
    """Regress's prediction plus white + flicker noise per component, fitted
    to the neighbours' departures from their own regress predictions, as
    `idw+noise` and `krige+noise` do with their means: the control for
    whether the diffusion model is more than its own best single prediction
    plus noise. The target's noise level is withheld, as for regress; the
    neighbours' predictions are made in one batch per call."""
    name = "regress+noise"

    def __init__(self, model_dir: Path, n_samples: int = 32):
        super().__init__(n_samples)
        self.regress = RegressMethod(model_dir, "unknown")
        self.scale = self.regress.scale

    def mean(self, batch: dict) -> np.ndarray:
        return self.regress.sample(batch, None)[:, 0]

    def all_departures(self, batch: dict) -> list[tuple[np.ndarray, np.ndarray]]:
        """As `MeanPlusNoise.departures` for every sample, with all the
        neighbours' regress predictions made in batches of SAMPLE_CHUNK."""
        b, length = batch["y"].shape[0], batch["y"].shape[2]
        per = [self.neighbour_contexts(batch, i) for i in range(b)]
        flat = [ctx for p in per for _, ctx in p]
        pred = np.zeros((0, length, 3), dtype=np.float32)
        if flat:
            chunks = (flat[a:a + SAMPLE_CHUNK] for a in range(0, len(flat), SAMPLE_CHUNK))
            pred = np.concatenate([self.mean({k: np.stack([np.asarray(c[k]) for c in part]) for k in flat[0]})
                                   for part in chunks])
        out, n = [], 0
        for i, p in enumerate(per):
            slots = [slot for slot, _ in p]
            out.append((batch["y"][i, slots] - pred[n:n + len(slots)], batch["y_ok"][i, slots]))
            n += len(slots)
        return out
