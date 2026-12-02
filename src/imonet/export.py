"""Plain data for drawing, for readers without the cube or a model (`imonet export`).

Written into runs/export/:

- network.npz: `lat`, `lon` of every station of the cube; the `normal` and
  `held_out` station indices; per evaluation density, the kept stations
  (`net_<density>`, thinning seed 0) and their distances to the nearest kept
  station (`nn_<density>`, km).
- example_idw_noise.npz, example_diffusion.npz: one held-out station in its
  first validation window on the 60 km network: `days`, `truth` (T×3 mm),
  `samples` (m×T×3 mm), and the `station`, `method` and `density` names.
- c_nearest_km.csv: per experiment C period and station, the distance (km) to
  the nearest other station with at least MIN_DAYS available days in the
  period.
- provenance.json: the command, parameters, commit, package versions and the
  hashes of the inputs read.

A part whose inputs do not exist yet is skipped; with nothing written the
command exits with status 1.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from imonet.cube import HELD_OUT, NORMAL, VALIDATION, Cube, pairwise_km
from imonet.data import WINDOW_DAYS, component_scale
from imonet.evaluate import DENSITIES, RESULTS, density_name, network, predict
from imonet.network import nearest_km

FOLDER = "export"
DIFFUSION_MODEL = "diffusion-v3"      # the model of the diffusion example
EXAMPLE_DENSITY_KM = 60.0
EXAMPLE_SAMPLES = 32
MIN_DAYS = 90
PARTS = ("network", "examples", "distances")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _save_npz(path: Path, **arrays) -> Path:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return path


def network_file(cube: Cube, out: Path, seed: int = 0) -> Path:
    arrays = {"lat": cube.lat, "lon": cube.lon, "normal": cube.stations(NORMAL), "held_out": cube.stations(HELD_OUT)}
    for d in DENSITIES:
        net = network(cube, d, seed)
        arrays[f"net_{density_name(d)}"] = net
        arrays[f"nn_{density_name(d)}"] = nearest_km(pairwise_km(cube.lat[net], cube.lon[net]))
    return _save_npz(out / "network.npz", **arrays)


def example_file(cube: Cube, out: Path, method: str, results: Path = RESULTS, model_dir: Path | None = None,
                 density: float | None = EXAMPLE_DENSITY_KM, station: str | None = None,
                 inputs: dict | None = None) -> Path | None:
    """The truth and the samples of one held-out station (the first, unless
    `station` names one) in its first validation window. `inputs` collects
    the files read beside the cube."""
    if method == "diffusion":
        if model_dir is None or not (model_dir / "checkpoint.pt").exists():
            return None
        from imonet.model.methods import DiffusionMethod
        m = DiffusionMethod(model_dir, n_samples=EXAMPLE_SAMPLES)
        label, name, read = "diffusion-v3-unknown", "diffusion", model_dir / "checkpoint.pt"
    else:
        from imonet.baselines import make
        tuning = results / "A" / "idw_tuning.json"
        if not tuning.exists():
            return None
        m = make(method, json.loads(tuning.read_text())[density_name(density)]["length_km"], EXAMPLE_SAMPLES)
        label, name, read = method, method.replace("+", "_"), tuning
    if inputs is not None:
        inputs[str(read)] = _sha256(read)
    held = cube.stations(HELD_OUT)
    s = held[0] if station is None else int(np.flatnonzero(cube.sta == station)[0])
    pred = predict(m, cube, component_scale(cube), np.array([s]), network(cube, density, 0), VALIDATION)
    w = pred.windows[0]
    cols = np.arange(w["t0"], w["t0"] + WINDOW_DAYS) - pred.days[0]
    return _save_npz(out / f"example_{name}.npz", days=cube.days[pred.days[cols]], truth=pred.truth[0, cols],
                     samples=pred.samples[:, 0, cols], station=np.array(str(cube.sta[s])),
                     method=np.array(label), density=np.array(density_name(density)))


def recording_nearest_km(period: str, cubes: Path, inputs: dict | None = None) -> pd.Series | None:
    """Per station: distance (km) to the nearest other station with at
    least MIN_DAYS available days in the experiment C period."""
    from imonet.experiment_c import PERIODS, period_days
    spec = PERIODS[period]
    path = cubes / f"{spec.cube}.npz"
    if not path.exists():
        return None
    if inputs is not None:
        inputs.setdefault(str(path), _sha256(path))
    cube = Cube.load(path)
    days = np.zeros(cube.n_days, dtype=bool)
    for a, b in period_days(cube, spec):
        days[a:b] = True
    recording = (cube.avail[:, days] & ~cube.exclude[:, days]).sum(axis=1) >= MIN_DAYS
    d = pairwise_km(cube.lat, cube.lon)
    np.fill_diagonal(d, np.inf)
    d[:, ~recording] = np.inf
    return pd.Series(d.min(axis=1), index=cube.sta.astype(str))


def distances_file(out: Path, cubes: Path, inputs: dict | None = None) -> Path | None:
    from imonet.experiment_c import PERIODS
    frames = []
    for period in PERIODS:
        near = recording_nearest_km(period, cubes, inputs)
        if near is not None:
            frames.append(pd.DataFrame({"station": near.index, "period": period, "nearest_km": near.to_numpy()}))
    if not frames:
        return None
    path = out / "c_nearest_km.csv"
    tmp = path.with_suffix(".csv.tmp")
    pd.concat(frames, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def _git(*args: str) -> str | None:
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def export(cube_path: Path, results: Path = RESULTS, cubes: Path | None = None, only: tuple[str, ...] = PARTS,
           argv: list[str] | None = None, progress=print) -> dict[str, Path | None]:
    """Write the parts named in `only` and the provenance record; returns
    name → path (None for a part whose inputs are missing)."""
    from imonet.experiment_c import CUBES
    cubes = CUBES if cubes is None else cubes
    out = results / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, str] = {}
    made: dict[str, Path | None] = {}
    if {"network", "examples"} & set(only):
        cube = Cube.load(cube_path)
        inputs[str(cube_path)] = _sha256(cube_path)
    if "network" in only:
        made["network"] = network_file(cube, out)
        progress(f"network: {made['network']}")
    if "examples" in only:
        for name, method, model in (("example_idw_noise", "idw+noise", None),
                                    ("example_diffusion", "diffusion", results / "models" / DIFFUSION_MODEL)):
            made[name] = example_file(cube, out, method, results, model, inputs=inputs)
            progress(f"{name}: {made[name] or 'skipped (inputs missing)'}")
    if "distances" in only:
        made["c_nearest_km"] = distances_file(out, cubes, inputs)
        progress(f"c_nearest_km: {made['c_nearest_km'] or 'skipped (inputs missing)'}")
    if not any(made.values()):
        return made
    status = _git("status", "--porcelain")
    record = {
        "argv": sys.argv if argv is None else argv,
        "parameters": {"cube": str(cube_path), "results": str(results), "cubes": str(cubes), "only": list(only),
                       "diffusion_model": DIFFUSION_MODEL, "example_density_km": EXAMPLE_DENSITY_KM,
                       "example_samples": EXAMPLE_SAMPLES, "min_days": MIN_DAYS, "thinning_seed": 0},
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "versions": {"python": platform.python_version(),
                     **{m: version(m) for m in ("numpy", "pandas", "torch")}},
        "written": {p.name: _sha256(p) for p in made.values() if p},
        "skipped": sorted(name for name, p in made.items() if not p),
        "inputs": inputs,
    }
    tmp = out / "provenance.json.tmp"
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(out / "provenance.json")
    return made
