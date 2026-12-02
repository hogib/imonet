"""Distance of a station to the surface rupture of the 2023-02-06
Kahramanmaraş earthquakes (docs/00-design.md §6.6).

The traces are the "simple_fault" layer (v1.1, February 2024) of

    Reitman, N.G., Briggs, R.W., Barnhart, W.D., Thompson Jobe, J.A.,
    DuRoss, C.B., Hatem, A.E., Gold, R.D., Akçiz, S., Koehler, R.D.,
    Mejstrik, J.D., Collett, C., 2023, Fault rupture mapping of the
    6 February 2023 Kahramanmaraş, Türkiye, earthquake sequence from
    satellite data (v1.1, February 2024): U.S. Geological Survey data
    release, https://doi.org/10.5066/P985I7U2.

(the citation the release gives for itself): simplified fault traces
mapped at 1:750,000 from displacement discontinuities in Sentinel-1 pixel
offsets, each with the earthquake it belongs to (`earthquake`: 7.8 or 7.5).

The release cannot be downloaded by a script, so it is fetched by hand:
download `simple_fault_v1.1_202402_allformats.zip` from the DOI above and
run `imonet fetch rupture --file <that zip, or its .geojson>`. The file is
checked against the hash below and copied to `data/rupture/`, with a record
of where it came from beside it.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from imonet.cube import distance_azimuth

RUPTURE = Path("data/rupture/kahramanmaras_simple_fault_v1.1.geojson")
MEMBER = "simple_fault_v1.1_202402.geojson"                  # its name inside the release's zip
SHA256 = "033f201d48f81f0be624ce91d374f14ef92ab07ca7b87981a8616c627ef16b88"
SOURCE = {"title": "Fault rupture mapping of the 6 February 2023 Kahramanmaraş, Türkiye, earthquake sequence "
                   "from satellite data (v1.1, February 2024)",
          "publisher": "U.S. Geological Survey data release", "doi": "10.5066/P985I7U2", "layer": "simple_fault"}
SPACING_KM = 0.5                                              # traces are densified to at most this
EARTHQUAKES = (7.8, 7.5)


def install(src: Path | str, dest: Path = RUPTURE) -> Path:
    """Copy the simple-fault GeoJSON (given as such, or inside the
    release's zip) to `dest`, after checking its hash, and write
    `<dest>.provenance.json`."""
    src = Path(src)
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            data = z.read(MEMBER)
    else:
        data = src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{src}: sha256 {digest}, expected {SHA256} (simple_fault v1.1, February 2024)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    record = {**SOURCE, "sha256": digest, "from_file": src.name,
              "installed": time.strftime("%Y-%m-%d %H:%M:%S")}
    dest.with_name(dest.name + ".provenance.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return dest


def densify(line: np.ndarray, spacing_km: float = SPACING_KM) -> np.ndarray:
    """Points (lon, lat) along a polyline, at most `spacing_km` apart."""
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        d = float(distance_azimuth(a[1], a[0], np.array([b[1]]), np.array([b[0]]))[0][0])
        n = max(1, int(np.ceil(d / spacing_km)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def load(path: Path | str = RUPTURE, check: bool = True) -> dict[float, np.ndarray]:
    """Earthquake magnitude (7.8, 7.5) → N×2 points (lon, lat) along its
    traces. `check` compares the file with the release's hash."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path}: fetch it by hand and run `imonet fetch rupture --file ...` (imonet.rupture)")
    data = path.read_bytes()
    if check and hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the simple_fault layer of v1.1 (sha256 differs)")
    pts: dict[float, list[np.ndarray]] = {}
    for f in json.loads(data)["features"]:
        g = f["geometry"]
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for line in lines:
            pts.setdefault(float(f["properties"]["earthquake"]), []).append(densify(np.asarray(line, float)[:, :2]))
    return {mag: np.vstack(v) for mag, v in pts.items()}


def distance_km(lat: np.ndarray, lon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distance of each (lat, lon) to the nearest of `points` (N×2 lon, lat)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    return np.array([float(distance_azimuth(la, lo, points[:, 1], points[:, 0])[0].min()) for la, lo in zip(lat, lon)])


def distances(lat: np.ndarray, lon: np.ndarray, traces: dict[float, np.ndarray]) -> dict[str, np.ndarray]:
    """`km`: to the nearest trace of either earthquake; `km_<magnitude>`: to
    each earthquake's."""
    out = {f"km_{mag:g}": distance_km(lat, lon, pts) for mag, pts in traces.items()}
    out["km"] = np.minimum.reduce(list(out.values()))
    return out
