"""Structural edits to an Elastic h5 mesh, applied before tuning.

    refine     halve the grid spacing (the projection itself is unchanged,
               because bilinear interpolation of a bilinear patch is exact)
    add_slits  open extra cuts through land along meridians

A slit is stored as one more section: a copy of the section it sits in, whose
border is a one-cell-wide strip on the east side of the slit.  The copy's nodes
on the slit line are nudged by 10 m, so optimize.tie_matrix (which ties nodes
that coincide) leaves them free to move apart; every other node stays tied, so
the map is continuous everywhere except across the slit.

    python evaluation/variants.py refine SOURCE OUTPUT
    python evaluation/variants.py slits  SOURCE OUTPUT [N_SLITS]
"""

from __future__ import annotations

import shutil
import sys

import h5py
import numpy as np

from metrics import ElasticMesh, global_grid

# (longitude, closed southern tip, northern end or None = runs to the existing tear)
SLITS = [
    (45.0, 18.0, None),  # Arabia
    (78.0, 12.0, None),  # India
    (102.0, 15.0, None),  # Indochina
    (90.0, -84.0, -69.0),  # East Antarctica, closed at both ends
]
NUDGE_KM = 0.01


def refine(source, output):
    shutil.copy(source, output)
    with h5py.File(output, "r+") as f:
        for h in range(int(f.attrs["number of sections"])):
            g = f[f"section {h}"]
            lat, lon, pts = g["latitude"][:], g["longitude"][:], g["projected points"][:, :]
            mid = lambda v: np.insert(v, np.arange(1, len(v)), (v[:-1] + v[1:]) / 2)
            fine = np.empty((2 * len(lat) - 1, 2 * len(lon) - 1), dtype=pts.dtype)
            for name in ("x", "y"):
                v = pts[name]
                v = np.insert(v, np.arange(1, v.shape[0]), (v[:-1] + v[1:]) / 2, axis=0)
                v = np.insert(v, np.arange(1, v.shape[1]), (v[:, :-1] + v[:, 1:]) / 2, axis=1)
                fine[name] = v
            for name, data in (("latitude", mid(lat)), ("longitude", mid(lon)),
                               ("projected points", fine)):
                del g[name]
                g.create_dataset(name, data=data)


def add_slits(source, output, slits=SLITS):
    shutil.copy(source, output)
    mesh = ElasticMesh(source)
    grid = global_grid(0.25)
    is_land = lambda la, lo: ~grid.is_ocean.reshape(720, 1440)[
        np.clip(((90 - la) / 0.25).astype(int), 0, 719), ((lo + 180) / 0.25).astype(int) % 1440]
    with h5py.File(output, "r+") as f:
        n = int(f.attrs["number of sections"])
        for lon0, tip, top in slits:
            line_lat = np.arange(tip + 0.05, 89, 0.05)
            sec_line = mesh.section_of(line_lat, np.full_like(line_lat, lon0 + 0.01))
            home = sec_line[0]
            s = mesh.sections[home]
            step_lat, step_lon = s["lat"][1] - s["lat"][0], s["lon"][1] - s["lon"][0]
            if top is None:  # run north until the line leaves its section
                leaves = np.nonzero(sec_line != home)[0][0]
                crossing = line_lat[leaves]
                node_top = np.ceil(crossing / step_lat) * step_lat  # ghost node past the tear
                strip_top = crossing - 0.02
                open_lat = line_lat[:leaves]
            else:
                node_top, strip_top = top - step_lat, top
                open_lat = np.arange(tip, top, 0.05)
            # the slit must not cut any ocean
            assert is_land(open_lat, np.full_like(open_lat, lon0)).all(), (lon0, "crosses water")
            f.copy(f"section {home}", f"section {n}")
            g = f[f"section {n}"]
            # strip east of the slit, counter-clockwise in (lon, lat)
            ring = [(tip, lon0), (tip, lon0 + step_lon)]
            if top is None:  # the strip's top follows the tear, staying just inside it
                for lo in np.arange(lon0 + step_lon, lon0 - 1e-9, -0.05):
                    inside = mesh.section_of(line_lat, np.full_like(line_lat, min(max(lo, lon0 + 0.01), lon0 + step_lon - 0.01))) == home
                    ring.append((line_lat[np.nonzero(~inside)[0][0]] - 0.1, lo))
            else:
                ring += [(strip_top, lon0 + step_lon), (strip_top, lon0)]
            ring = np.array(ring + ring[:1])
            border = np.empty(len(ring), dtype=g["boundary"].dtype)
            border["latitude"], border["longitude"] = ring[:, 0], ring[:, 1]
            del g["boundary"]
            g.create_dataset("boundary", data=border)
            pts = g["projected points"][:, :]
            j = int(np.argmin(np.abs(s["lon"] - lon0)))
            rows = np.nonzero((s["lat"] > tip + 1e-9) & (s["lat"] <= node_top + 1e-9))[0]
            assert not np.isnan(pts["x"][rows, j]).any()
            pts["x"][rows, j] += NUDGE_KM
            g["projected points"][:, :] = pts
            print(f"slit at lon {lon0}: lat {tip} to {strip_top:.2f} in section {home}, "
                  f"{len(rows)} nodes freed, stored as section {n}")
            n += 1
        f.attrs["number of sections"] = n
        del f["sections"]
        f.create_dataset("sections", data=np.array([f"section {h}".encode() for h in range(n)], dtype=object),
                         dtype=h5py.special_dtype(vlen=bytes))
        # projected boundary: one outline per section; recomputed by optimize.save_mesh
        old = f["projected boundary"][:]
        del f["projected boundary"]
        f.create_dataset("projected boundary", data=np.zeros(
            sum(len(f[f"section {h}/boundary"]) for h in range(n)), dtype=old.dtype))


if __name__ == "__main__":
    if sys.argv[1] == "refine":
        refine(sys.argv[2], sys.argv[3])
    else:  # optional 4th argument: use only the first N slits
        add_slits(sys.argv[2], sys.argv[3], SLITS[: int(sys.argv[4])] if len(sys.argv) > 4 else SLITS)
