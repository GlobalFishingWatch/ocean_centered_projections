"""Distortion metrics for ocean-centered projections.

Two headline numbers, both dimensionless and both "0 is perfect":

* ``ocean_area_rms``  -- how unevenly ocean area is scaled across the map.
* ``coast_length_rms`` -- how unevenly coastline length is scaled along the
  world's coasts.

Definitions
-----------
A map has one free overall scale, so we first pick the nominal scale that
makes ocean area correct on average: ``S0 = exp(mean_ocean(ln s))`` where
``s`` is the local area scale (map km^2 per globe km^2) and the mean is
weighted by true ocean area.

``ocean_area_rms``   = sqrt(mean_ocean( ln(s / S0)^2 ))
``coast_length_rms`` = sqrt(mean_coast( ln(k / sqrt(S0))^2 ))

``k`` is the local length scale *along the direction the coast runs* (map km
per globe km) and the coast mean is weighted by true coastline length.  Using
``sqrt(S0)`` as the reference means coast length is judged against the same
map scale as ocean area; a map whose coasts are all uniformly 10% too long
relative to its oceans is penalized.  That uniform part is reported separately
as ``coast_length_bias`` and the remainder as ``coast_length_spread``.

Values are natural logs, so 0.10 is roughly a 10% typical error.

Both scales are evaluated pointwise from the Jacobian of the projection, so
the cuts in an interrupted map do not produce spurious infinite lengths.

Run ``python evaluation/metrics.py`` from the repo root for a comparison table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path as FilePath

import h5py
import numpy as np
from matplotlib.path import Path
from scipy import sparse

EARTH_RADIUS_KM = 6371.0
# Natural Earth's "coastline" and "land" layers treat the Caspian as sea.
CASPIAN_BOX = dict(lat=(36.0, 47.6), lon=(46.0, 55.5))
ROOT = FilePath(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Reference data: where the ocean is and where the coast runs
# --------------------------------------------------------------------------
def _in_caspian(lat, lon):
    (a, b), (c, d) = CASPIAN_BOX["lat"], CASPIAN_BOX["lon"]
    return (lat > a) & (lat < b) & (lon > c) & (lon < d)


def _natural_earth(name: str, resolution: str) -> str:
    from cartopy.io import shapereader

    return shapereader.natural_earth(
        resolution=resolution, category="physical", name=name
    )


@dataclass
class Samples:
    """Points on the globe with a weight, and for coasts a direction."""

    lat: np.ndarray  # degrees
    lon: np.ndarray  # degrees
    weight: np.ndarray  # km^2 for area samples, km for coast samples
    east: np.ndarray | None = None  # unit tangent along the coast
    north: np.ndarray | None = None
    is_ocean: np.ndarray | None = None  # for global grids

    def __len__(self):
        return len(self.lat)

    def subset(self, mask) -> "Samples":
        pick = lambda a: None if a is None else a[mask]
        return Samples(
            self.lat[mask],
            self.lon[mask],
            self.weight[mask],
            pick(self.east),
            pick(self.north),
            pick(self.is_ocean),
        )


def global_grid(step_deg: float = 0.25, resolution: str = "50m") -> Samples:
    """Cell-centered lat/lon grid over the whole globe, flagged ocean/land.

    Weights are the true area of each grid cell in km^2.
    """
    import shapefile
    from rasterio import features
    from rasterio.transform import from_origin
    from shapely.geometry import shape

    n_lat, n_lon = round(180 / step_deg), round(360 / step_deg)
    reader = shapefile.Reader(_natural_earth("land", resolution))
    land = features.rasterize(
        [shape(s.__geo_interface__) for s in reader.shapes()],
        out_shape=(n_lat, n_lon),
        transform=from_origin(-180, 90, step_deg, step_deg),
        dtype="uint8",
    ).astype(bool)
    lat = 90 - step_deg * (np.arange(n_lat) + 0.5)
    lon = -180 + step_deg * (np.arange(n_lon) + 0.5)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    cell_area = (
        EARTH_RADIUS_KM**2 * np.radians(step_deg) ** 2 * np.cos(np.radians(lat2))
    )
    is_ocean = ~land & ~_in_caspian(lat2, lon2)
    return Samples(
        lat2.ravel(), lon2.ravel(), cell_area.ravel(), is_ocean=is_ocean.ravel()
    )


def coast_samples(max_piece_km: float = 10.0, resolution: str = "50m") -> Samples:
    """Chop the Natural Earth coastline into short pieces.

    Returns each piece's midpoint, its true length (the weight) and the unit
    tangent (east, north) along it.
    """
    import shapefile

    reader = shapefile.Reader(_natural_earth("coastline", resolution))
    lats, lons, lengths, easts, norths = [], [], [], [], []
    for shp in reader.shapes():
        pts = np.asarray(shp.points, dtype=float)
        parts = list(shp.parts) + [len(pts)]
        for start, stop in zip(parts[:-1], parts[1:]):
            lon, lat = pts[start:stop, 0], pts[start:stop, 1]
            dlon = (np.diff(lon) + 180) % 360 - 180
            dlat = np.diff(lat)
            lat_mid = lat[:-1] + dlat / 2
            e = np.radians(dlon) * np.cos(np.radians(lat_mid)) * EARTH_RADIUS_KM
            n = np.radians(dlat) * EARTH_RADIUS_KM
            seg_len = np.hypot(e, n)
            for i in np.nonzero(seg_len > 0)[0]:
                pieces = int(np.ceil(seg_len[i] / max_piece_km))
                f = (np.arange(pieces) + 0.5) / pieces
                lats.append(lat[i] + f * dlat[i])
                lons.append((lon[i] + f * dlon[i] + 180) % 360 - 180)
                lengths.append(np.full(pieces, seg_len[i] / pieces))
                easts.append(np.full(pieces, e[i] / seg_len[i]))
                norths.append(np.full(pieces, n[i] / seg_len[i]))
    out = Samples(
        np.concatenate(lats),
        np.concatenate(lons),
        np.concatenate(lengths),
        np.concatenate(easts),
        np.concatenate(norths),
    )
    return out.subset(~_in_caspian(out.lat, out.lon))


# --------------------------------------------------------------------------
# Projections: anything that can return a local Jacobian
# --------------------------------------------------------------------------
class ElasticMesh:
    """An Elastic projection stored as an h5 mesh (see notebooks/elastic/core.py).

    The projection is bilinear interpolation of node x/y over each lat/lon
    cell, which makes x, y and the Jacobian *linear* in the node positions.
    ``design_matrices`` exposes that linear map so the same code serves both
    the metric and the optimizer in ``optimize.py``.
    """

    def __init__(self, path):
        self.path = FilePath(path)
        self.sections = []
        with h5py.File(self.path, "r") as f:
            for h in range(int(f.attrs["number of sections"])):
                g = f[f"section {h}"]
                pts = g["projected points"][:, :]
                border = g["boundary"][:]
                self.sections.append(
                    dict(
                        lat=g["latitude"][:],
                        lon=g["longitude"][:],
                        x=pts["x"].copy(),
                        y=pts["y"].copy(),
                        border=np.stack(
                            [border["latitude"], border["longitude"]], axis=-1
                        ),
                    )
                )
        # Node numbering: every (section, row, col) gets a slot.
        self.offsets = np.cumsum([0] + [s["x"].size for s in self.sections])
        self.n_nodes = int(self.offsets[-1])

    # -- node vectors ------------------------------------------------------
    def node_xy(self):
        x = np.concatenate([s["x"].ravel() for s in self.sections])
        y = np.concatenate([s["y"].ravel() for s in self.sections])
        return x, y

    def set_node_xy(self, x, y):
        for h, s in enumerate(self.sections):
            sl = slice(self.offsets[h], self.offsets[h + 1])
            s["x"] = x[sl].reshape(s["x"].shape).copy()
            s["y"] = y[sl].reshape(s["y"].shape).copy()

    # -- which section a point belongs to ----------------------------------
    def section_of(self, lat, lon):
        """Same rule as core.project_points: the last section that contains it."""
        pts = np.stack([lat, lon], axis=-1)
        out = np.full(len(lat), -1)
        for h, s in enumerate(self.sections):
            path = Path(s["border"])
            v = path.vertices
            ccw = np.sum(np.roll(v[:, 1], 1) * v[:, 0] - np.roll(v[:, 0], 1) * v[:, 1])
            if ccw > 0:
                inside = path.contains_points(pts, radius=-1e-9)
            else:
                inside = ~path.contains_points(pts, radius=1e-9)
            out[inside] = h
        return out

    # -- linear maps from node positions to samples -------------------------
    def design_matrices(self, lat, lon):
        """Sparse matrices (P, De, Dn), each n_samples x n_nodes, such that for
        node vectors x, y:

            P @ x   -> projected x of each sample (km)
            De @ x  -> d(x)/d(east)   (map km per globe km)
            Dn @ x  -> d(x)/d(north)

        and likewise for y.
        """
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        sec = self.section_of(lat, lon)
        if (sec < 0).any():
            raise ValueError(f"{(sec < 0).sum()} points fall in no section")
        rows, cols, vp, ve, vn = [], [], [], [], []
        for h, s in enumerate(self.sections):
            idx = np.nonzero(sec == h)[0]
            if not len(idx):
                continue
            glat, glon = s["lat"], s["lon"]
            n_lon = len(glon)
            i = np.clip(np.searchsorted(glat, lat[idx], side="right") - 1, 0, len(glat) - 2)
            j = np.clip(np.searchsorted(glon, lon[idx], side="right") - 1, 0, n_lon - 2)
            dlat, dlon = glat[i + 1] - glat[i], glon[j + 1] - glon[j]
            u = (lat[idx] - glat[i]) / dlat  # 0..1 northward within the cell
            v = (lon[idx] - glon[j]) / dlon  # 0..1 eastward
            # km of ground per unit of u and v
            km_n = np.radians(dlat) * EARTH_RADIUS_KM
            km_e = np.radians(dlon) * EARTH_RADIUS_KM * np.cos(np.radians(lat[idx]))
            for di, dj, wp, wn, we in [
                (0, 0, (1 - u) * (1 - v), -(1 - v), -(1 - u)),
                (0, 1, (1 - u) * v, -v, (1 - u)),
                (1, 0, u * (1 - v), (1 - v), -u),
                (1, 1, u * v, v, u),
            ]:
                rows.append(idx)
                cols.append(self.offsets[h] + (i + di) * n_lon + (j + dj))
                vp.append(wp)
                vn.append(wn / km_n)
                ve.append(we / km_e)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        shape = (len(lat), self.n_nodes)
        make = lambda v: sparse.csr_matrix((np.concatenate(v), (rows, cols)), shape=shape)
        return make(vp), make(ve), make(vn)

    def jacobian(self, lat, lon):
        _, De, Dn = self.design_matrices(lat, lon)
        x, y = self.node_xy()
        out = De @ x, Dn @ x, De @ y, Dn @ y
        if any(np.isnan(o).any() for o in out):
            raise ValueError("samples touch undefined (NaN) mesh nodes")
        return out

    def project(self, lat, lon):
        P, _, _ = self.design_matrices(lat, lon)
        x, y = self.node_xy()
        return P @ x, P @ y


class ProjProjection:
    """Any PROJ projection (e.g. '+proj=eqearth'), differentiated numerically."""

    def __init__(self, proj_string: str):
        from pyproj import Transformer

        self.path = proj_string
        self._t = Transformer.from_crs(
            f"+proj=longlat +R={EARTH_RADIUS_KM * 1000}",
            f"{proj_string} +R={EARTH_RADIUS_KM * 1000} +units=km",
            always_xy=True,
        )

    def project(self, lat, lon):
        x, y = self._t.transform(lon, lat)
        return np.asarray(x), np.asarray(y)

    def jacobian(self, lat, lon, h_deg=1e-4):
        """Numerical derivatives. Each direction uses a step forward and a step
        back; if the two disagree (the sample sits right at an edge of an
        interrupted map, so one step jumps across the cut) the shorter one is
        used, otherwise their average.
        """
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        f = lambda la, lo: tuple(np.asarray(v) for v in self._t.transform(lo, la))
        x0, y0 = f(lat, lon)
        km_n = np.radians(h_deg) * EARTH_RADIUS_KM
        km_e = km_n * np.cos(np.radians(lat))

        def derivative(d_lat, d_lon, km):
            x1, y1 = f(lat + d_lat, lon + d_lon)
            x2, y2 = f(lat - d_lat, lon - d_lon)
            fwd, back = (x1 - x0, y1 - y0), (x0 - x2, y0 - y2)
            n_fwd, n_back = np.hypot(*fwd), np.hypot(*back)
            use_fwd = n_fwd < 0.5 * n_back
            use_back = n_back < 0.5 * n_fwd
            pick = lambda a, b: np.where(use_fwd, a, np.where(use_back, b, (a + b) / 2)) / km
            return pick(fwd[0], back[0]), pick(fwd[1], back[1])

        x_e, y_e = derivative(0, h_deg, km_e)
        x_n, y_n = derivative(h_deg, 0, km_n)
        return x_e, x_n, y_e, y_n


# --------------------------------------------------------------------------
# The metric
# --------------------------------------------------------------------------
def local_scales(projection, samples: Samples):
    """Area scale, coast-direction length scale and max/min stretch ratio."""
    a, b, c, d = projection.jacobian(samples.lat, samples.lon)
    area = a * d - b * c
    frob = a * a + b * b + c * c + d * d
    # ratio of the two principal stretches (1 = conformal)
    root = np.sqrt(np.maximum(frob * frob - 4 * area * area, 0))
    aspect = np.sqrt((frob + root) / np.maximum(frob - root, 1e-300))
    along = None
    if samples.east is not None:
        along = np.hypot(
            a * samples.east + b * samples.north, c * samples.east + d * samples.north
        )
    return area, along, aspect


def _wmean(v, w):
    return float(np.sum(v * w) / np.sum(w))


def _wquantile(v, w, q):
    order = np.argsort(v)
    cum = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cum, q * cum[-1])])


def evaluate(projection, ocean: Samples, coast: Samples) -> dict:
    """Compute the headline metrics plus supporting diagnostics.

    ``ocean`` should hold only ocean points (``global_grid().subset(is_ocean)``).
    """
    s, _, aspect = local_scales(projection, ocean)
    if (s <= 0).any():
        raise ValueError(f"{(s <= 0).sum()} ocean samples are folded over")
    log_s0 = _wmean(np.log(s), ocean.weight)
    area_err = np.log(s) - log_s0

    _, k, _ = local_scales(projection, coast)
    len_err = np.log(k) - log_s0 / 2
    bias = _wmean(len_err, coast.weight)
    not_antarctic = coast.lat > -60

    rms = lambda e, w: float(np.sqrt(_wmean(e * e, w)))
    return dict(
        ocean_area_rms=rms(area_err, ocean.weight),
        coast_length_rms=rms(len_err, coast.weight),
        # supporting detail
        coast_length_bias=bias,
        coast_length_spread=rms(len_err - bias, coast.weight),
        coast_length_rms_excl_antarctica=rms(
            len_err[not_antarctic], coast.weight[not_antarctic]
        ),
        ocean_area_p95_abs=_wquantile(np.abs(area_err), ocean.weight, 0.95),
        coast_length_p95_abs=_wquantile(np.abs(len_err), coast.weight, 0.95),
        ocean_area_within_10pct=_wmean(np.abs(area_err) < np.log(1.1), ocean.weight),
        coast_length_within_10pct=_wmean(np.abs(len_err) < np.log(1.1), coast.weight),
        # not part of the score, but watch it: shape distortion over the ocean
        ocean_shape_rms=rms(np.log(aspect), ocean.weight),
        nominal_scale=float(np.exp(log_s0 / 2)),
    )


def load_reference(grid_step_deg=0.25, coast_piece_km=10.0, resolution="50m"):
    grid = global_grid(grid_step_deg, resolution)
    return grid.subset(grid.is_ocean), coast_samples(coast_piece_km, resolution)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "projections",
        nargs="*",
        help="h5 mesh paths or PROJ strings (default: everything in projection/ plus Equal Earth)",
    )
    parser.add_argument("--grid-step", type=float, default=0.25)
    parser.add_argument("--coast-piece-km", type=float, default=10.0)
    parser.add_argument("--resolution", default="50m", choices=["110m", "50m", "10m"])
    args = parser.parse_args()

    names = args.projections or [
        *sorted(str(p) for p in (ROOT / "projection").glob("*.h5")),
        "+proj=eqearth",
    ]
    ocean, coast = load_reference(args.grid_step, args.coast_piece_km, args.resolution)
    print(
        f"{len(ocean):,} ocean samples ({ocean.weight.sum() / 1e6:.1f} M km2), "
        f"{len(coast):,} coast pieces ({coast.weight.sum():,.0f} km)\n"
    )
    cols = [
        ("ocean_area_rms", "area RMS"),
        ("coast_length_rms", "coast RMS"),
        ("coast_length_bias", "coast bias"),
        ("coast_length_spread", "coast sprd"),
        ("coast_length_rms_excl_antarctica", "coast noAnt"),
        ("ocean_area_within_10pct", "area<10%"),
        ("coast_length_within_10pct", "coast<10%"),
        ("ocean_shape_rms", "shape RMS"),
    ]
    print(f"{'projection':<24}" + "".join(f"{label:>12}" for _, label in cols))
    for name in names:
        proj = ProjProjection(name) if name.startswith("+proj") else ElasticMesh(name)
        m = evaluate(proj, ocean, coast)
        label = name if name.startswith("+proj") else FilePath(name).stem
        print(f"{label:<24}" + "".join(f"{m[key]:>12.4f}" for key, _ in cols))


if __name__ == "__main__":
    main()
