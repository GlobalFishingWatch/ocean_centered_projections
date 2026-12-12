"""Draw a table of H3 cells (for example fishing hours) in each projection.

    python evaluation/h3_map.py DATA OUTPUT_DIR [PROJECTION ...]

DATA is a parquet or csv file with one row per H3 cell: a column of H3 cell
ids (hex strings, all at one resolution) and a column of values.  PROJECTION
is an h5 mesh path or a PROJ string such as "+proj=eqearth"; with none given,
every projection/elastic-X*.h5 is drawn.  One PNG per projection is written
to OUTPUT_DIR.

How a map is drawn
------------------
Each cell's centre is projected, and the map is cut into square pixels of
--pixel-km map kilometres.  A pixel shows the mean value per km^2 of the cells
whose centres land in it (value / true cell area, so the colours do not depend
on the H3 resolution).  Cells are not drawn as hexagons: at global scale they
are smaller than a pixel.  Where a projection inflates an area by more than
the pixel size allows for, cells spread apart and the map looks speckled;
raise --pixel-km to close the gaps.

The data are not part of this repository.  See evaluation/README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path as FilePath

import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mpcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import ROOT, coast_samples
from tissot_plot import load_projection

# h3 renamed its functions between versions 3 and 4
if hasattr(h3, "cell_to_latlng"):
    cell_center, cell_resolution = h3.cell_to_latlng, h3.get_resolution
    mean_cell_km2 = lambda res: h3.average_hexagon_area(res, unit="km^2")
else:
    cell_center, cell_resolution = h3.h3_to_geo, h3.h3_get_resolution
    mean_cell_km2 = lambda res: h3.hex_area(res, unit="km^2")


def load_cells(path, h3_column, value_column):
    """Returns cell-centre lat, lon and value per km^2 for every cell with a value > 0."""
    path = FilePath(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df = df[df[value_column] > 0]
    df = df.groupby(h3_column, as_index=False)[value_column].sum()  # e.g. monthly rows
    centers = np.array([cell_center(c) for c in df[h3_column]])
    km2 = mean_cell_km2(cell_resolution(df[h3_column].iloc[0]))
    return centers[:, 0], centers[:, 1], df[value_column].to_numpy() / km2


def rasterize(x, y, value, bounds, pixel_km):
    """Mean of ``value`` over the points in each pixel; NaN where there are none."""
    x0, x1, y0, y1 = bounds
    nx, ny = int(np.ceil((x1 - x0) / pixel_km)), int(np.ceil((y1 - y0) / pixel_km))
    col = np.clip(((x - x0) / pixel_km).astype(int), 0, nx - 1)
    row = np.clip(((y - y0) / pixel_km).astype(int), 0, ny - 1)
    flat = row * nx + col
    total = np.bincount(flat, weights=value, minlength=nx * ny)
    count = np.bincount(flat, minlength=nx * ny)
    with np.errstate(invalid="ignore"):
        return (total / count).reshape(ny, nx)  # 0 / 0 -> NaN


def fishing_cmap():
    """The pyseas fishing colours when pyseas is installed, otherwise a stand-in."""
    try:
        import pyseas.cm

        return pyseas.cm.dark.fishing
    except (ImportError, AttributeError):
        return matplotlib.colormaps["inferno"]


def draw(projection_spec, lat, lon, density, coast, output, args):
    projection, label, lat_limit = load_projection(projection_spec)
    keep = np.abs(lat) < lat_limit
    x, y = projection.project(lat[keep], lon[keep])
    cx, cy = projection.project(*(v[np.abs(coast.lat) < lat_limit] for v in (coast.lat, coast.lon)))
    ok = np.isfinite(x) & np.isfinite(y)

    # frame the map on the coastline and the data together
    pad = 300
    bounds = (
        min(np.nanmin(cx), x[ok].min()) - pad,
        max(np.nanmax(cx), x[ok].max()) + pad,
        min(np.nanmin(cy), y[ok].min()) - pad,
        max(np.nanmax(cy), y[ok].max()) + pad,
    )
    image = rasterize(x[ok], y[ok], density[keep][ok], bounds, args.pixel_km)

    ny, nx = image.shape
    dpi = 100
    bar_px = 300  # room under the map for the colour bar
    fig = plt.figure(figsize=(nx / dpi, (ny + bar_px) / dpi), dpi=dpi, facecolor="black")
    ax = fig.add_axes([0, bar_px / (ny + bar_px), 1, ny / (ny + bar_px)])  # one pixel per image pixel
    norm = mpcolors.LogNorm(args.vmin, args.vmax, clip=True)
    im = ax.imshow(image, origin="lower", extent=bounds, cmap=fishing_cmap(), norm=norm,
                   interpolation="nearest")
    if not args.no_coast:
        ax.scatter(cx, cy, s=(72 / dpi) ** 2, c="0.45", marker="s", edgecolors="none", zorder=0)
    ax.set_facecolor("black")
    ax.set_xlim(bounds[:2])
    ax.set_ylim(bounds[2:])
    ax.axis("off")

    cax = fig.add_axes([0.3, 0.55 * bar_px / (ny + bar_px), 0.4, 0.15 * bar_px / (ny + bar_px)])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label(f"{label}:  {args.label}", color="white", fontsize=0.08 * bar_px)
    cbar.ax.tick_params(colors="white", labelsize=0.07 * bar_px)
    cbar.outline.set_edgecolor("white")
    fig.savefig(output, dpi=dpi, facecolor="black")
    plt.close(fig)
    print(f"wrote {output}  ({nx} x {ny + bar_px} px, {ok.sum():,} cells)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", help="parquet or csv with one row per H3 cell")
    parser.add_argument("output_dir")
    parser.add_argument("projections", nargs="*",
                        help="h5 mesh paths or PROJ strings (default: projection/elastic-X*.h5)")
    parser.add_argument("--h3-column", default="h3")
    parser.add_argument("--value-column", default="fishing_hours")
    parser.add_argument("--label", default="fishing hours per km$^2$")
    parser.add_argument("--pixel-km", type=float, default=5.0, help="pixel size in map km")
    parser.add_argument("--vmin", type=float, default=1e-2)
    parser.add_argument("--vmax", type=float, default=100.0)
    parser.add_argument("--no-coast", action="store_true", help="leave out the grey coastline")
    args = parser.parse_args()

    projections = args.projections or sorted(str(p) for p in (ROOT / "projection").glob("elastic-X*.h5"))
    out_dir = FilePath(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lat, lon, density = load_cells(args.data, args.h3_column, args.value_column)
    print(f"{len(lat):,} cells with {args.value_column} > 0")
    coast = coast_samples(5.0)
    for spec in projections:
        name = spec.replace("+proj=", "") if spec.startswith("+proj") else FilePath(spec).stem
        draw(spec, lat, lon, density, coast, out_dir / f"h3_{name}.png", args)


if __name__ == "__main__":
    main()
