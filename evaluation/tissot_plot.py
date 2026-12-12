"""Draw Elastic meshes with equal-sized circles on the globe projected onto
them (Tissot-style), to show area and shape distortion at a glance.

Every circle has the same true radius. On a perfect map each would be drawn
as a circle the size of the reference one in the legend: bigger or smaller
means area is exaggerated or shrunk, a squashed ellipse means shape distortion.
Each circle is coloured by its drawn area relative to that ideal area, and
the coastline is coloured by its drawn length relative to its ideal length.

    python evaluation/tissot_plot.py out.png projection/elastic-X.h5 projection/elastic-X-tuned.h5
    python evaluation/tissot_plot.py out.png +proj=eqearth +proj=merc

PROJ strings work as well as h5 meshes. Mercator is cut off at 85.05 degrees
(the Web Mercator limit) for both the drawing and the scores.
"""

import sys
from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle

from metrics import (
    EARTH_RADIUS_KM, ElasticMesh, ProjProjection, coast_samples, evaluate, global_grid, local_scales,
)

OCEAN_COLOR, LAND_COLOR = "#dbe9f4", "#c9c9c9"
AREA_LIMIT = 2.0  # colour scale runs from 1/AREA_LIMIT to AREA_LIMIT times ideal
LENGTH_LIMIT = 1.5  # same, for coastline length


def circle_centers(spacing_deg=15.0):
    lats, lons = [], []
    for lat in np.arange(-75, 75 + 1e-9, spacing_deg):
        n = max(1, round(360 * np.cos(np.radians(lat)) / spacing_deg))
        offset = (lat / spacing_deg % 2) * 180 / n  # stagger alternate rows
        lon = (-180 + offset + 360 * np.arange(n) / n + 180) % 360 - 180
        lats.append(np.full(n, lat))
        lons.append(lon)
    return np.concatenate(lats), np.concatenate(lons)


def small_circle(lat0, lon0, radius_km, n=72):
    """Points at a fixed great-circle distance from (lat0, lon0)."""
    d = radius_km / EARTH_RADIUS_KM
    bearing = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p0, l0 = np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.sin(p0) * np.cos(d) + np.cos(p0) * np.sin(d) * np.cos(bearing))
    lon = l0 + np.arctan2(
        np.sin(bearing) * np.sin(d) * np.cos(p0), np.cos(d) - np.sin(p0) * np.sin(lat)
    )
    return np.degrees(lat), (np.degrees(lon) + 180) % 360 - 180


# label and latitude limit for projections given as PROJ strings
PROJ_INFO = {
    "+proj=eqearth": ("Equal Earth", 90.0),
    "+proj=spilhaus": ("Spilhaus", 90.0),
    "+proj=merc": ("Web Mercator (cut at 85.05\N{DEGREE SIGN})", 85.05),
}


def load_projection(spec):
    """Returns (projection, label, latitude limit)."""
    if spec.startswith("+proj"):
        label, lat_limit = PROJ_INFO.get(spec, (spec, 90.0))
        return ProjProjection(spec), label, lat_limit
    return ElasticMesh(spec), FilePath(spec).stem, 90.0


def polygon_area(x, y):
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def main(output, paths, radius_km=400.0):
    grid = global_grid(0.5)
    all_ocean, all_land = grid.subset(grid.is_ocean), grid.subset(~grid.is_ocean)
    all_coast = coast_samples(10.0)
    clat, clon = circle_centers()
    # is each circle centre over ocean? (nearest grid cell)
    n_lon = 720
    row = np.clip(((90 - clat) / 0.5).astype(int), 0, 359)
    col = np.clip(((clon + 180) / 0.5).astype(int), 0, n_lon - 1)
    center_is_ocean = grid.is_ocean.reshape(360, n_lon)[row, col]

    # true area of the circle on the globe (a spherical cap)
    true_area = 2 * np.pi * EARTH_RADIUS_KM**2 * (1 - np.cos(radius_km / EARTH_RADIUS_KM))
    norm = matplotlib.colors.LogNorm(1 / AREA_LIMIT, AREA_LIMIT)
    length_norm = matplotlib.colors.LogNorm(1 / LENGTH_LIMIT, LENGTH_LIMIT)

    fig, axes = plt.subplots(1, len(paths), figsize=(max(11 * len(paths), 17), 10), squeeze=False)
    for ax, path in zip(axes[0], paths):
        mesh, label, lat_limit = load_projection(path)
        ocean, land, coast = (
            smp.subset(np.abs(smp.lat) < lat_limit) for smp in (all_ocean, all_land, all_coast)
        )
        m = evaluate(mesh, ocean, coast)
        scale = m["nominal_scale"]
        ox, oy = mesh.project(ocean.lat, ocean.lon)
        lx, ly = mesh.project(land.lat, land.lon)
        # background dots grow where the map is stretched, so they still tile
        for smp, x, y, color in ((ocean, ox, oy, OCEAN_COLOR), (land, lx, ly, LAND_COLOR)):
            stretch = local_scales(mesh, smp)[0] / scale**2
            ax.scatter(x, y, c=color, s=1.5 * np.clip(stretch, 1, 20000), marker="s",
                       edgecolors="none", rasterized=True)

        # coastline, coloured by along-coast length scale relative to nominal
        _, along, _ = local_scales(mesh, coast)
        cx, cy = mesh.project(coast.lat, coast.lon)
        coast_dots = ax.scatter(cx, cy, c=along / scale, s=3, cmap="PRGn", norm=length_norm,
                                edgecolors="none", rasterized=True)

        polys, ratios, edge_colors, skipped = [], [], [], 0
        for la, lo, is_ocean in zip(clat, clon, center_is_ocean):
            if abs(la) + np.degrees(radius_km / EARTH_RADIUS_KM) >= lat_limit:
                skipped += 1
                continue
            px, py = mesh.project(*small_circle(la, lo, radius_km))
            edges = np.hypot(np.diff(px, append=px[0]), np.diff(py, append=py[0]))
            if edges.max() > 6 * np.median(edges):  # straddles a cut in the map
                skipped += 1
                continue
            polys.append(np.c_[px, py])
            ratios.append(polygon_area(px, py) / (true_area * scale**2))
            edge_colors.append("0.15" if is_ocean else "0.55")  # land circles get a faint edge
        circles = PolyCollection(
            polys, array=np.array(ratios), cmap="RdBu_r", norm=norm,
            edgecolors=edge_colors, linewidths=0.7,
        )
        ax.add_collection(circles)

        # reference: what an undistorted circle looks like at the map's nominal scale
        x0, y0 = ox.min() + 1500, min(oy.min(), ly.min()) + 600
        ax.add_patch(Circle((x0, y0), radius_km * scale, fc="none", ec="black", lw=1.5))
        ax.text(x0 + radius_km * scale + 300, y0, f"undistorted {radius_km:.0f} km circle",
                va="center", fontsize=12)
        ax.set_title(
            f"{label}\nocean area RMS {m['ocean_area_rms']:.3f}   "
            f"coast length RMS {m['coast_length_rms']:.3f}   "
            f"ocean shape RMS {m['ocean_shape_rms']:.3f}",
            fontsize=15,
        )
        ax.set_aspect("equal")
        ax.axis("off")
        # crop to the mapped points so enlarged background squares don't spill past the map edge
        ax.set_xlim(min(ox.min(), lx.min()), max(ox.max(), lx.max()))
        ax.set_ylim(min(oy.min(), ly.min()), max(oy.max(), ly.max()))
        print(f"{label}: drew {len(polys)} circles, skipped {skipped} that straddle a cut or the map edge")
    fig.subplots_adjust(bottom=0.14, wspace=0.02)
    bar = dict(orientation="horizontal", format="%g")
    cbar = fig.colorbar(circles, cax=fig.add_axes([0.2, 0.07, 0.27, 0.025]),
                        ticks=[0.5, 0.67, 0.8, 1, 1.25, 1.5, 2], **bar)
    cbar.ax.minorticks_off()
    cbar.set_label("CIRCLES: area drawn / ideal area\n(blue = too small, red = too large)\n"
                   "dark outline = ocean, faint outline = land", fontsize=13)
    cbar = fig.colorbar(coast_dots, cax=fig.add_axes([0.55, 0.07, 0.27, 0.025]),
                        ticks=[0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5], **bar)
    cbar.ax.minorticks_off()
    cbar.set_label("COASTLINE: length drawn / ideal length\n(purple = too short, green = too long)",
                   fontsize=13)
    fig.savefig(output, dpi=110, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
