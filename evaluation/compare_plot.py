"""Draw distortion maps for one or more Elastic meshes, side by side.

Top row: ocean area error (ln of area scale relative to the ocean mean).
Bottom row: coastline length error (ln of along-coast length scale relative
to the same nominal map scale).  Land is grey.

    python evaluation/compare_plot.py out.png projection/elastic-X.h5 projection/elastic-X-tuned.h5
"""

import sys
from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import ElasticMesh, coast_samples, evaluate, global_grid, local_scales


def main(output, paths, limit=0.5):
    grid = global_grid(0.5)
    ocean, land = grid.subset(grid.is_ocean), grid.subset(~grid.is_ocean)
    coast = coast_samples(10.0)
    fig, axes = plt.subplots(2, len(paths), figsize=(9 * len(paths), 12.5), squeeze=False)
    for col, path in enumerate(paths):
        mesh = ElasticMesh(path)
        m = evaluate(mesh, ocean, coast)
        log_s0 = 2 * np.log(m["nominal_scale"])
        area, _, _ = local_scales(mesh, ocean)
        _, along, _ = local_scales(mesh, coast)
        ox, oy = mesh.project(ocean.lat, ocean.lon)
        lx, ly = mesh.project(land.lat, land.lon)
        cx, cy = mesh.project(coast.lat, coast.lon)
        kw = dict(cmap="RdBu_r", vmin=-limit, vmax=limit, edgecolors="none", rasterized=True)
        top, bottom = axes[0, col], axes[1, col]
        for ax in (top, bottom):
            ax.scatter(lx, ly, c="0.75", s=1.2, edgecolors="none", rasterized=True)
            ax.set_aspect("equal")
            ax.axis("off")
        sc = top.scatter(ox, oy, c=np.log(area) - log_s0, s=1.2, **kw)
        top.set_title(
            f"{FilePath(path).stem}: ocean area error, RMS {m['ocean_area_rms']:.3f}",
            fontsize=15,
        )
        bottom.scatter(ox, oy, c="0.93", s=1.2, edgecolors="none", rasterized=True)
        bottom.scatter(cx, cy, c=np.log(along) - log_s0 / 2, s=2.5, **kw)
        bottom.set_title(
            f"{FilePath(path).stem}: coast length error, RMS {m['coast_length_rms']:.3f}",
            fontsize=15,
        )
    cbar = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02)
    cbar.set_label("ln(scale / nominal)   blue = shown too small, red = shown too large", fontsize=13)
    fig.savefig(output, dpi=110, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
