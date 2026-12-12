"""Histograms of how distorted a projection is, cell by cell.

Left: the ocean on a 0.25 degree grid; for each cell, the area it is drawn at
divided by its ideal area. Bars show the share of true ocean area.
Right: the coastline in pieces of at most 10 km; for each piece, the length it
is drawn at divided by its ideal length. Bars show the share of true coast length.

"Ideal" uses the map scale that makes ocean area correct on average, the same
convention as metrics.py and tissot_plot.py, and the bar colours match the maps.

    python evaluation/histogram_plot.py out.png projection/elastic-X.h5
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

from metrics import evaluate, load_reference, local_scales
from tissot_plot import AREA_LIMIT, LENGTH_LIMIT, load_projection


def weighted_quantile(v, w, q):
    order = np.argsort(v)
    cum = np.cumsum(w[order]) / w.sum()
    return np.interp(q, cum, v[order])


def panel(ax, ratio, weight, x_range, color_limit, cmap, xlabel, ylabel, ticks):
    edges = np.geomspace(*x_range, 62)  # odd bin count, so one bin is centred on 1
    share, _ = np.histogram(np.clip(ratio, edges[0], edges[-1]), bins=edges, weights=weight)
    share = 100 * share / weight.sum()
    centers = np.sqrt(edges[:-1] * edges[1:])
    norm = matplotlib.colors.LogNorm(1 / color_limit, color_limit)
    ax.bar(edges[:-1], share, width=np.diff(edges), align="edge",
           color=plt.get_cmap(cmap)(norm(centers)), edgecolor="0.35", linewidth=0.5)
    ax.axvline(1, color="black", lw=1.2)
    ax.axvspan(1 / 1.1, 1.1, color="0.5", alpha=0.12, lw=0)
    lo, mid, hi = weighted_quantile(ratio, weight, [0.05, 0.5, 0.95])
    within = 100 * weight[np.abs(np.log(ratio)) < np.log(1.1)].sum() / weight.sum()
    ax.text(
        0.02, 0.98,
        f"within \N{PLUS-MINUS SIGN}10% of ideal (grey band): {within:.0f}%\n"
        f"median {mid:.2f}\n5th to 95th percentile: {lo:.2f} to {hi:.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=11,
    )
    ax.set_ylim(0, share.max() * 1.25)
    ax.set_xscale("log")
    ax.set_xlim(*x_range)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)


def main(output, paths):
    ocean_all, coast_all = load_reference(0.25, 10.0)
    fig, axes = plt.subplots(len(paths), 2, figsize=(14, 5.1 * len(paths)), squeeze=False)
    for row, path in zip(axes, paths):
        proj, label, lat_limit = load_projection(path)
        ocean = ocean_all.subset(np.abs(ocean_all.lat) < lat_limit)
        coast = coast_all.subset(np.abs(coast_all.lat) < lat_limit)
        m = evaluate(proj, ocean, coast)
        scale = m["nominal_scale"]
        area_ratio = local_scales(proj, ocean)[0] / scale**2
        length_ratio = local_scales(proj, coast)[1] / scale
        panel(row[0], area_ratio, ocean.weight, (0.4, 2.5), AREA_LIMIT, "RdBu_r",
              "ocean cell: area drawn / ideal area", "share of ocean area (%)",
              [0.4, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 2.5])
        row[0].set_title(f"{label}\nocean area, {len(ocean):,} cells (RMS {m['ocean_area_rms']:.3f})",
                         fontsize=13, loc="left")
        panel(row[1], length_ratio, coast.weight, (0.6, 1.7), LENGTH_LIMIT, "PRGn",
              "coast piece: length drawn / ideal length", "share of coastline length (%)",
              [0.6, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.7])
        row[1].set_title(f"{label}\ncoastline length, {len(coast):,} pieces (RMS {m['coast_length_rms']:.3f})",
                         fontsize=13, loc="left")
        for name, r, w, rng in (("area", area_ratio, ocean.weight, (0.4, 2.5)),
                                ("coast", length_ratio, coast.weight, (0.6, 1.7))):
            out = 100 * w[(r < rng[0]) | (r > rng[1])].sum() / w.sum()
            lo, mid, hi = weighted_quantile(r, w, [0.05, 0.5, 0.95])
            within = 100 * w[np.abs(np.log(r)) < np.log(1.1)].sum() / w.sum()
            print(f"{label} {name}: min {r.min():.2f} max {r.max():.2f} p5 {lo:.2f} median {mid:.2f} "
                  f"p95 {hi:.2f} within10% {within:.0f}% beyond axis {out:.2f}% "
                  f"below1 {100 * w[r < 1].sum() / w.sum():.0f}%")
    fig.tight_layout()
    fig.savefig(output, dpi=120, facecolor="white")
    print(f"wrote {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
