"""Tune an existing Elastic mesh to score better on evaluation/metrics.py.

This does not rerun Justin Kunimune's elastik pipeline.  It starts from the
node positions already stored in an h5 mesh and nudges them to reduce

    w_area  * mean over ocean of (ln area_scale   - target)^2
  + w_coast * mean over coast of (ln length_scale - target)^2
  + w_shape * mean over ocean of shape distortion (0 when conformal),
              plus a tenth of that weight on land
  + w_land  * mean over land  of how far the local Jacobian moved from the
              starting mesh (so land keeps its current look unless the
              ocean/coast terms have a reason to move it)

The cuts, the section layout and the grid are untouched; nodes that the two
sections share along the uncut seams stay shared.  Any step that would fold
the map over itself is rejected.

Example (from the repo root):

    python evaluation/optimize.py projection/elastic-X.h5 \
        projection/elastic-X-tuned.h5 --w-shape 0.3
"""

from __future__ import annotations

import shutil
from pathlib import Path as FilePath

import h5py
import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from metrics import ElasticMesh, coast_samples, evaluate, global_grid

LENGTH_UNIT_KM = 1000.0  # optimizer works in units of 1000 km
LAND_SHAPE_FRACTION = 0.1  # land shape weight relative to ocean shape weight
TAIL_AREA = np.log(1.2)  # ocean area errors beyond +-20% get the tail penalty
TAIL_COAST = np.log(1.1)  # coast length errors beyond +-10% likewise


def tie_matrix(mesh: ElasticMesh, tol_km: float = 1e-3) -> sparse.csr_matrix:
    """Map free degrees of freedom -> mesh nodes (n_nodes x n_dof).

    Nodes that are the same physical point must move together:
      * the same grid node in two sections, where the sections currently agree
        (the uncut seams),
      * the -180 and +180 columns of a section, where they currently agree,
      * every node in a pole row.
    """
    x, y = mesh.node_xy()
    parent = np.arange(mesh.n_nodes)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        if np.isnan(x[i]) or np.isnan(x[j]):
            return
        if np.hypot(x[i] - x[j], y[i] - y[j]) < tol_km:
            parent[find(j)] = find(i)

    shapes = [s["x"].shape for s in mesh.sections]
    for h, (n_lat, n_lon) in enumerate(shapes):
        base = mesh.offsets[h]
        for i in range(n_lat):
            union(base + i * n_lon, base + i * n_lon + n_lon - 1)
        for i in (0, n_lat - 1):
            for j in range(1, n_lon):
                union(base + i * n_lon, base + i * n_lon + j)
        for h2 in range(h + 1, len(shapes)):
            if shapes[h2] == shapes[h]:
                for n in range(n_lat * n_lon):
                    union(base + n, mesh.offsets[h2] + n)
    roots = np.array([find(i) for i in range(mesh.n_nodes)])
    _, dof = np.unique(roots, return_inverse=True)
    return sparse.csr_matrix(
        (np.ones(mesh.n_nodes), (np.arange(mesh.n_nodes), dof)),
        shape=(mesh.n_nodes, dof.max() + 1),
    )


class Tuner:
    def __init__(self, mesh: ElasticMesh, grid_step_deg=0.5, coast_piece_km=10.0):
        self.mesh = mesh
        grid = global_grid(grid_step_deg)
        coast = coast_samples(coast_piece_km)
        self.ocean_ref, self.coast_ref = grid.subset(grid.is_ocean), coast

        x0, y0 = mesh.node_xy()
        self.valid = ~np.isnan(x0)
        T = tie_matrix(mesh)
        # average tied nodes to get starting DOF values (they agree to < 1 m)
        Tv = T.multiply(self.valid[:, None]).tocsr()
        counts = np.maximum(np.asarray(Tv.sum(axis=0)).ravel(), 1)
        to_dof = lambda v: (Tv.T @ np.nan_to_num(v)) / counts / LENGTH_UNIT_KM
        self.T = T
        self.n_dof = T.shape[1]
        self.z0 = np.concatenate([to_dof(x0), to_dof(y0)])

        # One stacked system: grid samples first, then coast samples.
        _, De_g, Dn_g = mesh.design_matrices(grid.lat, grid.lon)
        _, De_c, Dn_c = mesh.design_matrices(coast.lat, coast.lon)
        self.De = (sparse.vstack([De_g, De_c]) @ T).tocsr() * LENGTH_UNIT_KM
        self.Dn = (sparse.vstack([Dn_g, Dn_c]) @ T).tocsr() * LENGTH_UNIT_KM
        self.DeT, self.DnT = self.De.T.tocsr(), self.Dn.T.tocsr()

        n_g, n_c = len(grid), len(coast)
        zero_c = np.zeros(n_c)
        norm = lambda w: w / w.sum()
        self.w_ocean = np.concatenate([norm(grid.weight * grid.is_ocean), zero_c])
        self.w_land = np.concatenate([norm(grid.weight * ~grid.is_ocean), zero_c])
        self.w_coast = np.concatenate([np.zeros(n_g), norm(coast.weight)])
        self.te = np.concatenate([np.zeros(n_g), coast.east])
        self.tn = np.concatenate([np.ones(n_g), coast.north])  # dummy 1s on grid rows

        self.J0 = self._jacobian(self.z0)
        a, b, c, d = self.J0
        self.s0 = a * d - b * c
        if (self.s0 <= 0).any():
            raise ValueError("starting mesh is already folded somewhere")
        # Hold the map's overall scale where it is now.
        self.log_scale = 0.5 * float(np.sum(self.w_ocean * np.log(self.s0)))

    def _jacobian(self, z):
        x, y = z[: self.n_dof], z[self.n_dof :]
        return self.De @ x, self.Dn @ x, self.De @ y, self.Dn @ y

    def loss(self, z, w_area, w_coast, w_shape, w_land, w_tail=0.0,
             land_shape_fraction=LAND_SHAPE_FRACTION):
        a, b, c, d = self._jacobian(z)
        s = a * d - b * c
        if (s <= 0).any():  # folded: reject the step
            return np.inf, np.zeros_like(z)
        frob = a * a + b * b + c * c + d * d

        # ocean area
        r_area = np.log(s) - 2 * self.log_scale
        f_area = np.sum(self.w_ocean * r_area**2)
        ds = w_area * self.w_ocean * 2 * r_area / s  # dL/ds so far
        # tail: extra penalty on the part of the error beyond a threshold, so
        # the worst-drawn regions count for more than they do in a plain mean
        h_area = np.maximum(np.abs(r_area) - TAIL_AREA, 0) * np.sign(r_area)
        f_tail = np.sum(self.w_ocean * h_area**2)
        ds = ds + w_tail * self.w_ocean * 2 * h_area / s

        # ocean shape: frob / (2 s) - 1  (>= 0, zero when conformal)
        # Land gets the same term at a fraction of the weight: it grows without
        # bound as a cell approaches folding, which keeps the search away from
        # folds instead of riding along them.
        w_shape_all = self.w_ocean + land_shape_fraction * self.w_land
        f_shape = np.sum(w_shape_all * (frob / (2 * s) - 1))
        ws = w_shape * w_shape_all
        ds = ds - ws * frob / (2 * s * s)
        ga, gb, gc, gd = (ws * v / s for v in (a, b, c, d))

        # area enters through s = a d - b c
        ga, gb, gc, gd = ga + ds * d, gb - ds * c, gc - ds * b, gd + ds * a

        # coast length along the coast direction
        p = a * self.te + b * self.tn
        q = c * self.te + d * self.tn
        k2 = p * p + q * q
        r_coast = 0.5 * np.log(k2) - self.log_scale
        f_coast = np.sum(self.w_coast * r_coast**2)
        gk = w_coast * self.w_coast * 2 * r_coast / k2
        h_coast = np.maximum(np.abs(r_coast) - TAIL_COAST, 0) * np.sign(r_coast)
        f_tail += np.sum(self.w_coast * h_coast**2)
        gk = gk + w_tail * self.w_coast * 2 * h_coast / k2
        ga, gb = ga + gk * p * self.te, gb + gk * p * self.tn
        gc, gd = gc + gk * q * self.te, gd + gk * q * self.tn

        # land: stay near the starting Jacobian
        a0, b0, c0, d0 = self.J0
        wl = self.w_land / self.s0
        f_land = np.sum(wl * ((a - a0) ** 2 + (b - b0) ** 2 + (c - c0) ** 2 + (d - d0) ** 2))
        wl2 = 2 * w_land * wl
        ga, gb = ga + wl2 * (a - a0), gb + wl2 * (b - b0)
        gc, gd = gc + wl2 * (c - c0), gd + wl2 * (d - d0)

        total = (w_area * f_area + w_coast * f_coast + w_shape * f_shape + w_land * f_land
                 + w_tail * f_tail)
        grad = np.concatenate(
            [self.DeT @ ga + self.DnT @ gb, self.DeT @ gc + self.DnT @ gd]
        )
        return total, grad

    def run(self, w_area=1.0, w_coast=1.0, w_shape=0.3, w_land=0.05, max_iter=3000,
            memory=30, tol=1e-7, verbose=False, w_tail=0.0,
            land_shape_fraction=LAND_SHAPE_FRACTION):
        """L-BFGS with a backtracking line search.

        Hand-rolled rather than scipy's because a trial step that folds the
        map returns an infinite loss, which scipy's line search gives up on;
        here it simply halves the step and tries again.
        Returns (z, iterations, final_loss).
        """
        args = (w_area, w_coast, w_shape, w_land, w_tail, land_shape_fraction)
        z = self.z0.copy()
        f, g = self.loss(z, *args)
        history = []  # (step, gradient change) pairs
        stalled = 0
        step = 1.0 / max(np.linalg.norm(g), 1e-30) * 1e-3
        for it in range(max_iter):
            # two-loop recursion for the search direction
            q, alphas = g.copy(), []
            for s_k, y_k in reversed(history):
                alpha = (s_k @ q) / (y_k @ s_k)
                alphas.append(alpha)
                q -= alpha * y_k
            if history:
                s_k, y_k = history[-1]
                q *= (s_k @ y_k) / (y_k @ y_k)
                step = 1.0
            for (s_k, y_k), alpha in zip(history, reversed(alphas)):
                q += (alpha - (y_k @ q) / (y_k @ s_k)) * s_k
            direction = -q
            slope = g @ direction
            if slope >= 0:  # not a descent direction: restart from steepest descent
                history, direction, slope = [], -g, -(g @ g)
                step = 1.0 / np.linalg.norm(g) * 1e-3
            while True:
                f_new, g_new = self.loss(z + step * direction, *args)
                if f_new <= f + 1e-4 * step * slope:
                    break
                step *= 0.5
                if step < 1e-20:
                    return z, it, f
            s_k, y_k = step * direction, g_new - g
            if y_k @ s_k > 1e-12 * (y_k @ y_k):
                history = (history + [(s_k, y_k)])[-memory:]
            stalled = stalled + 1 if f - f_new <= tol * abs(f) else 0
            z, f, g = z + s_k, f_new, g_new
            if verbose and it % 100 == 0:
                print(f"  iter {it:5d}  loss {f:.6f}", flush=True)
            if stalled >= 20:  # twenty negligible steps in a row
                break
        return z, it + 1, f

    def apply(self, z) -> ElasticMesh:
        """Write DOF values back into the mesh (in km). Untouched nodes keep
        their exact original values."""
        x0, y0 = self.mesh.node_xy()
        x = self.T @ z[: self.n_dof] * LENGTH_UNIT_KM
        y = self.T @ z[self.n_dof :] * LENGTH_UNIT_KM
        touched = np.asarray((abs(self.De) + abs(self.Dn)).sum(axis=0)).ravel() > 0
        moved = (self.T @ touched.astype(float) > 0) & self.valid
        self.mesh.set_node_xy(np.where(moved, x, x0), np.where(moved, y, y0))
        return self.mesh

    def metrics(self) -> dict:
        return evaluate(self.mesh, self.ocean_ref, self.coast_ref)


def save_mesh(mesh: ElasticMesh, source_path, output_path, name=None, description=None):
    """Copy the source h5 and overwrite node positions and derived metadata."""
    shutil.copy(source_path, output_path)
    with h5py.File(output_path, "r+") as f:
        outline = []
        for h, s in enumerate(mesh.sections):
            pts = f[f"section {h}/projected points"][:, :]
            pts["x"], pts["y"] = s["x"], s["y"]
            f[f"section {h}/projected points"][:, :] = pts
            interp = lambda v: RegularGridInterpolator((s["lat"], s["lon"]), v)(s["border"])
            outline.append((interp(s["x"]), interp(s["y"])))
        ox = np.concatenate([o[0] for o in outline])
        oy = np.concatenate([o[1] for o in outline])
        boundary = f["projected boundary"][:]
        boundary["x"], boundary["y"] = ox, oy
        f["projected boundary"][:] = boundary
        box = f["bounding box"][:]
        box["x"] = [np.nanmin(ox), np.nanmax(ox)]
        box["y"] = [np.nanmin(oy), np.nanmax(oy)]
        f["bounding box"][:] = box

        # Coarse inverse lookup: nearest projected point of a dense lat/lon grid.
        lat, lon = np.meshgrid(np.arange(-89.75, 90, 0.5), np.arange(-179.75, 180, 0.5), indexing="ij")
        px, py = mesh.project(lat.ravel(), lon.ravel())
        n = f["inverse/x"].shape[0], f["inverse/y"].shape[0]
        ix = np.linspace(box["x"][0], box["x"][1], n[0])
        iy = np.linspace(box["y"][0], box["y"][1], n[1])
        gx, gy = np.meshgrid(ix, iy, indexing="ij")
        dist, idx = cKDTree(np.c_[px, py]).query(np.c_[gx.ravel(), gy.ravel()])
        inv = f["inverse/inverse-projected points"][:, :]
        off_map = (dist > 150).reshape(gx.shape)  # km
        inv["latitude"] = np.where(off_map, np.nan, lat.ravel()[idx].reshape(gx.shape))
        inv["longitude"] = np.where(off_map, np.nan, lon.ravel()[idx].reshape(gx.shape))
        f["inverse/inverse-projected points"][:, :] = inv
        f["inverse/x"][:], f["inverse/y"][:] = ix, iy
        if name:
            f.attrs["name"] = name
        if description:
            f.attrs["description"] = description


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--w-area", type=float, default=1.0)
    parser.add_argument("--w-coast", type=float, default=1.0)
    parser.add_argument("--w-shape", type=float, default=0.3)
    parser.add_argument("--w-land", type=float, default=0.05)
    parser.add_argument("--w-tail", type=float, default=0.0,
                        help="extra weight on errors beyond the tail thresholds")
    parser.add_argument("--land-shape-fraction", type=float, default=LAND_SHAPE_FRACTION)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    tuner = Tuner(ElasticMesh(args.source))
    before = tuner.metrics()
    z, iterations, final_loss = tuner.run(
        args.w_area, args.w_coast, args.w_shape, args.w_land, args.max_iter, verbose=True,
        w_tail=args.w_tail, land_shape_fraction=args.land_shape_fraction,
    )
    print(f"optimizer stopped after {iterations} iterations, loss {final_loss:.6f}")
    tuner.apply(z)
    after = tuner.metrics()
    print(f"{'':<34}{'before':>10}{'after':>10}")
    for key in before:
        print(f"{key:<34}{before[key]:>10.4f}{after[key]:>10.4f}")
    save_mesh(
        tuner.mesh,
        args.source,
        args.output,
        name=args.name or FilePath(args.output).stem,
        description=(
            f"{FilePath(args.source).name} tuned by evaluation/optimize.py with "
            f"w_area={args.w_area}, w_coast={args.w_coast}, "
            f"w_shape={args.w_shape}, w_land={args.w_land}, w_tail={args.w_tail}, "
            f"land_shape_fraction={args.land_shape_fraction}"
        ),
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
