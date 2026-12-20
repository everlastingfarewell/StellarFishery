"""Rational B-Spline (NURBS) surface modelling for StellarFishery.

Implements exact Cox-de Boor basis evaluation with rational control-point
weights, presets (sail, shell, boat hull, coral dome), interactive control
point editing, and triangle mesh tessellation with outward CCW normals.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .scene import Mesh


def _clamped_knots(count, degree):
    """Open uniform (clamped) knot vector for `count` control points."""
    m = count + degree + 1
    knots = np.zeros(m, dtype=np.float32)
    knots[count:] = 1.0
    interior = count - degree - 1
    if interior > 0:
        for i in range(1, interior + 1):
            knots[degree + i] = i / (interior + 1)
    return knots


def _basis_matrix(params, count, degree, knots):
    """Evaluate all B-spline basis functions N_{i,p}(t) via Cox-de Boor."""
    t = np.asarray(params, dtype=np.float32)
    n_t = len(t)
    # Order 0
    N = np.zeros((n_t, count + degree), dtype=np.float32)
    for i in range(count + degree):
        lo, hi = float(knots[i]), float(knots[i + 1])
        if i == count - 1:
            mask = (t >= lo) & (t <= hi)
        else:
            mask = (t >= lo) & (t < hi)
        N[:, i] = mask.astype(np.float32)
    # Elevate degree 1..degree
    for p in range(1, degree + 1):
        M = np.zeros((n_t, count + degree - p), dtype=np.float32)
        for i in range(count + degree - p):
            d1 = float(knots[i + p] - knots[i])
            d2 = float(knots[i + p + 1] - knots[i + 1])
            if d1 > 1e-8:
                M[:, i] += ((t - knots[i]) / d1) * N[:, i]
            if d2 > 1e-8:
                M[:, i] += ((knots[i + p + 1] - t) / d2) * N[:, i + 1]
        N = M
    return N[:, :count]


def preset_control_grid(kind="sail"):
    """Return (control_points (4,4,3), weights (4,4)) for a named NURBS preset."""
    u = np.linspace(-0.9, 0.9, 4, dtype=np.float32)
    v = np.linspace(-0.9, 0.9, 4, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    weights = np.ones((4, 4), dtype=np.float32)

    if kind == "shell":
        # Scalloped seashell arch
        yy = 0.55 * np.cos(uu * 1.15) * np.cos(vv * 0.9) + 0.18 * np.sin(uu * 3.5)
        yy += 0.35
        weights[1:3, 1:3] = 1.6
    elif kind == "hull":
        # Curved fishing boat hull
        yy = 0.55 * (uu * uu) + 0.25 * (vv * vv) - 0.15
        uu = uu * (1.0 - 0.28 * vv * vv)
        weights[1:3, 1:3] = 1.35
    elif kind == "reef":
        # Organic coral dome
        r2 = uu * uu + vv * vv
        yy = 0.95 * np.exp(-1.1 * r2) + 0.15 * np.sin(uu * 3.0) * np.cos(vv * 3.0)
        weights[1:3, 1:3] = 2.0
    else:
        # "sail": billowing wind-caught sail / wave canopy
        yy = 0.45 * np.sin(uu * 1.7) + 0.50 * np.cos(vv * 1.4) + 0.35
        weights[1:3, 1:3] = 1.5

    pts = np.stack((uu, yy, vv), axis=-1).astype(np.float32)
    return pts, weights


NURBS_PRESETS = [
    ("风帆曲面", "sail"),
    ("贝壳曲面", "shell"),
    ("船壳曲面", "hull"),
    ("礁穹曲面", "reef"),
]


@dataclass
class NurbsSurface:
    """Editable rational B-Spline surface patch."""
    control_points: np.ndarray     # (nu, nv, 3) float32
    weights: np.ndarray            # (nu, nv) float32
    degree_u: int = 3
    degree_v: int = 3
    preset: str = "sail"
    selected_cp: tuple = (1, 1)

    @classmethod
    def from_preset(cls, preset="sail"):
        pts, weights = preset_control_grid(preset)
        return cls(control_points=pts, weights=weights, preset=preset, selected_cp=(1, 1))

    def cycle_cp(self, delta=1):
        nu, nv = self.control_points.shape[:2]
        flat = (self.selected_cp[0] * nv + self.selected_cp[1] + delta) % (nu * nv)
        self.selected_cp = (flat // nv, flat % nv)
        return self.selected_cp

    def adjust_cp_height(self, delta):
        i, j = self.selected_cp
        self.control_points[i, j, 1] = float(
            np.clip(self.control_points[i, j, 1] + delta, -2.0, 3.0)
        )

    def adjust_cp_weight(self, delta):
        i, j = self.selected_cp
        self.weights[i, j] = float(np.clip(self.weights[i, j] + delta, 0.2, 5.0))

    def evaluate_grid(self, steps_u=14, steps_v=14):
        """Evaluate rational surface S(u, v) = sum(N_i M_j w_ij P_ij) / sum(N_i M_j w_ij)."""
        nu, nv = self.control_points.shape[:2]
        du = min(self.degree_u, nu - 1)
        dv = min(self.degree_v, nv - 1)
        ku = _clamped_knots(nu, du)
        kv = _clamped_knots(nv, dv)
        u_vals = np.linspace(0.0, 1.0, steps_u + 1, dtype=np.float32)
        v_vals = np.linspace(0.0, 1.0, steps_v + 1, dtype=np.float32)
        Bu = _basis_matrix(u_vals, nu, du, ku)   # (Su, nu)
        Bv = _basis_matrix(v_vals, nv, dv, kv)   # (Sv, nv)

        wp = self.control_points * self.weights[..., None]   # (nu, nv, 3)
        # Contract along control grid axes
        num = np.einsum("ai,bj,ijk->abk", Bu, Bv, wp)
        den = np.einsum("ai,bj,ij->ab", Bu, Bv, self.weights)
        pts = num / np.maximum(den[..., None], 1e-6)
        return pts.astype(np.float32), u_vals, v_vals

    def tessellate(self, steps_u=14, steps_v=14, thickness=0.06):
        """Convert NURBS patch into a solid closed double-sided shell Mesh."""
        grid, u_vals, v_vals = self.evaluate_grid(steps_u, steps_v)
        su, sv = grid.shape[:2]

        # Finite-difference surface tangents -> smooth surface normals
        du_vec = np.empty_like(grid)
        du_vec[1:-1] = grid[2:] - grid[:-2]
        du_vec[0] = grid[1] - grid[0]
        du_vec[-1] = grid[-1] - grid[-2]

        dv_vec = np.empty_like(grid)
        dv_vec[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
        dv_vec[:, 0] = grid[:, 1] - grid[:, 0]
        dv_vec[:, -1] = grid[:, -1] - grid[:, -2]

        nrm = np.cross(dv_vec, du_vec)
        nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nrm_len > 1e-6, nrm / np.maximum(nrm_len, 1e-6),
                       np.array([0.0, 1.0, 0.0], np.float32))
        # Ensure upper shell normals generally face +Y
        if float(nrm[..., 1].mean()) < 0:
            nrm = -nrm

        uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
        uv_grid = np.stack((uu, vv), axis=-1).astype(np.float32)

        top_pos = grid.reshape(-1, 3)
        top_nrm = nrm.reshape(-1, 3)
        top_uv = uv_grid.reshape(-1, 2)

        # Back face offset slightly along -normal so the surface is visible from both sides
        # even with backface culling enabled!
        bot_pos = (grid - nrm * thickness).reshape(-1, 3)
        bot_nrm = (-nrm).reshape(-1, 3)
        bot_uv = top_uv.copy()

        positions = np.concatenate((top_pos, bot_pos), axis=0).astype(np.float32)
        normals = np.concatenate((top_nrm, bot_nrm), axis=0).astype(np.float32)
        uvs = np.concatenate((top_uv, bot_uv), axis=0).astype(np.float32)

        n_top = su * sv
        faces = []
        for i in range(su - 1):
            for j in range(sv - 1):
                a = i * sv + j
                b = a + 1
                c = (i + 1) * sv + j
                d = c + 1
                # Top surface
                faces.append((a, b, c))
                faces.append((b, d, c))
                # Bottom surface (reversed winding)
                ba, bb, bc, bd = a + n_top, b + n_top, c + n_top, d + n_top
                faces.append((ba, bc, bb))
                faces.append((bb, bc, bd))

        fac = np.asarray(faces, np.int32)
        # Guarantee every triangle aligns with its normals
        v0 = positions[fac[:, 0]]
        v1 = positions[fac[:, 1]]
        v2 = positions[fac[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        avg_n = normals[fac].mean(axis=1)
        flip = (fn * avg_n).sum(axis=1) < 0
        if flip.any():
            fac[flip, 1], fac[flip, 2] = fac[flip, 2].copy(), fac[flip, 1].copy()

        return Mesh(positions, normals, uvs, fac)


def nurbs_mesh(preset="sail", steps=14):
    """Convenience constructor returning (Mesh, NurbsSurface)."""
    surf = NurbsSurface.from_preset(preset)
    return surf.tessellate(steps, steps), surf
