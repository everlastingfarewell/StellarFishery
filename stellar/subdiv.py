"""Pure-NumPy Loop Subdivision Surface engine with dihedral crease preservation.

Built from scratch ("造轮子") for StellarFishery's Computer Graphics coursework:
- Welds coincident vertices on closed primitive meshes while preserving sharp
  creases above `crease_angle_deg`.
- Applies exact Loop (1987) subdivision masks for smooth interior, crease,
  boundary, and corner vertices.
- Supports live subdivision level comparison (0 / 1 / 2) for hero meshes
  (fish, coastal rocks, tree trunks, gun stocks, user primitives).
"""
from collections import defaultdict
import math

import numpy as np

from .scene import Mesh


def compute_smooth_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex normals for a triangle mesh."""
    pos = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    v0 = pos[tri[:, 0]]
    v1 = pos[tri[:, 1]]
    v2 = pos[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(pos, dtype=np.float32)
    np.add.at(nrm, tri[:, 0], fn)
    np.add.at(nrm, tri[:, 1], fn)
    np.add.at(nrm, tri[:, 2], fn)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    fallback = np.zeros_like(nrm)
    fallback[:, 1] = 1.0
    return np.where(lens > 1e-7, nrm / np.maximum(lens, 1e-7), fallback).astype(np.float32)


def _weld_vertices(positions: np.ndarray, uvs: np.ndarray, faces: np.ndarray, tol: float = 1e-4):
    """Merge coincident vertex positions so split-normal primitives become manifold."""
    pos = np.asarray(positions, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    quant = np.round(pos / tol).astype(np.int64)
    _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    # Reorder deterministically by original vertex order
    order = np.argsort(first_idx)
    remap = np.empty(len(order), dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    new_pos = pos[first_idx[order]].astype(np.float32)
    new_uv = uv[first_idx[order]].astype(np.float32)
    new_faces = remap[inv[tri]].astype(np.int32)
    # Drop degenerate triangles created by welding
    keep = (new_faces[:, 0] != new_faces[:, 1]) & (new_faces[:, 1] != new_faces[:, 2]) & (new_faces[:, 2] != new_faces[:, 0])
    return new_pos, new_uv, new_faces[keep]


def _loop_beta(n: int) -> float:
    """Exact Loop (1987) vertex smoothing weight for valence n."""
    if n <= 0:
        return 0.0
    if n == 3:
        return 3.0 / 16.0
    c = 0.375 + 0.25 * math.cos(2.0 * math.pi / n)
    return (0.625 - c * c) / n


def _loop_step(pos: np.ndarray, uv: np.ndarray, faces: np.ndarray, cos_crease: float):
    """Execute one iteration of Loop subdivision with automatic crease detection."""
    n_verts = len(pos)
    v0 = pos[faces[:, 0]]
    v1 = pos[faces[:, 1]]
    v2 = pos[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_len, 1e-8)

    # Edge -> list of (opposite_vertex, face_index)
    edge_adj = defaultdict(list)
    vert_neighbors = [set() for _ in range(n_verts)]
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_adj[key].append((opp, fi))
            vert_neighbors[u].add(v)
            vert_neighbors[v].add(u)

    # Classify edges as smooth interior vs boundary/crease, and build odd vertices
    crease_neighbors = [set() for _ in range(n_verts)]
    edge_odd_idx = {}
    odd_pos = []
    odd_uv = []

    for (u, v), adj in edge_adj.items():
        is_crease = False
        if len(adj) != 2:
            is_crease = True
        else:
            f0, f1 = adj[0][1], adj[1][1]
            if float(np.dot(fn[f0], fn[f1])) < cos_crease:
                is_crease = True

        if is_crease:
            p_odd = 0.5 * (pos[u] + pos[v])
            crease_neighbors[u].add(v)
            crease_neighbors[v].add(u)
        else:
            opp0, opp1 = adj[0][0], adj[1][0]
            p_odd = 0.375 * (pos[u] + pos[v]) + 0.125 * (pos[opp0] + pos[opp1])

        uv_odd = 0.5 * (uv[u] + uv[v])
        edge_odd_idx[(u, v)] = n_verts + len(odd_pos)
        odd_pos.append(p_odd)
        odd_uv.append(uv_odd)

    # Reposition even vertices using exact Loop interior / crease / corner masks
    even_pos = pos.copy()
    for i in range(n_verts):
        cn = crease_neighbors[i]
        if len(cn) >= 3:
            # Corner vertex: pinned to preserve sharp mechanical corners
            even_pos[i] = pos[i]
        elif len(cn) == 2:
            c0, c1 = tuple(cn)
            even_pos[i] = 0.75 * pos[i] + 0.125 * (pos[c0] + pos[c1])
        else:
            nb = vert_neighbors[i]
            deg = len(nb)
            if deg > 0:
                beta = _loop_beta(deg)
                nb_sum = pos[list(nb)].sum(axis=0)
                even_pos[i] = (1.0 - deg * beta) * pos[i] + beta * nb_sum

    if odd_pos:
        new_pos = np.vstack((even_pos, np.asarray(odd_pos, dtype=np.float32))).astype(np.float32)
        new_uv = np.vstack((uv, np.asarray(odd_uv, dtype=np.float32))).astype(np.float32)
    else:
        new_pos = even_pos.astype(np.float32)
        new_uv = uv.astype(np.float32)

    # Split each triangle (a, b, c) into 4 child triangles preserving CCW winding
    new_faces = np.empty((len(faces) * 4, 3), dtype=np.int32)
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        ab = edge_odd_idx[(a, b) if a < b else (b, a)]
        bc = edge_odd_idx[(b, c) if b < c else (c, b)]
        ca = edge_odd_idx[(c, a) if c < a else (a, c)]
        base = fi * 4
        new_faces[base + 0] = (a, ab, ca)
        new_faces[base + 1] = (ab, b, bc)
        new_faces[base + 2] = (ca, bc, c)
        new_faces[base + 3] = (ab, bc, ca)

    return new_pos, new_uv, new_faces


def loop_subdivide(mesh: Mesh, levels: int = 1, crease_angle_deg: float = 65.0) -> Mesh:
    """Apply `levels` iterations of Loop Subdivision to a Mesh.

    Parameters
    ----------
    mesh : Mesh
        Input triangle mesh (may have split vertices from primitive builders).
    levels : int
        Number of subdivision iterations (0 returns the mesh unchanged).
    crease_angle_deg : float
        Dihedral angle threshold in degrees above which edges act as sharp
        creases (pass 180.0 for fully smooth organic rounding everywhere).
    """
    if levels <= 0 or len(mesh.faces) == 0:
        return mesh
    pos, uv, faces = _weld_vertices(mesh.positions, mesh.uvs, mesh.faces)
    cos_crease = math.cos(math.radians(min(max(crease_angle_deg, 0.0), 180.0)))
    for _ in range(int(levels)):
        pos, uv, faces = _loop_step(pos, uv, faces, cos_crease)
    nrm = compute_smooth_normals(pos, faces)
    return Mesh(pos, nrm, uv, faces)
