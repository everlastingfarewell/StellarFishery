"""Shared anatomy primitives for desktop coastal species. +Y up, snout at +Z."""

from enum import IntEnum
from functools import lru_cache
import math

import numpy as np

from .assets_hq import _sample_polyline, _swept_tube
from .game import merge_meshes
from .scene import Mesh, Transform, sphere
from .subdiv import compute_smooth_normals


class Surface(IntEnum):
    # Each island occupies [2 * index, 2 * index + 1] in U. See eval_habitat.
    PLAIN = 0
    EYE = 1
    FIN = 2
    SILVER = 3
    MUD = 4
    SAND = 5
    MANTLE = 6
    SHELL = 7
    NACRE = 8
    STAR = 9
    BLADE = 10
    SPINE = 11
    DARK = 12
    TENTACLE = 13
    PLATE = 14


INK = (.075, .052, .085)
IVORY = (.97, .86, .64)
GOLD = (.88, .65, .30)
AQUA = (.35, .92, 1.0)


@lru_cache(maxsize=32)
def _ball(rings, segments):
    return sphere(1, rings, segments)


@lru_cache(maxsize=128)
def _grid_faces(rows, cols, wrap):
    a = np.arange((rows - 1) * cols, dtype=np.int32).reshape(rows - 1, cols)
    b = np.roll(a, -1, axis=1)
    if not wrap:
        a, b = a[:, :-1], b[:, :-1]
    return np.stack((a, b, b + cols, a, b + cols, a + cols), axis=-1).reshape(-1, 3)


def grid(points, wrap=False, cap=False, flip=False, uv=None):
    """Connect successive rings or strips. Optional end fans close longitudinal lofts."""
    points = np.asarray(points, np.float32)
    rows, cols, _ = points.shape
    pos = points.reshape(-1, 3)
    tri = _grid_faces(rows, cols, wrap)
    if uv is None:
        u, v = np.meshgrid(np.linspace(0, 1, cols, endpoint=not wrap), np.linspace(0, 1, rows))
        uv = np.stack((u, v), axis=-1)
    uv = np.asarray(uv, np.float32).reshape(-1, 2)
    if cap:
        i = np.arange(cols, dtype=np.int32)
        j = (i + 1) % cols
        last = len(pos) - cols
        tri = np.vstack((tri, np.column_stack((j, i, i * 0 + len(pos))),
                         np.column_stack((last + i, last + j, i * 0 + len(pos) + 1))))
        pos = np.vstack((pos, points[[0, -1]].mean(axis=1)))
        uv = np.vstack((uv, uv.reshape(rows, cols, 2)[[0, -1]].mean(axis=1)))
    if flip:
        tri = tri[:, ::-1].copy()
    return Mesh(pos, compute_smooth_normals(pos, tri), uv, tri)


def place(mesh, pos, rot=(0, 0, 0), scale=(1, 1, 1)):
    matrix = Transform(pos, rot, scale).matrix()
    p = mesh.positions @ matrix[:3, :3].T + matrix[:3, 3]
    n = (mesh.normals / np.asarray(scale, np.float32)**2) @ matrix[:3, :3].T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    return Mesh(p, n, mesh.uvs, mesh.faces)


class Specimen:
    """Accumulate colored parts once per LOD, retaining local UVs when world-batched."""

    def __init__(self, detail):
        self.level = detail
        self.radial = (8, 16, 24)[detail]
        self.parts = {}

    def add(self, mesh, color, surface=Surface.PLAIN, glow=0.0):
        uv = np.clip(mesh.uvs, 0, 1)
        uv[:, 0] += 2 * surface
        part = Mesh(mesh.positions, mesh.normals, uv, mesh.faces)
        self.parts.setdefault((color, glow), []).append(part)

    def finish(self):
        return tuple((merge_meshes(parts), color, glow) for (color, glow), parts in self.parts.items())

    def oval(self, pos, size, color, surface=Surface.PLAIN, rot=(0, 0, 0), *, small=False, glow=0.0):
        seg = (4, 6, 8)[self.level] if small else self.radial
        mesh = _ball(max(3, seg // 2), seg)
        self.add(place(mesh, pos, rot, size), color, surface, glow)

    def eye(self, pos, radius, direction, color=GOLD):
        seg = (6, 12, 18)[self.level]
        ball = _ball(seg // 2 + 1, seg)
        axis = np.asarray(direction, np.float32)
        dot = ball.normals @ (axis / np.linalg.norm(axis))
        # Use cosine so interpolating across the pole gives a round pupil.
        uv = np.column_stack((.5 + .5 * dot, ball.normals[:, 1] * .5 + .5))
        self.add(Mesh(ball.positions * radius + np.asarray(pos, np.float32),
                      ball.normals, uv, ball.faces), color, Surface.EYE)

    def tube(self, path, radii, color, surface=Surface.PLAIN, *, smooth=False, fine=False):
        seg = ((3, 5, 7) if fine else (5, 8, 12))[self.level]
        if smooth and self.level:
            curve = _sample_polyline(np.column_stack((path, radii)), (len(path) - 1) * (self.level + 1) + 1)
            path, radii = curve[:, :3], np.maximum(.0007, curve[:, 3])
        m = _swept_tube(path, radii, seg, uv_v_scale=1)
        self.add(m, color, surface)

    def loft(self, stations, color, surface, *, top_uv=False, rot=(0, 0, 0), pos=(0, 0, 0)):
        """Cross-sections (z, top, underside, half-width) from head to tail."""
        n = (len(stations) - 1) * (1, 3, 5)[self.level] + 1
        z, top, bottom, width = _sample_polyline(stations, n).T[:, :, None]
        a = np.linspace(0, math.tau, self.radial, endpoint=False)
        x = np.maximum(width, .001) * np.sin(a)
        y = (top + bottom) * .5 + np.maximum((top - bottom) * .5, .001) * np.cos(a)
        points = np.stack((x, y, np.broadcast_to(z, x.shape)), axis=-1)
        uv = np.empty((n, self.radial, 2))
        uv[:, :, 0] = (z[0] - z) / (z[0] - z[-1])
        transverse = x if top_uv else y
        uv[:, :, 1] = (transverse - transverse.min()) / np.ptp(transverse)
        m = grid(points, wrap=True, cap=True, uv=uv)
        self.add(place(m, pos, rot), color, surface)

    def fin(self, base, edge, color, *, arch=(.0, .0, .0), fine=False):
        """Cambered membrane, with its U coordinate following the array of fin rays."""
        rows = (2, 4, 6)[self.level]
        cols = max(len(edge), (4, 7, 10)[self.level] if fine else (6, 14, 24)[self.level])
        root = _sample_polyline(base, cols)
        tip = _sample_polyline(edge, cols)
        v = np.linspace(0, 1, rows)[:, None, None]
        curve = np.sin(v * math.pi) * np.asarray(arch)
        self.add(grid(root + (tip - root) * v + curve), color, Surface.FIN)
