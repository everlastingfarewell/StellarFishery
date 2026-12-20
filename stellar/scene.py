"""Scene graph for the handheld demo: primitives, materials, lights, transforms.

Everything is float32 numpy so the software rasterizer can consume it directly.
World units are metres, the same as the water renderer, and +Y is up.
All primitive meshes use outward right-hand-rule CCW triangle winding so
(v1 - v0) x (v2 - v0) aligns with the outward surface normal.
"""
from dataclasses import dataclass, field
import math

import numpy as np

TAU = 2 * math.pi


# --------------------------------------------------------------------------
# Primitive meshes (all outward CCW winding, no degenerate pole triangles)
# --------------------------------------------------------------------------
@dataclass
class Mesh:
    """Triangle mesh in object space: positions, normals, uvs, faces."""
    positions: np.ndarray      # (V, 3) float32
    normals: np.ndarray        # (V, 3) float32
    uvs: np.ndarray            # (V, 2) float32
    faces: np.ndarray          # (F, 3) int32


def _orient_outward(positions, normals, faces):
    """Ensure every triangle's geometric winding aligns with its vertex normals."""
    pos = np.asarray(positions, np.float32)
    nrm = np.asarray(normals, np.float32)
    fac = np.asarray(faces, np.int32).copy()
    if len(fac) == 0:
        return fac
    v0 = pos[fac[:, 0]]
    v1 = pos[fac[:, 1]]
    v2 = pos[fac[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    avg_n = nrm[fac].mean(axis=1)
    flipped = (fn * avg_n).sum(axis=1) < 0
    if flipped.any():
        fac[flipped, 1], fac[flipped, 2] = fac[flipped, 2].copy(), fac[flipped, 1].copy()
    return fac


def cube(size=1.0):
    h = size / 2
    positions, normals, uvs, faces = [], [], [], []
    sides = [
        ((1, 0, 0), ((h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h))),
        ((-1, 0, 0), ((-h, -h, h), (-h, h, h), (-h, h, -h), (-h, -h, -h))),
        ((0, 1, 0), ((-h, h, -h), (-h, h, h), (h, h, h), (h, h, -h))),
        ((0, -1, 0), ((-h, -h, h), (-h, -h, -h), (h, -h, -h), (h, -h, h))),
        ((0, 0, 1), ((-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h))),
        ((0, 0, -1), ((h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h))),
    ]
    for normal, corners in sides:
        base = len(positions)
        for x, y, z in corners:
            positions.append((x, y, z))
            normals.append(normal)
        uvs.extend([(0, 0), (1, 0), (1, 1), (0, 1)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


def sphere(radius=0.5, rings=8, segments=12):
    positions, normals, uvs, faces = [], [], [], []
    # Interior latitude rings (skip degenerate poles, stitch with pole fans).
    for j in range(1, rings):
        v = j / rings
        phi = v * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for i in range(segments + 1):
            u = i / segments
            theta = u * TAU
            nx, ny, nz = sp * math.cos(theta), cp, sp * math.sin(theta)
            positions.append((radius * nx, radius * ny, radius * nz))
            normals.append((nx, ny, nz))
            uvs.append((u, v))
    stride = segments + 1
    for j in range(rings - 2):
        for i in range(segments):
            a = j * stride + i
            b, c, d = a + 1, a + stride, a + stride + 1
            faces.append((a, b, c))
            faces.append((b, d, c))
    # North pole fan
    north = len(positions)
    positions.append((0.0, radius, 0.0))
    normals.append((0.0, 1.0, 0.0))
    uvs.append((0.5, 0.0))
    for i in range(segments):
        faces.append((north, i + 1, i))
    # South pole fan
    south = len(positions)
    positions.append((0.0, -radius, 0.0))
    normals.append((0.0, -1.0, 0.0))
    uvs.append((0.5, 1.0))
    last_ring = (rings - 2) * stride
    for i in range(segments):
        faces.append((south, last_ring + i, last_ring + i + 1))
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


def cylinder(radius=0.4, height=1.0, segments=16):
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    # Duplicate seam column so UVs wrap cleanly from 0 to 1 without tearing.
    for i in range(segments + 1):
        u = i / segments
        a = TAU * u
        ca, sa = math.cos(a), math.sin(a)
        x, z = radius * ca, radius * sa
        n = (ca, 0.0, sa)
        positions += [(x, -h, z), (x, h, z)]
        normals += [n, n]
        uvs += [(u, 0.0), (u, 1.0)]
    for i in range(segments):
        a, b = 2 * i, 2 * (i + 1)
        faces += [(a, a + 1, b), (a + 1, b + 1, b)]
    for cap, y, n in ((0, h, (0.0, 1.0, 0.0)), (1, -h, (0.0, -1.0, 0.0))):
        center = len(positions)
        positions.append((0.0, y, 0.0))
        normals.append(n)
        uvs.append((0.5, 0.5))
        ring = []
        for i in range(segments):
            a = TAU * i / segments
            positions.append((radius * math.cos(a), y, radius * math.sin(a)))
            normals.append(n)
            uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            ring.append(len(positions) - 1)
        for i in range(segments):
            first, second = ring[i], ring[(i + 1) % segments]
            faces.append((center, second, first) if cap == 0 else (center, first, second))
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


def cone(radius=0.5, height=1.0, segments=16):
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    slope = radius / height
    for i in range(segments + 1):
        u = i / segments
        a = TAU * u
        n = np.array((math.cos(a), slope, math.sin(a)), np.float32)
        n /= np.linalg.norm(n)
        positions.append((radius * math.cos(a), -h, radius * math.sin(a)))
        normals.append(tuple(float(v) for v in n))
        uvs.append((u, 0.0))
    apex = len(positions)
    positions.append((0.0, h, 0.0))
    normals.append((0.0, 1.0, 0.0))
    uvs.append((0.5, 1.0))
    for i in range(segments):
        faces.append((i, apex, i + 1))
    base_center = len(positions)
    positions.append((0.0, -h, 0.0))
    normals.append((0.0, -1.0, 0.0))
    uvs.append((0.5, 0.5))
    base_ring = []
    for i in range(segments):
        a = TAU * i / segments
        positions.append((radius * math.cos(a), -h, radius * math.sin(a)))
        normals.append((0.0, -1.0, 0.0))
        uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
        base_ring.append(len(positions) - 1)
    for i in range(segments):
        faces.append((base_center, base_ring[i], base_ring[(i + 1) % segments]))
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


def prism(sides=6, radius=0.5, height=1.0):
    """Regular n-gon prism with crisp flat side faces."""
    sides = max(3, int(sides))
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    for i in range(sides):
        a0 = TAU * i / sides
        a1 = TAU * (i + 1) / sides
        mid = (a0 + a1) * 0.5
        n = (math.cos(mid), 0.0, math.sin(mid))
        p00 = (radius * math.cos(a0), -h, radius * math.sin(a0))
        p01 = (radius * math.cos(a0), h, radius * math.sin(a0))
        p11 = (radius * math.cos(a1), h, radius * math.sin(a1))
        p10 = (radius * math.cos(a1), -h, radius * math.sin(a1))
        base = len(positions)
        positions.extend([p00, p01, p11, p10])
        normals.extend([n, n, n, n])
        u0, u1 = i / sides, (i + 1) / sides
        uvs.extend([(u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    for cap, y, n in ((0, h, (0.0, 1.0, 0.0)), (1, -h, (0.0, -1.0, 0.0))):
        center = len(positions)
        positions.append((0.0, y, 0.0))
        normals.append(n)
        uvs.append((0.5, 0.5))
        ring = []
        for i in range(sides):
            a = TAU * i / sides
            positions.append((radius * math.cos(a), y, radius * math.sin(a)))
            normals.append(n)
            uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            ring.append(len(positions) - 1)
        for i in range(sides):
            first, second = ring[i], ring[(i + 1) % sides]
            faces.append((center, second, first) if cap == 0 else (center, first, second))
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


def frustum(sides=6, bottom=0.55, top=0.28, height=1.0):
    """Regular n-gon frustum (truncated pyramid) with crisp flat side faces."""
    sides = max(3, int(sides))
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    slope = (bottom - top) / height
    for i in range(sides):
        a0 = TAU * i / sides
        a1 = TAU * (i + 1) / sides
        mid = (a0 + a1) * 0.5
        n = np.array((math.cos(mid), slope, math.sin(mid)), np.float32)
        n /= np.linalg.norm(n)
        nt = tuple(float(v) for v in n)
        p00 = (bottom * math.cos(a0), -h, bottom * math.sin(a0))
        p01 = (top * math.cos(a0), h, top * math.sin(a0))
        p11 = (top * math.cos(a1), h, top * math.sin(a1))
        p10 = (bottom * math.cos(a1), -h, bottom * math.sin(a1))
        base = len(positions)
        positions.extend([p00, p01, p11, p10])
        normals.extend([nt, nt, nt, nt])
        u0, u1 = i / sides, (i + 1) / sides
        uvs.extend([(u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    for cap, y, radius, flip in ((0, h, top, False), (1, -h, bottom, True)):
        center = len(positions)
        n = (0.0, 1.0 if y > 0 else -1.0, 0.0)
        positions.append((0.0, y, 0.0))
        normals.append(n)
        uvs.append((0.5, 0.5))
        ring = []
        for i in range(sides):
            a = TAU * i / sides
            positions.append((radius * math.cos(a), y, radius * math.sin(a)))
            normals.append(n)
            uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            ring.append(len(positions) - 1)
        for i in range(sides):
            first, second = ring[i], ring[(i + 1) % sides]
            faces.append((center, first, second) if flip else (center, second, first))
    pos = np.array(positions, np.float32)
    nrm = np.array(normals, np.float32)
    fac = _orient_outward(pos, nrm, faces)
    return Mesh(pos, nrm, np.array(uvs, np.float32), fac)


PRIMITIVES = {
    "cube": cube,
    "sphere": sphere,
    "cylinder": cylinder,
    "cone": cone,
    "prism": prism,
    "frustum": frustum,
}


# --------------------------------------------------------------------------
# Materials, transforms, lights
# --------------------------------------------------------------------------
@dataclass
class Material:
    color: tuple = (0.80, 0.78, 0.72)
    metallic: float = 0.0
    roughness: float = 0.55
    texture: str = "plain"      # plain | checker | stripes | grain
    texture_scale: float = 4.0

    def albedo(self, uv):
        """RGB for a batch of uvs (..., 2), always in [0, 1]."""
        base = np.asarray(self.color, np.float32)
        if self.texture == "plain":
            return np.broadcast_to(base, (*uv.shape[:-1], 3)).copy()
        s = self.texture_scale
        if self.texture == "checker":
            cell = (np.floor(uv[..., 0] * s) + np.floor(uv[..., 1] * s)) % 2
            return np.clip(np.where(cell[..., None] > 0.5, base * 1.22, base * 0.48), 0.0, 1.0)
        if self.texture == "stripes":
            stripe = np.floor(uv[..., 0] * s) % 2
            return np.clip(np.where(stripe[..., None] > 0.5, base * 1.25, base * 0.45), 0.0, 1.0)
        if self.texture == "grain":
            # Layered wood/sand-like procedural grain visible per pixel.
            rings = np.sin((uv[..., 0] * s * 3.0 + 0.35 * np.sin(uv[..., 1] * s * 2.0)) * math.pi)
            fine = np.sin(uv[..., 0] * 37.0 + uv[..., 1] * 91.0)
            factor = 0.72 + 0.28 * (0.5 + 0.5 * rings) + 0.08 * fine
            return np.clip(base * factor[..., None], 0.0, 1.0)
        return np.broadcast_to(base, (*uv.shape[:-1], 3)).copy()


@dataclass
class Transform:
    position: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0)     # degrees around X, Y, Z
    scale: tuple = (1.0, 1.0, 1.0)

    def matrix(self):
        rx, ry, rz = (math.radians(a) for a in self.rotation)
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        rot = np.array([
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, -cz * sx + cx * sy * sz],
            [-sy, cy * sx, cx * cy],
        ], np.float32)
        safe_scale = [v if abs(v) > 1e-4 else 1e-4 for v in self.scale]
        scale = np.diag(np.asarray(safe_scale, np.float32))
        model = rot @ scale
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = model
        matrix[:3, 3] = self.position
        return matrix


@dataclass
class Light:
    """A point light plus the shared directional sun."""
    position: tuple = (-4.0, 6.0, -9.0)
    color: tuple = (1.0, 0.92, 0.80)
    intensity: float = 1.0
    sun_direction: tuple = (0.38, 0.82, -0.42)
    sun_intensity: float = 0.95
    ambient: float = 0.38
    shadows: bool = True


@dataclass
class SceneObject:
    name: str
    mesh: Mesh
    material: Material = field(default_factory=Material)
    transform: Transform = field(default_factory=Transform)
    primitive: str = "cube"
    nurbs: object = None

    def world_positions(self):
        m = self.transform.matrix()
        p = self.mesh.positions @ m[:3, :3].T + m[:3, 3]
        n = self.mesh.normals @ np.linalg.inv(m[:3, :3]).T
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        return p.astype(np.float32), n.astype(np.float32)


class Scene:
    """Objects, one point light and a selection index."""

    def __init__(self):
        self.objects = []
        self.light = Light()
        self.selected = 0
        self._next_name = 1

    def add(self, primitive="cube", position=(0, 0.5, 0), scale=1.0, name=None, **kwargs):
        mesh = PRIMITIVES[primitive](**kwargs)
        obj = SceneObject(
            name=name or f"{primitive}{self._next_name}",
            mesh=mesh,
            transform=Transform(position=tuple(position),
                                scale=(scale, scale, scale)),
            primitive=primitive,
        )
        self._next_name += 1
        self.objects.append(obj)
        self.selected = len(self.objects) - 1
        return obj

    def current(self):
        return self.objects[self.selected] if self.objects else None

    def select_next(self, delta=1):
        if not self.objects:
            self.selected = 0
            return None
        self.selected = (self.selected + delta) % len(self.objects)
        return self.objects[self.selected]

    def remove_current(self):
        if not self.objects:
            return None
        obj = self.objects.pop(self.selected)
        self.selected = max(0, min(self.selected, len(self.objects) - 1))
        return obj

    def clear(self):
        self.objects.clear()
        self.selected = 0

    def bounds(self):
        if not self.objects:
            return np.array([-1, 0, -1], np.float32), np.array([1, 2, 1], np.float32)
        low, high = [], []
        for obj in self.objects:
            p, _ = obj.world_positions()
            low.append(p.min(axis=0))
            high.append(p.max(axis=0))
        return np.min(low, axis=0), np.max(high, axis=0)

    def default_scene(self, ground_fn=None):
        """Six primitives arranged in an arc in front of the starting camera."""
        self.clear()
        for primitive, x, z, scale in (
                ("cube", -5.2, -6.2, 0.9),
                ("sphere", -3.2, -7.8, 0.9),
                ("cylinder", -1.2, -5.6, 0.9),
                ("cone", 1.2, -7.0, 0.9),
                ("prism", 3.2, -5.8, 0.9),
                ("frustum", 5.2, -7.8, 0.9)):
            ground = float(ground_fn(x, z)) if ground_fn is not None else 0.0
            y = max(scale * 0.5, ground + scale * 0.5)
            self.add(primitive, (x, y, z), scale)
        self.selected = 0
        return self
