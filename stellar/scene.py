"""Scene graph for the handheld demo: primitives, materials, lights, transforms.

Everything is float32 numpy so the software rasterizer can consume it directly.
World units are metres, the same as the water renderer, and +Y is up.
"""
from dataclasses import dataclass, field
import math

import numpy as np

TAU = 2 * math.pi


# --------------------------------------------------------------------------
# Primitive meshes
# --------------------------------------------------------------------------
@dataclass
class Mesh:
    """Triangle mesh in object space: positions, normals, uvs, faces."""
    positions: np.ndarray      # (V, 3) float32
    normals: np.ndarray        # (V, 3) float32
    uvs: np.ndarray            # (V, 2) float32
    faces: np.ndarray          # (F, 3) int32


def _grid_mesh(rows, cols, position, wrap_cols=True):
    """Build a (rows+1) x (cols+1) vertex grid; `position(u, v, i, j) -> (p, n)`."""
    vertices, normals, uvs, faces = [], [], [], []
    for j in range(rows + 1):
        for i in range(cols + 1):
            u, v = i / cols, j / rows
            p, n = position(u, v, i, j)
            vertices.append(p)
            normals.append(n)
            uvs.append((u, v))
    stride = cols + 1
    for j in range(rows):
        for i in range(cols):
            a = j * stride + i
            b, c, d = a + 1, a + stride, a + stride + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    return Mesh(np.array(vertices, np.float32), np.array(normals, np.float32),
                np.array(uvs, np.float32), np.array(faces, np.int32))


def cube(size=1.0):
    h = size / 2
    positions, normals, uvs, faces = [], [], [], []
    sides = [
        ((1, 0, 0), ((h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h))),
        ((-1, 0, 0), ((-h, -h, h), (-h, h, h), (-h, h, -h), (-h, -h, -h))),
        ((0, 1, 0), ((-h, h, -h), (h, h, -h), (h, h, h), (-h, h, h))),
        ((0, -1, 0), ((-h, -h, h), (h, -h, h), (h, -h, -h), (-h, -h, -h))),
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
    return Mesh(np.array(positions, np.float32), np.array(normals, np.float32),
                np.array(uvs, np.float32), np.array(faces, np.int32))


def sphere(radius=0.5, rings=8, segments=12):
    def position(u, v, i, j):
        theta, phi = u * TAU, v * math.pi
        p = (radius * math.sin(phi) * math.cos(theta),
             radius * math.cos(phi),
             radius * math.sin(phi) * math.sin(theta))
        n = np.array(p, np.float32) / radius
        return p, n
    return _grid_mesh(rings, segments, position)


def cylinder(radius=0.4, height=1.0, segments=16):
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    for i in range(segments):
        a = TAU * i / segments
        x, z = radius * math.cos(a), radius * math.sin(a)
        n = (math.cos(a), 0, math.sin(a))
        positions += [(x, -h, z), (x, h, z)]
        normals += [n, n]
        uvs += [(i / segments, 0), (i / segments, 1)]
    for i in range(segments):
        a, b = 2 * i, 2 * ((i + 1) % segments)
        faces += [(a, b, a + 1), (a + 1, b, b + 1)]
    for cap, y, n in ((0, h, (0, 1, 0)), (1, -h, (0, -1, 0))):
        center = len(positions)
        positions.append((0, y, 0))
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
    return Mesh(np.array(positions, np.float32), np.array(normals, np.float32),
                np.array(uvs, np.float32), np.array(faces, np.int32))


def cone(radius=0.5, height=1.0, segments=16):
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    slope = radius / height
    for i in range(segments):
        a = TAU * i / segments
        n = np.array((math.cos(a), slope, math.sin(a)), np.float32)
        n /= np.linalg.norm(n)
        positions += [(radius * math.cos(a), -h, radius * math.sin(a))]
        normals.append(n)
        uvs += [(i / segments, 0)]
    apex = len(positions)
    positions.append((0, h, 0))
    normals.append(np.array((0, 1, 0), np.float32))
    uvs.append((0.5, 1))
    for i in range(segments):
        faces.append((i, (i + 1) % segments, apex))
    base_center = len(positions)
    positions.append((0, -h, 0))
    normals.append(np.array((0, -1, 0), np.float32))
    uvs.append((0.5, 0.5))
    base_ring = []
    for i in range(segments):
        a = TAU * i / segments
        positions.append((radius * math.cos(a), -h, radius * math.sin(a)))
        normals.append(np.array((0, -1, 0), np.float32))
        uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
        base_ring.append(len(positions) - 1)
    for i in range(segments):
        faces.append((base_center, base_ring[(i + 1) % segments], base_ring[i]))
    return Mesh(np.array(positions, np.float32), np.array(normals, np.float32),
                np.array(uvs, np.float32), np.array(faces, np.int32))


def prism(sides=6, radius=0.5, height=1.0):
    """Regular n-gon prism."""
    return cylinder(radius=radius, height=height, segments=sides)


def frustum(sides=6, bottom=0.55, top=0.28, height=1.0):
    """Regular n-gon frustum (truncated pyramid)."""
    positions, normals, uvs, faces = [], [], [], []
    h = height / 2
    slope = (bottom - top) / height
    for i in range(sides):
        a = TAU * i / sides
        for radius, y in ((bottom, -h), (top, h)):
            n = np.array((math.cos(a), slope, math.sin(a)), np.float32)
            n /= np.linalg.norm(n)
            positions.append((radius * math.cos(a), y, radius * math.sin(a)))
            normals.append(n)
            uvs.append((i / sides, 0 if y < 0 else 1))
    for i in range(sides):
        a, b = 2 * i, 2 * ((i + 1) % sides)
        faces += [(a, b, a + 1), (a + 1, b, b + 1)]
    for cap, y, radius, flip in ((0, h, top, False), (1, -h, bottom, True)):
        center = len(positions)
        n = np.array((0, 1 if y > 0 else -1, 0), np.float32)
        positions.append((0, y, 0))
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
    return Mesh(np.array(positions, np.float32), np.array(normals, np.float32),
                np.array(uvs, np.float32), np.array(faces, np.int32))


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
        """RGB for a batch of uvs (N, 2), always in [0, 1]."""
        base = np.asarray(self.color, np.float32)
        if self.texture == "plain":
            return np.broadcast_to(base, (*uv.shape[:-1], 3)).copy()
        s = self.texture_scale
        if self.texture == "checker":
            cell = (np.floor(uv[..., 0] * s) + np.floor(uv[..., 1] * s)) % 2
            return np.where(cell[..., None] > 0.5, base * 1.22, base * 0.62)
        if self.texture == "stripes":
            stripe = np.floor(uv[..., 0] * s) % 2
            return np.where(stripe[..., None] > 0.5, base * 1.25, base * 0.55)
        if self.texture == "grain":
            noise = np.sin(uv[..., 0] * 127.1 + uv[..., 1] * 311.7) * 0.5 + 0.5
            return base * (0.75 + 0.5 * noise[..., None])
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
        scale = np.diag(np.asarray(self.scale, np.float32))
        model = rot @ scale
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = model
        matrix[:3, 3] = self.position
        return matrix


@dataclass
class Light:
    """A point light plus the shared directional sun."""
    position: tuple = (-6.0, 9.0, -4.0)
    color: tuple = (1.0, 0.92, 0.80)
    intensity: float = 1.0
    sun_direction: tuple = (0.35, 0.85, 0.40)
    sun_intensity: float = 0.95
    ambient: float = 0.46


@dataclass
class SceneObject:
    name: str
    mesh: Mesh
    material: Material = field(default_factory=Material)
    transform: Transform = field(default_factory=Transform)
    primitive: str = "cube"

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

    def add(self, primitive="cube", position=(0, 0.5, 0), scale=1.0, name=None):
        mesh = PRIMITIVES[primitive]()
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

    def default_scene(self):
        """Six primitives arranged in an arc in front of the starting camera."""
        self.clear()
        for primitive, x, z, scale in (
                ("cube", -6.0, -6.0, 0.8),
                ("sphere", -4.2, -8.0, 0.8),
                ("cylinder", -2.4, -5.4, 0.8),
                ("cone", 2.4, -7.2, 0.8),
                ("prism", 4.4, -5.6, 0.8),
                ("frustum", 6.4, -8.4, 0.8)):
            self.add(primitive, (x, scale * 0.5, z), scale)
        self.selected = 0
        return self
