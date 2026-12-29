"""How to Fish 3D gameplay, fishing rod QTE, forest/reefs, camp & collision.

Includes:
- Complete fishing -> dual-stick QTE tension fight -> airborne shoot bonus loop
- Articulated 3D bending fishing rod, taut 3D line & floating red/white bobber
- Low-poly weapons (Harpoon, Scattergun, Shock Launcher) & ballistic fish hunting
- 5 swimming 3D marine species that flee when the player swims nearby
- Coastal camp (architectural cabin with walls/windows/hinged door, pier,
  glowing grill, cooked dishes, ammo crate, mission board)
- Rich coastal environment: inland tropical forest (broadleaf + pine + bushes),
  coastal boulders & sea stacks, and underwater colorful coral reefs
- Real-time 3D sliding AABB collision detection
"""
from dataclasses import dataclass, field, replace
import math
import random

import numpy as np

from .desktop_coast import (
    CHUNK, CHUNK_COUNT, COAST_LIMIT, DEFAULT_WIND, PIER_DECK, PIER_LANDING, PIER_LENGTH, PIER_START,
    CoastClock, MarineChunk, coastal_chunk, pier_height, tide_height, wave_limit,
)
from .scene import Material, Mesh, Transform, cone, cube, cylinder, frustum, prism, sphere


# Shared multi-lobe coastal rock & sea-stack specs (used by BOTH renderer geometry & 3D solid collision!)
ROCK_LOBE_SPECS = {
    0: [
        ((0.00, 0.62,  0.00), (1.58, 1.08, 1.38), 29, False),
        ((1.08, 0.44, -0.42), (1.08, 0.82, 0.94), 41, False),
        ((-0.88, 0.36, 0.52), (0.96, 0.66, 0.88), 59, False),
        ((-0.38, 0.22, -0.95), (0.78, 0.46, 0.70), 173, False),
        ((0.58, 0.18,  0.88), (0.64, 0.38, 0.60), 191, False),
    ],
    1: [
        ((0.00, 1.85,  0.00), (1.72, 2.75, 1.48), 73, True),
        ((1.35, 1.05,  0.58), (1.22, 1.65, 1.08), 89, True),
        ((-1.25, 0.72, -0.58), (1.18, 1.18, 1.04), 103, True),
        ((0.55, 0.36, -1.32), (1.02, 0.68, 0.92), 127, False),
        ((-0.95, 0.30, 0.98), (0.88, 0.55, 0.80), 149, False),
        ((1.75, 0.24, -0.45), (0.72, 0.44, 0.68), 163, False),
    ],
}


# --------------------------------------------------------------------------
# Low-poly procedural mesh helpers (all pure primitive compositions)
# --------------------------------------------------------------------------
def _transform_mesh(mesh: Mesh, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)) -> Mesh:
    m = Transform(position=pos, rotation=rot, scale=scale).matrix()
    p = (mesh.positions @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
    n = mesh.normals @ np.linalg.inv(m[:3, :3]).T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return Mesh(p, n.astype(np.float32), mesh.uvs.copy(), mesh.faces.copy())


def merge_meshes(parts) -> Mesh:
    """Merge a list of Mesh objects into one Mesh."""
    pos, nrm, uvs, fac = [], [], [], []
    offset = 0
    for m in parts:
        pos.append(m.positions)
        nrm.append(m.normals)
        uvs.append(m.uvs)
        fac.append(m.faces + offset)
        offset += len(m.positions)
    return Mesh(
        np.concatenate(pos, axis=0).astype(np.float32),
        np.concatenate(nrm, axis=0).astype(np.float32),
        np.concatenate(uvs, axis=0).astype(np.float32),
        np.concatenate(fac, axis=0).astype(np.int32),
    )


@dataclass
class RenderPart:
    """One colored/textured 3D mesh instance for the GPU/CPU renderer."""
    mesh: Mesh
    material: Material
    transform: object = field(default_factory=Transform)
    emissive: float = 0.0
    tag: str = ""
    cast_shadow: bool = True
    motion_time: float | None = None


# --------------------------------------------------------------------------
# Cached low-poly asset meshes
# --------------------------------------------------------------------------
_MESH_CACHE = {}


def _cached(key, builder):
    m = _MESH_CACHE.get(key)
    if m is None:
        m = builder()
        _MESH_CACHE[key] = m
    return m


def fish_mesh(species: str) -> Mesh:
    """Build a crisp 3D low-poly fish/jelly/ray mesh facing +Z."""
    def build():
        if species == "moon_jelly":
            bell = _transform_mesh(sphere(0.32, rings=6, segments=8), (0, 0.12, 0), scale=(1.1, 0.72, 1.1))
            rim = _transform_mesh(cylinder(0.34, 0.08, segments=8), (0, -0.02, 0))
            arms = [
                _transform_mesh(cylinder(0.035, 0.42, segments=6), (ox, -0.24, oz))
                for ox, oz in ((-0.14, -0.10), (0.14, -0.10), (-0.10, 0.14), (0.10, 0.14))
            ]
            return merge_meshes([bell, rim, *arms])
        if species == "stingray":
            disc = _transform_mesh(prism(4, 0.72, 0.14), (0, 0, 0), rot=(0, 45, 0), scale=(1.2, 1.0, 0.95))
            tail = _transform_mesh(cone(0.06, 0.95, segments=6), (0, 0, -0.82), rot=(-90, 0, 0))
            return merge_meshes([disc, tail])
        if species == "butterflyfish":
            body = _transform_mesh(sphere(0.28, rings=6, segments=8), (0, 0, 0), scale=(0.42, 1.0, 1.25))
            dorsal = _transform_mesh(cone(0.14, 0.24, segments=4), (0, 0.26, -0.04), rot=(-18, 0, 0), scale=(0.3, 1.0, 1.2))
            tail = _transform_mesh(cone(0.18, 0.28, segments=4), (0, 0, -0.34), rot=(90, 0, 0), scale=(0.25, 1.0, 1.0))
            return merge_meshes([body, dorsal, tail])
        if species == "mackerel":
            body = _transform_mesh(sphere(0.24, rings=6, segments=8), (0, 0, 0), scale=(0.55, 0.72, 2.0))
            tail = _transform_mesh(cone(0.16, 0.30, segments=4), (0, 0, -0.50), rot=(90, 0, 0), scale=(0.28, 1.0, 1.0))
            fin = _transform_mesh(cone(0.10, 0.20, segments=4), (0, 0.16, 0.02), scale=(0.3, 1.0, 1.0))
            return merge_meshes([body, tail, fin])
        # silverside
        body = _transform_mesh(sphere(0.17, rings=5, segments=8), (0, 0, 0), scale=(0.48, 0.62, 1.85))
        tail = _transform_mesh(cone(0.11, 0.22, segments=4), (0, 0, -0.34), rot=(90, 0, 0), scale=(0.25, 1.0, 1.0))
        return merge_meshes([body, tail])
    return _cached(f"fish_{species}", build)


def palm_tree_meshes():
    """Return (trunk_mesh, crown_mesh) for a low-poly 3D coastal palm tree."""
    def build_trunk():
        segs = []
        for i in range(6):
            t = i / 6.0
            y = 0.5 + i * 0.92
            lean = 0.28 * (t * t) * 2.2
            r_bot = 0.24 * (1.0 - 0.35 * t)
            r_top = 0.24 * (1.0 - 0.35 * (t + 1 / 6.0))
            segs.append(_transform_mesh(
                frustum(6, r_bot, r_top, 0.98),
                pos=(lean, y, 0.0), rot=(0, i * 12, -t * 9.0),
            ))
        return merge_meshes(segs)

    def build_crown():
        fronds = []
        cx, cy = 0.62, 5.95
        for i in range(7):
            ang = i * (360.0 / 7.0)
            rad = math.radians(ang)
            inner = _transform_mesh(
                cube(1.0),
                pos=(cx + math.cos(rad) * 0.85, cy + 0.15, math.sin(rad) * 0.85),
                rot=(0, -ang, 16), scale=(1.75, 0.09, 0.42),
            )
            outer = _transform_mesh(
                cone(0.24, 1.45, segments=4),
                pos=(cx + math.cos(rad) * 2.05, cy - 0.22, math.sin(rad) * 2.05),
                rot=(0, -ang, -118), scale=(0.6, 1.0, 1.2),
            )
            fronds.extend([inner, outer])
        return merge_meshes(fronds)

    return _cached("palm_trunk", build_trunk), _cached("palm_crown", build_crown)


def forest_broadleaf_meshes():
    """Multi-cluster tropical rainforest tree (trunk + lush layered foliage canopy)."""
    def build_trunk():
        base = _transform_mesh(frustum(6, 0.40, 0.26, 2.8), (0, 1.4, 0))
        b1 = _transform_mesh(frustum(5, 0.18, 0.10, 1.6), (0.55, 3.0, 0.2), rot=(0, 20, -28))
        b2 = _transform_mesh(frustum(5, 0.16, 0.09, 1.5), (-0.50, 2.9, -0.3), rot=(15, -15, 25))
        return merge_meshes([base, b1, b2])

    def build_canopy():
        c0 = _transform_mesh(sphere(1.65, rings=5, segments=7), (0.0, 4.3, 0.0), scale=(1.15, 0.78, 1.15))
        c1 = _transform_mesh(sphere(1.25, rings=5, segments=7), (1.05, 3.7, 0.45), scale=(1.0, 0.75, 1.0))
        c2 = _transform_mesh(sphere(1.20, rings=5, segments=7), (-0.95, 3.6, -0.55), scale=(1.05, 0.78, 0.95))
        c3 = _transform_mesh(sphere(1.05, rings=4, segments=6), (0.15, 5.1, -0.25), scale=(1.0, 0.72, 1.0))
        return merge_meshes([c0, c1, c2, c3])

    return _cached("forest_trunk", build_trunk), _cached("forest_canopy", build_canopy)


def pine_tree_meshes():
    """Tall tiered coastal pine / casuarina tree."""
    def build_trunk():
        return _transform_mesh(frustum(6, 0.26, 0.12, 2.2), (0, 1.1, 0))

    def build_needles():
        t1 = _transform_mesh(cone(1.65, 2.3, segments=7), (0, 2.8, 0))
        t2 = _transform_mesh(cone(1.30, 2.1, segments=7), (0, 4.1, 0), rot=(0, 25, 0))
        t3 = _transform_mesh(cone(0.90, 1.8, segments=7), (0, 5.3, 0), rot=(0, 50, 0))
        return merge_meshes([t1, t2, t3])

    return _cached("pine_trunk", build_trunk), _cached("pine_needles", build_needles)


def bush_mesh():
    def build():
        b1 = _transform_mesh(sphere(0.62, rings=4, segments=6), (0.0, 0.35, 0.0), scale=(1.2, 0.75, 1.1))
        b2 = _transform_mesh(sphere(0.45, rings=4, segments=6), (0.45, 0.28, 0.25), scale=(1.0, 0.72, 1.0))
        b3 = _transform_mesh(sphere(0.42, rings=4, segments=6), (-0.42, 0.26, -0.20), scale=(1.0, 0.70, 1.0))
        return merge_meshes([b1, b2, b3])
    return _cached("forest_bush", build)


def rock_cluster_mesh(variant=0):
    """Multi-faceted coastal rock outcrop / sea stack mesh."""
    def build():
        if variant == 1:
            # Tall dramatic sea stack
            r1 = _transform_mesh(frustum(6, 1.9, 1.15, 3.6), (0.0, 1.6, 0.0), rot=(4, 15, -5))
            r2 = _transform_mesh(frustum(5, 1.25, 0.65, 2.2), (1.25, 0.9, 0.55), rot=(-6, 40, 10))
            r3 = _transform_mesh(frustum(5, 1.1, 0.55, 1.4), (-1.1, 0.55, -0.65), rot=(8, -20, -12))
            return merge_meshes([r1, r2, r3])
        # Low jagged coastal boulder cluster
        r1 = _transform_mesh(frustum(6, 1.45, 0.85, 1.4), (0.0, 0.55, 0.0), rot=(6, 10, -4))
        r2 = _transform_mesh(frustum(5, 1.0, 0.55, 1.05), (0.95, 0.38, -0.45), rot=(-5, 35, 9))
        r3 = _transform_mesh(frustum(5, 0.85, 0.45, 0.85), (-0.75, 0.32, 0.55), rot=(4, -25, -8))
        return merge_meshes([r1, r2, r3])
    return _cached(f"rock_cluster_{variant}", build)


def coral_mesh(variant=0):
    """Underwater staghorn / brain coral formation."""
    def build():
        if variant == 0:
            # Branching staghorn coral
            branches = [
                _transform_mesh(frustum(5, 0.14, 0.07, 0.95), (0.0, 0.45, 0.0), rot=(6, 0, 5)),
                _transform_mesh(frustum(5, 0.12, 0.06, 0.80), (0.28, 0.55, 0.12), rot=(18, 25, -26)),
                _transform_mesh(frustum(5, 0.11, 0.05, 0.78), (-0.25, 0.52, -0.15), rot=(-16, -20, 28)),
                _transform_mesh(frustum(5, 0.10, 0.05, 0.70), (0.10, 0.50, -0.26), rot=(-28, 10, -10)),
                _transform_mesh(frustum(5, 0.10, 0.05, 0.72), (-0.12, 0.48, 0.25), rot=(26, -15, 12)),
            ]
            return merge_meshes(branches)
        # Brain coral domes
        d1 = _transform_mesh(sphere(0.52, rings=5, segments=7), (0.0, 0.24, 0.0), scale=(1.1, 0.75, 1.0))
        d2 = _transform_mesh(sphere(0.36, rings=4, segments=6), (0.42, 0.18, 0.22), scale=(1.0, 0.78, 1.0))
        d3 = _transform_mesh(sphere(0.30, rings=4, segments=6), (-0.35, 0.15, -0.18), scale=(1.0, 0.75, 1.0))
        return merge_meshes([d1, d2, d3])
    return _cached(f"coral_{variant}", build)


def weapon_parts(weapon_id: str):
    """Low-poly 3D gun meshes in weapon-local space (+Z forward)."""
    if weapon_id == "scatter":
        return [
            (_cached("w_sc_stock", lambda: _transform_mesh(cube(1.0), (0, -0.05, -0.18), scale=(0.09, 0.12, 0.40))),
             Material(color=(0.54, 0.34, 0.19), roughness=0.72, texture="grain")),
            (_cached("w_sc_b1", lambda: _transform_mesh(cylinder(0.036, 0.62, 8), (-0.032, 0.03, 0.22), rot=(90, 0, 0))),
             Material(color=(0.30, 0.34, 0.38), metallic=0.88, roughness=0.22)),
            (_cached("w_sc_b2", lambda: _transform_mesh(cylinder(0.036, 0.62, 8), (0.032, 0.03, 0.22), rot=(90, 0, 0))),
             Material(color=(0.30, 0.34, 0.38), metallic=0.88, roughness=0.22)),
            (_cached("w_sc_band", lambda: _transform_mesh(cube(1.0), (0, 0.02, 0.35), scale=(0.12, 0.09, 0.06))),
             Material(color=(0.86, 0.68, 0.22), metallic=0.90, roughness=0.20)),
        ]
    if weapon_id == "shock":
        return [
            (_cached("w_sh_body", lambda: _transform_mesh(prism(6, 0.09, 0.56), (0, 0.01, 0.10), rot=(90, 0, 0))),
             Material(color=(0.24, 0.32, 0.42), metallic=0.80, roughness=0.28)),
            (_cached("w_sh_coil", lambda: _transform_mesh(cylinder(0.11, 0.14, 10), (0, 0.02, 0.30), rot=(90, 0, 0))),
             Material(color=(0.25, 0.85, 0.95), metallic=0.5, roughness=0.15)),
            (_cached("w_sh_grip", lambda: _transform_mesh(cube(1.0), (0, -0.10, -0.10), rot=(18, 0, 0), scale=(0.07, 0.18, 0.09))),
             Material(color=(0.20, 0.22, 0.24), roughness=0.75)),
        ]
    # Harpoon Gun
    return [
        (_cached("w_hp_stock", lambda: _transform_mesh(cube(1.0), (0, -0.04, -0.15), scale=(0.08, 0.10, 0.44))),
         Material(color=(0.62, 0.42, 0.24), roughness=0.70, texture="grain")),
        (_cached("w_hp_rail", lambda: _transform_mesh(cylinder(0.028, 0.66, 8), (0, 0.03, 0.24), rot=(90, 0, 0))),
         Material(color=(0.55, 0.60, 0.64), metallic=0.85, roughness=0.25)),
        (_cached("w_hp_tip", lambda: _transform_mesh(cone(0.045, 0.20, 6), (0, 0.03, 0.66), rot=(90, 0, 0))),
         Material(color=(0.90, 0.74, 0.28), metallic=0.92, roughness=0.18)),
    ]


def build_fishing_rod_parts(origin, right, up, fwd, bend=0.0, cast_pitch=0.0):
    """Build multi-segment flexing 3D fishing rod and return (parts, world_tip_pos)."""
    parts = []
    cork = Material(color=(0.66, 0.46, 0.28), roughness=0.78, texture="grain")
    reel_mat = Material(color=(0.86, 0.72, 0.28), metallic=0.90, roughness=0.22)
    shaft_mat = Material(color=(0.22, 0.28, 0.34), metallic=0.55, roughness=0.35)
    tip_mat = Material(color=(0.95, 0.32, 0.22), roughness=0.40)

    # Rotate rod direction upward by cast_pitch (radians)
    ca, sa = math.cos(cast_pitch), math.sin(cast_pitch)
    r_fwd = fwd * ca + up * sa
    r_up = up * ca - fwd * sa

    def seg_part(p0, p1, radius, mat, emissive=0.0):
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            return
        mid = (p0 + p1) * 0.5
        d = vec / length
        yaw_deg = math.degrees(math.atan2(d[0], d[2]))
        horiz = math.hypot(d[0], d[2]) or 1e-5
        pitch_deg = -math.degrees(math.atan2(d[1], horiz))
        parts.append(RenderPart(
            _cached("rod_seg", lambda: _transform_mesh(cylinder(1.0, 1.0, 6), rot=(90, 0, 0))),
            mat,
            Transform((float(mid[0]), float(mid[1]), float(mid[2])),
                      (pitch_deg, yaw_deg, 0.0), (radius, radius, length)),
            emissive=emissive, tag="fishing_rod", cast_shadow=False,
        ))

    # Cork handle & brass spinning reel
    h0 = origin - r_fwd * 0.16
    h1 = origin + r_fwd * 0.26
    seg_part(h0, h1, 0.026, cork)
    reel_p = origin + r_fwd * 0.12 - r_up * 0.06
    parts.append(RenderPart(
        _cached("rod_reel", lambda: cylinder(0.048, 0.075, 8)), reel_mat,
        Transform((float(reel_p[0]), float(reel_p[1]), float(reel_p[2])), (0, 0, 90)),
        tag="fishing_rod", cast_shadow=False,
    ))

    # 5 flexible rod segments bending smoothly downward under line tension!
    prev = h1
    total_len = 1.65
    segs = 5
    for i in range(1, segs + 1):
        t = i / segs
        # Quadratic droop under tension + slight natural upward bow at rest
        droop = -bend * 0.85 * (t * t) + 0.18 * t * (1.0 - 0.6 * bend)
        pt = h1 + r_fwd * (total_len * t) + r_up * droop
        radius = 0.017 * (1.0 - 0.58 * t)
        mat = tip_mat if i == segs else shaft_mat
        seg_part(prev, pt, radius, mat, emissive=0.2 if i == segs else 0.0)
        prev = pt

    return parts, prev


def build_fishing_line_parts(tip_pos, bob_pos, tension=0.3):
    """Build visible taut/curved 3D fishing line from rod tip to bobber."""
    parts = []
    line_mat = Material(
        color=(1.0, 0.35, 0.25) if tension > 0.78 else (0.92, 0.96, 1.0),
        roughness=0.3,
    )
    segs = 6
    sag = max(0.0, (0.55 - tension)) * 0.85
    prev = tip_pos
    for i in range(1, segs + 1):
        t = i / segs
        pt = tip_pos * (1.0 - t) + bob_pos * t
        pt = pt + np.array([0.0, -4.0 * t * (1.0 - t) * sag, 0.0], np.float32)
        vec = pt - prev
        length = float(np.linalg.norm(vec))
        if length > 1e-4:
            mid = (prev + pt) * 0.5
            d = vec / length
            yaw_deg = math.degrees(math.atan2(d[0], d[2]))
            horiz = math.hypot(d[0], d[2]) or 1e-5
            pitch_deg = -math.degrees(math.atan2(d[1], horiz))
            parts.append(RenderPart(
                _cached("rod_seg", lambda: _transform_mesh(cylinder(1.0, 1.0, 6), rot=(90, 0, 0))),
                line_mat,
                Transform((float(mid[0]), float(mid[1]), float(mid[2])),
                          (pitch_deg, yaw_deg, 0.0), (0.008, 0.008, length)),
                emissive=0.55, tag="fishing_line", cast_shadow=False,
            ))
        prev = pt
    return parts


def build_cabin_parts(cx, cz, ground_y, door_open=False):
    """Architectural fisherman's cabin with walls, framed windows, hinged door & roof (高级项7)."""
    parts = []
    wall_mat = Material(color=(0.74, 0.56, 0.38), roughness=0.75, texture="grain", texture_scale=3.0)
    roof_mat = Material(color=(0.68, 0.26, 0.22), roughness=0.65, texture="stripes", texture_scale=6.0)
    frame_mat = Material(color=(0.38, 0.26, 0.16), roughness=0.70)
    glass_mat = Material(color=(0.45, 0.78, 0.92), metallic=0.75, roughness=0.10)
    door_mat = Material(color=(0.52, 0.32, 0.18), roughness=0.68, texture="grain")
    base_y = ground_y

    parts.append(RenderPart(_cached("cab_floor", lambda: cube(1.0)), frame_mat,
                            Transform((cx, base_y + 0.10, cz), (0, 0, 0), (4.4, 0.20, 4.0)), tag="cabin"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((cx - 2.0, base_y + 1.45, cz), (0, 0, 0), (0.24, 2.5, 3.8)), tag="cabin"))
    for side in (-1, 1):
        wz = cz + side * 1.82
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                                Transform((cx - 1.25, base_y + 1.45, wz), (0, 0, 0), (1.3, 2.5, 0.22)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                                Transform((cx + 1.25, base_y + 1.45, wz), (0, 0, 0), (1.3, 2.5, 0.22)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                                Transform((cx, base_y + 0.62, wz), (0, 0, 0), (1.2, 0.85, 0.22)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                                Transform((cx, base_y + 2.35, wz), (0, 0, 0), (1.2, 0.70, 0.22)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), glass_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (1.16, 0.92, 0.08)),
                                emissive=0.18, tag="cabin_window"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), frame_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (0.08, 0.94, 0.16)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), frame_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (1.18, 0.08, 0.16)), tag="cabin"))

    fx = cx + 2.0
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 1.45, cz - 1.25), (0, 0, 0), (0.24, 2.5, 1.3)), tag="cabin"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 1.45, cz + 1.25), (0, 0, 0), (0.24, 2.5, 1.3)), tag="cabin"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 2.40, cz), (0, 0, 0), (0.24, 0.62, 1.2)), tag="cabin"))

    if door_open:
        door_pos = (fx + 0.56, base_y + 1.14, cz - 0.54)
        door_rot = (0, 82, 0)
    else:
        door_pos = (fx + 0.04, base_y + 1.14, cz)
        door_rot = (0, 0, 0)
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), door_mat,
                            Transform(door_pos, door_rot, (0.12, 1.92, 1.14)), tag="cabin_door"))

    parts.append(RenderPart(_cached("cab_roof", lambda: frustum(4, 3.6, 0.45, 1.35)), roof_mat,
                            Transform((cx, base_y + 3.35, cz), (0, 45, 0), (1.05, 1.0, 0.96)), tag="cabin_roof"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), Material(color=(0.45, 0.42, 0.40), roughness=0.85),
                            Transform((cx - 0.9, base_y + 3.85, cz + 0.8), (0, 0, 0), (0.48, 1.1, 0.48)), tag="cabin"))
    return parts


# --------------------------------------------------------------------------
# Fish, Weapons, Recipes, Missions, Fishing QTE State
# --------------------------------------------------------------------------
SPECIES_INFO = {
    "silverside":    {"name": "银汉鱼",     "price": 15, "radius": 0.42, "color": (0.72, 0.85, 0.86), "metallic": 0.45, "roughness": 0.25, "strength": 0.42},
    "butterflyfish": {"name": "热带蝴蝶鱼", "price": 30, "radius": 0.48, "color": (0.96, 0.78, 0.24), "metallic": 0.15, "roughness": 0.35, "strength": 0.52},
    "stingray":      {"name": "魔鬼鳐",     "price": 55, "radius": 0.75, "color": (0.52, 0.48, 0.40), "metallic": 0.10, "roughness": 0.55, "strength": 0.68},
    "mackerel":      {"name": "青花鲭鱼",   "price": 45, "radius": 0.52, "color": (0.34, 0.62, 0.72), "metallic": 0.55, "roughness": 0.22, "strength": 0.60},
    "moon_jelly":    {"name": "海月水母",   "price": 70, "radius": 0.56, "color": (0.78, 0.66, 0.96), "metallic": 0.20, "roughness": 0.15, "strength": 0.64},
}

WEAPONS = {
    "rod":     {"name": "海钓竿",     "cost": 0,   "pellets": 0, "spread": 0.0,   "speed": 0.0,  "blast": 0.0, "ammo_use": 0},
    "harpoon": {"name": "鱼叉枪",     "cost": 0,   "pellets": 1, "spread": 0.0,   "speed": 26.0, "blast": 0.0, "ammo_use": 1},
    "scatter": {"name": "散弹鱼枪",   "cost": 80,  "pellets": 5, "spread": 0.085, "speed": 24.0, "blast": 0.0, "ammo_use": 1},
    "shock":   {"name": "震荡鱼雷枪", "cost": 160, "pellets": 1, "spread": 0.0,   "speed": 18.0, "blast": 2.8, "ammo_use": 2},
}

RECIPES = [
    {"id": "grilled_silver", "name": "烤银汉鱼",     "ingredients": {"silverside": 2},                   "value": 45,  "color": (0.86, 0.56, 0.26)},
    {"id": "pan_butterfly",  "name": "香煎蝴蝶鱼",   "ingredients": {"butterflyfish": 1, "silverside": 1}, "value": 75,  "color": (0.95, 0.74, 0.24)},
    {"id": "canned_fish",    "name": "黄金鱼罐头",   "ingredients": {"mackerel": 1, "butterflyfish": 1},  "value": 120, "color": (0.88, 0.72, 0.22)},
    {"id": "deep_sashimi",   "name": "深海刺身拼盘", "ingredients": {"stingray": 1, "moon_jelly": 1},     "value": 210, "color": (0.94, 0.52, 0.58)},
]

# MISSIONS = [
    # {"title": "新手烤鱼单",   "dish": "grilled_silver", "need": 1, "reward": 60},
    # {"title": "码头夜宵单",   "dish": "pan_butterfly",  "need": 1, "reward": 100},
    # {"title": "远洋罐头补给", "dish": "canned_fish",    "need": 1, "reward": 160},
    # {"title": "星际宴会拼盘", "dish": "deep_sashimi",   "need": 1, "reward": 280},
# ]


@dataclass
class FishingState:
    """State machine for casting, waiting, dual-stick tension QTE, and airborne catch."""
    state: str = "idle"          # idle | casting | waiting | qte | leaping
    timer: float = 0.0
    wait_duration: float = 2.4
    bob_x: float = 0.0
    bob_y: float = 0.0
    bob_z: float = 0.0
    cast_start: tuple = (0.0, 1.5, 0.0)
    cast_target: tuple = (4.0, 0.0, -10.0)
    # QTE dual-stick / desktop tension variables
    tension: float = 0.48        # 0..1 (safe green zone: 0.25..0.78)
    safe_lo: float = 0.25
    safe_hi: float = 0.78
    progress: float = 0.0        # 0..1 reel completion
    snap_risk: float = 0.0       # 0..1 line break risk (too tight)
    slack_risk: float = 0.0      # 0..1 unhook risk (too loose)
    fish_thrashing: bool = False
    thrash_timer: float = 0.8
    hooked_species: str = "silverside"
    hand_pull: float = 0.0       # combined left/right stick pull (-1 push forward, +1 pull back)
    left_hand: float = 0.0
    right_hand: float = 0.0
    # Airborne leaping fish (How to Fish shoot-bonus stage!)
    leap_x: float = 0.0
    leap_y: float = 0.0
    leap_z: float = 0.0
    leap_vx: float = 0.0
    leap_vy: float = 0.0
    leap_vz: float = 0.0
    leap_shot: bool = False


# Height above centre (including fins and the GPU wing stroke), depth below,
# and minimum distance offshore needed to fit between the lowest trough and bed.
FISH_CLEARANCE = {
    "silverside": (.23, .22, 20.),
    "butterflyfish": (.52, .52, 23.),
    "mackerel": (.35, .42, 22.),
    "stingray": (.31, .55, 24.),
    "moon_jelly": (.40, 1.02, 26.),
}


@dataclass
class FishEntity:
    species: str
    anchor_x: float
    anchor_z: float
    depth_y: float
    radius_x: float
    radius_z: float
    speed: float
    phase: float
    alive: bool = True
    respawn_at: float = 0.0
    x: float = 0.0
    y: float = -1.0
    z: float = 0.0
    yaw: float = 0.0
    flee_timer: float = 0.0
    flee_dx: float = 0.0
    flee_dz: float = 0.0
    flee_off_x: float = 0.0
    flee_off_z: float = 0.0
    section: int = -1

    def scare(self, away_x, away_z, duration=2.6):
        d = math.hypot(away_x, away_z) or 1.0
        self.flee_dx = away_x / d
        self.flee_dz = away_z / d
        self.flee_timer = max(self.flee_timer, duration)

    def submerged_y(self, trough):
        return min(self.y, trough - FISH_CLEARANCE[self.species][0])

    def update(self, t, dt, bottom_fn, *, level=0.0, shore=None, respawn_clock=None,
               wave_depth=wave_limit(DEFAULT_WIND)):
        if not self.alive:
            if (t if respawn_clock is None else respawn_clock) >= self.respawn_at:
                self.alive = True
                self.flee_timer = 0.0
                self.flee_off_x = 0.0
                self.flee_off_z = 0.0
            else:
                return
        a = self.phase + t * self.speed
        base_x = self.anchor_x + self.radius_x * math.sin(a)
        base_z = self.anchor_z + self.radius_z * math.cos(a)
        dx = self.radius_x * math.cos(a) * self.speed
        dz = -self.radius_z * math.sin(a) * self.speed

        if self.flee_timer > 0.0 and dt > 0.0:
            self.flee_timer = max(0.0, self.flee_timer - dt)
            burst = 5.4 * (0.45 + 0.55 * min(1.0, self.flee_timer / 1.5))
            self.flee_off_x = float(np.clip(self.flee_off_x + self.flee_dx * burst * dt, -14.0, 14.0))
            self.flee_off_z = float(np.clip(self.flee_off_z + self.flee_dz * burst * dt, -14.0, 14.0))
            dx, dz = self.flee_dx, self.flee_dz
        elif dt > 0.0 and (abs(self.flee_off_x) > 0.01 or abs(self.flee_off_z) > 0.01):
            # Calmly drift back toward home shoal
            decay = math.exp(-0.45 * dt)
            self.flee_off_x *= decay
            self.flee_off_z *= decay

        self.z = base_z + self.flee_off_z
        self.x = max(1.0, base_x + self.flee_off_x)
        if shore is not None:
            self.z = min(COAST_LIMIT-.5, max(-COAST_LIMIT+.5, self.z))
            # Leave space for the fish at low tide, even during a flight burst.
            _, lower, clearance = FISH_CLEARANCE[self.species]
            if self.x < 30:
                self.x = max(self.x, shore(self.z) + clearance)
        self.yaw = math.atan2(dx, dz)
        bed = float(bottom_fn(self.x, self.z))
        bob = 0.16 * math.sin(a * 2.1 + self.phase)
        if shore is None:
            self.y = min(-0.32, max(bed + 0.35, self.depth_y + bob))
        else:
            # Small fish approach the surface in short feeding runs.
            small = self.species == "silverside"
            if small:
                bob += .46 * max(0., math.cos(.81*a + self.phase))**4
            self.y = max(bed + lower, level + self.depth_y + bob)
            self.y = self.submerged_y(level - wave_depth)


@dataclass
class Projectile:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float = 0.0
    max_age: float = 1.6
    blast: float = 0.0
    weapon: str = "harpoon"
    crossed_water: bool = False


@dataclass
class Particle:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    color: tuple
    size: float
    age: float = 0.0
    life: float = 0.7


@dataclass
class Ripple:
    x: float
    z: float
    born: float
    strength: float = 1.0


class FisheryGame:
    """How to Fish gameplay state, fishing QTE, coastal forest/reefs & 3D collision."""

    def __init__(self, bottom_fn, *, equipment_enabled=True):
        self.bottom_fn = bottom_fn
        self.enabled = True
        self.collision_enabled = True
        self.expanded_coast = False
        self.clock = None
        self.sections = []
        self.habitats = []
        self.surface_wakes = []
        self.wave_depth = wave_limit(DEFAULT_WIND)
        self.cabin_scale = (1.0, 1.0, 1.0)
        self.coins = 50
        self.ammo = 16
        self.equipment_enabled = equipment_enabled
        self.last_gun = "harpoon"
        self.weapon = "rod" if equipment_enabled else None
        self.unlocked = ["rod", "harpoon"] if equipment_enabled else []
        self.raw_fish = {k: 0 for k in SPECIES_INFO}
        self.cooked = {r["id"]: 0 for r in RECIPES}
        # self.mission_index = 0
        # self.completed_missions = 0
        self.total_caught = 0
        self.door_open = False
        self.fire_cooldown = 0.0
        self.recoil = 0.0
        self.fishing = FishingState()
        self.projectiles = []
        self.particles = []
        self.ripples = []
        self.cooked_props = []
        self.banner_text = ""
        self.banner_until = 0.0
        self._last_scare_msg = -10.0
        self._last_swim_ripple = -10.0
        self._rng = random.Random(2026)

        # Coastal camp coordinates (pushed back onto wide sunlit upper tropical beach!)
        self.cabin_pos = (-22.0, -10.0)
        self.grill_pos = (-15.5, -9.2)
        self.crate_pos = (-15.5, -12.6)
        self.board_pos = (-15.5, -6.2)
        self.pier_z = -12.0

        # Generate deterministic rich world features: rocks/sea stacks, forest & coral reefs
        self.rocks = self._build_rock_sites()
        self.forest = self._build_forest_sites()
        self.corals = self._build_coral_sites()
        self.fish = self._spawn_fish_population()

    def _build_rock_sites(self):
        """Coastal boulders & dramatic sea stacks framing the cove & long pier: (x, z, scale, yaw_deg, variant)."""
        return [
            # Framing the bay & offshore reef without blocking the 16.5m pier (x=-7.2..+9.6, z=-12)
            (8.5, -1.5, 1.20, 25, 1),
            (15.5, -22.0, 1.40, 110, 1),
            (-5.8, -24.0, 1.05, 40, 0),
            (-5.2, 3.5, 1.10, 160, 0),
            (20.5, -6.5, 1.50, 70, 1),
            (6.8, -21.5, 0.95, 210, 0),
            (-16.5, -0.5, 0.95, 95, 0),
            (-18.0, -23.0, 1.10, 145, 0),
        ]

    def _build_forest_sites(self):
        """Inland 100% tropical grove pushed well back behind wide beach: (x, z, kind, scale, yaw_deg)."""
        rng = random.Random(909)
        sites = []
        cx, cz = self.cabin_pos
        # Push inland jungle far back (x <= -24) so the sandy beach is wide, open & multi-tiered!
        for gx in range(-62, -23, 6):
            for gz in range(-48, 30, 6):
                x = gx + rng.uniform(-2.1, 2.1)
                z = gz + rng.uniform(-2.1, 2.1)
                if math.hypot(x - cx, z - cz) < 6.4:
                    continue
                if float(self.bottom_fn(x, z)) < 1.2:
                    continue
                roll = rng.random()
                if roll < 0.42:
                    # Tropical coconut palm grove along upper beach & jungle edge
                    kind = "palm_grove"
                    sc = rng.uniform(0.90, 1.32)
                elif roll < 0.68:
                    # Tropical banana / traveler's palm clump (replaces northern pine!)
                    kind = "pine"
                    sc = rng.uniform(0.88, 1.28)
                elif roll < 0.86:
                    # Deep-inland tropical banyan / umbrella canopy tree
                    kind = "broadleaf"
                    sc = rng.uniform(0.88, 1.25)
                else:
                    # Coastal tropical fern cluster
                    kind = "bush"
                    sc = rng.uniform(0.90, 1.35)
                sites.append((x, z, kind, sc, rng.uniform(0, 360)))
        return sites

    def _build_coral_sites(self):
        """Offshore underwater colorful coral reef clusters (4 sculpted tropical species)."""
        rng = random.Random(515)
        palette = [
            (0.92, 0.36, 0.48),   # coral rose-crimson
            (0.95, 0.48, 0.20),   # sunset orange staghorn
            (0.64, 0.38, 0.88),   # reef amethyst violet
            (0.24, 0.76, 0.62),   # tropical turquoise plate
            (0.90, 0.72, 0.24),   # warm golden brain coral
            (0.86, 0.32, 0.64),   # magenta tube sponge
        ]
        corals = []
        for _ in range(44):
            x = rng.uniform(8.0, 32.0)
            z = rng.uniform(-28.0, 12.0)
            if float(self.bottom_fn(x, z)) > -1.1:
                continue
            corals.append((
                x, z, rng.randint(0, 3), rng.uniform(0.85, 1.55),
                rng.uniform(0, 360), rng.choice(palette),
            ))
        return corals

    def _spawn_fish_population(self):
        rng = random.Random(777)
        school = []
        # Placed cleanly offshore around the long pier tip & coral reefs (never crowding the shoreline!)
        zones = [
            ("silverside",     7.2, 15.5, -22.0,  6.0, -0.85, 16),
            ("butterflyfish", 10.5, 22.5, -25.0,  9.0, -1.85, 14),
            ("stingray",      12.5, 26.0, -24.0,  8.0, -3.60,  5),
            ("mackerel",      14.5, 30.0, -25.0, 11.0, -2.10, 10),
            ("moon_jelly",    18.0, 34.0, -24.0, 10.0, -3.10,  6),
        ]
        for sp, x0, x1, z0, z1, dy, count in zones:
            for _ in range(count):
                ax = rng.uniform(x0, x1)
                az = rng.uniform(z0, z1)
                rx = rng.uniform(1.0, 2.8)
                rz = rng.uniform(1.0, 2.8)
                spd = rng.uniform(0.28, 0.72) * (1 if rng.random() > 0.5 else -1)
                f = FishEntity(sp, ax, az, dy + rng.uniform(-0.35, 0.25),
                               rx, rz, spd, rng.uniform(0, math.tau))
                f.update(0.0, 0.0, self.bottom_fn)
                school.append(f)
        return school

    @property
    def sea_level(self):
        return tide_height(self.clock.elapsed) if self.clock else 0.0

    def populate_coast(self, shore):
        """Tile the reef school in shore-relative coordinates, once per section."""
        self.expanded_coast = True
        self.clock = CoastClock()
        self.shore = shore
        self.sections = [MarineChunk() for _ in range(CHUNK_COUNT)]
        # Approximate height and radius of the exposed body, in model metres.
        shoreline = {"mudskipper": (.25, .23), "crab": (.19, .34), "horseshoe": (.16, .28),
                     "barnacles": (.17, .30), "mussels": (.14, .30), "starfish": (.11, .33),
                     "seaweed": (.33, .22)}
        for site in self.habitats:
            kind, _, y, z, scale, _ = site
            if kind in shoreline and y > -1.5:
                height, radius = shoreline[kind]
                self.sections[coastal_chunk(z)].intertidal.append((site, height*scale, radius*scale))
        template = self._spawn_fish_population()
        self.fish = []
        for index, section in enumerate(self.sections):
            rng = random.Random(4101 + index)
            for source in template:
                z = index * CHUNK - COAST_LIMIT + source.anchor_z % CHUNK
                # Avoid piling whole shoals up along the shallow-water clearance line.
                clearance = FISH_CLEARANCE[source.species][2]
                x = shore(z) + clearance + source.radius_x + .6 * (source.anchor_x - 7.2)
                fish = replace(source, section=index, anchor_x=x, anchor_z=z,
                               phase=rng.uniform(0, math.tau))
                fish.update(0, 0, self.bottom_fn, shore=shore)
                section.fish.append(fish)
                self.fish.append(fish)

    def nearby_fish(self, z, radius):
        if not self.sections:
            yield from self.fish
            return
        # A fish can flee 14 m beyond its orbit (at most 2.8 m).
        lo = coastal_chunk(z - radius - 17)
        hi = coastal_chunk(z + radius + 17)
        for section in self.sections[lo:hi+1]:
            yield from section.fish

    def _step_schools(self, dt, sim_time, player):
        self.surface_wakes.clear()
        if not self.sections:
            for fish in self.fish:
                fish.update(sim_time, dt, self.bottom_fn)
            return
        active = coastal_chunk(player.z if player else self.pier_z)
        level = self.sea_level
        for index in range(max(0, active-1), min(len(self.sections), active+2)):
            section = self.sections[index]
            step = section.advance(abs(index-active), dt, self.clock.daylight)
            if not step:
                continue
            for fish in section.fish:
                ox, oz = fish.x, fish.z
                fish.update(section.motion_time, step, self.bottom_fn, level=level,
                            shore=self.shore, respawn_clock=sim_time, wave_depth=self.wave_depth)
                if not fish.alive or not player or abs(fish.x-player.x) > 8 or abs(fish.z-player.z) > 8:
                    continue
                depth = level - fish.y
                reach = .75 if fish.species == "silverside" else .95
                if depth >= reach:
                    continue
                dx, dz = fish.x-ox, fish.z-oz
                distance = math.hypot(dx, dz)
                if distance < 1e-5 or distance > 1.5:
                    continue
                strength = (1 - depth/reach)**2 * min(1.0, distance/step) * step
                self.surface_wakes.append((fish.x, fish.z, dx/distance, dz/distance, strength))

    def announce(self, msg, now=0.0):
        self.banner_text = msg
        self.banner_until = now + 3.2

    # def current_mission(self):
        # return MISSIONS[self.mission_index % len(MISSIONS)]

    # def mission_summary(self):
        # m = self.current_mission()
        # dish_name = next(r["name"] for r in RECIPES if r["id"] == m["dish"])
        # have = self.cooked.get(m["dish"], 0)
        # return f"任务:{m['title']} ({dish_name} {have}/{m['need']}, 奖{m['reward']}金)"

    def raw_summary(self):
        parts = [f"{SPECIES_INFO[k]['name']}×{v}" for k, v in self.raw_fish.items() if v > 0]
        return " ".join(parts) if parts else "空"

    def cooked_summary(self):
        parts = [f"{r['name']}×{self.cooked[r['id']]}" for r in RECIPES if self.cooked[r["id"]] > 0]
        return " ".join(parts) if parts else "空"

    # -- Equipment Switching ---------------------------------------------
    def cycle_weapon(self, now=0.0, delta=1):
        if not self.equipment_enabled:
            return None
        if self.fishing.state in ("casting", "waiting", "qte"):
            self.cancel_fishing(now, silent=True)
        idx = self.unlocked.index(self.weapon)
        self.weapon = self.unlocked[(idx + delta) % len(self.unlocked)]
        if self.weapon != "rod":
            self.last_gun = self.weapon
        self.announce(f"切换装备: {WEAPONS[self.weapon]['name']}", now)
        return self.weapon

    def toggle_rod_gun(self, now=0.0):
        if not self.equipment_enabled:
            return self.weapon
        if self.fishing.state in ("casting", "waiting", "qte"):
            self.cancel_fishing(now, silent=True)
        if self.weapon == "rod":
            self.weapon = self.last_gun
        else:
            self.weapon = "rod"
        self.announce(f"已切至: {WEAPONS[self.weapon]['name']}", now)
        return self.weapon

    def buy_ammo(self, now=0.0):
        if not self.equipment_enabled:
            return False
        if self.ammo == 0 and self.coins < 20:
            self.ammo += 8
            self.announce("营地紧急补给 +8 发弹药 (免费)", now)
            return True
        if self.coins < 20:
            self.announce("金币不足 (需要 20 金币)", now)
            return False
        self.coins -= 20
        self.ammo += 12
        self.announce(f"补充弹药 +12 (当前 {self.ammo} 发)", now)
        return True

    def unlock_weapon(self, weapon_id, now=0.0):
        if not self.equipment_enabled:
            return False
        spec = WEAPONS[weapon_id]
        if weapon_id in self.unlocked:
            self.weapon = weapon_id
            if weapon_id != "rod":
                self.last_gun = weapon_id
            self.announce(f"已装备 {spec['name']}", now)
            return True
        if self.coins < spec["cost"]:
            self.announce(f"金币不足: 解锁 {spec['name']} 需 {spec['cost']} 金", now)
            return False
        self.coins -= spec["cost"]
        self.unlocked.append(weapon_id)
        self.weapon = weapon_id
        if weapon_id != "rod":
            self.last_gun = weapon_id
        self.announce(f"解锁并装备 {spec['name']}!", now)
        return True

    # -- Fishing Rod + Dual-Stick QTE Flow -------------------------------
    def cast_rod(self, camera, sim_time=0.0, now=0.0):
        """Cast fishing line onto water ahead of the player."""
        if not self.equipment_enabled:
            return False
        if camera.height < self.sea_level - 0.2:
            self.announce("水下无法甩竿，请上浮到水面或站在栈桥上!", now)
            return False
        f = self.fishing
        if f.state in ("casting", "waiting"):
            self.cancel_fishing(now)
            return True
        if f.state == "qte":
            return False

        fx, fz = math.sin(camera.yaw), math.cos(camera.yaw)
        # Search 5..11m ahead for open water
        target = None
        for dist in (7.5, 9.5, 5.5, 11.5):
            tx, tz = camera.x + fx * dist, camera.z + fz * dist
            if float(self.bottom_fn(tx, tz)) < self.sea_level - 0.22:
                target = (tx, self.sea_level, tz)
                break
        if target is None:
            self.announce("前方不是海面! 请面向大海抛竿", now)
            return False

        f.state = "casting"
        f.timer = 0.0
        f.wait_duration = self._rng.uniform(1.6, 3.2)
        f.cast_start = (camera.x, camera.height + 0.2, camera.z)
        f.cast_target = target
        f.bob_x, f.bob_y, f.bob_z = f.cast_start
        self.announce("抛竿入海... 等待鱼儿咬钩", now)
        return True

    def cancel_fishing(self, now=0.0, silent=False):
        self.fishing.state = "idle"
        self.fishing.tension = 0.5
        self.fishing.progress = 0.0
        self.fishing.snap_risk = 0.0
        self.fishing.slack_risk = 0.0
        if not silent:
            self.announce("已收竿", now)

    def _pick_species_at(self, x, z):
        depth = self.sea_level - float(self.bottom_fn(x, z))
        if depth < 2.2:
            return self._rng.choice(("silverside", "silverside", "butterflyfish"))
        if depth < 5.0:
            return self._rng.choice(("butterflyfish", "mackerel", "stingray"))
        return self._rng.choice(("mackerel", "stingray", "moon_jelly"))

    def update_fishing_qte(self, axes, dt, sim_time, camera, now=0.0):
        """Drive dual-stick QTE: Left/Right sticks Y = Left/Right hands (back=pull, forward=slack)."""
        f = self.fishing
        if f.state != "qte":
            return
        dt = min(max(dt, 0.0), 0.1)
        # Linux js0: positive Y = pulled BACK (拉杆), negative Y = pushed FORWARD (送杆)
        ly = float(np.clip(axes[1] / 32767.0, -1.0, 1.0))
        ry = float(np.clip(axes[3] / 32767.0, -1.0, 1.0))
        if abs(ly) < 0.14:
            ly = 0.0
        if abs(ry) < 0.14:
            ry = 0.0
        f.left_hand = ly
        f.right_hand = ry
        f.hand_pull = 0.5 * (ly + ry)   # +1 both pull back, -1 both push forward

        # Fish alternates between thrashing surges and calm/tired pauses
        f.thrash_timer -= dt
        if f.thrash_timer <= 0.0:
            f.fish_thrashing = not f.fish_thrashing
            f.thrash_timer = (self._rng.uniform(1.1, 1.7) if f.fish_thrashing
                              else self._rng.uniform(1.5, 2.3))
            if f.fish_thrashing:
                self._spawn_splash(f.bob_x, self.sea_level + 0.08, f.bob_z, count=10, color=(0.88, 0.96, 1.0))
                self.ripples.append(Ripple(f.bob_x, f.bob_z, sim_time, strength=1.5))

        sp_info = SPECIES_INFO[f.hooked_species]
        # Smooth, readable pointer dynamics:
        # - Calm fish slowly relaxes tension (-0.09/s), so idle player never triggers false "too tight"
        # - Thrashing fish surges moderately (+0.15..+0.24/s) with reel drag-clutch damping near safe_hi
        #   when the player is not actively pulling, preventing instant passive line-snaps
        if f.fish_thrashing:
            fish_force = sp_info["strength"] * 0.36
            if f.hand_pull <= 0.05 and f.tension > 0.70:
                fish_force *= max(0.15, (0.86 - f.tension) / 0.16)
        else:
            fish_force = -0.09
        # Controllable player pull (+0.32/s) and slack release (-0.36/s)
        hand_force = f.hand_pull * (0.32 if f.hand_pull >= 0 else 0.36)
        f.tension = float(np.clip(f.tension + (fish_force + hand_force) * dt, 0.0, 1.0))

        # Bobber struggles on water surface and slowly pulls closer as progress increases
        base_tx, _, base_tz = f.cast_target
        pull_ratio = 0.12 + 0.65 * f.progress
        f.bob_x = base_tx + (camera.x - base_tx) * pull_ratio + math.sin(sim_time * 14.0) * (0.35 if f.fish_thrashing else 0.10)
        f.bob_z = base_tz + (camera.z - base_tz) * pull_ratio + math.cos(sim_time * 11.0) * (0.35 if f.fish_thrashing else 0.10)
        f.bob_y = self.sea_level + (-0.06 if f.fish_thrashing else 0.02)

        # Safe zone evaluation (forgiving reaction window)
        if f.tension > f.safe_hi:
            f.snap_risk = min(1.0, f.snap_risk + (0.28 + 0.40 * (f.tension - f.safe_hi)) * dt)
            f.slack_risk = max(0.0, f.slack_risk - 0.55 * dt)
            if f.snap_risk >= 1.0:
                self.cancel_fishing(now, silent=True)
                self.announce("拉力过猛，鱼线绷断了! (大鱼挣扎时请松手或放线)", now)
                return
        elif f.tension < f.safe_lo:
            f.slack_risk = min(1.0, f.slack_risk + (0.25 + 0.35 * (f.safe_lo - f.tension)) * dt)
            f.snap_risk = max(0.0, f.snap_risk - 0.55 * dt)
            if f.slack_risk >= 1.0:
                self.cancel_fishing(now, silent=True)
                self.announce("鱼线太松，鱼儿脱钩跑了! (请拉杆保持绿区张力)", now)
                return
        else:
            # Inside sweet green zone -> reel fish in!
            f.snap_risk = max(0.0, f.snap_risk - 0.55 * dt)
            f.slack_risk = max(0.0, f.slack_risk - 0.55 * dt)
            gain = 0.22 + max(0.0, f.hand_pull) * 0.16
            f.progress = min(1.0, f.progress + gain * dt)

        if f.progress >= 1.0:
            # Launch hooked fish high into the air for the How-to-Fish shoot bonus!
            f.state = "leaping"
            f.timer = 0.0
            f.leap_shot = False
            f.leap_x, f.leap_y, f.leap_z = f.bob_x, self.sea_level + 0.25, f.bob_z
            # Arc gracefully toward a spot 3.2m in front of the player!
            aim_x = camera.x + math.sin(camera.yaw) * 3.4
            aim_z = camera.z + math.cos(camera.yaw) * 3.4
            flight = 2.2
            f.leap_vx = (aim_x - f.leap_x) / flight
            f.leap_vz = (aim_z - f.leap_z) / flight
            f.leap_vy = 5.8
            self._spawn_splash(f.bob_x, self.sea_level + 0.15, f.bob_z, count=18, color=(0.90, 0.98, 1.0))
            self.ripples.append(Ripple(f.bob_x, f.bob_z, sim_time, strength=2.2))
            # Auto-ready gun so player can immediately shoot the leaping fish!
            self.weapon = self.last_gun
            sp_name = sp_info["name"]
            self.announce(f"{sp_name} 跃出水面! 快按 B 开枪击落(双倍渔获+25金)!", now)

    # -- Primary Action & Weapon Firing ----------------------------------
    def primary_action(self, camera, sim_time=0.0, now=0.0, aim_offset=0.1968):
        """Context-aware primary action: cast when holding rod, fire when holding fish-gun."""
        if self.weapon == "rod":
            return self.cast_rod(camera, sim_time, now)
        return self.fire(camera, now, aim_offset=aim_offset)

    def fire(self, camera, now=0.0, aim_offset=0.1968):
        if not self.equipment_enabled:
            return False
        if self.fire_cooldown > 0.0:
            return False
        active_gun = self.last_gun if self.weapon == "rod" else self.weapon
        spec = WEAPONS[active_gun]
        if self.ammo < spec["ammo_use"]:
            self.announce("弹药不足! 去营地弹药箱或菜单补给", now)
            return False
        self.ammo -= spec["ammo_use"]
        self.fire_cooldown = 0.24 if active_gun != "shock" else 0.45
        self.recoil = 1.0

        cy, sy = math.cos(camera.yaw), math.sin(camera.yaw)
        cp, sp = math.cos(camera.pitch), math.sin(camera.pitch)
        rd = float(aim_offset)
        fwd_h = cp + rd * sp
        dy = sp - rd * cp
        dx = fwd_h * sy
        dz = fwd_h * cy
        dlen = math.hypot(dx, dy, dz) or 1.0
        dx, dy, dz = dx / dlen, dy / dlen, dz / dlen

        ox = camera.x + cy * 0.22 + dx * 0.65
        oy = camera.height - 0.14 + dy * 0.65
        oz = camera.z - sy * 0.22 + dz * 0.65

        for _ in range(spec["pellets"]):
            sp_r = spec["spread"]
            jx = self._rng.uniform(-sp_r, sp_r)
            jy = self._rng.uniform(-sp_r * 0.7, sp_r * 0.7)
            jz = self._rng.uniform(-sp_r, sp_r)
            vx, vy, vz = dx + jx, dy + jy, dz + jz
            vlen = math.hypot(vx, vy, vz) or 1.0
            spd = spec["speed"]
            self.projectiles.append(Projectile(
                ox, oy, oz, vx / vlen * spd, vy / vlen * spd, vz / vlen * spd,
                blast=spec["blast"], weapon=active_gun, crossed_water=(oy < 0),
            ))
        return True

    # -- Cooking & Missions ----------------------------------------------
    def cook_recipe(self, recipe_id=None, now=0.0):
        if not self.equipment_enabled:
            return False
        candidates = ([next(r for r in RECIPES if r["id"] == recipe_id)]
                      if recipe_id else list(reversed(RECIPES)))
        for rec in candidates:
            if all(self.raw_fish.get(k, 0) >= need for k, need in rec["ingredients"].items()):
                for k, need in rec["ingredients"].items():
                    self.raw_fish[k] -= need
                self.cooked[rec["id"]] += 1
                gx, gz = self.grill_pos
                gy = float(self.bottom_fn(gx, gz)) + 0.98
                slot = len(self.cooked_props) % 5
                self.cooked_props.append((rec["id"], (gx + (slot - 2) * 0.22, gy, gz - 0.65)))
                if len(self.cooked_props) > 8:
                    self.cooked_props.pop(0)
                self.announce(f"烹饪完成: {rec['name']}! (可在营地出售)", now)
                return rec["name"]
        self.announce("生鱼材料不足，先去海边钓鱼/捕鱼吧!", now)
        return None

    def deliver_or_sell(self, now=0.0):
        if not self.equipment_enabled:
            return False
        # m = self.current_mission()
        # if self.cooked.get(m["dish"], 0) >= m["need"]:
            # self.cooked[m["dish"]] -= m["need"]
            # self.coins += m["reward"]
            # self.completed_missions += 1
            # self.mission_index += 1
            # self.announce(f"完成【{m['title']}】! +{m['reward']} 金币!", now)
            # return True
        earned = 0
        for rec in RECIPES:
            cnt = self.cooked[rec["id"]]
            if cnt > 0:
                earned += cnt * rec["value"]
                self.cooked[rec["id"]] = 0
        if earned > 0:
            self.coins += earned
            self.announce(f"售出加工料理 +{earned} 金币!", now)
            return True
        for sp, cnt in list(self.raw_fish.items()):
            if cnt > 0:
                earned += cnt * SPECIES_INFO[sp]["price"]
                self.raw_fish[sp] = 0
        if earned > 0:
            self.coins += earned
            self.announce(f"售出生鱼 +{earned} 金币 (烤炉加工更值钱!)", now)
            return True
        self.announce("没有可出售的料理或渔获", now)
        return False

    # -- Contextual Station Interaction ----------------------------------
    def nearby_station(self, camera):
        if not self.equipment_enabled:
            return None, ""
        cx, cz = camera.x, camera.z
        stations = [
            ("grill", self.grill_pos, 2.8, "营地烤炉: 按 X 烹饪料理"),
            ("crate", self.crate_pos, 2.8, "弹药箱: 按 X 补给弹药 (20金)"),
            ("board", self.board_pos, 2.8, "收购处: 按 X 出售料理或渔获"),
            ("door", (self.cabin_pos[0] + 2.2 * self.cabin_scale[0], self.cabin_pos[1]), 2.6,
             "渔夫小屋门: 按 X " + ("关门" if self.door_open else "开门")),
        ]
        for key, (sx, sz), rad, prompt in stations:
            if math.hypot(cx - sx, cz - sz) <= rad:
                return key, prompt
        return None, ""

    def interact_nearby(self, camera, now=0.0):
        key, _ = self.nearby_station(camera)
        if key == "grill":
            self.cook_recipe(None, now)
            return True
        if key == "crate":
            self.buy_ammo(now)
            return True
        if key == "board":
            self.deliver_or_sell(now)
            return True
        if key == "door":
            self.door_open = not self.door_open
            self.announce("打开了渔夫小屋门" if self.door_open else "关闭了渔夫小屋门", now)
            return True
        return False

    # -- Simulation Tick -------------------------------------------------
    def step(self, dt, sim_time, now=0.0, player_cam=None, cam_state=None):
        dt = min(max(dt, 0.0), 0.1)
        if self.fire_cooldown > 0:
            self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        if self.recoil > 0:
            self.recoil = max(0.0, self.recoil - dt * 5.0)
        if self.banner_text and now > self.banner_until:
            self.banner_text = ""

        # Swimming/diving scares nearby fish & leaves surface ripples!
        if player_cam is not None and cam_state is not None:
            if cam_state.locomotion in ("swim", "dive") and cam_state.speed > 0.45:
                if not self.expanded_coast and sim_time - self._last_swim_ripple > 0.35:
                    self._last_swim_ripple = sim_time
                    self.ripples.append(Ripple(player_cam.x, player_cam.z, sim_time, strength=0.9))
                scared_any = False
                for fish in self.nearby_fish(player_cam.z, 6.8):
                    if not fish.alive:
                        continue
                    dx, dz = fish.x - player_cam.x, fish.z - player_cam.z
                    if dx * dx + dz * dz + (fish.y - player_cam.height)**2 < 6.8 * 6.8:
                        fish.scare(dx, dz, duration=2.8)
                        scared_any = True
                if scared_any and now - self._last_scare_msg > 4.5 and self.fishing.state == "idle":
                    self._last_scare_msg = now
                    self.announce("游泳水声惊走了周围的鱼群!", now)

        if self.equipment_enabled:
            self._step_fishing(dt, sim_time, now)
        self._step_schools(dt, sim_time, player_cam)
        if self.projectiles and self.equipment_enabled:
            self._step_projectiles(dt, sim_time, now)

        # Update particles & ripples
        alive_part = []
        for pt in self.particles:
            pt.age += dt
            if pt.age < pt.life:
                pt.x += pt.vx * dt
                pt.y += pt.vy * dt
                pt.z += pt.vz * dt
                pt.vy -= 5.0 * dt
                alive_part.append(pt)
        self.particles = alive_part[-80:]
        self.ripples = [r for r in self.ripples if 0.0 <= sim_time - r.born < 2.4][-16:]

    def _step_fishing(self, dt, sim_time, now):
        level = self.sea_level
        # Update fishing rod state machine (casting -> waiting -> qte / leaping)
        f = self.fishing
        if f.state == "casting":
            f.timer += dt
            u = min(1.0, f.timer / 0.48)
            sx, sy, sz = f.cast_start
            tx, ty, tz = f.cast_target
            f.bob_x = sx + (tx - sx) * u
            f.bob_z = sz + (tz - sz) * u
            f.bob_y = sy * (1.0 - u) + ty * u + 2.6 * u * (1.0 - u)
            if u >= 1.0:
                f.state = "waiting"
                f.timer = 0.0
                f.bob_y = level + 0.02
                self._spawn_splash(tx, level + 0.08, tz, count=8, color=(0.86, 0.96, 1.0))
                self.ripples.append(Ripple(tx, tz, sim_time, strength=1.1))
        elif f.state == "waiting":
            f.timer += dt
            f.bob_y = level + 0.03 + 0.035 * math.sin(sim_time * 4.5)
            if f.timer >= f.wait_duration:
                f.state = "qte"
                f.timer = 0.0
                f.hooked_species = self._pick_species_at(f.bob_x, f.bob_z)
                f.tension = 0.48
                f.progress = 0.0
                f.snap_risk = 0.0
                f.slack_risk = 0.0
                f.fish_thrashing = False
                f.thrash_timer = 1.4
                self._spawn_splash(f.bob_x, level + 0.10, f.bob_z, count=14, color=(0.95, 0.96, 0.85))
                self.ripples.append(Ripple(f.bob_x, f.bob_z, sim_time, strength=1.8))
                sp_name = SPECIES_INFO[f.hooked_species]["name"]
                self.announce(f"{sp_name} 咬钩了! 保持指针在绿区内收线!", now)
        elif f.state == "leaping":
            f.timer += dt
            f.leap_x += f.leap_vx * dt
            f.leap_y += f.leap_vy * dt
            f.leap_z += f.leap_vz * dt
            f.leap_vy -= 5.2 * dt
            landing = float(self.bottom_fn(f.leap_x, f.leap_z))
            if f.leap_y <= max(level, landing) or f.timer > 2.5:
                if landing < level and f.leap_y <= level and not f.leap_shot:
                    self._spawn_splash(f.leap_x, level+.05, f.leap_z, count=12, color=(.85, .97, 1.))
                    self.ripples.append(Ripple(f.leap_x, f.leap_z, sim_time, strength=1.5))
                if not f.leap_shot:
                    # Still landed normal 1x catch!
                    self.raw_fish[f.hooked_species] += 1
                    self.total_caught += 1
                    sp_name = SPECIES_INFO[f.hooked_species]["name"]
                    self.announce(f"成功钓获 {sp_name}! (已入背包)", now)
                f.state = "idle"
                self.weapon = "rod"

    def _step_projectiles(self, dt, sim_time, now):
        level = self.sea_level
        f = self.fishing
        # Update projectiles & check segment-vs-sphere hits against leaping fish + swimming fish
        alive_proj = []
        for p in self.projectiles:
            p.age += dt
            if p.age >= p.max_age:
                continue
            ox, oy, oz = p.x, p.y, p.z
            if oy > level:
                p.vy -= 4.2 * dt
            else:
                p.vx *= max(0.0, 1.0 - 0.55 * dt)
                p.vy *= max(0.0, 1.0 - 0.55 * dt)
                p.vz *= max(0.0, 1.0 - 0.55 * dt)
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.z += p.vz * dt

            if not p.crossed_water and oy >= level > p.y and self.bottom_fn(p.x, p.z) < level:
                p.crossed_water = True
                self._spawn_splash(p.x, level + 0.05, p.z, count=10, color=(0.82, 0.94, 0.98))
                self.ripples.append(Ripple(p.x, p.z, sim_time, strength=1.2))

            # Check hit against airborne leaping fish (How to Fish double-catch bonus!)
            if f.state == "leaping" and not f.leap_shot:
                if self._seg_sphere_hit(ox, oy, oz, p.x, p.y, p.z,
                                        f.leap_x, f.leap_y, f.leap_z, 1.05 + p.blast):
                    f.leap_shot = True
                    f.state = "idle"
                    self.raw_fish[f.hooked_species] += 2
                    self.total_caught += 2
                    self.coins += 25
                    self._spawn_splash(f.leap_x, f.leap_y, f.leap_z, count=20, color=(1.0, 0.86, 0.32))
                    sp_name = SPECIES_INFO[f.hooked_species]["name"]
                    self.announce(f"精准凌空击中 {sp_name}! 双倍渔获 +25 金币!", now)
                    self.weapon = "rod"
                    continue

            hit_fish = self._check_fish_hit(ox, oy, oz, p.x, p.y, p.z, p.blast, sim_time, now)
            bed = float(self.bottom_fn(p.x, p.z))
            if hit_fish:
                if p.blast > 0:
                    self._spawn_splash(p.x, p.y, p.z, count=18, color=(0.45, 0.95, 1.0))
                    if abs(p.y - level) < 1.5:
                        self.ripples.append(Ripple(p.x, p.z, sim_time, strength=2.2))
                else:
                    self._spawn_splash(p.x, p.y, p.z, count=8, color=(0.95, 0.95, 0.72))
                continue
            if p.y <= bed + 0.05:
                if p.blast > 0:
                    self._check_fish_hit(p.x, p.y, p.z, p.x, p.y, p.z, p.blast, sim_time, now)
                    self._spawn_splash(p.x, p.y + 0.2, p.z, count=16, color=(0.45, 0.95, 1.0))
                continue
            alive_proj.append(p)
        self.projectiles = alive_proj

    @staticmethod
    def _seg_sphere_hit(x0, y0, z0, x1, y1, z1, sx, sy, sz, rad):
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        seg2 = dx * dx + dy * dy + dz * dz
        t = max(0.0, min(1.0, ((sx - x0) * dx + (sy - y0) * dy + (sz - z0) * dz) / seg2)) if seg2 > 1e-8 else 0.0
        cx, cy, cz = x0 + t * dx, y0 + t * dy, z0 + t * dz
        return math.hypot(sx - cx, sy - cy, sz - cz) <= rad

    def _spawn_splash(self, x, y, z, count=8, color=(0.85, 0.95, 0.98)):
        for _ in range(count):
            ang = self._rng.uniform(0, math.tau)
            spd = self._rng.uniform(0.8, 3.2)
            self.particles.append(Particle(
                x, y, z,
                math.cos(ang) * spd, self._rng.uniform(1.0, 3.8), math.sin(ang) * spd,
                color=color, size=self._rng.uniform(0.06, 0.14),
                life=self._rng.uniform(0.35, 0.75),
            ))

    def _check_fish_hit(self, x0, y0, z0, x1, y1, z1, blast, sim_time, now):
        caught = []
        for f in self.nearby_fish(z0, abs(z1-z0) + blast + 2):
            if not f.alive:
                continue
            hit_r = SPECIES_INFO[f.species]["radius"] + 0.35 + blast
            if self._seg_sphere_hit(x0, y0, z0, x1, y1, z1, f.x, f.y, f.z, hit_r):
                f.alive = False
                f.respawn_at = sim_time + 12.0
                self.raw_fish[f.species] += 1
                self.total_caught += 1
                caught.append(f.species)
                if blast <= 0.0:
                    break
        if caught:
            names = [SPECIES_INFO[sp]["name"] for sp in caught]
            if len(names) == 1:
                self.announce(f"捕获 {names[0]}! (共 {self.total_caught} 条)", now)
            else:
                self.announce(f"一击捕获 {len(names)} 条鱼! ({', '.join(names[:2])}...)", now)
            return True
        return False

    # -- 3D Collision Detection (高级项 2: Boxes + Cylinders + Multi-Lobe Rocks + Walkable Tops) --
    def camp_colliders(self):
        """Return axis-aligned 3D solid boxes for cabin, porch railings, stairs, pier & camp stations."""
        cx, cz = self.cabin_pos
        gy = float(self.bottom_fn(cx, cz))
        pz = self.pier_z
        boxes = [
            # Cabin 4 walls (with front doorway gap cz-0.62 .. cz+0.62)
            (cx - 2.18, cx - 1.84, gy, gy + 2.85, cz - 1.96, cz + 1.96),
            (cx - 2.12, cx + 2.12, gy, gy + 2.85, cz - 1.98, cz - 1.68),
            (cx - 2.12, cx + 2.12, gy, gy + 2.85, cz + 1.68, cz + 1.98),
            (cx + 1.86, cx + 2.18, gy, gy + 2.85, cz - 1.96, cz - 0.62),
            (cx + 1.86, cx + 2.18, gy, gy + 2.85, cz + 0.62, cz + 1.96),
            # Front doorway header lintel & roof ceiling slab
            (cx + 1.86, cx + 2.18, gy + 2.16, gy + 2.85, cz - 0.64, cz + 0.64),
            (cx - 2.40, cx + 3.80, gy + 2.74, gy + 4.35, cz - 2.20, cz + 2.20),
            # Cabin floor & extended veranda porch deck (walkable top at gy + 0.22!)
            (cx - 2.20, cx + 3.48, gy - 0.12, gy + 0.22, cz - 2.08, cz + 2.08),
            # 3 front porch wooden stairs (step-up walkable!)
            (cx + 3.48, cx + 3.84, gy - 0.28, gy + 0.10, cz - 0.74, cz + 0.74),
            (cx + 3.84, cx + 4.16, gy - 0.46, gy - 0.08, cz - 0.74, cz + 0.74),
            (cx + 4.16, cx + 4.48, gy - 0.64, gy - 0.26, cz - 0.74, cz + 0.74),
            # Front & side porch railings (solid waist-high guardrails around veranda!)
            (cx + 3.22, cx + 3.44, gy + 0.18, gy + 1.12, cz - 2.00, cz - 0.76),
            (cx + 3.22, cx + 3.44, gy + 0.18, gy + 1.12, cz + 0.76, cz + 2.00),
            (cx + 2.02, cx + 3.44, gy + 0.18, gy + 1.12, cz - 2.02, cz - 1.82),
            (cx + 2.02, cx + 3.44, gy + 0.18, gy + 1.12, cz + 1.82, cz + 2.02),
            # Long 16.5m Wooden Pier deck (walkable top at y=0.58, solid underside ceiling at y=0.34!)
            (-7.25, 9.65, 0.34, 0.58, pz - 1.16, pz + 1.16),
            # Pier left-side rope railing (blocks walking off left rope edge)
            (-6.85, 9.45, 0.58, 1.12, pz - 1.12, pz - 0.94),
        ]
        if not self.door_open:
            boxes.append((cx + 1.90, cx + 2.18, gy + 0.18, gy + 2.18, cz - 0.64, cz + 0.64))
        if self.expanded_coast:
            sx, _, sz = self.cabin_scale
            cabin_boxes = boxes[:15] + boxes[17:]
            boxes = [(cx + (a - cx) * sx, cx + (b - cx) * sx, y0, y1,
                      cz + (c - cz) * sz, cz + (d - cz) * sz)
                     for a, b, y0, y1, c, d in cabin_boxes]
            # The landing and flat deck are a single continuous floor in resolve_move_3d.
            boxes.append((PIER_START + .48, PIER_START + PIER_LENGTH - .4, PIER_DECK, PIER_DECK + .54,
                          pz - 1.12, pz - .94))
        # Camp BBQ Grill, Fish-Prep Worktable, Ammo Crate & Mission Board
        gx, gz = self.grill_pos
        ggy = float(self.bottom_fn(gx, gz))
        boxes.append((gx - 0.52, gx + 0.52, ggy, ggy + 1.28, gz - 0.52, gz + 0.52))
        boxes.append((gx - 0.72, gx + 0.72, ggy, ggy + 0.92, gz - 1.42, gz - 0.68))
        ax, az = self.crate_pos
        ay = float(self.bottom_fn(ax, az))
        boxes.append((ax - 0.56, ax + 0.56, ay, ay + 0.78, az - 0.40, az + 0.40))
        bx, bz = self.board_pos
        by = float(self.bottom_fn(bx, bz))
        boxes.append((bx - 0.24, bx + 0.24, by, by + 2.30, bz - 0.72, bz + 0.72))
        return boxes

    def cylinder_colliders(self, ref_x, ref_z):
        """Return solid vertical cylinders (x, z, r, y0, y1) for trees, palms, pier pilings & porch posts."""
        cyls = []
        # 1. Porch support posts & fish barrel
        cx, cz = self.cabin_pos
        gy = float(self.bottom_fn(cx, cz))
        sx, _, sz = self.cabin_scale
        for pz_off in (-1.92, -0.78, 0.78, 1.92):
            cyls.append((cx + 3.32 * sx, cz + pz_off * sz, .12 * max(sx, sz), gy + .10, gy + 2.75))
        cyls.append((cx + 2.78 * sx, cz + 1.42 * sz, .30 * max(sx, sz), gy + .18, gy + .92))

        # 2. All 18 wooden pier pilings / mooring bollards along the 16.5m pier (solid above & underwater!)
        pz = self.pier_z
        from .desktop_coast import PIER_POSTS
        pile_positions = PIER_POSTS if self.expanded_coast else (-6.8, -4.8, -2.8, -0.8, 1.2, 3.2, 5.2, 7.2, 9.4)
        for px in pile_positions:
            for sgn in (-1.0, 1.0):
                low, high = (-11.8, PIER_DECK + .72) if self.expanded_coast else (-3.2, 1.30)
                cyls.append((px, pz + sgn * 1.02, 0.16, low, high))

        # 3. Tropical grove tree trunks near player (palms, banana clumps & inland banyan trees)
        for fx, fz, kind, fsc, _ in self.forest:
            if kind == "bush":
                continue
            if (fx - ref_x) ** 2 + (fz - ref_z) ** 2 > 14.0 ** 2:
                continue
            fy = float(self.bottom_fn(fx, fz))
            rad = (0.44 if kind == "broadleaf" else 0.32) * fsc
            h = (4.6 if kind == "broadleaf" else 5.8) * fsc
            cyls.append((fx, fz, rad, fy - 0.4, fy + h))

        # 4. Scattered mid/upper beach coconut palms near player (kept well back from wet sand!)
        from .handheld import palms as _palms_fn
        for px_p, pz_p, size in (() if self.expanded_coast else _palms_fn(ref_x, ref_z, 14)):
            if px_p > -14.0 or math.hypot(px_p - cx, pz_p - cz) < 5.6:
                continue
            py = float(self.bottom_fn(px_p, pz_p))
            sc = size / 11.5
            cyls.append((px_p, pz_p, 0.30 * sc, py - 0.4, py + 6.0 * sc))
        return cyls

    def rock_ellipsoids(self, ref_x, ref_z):
        """Return tight 3D ellipsoid colliders (cx, cy, cz, rx, ry, rz, yaw_rad) matching rock geometry."""
        ellips = []
        for rx_w, rz_w, rsc, ryaw_deg, rvar in self.rocks:
            if (rx_w - ref_x) ** 2 + (rz_w - ref_z) ** 2 > 16.0 ** 2:
                continue
            ry_w = float(self.bottom_fn(rx_w, rz_w)) - 0.35
            yaw_rad = math.radians(ryaw_deg)
            cy_r, sy_r = math.cos(yaw_rad), math.sin(yaw_rad)
            for (lx, ly, lz), (sx, sy, sz), _, _ in ROCK_LOBE_SPECS.get(rvar, ROCK_LOBE_SPECS[0]):
                # Rotate local lobe offset by rock yaw (+Y rotation matching Transform.matrix)
                wx = rx_w + (lx * cy_r + lz * sy_r) * rsc
                wz = rz_w + (-lx * sy_r + lz * cy_r) * rsc
                wy = ry_w + ly * rsc
                # Slightly conservative 0.92 factor matches mean rock hull radius cleanly
                ellips.append((wx, wy, wz, sx * rsc * 0.92, sy * rsc * 0.94, sz * rsc * 0.92, yaw_rad))
        return ellips

    @staticmethod
    def _ellipsoid_y_span(px, pz, ellip, pad_xz=0.0):
        """Return (y_bot, y_top) of an ellipsoid rock lobe at (px, pz), or None if outside."""
        cx, cy, cz, rx, ry, rz, yaw_rad = ellip
        dx, dz = px - cx, pz - cz
        c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)
        lx = dx * c + dz * s
        lz = -dx * s + dz * c
        erx = max(rx + pad_xz, 0.1)
        erz = max(rz + pad_xz, 0.1)
        u2 = (lx / erx) ** 2 + (lz / erz) ** 2
        if u2 >= 1.0:
            return None
        dy = ry * math.sqrt(max(0.0, 1.0 - u2))
        y_bot = max(cy - ry * 0.55, cy - dy)
        y_top = cy + dy
        return y_bot, y_top

    def _gather_all_boxes(self, scene=None):
        boxes = self.camp_colliders()
        if scene is not None:
            for obj in scene.objects:
                pos, _ = obj.world_positions()
                lo = pos.min(axis=0)
                hi = pos.max(axis=0)
                boxes.append((float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]),
                              float(lo[2]), float(hi[2])))
        return boxes

    def resolve_collision(self, old_x, old_z, new_x, new_z, cam_height, scene=None, radius=0.45):
        """Legacy 2D horizontal sliding collision wrapper (kept compatible with handheld & tests)."""
        if not self.collision_enabled:
            return new_x, new_z
        nx, _, nz, _, _ = self.resolve_move_3d(
            old_x, cam_height, old_z, new_x, cam_height, new_z,
            scene=scene, radius=radius, eye_height=1.25, head_clearance=0.25,
            max_step=0.55, swimming=False, horizontal_only=True,
        )
        return nx, nz

    def resolve_move_3d(self, old_x, old_eye_y, old_z, new_x, new_eye_y, new_z,
                        scene=None, radius=0.38, eye_height=1.55, head_clearance=0.24,
                        max_step=0.46, swimming=False, horizontal_only=False):
        """Full 3D collision resolution: horizontal sliding + step-up + walkable tops + ceilings.

        Returns `(x, eye_y, z, grounded, support_y)`.
        """
        if self.expanded_coast:
            from .desktop_coast import COAST_LIMIT, LAND_LIMIT, SEA_LIMIT
            new_x = min(max(new_x, LAND_LIMIT + radius), SEA_LIMIT - radius)
            new_z = min(max(new_z, -COAST_LIMIT + radius), COAST_LIMIT - radius)
        terrain_new = float(self.bottom_fn(new_x, new_z))
        if not self.collision_enabled:
            body_h = 0.42 if swimming else eye_height
            ey = max(new_eye_y, terrain_new + body_h)
            return new_x, ey, new_z, (ey <= terrain_new + body_h + 0.02), terrain_new

        boxes = self._gather_all_boxes(scene)
        cyls = self.cylinder_colliders(new_x, new_z)
        ellips = self.rock_ellipsoids(new_x, new_z)

        body_h = 0.36 if swimming else eye_height
        step_allow = 0.0 if swimming else max_step
        foot_y = old_eye_y - body_h
        head_y = old_eye_y + head_clearance

        def on_pier(px, pz, pad):
            return (self.expanded_coast and PIER_LANDING - pad <= px <= PIER_START + PIER_LENGTH + pad
                    and abs(pz - self.pier_z) <= 1.12 + pad)

        def blocked_xz(px, pz):
            if on_pier(px, pz, radius):
                deck = pier_height(px)
                if deck > foot_y + step_allow + .02 and deck - .24 < head_y - .02:
                    return True
            # 1. Axis-aligned solid boxes
            for x0, x1, y0, y1, z0, z1 in boxes:
                if (x0 - radius) <= px <= (x1 + radius) and (z0 - radius) <= pz <= (z1 + radius):
                    # Walkable low step or already standing above? Allow horizontal entry!
                    if y1 <= foot_y + step_allow + 0.02 or y0 >= head_y - 0.02:
                        continue
                    return True
            # 2. Cylindrical tree trunks, pier pilings & porch posts
            for cx, cz, cr, y0, y1 in cyls:
                if y1 <= foot_y + step_allow + 0.02 or y0 >= head_y - 0.02:
                    continue
                if (px - cx) ** 2 + (pz - cz) ** 2 < (cr + radius) ** 2:
                    return True
            # 3. Multi-lobe 3D coastal rocks & sea stacks
            for el in ellips:
                span = self._ellipsoid_y_span(px, pz, el, pad_xz=radius * 0.72)
                if span is None:
                    continue
                y0, y1 = span
                if y1 <= foot_y + step_allow + 0.05 or y0 >= head_y - 0.02:
                    continue
                return True
            return False

        # Horizontal resolution with axis sliding + gentle radial pushout for smooth tree/rock glancing
        rx, rz = new_x, new_z
        if blocked_xz(rx, rz):
            if not blocked_xz(new_x, old_z):
                rx, rz = new_x, old_z
            elif not blocked_xz(old_x, new_z):
                rx, rz = old_x, new_z
            else:
                rx, rz = old_x, old_z

        if horizontal_only:
            return rx, old_eye_y, rz, False, float(self.bottom_fn(rx, rz))

        # Vertical resolution at resolved (rx, rz): find highest walkable floor & lowest ceiling!
        support_y = float(self.bottom_fn(rx, rz))
        ceil_y = 1e6
        foot_pad = radius * 0.65
        if on_pier(rx, rz, foot_pad):
            deck = pier_height(rx)
            if deck <= foot_y + step_allow + .14:
                support_y = max(support_y, deck)
            elif deck - .24 >= head_y - .18:
                ceil_y = deck - .24

        for x0, x1, y0, y1, z0, z1 in boxes:
            if (x0 - foot_pad) <= rx <= (x1 + foot_pad) and (z0 - foot_pad) <= rz <= (z1 + foot_pad):
                if y1 <= foot_y + step_allow + 0.14:
                    if y1 > support_y:
                        support_y = y1
                elif y0 >= head_y - 0.18:
                    if y0 < ceil_y:
                        ceil_y = y0

        for cx, cz, cr, y0, y1 in cyls:
            if (rx - cx) ** 2 + (rz - cz) ** 2 <= (cr + foot_pad * 0.5) ** 2:
                if y1 <= foot_y + step_allow + 0.12 and y1 > support_y:
                    support_y = y1
                elif y0 >= head_y - 0.18 and y0 < ceil_y:
                    ceil_y = y0

        for el in ellips:
            span = self._ellipsoid_y_span(rx, rz, el, pad_xz=foot_pad * 0.65)
            if span is None:
                continue
            y0, y1 = span
            if y1 <= foot_y + step_allow + 0.22:
                if y1 > support_y:
                    support_y = y1
            elif y0 >= head_y - 0.18:
                if y0 < ceil_y:
                    ceil_y = y0

        # Apply ceiling & floor constraints cleanly
        ey = new_eye_y
        if ey + head_clearance > ceil_y:
            ey = ceil_y - head_clearance
        min_eye = support_y + body_h
        grounded = False
        if ey <= min_eye + 0.015:
            ey = min_eye
            grounded = True
        return rx, ey, rz, grounded, support_y

    # -- Build 3D RenderParts for GPU Renderer ---------------------------
    def world_parts(self, eye_cam, sim_time, palms_fn, include_viewmodel=True, player_cam=None, swimming=False):
        """Assemble all 3D world props, camp, forest, rocks, corals, fish, rod & weapon."""
        parts = []
        p_cam = player_cam if player_cam is not None else eye_cam

        # 1. Architectural Fisherman's Cabin
        cx, cz = self.cabin_pos
        parts.extend(build_cabin_parts(cx, cz, float(self.bottom_fn(cx, cz)), self.door_open))

        # 2. Wooden Pier
        plank_mat = Material(color=(0.56, 0.40, 0.24), roughness=0.78, texture="grain")
        post_mat = Material(color=(0.36, 0.26, 0.16), roughness=0.85)
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), plank_mat,
                                Transform((-2.2, 0.42, self.pier_z), (0, 0, 0), (8.6, 0.16, 2.2)), tag="pier"))
        for px in (-5.8, -3.2, -0.6, 1.8):
            for pz_off in (-0.95, 0.95):
                parts.append(RenderPart(_cached("pier_post", lambda: cylinder(0.11, 2.2, 8)), post_mat,
                                        Transform((px, -0.35, self.pier_z + pz_off)), tag="pier"))

        # 3. Camp Grill, Counter & Cooked Food
        gx, gz = self.grill_pos
        gy = float(self.bottom_fn(gx, gz))
        parts.append(RenderPart(_cached("grill_drum", lambda: cylinder(0.45, 0.72, 10)),
                                Material(color=(0.22, 0.24, 0.26), metallic=0.80, roughness=0.35),
                                Transform((gx, gy + 0.56, gz)), tag="grill"))
        parts.append(RenderPart(_cached("grill_coal", lambda: cylinder(0.38, 0.08, 10)),
                                Material(color=(1.0, 0.42, 0.10), roughness=0.5),
                                Transform((gx, gy + 0.94, gz)), emissive=0.95, tag="grill"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), plank_mat,
                                Transform((gx, gy + 0.45, gz - 0.95), (0, 0, 0), (1.3, 0.90, 0.65)), tag="table"))
        for rec_id, (fx, fy, fz) in self.cooked_props:
            rec = next(r for r in RECIPES if r["id"] == rec_id)
            parts.append(RenderPart(_cached("food_dish", lambda: cylinder(0.14, 0.09, 8)),
                                    Material(color=rec["color"], metallic=0.25, roughness=0.30),
                                    Transform((fx, fy, fz)), tag="food"))

        # 4. Ammo Crate & Mission Board
        ax, az = self.crate_pos
        ay = float(self.bottom_fn(ax, az))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)),
                                Material(color=(0.28, 0.44, 0.24), roughness=0.65, texture="stripes", texture_scale=3.0),
                                Transform((ax, ay + 0.40, az), (0, 12, 0), (1.05, 0.72, 0.70)), tag="crate"))
        parts.append(RenderPart(_cached("ammo_cyl", lambda: cylinder(0.08, 0.34, 8)),
                                Material(color=(0.88, 0.72, 0.24), metallic=0.90, roughness=0.20),
                                Transform((ax + 0.15, ay + 0.92, az)), tag="crate"))

        bx, bz = self.board_pos
        by = float(self.bottom_fn(bx, bz))
        parts.append(RenderPart(_cached("board_post", lambda: cylinder(0.08, 1.8, 6)), post_mat,
                                Transform((bx, by + 0.90, bz - 0.55)), tag="board"))
        parts.append(RenderPart(_cached("board_post", lambda: cylinder(0.08, 1.8, 6)), post_mat,
                                Transform((bx, by + 0.90, bz + 0.55)), tag="board"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)),
                                Material(color=(0.86, 0.80, 0.64), roughness=0.60, texture="checker", texture_scale=2.0),
                                Transform((bx, by + 1.48, bz), (0, 0, 0), (0.14, 0.92, 1.35)), tag="board"))
        parts.append(RenderPart(_cached("lantern", lambda: sphere(0.13, 5, 8)),
                                Material(color=(1.0, 0.86, 0.42), roughness=0.2),
                                Transform((bx + 0.18, by + 2.02, bz)), emissive=0.90, tag="board"))

        # 5. Coastal Rocks & Sea Stacks
        rock_mat = Material(color=(0.46, 0.48, 0.50), roughness=0.88, texture="grain", texture_scale=5.0)
        for rx, rz, rsc, ryaw, rvar in self.rocks:
            if (rx - eye_cam.x) ** 2 + (rz - eye_cam.z) ** 2 > 58.0 ** 2:
                continue
            ry = float(self.bottom_fn(rx, rz))
            parts.append(RenderPart(rock_cluster_mesh(rvar), rock_mat,
                                    Transform((rx, ry - 0.35, rz), (0, ryaw, 0), (rsc, rsc, rsc)), tag="rock"))

        # 6. Inland Tropical Forest (Palm Grove + Broadleaf + Banana/Pine + Bushes)
        f_trunk, f_canopy = forest_broadleaf_meshes()
        p_trunk, p_needles = pine_tree_meshes()
        trunk_m, crown_m = palm_tree_meshes()
        bush_m = bush_mesh()
        bark_mat = Material(color=(0.44, 0.31, 0.20), roughness=0.86, texture="grain", texture_scale=4.0)
        leaf_mat = Material(color=(0.20, 0.52, 0.24), roughness=0.72)
        pine_mat = Material(color=(0.15, 0.42, 0.22), roughness=0.76)
        bush_mat = Material(color=(0.26, 0.58, 0.26), roughness=0.74)
        trunk_mat = Material(color=(0.56, 0.40, 0.26), roughness=0.82, texture="grain", texture_scale=4.0)
        crown_mat = Material(color=(0.24, 0.56, 0.28), roughness=0.68)
        for fx, fz, kind, fsc, fyaw in self.forest:
            if (fx - eye_cam.x) ** 2 + (fz - eye_cam.z) ** 2 > 54.0 ** 2:
                continue
            fy = float(self.bottom_fn(fx, fz))
            tr = Transform((fx, fy - 0.12, fz), (0, fyaw, 0), (fsc, fsc, fsc))
            if kind == "palm_grove":
                parts.append(RenderPart(trunk_m, trunk_mat, tr, tag="palm"))
                parts.append(RenderPart(crown_m, crown_mat, tr, tag="palm"))
            elif kind == "broadleaf":
                parts.append(RenderPart(f_trunk, bark_mat, tr, tag="forest"))
                parts.append(RenderPart(f_canopy, leaf_mat, tr, tag="forest"))
            elif kind == "pine":
                parts.append(RenderPart(p_trunk, bark_mat, tr, tag="forest"))
                parts.append(RenderPart(p_needles, pine_mat, tr, tag="forest"))
            else:
                parts.append(RenderPart(bush_m, bush_mat, tr, tag="forest", cast_shadow=False))

        # 7. Coastal Palm Trees
        for px, pz, size in palms_fn(eye_cam.x, eye_cam.z, 46):
            if px > -14.0 or math.hypot(px - cx, pz - cz) < 5.6:
                continue
            py = float(self.bottom_fn(px, pz))
            sc = size / 11.5
            yaw_deg = ((int(abs(px * 13 + pz * 7)) % 12) * 30)
            tr = Transform((px, py - 0.15, pz), (0, yaw_deg, 0), (sc, sc, sc))
            parts.append(RenderPart(trunk_m, trunk_mat, tr, tag="palm"))
            parts.append(RenderPart(crown_m, crown_mat, tr, tag="palm"))

        # 8. Underwater Coral Reefs
        for rx, rz, rvar, rsc, ryaw, rcol in self.corals:
            if (rx - eye_cam.x) ** 2 + (rz - eye_cam.z) ** 2 > 34.0 ** 2:
                continue
            ry = float(self.bottom_fn(rx, rz))
            parts.append(RenderPart(
                coral_mesh(rvar), Material(color=rcol, roughness=0.62),
                Transform((rx, ry - 0.05, rz), (0, ryaw, 0), (rsc, rsc, rsc)),
                emissive=0.10, tag="coral", cast_shadow=False,
            ))

        # 9. 3D Swimming Fish Schools
        for fish in self.fish:
            if not fish.alive:
                continue
            if (fish.x - eye_cam.x) ** 2 + (fish.z - eye_cam.z) ** 2 > 34.0 ** 2:
                continue
            info = SPECIES_INFO[fish.species]
            wag_rate = 16.0 if fish.flee_timer > 0 else 7.5
            wag = math.sin(sim_time * wag_rate + fish.phase) * (15.0 if fish.flee_timer > 0 else 8.0)
            mat = Material(
                color=info["color"], metallic=info["metallic"], roughness=info["roughness"],
                texture="stripes" if fish.species in ("butterflyfish", "mackerel") else "plain",
                texture_scale=4.0,
            )
            em = 0.42 if fish.species == "moon_jelly" else 0.0
            parts.append(RenderPart(
                fish_mesh(fish.species), mat,
                Transform((fish.x, fish.y, fish.z), (0.0, math.degrees(fish.yaw) + wag, 0.0)),
                emissive=em, tag="fish", cast_shadow=(fish.y > -2.5),
            ))

        # 10. Airborne Leaping Fish (How to Fish shoot-bonus target!)
        f = self.fishing
        if f.state == "leaping" and not f.leap_shot:
            info = SPECIES_INFO[f.hooked_species]
            spin = f.timer * 320.0
            parts.append(RenderPart(
                fish_mesh(f.hooked_species),
                Material(color=info["color"], metallic=0.6, roughness=0.2),
                Transform((f.leap_x, f.leap_y, f.leap_z), (spin * 0.4, spin, 0.0), (1.45, 1.45, 1.45)),
                emissive=0.45, tag="leaping_fish", cast_shadow=True,
            ))

        # 11. Active Projectiles & Splash/Bubble Particles
        bolt_m = _cached("proj_bolt", lambda: _transform_mesh(cylinder(0.032, 0.55, 6), rot=(90, 0, 0)))
        for p in self.projectiles:
            pyaw = math.degrees(math.atan2(p.vx, p.vz))
            ph = math.hypot(p.vx, p.vz) or 1e-4
            ppitch = -math.degrees(math.atan2(p.vy, ph))
            col = (0.35, 0.95, 1.0) if p.blast > 0 else (1.0, 0.85, 0.30)
            parts.append(RenderPart(
                bolt_m, Material(color=col, metallic=0.8, roughness=0.2),
                Transform((p.x, p.y, p.z), (ppitch, pyaw, 0.0)),
                emissive=0.75, tag="projectile", cast_shadow=False,
            ))

        drop_m = _cached("particle_sph", lambda: sphere(0.5, rings=4, segments=6))
        for pt in self.particles:
            s = pt.size * (1.0 - 0.5 * pt.age / pt.life)
            parts.append(RenderPart(
                drop_m, Material(color=pt.color, roughness=0.3),
                Transform((pt.x, pt.y, pt.z), (0, 0, 0), (s, s, s)),
                emissive=0.35, tag="particle", cast_shadow=False,
            ))

        # 12. Held Tool: Bending 3D Fishing Rod (+ Line & Bobber) OR First-Person Fish-Gun!
        cy, sy = math.cos(p_cam.yaw), math.sin(p_cam.yaw)
        cp, sp = math.cos(p_cam.pitch), math.sin(p_cam.pitch)
        right = np.array([cy, 0.0, -sy], np.float32)
        fwd = np.array([sy * cp, sp, cy * cp], np.float32)
        up = np.array([-sy * sp, cp, -cy * sp], np.float32)

        show_rod = (self.weapon == "rod" or f.state in ("casting", "waiting", "qte")) and (not swimming or f.state != "idle")
        if show_rod and self.enabled:
            if include_viewmodel:
                rod_origin = (np.array([eye_cam.x, eye_cam.height, eye_cam.z], np.float32)
                              + right * 0.32 + up * (-0.34 + math.sin(sim_time * 2.5) * 0.01) + fwd * 0.52)
            else:
                # Held in character's hands in 3rd-person!
                h_fwd = np.array([sy, 0.0, cy], np.float32)
                rod_origin = np.array([p_cam.x, p_cam.height - 0.35, p_cam.z], np.float32) + right * 0.20 + h_fwd * 0.42
                fwd = h_fwd
                up = np.array([0.0, 1.0, 0.0], np.float32)

            cast_ang = 0.25
            bend = 0.05
            if f.state == "casting":
                # Whip back then snap forward
                u = min(1.0, f.timer / 0.48)
                cast_ang = 1.05 - 1.25 * u
                bend = 0.30 * math.sin(u * math.pi)
            elif f.state == "waiting":
                cast_ang = 0.18 + 0.04 * math.sin(sim_time * 3.0)
                bend = 0.14
            elif f.state == "qte":
                # Pulling sticks back raises rod & bends tip strongly!
                cast_ang = 0.28 + 0.38 * f.hand_pull
                bend = 0.22 + 0.78 * f.tension

            rod_parts, tip_pos = build_fishing_rod_parts(rod_origin, right, up, fwd, bend=bend, cast_pitch=cast_ang)
            parts.extend(rod_parts)

            if f.state in ("casting", "waiting", "qte"):
                bob_p = np.array([f.bob_x, f.bob_y, f.bob_z], np.float32)
                parts.extend(build_fishing_line_parts(tip_pos, bob_p, tension=f.tension if f.state == "qte" else 0.25))
                # Red-and-white 3D floating bobber!
                parts.append(RenderPart(
                    _cached("bob_top", lambda: sphere(0.11, rings=5, segments=8)),
                    Material(color=(0.95, 0.20, 0.18), roughness=0.25),
                    Transform((f.bob_x, f.bob_y + 0.05, f.bob_z)), emissive=0.35, tag="bobber", cast_shadow=False,
                ))
                parts.append(RenderPart(
                    _cached("bob_bot", lambda: sphere(0.10, rings=5, segments=8)),
                    Material(color=(0.96, 0.96, 0.94), roughness=0.30),
                    Transform((f.bob_x, f.bob_y - 0.04, f.bob_z)), emissive=0.15, tag="bobber", cast_shadow=False,
                ))
        elif include_viewmodel and self.enabled and self.equipment_enabled and self.weapon != "rod":
            recoil_back = self.recoil * 0.14
            bob_y = math.sin(sim_time * 3.0) * 0.012
            origin = (np.array([eye_cam.x, eye_cam.height, eye_cam.z], np.float32)
                      + right * 0.30 + up * (-0.30 + bob_y) + fwd * (0.68 - recoil_back))
            pitch_deg = -math.degrees(eye_cam.pitch) - self.recoil * 8.0
            yaw_deg = math.degrees(eye_cam.yaw)
            for wm, wmat in weapon_parts(self.weapon):
                parts.append(RenderPart(
                    wm, wmat,
                    Transform((float(origin[0]), float(origin[1]), float(origin[2])),
                              (pitch_deg, yaw_deg, 0.0), (0.55, 0.55, 0.55)),
                    tag="viewmodel", cast_shadow=False,
                ))

        return parts
