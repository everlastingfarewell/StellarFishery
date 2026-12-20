"""How to Fish 3D gameplay, low-poly procedural assets, coastal camp & collision.

Builds all world structures (architectural cabin with walls/door/windows, pier,
camp grill, ammo crate, mission board), 3D palm trees, 3D swimming fish schools,
low-poly weapons, food items, ballistic fish hunting, food processing, mission
orders, shop upgrades, and 3D AABB/cylinder sliding collision detection.
"""
from dataclasses import dataclass, field
import math
import random

import numpy as np

from .scene import Material, Mesh, SceneObject, Transform, cone, cube, cylinder, frustum, prism, sphere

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
    transform: Transform = field(default_factory=Transform)
    emissive: float = 0.0
    tag: str = ""
    cast_shadow: bool = True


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
            # Two-segment arching frond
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


def weapon_parts(weapon_id: str):
    """Low-poly 3D gun/harpoon meshes in weapon-local space (+Z forward)."""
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
    # Default: Harpoon Gun
    return [
        (_cached("w_hp_stock", lambda: _transform_mesh(cube(1.0), (0, -0.04, -0.15), scale=(0.08, 0.10, 0.44))),
         Material(color=(0.62, 0.42, 0.24), roughness=0.70, texture="grain")),
        (_cached("w_hp_rail", lambda: _transform_mesh(cylinder(0.028, 0.66, 8), (0, 0.03, 0.24), rot=(90, 0, 0))),
         Material(color=(0.55, 0.60, 0.64), metallic=0.85, roughness=0.25)),
        (_cached("w_hp_tip", lambda: _transform_mesh(cone(0.045, 0.20, 6), (0, 0.03, 0.66), rot=(90, 0, 0))),
         Material(color=(0.90, 0.74, 0.28), metallic=0.92, roughness=0.18)),
    ]


def build_cabin_parts(cx, cz, ground_y, door_open=False):
    """Architectural fisherman's cabin with walls, framed windows, hinged door & roof (高级项7)."""
    parts = []
    wall_mat = Material(color=(0.74, 0.56, 0.38), roughness=0.75, texture="grain", texture_scale=3.0)
    roof_mat = Material(color=(0.68, 0.26, 0.22), roughness=0.65, texture="stripes", texture_scale=6.0)
    frame_mat = Material(color=(0.38, 0.26, 0.16), roughness=0.70)
    glass_mat = Material(color=(0.45, 0.78, 0.92), metallic=0.75, roughness=0.10)
    door_mat = Material(color=(0.52, 0.32, 0.18), roughness=0.68, texture="grain")
    base_y = ground_y

    # Floor deck
    parts.append(RenderPart(
        _cached("cab_floor", lambda: cube(1.0)), frame_mat,
        Transform((cx, base_y + 0.10, cz), (0, 0, 0), (4.4, 0.20, 4.0)), tag="cabin"
    ))
    # Back wall (-X)
    parts.append(RenderPart(
        _cached("cab_box", lambda: cube(1.0)), wall_mat,
        Transform((cx - 2.0, base_y + 1.45, cz), (0, 0, 0), (0.24, 2.5, 3.8)), tag="cabin"
    ))
    # Side walls (-Z, +Z) split around glass windows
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
        # Glass window pane + wood mullions
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), glass_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (1.16, 0.92, 0.08)),
                                emissive=0.18, tag="cabin_window"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), frame_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (0.08, 0.94, 0.16)), tag="cabin"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), frame_mat,
                                Transform((cx, base_y + 1.52, wz), (0, 0, 0), (1.18, 0.08, 0.16)), tag="cabin"))

    # Front wall (+X, facing the ocean) with doorway opening!
    fx = cx + 2.0
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 1.45, cz - 1.25), (0, 0, 0), (0.24, 2.5, 1.3)), tag="cabin"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 1.45, cz + 1.25), (0, 0, 0), (0.24, 2.5, 1.3)), tag="cabin"))
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), wall_mat,
                            Transform((fx, base_y + 2.40, cz), (0, 0, 0), (0.24, 0.62, 1.2)), tag="cabin"))

    # Hinged wooden door + brass knob (swings open 82 deg when door_open=True!)
    if door_open:
        door_pos = (fx + 0.56, base_y + 1.14, cz - 0.54)
        door_rot = (0, 82, 0)
    else:
        door_pos = (fx + 0.04, base_y + 1.14, cz)
        door_rot = (0, 0, 0)
    parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), door_mat,
                            Transform(door_pos, door_rot, (0.12, 1.92, 1.14)), tag="cabin_door"))

    # Pitched gable roof + chimney
    parts.append(RenderPart(
        _cached("cab_roof", lambda: frustum(4, 3.6, 0.45, 1.35)), roof_mat,
        Transform((cx, base_y + 3.35, cz), (0, 45, 0), (1.05, 1.0, 0.96)), tag="cabin_roof"
    ))
    parts.append(RenderPart(
        _cached("cab_box", lambda: cube(1.0)), Material(color=(0.45, 0.42, 0.40), roughness=0.85),
        Transform((cx - 0.9, base_y + 3.85, cz + 0.8), (0, 0, 0), (0.48, 1.1, 0.48)), tag="cabin"
    ))
    return parts


# --------------------------------------------------------------------------
# Fish, Weapons, Recipes, Missions (How to Fish core loop)
# --------------------------------------------------------------------------
SPECIES_INFO = {
    "silverside":    {"name": "银汉鱼",   "price": 15, "radius": 0.42, "color": (0.72, 0.85, 0.86), "metallic": 0.45, "roughness": 0.25},
    "butterflyfish": {"name": "热带蝴蝶鱼", "price": 30, "radius": 0.48, "color": (0.96, 0.78, 0.24), "metallic": 0.15, "roughness": 0.35},
    "stingray":      {"name": "魔鬼鳐",   "price": 55, "radius": 0.75, "color": (0.52, 0.48, 0.40), "metallic": 0.10, "roughness": 0.55},
    "mackerel":      {"name": "青花鲭鱼", "price": 45, "radius": 0.52, "color": (0.34, 0.62, 0.72), "metallic": 0.55, "roughness": 0.22},
    "moon_jelly":    {"name": "海月水母", "price": 70, "radius": 0.56, "color": (0.78, 0.66, 0.96), "metallic": 0.20, "roughness": 0.15},
}

WEAPONS = {
    "harpoon": {"name": "鱼叉枪",     "cost": 0,   "pellets": 1, "spread": 0.0,   "speed": 26.0, "blast": 0.0, "ammo_use": 1},
    "scatter": {"name": "散弹鱼枪",   "cost": 80,  "pellets": 5, "spread": 0.085, "speed": 24.0, "blast": 0.0, "ammo_use": 1},
    "shock":   {"name": "震荡鱼雷枪", "cost": 160, "pellets": 1, "spread": 0.0,   "speed": 18.0, "blast": 2.8, "ammo_use": 2},
}

RECIPES = [
    {"id": "grilled_silver", "name": "烤银汉鱼",   "ingredients": {"silverside": 2},                   "value": 45,  "color": (0.86, 0.56, 0.26)},
    {"id": "pan_butterfly",  "name": "香煎蝴蝶鱼", "ingredients": {"butterflyfish": 1, "silverside": 1}, "value": 75,  "color": (0.95, 0.74, 0.24)},
    {"id": "canned_fish",    "name": "黄金鱼罐头", "ingredients": {"mackerel": 1, "butterflyfish": 1},  "value": 120, "color": (0.88, 0.72, 0.22)},
    {"id": "deep_sashimi",   "name": "深海刺身拼盘", "ingredients": {"stingray": 1, "moon_jelly": 1},   "value": 210, "color": (0.94, 0.52, 0.58)},
]

MISSIONS = [
    {"title": "新手烤鱼单",   "dish": "grilled_silver", "need": 1, "reward": 60},
    {"title": "码头夜宵单",   "dish": "pan_butterfly",  "need": 1, "reward": 100},
    {"title": "远洋罐头补给", "dish": "canned_fish",    "need": 1, "reward": 160},
    {"title": "星际宴会拼盘", "dish": "deep_sashimi",   "need": 1, "reward": 280},
]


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

    def update(self, t, bottom_fn):
        if not self.alive:
            if t >= self.respawn_at:
                self.alive = True
            else:
                return
        a = self.phase + t * self.speed
        self.x = self.anchor_x + self.radius_x * math.sin(a)
        self.z = self.anchor_z + self.radius_z * math.cos(a)
        dx = self.radius_x * math.cos(a) * self.speed
        dz = -self.radius_z * math.sin(a) * self.speed
        self.yaw = math.atan2(dx, dz)
        bed = float(bottom_fn(self.x, self.z))
        bob = 0.16 * math.sin(a * 2.1 + self.phase)
        self.y = min(-0.32, max(bed + 0.35, self.depth_y + bob))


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
    """How to Fish gameplay state, coastal camp stations and 3D collision."""

    def __init__(self, bottom_fn):
        self.bottom_fn = bottom_fn
        self.enabled = True
        self.collision_enabled = True
        self.coins = 50
        self.ammo = 16
        self.weapon = "harpoon"
        self.unlocked = ["harpoon"]
        self.raw_fish = {k: 0 for k in SPECIES_INFO}
        self.cooked = {r["id"]: 0 for r in RECIPES}
        self.mission_index = 0
        self.completed_missions = 0
        self.total_caught = 0
        self.door_open = False
        self.fire_cooldown = 0.0
        self.recoil = 0.0
        self.projectiles = []
        self.particles = []
        self.ripples = []
        self.cooked_props = []      # (recipe_id, (x, y, z)) displayed at camp table
        self.banner_text = ""
        self.banner_until = 0.0
        self._rng = random.Random(2026)

        # Coastal camp coordinates on beach & shore
        self.cabin_pos = (-15.0, -10.0)
        self.grill_pos = (-8.8, -9.2)
        self.crate_pos = (-8.8, -12.6)
        self.board_pos = (-8.8, -6.2)
        self.pier_z = -12.0

        # Populate rich 3D fish schools near pier, shallow cove, mid-shelf and deep sea
        self.fish = self._spawn_fish_population()

    def _spawn_fish_population(self):
        rng = random.Random(777)
        school = []
        zones = [
            # Nearshore silversides right around the pier & shallow cove (easy starter targets!)
            ("silverside", 1.5, 6.5, -20.0, 4.0, -0.55, 16),
            # Mid-shelf butterflyfish
            ("butterflyfish", 6.0, 15.0, -24.0, 8.0, -1.6, 12),
            # Seabed stingrays
            ("stingray", 7.0, 18.0, -22.0, 6.0, -3.5, 5),
            # Offshore mackerel
            ("mackerel", 11.0, 22.0, -24.0, 10.0, -2.0, 10),
            # Deep moon jellies
            ("moon_jelly", 15.0, 26.0, -22.0, 8.0, -3.0, 6),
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
                f.update(0.0, self.bottom_fn)
                school.append(f)
        return school

    def announce(self, msg, now=0.0):
        self.banner_text = msg
        self.banner_until = now + 3.2

    def current_mission(self):
        return MISSIONS[self.mission_index % len(MISSIONS)]

    def mission_summary(self):
        m = self.current_mission()
        dish_name = next(r["name"] for r in RECIPES if r["id"] == m["dish"])
        have = self.cooked.get(m["dish"], 0)
        return f"任务:{m['title']} ({dish_name} {have}/{m['need']}, 奖{m['reward']}金)"

    def raw_summary(self):
        parts = [f"{SPECIES_INFO[k]['name']}×{v}" for k, v in self.raw_fish.items() if v > 0]
        return " ".join(parts) if parts else "空"

    def cooked_summary(self):
        parts = [f"{r['name']}×{self.cooked[r['id']]}" for r in RECIPES if self.cooked[r["id"]] > 0]
        return " ".join(parts) if parts else "空"

    # -- Weapon & Shooting -----------------------------------------------
    def cycle_weapon(self, now=0.0):
        idx = self.unlocked.index(self.weapon)
        self.weapon = self.unlocked[(idx + 1) % len(self.unlocked)]
        self.announce(f"切换武器: {WEAPONS[self.weapon]['name']}", now)
        return self.weapon

    def buy_ammo(self, now=0.0):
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
        spec = WEAPONS[weapon_id]
        if weapon_id in self.unlocked:
            self.weapon = weapon_id
            self.announce(f"已装备 {spec['name']}", now)
            return True
        if self.coins < spec["cost"]:
            self.announce(f"金币不足: 解锁 {spec['name']} 需 {spec['cost']} 金", now)
            return False
        self.coins -= spec["cost"]
        self.unlocked.append(weapon_id)
        self.weapon = weapon_id
        self.announce(f"解锁并装备 {spec['name']}!", now)
        return True

    def fire(self, camera, now=0.0):
        if self.fire_cooldown > 0.0:
            return False
        spec = WEAPONS[self.weapon]
        if self.ammo < spec["ammo_use"]:
            self.announce("弹药不足! 去营地弹药箱或菜单补给", now)
            return False
        self.ammo -= spec["ammo_use"]
        self.fire_cooldown = 0.24 if self.weapon != "shock" else 0.45
        self.recoil = 1.0

        # Aim vector matches screen center (y = 0.50 * H -> ray_down = +0.1968)
        cy, sy = math.cos(camera.yaw), math.sin(camera.yaw)
        cp, sp = math.cos(camera.pitch), math.sin(camera.pitch)
        rd = 0.1968
        fwd_h = cp + rd * sp
        dy = sp - rd * cp
        dx = fwd_h * sy
        dz = fwd_h * cy
        dlen = math.hypot(dx, dy, dz) or 1.0
        dx, dy, dz = dx / dlen, dy / dlen, dz / dlen

        # Spawn slightly right & below camera like a held barrel
        ox = camera.x + cy * 0.22 + dx * 0.65
        oy = camera.height - 0.14 + dy * 0.65
        oz = camera.z - sy * 0.22 + dz * 0.65

        for _ in range(spec["pellets"]):
            sp_r = spec["spread"]
            jx = self._rng.uniform(-sp_r, sp_r)
            jy = self._rng.uniform(-sp_r * 0.7, sp_r * 0.7)
            jz = self._rng.uniform(-sp_r, sp_r)
            vx = dx + jx
            vy = dy + jy
            vz = dz + jz
            vlen = math.hypot(vx, vy, vz) or 1.0
            spd = spec["speed"]
            self.projectiles.append(Projectile(
                ox, oy, oz, vx / vlen * spd, vy / vlen * spd, vz / vlen * spd,
                blast=spec["blast"], weapon=self.weapon, crossed_water=(oy < 0),
            ))
        return True

    # -- Cooking & Missions ----------------------------------------------
    def cook_recipe(self, recipe_id=None, now=0.0):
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
                self.announce(f"烹饪完成: {rec['name']}! (可交任务或出售)", now)
                return rec["name"]
        self.announce("生鱼材料不足，先去海里捕鱼吧!", now)
        return None

    def deliver_or_sell(self, now=0.0):
        m = self.current_mission()
        if self.cooked.get(m["dish"], 0) >= m["need"]:
            self.cooked[m["dish"]] -= m["need"]
            self.coins += m["reward"]
            self.completed_missions += 1
            self.mission_index += 1
            self.announce(f"完成【{m['title']}】! +{m['reward']} 金币!", now)
            return True
        # Otherwise sell any cooked food or raw fish for coins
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
            self.announce(f"售出生鱼 +{earned} 金币 (加工后更值钱!)", now)
            return True
        self.announce("没有可交付的料理或渔获", now)
        return False

    # -- Contextual station interaction ----------------------------------
    def nearby_station(self, camera):
        cx, cz = camera.x, camera.z
        stations = [
            ("grill", self.grill_pos, 2.8, "营地烤炉: 按 X 烹饪料理"),
            ("crate", self.crate_pos, 2.8, "弹药箱: 按 X 补给弹药 (20金)"),
            ("board", self.board_pos, 2.8, "任务板: 按 X 交任务/卖鱼"),
            ("door", (self.cabin_pos[0] + 2.2, self.cabin_pos[1]), 2.6,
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

    # -- Simulation tick -------------------------------------------------
    def step(self, dt, sim_time, now=0.0):
        dt = min(max(dt, 0.0), 0.1)
        if self.fire_cooldown > 0:
            self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        if self.recoil > 0:
            self.recoil = max(0.0, self.recoil - dt * 5.0)
        if self.banner_text and now > self.banner_until:
            self.banner_text = ""

        # Update 3D fish swimming
        for f in self.fish:
            f.update(sim_time, self.bottom_fn)

        # Update projectiles & check segment-vs-sphere hits against fish
        alive_proj = []
        for p in self.projectiles:
            p.age += dt
            if p.age >= p.max_age:
                continue
            ox, oy, oz = p.x, p.y, p.z
            # Slight gravity above water, hydrodynamic drag underwater
            if oy > 0.0:
                p.vy -= 4.2 * dt
            else:
                p.vx *= max(0.0, 1.0 - 0.55 * dt)
                p.vy *= max(0.0, 1.0 - 0.55 * dt)
                p.vz *= max(0.0, 1.0 - 0.55 * dt)
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.z += p.vz * dt

            # Water surface entry splash!
            if not p.crossed_water and oy >= 0.0 and p.y < 0.0:
                p.crossed_water = True
                self._spawn_splash(p.x, 0.05, p.z, count=10, color=(0.82, 0.94, 0.98))
                self.ripples.append(Ripple(p.x, p.z, sim_time, strength=1.2))

            hit_fish = self._check_fish_hit(ox, oy, oz, p.x, p.y, p.z, p.blast, sim_time, now)
            bed = float(self.bottom_fn(p.x, p.z))
            if hit_fish:
                if p.blast > 0:
                    self._spawn_splash(p.x, p.y, p.z, count=18, color=(0.45, 0.95, 1.0))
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
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        seg2 = dx * dx + dy * dy + dz * dz
        caught = []
        for f in self.fish:
            if not f.alive:
                continue
            if seg2 > 1e-8:
                t = max(0.0, min(1.0, ((f.x - x0) * dx + (f.y - y0) * dy + (f.z - z0) * dz) / seg2))
            else:
                t = 0.0
            cx, cy, cz = x0 + t * dx, y0 + t * dy, z0 + t * dz
            dist = math.hypot(f.x - cx, f.y - cy, f.z - cz)
            hit_r = SPECIES_INFO[f.species]["radius"] + 0.35 + blast
            if dist <= hit_r:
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

    # -- 3D Collision Detection (高级项 2) -------------------------------
    def camp_colliders(self):
        """Return list of (xmin, xmax, ymin, ymax, zmin, zmax) AABB colliders."""
        cx, cz = self.cabin_pos
        gy = float(self.bottom_fn(cx, cz))
        boxes = [
            # Cabin back, side, and front walls (doorway gap stays passable when door_open!)
            (cx - 2.25, cx - 1.75, gy, gy + 3.0, cz - 2.0, cz + 2.0),
            (cx - 2.2, cx + 2.2, gy, gy + 3.0, cz - 2.05, cz - 1.60),
            (cx - 2.2, cx + 2.2, gy, gy + 3.0, cz + 1.60, cz + 2.05),
            (cx + 1.75, cx + 2.25, gy, gy + 3.0, cz - 2.0, cz - 0.62),
            (cx + 1.75, cx + 2.25, gy, gy + 3.0, cz + 0.62, cz + 2.0),
        ]
        if not self.door_open:
            boxes.append((cx + 1.75, cx + 2.25, gy, gy + 2.5, cz - 0.65, cz + 0.65))
        # Camp stations
        for (sx, sz), half in ((self.grill_pos, 0.55), (self.crate_pos, 0.60), (self.board_pos, 0.50)):
            sy = float(self.bottom_fn(sx, sz))
            boxes.append((sx - half, sx + half, sy, sy + 2.0, sz - half, sz + half))
        return boxes

    def resolve_collision(self, old_x, old_z, new_x, new_z, cam_height, scene=None, radius=0.45):
        """Real-time sliding AABB collision against all 3D scene objects & camp structures."""
        if not self.collision_enabled:
            return new_x, new_z
        boxes = self.camp_colliders()
        if scene is not None:
            for obj in scene.objects:
                pos, _ = obj.world_positions()
                lo = pos.min(axis=0)
                hi = pos.max(axis=0)
                boxes.append((float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]),
                              float(lo[2]), float(hi[2])))

        def blocked(px, pz):
            # Player body spans roughly [cam_height - 1.5, cam_height + 0.2]
            py_lo, py_hi = cam_height - 1.5, cam_height + 0.25
            for x0, x1, y0, y1, z0, z1 in boxes:
                if py_hi < y0 or py_lo > y1:
                    continue
                if (x0 - radius) <= px <= (x1 + radius) and (z0 - radius) <= pz <= (z1 + radius):
                    return True
            return False

        if not blocked(new_x, new_z):
            return new_x, new_z
        # Slide independently along X or Z
        if not blocked(new_x, old_z):
            return new_x, old_z
        if not blocked(old_x, new_z):
            return old_x, new_z
        return old_x, old_z

    # -- Build 3D RenderParts for GPU Renderer ---------------------------
    def world_parts(self, camera, sim_time, palms_fn, include_viewmodel=True):
        """Assemble all 3D world props, camp, cabin, palms, fish, bolts & weapon."""
        parts = []

        # 1. Architectural Fisherman's Cabin (walls, windows, hinged door, roof)
        cx, cz = self.cabin_pos
        parts.extend(build_cabin_parts(cx, cz, float(self.bottom_fn(cx, cz)), self.door_open))

        # 2. Wooden Pier extending from beach over shallow sea
        plank_mat = Material(color=(0.56, 0.40, 0.24), roughness=0.78, texture="grain")
        post_mat = Material(color=(0.36, 0.26, 0.16), roughness=0.85)
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), plank_mat,
                                Transform((-2.2, 0.42, self.pier_z), (0, 0, 0), (8.6, 0.16, 2.2)),
                                tag="pier"))
        for px in (-5.8, -3.2, -0.6, 1.8):
            for pz_off in (-0.95, 0.95):
                parts.append(RenderPart(_cached("pier_post", lambda: cylinder(0.11, 2.2, 8)), post_mat,
                                        Transform((px, -0.35, self.pier_z + pz_off)), tag="pier"))

        # 3. Camp Grill (drum + legs + glowing coals + grate)
        gx, gz = self.grill_pos
        gy = float(self.bottom_fn(gx, gz))
        parts.append(RenderPart(_cached("grill_drum", lambda: cylinder(0.45, 0.72, 10)),
                                Material(color=(0.22, 0.24, 0.26), metallic=0.80, roughness=0.35),
                                Transform((gx, gy + 0.56, gz)), tag="grill"))
        parts.append(RenderPart(_cached("grill_coal", lambda: cylinder(0.38, 0.08, 10)),
                                Material(color=(1.0, 0.42, 0.10), roughness=0.5),
                                Transform((gx, gy + 0.94, gz)), emissive=0.95, tag="grill"))
        # Cooked food props resting on camp counter next to grill
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)), plank_mat,
                                Transform((gx, gy + 0.45, gz - 0.95), (0, 0, 0), (1.3, 0.90, 0.65)),
                                tag="table"))
        for rec_id, (fx, fy, fz) in self.cooked_props:
            rec = next(r for r in RECIPES if r["id"] == rec_id)
            parts.append(RenderPart(_cached("food_dish", lambda: cylinder(0.14, 0.09, 8)),
                                    Material(color=rec["color"], metallic=0.25, roughness=0.30),
                                    Transform((fx, fy, fz)), tag="food"))

        # 4. Ammo Crate (green crate + brass bands)
        ax, az = self.crate_pos
        ay = float(self.bottom_fn(ax, az))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)),
                                Material(color=(0.28, 0.44, 0.24), roughness=0.65, texture="stripes", texture_scale=3.0),
                                Transform((ax, ay + 0.40, az), (0, 12, 0), (1.05, 0.72, 0.70)), tag="crate"))
        parts.append(RenderPart(_cached("ammo_cyl", lambda: cylinder(0.08, 0.34, 8)),
                                Material(color=(0.88, 0.72, 0.24), metallic=0.90, roughness=0.20),
                                Transform((ax + 0.15, ay + 0.92, az), (0, 0, 0)), tag="crate"))

        # 5. Mission & Shop Board
        bx, bz = self.board_pos
        by = float(self.bottom_fn(bx, bz))
        parts.append(RenderPart(_cached("board_post", lambda: cylinder(0.08, 1.8, 6)), post_mat,
                                Transform((bx, by + 0.90, bz - 0.55)), tag="board"))
        parts.append(RenderPart(_cached("board_post", lambda: cylinder(0.08, 1.8, 6)), post_mat,
                                Transform((bx, by + 0.90, bz + 0.55)), tag="board"))
        parts.append(RenderPart(_cached("cab_box", lambda: cube(1.0)),
                                Material(color=(0.86, 0.80, 0.64), roughness=0.60, texture="checker", texture_scale=2.0),
                                Transform((bx, by + 1.48, bz), (0, 0, 0), (0.14, 0.92, 1.35)), tag="board"))
        # Lantern on mission board
        parts.append(RenderPart(_cached("lantern", lambda: sphere(0.13, 5, 8)),
                                Material(color=(1.0, 0.86, 0.42), roughness=0.2),
                                Transform((bx + 0.18, by + 2.02, bz)), emissive=0.90, tag="board"))

        # 6. 3D Palm Trees on the beach near the camera
        trunk_m, crown_m = palm_tree_meshes()
        trunk_mat = Material(color=(0.56, 0.40, 0.26), roughness=0.82, texture="grain", texture_scale=4.0)
        crown_mat = Material(color=(0.24, 0.56, 0.28), roughness=0.68)
        for px, pz, size in palms_fn(camera.x, camera.z, 46):
            if math.hypot(px - cx, pz - cz) < 4.5:
                continue
            py = float(self.bottom_fn(px, pz))
            sc = size / 11.5
            yaw_deg = ((int(abs(px * 13 + pz * 7)) % 12) * 30)
            tr = Transform((px, py - 0.15, pz), (0, yaw_deg, 0), (sc, sc, sc))
            parts.append(RenderPart(trunk_m, trunk_mat, tr, tag="palm"))
            parts.append(RenderPart(crown_m, crown_mat, tr, tag="palm"))

        # 7. 3D Swimming Fish Schools
        for f in self.fish:
            if not f.alive:
                continue
            if (f.x - camera.x) ** 2 + (f.z - camera.z) ** 2 > 34.0 ** 2:
                continue
            info = SPECIES_INFO[f.species]
            wag = math.sin(sim_time * 7.5 + f.phase) * 8.0
            mat = Material(
                color=info["color"],
                metallic=info["metallic"],
                roughness=info["roughness"],
                texture="stripes" if f.species in ("butterflyfish", "mackerel") else "plain",
                texture_scale=4.0,
            )
            em = 0.42 if f.species == "moon_jelly" else 0.0
            parts.append(RenderPart(
                fish_mesh(f.species), mat,
                Transform((f.x, f.y, f.z), (0.0, math.degrees(f.yaw) + wag, 0.0)),
                emissive=em, tag="fish", cast_shadow=(f.y > -2.5),
            ))

        # 8. Active Projectiles & Splash/Bubble Particles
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

        # 9. First-person low-poly Weapon Viewmodel (bottom-right of view!)
        if include_viewmodel and self.enabled:
            cy, sy = math.cos(camera.yaw), math.sin(camera.yaw)
            cp, sp = math.cos(camera.pitch), math.sin(camera.pitch)
            # Basis vectors: right, up, forward (matching camera projection!)
            right = np.array([cy, 0.0, -sy], np.float32)
            fwd = np.array([sy * cp, sp, cy * cp], np.float32)
            up = np.array([-sy * sp, cp, -cy * sp], np.float32)
            recoil_back = self.recoil * 0.14
            bob_y = math.sin(sim_time * 3.0) * 0.012
            origin = (np.array([camera.x, camera.height, camera.z], np.float32)
                      + right * 0.30 + up * (-0.30 + bob_y) + fwd * (0.68 - recoil_back))
            pitch_deg = -math.degrees(camera.pitch) - self.recoil * 8.0
            yaw_deg = math.degrees(camera.yaw)
            for wm, wmat in weapon_parts(self.weapon):
                parts.append(RenderPart(
                    wm, wmat,
                    Transform((float(origin[0]), float(origin[1]), float(origin[2])),
                              (pitch_deg, yaw_deg, 0.0), (0.55, 0.55, 0.55)),
                    tag="viewmodel", cast_shadow=False,
                ))

        return parts
