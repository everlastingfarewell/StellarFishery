"""Desktop High-Precision Vulkan / OpenGL 4.6 Renderer for StellarFishery.

Unifies all four graphical milestones into one real-time 60fps desktop pipeline:
  - M1 Physical Optical Ocean:
      * 3-Cascade 64x64 Directional JONSWAP GPU IFFT (256m / 32m / 4m + 320m swell)
      * 128x128 scrolling 2D damped wave PDE contact solver (swim wake, bobber, shots)
      * 128x128 persistent Jacobian whitecap + 2D shore surf + swash wetness solver
      * 8-level stitched GPU Clipmap (0.125m near player to 512m horizon)
      * True Screen-Space Refraction + Foreground Leak Rejection + Beer-Lambert
      * 64-step Screen-Space Reflection (SSR) + Wave-Crest SSS + Snell's Window
      * Live GPU-FFT-driven chromatic underwater caustics
  - M2 High-Precision Beach Sand & Coastal Integration:
      * Adaptive near-dense coastal terrain mesh (~0.25m at shore to +-224m horizon)
      * Shared 512x512 2D bathymetry heightmap for synchronized shoaling & surf
      * Wind-ripple bump normals, quartz sand sparkle glints, dynamic wet swash zone
  - M3 Global Precision:
      * Reversed-Z depth32float + 4x MSAA MRT (rgba16float HDR + G-Buffer)
      * 2-Cascade 2048x2048 CSM soft shadows (16-tap rotated Poisson PCF)
      * Half-resolution SSAO + depth-aware bilateral blur
      * Bright-pass solar bloom + ACES Filmic Tone Mapping + live Loop Subdivision
  - M4 Art-Style Cohesive Mid-Poly Assets:
      * Upgrades palms, broadleaf/pine forest, Loop-subdivided boulders & fish,
        and detailed first-person weapons & flexing fishing rod.
"""
import math
import random
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from PIL import Image
import wgpu

from .assets_hq import (
    _icosahedron_mesh,
    hq_board_parts,
    hq_broadleaf_meshes,
    hq_bush_mesh,
    hq_cabin_parts,
    hq_coral_mesh,
    hq_crate_parts,
    hq_fish_mesh,
    hq_fishing_rod_parts,
    hq_grill_parts,
    hq_palm_meshes,
    hq_pier_parts,
    hq_pine_meshes,
    hq_rock_mesh,
    coastal_pebble,
    hq_weapon_parts,
    hq_worktable_parts,
)
from .camera_collision import MeshVolume, component_bounds, constrain_eye, mesh_bounds, occluding_scenery, visible_index_ranges
from .character import build_character_parts
from .coastal_habitats import fence_section, habitat_meshes
from .desktop_coast import (
    CHUNK, COAST_LIMIT, DEFAULT_WIND, LAND_LIMIT, MAX_WIND, SEA_LIMIT, VIEW_DISTANCE,
    coastal_chunk, lod_for_distance, tide_height, wave_limit,
)
from .config import CONTACT_THICKNESS, DENSITY, DT, DX, N, SHADERS, SPEED
from .game import SPECIES_INFO, RenderPart, _cached, _transform_mesh, build_fishing_line_parts, merge_meshes
from .handheld import bottom_height, palms
from .mesh import rings as clipmap_rings
from .scene import Material, Mesh, Transform, cube, cylinder, sphere
from .subdiv import loop_subdivide

FFT_SIZE = 64
FFT_LENGTHS = (256.0, 32.0, 4.0)
CSM_SIZE = 1024
BATH_SIZE = 512
BATH_HALF_SPAN = 128.0
# Length of an activity window. Each individual chooses its own rest and burst within it.
SHORE_PERIOD = {"crab": 1.65, "horseshoe": 4.7, "mudskipper": 1.2, "starfish": 13., "seaweed": 1.35}
MOBILE_SHORE = SHORE_PERIOD.keys()
MIGRANTS = {"lanternfish", "shrimp", "angler", "dragonfish"}

MAX_DRAWS = 1536
OBJ_STRIDE = 256
FRAME_BYTES = 512  # 4*mat4 + 16*vec4
MAX_CONTACTS = 64
TEX_IDS = {"plain": 0.0, "checker": 1.0, "stripes": 2.0, "grain": 3.0}

SEA_PRESETS = [
    {"name": "平镜浅湾", "speed": 2.0, "swell": 0.00, "chop": 0.78, "wind_factor": 0.45},
    {"name": "热带微风", "speed": 4.2, "swell": 0.12, "chop": 1.15, "wind_factor": 1.00},
    {"name": "涌浪海湾", "speed": 6.0, "swell": 0.26, "chop": 1.35, "wind_factor": 1.35},
    {"name": "风浪大作", "speed": 8.2, "swell": 0.42, "chop": 1.55, "wind_factor": 1.75},
]

def jonswap_seeds_64(speed=4.2, direction=0.72, fetch=14000.0, spread=4):
    """Build 3-cascade 64x64 directional JONSWAP complex spectrum seeds."""
    rng = np.random.default_rng(1729)
    bands = []
    for band, length in enumerate(FFT_LENGTHS):
        dk = 2.0 * np.pi / length
        kx_1d = np.fft.fftfreq(FFT_SIZE) * FFT_SIZE * dk
        kz_1d = np.fft.fftfreq(FFT_SIZE) * FFT_SIZE * dk
        x, z = np.meshgrid(kx_1d, kz_1d)
        k = np.maximum(np.hypot(x, z), 1e-12)
        omega = np.sqrt(9.81 * k)
        sp = max(speed, 0.01)
        peak = 22.0 * (9.81 ** 2 / (sp * fetch)) ** (1.0 / 3.0)
        sigma = np.where(omega < peak, 0.07, 0.09)
        gamma = 3.3 ** np.exp(-0.5 * ((omega - peak) / (sigma * peak)) ** 2)
        alpha = 0.076 * (sp ** 2 / (fetch * 9.81)) ** 0.22
        spectrum = alpha * (9.81 ** 2) / (omega ** 5) * np.exp(-1.25 * (peak / omega) ** 4) * gamma
        theta = np.arctan2(z, x) - direction
        angles = np.arange(2048) * (2.0 * np.pi / 2048.0)
        norm = (np.maximum(0.0, np.cos(angles)) ** spread).mean()
        angular = (np.maximum(0.0, np.cos(theta)) ** spread) / (2.0 * np.pi * norm)

        def fade(lo, hi):
            t = np.clip((k - lo) / (hi - lo), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        a, b = fade(0.20, 0.35), fade(1.6, 2.8)
        weight = (1.0 - a, a - b, b)[band]
        variance = spectrum * angular * weight * (dk ** 2) * omega / (2.0 * k * k)
        phase = (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)) * np.sqrt(variance / 4.0)
        phase[0, 0] = 0.0
        phase[FFT_SIZE // 2, :] = 0.0
        phase[:, FFT_SIZE // 2] = 0.0
        bands.append(phase * (1.0 if speed > 0.01 else 0.0))
    return np.stack(bands).astype(np.complex64)


def tropical_shore_x(z):
    """Smooth, organically curved tropical bay shoreline with coves & rhythmic beach cusps."""
    za = np.asarray(z, dtype=np.float32)
    out = (
        -2.2
        + 2.85 * np.sin(za * 0.055 + 0.65)
        + 1.35 * np.sin(za * 0.145 - 0.85)
        + 0.58 * np.cos(za * 0.31 + 1.2)
        + 0.24 * np.sin(za * 0.62 - 0.35)
        - 9.0 * np.exp(-((za + 227.0) / 18.0) ** 2)
        - 8.0 * np.exp(-((za - 74.0) / 16.0) ** 2)
        - 10.0 * np.exp(-((za - 233.0) / 21.0) ** 2)
    ).astype(np.float32)
    if np.isscalar(z):
        return float(out)
    return out


def coastal_height(x, z):
    """Return terrain height along the sea-to-land profile at each shoreline section."""
    xa = np.asarray(x, dtype=np.float32)
    za = np.asarray(z, dtype=np.float32)
    offshore = xa - tropical_shore_x(za)
    inland = np.maximum(-offshore, 0.0)

    # The shelf deepens seaward. Each land tier rises until the inland terrace.
    # Keep sand ripples in the material so the terrain cannot trap water in hollows.
    sea_depth = -(0.055 * offshore + 0.110 * np.maximum(offshore - 10.0, 0.0)
                  + 0.250 * np.maximum(offshore - 42.0, 0.0) + 0.220 * np.maximum(offshore - 94.0, 0.0))
    swash_ramp = 0.048 * np.minimum(inland, 9.0)
    dry_beach = 0.074 * np.clip(inland - 9.0, 0.0, 14.0)
    jungle_rise = 0.185 * np.maximum(inland - 23.0, 0.0)
    land_height = np.minimum(swash_ramp + dry_beach + jungle_rise, 4.6)
    height = np.where(offshore >= 0.0, sea_depth, land_height).astype(np.float32)
    if np.isscalar(x) and np.isscalar(z):
        return float(height)
    return height


def build_adaptive_coast_mesh(cx: float, cz: float, cells: int = 224) -> Mesh:
    """Build non-uniform shoreline-dense coastal terrain mesh (~0.16m near -> +-224m far)."""
    u = np.linspace(-1.0, 1.0, cells + 1, dtype=np.float32)
    # Cubic stretch keeps ~0.16m vertex resolution around player/shore while reaching +-224m
    offsets = 18.0 * u + 206.0 * (u ** 3)
    xs = cx + offsets
    zs = cz + offsets
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = coastal_height(gx, gz).astype(np.float32)

    eps = 0.25
    hx = (coastal_height(gx + eps, gz) - coastal_height(gx - eps, gz)) / (2.0 * eps)
    hz = (coastal_height(gx, gz + eps) - coastal_height(gx, gz - eps)) / (2.0 * eps)
    nrm = np.stack((-hx, np.ones_like(hx), -hz), axis=-1).astype(np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)

    pos = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float32)
    nrm = nrm.reshape(-1, 3)
    uvs = np.stack((gx * 0.05, gz * 0.05), axis=-1).reshape(-1, 2).astype(np.float32)

    stride = cells + 1
    i = np.arange(cells, dtype=np.int32)
    j = np.arange(cells, dtype=np.int32)
    ii, jj = np.meshgrid(i, j, indexing="xy")
    a = (jj * stride + ii).ravel()
    b = a + 1
    c = a + stride
    d = c + 1
    faces = np.empty((len(a) * 2, 3), dtype=np.int32)
    faces[0::2] = np.stack((a, c, b), axis=-1)
    faces[1::2] = np.stack((b, c, d), axis=-1)
    return Mesh(pos, nrm, uvs, faces)


def camera_basis(camera, pitch=None):
    p = camera.pitch if pitch is None else pitch
    cy, sy = math.cos(camera.yaw), math.sin(camera.yaw)
    cp, sp = math.cos(p), math.sin(p)
    right = np.array([cy, 0.0, -sy], np.float32)
    up = np.array([-sy * sp, cp, -cy * sp], np.float32)
    fwd = np.array([sy * cp, sp, cy * cp], np.float32)
    return right, up, fwd


def reversed_z_view_proj(camera, width: int, height: int, fov_y_deg: float = 60.0,
                         near: float = 0.14, far: float = 600.0):
    """Build Reversed-Z [0, 1] View-Projection and its inverse for zero far-field Z-fighting."""
    right, up, fwd = camera_basis(camera)
    eye = np.array([camera.x, camera.height, camera.z], np.float32)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = -float(np.dot(fwd, eye))

    aspect = width / float(max(height, 1))
    fy = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    fx = fy / aspect
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = fx
    P[1, 1] = fy
    # Reversed-Z: z_near -> 1.0, z_far -> 0.0; clip.w = +view_z
    P[2, 2] = -near / (far - near)
    P[2, 3] = (far * near) / (far - near)
    P[3, 2] = 1.0

    vp = (P @ V).astype(np.float32)
    inv_vp = np.linalg.inv(vp).astype(np.float32)
    return vp, inv_vp, right, up, fwd


def csm_light_vp(sun_dir, center, extent: float, near: float = 1.0, far: float = 180.0):
    """Texel-snapped orthographic light view-projection matrix for one shadow cascade."""
    sun = np.asarray(sun_dir, np.float32)
    sn = float(np.linalg.norm(sun))
    sun = sun / sn if sn > 1e-6 else np.array([0.42, 0.78, -0.46], np.float32)
    fwd = -sun
    ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(sun[1]) < 0.96 else np.array([1.0, 0.0, 0.0], np.float32)
    right = np.cross(ref, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(fwd, right)

    # Snap light center to shadow-map texel grid to eliminate shadow swimming!
    c = np.asarray(center, np.float32)
    texel = (2.0 * extent) / CSM_SIZE
    cx_l = math.floor(float(np.dot(c, right)) / texel) * texel
    cy_l = math.floor(float(np.dot(c, up)) / texel) * texel
    cz_l = float(np.dot(c, fwd))
    snapped_center = right * cx_l + up * cy_l + fwd * cz_l
    eye = snapped_center + sun * 80.0

    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = -float(np.dot(fwd, eye))

    O = np.zeros((4, 4), dtype=np.float32)
    O[0, 0] = 1.0 / extent
    O[1, 1] = 1.0 / extent
    O[2, 2] = 1.0 / (far - near)
    O[2, 3] = -near / (far - near)
    O[3, 3] = 1.0
    return (O @ V).astype(np.float32)


def _mat_kind_and_sway(tag: str, two_sided: bool = False):
    """Map semantic world tags to shader material kind and wind sway."""
    if tag in ("palm_crown", "forest_canopy", "forest_needles", "bush"):
        return 1.0, 1.0
    if tag == "rock":
        return 2.0, 0.0
    if tag in ("pier", "cabin", "cabin_door", "board", "table"):
        return 3.0, 0.0
    if tag in ("palm_trunk", "forest_trunk"):
        return 7.0, 0.08
    if tag in ("fish", "leaping_fish"):
        return 4.0, 0.0
    if tag == "coral":
        return 6.0, 0.0
    if tag == "pelagic":
        return 8.0, 0.0
    if tag == "habitat":
        return 10.0, 0.0
    if two_sided:
        return 5.0, 0.0
    return 0.0, 0.0


@lru_cache(maxsize=2048)
def _habitat_matrix(x, y, z, size, yaw, grounded):
    """Keep bottom dwellers tangent to the seabed even on the continental slope."""
    m = Transform((x, y, z), (0, yaw, 0), (size,) * 3).matrix()
    if grounded:
        dx, dz = coastal_height(x + np.array([.15, -.15, 0, 0]),
                                z + np.array([0, 0, .15, -.15])).reshape(2, 2)
        up = np.array([dx[1]-dx[0], .30, dz[1]-dz[0]])
        up /= np.linalg.norm(up)
        right = np.cross(up, m[:3, 2])
        right /= np.linalg.norm(right)
        m[:3, :3] = np.column_stack((right, up, np.cross(right, up))) * size
    return m


@lru_cache(maxsize=4096)
def _shore_event(seed, index):
    rng = random.Random(seed + 1000003 * index)
    return (rng.uniform(-1., 1.), rng.uniform(-1., 1.), rng.random(), rng.random())


def shore_motion(kind, x, z, t):
    """Random waypoints and activity derived solely from the local chunk clock."""
    seed = (round(x * 1000) << 22) + round(z * 1000)
    phase = t / SHORE_PERIOD[kind] + (seed % 1009) / 1009.
    index = math.floor(phase)
    ax, az, _, _ = _shore_event(seed, index - 1)
    bx, bz, rest, heat = _shore_event(seed, index)
    duration = .30 + .60 * (1. - heat)
    if kind in ("seaweed", "starfish"):
        duration = .80 + .20 * heat
    elif kind == "mudskipper":
        duration *= .53
    u = min(1., max(0., (phase - index - rest * (1. - duration)) / duration))
    w = u * u * (3. - 2. * u)
    activity = 4. * w * (1. - w) * (.35 + .65 * heat)
    return ax + w * (bx - ax), az + w * (bz - az), activity


@lru_cache(maxsize=1024)
def habitat_pose(kind, x, y, z, size, yaw, t, rise):
    """Rigid motion keeps each animal's eyes, shell and other materials together."""
    phase = .71 * x + .53 * z
    if kind in MIGRANTS:
        angle = t * (.14 if kind in ("angler", "shrimp") else .21) + phase
        span = 6.0 if kind in ("dragonfish", "lanternfish") else 3.4
        px = x + span * math.sin(angle)
        pz = z + span * .6 * math.cos(angle)
        py = y + .28 * math.sin(2 * angle) + rise
        py = max(float(coastal_height(px, pz)) + .68 * size, min(-2.2 - 3.7 * max(0., min(1., (px - 66.) / 48.)), py))
        heading = math.degrees(math.atan2(math.cos(angle), -.6 * math.sin(angle)))
        return Transform((px, py, pz), (0, heading, 0), (size,) * 3).matrix()

    pose = _habitat_matrix(x, y, z, size, yaw, True).copy()
    side, forward, activity = shore_motion(kind, x, z, t)
    if kind == "seaweed":
        pose[:3, 1] += .38 * side * pose[:3, 0] + .24 * forward * pose[:3, 2]
    elif kind == "mudskipper":
        pose[:3, 3] += .22 * forward * pose[:3, 2] + .12 * side * pose[:3, 0] + .18 * activity * pose[:3, 1]
    elif kind == "crab":
        pose[:3, 3] += .31 * side * pose[:3, 0] + .09 * forward * pose[:3, 2] + .016 * activity * pose[:3, 1]
    else:
        pose[:3, 3] += .18 * forward * pose[:3, 2] + .08 * side * pose[:3, 0]
    return pose


def _bake_world_mesh(mesh: Mesh, tr: Transform | np.ndarray) -> Mesh:
    """Transform a Mesh's positions & normals into world space once for static GPU chunk batching."""
    m = tr.matrix() if isinstance(tr, Transform) else tr
    r = m[:3, :3]
    t = m[:3, 3]
    pos = (mesh.positions @ r.T + t).astype(np.float32)
    nrm = (mesh.normals @ r.T).astype(np.float32)
    nlen = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    nrm /= nlen
    return Mesh(pos, nrm, mesh.uvs.copy(), mesh.faces.copy())


class DesktopHighPrecisionRenderer:
    """Unified Desktop High-Precision Ocean + Sand + CSM + SSAO + ACES Renderer."""

    def __init__(self, width: int = 1280, height: int = 720, canvas=None):
        self.width = int(width)
        self.height = int(height)
        self.canvas = canvas

        # Request a surface-compatible adapter when presenting directly via wgpu swapchain,
        # otherwise use the highest-performance GPU adapter for offscreen / GLFW-GL blit.
        if canvas is not None:
            self.adapter = wgpu.gpu.request_adapter_sync(canvas=canvas, power_preference="high-performance")
        else:
            self.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if self.adapter is None:
            raise RuntimeError("No GPU adapter available for desktop renderer")
        self.backend_name = self.adapter.info.get("backend_type", "GPU")
        self.device_name = self.adapter.info.get("device", "GPU")
        self.supports_wireframe = True
        self.device = self.adapter.request_device_sync()
        self.queue = self.device.queue

        # Configure swapchain if interactive GLFW canvas is supplied
        self.context = None
        if canvas is not None:
            self.context = canvas.get_context("wgpu")
            self.surface_format = self.context.get_preferred_format(self.adapter)
            self.context.configure(device=self.device, format=self.surface_format)
        else:
            self.surface_format = "rgba8unorm"

        # Live graphics feature flags (keys 2 through 6)
        self.sea_preset_idx = 1          # 1 = Tropical Breeze
        self.subdiv_level = 2            # 0 / 1 / 2 live Loop subdivision
        self.csm_enabled = True
        self.ssao_enabled = True
        self.ssr_enabled = True
        self.caustics_enabled = True
        self.foam_enabled = True
        self.aces_enabled = True
        self.wireframe = False
        self.exposure = 0.96
        self.reflectance = .09
        self.ao_strength = 1.
        self.shadow_strength = 1.
        self.cloud_clock = 0.
        self.ui_blur = 0.0               # 0..1 frosted-glass backdrop blur for Help modal

        # Simulation state
        self.sim_time = 0.0
        self.sea_level = 0.0
        self.sim_accum = 0.0
        self.sim_origin = np.array([-N // 2, -N // 2], dtype=np.int32)
        self.wave_phase = 0
        self.foam_phase = 0
        self._pending_contacts = []
        self._prev_player = None
        self._seen_ripples = set()
        # Ambient 3D water spray droplets, surf mist, underwater bubbles & grill embers
        # Each entry: [x, y, z, vx, vy, vz, size, age, life, kind] (kind 0=water spray, 1=uw bubble, 2=ember)
        self._fx_particles = []
        self._fx_rng = np.random.default_rng(4242)
        self._fx_unit = sphere(0.5, rings=6, segments=10)

        # Caches
        self._mesh_cache = {}
        self._subdiv_scene_cache = {}
        self._static_world_key = None
        self._recent_coast_views = {}
        self._coast_view_center = None
        self._static_camera_bounds = []
        self._static_camera_volumes = []
        self._camera_mesh_volumes = {}
        self._previous_eye = None
        self._previous_eye_anchor = None
        self._static_world_batches = []
        self._terrain_center = None
        self._terrain_gpu = None
        self._bath_center = None
        self._bath_origin = np.array([-BATH_HALF_SPAN, -BATH_HALF_SPAN], dtype=np.float32)
        self._hud_key = None
        self._lamp_mesh = sphere(0.24, rings=6, segments=10)

        self._init_simulation_resources()
        self._init_render_pipelines()
        self._init_size_dependent_targets(self.width, self.height)
        self.set_sea_preset(self.sea_preset_idx)

    # ------------------------------------------------------------------
    # Resource Initialization
    # ------------------------------------------------------------------
    def _init_simulation_resources(self):
        d = self.device
        st = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        uni = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST

        # 1. 3-Cascade 64x64 GPU FFT buffers
        cells = 3 * FFT_SIZE * FFT_SIZE
        self.fft_seed_buf = d.create_buffer(size=cells * 8, usage=st)
        self.fft_clock_buf = d.create_buffer(size=16, usage=uni)
        self.fft_tmp_buf = d.create_buffer(size=cells * 7 * 8, usage=wgpu.BufferUsage.STORAGE)
        self.ocean_field_buf = d.create_buffer(size=cells * 32, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

        # 2. 128x128 2D Wave PDE + Persistent Foam & Wet-Sand Swash buffers
        grid_bytes = N * N * 16
        self.wave_bufs = [d.create_buffer(size=grid_bytes, usage=st | wgpu.BufferUsage.COPY_SRC) for _ in range(2)]
        self.foam_bufs = [d.create_buffer(size=grid_bytes, usage=st | wgpu.BufferUsage.COPY_SRC) for _ in range(2)]
        self.sim_params_buf = d.create_buffer(size=80, usage=uni)
        self.contacts_buf = d.create_buffer(size=MAX_CONTACTS * 32, usage=st)
        self.bath_buf = d.create_buffer(size=BATH_SIZE * BATH_SIZE * 4, usage=st)
        # Zero initial states cleanly
        zeros = np.zeros(N * N * 4, dtype=np.float32).tobytes()
        for b in (*self.wave_bufs, *self.foam_bufs):
            self.queue.write_buffer(b, 0, zeros)

        # 3. 8-Level Stitched GPU Clipmap (0.125m inner -> 512m outer) + universal line-list wire indices
        coords, tris = clipmap_rings(levels=8, half=32)
        tris_u32 = tris.astype(np.uint32)
        wire_tris = np.column_stack((
            tris_u32[:, 0], tris_u32[:, 1],
            tris_u32[:, 1], tris_u32[:, 2],
            tris_u32[:, 2], tris_u32[:, 0],
        )).ravel()
        self.clip_coords_buf = d.create_buffer_with_data(data=coords.astype(np.float32), usage=wgpu.BufferUsage.STORAGE)
        self.clip_idx_buf = d.create_buffer_with_data(data=tris_u32, usage=wgpu.BufferUsage.INDEX)
        self.clip_idx_count = int(tris_u32.size)
        self.clip_wire_buf = d.create_buffer_with_data(data=wire_tris, usage=wgpu.BufferUsage.INDEX)
        self.clip_wire_count = int(wire_tris.size)

        # 4. Compile Ocean Compute Pipelines
        self.surf_shader = (SHADERS / "desktop_surf.wgsl").read_text(encoding="utf8")
        sim_mod = d.create_shader_module(code=(SHADERS / "desktop_ocean_sim.wgsl").read_text() + self.surf_shader)
        self.pipe_fft_rows = d.create_compute_pipeline(layout="auto", compute={"module": sim_mod, "entry_point": "fft_rows"})
        self.pipe_fft_cols = d.create_compute_pipeline(layout="auto", compute={"module": sim_mod, "entry_point": "fft_cols"})
        self.pipe_wave = d.create_compute_pipeline(layout="auto", compute={"module": sim_mod, "entry_point": "wave_step"})
        self.pipe_foam = d.create_compute_pipeline(layout="auto", compute={"module": sim_mod, "entry_point": "foam_step"})

        self.bg_fft_rows = d.create_bind_group(
            layout=self.pipe_fft_rows.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.fft_seed_buf}},
                {"binding": 1, "resource": {"buffer": self.fft_clock_buf}},
                {"binding": 2, "resource": {"buffer": self.fft_tmp_buf}},
            ],
        )
        self.bg_fft_cols = d.create_bind_group(
            layout=self.pipe_fft_cols.get_bind_group_layout(0),
            entries=[
                {"binding": 3, "resource": {"buffer": self.fft_tmp_buf}},
                {"binding": 4, "resource": {"buffer": self.ocean_field_buf}},
            ],
        )
        self.bg_wave = [
            d.create_bind_group(
                layout=self.pipe_wave.get_bind_group_layout(0),
                entries=[
                    {"binding": 5, "resource": {"buffer": self.sim_params_buf}},
                    {"binding": 6, "resource": {"buffer": self.wave_bufs[p]}},
                    {"binding": 7, "resource": {"buffer": self.wave_bufs[1 - p]}},
                    {"binding": 8, "resource": {"buffer": self.contacts_buf}},
                ],
            )
            for p in (0, 1)
        ]
        # Foam bind groups indexed by (wave_phase, foam_phase)
        self.bg_foam = {}
        for wp in (0, 1):
            for fp in (0, 1):
                self.bg_foam[(wp, fp)] = d.create_bind_group(
                    layout=self.pipe_foam.get_bind_group_layout(0),
                    entries=[
                        {"binding": 5, "resource": {"buffer": self.sim_params_buf}},
                        {"binding": 6, "resource": {"buffer": self.wave_bufs[wp]}},
                        {"binding": 8, "resource": {"buffer": self.contacts_buf}},
                        {"binding": 9, "resource": {"buffer": self.foam_bufs[fp]}},
                        {"binding": 10, "resource": {"buffer": self.foam_bufs[1 - fp]}},
                        {"binding": 11, "resource": {"buffer": self.ocean_field_buf}},
                        {"binding": 12, "resource": {"buffer": self.bath_buf}},
                    ],
                )

    def _init_render_pipelines(self):
        d = self.device
        self.frame_buf = d.create_buffer(size=FRAME_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.obj_buf = d.create_buffer(size=MAX_DRAWS * OBJ_STRIDE, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._obj_staging = np.zeros((MAX_DRAWS, OBJ_STRIDE // 4), dtype=np.float32)

        # Dual 2048x2048 CSM depth maps
        self.csm_near_tex = d.create_texture(
            size=(CSM_SIZE, CSM_SIZE, 1), format="depth32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.csm_far_tex = d.create_texture(
            size=(CSM_SIZE, CSM_SIZE, 1), format="depth32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.csm_near_view = self.csm_near_tex.create_view()
        self.csm_far_view = self.csm_far_tex.create_view()

        self.shadow_samp = d.create_sampler(
            mag_filter="linear", min_filter="linear", compare="less",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )
        self.lin_samp = d.create_sampler(
            mag_filter="linear", min_filter="linear",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )

        # Shader modules
        sky = (SHADERS / "desktop_sky.wgsl").read_text(encoding="utf8")
        world_mod = d.create_shader_module(code=(SHADERS / "desktop_world.wgsl").read_text(encoding="utf8") + sky + self.surf_shader)
        water_mod = d.create_shader_module(code=(SHADERS / "desktop_water.wgsl").read_text(encoding="utf8") + sky + self.surf_shader)
        post_mod = d.create_shader_module(code=(SHADERS / "desktop_post.wgsl").read_text())

        vtx_layout = [{
            "array_stride": 32,
            "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "float32x3", "offset": 12, "shader_location": 1},
                {"format": "float32x2", "offset": 24, "shader_location": 2},
            ],
        }]

        # Explicit shared bind group layouts for clean dynamic object offsets
        self.bgl_obj = d.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": "uniform", "has_dynamic_offset": True, "min_binding_size": 128},
        }])
        self.bg_obj = d.create_bind_group(
            layout=self.bgl_obj,
            entries=[{"binding": 0, "resource": {"buffer": self.obj_buf, "offset": 0, "size": 128}}],
        )

        # Pass 1: CSM Near & Far Shadow Pipelines
        bgl_csm0 = d.create_bind_group_layout(entries=[{
            "binding": 0, "visibility": wgpu.ShaderStage.VERTEX,
            "buffer": {"type": "uniform", "min_binding_size": FRAME_BYTES},
        }])
        pl_csm = d.create_pipeline_layout(bind_group_layouts=[bgl_csm0, self.bgl_obj])
        self.bg_csm0 = d.create_bind_group(
            layout=bgl_csm0, entries=[{"binding": 0, "resource": {"buffer": self.frame_buf}}]
        )
        self.pipe_csm_near = d.create_render_pipeline(
            layout=pl_csm,
            vertex={"module": world_mod, "entry_point": "csm_near_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "csm_alpha_fs", "targets": []},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
        )
        self.pipe_csm_far = d.create_render_pipeline(
            layout=pl_csm,
            vertex={"module": world_mod, "entry_point": "csm_far_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "csm_alpha_fs", "targets": []},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
        )

        # Pass 2: Sky + Opaque 4x MSAA MRT Pipelines
        self.bgl_world0 = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform", "min_binding_size": FRAME_BYTES}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "depth"}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "depth"}},
            {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {"type": "comparison"}},
            {"binding": 4, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 5, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 6, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "read-only-storage"}},
        ])
        self.bg_world0 = [
            d.create_bind_group(
                layout=self.bgl_world0,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.frame_buf}},
                    {"binding": 1, "resource": self.csm_near_view},
                    {"binding": 2, "resource": self.csm_far_view},
                    {"binding": 3, "resource": self.shadow_samp},
                    {"binding": 4, "resource": {"buffer": self.ocean_field_buf}},
                    {"binding": 5, "resource": {"buffer": self.foam_bufs[fp]}},
                    {"binding": 6, "resource": {"buffer": self.bath_buf}},
                ],
            )
            for fp in (0, 1)
        ]

        pl_sky = d.create_pipeline_layout(bind_group_layouts=[self.bgl_world0])
        self.pipe_sky = d.create_render_pipeline(
            layout=pl_sky,
            vertex={"module": world_mod, "entry_point": "sky_vs"},
            fragment={"module": world_mod, "entry_point": "sky_fs",
                      "targets": [{"format": "rgba16float"}, {"format": "rgba16float"}]},
            primitive={"topology": "triangle-list"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "always"},
            multisample={"count": 4},
        )

        pl_opaque = d.create_pipeline_layout(bind_group_layouts=[self.bgl_world0, self.bgl_obj])
        self.pipe_opaque = d.create_render_pipeline(
            layout=pl_opaque,
            vertex={"module": world_mod, "entry_point": "opaque_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "opaque_fs",
                      "targets": [{"format": "rgba16float"}, {"format": "rgba16float"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"},
            multisample={"count": 4},
        )
        # Universal line-list wireframe pipeline (works identically on OpenGL 4.6 and Vulkan!)
        self.pipe_opaque_wire = d.create_render_pipeline(
            layout=pl_opaque,
            vertex={"module": world_mod, "entry_point": "opaque_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "opaque_fs",
                      "targets": [{"format": "rgba16float"}, {"format": "rgba16float"}]},
            primitive={"topology": "line-list"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"},
            multisample={"count": 4},
        )

        # Single-target viewmodel pipeline (renders crisp held gun/rod on top of water with 4x MSAA!)
        self.pipe_viewmodel = d.create_render_pipeline(
            layout=pl_opaque,
            vertex={"module": world_mod, "entry_point": "opaque_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "opaque_fs",
                      "targets": [{"format": "rgba16float"}, {"format": "rgba16float"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"},
            multisample={"count": 4},
        )

        # Alpha-blended glassy translucent micro-bubble & fine surf-mist pipeline (Pass 4a!)
        alpha_blend = {
            "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
            "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
        }
        self.pipe_bubble_fx = d.create_render_pipeline(
            layout=pl_opaque,
            vertex={"module": world_mod, "entry_point": "opaque_vs", "buffers": vtx_layout},
            fragment={"module": world_mod, "entry_point": "bubble_fs",
                      "targets": [{"format": "rgba16float", "blend": alpha_blend}]},
            primitive={"topology": "triangle-list", "cull_mode": "back"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "greater"},
            multisample={"count": 4},
        )

        # Pass 3: SSAO, Bilateral Blur, Multiplicative Apply (1x and 4x)
        self.pipe_ssao = d.create_render_pipeline(
            layout="auto",
            vertex={"module": post_mod, "entry_point": "full_vs"},
            fragment={"module": post_mod, "entry_point": "ssao_fs", "targets": [{"format": "rgba8unorm"}]},
            primitive={"topology": "triangle-list"},
        )
        self.pipe_ssao_blur = d.create_render_pipeline(
            layout="auto",
            vertex={"module": post_mod, "entry_point": "full_vs"},
            fragment={"module": post_mod, "entry_point": "ssao_blur_fs", "targets": [{"format": "rgba8unorm"}]},
            primitive={"topology": "triangle-list"},
        )
        mul_blend = {
            "color": {"src_factor": "dst", "dst_factor": "zero", "operation": "add"},
            "alpha": {"src_factor": "one", "dst_factor": "zero", "operation": "add"},
        }
        self.pipe_ao_apply_1x = d.create_render_pipeline(
            layout="auto",
            vertex={"module": post_mod, "entry_point": "full_vs"},
            fragment={"module": post_mod, "entry_point": "ssao_apply_fs",
                      "targets": [{"format": "rgba16float", "blend": mul_blend}]},
            primitive={"topology": "triangle-list"},
        )
        self.pipe_ao_apply_4x = d.create_render_pipeline(
            layout="auto",
            vertex={"module": post_mod, "entry_point": "full_vs"},
            fragment={"module": post_mod, "entry_point": "ssao_apply_fs",
                      "targets": [{"format": "rgba16float", "blend": mul_blend}]},
            primitive={"topology": "triangle-list"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "always"},
            multisample={"count": 4},
        )

        # Pass 4: Physical Optical Water Surface Pipeline (shared explicit layout for solid + wireframe!)
        self.bgl_water = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform", "min_binding_size": FRAME_BYTES}},
            {"binding": 1, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 2, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 3, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 4, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 5, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 6, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "float"}},
            {"binding": 7, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "float"}},
            {"binding": 8, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": "filtering"}},
            {"binding": 9, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "depth"}},
            {"binding": 10, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "depth"}},
            {"binding": 11, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": "comparison"}},
        ])
        pl_water = d.create_pipeline_layout(bind_group_layouts=[self.bgl_water])
        self.pipe_water = d.create_render_pipeline(
            layout=pl_water,
            vertex={"module": water_mod, "entry_point": "water_vs"},
            fragment={"module": water_mod, "entry_point": "water_fs",
                      "targets": [{"format": "rgba16float"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"},
            multisample={"count": 4},
        )
        self.pipe_water_wire = d.create_render_pipeline(
            layout=pl_water,
            vertex={"module": water_mod, "entry_point": "water_vs"},
            fragment={"module": water_mod, "entry_point": "water_fs",
                      "targets": [{"format": "rgba16float"}]},
            primitive={"topology": "line-list"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "greater"},
            multisample={"count": 4},
        )

        # Pass 5: HDR Bloom + ACES Filmic Tone Mapping + HUD Overlay
        self.pipe_post = d.create_render_pipeline(
            layout="auto",
            vertex={"module": post_mod, "entry_point": "full_vs"},
            fragment={"module": post_mod, "entry_point": "post_fs",
                      "targets": [{"format": self.surface_format}]},
            primitive={"topology": "triangle-list"},
        )

    def _init_size_dependent_targets(self, width: int, height: int):
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        w, h = self.width, self.height
        hw, hh = max(32, w // 2), max(32, h // 2)
        d = self.device

        rt = wgpu.TextureUsage.RENDER_ATTACHMENT
        rt_tex = rt | wgpu.TextureUsage.TEXTURE_BINDING

        # 4x MSAA HDR + G-Buffer + Reversed-Z Depth
        self.hdr_msaa = d.create_texture(size=(w, h, 1), format="rgba16float", sample_count=4, usage=rt)
        self.gbuf_msaa = d.create_texture(size=(w, h, 1), format="rgba16float", sample_count=4, usage=rt)
        self.depth_msaa = d.create_texture(size=(w, h, 1), format="depth32float", sample_count=4, usage=rt)

        # 1x Resolved Opaque HDR + G-Buffer + Final Scene HDR
        self.opaque_color = d.create_texture(size=(w, h, 1), format="rgba16float", usage=rt_tex)
        self.opaque_gbuf = d.create_texture(size=(w, h, 1), format="rgba16float", usage=rt_tex)
        self.scene_hdr = d.create_texture(size=(w, h, 1), format="rgba16float", usage=rt_tex)

        # Half-res SSAO ping-pong targets
        self.ssao_raw = d.create_texture(size=(hw, hh, 1), format="rgba8unorm", usage=rt_tex)
        self.ssao_blur = d.create_texture(size=(hw, hh, 1), format="rgba8unorm", usage=rt_tex)

        # HUD overlay texture (updated lazily only when HUD text/menu changes!)
        self.hud_tex = d.create_texture(
            size=(w, h, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.queue.write_texture(
            {"texture": self.hud_tex},
            np.zeros((h, w, 4), dtype=np.uint8).tobytes(),
            {"bytes_per_row": w * 4, "rows_per_image": h},
            (w, h, 1),
        )
        self._hud_key = None

        # Offscreen output texture + double-buffered 256-byte-aligned staging buffers for pipelined GL-blit!
        self.offscreen_tex = d.create_texture(
            size=(w, h, 1), format=self.surface_format,
            usage=rt | wgpu.TextureUsage.COPY_SRC,
        )
        self.offscreen_view = self.offscreen_tex.create_view()
        self._rb_stride = ((w * 4 + 255) // 256) * 256
        self._rb_bufs = [
            d.create_buffer(size=self._rb_stride * h, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
            d.create_buffer(size=self._rb_stride * h, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
        ]
        self._rb_buf = self._rb_bufs[0]
        self._rb_phase = 0
        self._rb_primed = False

        # Views
        self.hdr_msaa_view = self.hdr_msaa.create_view()
        self.gbuf_msaa_view = self.gbuf_msaa.create_view()
        self.depth_msaa_view = self.depth_msaa.create_view()
        self.opaque_color_view = self.opaque_color.create_view()
        self.opaque_gbuf_view = self.opaque_gbuf.create_view()
        self.scene_hdr_view = self.scene_hdr.create_view()
        self.ssao_raw_view = self.ssao_raw.create_view()
        self.ssao_blur_view = self.ssao_blur.create_view()
        self.hud_view = self.hud_tex.create_view()

        # Rebuild texture-dependent bind groups
        self.bg_ssao = d.create_bind_group(
            layout=self.pipe_ssao.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.frame_buf}},
                {"binding": 1, "resource": self.opaque_gbuf_view},
                {"binding": 2, "resource": self.lin_samp},
            ],
        )
        self.bg_ssao_blur = d.create_bind_group(
            layout=self.pipe_ssao_blur.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.frame_buf}},
                {"binding": 1, "resource": self.opaque_gbuf_view},
                {"binding": 2, "resource": self.lin_samp},
                {"binding": 3, "resource": self.ssao_raw_view},
            ],
        )
        self.bg_ao_apply_1x = d.create_bind_group(
            layout=self.pipe_ao_apply_1x.get_bind_group_layout(0),
            entries=[
                {"binding": 2, "resource": self.lin_samp},
                {"binding": 4, "resource": self.ssao_blur_view},
            ],
        )
        self.bg_ao_apply_4x = d.create_bind_group(
            layout=self.pipe_ao_apply_4x.get_bind_group_layout(0),
            entries=[
                {"binding": 2, "resource": self.lin_samp},
                {"binding": 4, "resource": self.ssao_blur_view},
            ],
        )
        self.bg_water = {}
        for wp in (0, 1):
            for fp in (0, 1):
                self.bg_water[(wp, fp)] = d.create_bind_group(
                    layout=self.bgl_water,
                    entries=[
                        {"binding": 0, "resource": {"buffer": self.frame_buf}},
                        {"binding": 1, "resource": {"buffer": self.ocean_field_buf}},
                        {"binding": 2, "resource": {"buffer": self.wave_bufs[wp]}},
                        {"binding": 3, "resource": {"buffer": self.foam_bufs[fp]}},
                        {"binding": 4, "resource": {"buffer": self.bath_buf}},
                        {"binding": 5, "resource": {"buffer": self.clip_coords_buf}},
                        {"binding": 6, "resource": self.opaque_color_view},
                        {"binding": 7, "resource": self.opaque_gbuf_view},
                        {"binding": 8, "resource": self.lin_samp},
                        {"binding": 9, "resource": self.csm_near_view},
                        {"binding": 10, "resource": self.csm_far_view},
                        {"binding": 11, "resource": self.shadow_samp},
                    ],
                )
        self.bg_post = d.create_bind_group(
            layout=self.pipe_post.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.frame_buf}},
                {"binding": 2, "resource": self.lin_samp},
                {"binding": 5, "resource": self.scene_hdr_view},
                {"binding": 6, "resource": self.hud_view},
            ],
        )

    def resize(self, width: int, height: int):
        w, h = max(64, int(width)), max(64, int(height))
        if w != self.width or h != self.height:
            self._init_size_dependent_targets(w, h)

    # ------------------------------------------------------------------
    # Ocean Presets & Physics Contacts
    # ------------------------------------------------------------------
    def set_sea_preset(self, idx: int):
        self.sea_preset_idx = idx % len(SEA_PRESETS)
        self.set_wind(SEA_PRESETS[self.sea_preset_idx]["speed"])
        return self.weather

    def set_wind(self, speed):
        self.wind_speed = min(MAX_WIND, max(0., speed))
        self.wave_depth = wave_limit(self.wind_speed)
        ratio = self.wind_speed / DEFAULT_WIND
        self.weather = ("晴静" if ratio < .45 else "晴间多云" if ratio < 1.4 else
                        "多云" if ratio < 2 else "阴天" if ratio < 3 else
                        "阵雨" if ratio < 6 else "暴风雨")
        # Bound steepness and spray independently of the actual FFT wind speed.
        self.sea = dict(swell=.14 * ratio ** .84, chop=1.1,
                        wind_factor=min(2., ratio))
        seeds = jonswap_seeds_64(speed=self.wind_speed, direction=math.pi - .42, fetch=14000.0, spread=4)
        seeds *= 1. + .42 * min(1., ratio / 3.)
        self.queue.write_buffer(self.fft_seed_buf, 0, seeds.tobytes())

    def cycle_sea_preset(self):
        return self.set_sea_preset(self.sea_preset_idx + 1)

    def cycle_subdiv(self):
        self.subdiv_level = (self.subdiv_level + 1) % 3
        self._subdiv_scene_cache.clear()
        return self.subdiv_level

    def add_contact(self, x: float, z: float, radius: float, impulse=(0.0, -8.0, 0.0)):
        """Queue a physical wave impulse on the 128x128 2D damped wave PDE patch."""
        if len(self._pending_contacts) < MAX_CONTACTS:
            self._pending_contacts.append((float(x), float(z), float(max(radius, 0.18)),
                                           float(impulse[0]), float(impulse[1]), float(impulse[2]), 0))

    def plunge(self, x, z, speed):
        # A narrow depression and wider compensating crest launch a travelling ring.
        impulse = min(96., 18. + 7. * max(0., speed))
        self.add_contact(x, z, .46, (0., -impulse, 0.))
        self.add_contact(x, z, .94, (0., impulse, 0.))

    def add_footprint(self, x: float, z: float, radius: float = 0.22):
        """Stamp a persistent soft-sand footprint crater into the GPU foam/sand buffer."""
        if len(self._pending_contacts) < MAX_CONTACTS:
            self._pending_contacts.append((float(x), float(z), float(max(radius, 0.12)),
                                           0.0, 0.0, 0.0, -1))

    def _recenter_sim_grid(self, cx: float, cz: float):
        """Scroll 128x128 ring-buffered wave & foam patch cleanly with zero stale stripes."""
        target = np.array([int(round(cx / DX)) - N // 2, int(round(cz / DX)) - N // 2], dtype=np.int32)
        shift = target - self.sim_origin
        dx_s, dz_s = int(shift[0]), int(shift[1])
        if dx_s == 0 and dz_s == 0:
            return
        # On teleports or large jumps (>= 12 cells = 1.5m), cleanly zero all ring buffers
        if abs(dx_s) >= 12 or abs(dz_s) >= 12:
            zeros = np.zeros(N * N * 4, dtype=np.float32).tobytes()
            for b in (*self.wave_bufs, *self.foam_bufs):
                self.queue.write_buffer(b, 0, zeros)
        else:
            row_zero = np.zeros(N * 4, dtype=np.float32).tobytes()
            if dz_s != 0:
                rows = (range(int(self.sim_origin[1]) + N, int(target[1]) + N)
                        if dz_s > 0 else range(int(target[1]), int(self.sim_origin[1])))
                for r in rows:
                    off = (r & (N - 1)) * N * 16
                    for b in (*self.wave_bufs, *self.foam_bufs):
                        self.queue.write_buffer(b, off, row_zero)
            if dx_s != 0:
                cols = (range(int(self.sim_origin[0]) + N, int(target[0]) + N)
                        if dx_s > 0 else range(int(target[0]), int(self.sim_origin[0])))
                cell_zero = np.zeros(4, dtype=np.float32).tobytes()
                for c in cols:
                    col_phys = c & (N - 1)
                    for r in range(N):
                        off = (r * N + col_phys) * 16
                        for b in (*self.wave_bufs, *self.foam_bufs):
                            self.queue.write_buffer(b, off, cell_zero)
        self.sim_origin = target

    def _ensure_terrain_and_bathymetry(self, cam):
        cx = round(cam.x / 10.0) * 10.0
        cz = round(cam.z / 10.0) * 10.0
        if self._terrain_center != (cx, cz):
            self._terrain_center = (cx, cz)
            tmesh = build_adaptive_coast_mesh(cx, cz, cells=224)
            self._terrain_gpu = self._upload_mesh(tmesh, key="__adaptive_terrain__", force=True)

        bx = round(cam.x / 24.0) * 24.0
        bz = round(cam.z / 24.0) * 24.0
        if self._bath_center != (bx, bz):
            self._bath_center = (bx, bz)
            x0 = bx - BATH_HALF_SPAN
            z0 = bz - BATH_HALF_SPAN
            self._bath_origin = np.array([x0, z0], dtype=np.float32)
            xs = np.linspace(x0, bx + BATH_HALF_SPAN, BATH_SIZE, dtype=np.float32)
            zs = np.linspace(z0, bz + BATH_HALF_SPAN, BATH_SIZE, dtype=np.float32)
            gx, gz = np.meshgrid(xs, zs, indexing="xy")
            bath = coastal_height(gx, gz).astype(np.float32)
            self.queue.write_buffer(self.bath_buf, 0, bath.tobytes())

    def _upload_mesh(self, mesh: Mesh, key=None, force: bool = False):
        k = id(mesh) if key is None else key
        if not force and k in self._mesh_cache:
            return self._mesh_cache[k]
        verts = np.hstack((mesh.positions, mesh.normals, mesh.uvs)).astype(np.float32)
        faces_u32 = mesh.faces.astype(np.uint32)
        indices = faces_u32.ravel()
        wire_idx = np.column_stack((
            faces_u32[:, 0], faces_u32[:, 1],
            faces_u32[:, 1], faces_u32[:, 2],
            faces_u32[:, 2], faces_u32[:, 0],
        )).ravel()
        vbuf = self.device.create_buffer_with_data(data=verts.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        ibuf = self.device.create_buffer_with_data(data=indices.tobytes(), usage=wgpu.BufferUsage.INDEX)
        wbuf = self.device.create_buffer_with_data(data=wire_idx.tobytes(), usage=wgpu.BufferUsage.INDEX)
        entry = (vbuf, ibuf, int(indices.size), wbuf, int(wire_idx.size))
        self._mesh_cache[k] = entry
        if len(self._mesh_cache) > 1024:
            self._mesh_cache.clear()
            self._mesh_cache[k] = entry
        return entry

    def upload_hud(self, rgba_image: Image.Image, key=None):
        """Upload PIL RGBA HUD/menu image to GPU texture (cached by key)."""
        if key is not None and key == self._hud_key:
            return
        if rgba_image.size != (self.width, self.height):
            rgba_image = rgba_image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        arr = np.asarray(rgba_image.convert("RGBA"), dtype=np.uint8)
        self.queue.write_texture(
            {"texture": self.hud_tex},
            arr.tobytes(),
            {"bytes_per_row": self.width * 4, "rows_per_image": self.height},
            (self.width, self.height, 1),
        )
        self._hud_key = key

    def _advance_ocean_sim(self, enc, dt: float, center_x: float, center_z: float):
        """Run Pass 0: GPU 64x64 3-Cascade IFFT + 2D Wave PDE + Persistent Foam & Wetness."""
        dt = float(np.clip(dt, 0.0, 0.05))
        self.sim_time += dt
        self._recenter_sim_grid(center_x, center_z)

        preset = self.sea
        # Update 64x64 GPU FFT field for current sim_time
        self.cloud_clock += dt * self.wind_speed / DEFAULT_WIND
        clock_data = np.array([self.sim_time, preset["swell"], preset["chop"], preset["wind_factor"]], dtype=np.float32)
        self.queue.write_buffer(self.fft_clock_buf, 0, clock_data.tobytes())

        p = enc.begin_compute_pass()
        p.set_pipeline(self.pipe_fft_rows)
        p.set_bind_group(0, self.bg_fft_rows)
        p.dispatch_workgroups(FFT_SIZE, 3)
        p.end()

        p = enc.begin_compute_pass()
        p.set_pipeline(self.pipe_fft_cols)
        p.set_bind_group(0, self.bg_fft_cols)
        p.dispatch_workgroups(FFT_SIZE, 3)
        p.end()

        # Fixed-step 2D Wave PDE + Foam/Swash advection (capped at 3 substeps/frame for stability)
        self.sim_accum += dt
        steps = min(3, int((self.sim_accum + 1e-9) / DT))
        if not steps:
            # Retain impulses for the next tick on high refresh rate displays.
            return
        self.sim_accum -= steps * DT
        step_dt = DT

        # Pack pending wave impulses + sand footprint stamps into GPU storage buffer
        contact_count = min(len(self._pending_contacts), MAX_CONTACTS)
        if contact_count > 0:
            c_arr = np.zeros((contact_count, 8), dtype=np.float32)
            for idx, item in enumerate(self._pending_contacts[:contact_count]):
                cx, cz, rad, ix, iy, iz, mode = item
                wsum = max(1.0, math.pi * (rad / DX) ** 2 / 3.0)
                c_arr[idx] = (cx, cz, rad, 1.0 / wsum, ix, iy, iz, mode)
            self.queue.write_buffer(self.contacts_buf, 0, c_arr.tobytes())
            self._pending_contacts.clear()

        mass = DENSITY * (DX ** 2) * CONTACT_THICKNESS
        courant_sq = min(0.24, (SPEED * step_dt / DX) ** 2)
        bath_inv = 1.0 / (2.0 * BATH_HALF_SPAN)
        # First 4 values are i32 packed in bytes!
        params_bytes = bytearray(80)
        import struct
        struct.pack_into(
            "4i16f", params_bytes, 0,
            int(self.sim_origin[0]), int(self.sim_origin[1]), N, contact_count,
            DX, step_dt, courant_sq, mass,
            float(self._bath_origin[0]), float(self._bath_origin[1]), bath_inv, bath_inv,
            float(BATH_SIZE), float(BATH_SIZE), float(self.sim_time), float(preset["swell"]),
            self.sea_level, self.wind_speed / DEFAULT_WIND, self.wave_depth, 0.,
        )
        self.queue.write_buffer(self.sim_params_buf, 0, bytes(params_bytes))

        wg = (N + 15) // 16
        for s_i in range(steps):
            if s_i == 1 and contact_count:
                # Queue writes happen before submission. Clear in command order
                # so only the first substep sees the impulses.
                enc.clear_buffer(self.sim_params_buf, 12, 4)

            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipe_wave)
            cp.set_bind_group(0, self.bg_wave[self.wave_phase])
            cp.dispatch_workgroups(wg, wg)
            cp.end()
            self.wave_phase = 1 - self.wave_phase

            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipe_foam)
            cp.set_bind_group(0, self.bg_foam[(self.wave_phase, self.foam_phase)])
            cp.dispatch_workgroups(wg, wg)
            cp.end()
            self.foam_phase = 1 - self.foam_phase

    # ------------------------------------------------------------------
    # M4 High-Precision World Parts Assembly (Upgrading Trees/Guns/Rocks/Fish)
    # ------------------------------------------------------------------
    def _get_static_world_batches(self, game, sub: int, eye_cam):
        """Bake & GPU-batch all static coastal architecture, rocks, trees, palms & corals ONCE!

        Collapses ~420 static draw calls down to ~45 GPU-merged world batches, cutting Python
        per-frame assembly + Mesa OpenGL driver draw-call overhead by ~8x!
        """
        eye = (eye_cam.x, eye_cam.height, eye_cam.z)
        old_center = self._coast_view_center
        center = tuple(previous if abs(value - previous) <= 11.5 else round(value / 16.0) * 16.0
                       for value, previous in zip(eye, old_center or (math.inf,) * 3))
        self._coast_view_center = center
        center_x, center_y, center_z = center
        key = (id(game), sub, center_x, center_y, center_z, tuple(game.corals[:4]), len(game.corals), len(game.rocks))
        if key == self._static_world_key:
            return self._static_world_batches
        cached = self._recent_coast_views.pop(key, None)
        if cached is not None:
            self._recent_coast_views[key] = cached
            self._static_world_key = key
            self._static_world_batches, self._static_camera_bounds, self._static_camera_volumes, self._animals = cached
            return self._static_world_batches

        batches = []
        self._animals = []
        camera_bounds = []
        camera_volumes = []
        mesh_groups = {}
        cx, cz = game.cabin_pos

        def distance(x, z, y=None):
            if y is None:
                y = float(coastal_height(x, z))
            return math.hypot(x - center_x, y - center_y, z - center_z)

        def coast_detail(z, dist):
            # Distance from the cached view to the nearest edge of this section.
            start = coastal_chunk(z) * CHUNK - COAST_LIMIT
            gap = max(start - center_z, center_z - start - CHUNK, 0.)
            ceiling = 2 if gap < 18 else 1 if gap < 54 else 0
            return lod_for_distance(min(sub, ceiling), dist)

        def bake_blocker(mesh, transform, *, split=False, sway=0.0):
            baked = _bake_world_mesh(mesh, transform)
            group_start = len(camera_bounds)
            if split:
                bounds, face_groups = component_bounds(baked)
                camera_bounds.extend(bounds)
                order = np.argsort(face_groups, kind="stable")
                baked.faces = baked.faces[order]
                ids, starts, counts = np.unique(face_groups[order], return_index=True, return_counts=True)
                groups = np.column_stack((starts * 3, (starts + counts) * 3, ids + group_start))
                camera_volumes.extend([()] * len(bounds))
                for group, start, count in zip(ids, starts, counts):
                    camera_volumes[group_start + group] = ((MeshVolume(baked, baked.faces[start:start + count]), None),)
            else:
                padding = 0.12 * sway
                camera_bounds.append(np.stack((
                    baked.positions.min(axis=0) - padding,
                    baked.positions.max(axis=0) + padding,
                )))
                groups = np.array([[0, baked.faces.size, group_start]])
                camera_volumes.append(((MeshVolume(baked, sway=sway), None),))
            mesh_groups[id(baked)] = groups
            return baked

        def merge_blockers(meshes):
            merged = merge_meshes(meshes)
            offset = 0
            ranges = []
            for mesh in meshes:
                groups = mesh_groups[id(mesh)].copy()
                groups[:, :2] += offset
                ranges.append(groups)
                offset += mesh.faces.size
            mesh_groups[id(merged)] = np.concatenate(ranges)
            return merged

        def add_batch(mesh, mat, tag, emissive=0.0, cast_shadow=True, cache_tag=None):
            mgpu = self._upload_mesh(mesh, key=cache_tag, force=(cache_tag is not None))
            mk, sway = _mat_kind_and_sway(tag)
            batches.append((
                mgpu, mat.color, mat.metallic, mat.roughness,
                mat.texture, mat.texture_scale, emissive, mk, sway, cast_shadow, mesh_groups[id(mesh)],
            ))

        # 1. Static Camp Architecture (Cabin excluding dynamic door, Pier, Grill, Worktable, Crate, Board)
        static_arch = []
        for p in hq_cabin_parts(cx, cz, float(coastal_height(cx, cz)), door_open=False, scale=game.cabin_scale):
            if p.tag != "cabin_door":
                static_arch.append(p)
        static_arch.extend(hq_pier_parts(game.pier_z, extended=game.expanded_coast))
        gx, gz = game.grill_pos
        gy = float(coastal_height(gx, gz))
        static_arch.extend(hq_grill_parts(gx, gz, gy))
        static_arch.extend(hq_worktable_parts(gx, gz, gy))
        ax, az = game.crate_pos
        static_arch.extend(hq_crate_parts(ax, az, float(coastal_height(ax, az))))
        bx, bz = game.board_pos
        static_arch.extend(hq_board_parts(bx, bz, float(coastal_height(bx, bz))))
        for idx, p in enumerate(static_arch):
            add_batch(bake_blocker(p.mesh, p.transform, split=True), p.material, p.tag,
                      emissive=p.emissive, cast_shadow=p.cast_shadow, cache_tag=f"__st_arch_{idx}")

        # 2. All Coastal Rocks & Sea Stacks -> 1 single GPU draw call!
        rock_meshes = []
        for rx, rz, rsc, ryaw, rvar in game.rocks:
            dist = distance(rx, rz)
            if dist > VIEW_DISTANCE:
                continue
            ry = float(coastal_height(rx, rz))
            rock_meshes.append(bake_blocker(
                hq_rock_mesh(rvar, subdiv_level=coast_detail(rz, dist)),
                Transform((rx, ry - 0.35, rz), (0, ryaw, 0), (rsc, rsc, rsc)),
            ))
        if rock_meshes:
            add_batch(merge_blockers(rock_meshes), Material(color=(0.48, 0.49, 0.50), roughness=0.86, texture="plain"),
                      "rock", cast_shadow=True, cache_tag=f"__st_rocks_s{sub}")

        if game.expanded_coast and abs(center_x) < 65:
            gravel = []
            for section in range(coastal_chunk(center_z - 60), coastal_chunk(center_z + 60) + 1):
                rng = np.random.default_rng(823 + section)
                for _ in range(12):
                    z0 = section * CHUNK - COAST_LIMIT + rng.uniform(1, CHUNK - 1)
                    x0 = tropical_shore_x(z0) - rng.uniform(-1., 9.)
                    for _ in range(7):
                        x, z = rng.normal((x0, z0), (.39, .64))
                        r, yaw = rng.uniform(.025, .115), rng.uniform(0., 360.)
                        y = float(coastal_height(x, z))
                        dist = distance(x, z, y)
                        if dist < 52:
                            tr = Transform((x, y + .12*r, z), (0, yaw, 0), (r, r, r))
                            gravel.append(bake_blocker(coastal_pebble(coast_detail(z, dist)), tr))
            if gravel:
                add_batch(merge_blockers(gravel), Material(color=(.69, .58, .45), roughness=.81),
                          "rock", cache_tag="__beach_gravel")

        # 3. Entire 100% Tropical Forest + Upper-Beach Coconut Palms -> ONLY 8 GPU draw calls!
        p_trunk, p_needles = hq_pine_meshes()
        bush_m = hq_bush_mesh()

        buckets = {k: [] for k in ("palm_t", "palm_c", "palm_n", "ban_t", "ban_c", "banyan_t", "banyan_c", "bush")}
        for fx, fz, kind, fsc, fyaw in game.forest:
            dist = distance(fx, fz)
            if dist > VIEW_DISTANCE:
                continue
            detail = coast_detail(fz, dist)
            fy = float(coastal_height(fx, fz))
            tr = Transform((fx, fy - 0.12, fz), (0, fyaw, 0), (fsc, fsc, fsc))
            if kind == "palm_grove":
                palm_trunk, palm_crown, palm_nuts = hq_palm_meshes(detail)
                buckets["palm_t"].append(bake_blocker(palm_trunk, tr, sway=0.08))
                buckets["palm_c"].append(bake_blocker(palm_crown, tr, sway=1.0))
                buckets["palm_n"].append(bake_blocker(palm_nuts, tr))
            elif kind == "broadleaf":
                f_trunk, f_canopy = hq_broadleaf_meshes(detail)
                buckets["banyan_t"].append(bake_blocker(f_trunk, tr, sway=0.08))
                buckets["banyan_c"].append(bake_blocker(f_canopy, tr, sway=1.0))
            elif kind == "pine":
                buckets["ban_t"].append(bake_blocker(p_trunk, tr, sway=0.08))
                buckets["ban_c"].append(bake_blocker(p_needles, tr, sway=1.0))
            else:
                buckets["bush"].append(bake_blocker(bush_m, tr, sway=1.0))

        for px, pz, size in (() if game.expanded_coast else palms(-18.0, -12.0, 72)):
            dist = distance(px, pz)
            if dist > VIEW_DISTANCE:
                continue
            palm_trunk, palm_crown, palm_nuts = hq_palm_meshes(coast_detail(pz, dist))
            if px > -14.0 or math.hypot(px - cx, pz - cz) < 5.6:
                continue
            py = float(coastal_height(px, pz))
            sc = size / 11.2
            yaw_deg = ((int(abs(px * 13 + pz * 7)) % 12) * 30)
            tr = Transform((px, py - 0.15, pz), (0, yaw_deg, 0), (sc, sc, sc))
            buckets["palm_t"].append(bake_blocker(palm_trunk, tr, sway=0.08))
            buckets["palm_c"].append(bake_blocker(palm_crown, tr, sway=1.0))
            buckets["palm_n"].append(bake_blocker(palm_nuts, tr))

        foliage_specs = [
            ("palm_t", Material(color=(0.56, 0.42, 0.28), roughness=0.86, texture="grain", texture_scale=5.0), "palm_trunk", True),
            ("palm_c", Material(color=(0.24, 0.58, 0.22), roughness=0.56, texture="stripes"), "palm_crown", True),
            ("palm_n", Material(color=(0.38, 0.25, 0.13), roughness=0.68), "food", False),
            ("ban_t", Material(color=(0.24, 0.44, 0.18), roughness=0.52, texture="grain", texture_scale=2.0), "forest_trunk", True),
            ("ban_c", Material(color=(0.24, 0.58, 0.15), roughness=0.56, texture="checker"), "forest_needles", True),
            ("banyan_t", Material(color=(0.40, 0.29, 0.20), roughness=0.88, texture="grain", texture_scale=3.0), "forest_trunk", True),
            ("banyan_c", Material(color=(0.20, 0.50, 0.18), roughness=0.60, texture="plain"), "forest_canopy", True),
            ("bush", Material(color=(0.24, 0.56, 0.21), roughness=0.60, texture="stripes"), "bush", False),
        ]
        for bkey, mat, tag, csh in foliage_specs:
            if buckets[bkey]:
                add_batch(merge_blockers(buckets[bkey]), mat, tag, cast_shadow=csh, cache_tag=f"__st_{bkey}_s{sub}")

        # 4. All Underwater Coral Reefs grouped by (variant, color) -> ~15 GPU draw calls!
        coral_groups = {}
        for rx, rz, rvar, rsc, ryaw, rcol in game.corals:
            if distance(rx, rz) > VIEW_DISTANCE:
                continue
            ry = float(coastal_height(rx, rz))
            gk = (rvar % 4, tuple(round(c, 3) for c in rcol))
            coral_groups.setdefault(gk, []).append(bake_blocker(
                hq_coral_mesh(rvar, coast_detail(rz, distance(rx, rz))), Transform((rx, ry - 0.05, rz), (0, ryaw, 0), (rsc, rsc, rsc)),
            ))
        for gi, ((cv, rcol), mlist) in enumerate(coral_groups.items()):
            add_batch(
                merge_blockers(mlist),
                Material(color=rcol, roughness=0.66, texture="plain", texture_scale=float(cv + 1)),
                "coral", emissive=0.05, cast_shadow=False, cache_tag=f"__st_coral_{gi}",
            )

        if game.expanded_coast:
            habitat_batches = {}
            for kind, x, y, z, size, yaw in game.habitats:
                dist = distance(x, z, y)
                if dist > VIEW_DISTANCE:
                    continue
                if kind in MOBILE_SHORE or kind in MIGRANTS:
                    pieces = habitat_meshes(kind, coast_detail(z, dist))
                    self._animals.append(((kind, x, y, z, size, yaw), pieces))
                    continue
                if kind == "tide_pool":
                    tag = "pool"
                elif kind == "squid":
                    tag = "pelagic"
                else:
                    tag = "habitat"
                solid = tag == "habitat" and kind not in ("eelgrass", "kelp", "seaweed")
                section = coastal_chunk(z) if tag == "pelagic" else -1
                tr = _habitat_matrix(x, y, z, size, yaw, solid)
                # All material groups of one animal share one camera volume.
                group = len(camera_bounds)
                volumes = []
                for mesh, color, emissive in habitat_meshes(kind, coast_detail(z, dist)):
                    pool_water = kind == "tide_pool" and emissive > 0
                    if tag == "pool" and not pool_water:
                        baked = bake_blocker(mesh, tr)
                    else:
                        baked = _bake_world_mesh(mesh, tr)
                        if solid:
                            volumes.append((MeshVolume(baked), None))
                            mesh_groups[id(baked)] = np.array([[0, baked.faces.size, group]])
                        else:
                            mesh_groups[id(baked)] = np.empty((0, 3), dtype=np.intp)
                    roughness = .16 if pool_water else .72
                    habitat_batches.setdefault((color, emissive, roughness, tag, section), []).append(baked)
                if volumes:
                    xyz = np.concatenate([vol.mesh.positions for vol, _ in volumes])
                    camera_bounds.append(np.stack((xyz.min(axis=0), xyz.max(axis=0))))
                    camera_volumes.append(tuple(volumes))
            for idx, ((color, emissive, roughness, tag, section), items) in enumerate(habitat_batches.items()):
                add_batch(merge_blockers(items), Material(color=color, roughness=roughness, texture_scale=section),
                          tag, emissive=emissive, cast_shadow=tag == "habitat", cache_tag=f"__habitat_{idx}")

            fences, deep_ridge = [], []
            for z in range(-COAST_LIMIT + 2, COAST_LIMIT, 4):
                if distance(LAND_LIMIT, z) <= VIEW_DISTANCE:
                    y = float(coastal_height(LAND_LIMIT, z))
                    fences.append(bake_blocker(fence_section(), Transform((LAND_LIMIT, y, z)), split=True))
                if z % 12 == 2 and distance(SEA_LIMIT, z) <= VIEW_DISTANCE:
                    y = float(coastal_height(SEA_LIMIT, z))
                    tr = Transform((SEA_LIMIT + 2.5, y - 1.0, z), (0, 7 * (z % 9), 0), (4.0, 7.0, 9.0))
                    deep_ridge.append(bake_blocker(hq_rock_mesh(0, 0), tr))
            if fences:
                add_batch(merge_blockers(fences), Material(color=(.44, .31, .20), roughness=.82),
                          "pier", cache_tag="__land_fence")
            if deep_ridge:
                add_batch(merge_blockers(deep_ridge), Material(color=(.19, .23, .28), roughness=.92),
                          "rock", cache_tag="__deep_ridge")

        self._static_world_key = key
        self._static_world_batches = batches
        self._static_camera_bounds = camera_bounds
        self._static_camera_volumes = camera_volumes
        self._recent_coast_views[key] = (batches, camera_bounds, camera_volumes, self._animals)
        if len(self._recent_coast_views) > 2:
            del self._recent_coast_views[next(iter(self._recent_coast_views))]
        return batches

    def _assemble_hq_world_parts(self, game, eye_cam, sim_time, include_viewmodel, player_cam, swimming, doors):
        """Assemble dynamic gameplay world parts (cabin door, fish, food, projectiles, rod/weapons)."""
        parts = list(doors)
        p_cam = player_cam if player_cam is not None else eye_cam
        sub = self.subdiv_level

        # 2. Dynamic Cooked Food Dishes on worktable
        from .game import RECIPES
        for rec_id, (fx, fy, fz) in game.cooked_props:
            rec = next(r for r in RECIPES if r["id"] == rec_id)
            parts.append(RenderPart(_cached("food_dish", lambda: cylinder(0.14, 0.09, 10)),
                                    Material(color=rec["color"], metallic=0.25, roughness=0.28),
                                    Transform((fx, fy, fz)), tag="food"))

        # 3. M4 Anatomical 3D Tropical Reef Fish Schools (species ID passed via texture_scale!)
        species_ids = {
            "butterflyfish": 1.0,
            "mackerel": 2.0,
            "silverside": 3.0,
            "stingray": 4.0,
            "moon_jelly": 5.0,
        }
        for fish in game.nearby_fish(eye_cam.z, 44):
            if not fish.alive:
                continue
            if (fish.x-eye_cam.x)**2 + (fish.z-eye_cam.z)**2 + (fish.y-eye_cam.height)**2 > 44.0**2:
                continue
            # A sleeping school can still be visible after a wind or tide change.
            fish_y = fish.submerged_y(self.sea_level - self.wave_depth) if game.expanded_coast else fish.y
            info = SPECIES_INFO[fish.species]
            wag_rate = 16.0 if fish.flee_timer > 0 else 7.5
            local_time = game.sections[fish.section].motion_time if fish.section >= 0 else sim_time
            wag = math.sin(local_time * wag_rate + fish.phase) * (15.0 if fish.flee_timer > 0 else 8.0)
            mat = Material(
                color=info["color"], metallic=info["metallic"], roughness=info["roughness"],
                texture="plain",
                texture_scale=species_ids.get(fish.species, 3.0),
            )
            em = 0.16 if fish.species == "moon_jelly" else 0.0
            parts.append(RenderPart(
                hq_fish_mesh(fish.species, subdiv_level=lod_for_distance(sub, math.hypot(fish.x - eye_cam.x, fish.z - eye_cam.z))), mat,
                Transform((fish.x, fish_y, fish.z), (0.0, math.degrees(fish.yaw) + wag, 0.0)),
                emissive=em, tag="fish", cast_shadow=(fish_y > -2.5), motion_time=local_time,
            ))

        # 8. Airborne Leaping Fish (How to Fish shoot-bonus target!)
        f = game.fishing
        if f.state == "leaping" and not f.leap_shot:
            info = SPECIES_INFO[f.hooked_species]
            spin = f.timer * 320.0
            parts.append(RenderPart(
                hq_fish_mesh(f.hooked_species, subdiv_level=sub),
                Material(
                    color=info["color"], metallic=0.65, roughness=0.18,
                    texture="plain", texture_scale=species_ids.get(f.hooked_species, 3.0),
                ),
                Transform((f.leap_x, f.leap_y, f.leap_z), (spin * 0.4, spin, 0.0), (1.45, 1.45, 1.45)),
                emissive=0.35, tag="leaping_fish", cast_shadow=True,
            ))

        # 9. Active Projectiles & Splash/Bubble Particles
        bolt_m = _cached("proj_bolt", lambda: _transform_mesh(cylinder(0.032, 0.55, 8), rot=(90, 0, 0)))
        for p in game.projectiles:
            pyaw = math.degrees(math.atan2(p.vx, p.vz))
            ph = math.hypot(p.vx, p.vz) or 1e-4
            ppitch = -math.degrees(math.atan2(p.vy, ph))
            col = (0.35, 0.95, 1.0) if p.blast > 0 else (1.0, 0.85, 0.30)
            parts.append(RenderPart(
                bolt_m, Material(color=col, metallic=0.85, roughness=0.18),
                Transform((p.x, p.y, p.z), (ppitch, pyaw, 0.0)),
                emissive=0.85, tag="projectile", cast_shadow=False,
            ))

        drop_m = _cached("particle_sph", lambda: sphere(0.5, rings=4, segments=6))
        for pt in game.particles:
            s = pt.size * (1.0 - 0.5 * pt.age / pt.life)
            parts.append(RenderPart(
                drop_m, Material(color=pt.color, roughness=0.25),
                Transform((pt.x, pt.y, pt.z), (0, 0, 0), (s, s, s)),
                emissive=0.30, tag="particle", cast_shadow=False,
            ))

        if not game.equipment_enabled:
            return parts

        # 10. M4 Enhanced Flexing 3D Fishing Rod (+ Line & Bobber) OR Detailed First-Person Weapon!
        cy, sy = math.cos(p_cam.yaw), math.sin(p_cam.yaw)
        cp, sp = math.cos(p_cam.pitch), math.sin(p_cam.pitch)
        right = np.array([cy, 0.0, -sy], np.float32)
        fwd = np.array([sy * cp, sp, cy * cp], np.float32)
        up = np.array([-sy * sp, cp, -cy * sp], np.float32)

        show_rod = (
            (game.weapon == "rod" or f.state in ("casting", "waiting", "qte"))
            and (not swimming or f.state != "idle")
            and eye_cam.height > self.sea_level - 0.20
        )
        if show_rod and game.enabled:
            if include_viewmodel:
                rod_origin = (np.array([eye_cam.x, eye_cam.height, eye_cam.z], np.float32)
                              + right * 0.34 + up * (-0.34 + math.sin(sim_time * 2.5) * 0.01) + fwd * 0.52)
            else:
                h_fwd = np.array([sy, 0.0, cy], np.float32)
                rod_origin = np.array([p_cam.x, p_cam.height - 0.35, p_cam.z], np.float32) + right * 0.20 + h_fwd * 0.42
                fwd = h_fwd
                up = np.array([0.0, 1.0, 0.0], np.float32)

            cast_ang, bend = 0.25, 0.05
            if f.state == "casting":
                u = min(1.0, f.timer / 0.48)
                cast_ang = 1.05 - 1.25 * u
                bend = 0.30 * math.sin(u * math.pi)
            elif f.state == "waiting":
                cast_ang = 0.18 + 0.04 * math.sin(sim_time * 3.0)
                bend = 0.14
            elif f.state == "qte":
                cast_ang = 0.28 + 0.38 * f.hand_pull
                bend = 0.22 + 0.78 * f.tension

            rod_parts, tip_pos = hq_fishing_rod_parts(rod_origin, right, up, fwd, bend=bend, cast_pitch=cast_ang)
            if not include_viewmodel:
                for rp in rod_parts:
                    rp.tag = "fishing_rod_world"
            parts.extend(rod_parts)

            if f.state in ("casting", "waiting", "qte"):
                bob_p = np.array([f.bob_x, f.bob_y, f.bob_z], np.float32)
                parts.extend(build_fishing_line_parts(tip_pos, bob_p, tension=f.tension if f.state == "qte" else 0.25))
                parts.append(RenderPart(
                    _cached("bob_top", lambda: sphere(0.11, rings=6, segments=10)),
                    Material(color=(0.95, 0.20, 0.18), roughness=0.22),
                    Transform((f.bob_x, f.bob_y + 0.05, f.bob_z)), emissive=0.25, tag="bobber", cast_shadow=False,
                ))
                parts.append(RenderPart(
                    _cached("bob_bot", lambda: sphere(0.10, rings=6, segments=10)),
                    Material(color=(0.96, 0.96, 0.94), roughness=0.28),
                    Transform((f.bob_x, f.bob_y - 0.04, f.bob_z)), emissive=0.10, tag="bobber", cast_shadow=False,
                ))
        elif include_viewmodel and game.enabled and game.weapon != "rod":
            recoil_back = game.recoil * 0.14
            bob_y = math.sin(sim_time * 3.0) * 0.012
            origin = (np.array([eye_cam.x, eye_cam.height, eye_cam.z], np.float32)
                      + right * 0.32 + up * (-0.30 + bob_y) + fwd * (0.66 - recoil_back))
            pitch_deg = -math.degrees(eye_cam.pitch) - game.recoil * 8.0
            yaw_deg = math.degrees(eye_cam.yaw)
            for wm, wmat in hq_weapon_parts(game.weapon, subdiv_level=sub):
                parts.append(RenderPart(
                    wm, wmat,
                    Transform((float(origin[0]), float(origin[1]), float(origin[2])),
                              (pitch_deg, yaw_deg, 0.0), (0.56, 0.56, 0.56)),
                    tag="viewmodel", cast_shadow=False,
                ))

        return parts

    def _step_ambient_particles(self, dt: float, eye_cam, player_cam, cam_state, game):
        """Advance & spawn 3D coastal surf spray, rock splashes, underwater bubbles & BBQ embers."""
        dt = float(np.clip(dt, 0.0, 0.05))
        rng = self._fx_rng
        alive = []
        for p in self._fx_particles:
            p[7] += dt
            if p[7] >= p[8]:
                continue
            kind = p[9]
            if kind == 0:  # airborne water spray droplet
                p[4] -= 5.8 * dt
                if p[1] < self.sea_level - 0.05:
                    continue
            elif kind == 1:  # delicate underwater rising air micro-bubble
                p[4] += 0.22 * dt
                p[3] += math.sin(self.sim_time * 4.2 + p[0] * 6.0 + p[2] * 3.0) * 0.14 * dt
                p[5] += math.cos(self.sim_time * 3.8 + p[2] * 5.5) * 0.14 * dt
                if p[1] > self.sea_level - 0.05:
                    continue
            else:  # rising BBQ grill ember
                p[4] += 0.25 * dt
                p[3] += math.sin(self.sim_time * 5.0 + p[2] * 6.0) * 0.35 * dt
            p[0] += p[3] * dt
            p[1] += p[4] * dt
            p[2] += p[5] * dt
            alive.append(p)
        self._fx_particles = alive[-180:]

        wind_f = self.sea["wind_factor"]
        # 1. Curved swash-zone breaking spray droplets + rock splashes
        if eye_cam.height > self.sea_level - 0.2:
            # Fine effervescent surf spray bursting right along the curved advancing swash bore!
            for _ in range(round(6 * wind_f)):
                sz = float(eye_cam.z + rng.uniform(-16.0, 16.0))
                sh_x = float(tropical_shore_x(sz))
                sx = sh_x + float(rng.uniform(-4.2, 2.2))
                if (sx - eye_cam.x) ** 2 + (sz - eye_cam.z) ** 2 > 22.0 ** 2:
                    continue
                bed = float(coastal_height(sx, sz))
                if -0.35 <= bed - self.sea_level <= 0.34:
                    self._fx_particles.append([
                        sx, max(self.sea_level + 0.06, bed + 0.05), sz,
                        float(rng.uniform(-1.3, 0.3)), float(rng.uniform(0.55, 1.65) * max(0.6, wind_f)), float(rng.uniform(-0.5, 0.5)),
                        float(rng.uniform(0.024, 0.056)), 0.0, float(rng.uniform(0.32, 0.65)), 0,
                    ])
            # Splashes kicking off nearby sea-stacks & boulders standing in the waves
            if game is not None and wind_f > 0.:
                for rx, rz, rsc, _, _ in game.rocks:
                    if (rx - eye_cam.x) ** 2 + (rz - eye_cam.z) ** 2 < 26.0 ** 2 and float(coastal_height(rx, rz)) < self.sea_level:
                        if rng.random() < 0.45 * wind_f:
                            ang = float(rng.uniform(0.0, math.tau))
                            rr = (1.35 + float(rng.uniform(0.0, 0.5))) * rsc
                            self._fx_particles.append([
                                rx + math.cos(ang) * rr, self.sea_level + 0.08, rz + math.sin(ang) * rr,
                                math.cos(ang) * float(rng.uniform(0.4, 1.3)), float(rng.uniform(0.9, 2.2) * max(0.65, wind_f)),
                                math.sin(ang) * float(rng.uniform(0.4, 1.3)),
                                float(rng.uniform(0.038, 0.075)), 0.0, float(rng.uniform(0.42, 0.78)), 0,
                            ])
            # Continuous wake droplets when player swims on water surface
            if (player_cam is not None and cam_state is not None and cam_state.locomotion == "swim"
                    and -.25 < player_cam.height - self.sea_level < 1.2 and cam_state.speed > .6):
                for _ in range(2):
                    self._fx_particles.append([
                        player_cam.x + float(rng.uniform(-0.35, 0.35)), self.sea_level + 0.06, player_cam.z + float(rng.uniform(-0.35, 0.35)),
                        float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.9, 2.0)), float(rng.uniform(-1.0, 1.0)),
                        float(rng.uniform(0.035, 0.065)), 0.0, float(rng.uniform(0.32, 0.58)), 0,
                    ])
        else:
            # 2. Delicate tiny translucent underwater micro-bubbles rising in slender reef streams!
            for _ in range(4):
                # Spawn tiny clusters of 2-3 varied micro-bubbles (4mm..16mm diameter -> subtle, never white snowballs!)
                bx = float(eye_cam.x + rng.uniform(-6.5, 6.5))
                bz = float(eye_cam.z + rng.uniform(-6.5, 6.5))
                bed = float(coastal_height(bx, bz))
                low = max(bed + 0.12, eye_cam.height - 2.6)
                high = min(self.sea_level - 0.18, eye_cam.height + 1.4)
                if low < high:
                    by = float(rng.uniform(low, high))
                    n_cl = 2 if rng.random() < 0.65 else 3
                    for ci in range(n_cl):
                        rad_b = float(rng.uniform(0.005, 0.015)) * (1.0 if ci == 0 else 0.72)
                        self._fx_particles.append([
                            bx + float(rng.uniform(-0.08, 0.08)),
                            by + float(rng.uniform(-0.10, 0.10)),
                            bz + float(rng.uniform(-0.08, 0.08)),
                            float(rng.uniform(-0.06, 0.06)),
                            float(rng.uniform(0.14, 0.42)),
                            float(rng.uniform(-0.06, 0.06)),
                            rad_b, 0.0, float(rng.uniform(1.4, 3.0)), 1,
                        ])

        # 3. Rising warm glowing embers above the camp BBQ grill
        if game is not None:
            gx, gz = game.grill_pos
            if (gx - eye_cam.x) ** 2 + (gz - eye_cam.z) ** 2 < 24.0 ** 2 and rng.random() < 0.55:
                gy = float(coastal_height(gx, gz)) + 0.88
                self._fx_particles.append([
                    gx + float(rng.uniform(-0.30, 0.30)), gy, gz + float(rng.uniform(-0.16, 0.16)),
                    float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.45, 0.95)), float(rng.uniform(-0.12, 0.12)),
                    float(rng.uniform(0.020, 0.042)), 0.0, float(rng.uniform(0.75, 1.45)), 2,
                ])

    def _build_batched_particles_mesh(self, entries) -> Mesh:
        """Vectorized batching of N tiny 3D droplets/bubbles into ONE single GPU Mesh draw call."""
        u = self._fx_unit
        n = len(entries)
        nv = len(u.positions)
        nf = len(u.faces)
        centers = np.array([[e[0], e[1], e[2]] for e in entries], dtype=np.float32)  # (N, 3)
        scales = np.array([e[6] * (1.0 - 0.55 * (e[7] / max(e[8], 1e-4))) for e in entries], dtype=np.float32)
        pos = (u.positions[None, :, :] * scales[:, None, None] + centers[:, None, :]).reshape(n * nv, 3)
        nrm = np.broadcast_to(u.normals[None, :, :], (n, nv, 3)).reshape(n * nv, 3).copy()
        uvs = np.broadcast_to(u.uvs[None, :, :], (n, nv, 2)).reshape(n * nv, 2).copy()
        offsets = (np.arange(n, dtype=np.int32) * nv)[:, None, None]
        fac = (u.faces[None, :, :] + offsets).reshape(n * nf, 3)
        return Mesh(pos, nrm, uvs, fac)

    @staticmethod
    def _wave_center(camera, game):
        # Long casts land beyond the normal 8 m half-width. Keep the bobber
        # and the angler inside the undamped part of the same wave grid.
        x, z = camera.x, camera.z
        if game and game.fishing.state in ("casting", "waiting", "qte", "leaping"):
            tx, _, tz = game.fishing.cast_target
            limit = (N//2 - 16) * DX
            x += max(-limit, min(limit, (tx-x)*.5))
            z += max(-limit, min(limit, (tz-z)*.5))
        return x, z

    def _inject_gameplay_contacts(self, player_cam, cam_state, game, dt=1/60):
        """Displace the water at the body and return it in the trailing wake."""
        if player_cam is not None:
            x, z = float(player_cam.x), float(player_cam.z)
            height = player_cam.height - self.sea_level
            prev = self._prev_player
            self._prev_player = (x, height, z)
            if prev and -.4 < height < 1.6 and coastal_height(x, z) < self.sea_level:
                dx, dy, dz = x-prev[0], height-prev[1], z-prev[2]
                travel = math.hypot(dx, dz)
                # Ignore camera resets and teleports, including changes to the dive depth.
                if travel < 1.25 and abs(dy) < .9:
                    if travel > .0001:
                        fx, fz = dx/travel, dz/travel
                        swim = cam_state is not None and cam_state.locomotion == "swim"
                        drag = min(.17, travel) * (92. if swim else 56.)
                        self.add_contact(x, z, .49, (dx*20, -drag, dz*20))
                        for side in (-1, 1):
                            sx, sz = -side*fz, side*fx
                            self.add_contact(x-.34*fx+.29*sx, z-.34*fz+.29*sz, .34,
                                             (sx*drag*.25, drag*.5, sz*drag*.25))
                    if abs(height) < .35 and abs(dy) > .002:
                        self.add_contact(x, z, .44, (0., dy*56., 0.))

        if game is None or not game.enabled:
            return
        live = set()
        for r in game.ripples:
            key = (r.born, r.x, r.z, r.strength)
            live.add(key)
            if key not in self._seen_ripples:
                self.add_contact(r.x, r.z, .58, (0., -14.*r.strength, 0.))
        self._seen_ripples = live
        f = game.fishing
        if f.state == "qte":
            tug = math.sin(self.sim_time * (14. if f.fish_thrashing else 7.))
            self.add_contact(f.bob_x, f.bob_z, .42, (0., 240.*dt*tug*(.5+f.tension), 0.))
        for x, z, fx, fz, strength in game.surface_wakes:
            kick = strength * 110.
            self.add_contact(x, z, .24, (fx*kick, -kick, fz*kick))
            self.add_contact(x-.32*fx, z-.32*fz, .24, (-fx*kick, kick, -fz*kick))
        game.surface_wakes.clear()

        # The foam pass knows the instantaneous wave height, including breaking
        # waves. Send nearby shell beds and intertidal animals once per tick.
        if player_cam and game.sections and self.sim_accum + dt >= DT - 1e-9:
            index = coastal_chunk(player_cam.z)
            for section in game.sections[max(0, index-1):index+2]:
                for site, height, radius in section.intertidal:
                    kind, x, y, z, _, _ = site
                    if abs(x-player_cam.x) > 8 or abs(z-player_cam.z) > 8:
                        continue
                    kick = 0.
                    if kind in MOBILE_SHORE:
                        _, _, activity = shore_motion(kind, x, z, section.motion_time)
                        pose = habitat_pose(*site, section.motion_time, section.rise)
                        x, y, z = pose[:3, 3]
                        kick = activity * min(1., 2. / SHORE_PERIOD[kind])
                    # GPU tests the moving waterline, including the incoming crest.
                    if y - .86 < self.sea_level < y + height + .86 and len(self._pending_contacts) < MAX_CONTACTS:
                        self._pending_contacts.append((x, z, max(.24, radius), y, y+height, kick, -2))

    # ------------------------------------------------------------------
    # Main Frame Render (to Swapchain or Offscreen Capture)
    # ------------------------------------------------------------------
    def render(self, camera, scene, game=None, dt: float = 1.0 / 60.0,
               third_person: bool = False, cam_state=None,
               highlight_selected: bool = False, show_light: bool = False,
               target_view=None, copy_to_staging: bool = False):
        """Execute the full 6-pass desktop high-precision Vulkan/OpenGL frame."""
        track_eye = cam_state is not None and cam_state.initialized
        if track_eye:
            eye_cam = cam_state.eye_camera(camera)
            show_char = cam_state.boom_blend > 0.14
            show_vm = cam_state.boom_blend < 0.35
        else:
            eye_cam = camera
            show_char = False
            show_vm = not third_person

        bounds = []
        volumes = []
        static_batches, doors = (), ()
        animals = []
        door_group = None

        def instance_volume(mesh, transform):
            if abs(np.linalg.det(transform[:3, :3])) < 1e-12:
                return ()
            key = id(mesh)
            if key not in self._camera_mesh_volumes:
                if len(self._camera_mesh_volumes) >= 256:
                    self._camera_mesh_volumes.clear()
                self._camera_mesh_volumes[key] = MeshVolume(mesh)
            return ((self._camera_mesh_volumes[key], np.linalg.inv(transform)),)

        if game is not None:
            static_batches = self._get_static_world_batches(game, self.subdiv_level, eye_cam)
            bounds.extend(self._static_camera_bounds)
            if third_person:
                volumes.extend(self._static_camera_volumes)
            for site, pieces in self._animals:
                kind, x, y, z, size, yaw = site
                section = game.sections[coastal_chunk(z)]
                pose = habitat_pose(*site, section.motion_time, section.rise)
                group = None
                if kind in MOBILE_SHORE and kind != "seaweed" and math.hypot(x-eye_cam.x, z-eye_cam.z) < 4:
                    group = len(bounds)
                    boxes = np.asarray([mesh_bounds(mesh, pose) for mesh, _, _ in pieces])
                    bounds.append(np.stack((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0))))
                    if third_person:
                        volumes.append(tuple(v for mesh, _, _ in pieces for v in instance_volume(mesh, pose)))
                animals.append((pieces, pose, group))
            cx, cz = game.cabin_pos
            doors = tuple(p for p in hq_cabin_parts(cx, cz, float(coastal_height(cx, cz)), game.door_open, scale=game.cabin_scale)
                          if p.tag == "cabin_door")
            if doors:
                door_group = len(bounds)
                door_bounds = np.asarray([mesh_bounds(door.mesh, door.transform.matrix()) for door in doors])
                bounds.append(np.stack((door_bounds[:, 0].min(axis=0), door_bounds[:, 1].max(axis=0))))
                if third_person:
                    volumes.append(tuple(volume for door in doors
                                         for volume in instance_volume(door.mesh, door.transform.matrix())))

        # Use the same subdivided mesh and transform for drawing and camera blocking.
        scene_draws = []
        for obj in scene.objects:
            mesh = obj.mesh
            obj_x, obj_y, obj_z = obj.transform.position
            detail = lod_for_distance(self.subdiv_level,
                                      math.hypot(obj_x - eye_cam.x, obj_y - eye_cam.height, obj_z - eye_cam.z))
            if detail > 0 and obj.primitive in ("cube", "sphere", "cylinder", "cone", "prism", "frustum"):
                ck = (id(mesh), detail)
                sm = self._subdiv_scene_cache.get(ck)
                if sm is None:
                    sm = loop_subdivide(mesh, levels=detail,
                                        crease_angle_deg=180.0 if obj.primitive == "sphere" else 72.0)
                    self._subdiv_scene_cache[ck] = sm
                mesh = sm
            transform = obj.transform.matrix()
            group = None
            if len(mesh.faces):
                group = len(bounds)
                bounds.append(mesh_bounds(mesh, transform))
                if third_person:
                    volumes.append(instance_volume(mesh, transform))
            scene_draws.append((obj, mesh, transform, group))

        fov_y = float(cam_state.fov_y) if cam_state is not None else 60.0
        near = 0.14
        half_h = near * math.tan(math.radians(fov_y) * 0.5)
        half_w = half_h * self.width / self.height
        clearance = math.sqrt(near * near + half_h * half_h + half_w * half_w) + 0.015
        anchor = np.array((camera.x, camera.height, camera.z))
        desired = (eye_cam.x, eye_cam.height, eye_cam.z)
        occluded = None
        if third_person:
            time_at_draw = self.sim_time + float(np.clip(dt, 0.0, 0.05))
            occluded = occluding_scenery(desired, bounds, volumes, time_at_draw,
                                         self.sea["wind_factor"])
            self._previous_eye = self._previous_eye_anchor = None
        else:
            previous = None
            if track_eye and self._previous_eye_anchor is not None:
                if np.linalg.norm(anchor - self._previous_eye_anchor) < 2.0:
                    previous = self._previous_eye
            max_eye_step = 12.0 * min(dt, 0.05) if dt > 0.0 else None
            eye = constrain_eye(anchor, desired, bounds, coastal_height, clearance, previous, max_eye_step)
            self._previous_eye = eye if track_eye else None
            self._previous_eye_anchor = anchor if track_eye else None
            eye_cam = replace(eye_cam, x=float(eye[0]), height=float(eye[1]), z=float(eye[2]))
            if show_char and np.linalg.norm(eye - anchor) < 0.75:
                show_char, show_vm = False, True

        clock = game.clock if game is not None else None
        self.sea_level = game.sea_level if clock else tide_height(self.sim_time)
        self._ensure_terrain_and_bathymetry(eye_cam)
        self._inject_gameplay_contacts(camera, cam_state, game, dt)
        self._step_ambient_particles(dt, eye_cam, camera, cam_state, game)

        # Snap clipmap center to 2.0m grid steps around player/eye so vertices never swim!
        clip_cx = round(eye_cam.x / 2.0) * 2.0
        clip_cz = round(eye_cam.z / 2.0) * 2.0

        light = scene.light
        if clock:
            clock.illuminate(light)
        sun = np.asarray(light.sun_direction, np.float32)
        sn = float(np.linalg.norm(sun))
        sun = sun / sn if sn > 1e-6 else np.array([0.42, 0.78, -0.46], np.float32)

        vp, inv_vp, right, up, fwd = reversed_z_view_proj(eye_cam, self.width, self.height, fov_y_deg=fov_y, near=near)
        csm_near_ctr = np.array([eye_cam.x + fwd[0] * 7.5, 0.0, eye_cam.z + fwd[2] * 7.5], np.float32)
        csm_far_ctr = np.array([eye_cam.x + fwd[0] * 26.0, 0.0, eye_cam.z + fwd[2] * 26.0], np.float32)
        near_vp = csm_light_vp(sun, csm_near_ctr, extent=18.0)
        far_vp = csm_light_vp(sun, csm_far_ctr, extent=90.0)

        preset = self.sea
        csm_active = self.csm_enabled and getattr(light, "shadows", True)
        bath_inv = 1.0 / (2.0 * BATH_HALF_SPAN)

        # Step Pass 0 (Ocean FFT + 2D Wave PDE + Foam/Swash)
        enc = self.device.create_command_encoder()
        self._advance_ocean_sim(enc, dt, *self._wave_center(camera, game))
        storm = min(1., max(0., (self.wind_speed / DEFAULT_WIND - 1.) / 4.))

        # Upload the same linear tint and sea level to all render passes.
        frame_data = np.concatenate([
            vp.T.ravel(),
            inv_vp.T.ravel(),
            near_vp.T.ravel(),
            far_vp.T.ravel(),
            np.array([eye_cam.x, eye_cam.height, eye_cam.z, self.sim_time], np.float32),
            np.array([sun[0], sun[1], sun[2], light.sun_intensity * (1. - .78 * storm)], np.float32),
            np.array([light.position[0], light.position[1], light.position[2], light.intensity], np.float32),
            np.array([light.color[0], light.color[1], light.color[2],
                      light.ambient * (1. - .32 * storm) * (clock.ambient_scale if clock else 1.)], np.float32),
            np.array([right[0], right[1], right[2], self.width / float(self.height)], np.float32),
            np.array([up[0], up[1], up[2], 0.14], np.float32),
            np.array([fwd[0], fwd[1], fwd[2], 1.0 if eye_cam.height < self.sea_level - 0.02 else 0.0], np.float32),
            np.array([float(self.width), float(self.height), self.shadow_strength if csm_active else 0., self.ao_strength if self.ssao_enabled else 0.], np.float32),
            np.array([1.0 if self.ssr_enabled else 0.0, 1.0 if self.caustics_enabled else 0.0,
                      1.0 if self.foam_enabled else 0.0, 1.0 if self.aces_enabled else 0.0], np.float32),
            np.array([float(self.sim_origin[0]), float(self.sim_origin[1]), DX, float(N)], np.float32),
            np.array([float(self._bath_origin[0]), float(self._bath_origin[1]), bath_inv, bath_inv], np.float32),
            np.array([float(BATH_SIZE), float(BATH_SIZE), preset["swell"], preset["wind_factor"]], np.float32),
            np.array([clip_cx, clip_cz, 16.0, self.exposure], np.float32),
            np.array([float(np.clip(self.ui_blur, 0.0, 1.0)), clock.daylight if clock else 1.,
                      float(clock.moon) if clock else 0., 0.], np.float32),
            np.array([self.wave_depth, self.cloud_clock, self.wind_speed / DEFAULT_WIND, self.reflectance], np.float32),
            np.array([*(clock.light_rgb if clock else (1., .96, .89)), self.sea_level], np.float32),
        ]).astype(np.float32)
        self.queue.write_buffer(self.frame_buf, 0, frame_data.tobytes())

        # Collect world, translucent bubble/mist FX, and viewmodel draw calls
        draws = []
        fx_draws = []
        vm_draws = []
        slot = 0

        def push_draw(mesh_gpu, model_mat, color, metallic=0.0, roughness=0.55,
                      texture="plain", tex_scale=4.0, emissive=0.0, selected=False,
                      is_terrain=False, mat_kind=0.0, wind_sway=0.0,
                      cast_shadow=True, is_vm=False, is_fx=False, index_ranges=None):
            nonlocal slot
            if slot >= MAX_DRAWS or index_ranges == []:
                return
            vbuf, ibuf, count, wbuf, _ = mesh_gpu
            row = self._obj_staging[slot]
            row[:16] = model_mat.T.ravel()
            row[16:20] = (color[0], color[1], color[2], emissive)
            row[20:24] = (metallic, roughness, TEX_IDS.get(texture, 0.0), tex_scale)
            row[24:28] = (1.0 if selected else 0.0, 1.0 if is_terrain else 0.0, mat_kind, wind_sway)
            entries = vm_draws if is_vm else fx_draws if is_fx else draws
            for start, length in (index_ranges if index_ranges is not None else ((0, count),)):
                entries.append((slot, vbuf, ibuf, length, wbuf, cast_shadow, start))
            slot += 1

        ident = np.eye(4, dtype=np.float32)
        # Slot 0: Adaptive High-Precision Beach & Seabed Terrain
        push_draw(self._terrain_gpu, ident, (0.78, 0.70, 0.50), roughness=0.85, is_terrain=True, cast_shadow=False)

        # User-created Scene Objects (with live Loop Subdivision demo support on primitives!)
        for i, (obj, mesh, transform, group) in enumerate(scene_draws):
            if occluded is not None and group is not None and occluded[group]:
                continue
            mgpu = self._upload_mesh(mesh)
            mat = obj.material
            push_draw(
                mgpu, transform, mat.color,
                metallic=mat.metallic, roughness=mat.roughness,
                texture=mat.texture, tex_scale=mat.texture_scale,
                selected=(highlight_selected and i == scene.selected),
                mat_kind=5.0 if obj.primitive in ("obj", "nurbs") else 0.0,
                cast_shadow=True,
            )

        # Articulated 3D Fisherman / Diver Character
        if show_char and cam_state is not None:
            f_state = game.fishing.state if game is not None else "idle"
            f_tens = game.fishing.tension if game is not None else 0.0
            for part in build_character_parts(camera, cam_state, self.sim_time, f_state, f_tens):
                mgpu = self._upload_mesh(part.mesh)
                mat = part.material
                push_draw(
                    mgpu, part.transform.matrix(), mat.color,
                    metallic=mat.metallic, roughness=mat.roughness,
                    texture=mat.texture, tex_scale=mat.texture_scale,
                    emissive=part.emissive, cast_shadow=part.cast_shadow,
                )

        # M4 High-Precision Coastal World (GPU-batched static chunks + dynamic gameplay props!)
        if game is not None:
            for (mgpu, col, met, rgh, tex, tsc, em, mk, sway, csh, groups) in static_batches:
                ranges = None if occluded is None else visible_index_ranges(mgpu[2], groups, occluded)
                # For pelagic batches the cached scale slot stores the section.
                if mk == 8.0:
                    section = game.sections[int(tsc)] if game.sections else None
                    sway = section.motion_time if section else self.sim_time
                    tsc = 0.
                push_draw(
                    mgpu, ident, col, metallic=met, roughness=rgh,
                    texture=tex, tex_scale=tsc, emissive=em,
                    mat_kind=mk, wind_sway=sway, cast_shadow=csh, index_ranges=ranges,
                )
            for pieces, pose, group in animals:
                if occluded is not None and group is not None and occluded[group]:
                    continue
                for mesh, color, glow in pieces:
                    push_draw(self._upload_mesh(mesh), pose, color, roughness=.72,
                              mat_kind=10., emissive=glow, cast_shadow=pose[1, 3] > -1.)
            is_swim = cam_state is not None and cam_state.swim_blend > 0.4
            if occluded is not None and door_group is not None and occluded[door_group]:
                doors = ()
            parts = self._assemble_hq_world_parts(game, eye_cam, self.sim_time, show_vm, camera, is_swim, doors)
            for part in parts:
                mgpu = self._upload_mesh(part.mesh)
                mat = part.material
                mk, sway = _mat_kind_and_sway(part.tag)
                if mk == 4.0:
                    sway = part.motion_time if part.motion_time is not None else self.sim_time
                is_vm = part.tag in ("viewmodel", "fishing_rod")
                push_draw(
                    mgpu, part.transform.matrix(), mat.color,
                    metallic=mat.metallic, roughness=mat.roughness,
                    texture=mat.texture, tex_scale=mat.texture_scale,
                    emissive=part.emissive, mat_kind=mk, wind_sway=sway,
                    cast_shadow=part.cast_shadow and not is_vm, is_vm=is_vm,
                )

        if show_light:
            mgpu = self._upload_mesh(self._lamp_mesh)
            push_draw(mgpu, Transform(light.position).matrix(), light.color,
                      emissive=1.5, cast_shadow=False)

        # Batched Translucent Glassy Underwater Micro-Bubbles, Airborne Sea Mist & Grill Embers
        uw_bub_pts = [p for p in self._fx_particles if p[9] == 1]
        if uw_bub_pts:
            bmesh = self._build_batched_particles_mesh(uw_bub_pts)
            bgpu = self._upload_mesh(bmesh, key="__batch_uwbub__", force=True)
            push_draw(
                bgpu, ident, (0.72, 0.96, 1.0),
                metallic=0.0, roughness=0.06, tex_scale=1.0,
                emissive=0.0, cast_shadow=False, is_fx=True,
            )
        air_spray_pts = [p for p in self._fx_particles if p[9] == 0]
        if air_spray_pts:
            smesh = self._build_batched_particles_mesh(air_spray_pts)
            sgpu = self._upload_mesh(smesh, key="__batch_spray__", force=True)
            push_draw(
                sgpu, ident, (0.94, 0.98, 1.0),
                metallic=0.0, roughness=0.14, tex_scale=0.0,
                emissive=0.0, cast_shadow=False, is_fx=True,
            )
        ember_pts = [p for p in self._fx_particles if p[9] == 2]
        if ember_pts:
            emesh = self._build_batched_particles_mesh(ember_pts)
            egpu = self._upload_mesh(emesh, key="__batch_ember__", force=True)
            push_draw(egpu, ident, (1.0, 0.48, 0.12), roughness=0.35, emissive=1.85, cast_shadow=False)

        self.queue.write_buffer(self.obj_buf, 0, self._obj_staging[:slot].tobytes())

        # Pass 1: Dual-Cascade CSM Soft Shadows
        if csm_active:
            for csm_pipe, csm_view in ((self.pipe_csm_near, self.csm_near_view),
                                       (self.pipe_csm_far, self.csm_far_view)):
                sp = enc.begin_render_pass(
                    color_attachments=[],
                    depth_stencil_attachment={
                        "view": csm_view, "depth_load_op": "clear",
                        "depth_store_op": "store", "depth_clear_value": 1.0,
                    },
                )
                sp.set_pipeline(csm_pipe)
                sp.set_bind_group(0, self.bg_csm0)
                for s, vb, ib, cnt, _wb, cast_sh, start in draws:
                    if not cast_sh:
                        continue
                    sp.set_bind_group(1, self.bg_obj, [s * OBJ_STRIDE])
                    sp.set_vertex_buffer(0, vb)
                    sp.set_index_buffer(ib, "uint32")
                    sp.draw_indexed(cnt, first_index=start)
                sp.end()

        # Pass 2: 4x MSAA Opaque HDR + G-Buffer (Sky + Sand/Seabed + World)
        # Keep hdr_msaa & depth_msaa stored, while resolving 1x opaque_color & opaque_gbuf!
        op = enc.begin_render_pass(
            color_attachments=[
                {"view": self.hdr_msaa_view, "resolve_target": self.opaque_color_view,
                 "load_op": "clear", "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)},
                {"view": self.gbuf_msaa_view, "resolve_target": self.opaque_gbuf_view,
                 "load_op": "clear", "store_op": "discard", "clear_value": (0.0, 1.0, 0.0, 600.0)},
            ],
            depth_stencil_attachment={
                "view": self.depth_msaa_view, "depth_load_op": "clear",
                "depth_store_op": "store", "depth_clear_value": 0.0,
            },
        )
        bg_w0 = self.bg_world0[self.foam_phase]
        op.set_pipeline(self.pipe_sky)
        op.set_bind_group(0, bg_w0)
        op.draw(3)

        op.set_pipeline(self.pipe_opaque_wire if self.wireframe else self.pipe_opaque)
        op.set_bind_group(0, bg_w0)
        for s, vb, ib, cnt, wb, _, start in draws:
            op.set_bind_group(1, self.bg_obj, [s * OBJ_STRIDE])
            op.set_vertex_buffer(0, vb)
            if self.wireframe:
                op.set_index_buffer(wb, "uint32")
                op.draw_indexed(cnt * 2, first_index=start * 2)
            else:
                op.set_index_buffer(ib, "uint32")
                op.draw_indexed(cnt, first_index=start)
        op.end()

        # Pass 3: Half-Res SSAO + Depth-Aware Bilateral Blur + Apply onto 1x opaque_color
        if self.ssao_enabled:
            p3a = enc.begin_render_pass(
                color_attachments=[{"view": self.ssao_raw_view, "load_op": "clear", "store_op": "store", "clear_value": (1, 1, 1, 1)}]
            )
            p3a.set_pipeline(self.pipe_ssao)
            p3a.set_bind_group(0, self.bg_ssao)
            p3a.draw(3)
            p3a.end()

            p3b = enc.begin_render_pass(
                color_attachments=[{"view": self.ssao_blur_view, "load_op": "clear", "store_op": "store", "clear_value": (1, 1, 1, 1)}]
            )
            p3b.set_pipeline(self.pipe_ssao_blur)
            p3b.set_bind_group(0, self.bg_ssao_blur)
            p3b.draw(3)
            p3b.end()

            # Ground underwater & refracted opaque scene with SSAO before water refracts it!
            p3c = enc.begin_render_pass(
                color_attachments=[{"view": self.opaque_color_view, "load_op": "load", "store_op": "store"}]
            )
            p3c.set_pipeline(self.pipe_ao_apply_1x)
            p3c.set_bind_group(0, self.bg_ao_apply_1x)
            p3c.draw(3)
            p3c.end()

        # Pass 4a: Apply SSAO to 4x MSAA HDR + Draw Physical Optical Ocean Clipmap (4x MSAA Reversed-Z)
        has_vm = len(vm_draws) > 0
        w_attach = {
            "view": self.hdr_msaa_view,
            "load_op": "load",
            "store_op": "store" if has_vm else "discard",
        }
        if not has_vm:
            w_attach["resolve_target"] = self.scene_hdr_view
        p4 = enc.begin_render_pass(
            color_attachments=[w_attach],
            depth_stencil_attachment={
                "view": self.depth_msaa_view, "depth_load_op": "load",
                "depth_store_op": "discard",
            },
        )
        if self.ssao_enabled:
            p4.set_pipeline(self.pipe_ao_apply_4x)
            p4.set_bind_group(0, self.bg_ao_apply_4x)
            p4.draw(3)

        p4.set_pipeline(self.pipe_water_wire if self.wireframe else self.pipe_water)
        p4.set_bind_group(0, self.bg_water[(self.wave_phase, self.foam_phase)])
        if self.wireframe:
            p4.set_index_buffer(self.clip_wire_buf, "uint32")
            p4.draw_indexed(self.clip_wire_count)
        else:
            p4.set_index_buffer(self.clip_idx_buf, "uint32")
            p4.draw_indexed(self.clip_idx_count)
        if fx_draws and not self.wireframe:
            p4.set_pipeline(self.pipe_bubble_fx)
            p4.set_bind_group(0, bg_w0)
            for s, vb, ib, cnt, _wb, _, start in fx_draws:
                p4.set_bind_group(1, self.bg_obj, [s * OBJ_STRIDE])
                p4.set_vertex_buffer(0, vb)
                p4.set_index_buffer(ib, "uint32")
                p4.draw_indexed(cnt, first_index=start)
        p4.end()

        # Pass 4b: Crisp First-Person Viewmodel (Held Gun / Fishing Rod) -> Resolve to scene_hdr
        if has_vm:
            p4b = enc.begin_render_pass(
                color_attachments=[
                    {"view": self.hdr_msaa_view, "resolve_target": self.scene_hdr_view,
                     "load_op": "load", "store_op": "discard"},
                    {"view": self.gbuf_msaa_view, "load_op": "clear", "store_op": "discard",
                     "clear_value": (0.0, 1.0, 0.0, 600.0)},
                ],
                depth_stencil_attachment={
                    "view": self.depth_msaa_view, "depth_load_op": "clear",
                    "depth_store_op": "discard", "depth_clear_value": 0.0,
                },
            )
            p4b.set_pipeline(self.pipe_viewmodel)
            p4b.set_bind_group(0, bg_w0)
            for s, vb, ib, cnt, _wb, _, start in vm_draws:
                p4b.set_bind_group(1, self.bg_obj, [s * OBJ_STRIDE])
                p4b.set_vertex_buffer(0, vb)
                p4b.set_index_buffer(ib, "uint32")
                p4b.draw_indexed(cnt, first_index=start)
            p4b.end()

        # Pass 5: HDR Bright-Pass Solar Bloom + ACES Filmic Tone Mapping + HUD Overlay
        out_view = target_view
        if out_view is None:
            if self.context is not None:
                out_view = self.context.get_current_texture().create_view()
            else:
                out_view = self.offscreen_view
        p5 = enc.begin_render_pass(
            color_attachments=[{"view": out_view, "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}]
        )
        p5.set_pipeline(self.pipe_post)
        p5.set_bind_group(0, self.bg_post)
        p5.draw(3)
        p5.end()

        if copy_to_staging:
            enc.copy_texture_to_buffer(
                {"texture": self.offscreen_tex, "origin": (0, 0, 0)},
                {"buffer": self._rb_buf, "offset": 0, "bytes_per_row": self._rb_stride, "rows_per_image": self.height},
                (self.width, self.height, 1),
            )

        self.queue.submit([enc.finish()])

    def _read_staging_buffer(self, buf) -> np.ndarray:
        buf.map_sync(wgpu.MapMode.READ)
        try:
            mv = buf.read_mapped()
            raw = np.frombuffer(mv, dtype=np.uint8).reshape(self.height, self._rb_stride)
            rgba = np.ascontiguousarray(raw[:, :self.width * 4].reshape(self.height, self.width, 4))
        finally:
            buf.unmap()
        if self.surface_format.startswith("bgra"):
            rgba = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]])
        return rgba

    def render_rgba_array(self, camera, scene, game=None, dt: float = 1.0 / 60.0, **kwargs) -> np.ndarray:
        """Render one frame synchronously on GPU and return contiguous (H, W, 4) uint8 RGBA array."""
        self._rb_buf = self._rb_bufs[0]
        self._rb_primed = False
        self.render(camera, scene, game=game, dt=dt,
                    target_view=self.offscreen_view, copy_to_staging=True, **kwargs)
        return self._read_staging_buffer(self._rb_buf)

    def render_rgba_pipelined(self, camera, scene, game=None, dt: float = 1.0 / 60.0, **kwargs) -> np.ndarray:
        """Double-buffered pipelined GPU render & readback (overlaps frame N GPU work with frame N-1 blit)."""
        write_idx = self._rb_phase
        self._rb_buf = self._rb_bufs[write_idx]
        self.render(camera, scene, game=game, dt=dt,
                    target_view=self.offscreen_view, copy_to_staging=True, **kwargs)
        if not self._rb_primed:
            self._rb_primed = True
            self._rb_phase = 1 - write_idx
            return self._read_staging_buffer(self._rb_bufs[write_idx])
        read_idx = 1 - write_idx
        self._rb_phase = read_idx
        return self._read_staging_buffer(self._rb_bufs[read_idx])

    def render_to_pil(self, camera, scene, game=None, dt: float = 1.0 / 60.0, **kwargs) -> Image.Image:
        """Render one frame to offscreen texture and return an RGB PIL Image (screenshots/tests)."""
        rgba = self.render_rgba_array(camera, scene, game=game, dt=dt, **kwargs)
        return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")
