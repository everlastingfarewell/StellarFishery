"""CPU spectral ocean for the stock TrimUI framebuffer."""
import argparse
import math
import os
import select
import struct
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .coast import WaterTrail, draw_clouds, draw_beach, draw_sea_life, palm_sprite, site_seed
from .waves import LENGTHS, SIZE, seeds
from dataclasses import dataclass


BEACH_SLOPE = math.tan(math.radians(10))
SEABED_SLOPE = math.tan(math.radians(15))
MAX_BEACH_HEIGHT = 4.0
SHORE_SPACING = 24.0
WALK_SPEED = 9 / 1.32
VERTICAL_SPEED = 4.5 / 1.32
STEP_RATE = 6 / 1.32
SHORE_OFFSETS = np.random.default_rng(419).uniform(-3, 3, 64).astype(np.float32) - 6
SHORE_GRADIENTS = (np.roll(SHORE_OFFSETS, -1) - SHORE_OFFSETS) / SHORE_SPACING
_WAVE_LIGHT = np.arange(33, dtype=np.float32)[:, None] / 32
WAVE_PALETTE = (_WAVE_LIGHT * np.array((23, 58, 61), dtype=np.float32)
                + np.maximum(0, _WAVE_LIGHT-.72)**2 * 1100)


def shore_segment(z):
    if np.isscalar(z):
        index = math.floor(z / SHORE_SPACING) % len(SHORE_OFFSETS)
        gradient = float(SHORE_GRADIENTS[index])
        return float(SHORE_OFFSETS[index]) + gradient*(z % SHORE_SPACING), gradient
    segment = np.floor(np.asarray(z) / SHORE_SPACING).astype(np.int64)
    index = segment % len(SHORE_OFFSETS)
    left = SHORE_OFFSETS[index]
    gradient = SHORE_GRADIENTS[index]
    shore = left + gradient * (np.asarray(z) % SHORE_SPACING)
    return shore, gradient


def bottom_height(x, z=0):
    shore, gradient = shore_segment(z)
    if np.isscalar(x) and np.isscalar(z):
        slope = SEABED_SLOPE if x >= shore else BEACH_SLOPE
        return min((shore-x)*slope/math.hypot(1, gradient), MAX_BEACH_HEIGHT)
    offshore = np.asarray(x) - shore
    slope = np.where(offshore >= 0, np.float32(SEABED_SLOPE), np.float32(BEACH_SLOPE))
    return np.minimum(-slope * offshore / np.sqrt(1 + gradient * gradient), MAX_BEACH_HEIGHT)


def terrain_hit(camera, down, right, forward=None, limit=250, beach_only=False):
    """Intersect planar shore/seabed facets with shared polygon edges."""
    if forward is None:
        forward = np.zeros_like(down)
    shape = down.shape
    output = np.full(shape, np.inf, dtype=np.float32)
    if beach_only:
        # Land is always on the inland side of the largest shoreline offset.
        selected = np.flatnonzero(np.minimum(camera.x, camera.x + right * limit) <= SHORE_OFFSETS.max())
    else:
        selected = np.arange(down.size)
    if not selected.size:
        return output
    down, right, forward = down.ravel()[selected], right.ravel()[selected], forward.ravel()[selected]
    end_z = camera.z + forward * limit
    first = math.floor(min(camera.z, float(end_z.min())) / SHORE_SPACING)
    last = math.floor(max(camera.z, float(end_z.max())) / SHORE_SPACING)
    hit = np.full(down.shape, np.inf, dtype=np.float32)
    inverse_forward = np.divide(1, forward, out=np.zeros_like(forward), where=forward != 0)
    origin_segment = math.floor(camera.z / SHORE_SPACING)
    # Near strips establish hits first. Far strips only examine rays that can
    # reach them before an existing hit, avoiding full-image work per facet.
    for segment in sorted(range(first, last + 1), key=lambda value: abs(value - origin_segment)):
        start_z = segment * SHORE_SPACING
        t0 = (start_z - camera.z) * inverse_forward
        t1 = (start_z + SHORE_SPACING - camera.z) * inverse_forward
        enter, leave = np.minimum(t0, t1), np.maximum(t0, t1)
        in_strip = (forward != 0) & (leave >= 0) & (enter <= np.minimum(hit, limit))
        if start_z <= camera.z <= start_z + SHORE_SPACING:
            in_strip |= forward == 0
        active = np.flatnonzero(in_strip)
        if not active.size:
            continue
        d, r, f = down[active], right[active], forward[active]
        shore, gradient = shore_segment(start_z)
        shore, gradient = float(shore), float(gradient)
        offset = camera.x - shore - gradient * (camera.z - start_z)
        projected = r - gradient * f
        nearest = hit[active]
        surfaces = ((False, BEACH_SLOPE),) if beach_only else ((False, BEACH_SLOPE), (True, SEABED_SLOPE))
        for offshore, slope in surfaces:
            slope /= math.sqrt(1 + gradient * gradient)
            denominator = d - slope * projected
            travel = (camera.height + slope * offset) / np.where(abs(denominator) > 1e-8, denominator, 1e-8)
            z = camera.z + travel * f
            side = offset + travel * projected
            valid = ((travel > 0) & (travel <= limit) & (z >= start_z)
                     & (z <= start_z + SHORE_SPACING) & ((side >= 0) if offshore else
                     ((side <= 0) & (-slope * side <= MAX_BEACH_HEIGHT))))
            nearest = np.minimum(nearest, np.where(valid, travel, np.inf))
        hit[active] = nearest
    # Inland plateau uses the same height cap as camera collision.
    travel = (camera.height - MAX_BEACH_HEIGHT) / np.where(abs(down) > 1e-8, down, 1e-8)
    plateau = bottom_height(camera.x + right * travel, camera.z + forward * travel)
    valid = (travel > 0) & (travel <= limit) & (plateau >= MAX_BEACH_HEIGHT)
    hit = np.minimum(hit, np.where(valid, travel, np.inf))
    output.ravel()[selected] = hit
    return output


def caustic_strength(depth, distance):
    # Linear fades reach zero so invisible texture reads can stop.
    depth = np.asarray(depth, dtype=np.float16)
    distance = np.asarray(distance, dtype=np.float16)
    return np.clip((np.float16(16) - depth) / np.float16(14), 0, 1) * np.clip(
        (np.float16(18.2) - distance) / np.float16(15.4), 0, 1)


def sand_grain(x, z):
    # Broken sand ridges and shell grit share a world-aligned texel grid.
    ix = np.floor(x * 5).astype(np.int32)
    iz = np.floor(z * 5).astype(np.int32)
    ridge = (iz + (ix >> 2) + (ix >> 4)) & 7
    grit = ((ix*13) ^ (iz*7)) & 7
    return (.92 + grit.astype(np.float32)*.009 + .028*(ridge == 0)
            - .023*(ridge == 1)).astype(np.float32)


def palms(x, z, radius):
    """Stable, jittered planting sites on an infinite 12-metre grid."""
    for i in range(math.floor((x-radius)/12), math.floor((x+radius)/12)+1):
        for j in range(math.floor((z-radius)/12), math.floor((z+radius)/12)+1):
            if (i + j) % 2:
                continue
            palm = _palm_site(i, j)
            if palm is not None:
                yield palm


@lru_cache(maxsize=1024)
def _palm_site(i, j):
    seed = ((i*73856093) ^ (j*19349663)) & 0xffffffff
    seed = (1664525 * seed + 1013904223) & 0xffffffff
    px = 12*i + 2 + (seed & 255)/32
    pz = 12*j + 2 + ((seed >> 12) & 255)/32
    if px < shore_segment(pz)[0] - 2:
        return px, pz, 2 * (5 + ((seed >> 20) & 7)/3)


def beach_walker(step):
    """Rear view of the sailor, with sunlit upper-left faces."""
    sprite = Image.new("RGBA", (24, 32))
    d = ImageDraw.Draw(sprite)
    for x, lift in ((7, step), (13, -step)):
        heel = 29 + min(lift, 0)
        d.rectangle((x, 22, x+4, heel), fill="#344958")
        d.rectangle((x, 24, x+2, heel-2), fill="#617e89")
        d.rectangle((x-1, heel-1, x+4, heel+2), fill="#4e3931")
        d.rectangle((x-1, heel-1, x+2, heel), fill="#a27653")
    d.rectangle((5, 14, 18, 23), fill="#396466")
    d.rectangle((5, 14, 15, 20), fill="#64918a")
    for x, swing in ((3, -step), (18, step)):
        cuff = 20 + swing
        d.rectangle((x, 15, x+2, cuff), fill="#608780")
        d.rectangle((x, cuff-1, x+2, cuff), fill="#a5c1ae")
        d.rectangle((x, cuff+1, x+2, cuff+3), fill="#c89264")
        d.point((x+2, cuff+3), fill="#835741")
    d.rectangle((7, 9, 16, 13), fill="#594036")
    d.rectangle((9, 12, 14, 14), fill="#b07b52")
    d.polygon(((7, 13), (16, 13), (15, 15), (12, 17), (8, 15)), fill="#b55f44")
    d.line((8, 13, 12, 15), fill="#e89967")

    # Canvas flap, gusset, leather tab and a small brass clasp.
    d.rectangle((7, 16, 16, 24), fill="#70503a")
    d.rectangle((7, 16, 14, 22), fill="#b48250")
    d.rectangle((7, 16, 14, 18), fill="#e2bb7c")
    d.line((7, 19, 14, 19), fill="#936443")
    d.rectangle((10, 18, 11, 21), fill="#805035")
    d.line((10, 20, 11, 20), fill="#f2d393")
    # A stepped brim and a darker right face keep the hat readable in water.
    d.polygon(((4, 6), (18, 6), (22, 8), (22, 10), (19, 12), (5, 12),
               (1, 10), (1, 8)), fill="#825c3a")
    d.polygon(((4, 6), (18, 6), (21, 8), (18, 10), (5, 10), (2, 8)), fill="#d1a25d")
    d.polygon(((6, 2), (9, 0), (15, 0), (18, 2), (18, 8), (6, 8)), fill="#b78448")
    d.rectangle((6, 2, 14, 6), fill="#e2b975")
    d.line((9, 1, 15, 1), fill="#f4d899")
    d.line((7, 4, 9, 4), fill="#efd094")
    d.rectangle((6, 6, 17, 7), fill="#a4583b")
    d.line((15, 7, 18, 7), fill="#76432f")
    return sprite


def scuba_diver(step):
    """Faceted hood, buoyancy vest, banded air cylinder and vented fins."""
    sprite = Image.new("RGBA", (24, 32))
    d = ImageDraw.Draw(sprite)
    for x, kick in ((7, step), (13, -step)):
        heel = 28 + min(kick, 0)
        d.rectangle((x, 20, x+4, heel), fill="#213a49")
        d.line((x, 23, x, heel-1), fill="#486572")
        d.polygon(((x, heel-1), (x+3, heel-1), (x+5, heel+2),
                   (x+5, heel+3), (x-1, heel+3), (x-1, heel+1)), fill="#deb23e")
        d.line((x, heel+1, x, heel+3), fill="#f5d978")
        d.line((x+2, heel, x+3, heel+2), fill="#8d783f")
    d.rectangle((5, 11, 18, 23), fill="#192e3d")
    for x, swing in ((3, step), (18, -step)):
        d.rectangle((x, 12, x+2, 20+swing), fill="#385560")
        d.line((x, 13, x+1, 13), fill="#87a7a9")
        d.rectangle((x, 20+swing, x+2, 22+swing), fill="#253944")
    d.polygon(((7, 4), (9, 2), (15, 2), (17, 4), (17, 10),
               (15, 12), (9, 12), (7, 10)), fill="#203747")
    d.rectangle((8, 4, 13, 8), fill="#405b6b")
    d.line((9, 3, 14, 3), fill="#66808a")
    d.rectangle((7, 6, 17, 7), fill="#83b8bd")
    d.rectangle((14, 6, 16, 7), fill="#42747e")
    # Hose bends away from the valve and returns along the shoulder.
    d.line(((12, 11), (16, 11), (19, 13), (19, 17), (17, 18)),
           fill="#121f28", width=2)
    d.rectangle((10, 10, 13, 12), fill="#a6b9b7")
    d.rectangle((8, 13, 15, 23), fill="#b27f35")
    d.rectangle((8, 13, 12, 22), fill="#deb04f")
    d.line((9, 13, 9, 21), fill="#f9d98c")
    d.line((9, 12, 14, 12), fill="#eed398")
    d.rectangle((8, 16, 15, 17), fill="#354956")
    d.rectangle((8, 22, 15, 23), fill="#37434a")
    d.line((9, 16, 10, 16), fill="#a1b0aa")
    return sprite


@dataclass
class Camera:
    x: float = 0.0
    z: float = -12.0
    yaw: float = 0.0
    pitch: float = 0.0
    height: float = 0.8
    look_offset: float = 0.0
    max_height: float = 0.8

    def move(self, axes, seconds, vertical=0, third_person=False):
        # Linux joystick values are negative when pushed up or left.
        values = np.clip(np.asarray(axes, dtype=float) / 32767, -1, 1)
        values = np.sign(values) * np.maximum(np.abs(values) - 0.15, 0) / 0.85
        left_x, left_y, right_x, right_y = values
        seconds = min(max(seconds, 0), 0.25)
        self.height += vertical * VERTICAL_SPEED * seconds
        if vertical < 0 and self.height <= 0.8:
            self.max_height = 0.8
        turn = right_x * 1.4 * seconds
        self.yaw = (self.yaw + turn + math.pi) % (2 * math.pi) - math.pi
        # Let the eye pan before the boom follows. Walking brings the boom
        # back behind the current movement heading.
        self.look_offset = max(-0.32, min(0.32, self.look_offset + turn)) if third_person else 0.0
        if (left_x or left_y) and not right_x:
            self.look_offset -= math.copysign(min(abs(self.look_offset), seconds), self.look_offset)
        self.pitch = float(np.clip(self.pitch - right_y * seconds, -1.2, 1.2))
        length = max(1.0, math.hypot(left_x, left_y))
        sideways, forward = left_x / length, -left_y / length
        old_x, old_z = self.x, self.z
        self.x += (sideways * math.cos(self.yaw) + forward * math.sin(self.yaw)) * WALK_SPEED * seconds
        self.z += (forward * math.cos(self.yaw) - sideways * math.sin(self.yaw)) * WALK_SPEED * seconds
        dx, dz = self.x-old_x, self.z-old_z
        if dx or dz:
            for px, pz, _ in palms(old_x, old_z, 4):
                t = np.clip(((px-old_x)*dx + (pz-old_z)*dz)/(dx*dx+dz*dz), 0, 1)
                if math.hypot(old_x+t*dx-px, old_z+t*dz-pz) < 0.845:
                    self.x, self.z = old_x, old_z
                    break
        self.constrain()

    def constrain(self):
        floor = float(bottom_height(self.x, self.z)) + 1.6
        # Shallow water and land require head clearance above the sea-level
        # cap. Follow the terrain there without restricting horizontal travel.
        ceiling = max(self.max_height, floor)
        self.height = min(ceiling, max(self.height, floor))


class Stick:
    def __init__(self, axis_map, button_map=()):
        # JSIOCGAXMAP reports ABS codes in joystick-event index order.
        pairs = ((0, 1, 3, 4), (0, 1, 2, 5))
        codes = next((pair for pair in pairs if all(code in axis_map for code in pair)), None)
        if codes is None:
            raise RuntimeError(f"Cannot identify both analog sticks in axis map {list(axis_map)}")
        self.indices = tuple(axis_map.index(code) for code in codes)
        self.values = [0, 0, 0, 0]
        # BTN_TL and BTN_TR identify L1 and R1 independently of event order.
        self.shoulders = tuple(button_map.index(code) if code in button_map else None for code in (310, 311))
        self.pressed = [False, False]
        self.view_button = button_map.index(307) if 307 in button_map else None
        self.third_person = False

    @property
    def vertical(self):
        return int(self.pressed[1]) - int(self.pressed[0])

    def event(self, packet):
        _, value, kind, number = struct.unpack("=IhBB", packet)
        if kind == 1 and number == self.view_button and value == 1:
            self.third_person = not self.third_person
            return False
        if kind & 0x7f == 2 and number in self.indices:
            self.values[self.indices.index(number)] = value
        if kind & 0x7f == 1 and number in self.shoulders:
            self.pressed[self.shoulders.index(number)] = bool(value)
        # Initialization events establish axis state, but never trigger exit.
        return kind == 1 and value != 0 and number in (6, 7) and number not in self.shoulders


class Ocean:
    @classmethod
    def for_display(cls, width, height):
        return cls(192, round(192 * height / width))

    def display_frame(self, seconds, size):
        return self.frame(seconds).resize(size, Image.Resampling.NEAREST)

    def framebuffer_bytes(self, seconds, size):
        # Pack channels at internal resolution before enlarging to the display.
        frame = self.frame(seconds)
        bgra = frame.convert("RGBA").tobytes("raw", "BGRA")
        return Image.frombytes("RGBA", frame.size, bgra).resize(size, Image.Resampling.NEAREST).tobytes()

    def __init__(self, width, height):
        self.camera = Camera()
        self.view = None
        self.caustics = None
        self.palm_sprites = tuple(np.asarray(palm_sprite(i)) for i in range(16))
        self.trail = WaterTrail()
        self.scene = None
        self.highlight_selected = False
        self.show_light = False
        self.scene_depth = np.full((height, width), np.inf, dtype=np.float32)
        self.third_person = False
        self.walking = False
        self.walkers = [beach_walker(step) for step in (0, 2, -2)]
        self.swimmers = [walker.crop((0, 0, 24, 16)) for walker in self.walkers]
        self.divers = [scuba_diver(step) for step in (0, 1, -1)]
        row, col = np.indices((height, width), dtype=np.float32)
        self.ray_down = (row / height - 0.26) * 0.82
        self.ray_right = (col - width / 2) / height * 0.82
        k = np.fft.fftfreq(SIZE) * SIZE * 2 * np.pi
        self.slopes = []
        self.omega = []
        for mode, length in zip(seeds(5, 0.7, 12000, 4), LENGTHS):
            kx, kz = np.meshgrid(k / length, k / length)
            # Lighting only uses 2*slope_x + slope_z. Linearity lets one FFT
            # and one interpolation replace the two separate slope channels.
            self.slopes.append(mode * (1j * (2 * kx + kz)))
            self.omega.append(np.sqrt(9.81 * np.hypot(kx, kz)))
        self.update_view()

    def update_view(self):
        camera = self.camera
        camera.constrain()
        view = (camera.x, camera.z, camera.yaw, camera.pitch, camera.height)
        if view == self.view:
            return
        self.view = view
        # Intersect the view rays with the horizontal ocean plane.
        down = self.ray_down * math.cos(camera.pitch) - math.sin(camera.pitch)
        forward = math.cos(camera.pitch) + self.ray_down * math.sin(camera.pitch)
        if camera.height < 0:
            self.update_underwater_view(down, forward)
            return
        # Below the plane, upward rays intersect water. Keep ray travel
        # positive so haze remains bounded on either side of the surface.
        toward_water = down if camera.height >= 0 else -down
        self.sky = toward_water <= 0
        distance = abs(camera.height) / np.maximum(toward_water, 0.001)
        right = self.ray_right * math.cos(camera.yaw) + forward * math.sin(camera.yaw)
        world_forward = forward * math.cos(camera.yaw) - self.ray_right * math.sin(camera.yaw)
        x = camera.x + right * distance
        z = camera.z + world_forward * distance
        self.depth = np.clip(-bottom_height(x, z), 0, 6)
        self.haze = np.exp(-distance / 95)
        elevation = np.clip(-down, 0, 1)
        self.sky_color = np.stack((165 - 79*elevation, 192 - 39*elevation,
                                   203 - 12*elevation), axis=-1)
        land_distance = terrain_hit(camera, down, right, world_forward, beach_only=True)
        self.land = np.isfinite(land_distance) & ((land_distance < distance) | self.sky)
        self.water_pixels = ~(self.sky | self.land) & (self.depth > 0)
        self.scene_depth = np.where(self.land, land_distance, np.inf).astype(np.float32)
        self.background = self.sky_color.astype(np.uint8)
        if self.land.any():
            travel = land_distance[self.land]
            lx = camera.x + right[self.land]*travel
            lz = camera.z + world_forward[self.land]*travel
            grain = sand_grain(lx, lz)
            grain *= 1 + .035*np.sin(lx*.71 + lz*.33) + .025*np.sin(lz*.95 - lx*.29)
            # Saturated sand dries in a narrow band above the tide line.
            dry = np.clip((camera.height - down[self.land]*travel)*1.8, 0, 1)
            sand = np.array((165, 151, 117), dtype=np.float32) + dry[:, None]*(np.array((30, 24, 13), dtype=np.float32))
            fog = (travel / 250)[:, None]
            self.background[self.land] = sand*grain[:, None]*(1-fog) + self.sky_color[self.land]*fog
            draw_beach(self.background, camera, self.land, land_distance, shore_segment,
                       bottom_height, BEACH_SLOPE)
        draw_clouds(self.background, camera, self.sky & ~self.land)
        self.draw_palms(camera, land_distance, distance)
        self.water_haze = self.haze[self.water_pixels, None]
        self.water_sky = self.sky_color[self.water_pixels] * (1 - self.water_haze)
        shallow = np.exp(-self.depth[self.water_pixels] * 0.85)
        self.water_base = np.stack((9 + 56*shallow, 46 + 85*shallow, 61 + 36*shallow), axis=-1)
        x, z = x[self.water_pixels], z[self.water_pixels]
        self.water_coords = x, z
        self.samples = []
        for length in LENGTHS:
            u, v = (x % length) * SIZE / length, (z % length) * SIZE / length
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            u, v = (u-i).astype(np.float32), (v-j).astype(np.float32)
            i, j = i % SIZE, j % SIZE
            indices = (j*SIZE+i, j*SIZE+(i+1)%SIZE,
                       ((j+1)%SIZE)*SIZE+i, ((j+1)%SIZE)*SIZE+(i+1)%SIZE)
            weights = ((1-u)*(1-v), u*(1-v), (1-u)*v, u*v)
            self.samples.append((indices, weights))

    def draw_palms(self, camera, land_distance, water_distance):
        height, width = self.sky.shape
        sy, cy = math.sin(camera.yaw), math.cos(camera.yaw)
        c, s = math.cos(camera.pitch), math.sin(camera.pitch)
        # Intersect each screen row with an upright billboard. A pitched ray
        # meets the crown at a different camera-space depth from the foot.
        q = self.ray_down[:, 0]
        ray_forward = c + q*s
        valid_rows = ray_forward > 0
        inv_forward = np.divide(1, ray_forward, out=np.zeros_like(q), where=valid_rows)
        rise = (s - q*c) * inv_forward
        ray_side = self.ray_right[0]
        side_limit = float(inv_forward.max()) * max(abs(ray_side[0]), abs(ray_side[-1]))
        trees = []
        for x, z, size in palms(camera.x, camera.z, 45):
            dx, dz = x-camera.x, z-camera.z
            forward = dx*sy + dz*cy
            if forward <= 0 or dx*dx + dz*dz > 45**2:
                continue
            side = dx*cy - dz*sy
            half_width = size*.26
            if abs(side) > half_width + forward*side_limit:
                continue
            trees.append((forward, side, x, z, size))

        for forward, side, x, z, size in sorted(trees, reverse=True):
            above_base = camera.height - float(bottom_height(x, z)) + forward*rise
            depth = forward*inv_forward
            rows = np.flatnonzero(valid_rows & (depth >= .22) & (above_base >= 0) & (above_base < size))
            if not rows.size:
                continue
            # Visible rows form a contiguous interval on this vertical plane.
            top, end = int(rows[0]), int(rows[-1])+1
            row_depth = depth[top:end, None]
            world_width = size*.52
            scale = (height/.82) / row_depth
            left = max(0, math.ceil(width/2 + float(((side-world_width/2)*scale).min())))
            right = min(width, math.floor(width/2 + float(((side+world_width/2)*scale).max()))+1)
            if left >= right:
                continue
            variant = site_seed(math.floor(x/12), math.floor(z/12)) % len(self.palm_sprites)
            sprite = self.palm_sprites[variant]
            th, tw = sprite.shape[:2]
            u = .5 + (ray_side[left:right]*row_depth-side)/world_width
            v = (1-above_base[top:end, None]/size)*th
            pixels = sprite[np.clip(v.astype(np.intp), 0, th-1),
                            np.clip((u*tw).astype(np.intp), 0, tw-1)]
            area = np.s_[top:end, left:right]
            visible = ((u >= 0) & (u < 1) & (pixels[...,3] > 0)
                       & (row_depth < land_distance[area]+.25)
                       & (~self.water_pixels[area] | (row_depth < water_distance[area])))
            self.background[area][visible] = pixels[...,:3][visible]
            self.water_pixels[area][visible] = False
            if self.scene_depth.shape == self.sky.shape:
                palm_depth = np.broadcast_to(row_depth, pixels.shape[:2])
                self.scene_depth[area][visible] = np.minimum(
                    self.scene_depth[area][visible], palm_depth[visible]
                )

    def update_underwater_view(self, down, forward):
        """Cache curved seabed intersections and the flat water ceiling."""
        if self.caustics is None:
            with Image.open(Path(__file__).with_name("caustics.png")) as texture:
                self.caustics = np.asarray(texture.convert("L")).copy()
        camera = self.camera
        right = self.ray_right * math.cos(camera.yaw) + forward * math.sin(camera.yaw)
        world_forward = forward * math.cos(camera.yaw) - self.ray_right * math.sin(camera.yaw)
        bed_distance = terrain_hit(camera, down, right, world_forward, limit=32)
        ceiling_distance = -camera.height / np.maximum(-down, 0.001)
        ceiling = down < 0
        bed = np.isfinite(bed_distance) & (~ceiling | (bed_distance < ceiling_distance))
        distance = np.where(bed, bed_distance, np.where(ceiling, ceiling_distance, 32))
        self.underwater_distance = distance
        # Linear distance fog and a single depth tint replace optical integration.
        # World projection stays float32; UV, color and fog work uses float16.
        fog = np.clip((distance - 2) / 26, 0, 1).astype(np.float16)
        depth = np.float16(min(-camera.height / 40, 1))
        self.underwater_fog_color = np.array((9, 57, 68), dtype=np.float16) * (1 - depth * np.float16(0.8))
        self.underwater_base = np.empty((*down.shape, 3), dtype=np.float16)
        self.underwater_base[:] = np.array((48, 119, 127), dtype=np.float16)
        self.underwater_base[bed] = np.array((112, 142, 111), dtype=np.float16)
        ground_x = camera.x + right * np.minimum(bed_distance, 32)
        ground_z = camera.z + (forward * math.cos(camera.yaw) - self.ray_right * math.sin(camera.yaw)) * np.minimum(bed_distance, 32)
        self.underwater_base[bed] *= sand_grain(ground_x[bed], ground_z[bed]).astype(np.float16)[:, None]
        self.underwater_base *= np.array((1 - depth * np.float16(0.8), 1 - depth * np.float16(0.4),
                                          1 - depth * np.float16(0.2)), dtype=np.float16)
        self.underwater_base *= (1 - fog[..., None])
        self.underwater_fog = fog[..., None] * self.underwater_fog_color
        strength = caustic_strength(np.clip(-bottom_height(ground_x, ground_z), 0, 1000), np.minimum(distance, 32))
        self.caustic_pixels = bed & (fog < 1) & (strength > 0)
        self.caustic_fade = strength[self.caustic_pixels]
        self.underwater_background = np.clip(self.underwater_base + self.underwater_fog, 0, 255).astype(np.uint8)
        self.caustic_base = self.underwater_base[self.caustic_pixels]
        self.caustic_fog = self.underwater_fog[self.caustic_pixels]
        travel = distance[self.caustic_pixels]
        x = camera.x + (self.ray_right[self.caustic_pixels] * math.cos(camera.yaw)
                        + forward[self.caustic_pixels] * math.sin(camera.yaw)) * travel
        z = camera.z + (forward[self.caustic_pixels] * math.cos(camera.yaw)
                        - self.ray_right[self.caustic_pixels] * math.sin(camera.yaw)) * travel
        self.caustic_u = ((x % 6) / 6).astype(np.float16)
        self.caustic_v = ((z % 6) / 6).astype(np.float16)

    def underwater_frame(self, seconds):
        # Exactly one nearest texture lookup per visible seabed pixel.
        height, width = self.caustics.shape
        u = (self.caustic_u + np.float16((seconds * 0.025) % 1)) % np.float16(1)
        v = (self.caustic_v + np.float16((seconds * 0.018) % 1)) % np.float16(1)
        pattern = self.caustics[(v * height).astype(np.intp), (u * width).astype(np.intp)]
        factor = 1 + (np.float16(-0.22) + pattern.astype(np.float16) * np.float16(0.8 / 255)) * self.caustic_fade
        lit = self.caustic_base * factor[:, None]
        lit += self.caustic_fog
        color = self.underwater_background.copy()
        color[self.caustic_pixels] = np.clip(lit, 0, 255).astype(np.uint8)
        draw_sea_life(color, self.camera, seconds, bottom_height, self.underwater_distance, self.trail.events)
        color = self._render_scene(color, self.underwater_distance, underwater=True)
        return Image.fromarray(color)

    def _render_scene(self, color, scene_depth, underwater=False):
        if self.scene is None or (not self.scene.objects and not self.show_light):
            return color
        from .raster import render
        base = color.astype(np.float32) / 255.0
        mask = np.zeros(color.shape[:2], bool)
        render(self.scene, self.camera, self.camera.pitch, color.shape[1],
               color.shape[0], scene_depth, base, mask,
               ground_fn=bottom_height,
               highlight_selected=self.highlight_selected,
               show_light=self.show_light,
               underwater=underwater)
        return np.clip(base * 255, 0, 255).astype(np.uint8)

    def frame(self, seconds):
        if self.third_person:
            player = self.camera
            player.constrain()
            # Sweep the centered camera boom against trunks. Both endpoints use the
            # same ground clearance and water-height rules as the player.
            boom_yaw = player.yaw - player.look_offset
            sy, cy = math.sin(boom_yaw), math.cos(boom_yaw)
            dx, dz = -3*sy, -3*cy
            reach = 1.0
            for tx, tz, _ in palms(player.x, player.z, 5):
                along = ((tx-player.x)*dx + (tz-player.z)*dz)/9
                perpendicular = (tx-player.x-along*dx)**2 + (tz-player.z-along*dz)**2
                if along > 0 and perpendicular < .845**2:
                    reach = min(reach, max(0, along-math.sqrt(.845**2-perpendicular)/3))
            # Sit the camera above the shoulders so the body and the sand at
            # its feet stay in view instead of hiding the ground.
            eye = Camera(player.x+reach*dx, player.z+reach*dz, player.yaw,
                         max(-1.2, player.pitch - 0.10), player.height + 1.35,
                         max_height=max(player.max_height, player.height + 1.35))
            eye.constrain()
            self.camera = eye
            try:
                image = self.scene_frame(seconds)
            finally:
                self.camera = player
            # Project the body's midpoint with the same basis and horizon
            # as the terrain. The cropped swimmer keeps the full body's top.
            vx, vz = player.x-eye.x, player.z-eye.z
            sy, cy = math.sin(eye.yaw), math.cos(eye.yaw)
            forward, side = vx*sy + vz*cy, vx*cy - vz*sy
            up = player.height - 0.59 - eye.height
            c, s = math.cos(eye.pitch), math.sin(eye.pitch)
            depth = forward*c + up*s
            if depth <= 0.45:
                return image
            scale = image.height / (0.82 * depth)
            center_x = image.width/2 + side*scale
            center_y = image.height*0.26 - (up*c-forward*s)*scale
            if player.height < 0:
                sprites = self.divers
            elif bottom_height(player.x, player.z) < 0:
                sprites = self.swimmers
            else:
                sprites = self.walkers
            avatar = sprites[1+int(seconds*STEP_RATE)%2 if self.walking else 0]
            height = max(1, round((2/3)*1.75*(3/2.88)*scale))
            width = max(1, round(.65*height))
            avatar = avatar.resize((width, max(1, round(height*avatar.height/32))),
                                   Image.Resampling.NEAREST)
            image.paste(avatar, (round(center_x-width/2), round(center_y-height/2)), avatar)
            return image
        return self.scene_frame(seconds)

    def scene_frame(self, seconds):
        self.update_view()
        if self.camera.height < 0:
            return self.underwater_frame(seconds)
        color = self.background.copy()
        if self.water_pixels.any():
            slopes = np.zeros(self.water_base.shape[0], dtype=np.float32)
            for spectrum, omega, sample in zip(self.slopes, self.omega, self.samples):
                phased = spectrum * np.exp(-1j * omega * seconds)
                # Twice the real part includes the conjugate modes used by fft.wgsl.
                field = (2 * np.fft.ifft2(phased, norm="forward").real).astype(np.float32).ravel()
                indices, weights = sample
                for index, weight in zip(indices, weights):
                    slopes += field[index] * weight
            shade = np.clip(np.rint((.46 + slopes)*32), 0, 32).astype(np.intp)
            water = self.water_base + WAVE_PALETTE[shade]
            self.trail.light_surface(water, self.water_coords, seconds)
            color[self.water_pixels] = np.clip(water*self.water_haze + self.water_sky, 0, 255).astype(np.uint8)
        color = self._render_scene(color, self.scene_depth, underwater=False)
        return Image.fromarray(color)


def _pause_mainui():
    """Pause TrimUI MainUI via SIGSTOP so it never fights /dev/fb0 or steals js0 input."""
    import signal

    paused = []
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if (entry / "comm").read_text().strip() == "MainUI":
                    pid = int(entry.name)
                    os.kill(pid, signal.SIGSTOP)
                    paused.append(pid)
            except OSError:
                pass
    try:
        Path("/tmp/stay_awake").write_text("1\n")
    except OSError:
        pass

    def resume():
        try:
            Path("/tmp/stay_awake").unlink(missing_ok=True)
        except OSError:
            pass
        for pid in paused:
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass

    return resume


def run(frames, initial_height=0.8):
    """Interactive handheld session: water, scene, menu, keyboard and browser."""
    import fcntl
    import mmap

    from .app import App
    from .input import BUTTONS, Pad

    resume_ui = _pause_mainui()
    try:
        _run_fb(frames, initial_height, fcntl, mmap, App, BUTTONS, Pad)
    finally:
        resume_ui()


def _run_fb(frames, initial_height, fcntl, mmap, App, BUTTONS, Pad):

    with open("/dev/fb0", "r+b", buffering=0) as fb:
        def geometry():
            return struct.unpack_from("=13I", fcntl.ioctl(fb, 0x4600, bytes(160)))
        width, height, _, _, _, _, bits, _, red, red_bits, _, green, green_bits = geometry()
        if (bits, red, red_bits, green, green_bits) != (32, 16, 8, 8, 8):
            raise RuntimeError("Expected the TG4040 32-bit framebuffer")
        with open("/sys/class/graphics/fb0/stride") as source:
            stride = int(source.read())
        app = App(width, height, initial_height)
        pad = Pad()
        render_total = 0.0
        write_total = 0.0
        with mmap.mmap(fb.fileno(), stride * geometry()[3], access=mmap.ACCESS_WRITE) as display:
            start = time.monotonic()
            count = 0
            previous = start
            last_pose = None
            try:
                print(f"sticks {pad.axis_map} buttons {[BUTTONS.get(c, c) for c in pad.button_map]}",
                      flush=True)
                while frames == 0 or count < frames:
                    now = time.monotonic()
                    dt = now - previous
                    previous = now
                    overlay_open = app.has_overlay()
                    for kind, name, _ in pad.events():
                        if kind != "press":
                            continue
                        if name in ("select", "mode"):
                            return
                        if name == "f1":
                            app.quick_record()
                            continue
                        if name == "f2":
                            app.pending_shot.append(True)
                            continue
                        if name == "y" and not overlay_open:
                            app.ocean.third_person = not app.ocean.third_person
                            app.moving_ocean.third_person = app.ocean.third_person
                            continue
                        if app.placing is not None:
                            if name == "a":
                                app.placement_confirm()
                            elif name in ("x", "b"):
                                app.placement_cancel()
                            continue
                        if not overlay_open and name == "b":
                            app.primary_action(now - start)
                            continue
                        if not overlay_open and name == "x":
                            app.interact_or_switch()
                            continue
                        app.handle_action(name, now)
                        overlay_open = app.has_overlay()

                    placing_moved = False
                    if app.placing is not None:
                        before_p = (app.placing.transform.position, app.placing.transform.rotation)
                        app.placement_step(pad.camera_axes(), dt)
                        placing_moved = (app.placing.transform.position,
                                         app.placing.transform.rotation) != before_p
                    elif overlay_open:
                        direction = pad.navigation(now)
                        if direction:
                            app.handle_action(direction, now)
                    elif app.game.fishing.state == "qte":
                        app.game.update_fishing_qte(pad.camera_axes(), dt, now - start,
                                                    app.ocean.camera, now)
                    else:
                        app.move_camera_with_collision(pad.camera_axes(), dt, pad.height())

                    camera = app.ocean.camera
                    pose = (camera.x, camera.z, camera.yaw, camera.pitch,
                            camera.height, camera.look_offset)
                    if last_pose is not None:
                        app.ocean.trail.advance(now - start, last_pose, pose, bottom_height)
                    moved = (last_pose is not None and pose != last_pose) or placing_moved
                    app.ocean.walking = last_pose is not None and pose[:2] != last_pose[:2]
                    last_pose = pose

                    needs_overlay = (app.has_overlay() or bool(app.menu.message)
                                     or app.recorder.recording or app.recorder.playing)
                    if not needs_overlay and not app.pending_shot:
                        # Fast path: pack BGRA at internal resolution before upscaling.
                        renderer = app.moving_ocean if moved else app.ocean
                        renderer.third_person = app.ocean.third_person
                        renderer.walking = app.ocean.walking
                        renderer.highlight_selected = app.placing is not None
                        renderer.show_light = False
                        raw = renderer.framebuffer_bytes(now - start, (width, height))
                    else:
                        image = app.frame(now - start, moving=moved, dt=dt)
                        if app.pending_shot:
                            app.pending_shot.clear()
                            app.screenshot()
                        raw = image.convert("RGBA").tobytes("raw", "BGRA")
                    render_total += time.monotonic() - now
                    started = time.monotonic()
                    x, y = geometry()[4:6]
                    offset = y * stride + x * 4
                    if stride == width * 4:
                        display[offset:offset+len(raw)] = raw
                    else:
                        for row in range(height):
                            pos = offset + row * stride
                            display[pos:pos+width*4] = raw[row*width*4:(row+1)*width*4]
                    write_total += time.monotonic() - started
                    count += 1
                    if count % 15 == 0:
                        app.fps = count / max(1e-6, time.monotonic() - start)
            finally:
                pad.close()
            elapsed = time.monotonic() - start
            print(f"{count} frames in {elapsed:.2f}s ({count/elapsed:.1f} fps, "
                  f"render {render_total/max(count,1)*1000:.1f} ms, "
                  f"upload {write_total/max(count,1)*1000:.1f} ms)", flush=True)


def window(height=0.8):
    import tkinter as tk
    from PIL import ImageTk
    from .app import App

    root = tk.Tk()
    root.title("StellarFishery — Handheld Platform (A/Enter=菜单, X/Esc=关闭, WASD+方向键)")
    root.resizable(False, False)
    label = tk.Label(root, borderwidth=0)
    label.pack()

    app = App(1024, 768, height, app_dir=Path.cwd() / "captures" / "handheld")
    pressed = set()
    start = time.monotonic()
    previous = [start]
    last_pose = [None]
    frame_count = [0]

    def on_key_press(event):
        key = event.keysym.lower()
        now = time.monotonic()
        if key == "q" and (event.state & 0x4):
            root.destroy()
            return
        if key == "f1":
            app.quick_record()
            return
        if key == "f2":
            app.pending_shot.append(True)
            return
        overlay_open = app.has_overlay()
        if key in ("tab", "v") or (key == "y" and not app.keyboard.active):
            if overlay_open:
                app.handle_action("y", now)
            else:
                app.ocean.third_person = not app.ocean.third_person
                app.moving_ocean.third_person = app.ocean.third_person
            return
        if app.placing is not None:
            if key in ("return", "space", "e"):
                app.placement_confirm()
                return
            if key in ("escape", "backspace"):
                app.placement_cancel()
                return
        if overlay_open:
            nav = {"up": "up", "down": "down", "left": "left", "right": "right",
                   "w": "up", "s": "down", "a": "left", "d": "right"}
            if key in nav:
                app.handle_action(nav[key], now)
            elif key in ("return", "space", "e"):
                app.handle_action("a", now)
            elif key in ("escape", "backspace", "x"):
                app.handle_action("x", now)
            return
        if key in ("return", "space", "m"):
            app.handle_action("a", now)
            return
        if key == "j":
            app.primary_action(time.monotonic() - start)
            return
        if key == "k":
            app.interact_or_switch()
            return
        pressed.add(key)

    def on_key_release(event):
        pressed.discard(event.keysym.lower())

    root.bind("<KeyPress>", on_key_press)
    root.bind("<KeyRelease>", on_key_release)

    def update():
        now = time.monotonic()
        dt = min(now - previous[0], 0.1)
        previous[0] = now
        lx = (int("d" in pressed) - int("a" in pressed)) * 32760
        ly = (int("s" in pressed) - int("w" in pressed)) * 32760
        rx = (int("right" in pressed) - int("left" in pressed)) * 32760
        ry = (int("down" in pressed) - int("up" in pressed)) * 32760
        vert = int("r" in pressed or "prior" in pressed) - int("f" in pressed or "next" in pressed)
        placing_moved = False
        if app.placing is not None:
            before_p = (app.placing.transform.position, app.placing.transform.rotation)
            app.placement_step([lx, ly, rx, ry], dt)
            placing_moved = (app.placing.transform.position,
                             app.placing.transform.rotation) != before_p
        elif not app.has_overlay():
            app.move_camera_with_collision([lx, ly, rx, ry], dt, vert)

        cam = app.ocean.camera
        pose = (cam.x, cam.z, cam.yaw, cam.pitch, cam.height, cam.look_offset)
        if last_pose[0] is not None:
            app.ocean.trail.advance(now - start, last_pose[0], pose, bottom_height)
        moved = (last_pose[0] is not None and pose != last_pose[0]) or placing_moved
        app.ocean.walking = last_pose[0] is not None and pose[:2] != last_pose[0][:2]
        last_pose[0] = pose

        image = app.frame(now - start, moving=moved, dt=dt)
        if app.pending_shot:
            app.pending_shot.clear()
            app.screenshot()
        frame_count[0] += 1
        if frame_count[0] % 10 == 0:
            app.fps = frame_count[0] / max(1e-6, time.monotonic() - start)
        label.image = ImageTk.PhotoImage(image)
        label.configure(image=label.image)
        root.after(16, update)

    update()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 runs continuously)")
    mode.add_argument("--preview", metavar="PNG", help="save one Brick-sized PNG on this computer")
    mode.add_argument("--window", action="store_true", help="animate the handheld renderer in a desktop window")
    parser.add_argument("--time", type=float, metavar="SECONDS", help="preview time in seconds (default 0)")
    parser.add_argument("--height", type=float, default=0.8, metavar="METRES",
                        help="initial camera height; negative values start underwater")
    args = parser.parse_args()
    if args.time is not None and (not args.preview or not math.isfinite(args.time) or args.time < 0):
        parser.error("--time requires --preview and a finite, nonnegative value")
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if not math.isfinite(args.height):
        parser.error("--height must be finite")
    if args.preview:
        size = (1024, 768)
        ocean = Ocean.for_display(*size)
        ocean.camera.height = args.height
        ocean.display_frame(args.time or 0, size).save(args.preview, format="PNG")
    elif args.window:
        window(args.height)
    else:
        run(args.frames, args.height)
