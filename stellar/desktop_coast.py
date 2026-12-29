"""Shared desktop coast layout, independent of render subdivision."""

import colorsys
import math
import random
from dataclasses import dataclass, field

CHUNK = 36
COAST_LIMIT = 360
LAND_LIMIT = -68.0
SEA_LIMIT = 156.0
VIEW_DISTANCE = 126.0
CABIN_POSITION = (-31.0, -10.0)
CABIN_SCALE = (1.38, 1.0, 1.30)
PIER_START = -9.5
PIER_LENGTH = 33.8
PIER_DECK = 1.74
PIER_LANDING = -18.5
LANDING_HEIGHT = .87
PIER_GRADE = (PIER_DECK - LANDING_HEIGHT) / (PIER_START - PIER_LANDING)


def pier_height(x):
    return LANDING_HEIGHT + PIER_GRADE * min(PIER_START - PIER_LANDING, max(0., x - PIER_LANDING))


PIER_POSTS = tuple(PIER_START + 0.48 + i * 1.93 for i in range(18))


def lod_for_distance(maximum, distance):
    """Use the chosen Loop level as a ceiling, with detail reserved for the foreground."""
    return min(maximum, 2 if distance < 25.0 else 1 if distance < 61.0 else 0)


DAY_SECONDS = 24 * 60
# A mean semidiurnal interval of 12 h 25 min, at 60x game time.
TIDE_SECONDS = 12 * 60 + 25
TIDE_AMPLITUDE = .28
DEFAULT_WIND = 4.2
MAX_WIND = 10 * DEFAULT_WIND


def wave_limit(speed):
    # Shared CPU/GPU bound on shallow-water displacement, including contact waves.
    return .24 + .09 * speed / DEFAULT_WIND


# Keep the highest point of each rooted specimen below the deepest possible trough.
SUBMERGED_TOP = -TIDE_AMPLITUDE - wave_limit(MAX_WIND) - .08
# Vertical extents include slope alignment, motion and the densest LOD.
SHALLOW_HEIGHT = {"eelgrass": .94, "kelp": 2.36, "anemone": .55, "flatfish": .28, "crab": .37}
CORAL_HEIGHT = (1.26, .66, 1.01, .97)
CHUNK_COUNT = 2 * COAST_LIMIT // CHUNK


def tide_height(seconds):
    return TIDE_AMPLITUDE * math.sin(math.tau * (seconds % TIDE_SECONDS) / TIDE_SECONDS)


def coastal_chunk(z):
    return max(0, min(CHUNK_COUNT - 1, math.floor((z + COAST_LIMIT) / CHUNK)))


@dataclass
class MarineChunk:
    fish: list = field(default_factory=list)
    intertidal: list = field(default_factory=list)
    motion_time: float = 0.0
    pending: float = 0.0
    rise: float = 0.0

    def advance(self, distance, dt, daylight):
        # Don't accumulate any catch-up time while asleep. The same local clock
        # drives the CPU schools, GPU fins and pelagic drift.
        if distance > 1 or dt <= 0:
            return 0.0
        if distance == 1:
            self.pending += dt
            if self.pending < .2 - 1e-8:
                return 0.0
            dt = .35 * self.pending
        else:
            dt += .35 * self.pending
        self.pending = 0.0
        self.motion_time += dt
        self.rise += (5.5 * (1.0 - daylight) - self.rise) * (1.0 - math.exp(-dt * .35))
        return dt


def _smoothstep(lo, hi, x):
    u = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return u*u*(3 - 2*u)


@dataclass
class CoastClock:
    elapsed: float = 0.0
    start_hour: float = 9.0

    @property
    def hour(self):
        return (self.start_hour + 24 * self.elapsed / DAY_SECONDS) % 24

    def set_minute(self, minute):
        # Scrub within the same calendar day. Keep the 745 s tide continuous across midnight.
        self.elapsed += (minute / 60 - self.hour) * DAY_SECONDS / 24

    @property
    def light_rgb(self):
        # HSL keys in local solar time. The range of hue is continuous within
        # each light's arc. Sun and moon exchange at zero direct irradiance.
        hour = self.hour
        if self.moon:
            height = math.cos(hour * math.pi / 12)
            h, s, l = 222 - 12*height, .57 - .18*height, .63 + .13*height
        else:
            keys = ((6, 19, .96, .58), (7.5, 32, .89, .72), (10, 41, .69, .90),
                    (12, 48, .27, .969), (15, 39, .65, .88), (17, 26, .92, .65), (18, 12, .98, .54))
            for a, b in zip(keys, keys[1:]):
                if hour <= b[0]:
                    t = _smoothstep(a[0], b[0], hour)
                    h, s, l = (x + (y-x)*t for x, y in zip(a[1:], b[1:]))
                    break
        # WGSL illumination runs in linear RGB.
        return tuple(c**2.2 for c in colorsys.hls_to_rgb(h / 360, l, s))

    @property
    def daylight(self):
        return _smoothstep(-.19, .14, math.sin((self.hour - 6) * math.pi / 12))

    @property
    def moon(self):
        return not 6 <= self.hour < 18

    def illuminate(self, light):
        # +X points offshore (east). Reuse the shadow cascades for the moon.
        # Both lights fade to zero at the horizon before the direction switches.
        phase = (self.hour - (18 if self.moon else 6)) * math.pi / 12
        elevation = max(0., math.sin(phase))
        light.sun_direction = (math.cos(phase), .94 * elevation, -math.sqrt(1 - .94**2) * elevation)
        peak = .045 if self.moon else 1.22
        light.sun_intensity = peak * _smoothstep(0, .135, elevation) * (.58 + .42 * elevation)

    @property
    def ambient_scale(self):
        return .085 + .815 * self.daylight

    @property
    def minute_of_day(self):
        return int(self.hour * 60 + 1e-8) % 1440

    def label(self):
        minutes = self.minute_of_day
        return f"{minutes//60:02d}:{minutes%60:02d} {'月光' if self.moon else '日照'}"


def coastal_sites(shore_x, bottom):
    """Generate stable layouts in successive alongshore chunks and across-shore bands."""
    rocks, forest, corals, habitats = [], [], [], []
    palette = ((0.82, 0.38, 0.47), (0.87, 0.53, 0.30), (0.54, 0.39, 0.75),
               (0.31, 0.69, 0.61), (0.77, 0.58, 0.29))

    def place(z, offset):
        slope = (shore_x(z + 0.15) - shore_x(z - 0.15)) / 0.30
        norm = math.hypot(1.0, slope)
        # Blend toward the world cross-shore axis in distant bands so cusps
        # and coves do not fold the deep habitat bands back over the shelf.
        turn = 1.0 / (1.0 + abs(offset) / 17.0)
        return shore_x(z) + offset / norm, z - offset * slope / norm * turn

    def submerged_site(x, z, height):
        # Move offshore along the same cross-section instead of sinking roots into sand.
        # Beyond 10 m the shelf descends at least .165 m per metre.
        depth = height - SUBMERGED_TOP
        distance = 10. + (depth - .55) / .165
        return max(x, shore_x(z) + distance)

    for chunk in range(-COAST_LIMIT // CHUNK, COAST_LIMIT // CHUNK):
        rng = random.Random(7213 + chunk * 809)
        center = (chunk + 0.5) * CHUNK

        def site(offset):
            z = center + rng.uniform(-15.8, 15.8)
            return place(z, offset)

        for i in range(12):
            x, z = site(rng.uniform(-60.0, -23.0))
            if math.hypot(x - CABIN_POSITION[0], z - CABIN_POSITION[1]) > 8.5:
                forest.append((x, z, ("palm_grove", "pine", "broadleaf", "bush")[i % 4],
                               rng.uniform(0.82, 1.23), rng.uniform(0, 360)))
        for i, offset in enumerate((-6, 0, 15, 32, 76, 124)):
            x, z = site(offset + rng.uniform(-1.6, 1.6))
            if abs(z + 12.0) > 5 or not PIER_START - 2 < x < PIER_START + PIER_LENGTH + 2:
                rocks.append((x, z, rng.uniform(0.68, 1.35), rng.uniform(0, 360), i % 3))
        for i in range(9):
            x, z = site(rng.uniform(12, 41))
            if bottom(x, z) < -0.8 and (abs(z + 12.0) > 3.5 or x > 26):
                scale = rng.uniform(0.64, 1.18)
                x = submerged_site(x, z, CORAL_HEIGHT[i % 4] * scale)
                corals.append((x, z, i % 4, scale, rng.uniform(0, 360), palette[i % len(palette)]))

        bands = (
            (-8.5, 5.5, 2, ("barnacles", "mussels", "crab", "starfish", "seaweed", "horseshoe", "mudskipper")),
            (7.0, 43.0, 3, ("eelgrass", "kelp", "anemone", "flatfish", "crab", "squid")),
            (45.0, 95.0, 3, ("lanternfish", "shrimp")),
            (100.0, 147.0, 3, ("angler", "dragonfish", "urchin", "sea_cucumber")),
        )
        for lo, hi, repeats, species in bands:
            for kind in species:
                for _ in range(repeats):
                    start = max(lo, 25.0 if kind == "kelp" else 13.0 if kind == "eelgrass" else lo)
                    x, z = site(rng.uniform(start, hi))
                    if abs(z + 12.0) < 2.2 and PIER_START <= x <= PIER_START + PIER_LENGTH:
                        continue
                    ground = float(bottom(x, z))
                    if kind in ("lanternfish", "shrimp"):
                        y = ground * rng.uniform(0.52, 0.86)
                    elif kind in ("angler", "dragonfish", "squid"):
                        lift = rng.uniform(0.8, 2.1)
                        if kind == "squid":
                            # Allow the mantle to drift .52 m shoreward and bob .20 m.
                            x = submerged_site(x, z, 1.55)
                            ground = float(bottom(x, z))
                            y = min(ground + lift, SUBMERGED_TOP - .38)
                        else:
                            y = ground + lift
                    else:
                        y = ground
                    scale = rng.uniform(.78, 1.28)
                    if lo > 0 and kind in SHALLOW_HEIGHT:
                        x = submerged_site(x, z, SHALLOW_HEIGHT[kind] * scale)
                        y = float(bottom(x, z))
                    habitats.append((kind, x, y, z, scale, rng.uniform(0, 360)))
        x, z = site(rng.uniform(-4.5, -2.0))
        if abs(z + 12.0) > 3.4:
            habitats.append(("tide_pool", x, float(bottom(x, z)), z, rng.uniform(.80, 1.15), rng.uniform(0, 360)))
    # Small observation clusters in front of the two offshore arrival points.
    for kind, x, z, height, size, yaw in (
        ("lanternfish", 69.0, 14.5, 5.4, 1.16, 35),
        ("lanternfish", 70.0, 15.1, 6.2, .94, 42),
        ("shrimp", 67.8, 16.3, 4.8, 1.06, 85),
        ("angler", 133.5, 15.0, 4.2, 1.48, 240),
        ("dragonfish", 135.5, 17.3, 4.5, 1.24, 210),
        ("urchin", 131.0, 14.6, 0.0, 1.30, 0),
        ("sea_cucumber", 132.1, 16.1, 0.0, 1.15, 27),
    ):
        habitats.append((kind, x, float(bottom(x, z)) + height, z, size, yaw))
    return rocks, forest, corals, habitats
