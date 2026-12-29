"""Procedural desktop habitat assets and coastal boundary markers."""

from functools import lru_cache
import math

from . import habitat_benthos, habitat_fish, habitat_invertebrates
from .game import _transform_mesh, merge_meshes
from .habitat_geometry import Specimen
from .scene import cube, frustum, sphere


_BUILDERS = {
    "mudskipper": habitat_fish.mudskipper,
    "flatfish": habitat_fish.flatfish,
    "lanternfish": habitat_fish.lanternfish,
    "angler": habitat_fish.angler,
    "dragonfish": habitat_fish.dragonfish,
    "crab": habitat_invertebrates.crab,
    "horseshoe": habitat_invertebrates.horseshoe,
    "shrimp": habitat_invertebrates.shrimp,
    "squid": habitat_invertebrates.squid,
    "barnacles": lambda b: habitat_invertebrates.shell_bed(b, True),
    "mussels": lambda b: habitat_invertebrates.shell_bed(b, False),
    "starfish": habitat_benthos.starfish,
    "urchin": habitat_benthos.urchin,
    "sea_cucumber": habitat_benthos.sea_cucumber,
    "anemone": habitat_benthos.anemone,
    **{kind: (lambda b, k=kind: habitat_benthos.vegetation(b, k))
       for kind in ("seaweed", "eelgrass", "kelp")},
}


@lru_cache(maxsize=3 * (len(_BUILDERS) + 1))
def habitat_meshes(kind, detail):
    """Mesh, base color and emissivity for a representative habitat species."""
    if kind == "tide_pool":
        segments = (6, 9, 13)[detail]
        body = sphere(1.0, max(4, segments // 2), segments)

        def oval(pos, scale, yaw=0):
            return _transform_mesh(body, pos, (0, yaw, 0), scale)

        rim = []
        for i in range(13):
            a = i * math.tau / 13
            rim.append(oval((math.cos(a) * .98, .085, math.sin(a) * .63),
                            (.27, .14 + .05 * math.sin(i * 3), .22), i * 31))
        surface = _transform_mesh(frustum(segments * 2, 1.0, 1.0, .03), (0, .095, 0), scale=(.96, 1, .62))
        return ((merge_meshes(rim), (.29, .32, .30), 0.0), (surface, (.12, .36, .34), .02))

    if kind not in _BUILDERS:
        raise ValueError(f"Unknown coastal habitat: {kind}")
    b = Specimen(detail)
    _BUILDERS[kind](b)
    return b.finish()


@lru_cache(maxsize=1)
def fence_section():
    pieces = [_transform_mesh(cube(1.0), (0, .68, z), scale=(.13, 1.36, .13)) for z in (-2, 2)]
    pieces.extend(_transform_mesh(cube(1.0), (0, y, 0), scale=(.10, .13, 4.0)) for y in (.48, 1.03))
    return merge_meshes(pieces)
