"""Pixel art and small world-space objects for the handheld coast."""
from functools import lru_cache
import math
import random

import numpy as np
from PIL import Image, ImageDraw


def site_seed(i, j):
    value = ((i * 73856093) ^ (j * 19349663)) & 0xffffffff
    value ^= value >> 16
    value = (value * 0x45d9f3b) & 0xffffffff
    return value ^ (value >> 16)


@lru_cache(maxsize=16)
def palm_sprite(variant=0):
    rng = random.Random(238 + variant)
    sprite = Image.new("RGBA", (128, 160))
    draw = ImageDraw.Draw(sprite)
    # Tall spires, broad fans, hanging skirts and wind-swept crowns.
    count, lift, droop, sweep = ((10, 40, 22, 0), (15, 28, 19, 0),
                                 (12, 35, 55, 0), (13, 34, 32, 18))[variant % 4]
    wind = rng.choice((-1, 1))
    lean = rng.uniform(-9, 9) - wind*sweep*.32
    crown_x, crown_y = 64 + lean, 51
    # Old leaf bases form hard collars. Give each segment a sunlit top
    # and two bark faces so its thickness reads even at moving resolution.
    for y in range(159, crown_y-1, -7):
        t = (159-y)/108
        center = 64 + lean*t*t + 2*math.sin(math.pi*t)
        radius = 3.3 + 4.3*(1-t)**2
        left, right = round(center-radius), round(center+radius)
        edge = round(center+radius*.26)
        draw.rectangle((left,y-6,edge,y), fill=rng.choice(("#987454","#a17954","#906b50")))
        draw.rectangle((edge+1,y-6,right,y), fill="#6d5040")
        draw.polygon(((left-1,y-6),(edge,y-5),(right+1,y-7),
                      (right,y-4),(edge,y-3),(left,y-4)), fill="#b59a6a")
        draw.line((edge,y-3,right,y-4), fill="#765e48")
        scar = rng.randint(left, edge-1)
        draw.rectangle((scar,y-2,scar+1,y-1), fill="#776044")
    phase = rng.random()*math.tau
    fronds = []
    for i in range(count):
        angle = phase + (i + rng.uniform(-.22, .22))*math.tau/count
        fronds.append((math.sin(angle), math.cos(angle), rng.uniform(.78, 1.04)))
    for toward, side, length in sorted(fronds):
        span = (side*52 + wind*sweep)*length
        span = max(8-crown_x, min(116-crown_x, span))
        rise = lift*(1.0-.40*toward)*length
        fall = droop*(1 + .38*toward)
        # Fit high spires inside the transparent atlas border so tips
        # retain their tapered ends when the camera moves underneath.
        apex = min(1., max(0., (2*rise-toward*14)/(2*(rise+fall))))
        excursion = rise*(2*apex-apex*apex) - fall*apex*apex - toward*14*apex
        vertical_scale = min(1., (crown_y-4)/max(1., excursion))
        midrib = []
        shade, sun, rib = rng.choice((
            ("#244d3d", "#639350", "#a3b969"), ("#305a36", "#759849", "#b3b967"),
            ("#1f5346", "#4e8655", "#88a965")))
        # At this texel density, grouped leaflets keep the open gaps
        # between fronds legible. The folded blade has two facing planes.
        for n in range(16):
            t = n/15
            x = 2*round((crown_x + span*t)/2)
            offset_y = -rise*(2*t-t*t) + fall*t*t + toward*14*t
            y = 2*round((crown_y + vertical_scale*offset_y)/2)
            midrib.append((x, y))
            spread = (1 + 10*math.sin(math.pi*t)**.8)*rng.uniform(.8, 1.14)
            for edge, color in ((-1, shade), (1, sun)):
                blade = spread*rng.uniform(.56, 1.22)
                tip_x = 2*round((x + span*.075 + edge*blade*(.4 + .55*abs(toward)))/2)
                tip_y = 2*round((y + blade*(.75 + edge*side*.75))/2)
                shoulder = (round((x+tip_x)*.5 + side*1.5), round((y+tip_y)*.5))
                draw.polygon(((x,y), shoulder, (tip_x+1,tip_y), (tip_x-1,tip_y),
                              (x-2,y+1)), fill=color)
        draw.line(midrib, fill=rib, width=2)
    for dx, dy in ((-4, 1), (2, 2), (-1, 6)):
        x, y = round(crown_x+dx), crown_y+dy
        draw.rectangle((x-2,y-1,x+3,y+3), fill="#785437")
        draw.rectangle((x+2,y,x+3,y+3), fill="#543e31")
        draw.line((x-2,y-1,x+1,y-1), fill="#c29b5c")
    return sprite


def project(camera, size):
    width, height = size
    sy, cy = math.sin(camera.yaw), math.cos(camera.yaw)
    sp, cp = math.sin(camera.pitch), math.cos(camera.pitch)
    focal = height/.82

    def point(x, y, z):
        dx, dz, up = x-camera.x, z-camera.z, y-camera.height
        forward = dx*sy + dz*cy
        depth = forward*cp + up*sp
        if depth < .22:
            return None
        scale = focal/depth
        return (width*.5 + scale*(dx*cy-dz*sy),
                height*.26 - scale*(up*cp-forward*sp), depth, scale)
    return point


@lru_cache(maxsize=1)
def _cloud_banks():
    """Small, fixed collections of sunlit blocks on the celestial sphere."""
    banks = []
    for index, (azimuth, altitude) in enumerate((
        (.24, .145), (1.17, .34), (2.38, .19), (-2.47, .27), (-1.36, .16), (-.58, .39)
    )):
        rng = random.Random(693 + index)
        grid = rng.uniform(.010, .018)
        side, ahead = math.sin(azimuth), math.cos(azimuth)
        faces = []
        # A low shelf with two or three rising turrets and a thin wisp.
        shelves = [(-10, 0, 8, 1), (-7, 1, 5, 2), (6, 1, 10, 2),
                   (-5, 2, 2, 4), (3, 2, 6, 3), (-3, 4, 0, rng.randint(5,7)),
                   (rng.randint(11,13), 0, 15, 1)]
        mirror = rng.choice((-1, 1))
        tiles = []
        vertices = {}
        for l, b, r, t in shelves:
            if mirror < 0:
                l, r = -r, -l
            for tint, polygon in (
                ((195, 207, 207), ((l,b), (r,b), (r,t), (l,t))),
                ((219, 225, 216), ((l,t), (r,t), (r-1,t+1), (l-1,t+1))),
                ((177, 194, 201), ((r,b), (r+1,b+1), (r+1,t), (r,t))),
            ):
                ids = []
                for u, v in polygon:
                    key = (u, v)
                    if key not in vertices:
                        vertices[key] = len(tiles)
                        tiles.append((side+ahead*u*grid, altitude+v*grid, ahead-side*u*grid))
                    ids.append(vertices[key])
                faces.append((tint, tuple(ids)))
        banks.append((side, altitude, ahead, np.asarray(tiles, dtype=np.float32).T, faces))
    return tuple(banks)


def draw_clouds(background, camera, sky_mask):
    height, width = sky_mask.shape
    focal = height/.82
    sy, cy = math.sin(camera.yaw), math.cos(camera.yaw)
    sp, cp = math.sin(camera.pitch), math.cos(camera.pitch)
    for bx, by, bz, vertices, faces in _cloud_banks():
        forward = bx*sy + bz*cy
        depth = forward*cp + by*sp
        side, up = bx*cy-bz*sy, by*cp-forward*sp
        # A conservative angular bound avoids projecting hidden banks.
        if (depth <= .25 or abs(side) > depth*width/(2*focal)+.34
                or up > depth*.26*.82+.34 or -up > depth*.74*.82+.34):
            continue
        x, y, z = vertices
        forward = x*sy + z*cy
        scale = focal/(forward*cp + y*sp)
        u = np.rint(width*.5 + (x*cy-z*sy)*scale).astype(np.intp)
        v = np.rint(height*.26 - (y*cp-forward*sp)*scale).astype(np.intp)
        l, r = max(0, int(u.min())), min(width, int(u.max())+1)
        t, b = max(0, int(v.min())), min(height, int(v.max())+1)
        if l >= r or t >= b:
            continue
        coords = list(zip((u-l).tolist(), (v-t).tolist()))
        region = background[t:b,l:r]
        tile = Image.fromarray(region)
        draw = ImageDraw.Draw(tile)
        for tint, indices in faces:
            draw.polygon([coords[i] for i in indices], fill=tint)
        np.copyto(region, np.asarray(tile), where=sky_mask[t:b,l:r,None])


@lru_cache(maxsize=128)
def _beach_site(strip, shore):
    seed = site_seed(strip, 51)
    along = strip*8 + 1 + (seed & 255)*6/255
    inland = .7 + ((seed >> 8) & 255)*16/255
    return float(shore(along)[0])-inland, along, seed


def beach_sites(z, shore):
    for strip in range(math.floor((z-18)/8), math.floor((z+18)/8)+1):
        yield _beach_site(strip, shore)


@lru_cache(maxsize=128)
def _beach_outline(x, z, seed, shore, bottom, beach_slope):
    # Tilt the shell or star to match its sand facet. Its orientation and
    # shape stay in world space; only the projection changes as we walk.
    angle = math.radians(seed % 360)
    star = seed & 1
    ground = float(bottom(x, z)) + .025
    _, gradient = shore(z)
    slope = beach_slope/math.hypot(1, gradient)
    outline = []
    for i in range(10 if star else 13):
        theta = angle + (i*math.pi/5 if star else (i-6)*.19)
        radius = (.29 if i % 2 == 0 else .105) if star else (.24 if i%2 else .22)
        dx, dz = radius*math.cos(theta), radius*math.sin(theta)
        outline.append((x+dx, ground+(gradient*dz-dx)*slope, z+dz))
    return ground, tuple(outline)


def draw_beach(color, camera, land, land_distance, shore, bottom, beach_slope):
    height, width = land.shape
    point = project(camera, (width, height))
    for x, z, seed in beach_sites(camera.z, shore):
        if (x-camera.x)**2 + (z-camera.z)**2 > 18**2:
            continue
        ground, vertices = _beach_outline(x, z, seed, shore, bottom, beach_slope)
        center = point(x, ground, z)
        if center is None:
            continue
        star = seed & 1
        outline = []
        for xyz in vertices:
            vertex = point(*xyz)
            if vertex is None:
                break
            outline.append(vertex[:2])
        else:
            if not star:
                outline.append(center[:2])
            def paint(draw, ox, oy):
                points = [(u-ox, v-oy) for u, v in outline]
                middle = (center[0]-ox, center[1]-oy)
                if star:
                    # Each arm has a shaded flank and raised dorsal ridge.
                    draw.polygon(points, fill=(171, 88, 56))
                    for i in range(0, 10, 2):
                        draw.polygon((middle, points[i], points[i+1]), fill=(215, 133, 79))
                else:
                    # Contrasting scallop ribs converge on its narrow hinge.
                    draw.polygon(points, fill=(192, 158, 133))
                    for i in (1, 4, 7, 10):
                        draw.polygon((middle, points[i], points[i+1]), fill=(239, 212, 175))
            paint_patch(color, outline, paint, land, land_distance, center[2], .4)


def paint_patch(color, bounds, paint, visible, distances, depth, tolerance=0):
    """Clip a small opaque drawing against the cached terrain/ceiling hit."""
    h, w = distances.shape
    x = max(0, math.floor(min(p[0] for p in bounds))-1)
    y = max(0, math.floor(min(p[1] for p in bounds))-1)
    r = min(w, math.ceil(max(p[0] for p in bounds))+2)
    b = min(h, math.ceil(max(p[1] for p in bounds))+2)
    if x >= r or y >= b:
        return
    region = color[y:b,x:r]
    tile = Image.fromarray(region)
    paint(ImageDraw.Draw(tile), x, y)
    mask = distances[y:b,x:r] + tolerance >= depth
    if visible is not None:
        mask &= visible[y:b,x:r]
    np.copyto(region, np.asarray(tile), where=mask[...,None])


# Each nearshore cell has a permanent school. The sandy bottom falls at 15
# degrees here, so the cell's depth follows its distance from the actual coast.
@lru_cache(maxsize=384)
def _shoal(i, j, bottom):
    seed = site_seed(i, j)
    x = i*10 + 3.5 + 3*((seed >> 8) & 255)/255
    z = j*10 + 3.5 + 3*((seed >> 16) & 255)/255
    depth = -float(bottom(x, z))
    if depth < .36:
        return None
    if depth < 3:
        species = "silverside"
    elif depth < 8:
        species = "stingray" if seed % 4 == 0 else "butterflyfish"
    else:
        species = "moon_jelly" if seed % 3 == 0 else "mackerel"
    count = {"silverside": 4 + seed % 3, "butterflyfish": 2 + seed % 2,
             "stingray": 1, "mackerel": 3 + seed % 3, "moon_jelly": 2}[species]
    return x, z, species, count, seed


# Orbital speed, horizontal radii and school spacing in metres.
_SWIM = {
    "silverside": (.69, 1.7, 1.1, .36), "butterflyfish": (.45, 1.2, .9, .58),
    "stingray": (.26, 2.6, 1.8, 0), "mackerel": (.52, 3.2, 2.2, .73),
    "moon_jelly": (.19, .59, .74, 1.15),
}


def fish_positions(camera, seconds, bottom):
    candidates = []
    for i in range(math.floor((camera.x-17)/10), math.floor((camera.x+17)/10)+1):
        for j in range(math.floor((camera.z-17)/10), math.floor((camera.z+17)/10)+1):
            site = _shoal(i, j, bottom)
            if site is None:
                continue
            cx, cz, species, count, seed = site
            speed, rx, rz, spacing = _SWIM[species]
            phase = (seconds*speed + seed % 97) % math.tau
            for k in range(count):
                angle = phase - .11*k
                x = cx + rx*math.sin(angle) + (k - count*.5)*spacing
                z = cz + rz*math.cos(angle) + (k % 2 - .5)*spacing
                if (camera.x-x)**2 + (camera.z-z)**2 <= 14**2:
                    candidates.append((x, z, angle, k, species, seed))
    if not candidates:
        return
    # Query the beach model once per frame for the whole school population.
    xs, zs = zip(*((c[0], c[1]) for c in candidates))
    beds = bottom(np.asarray(xs), np.asarray(zs))
    for (x, z, phase, k, species, seed), bed in zip(candidates, beds):
        if bed > -.48:
            continue
        wave = math.sin(2*phase + k*.77)
        if species == "stingray":
            y = bed + .35 + .07*wave
        elif species == "silverside":
            y = -.52 + .12*wave
        elif species == "moon_jelly":
            y = -2.15 - seed % 7 + .35*math.sin(seconds*1.6 + k)
        elif species == "butterflyfish":
            y = bed*.55 + .25*wave
        else:
            y = -2.5 - seed % 6 + .22*wave
        y = max(float(bed)+.25, y)
        if abs(y-camera.height) < 14:
            yield x, y, z, phase, k, species


# Sizes are half-length and half-height. Distance bands keep color work out
# of the pixel loop. Top, flank, belly and marking are separate flat faces.
_SPECIES = {
    "silverside": (.23, .055, ((88,140,135),(160,192,170),(208,222,187),(66,102,101))),
    "butterflyfish": (.25, .16, ((246,197,89),(217,141,52),(249,223,144),(55,65,68))),
    "stingray": (.66, .21, ((147,132,94),(114,100,78),(177,158,117),(83,77,69))),
    "mackerel": (.37, .11, ((75,144,147),(101,163,168),(194,211,191),(47,98,108))),
    "moon_jelly": (.23, .32, ((185,188,213),(146,153,191),(197,205,214),(122,146,170))),
}


@lru_cache(maxsize=80)
def _sea_palette(species, band):
    fog = np.float16(band/17)
    pigment = np.array(_SPECIES[species][2], dtype=np.float16)
    water = np.array((32,91,100), dtype=np.float16)
    return [tuple(map(int, row)) for row in pigment*(1-fog) + water*fog]


def _draw_creature(draw, x, y, length, height, beat, species, palette):
    top, flank, belly, mark = palette
    def polygon(vertices, color):
        draw.polygon([(x+a*length, y+b*height) for a,b in vertices], fill=color)
    if species == "moon_jelly":
        # Four oral arms below a pulsing bell; stepped rim catches the light.
        for arm in (-.62, -.22, .22, .62):
            tip = arm + .16*beat
            polygon(((arm-.08,.12),(arm+.09,.12),(tip+.07,.91),(tip-.05,1.1)), mark)
        polygon(((-1,.20),(-1,-.33),(-.73,-.33),(-.73,-.66),(-.37,-.9),
                 (.40,-.9),(.72,-.66),(.72,-.33),(1,-.33),(1,.20)), flank)
        polygon(((-.73,-.37),(-.35,-.80),(.38,-.80),(.67,-.4),(.2,-.52)), top)
        polygon(((-1,.03),(1,.03),(1,.2),(.65,.32),(-.66,.32),(-1,.19)), belly)
        return
    if species == "stingray":
        # The near pectoral fin sweeps past the body. The tail trails the disc.
        polygon(((-.4,0),(-1.86,beat*.38),(-1.55,beat*.38+.15),(-.33,.29)), mark)
        polygon(((-.82,0),(-.55,-.55),(0,-1.3+beat*.46),(.24,-.43),
                 (.88,-.18),(1,.1),(.54,.30),(-.08,1.11+beat*.46)), flank)
        polygon(((-.77,.02),(-.48,-.45),(0,-1.3+beat*.46),(.20,-.35),
                 (.84,-.13),(.24,.04)), top)
        polygon(((.16,.22),(-.08,1.11+beat*.46),(.53,.29)), belly)
    else:
        # Forked tail and a darker flank below a faceted dorsal surface.
        polygon(((-.60,0),(-1.30,-.84+beat*.30),(-1.12,beat*.30),
                 (-1.30,.87+beat*.30)), flank)
        polygon(((-.83,-.12),(-.52,-.74),(-.13,-1),(.44,-.90),(.92,-.33),
                 (1,.12),(.51,.64),(-.22,.89),(-.65,.48)), flank)
        polygon(((-.72,-.30),(-.13,-1),(.44,-.90),(.89,-.33),(.13,-.54)), top)
        polygon(((-.63,.34),(.06,.44),(.80,.21),(.51,.64),(-.22,.89)), belly)
        if species == "butterflyfish":
            polygon(((.43,-.84),(.58,-.66),(.46,.58),(.27,.69)), mark)
            polygon(((-.39,-.54),(-.10,-.56),(-.11,-.02),(-.40,.02)), mark)
        elif species == "mackerel" and abs(length) > 3:
            for offset in (-.41, -.06, .29):
                polygon(((offset,-.73),(offset+.14,-.79),(offset+.23,.02)), mark)
    if height > 1.2:
        draw.point((x+.62*length, y-.24*height), fill=mark)


def draw_sea_life(color, camera, seconds, bottom, distances, trail):
    h, w = distances.shape
    point = project(camera, (w, h))
    sy, cy = math.sin(camera.yaw), math.cos(camera.yaw)
    fish = []
    for x, y, z, phase, k, species in fish_positions(camera, seconds, bottom):
        center = point(x, y, z)
        if center is None or center[2] >= 14:
            continue
        u, v, depth, scale = center
        half_length, half_height = _SPECIES[species][:2]
        margin = scale*max(half_length*2, half_height*2)
        if -margin <= u < w+margin and -margin <= v < h+margin:
            fish.append((depth, u, v, scale, phase, k, species))
    # Keep the nearest animals when several schools enter the same small view.
    for depth, u, v, scale, phase, k, species in reversed(sorted(fish)[:14]):
        _, rx, rz, _ = _SWIM[species]
        dx, dz = rx*math.cos(phase), -rz*math.sin(phase)
        side = (dx*cy-dz*sy)/math.hypot(dx, dz)
        half_length, half_height = _SPECIES[species][:2]
        beat = math.sin(seconds*(2.4 if species == "stingray" else 6.0) + k)
        length = math.copysign(scale*half_length*(.34+.66*abs(side)), side)
        thick = max(.55, scale*half_height)
        if species == "moon_jelly":
            length = scale*half_length*(1+.12*math.sin(seconds*1.6+k))
        bounds = [(u-abs(length)*2,v-2*thick),(u+abs(length)*2,v+2*thick)]
        palette = _sea_palette(species, round(depth))
        def paint(draw, ox, oy):
            _draw_creature(draw, u-ox, v-oy, length, thick, beat, species, palette)
        paint_patch(color, bounds, paint, None, distances, depth)
    for born, x, y, z in trail:
        age = seconds-born
        if y >= 0 or not 0 <= age < 1.4:
            continue
        for k in range(3):
            rise = y + .12 + age*(.6+k*.12)
            if rise >= 0:
                continue
            center = point(x+.11*math.sin(age*4+k), rise, z+.09*k)
            if center is None:
                continue
            u,v,depth,scale = center
            radius = max(1, scale*(.018+.012*age))
            bounds = [(u-radius,v-radius),(u+radius,v+radius)]
            def bubble(draw, ox, oy):
                left, top = round(u-radius)-ox, round(v-radius)-oy
                right, base = round(u+radius)-ox, round(v+radius)-oy
                draw.line(((left,base-1),(left,top),(right-1,top)), fill=(172,222,215))
                draw.line(((right,top+1),(right,base),(left+1,base)), fill=(91,157,172))
            paint_patch(color, bounds, bubble, None, distances, depth)


class WaterTrail:
    def __init__(self):
        self.events = []

    def advance(self, seconds, previous, pose, bottom):
        self.events[:] = [event for event in self.events if 0 <= seconds-event[0] < 1.4]
        x, z, _, _, height, _ = pose
        moved = (x, z, height) != (previous[0], previous[1], previous[4])
        if not moved or bottom(x, z) >= 0:
            return
        crossing = (height < 0) != (previous[4] < 0)
        if not crossing and self.events and seconds-self.events[-1][0] < .28:
            return
        if crossing or height >= 0:
            self.events.append((seconds, x, 0., z))
        if height < 0:
            # Air escapes beside the diver's regulator, then rises in place.
            yaw = pose[2]
            self.events.append((seconds, x+.30*math.cos(yaw), height, z-.30*math.sin(yaw)))
        del self.events[:-8]

    def light_surface(self, water, coords, seconds):
        x, z = coords
        for born, px, height, pz in self.events:
            age = seconds-born
            if height < 0 or not 0 <= age < 1.4:
                continue
            radius = .23 + age*.98
            near = (abs(x-px) < radius+.11) & (abs(z-pz) < radius+.11)
            distance = np.hypot(x[near]-px, z[near]-pz)
            crest = np.maximum(0, 1-abs(distance-radius)/.10)*(1-age/1.4)
            water[near] += crest[:,None]*np.array((84, 77, 63), dtype=np.float32)
