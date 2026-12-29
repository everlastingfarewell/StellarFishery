"""Species-specific body sections, paired fins, jaws and light organs."""

import math

import numpy as np

from .assets_hq import _anatomical_fish_body, _sample_polyline
from .habitat_geometry import AQUA, INK, IVORY, Surface, grid


def _midline(b, root, edge, color):
    b.fin([(0, y, z) for z, y in root], [(0, y, z) for z, y in edge], color, arch=(.006, 0, 0))


def _tail(b, z, y, length, height, color, notch=.64):
    _midline(b, [(z, y + height * .24), (z, y - height * .24)],
             [(z - length * .89, y + height), (z - length, y + height * .84),
              (z - length * notch, y), (z - length, y - height * .84),
              (z - length * .89, y - height)], color)


def mudskipper(b):
    olive, rust = (.53, .47, .28), (.91, .48, .18)
    b.loft([(.216, .11, .073, .032), (.187, .156, .052, .066), (.123, .17, .034, .084),
            (.052, .142, .021, .071), (-.054, .115, .006, .052), (-.17, .086, .002, .031),
            (-.262, .065, .019, .013)], olive, Surface.MUD)
    b.tube([(-.066, .087, .189), (0, .088, .22), (.066, .087, .189)], [.003, .005, .003], INK, smooth=True)
    for s in (-1, 1):
        b.oval((s*.034, .163, .136), (.041, .045, .048), olive, Surface.SHELL)
        b.eye((s*.041, .181, .147), .030, (s*.63, .42, .74))
        # Thick, jointed pectoral bases support the fish above the mud.
        b.tube([(s*.05, .081, .093), (s*.099, .058, .071), (s*.111, .018, .049)],
               [.036, .025, .018], olive, smooth=True)
        b.fin([(s*.101, .021, .063), (s*.111, .021, .028)],
              [(s*.164, .004, .028), (s*.16, .004, -.013), (s*.105, .005, -.048)], rust,
              arch=(0, .011, 0))
    _midline(b, [(.075, .122), (-.038, .105)],
             [(.045, .237), (.015, .25), (-.048, .218), (-.058, .131)], rust)
    _midline(b, [(-.045, .091), (-.175, .057), (-.246, .044)],
             [(-.074, .166), (-.16, .139), (-.262, .081)], olive)
    _tail(b, -.251, .041, .102, .041, rust, 1.18)


def flatfish(b):
    sand, fringe = (.64, .49, .31), (.75, .57, .36)
    sections = [(.364, .058, .019, .026), (.321, .091, .007, .088),
                (.218, .116, .004, .152), (.065, .128, .001, .197),
                (-.116, .097, .002, .181), (-.268, .064, .005, .105),
                (-.353, .047, .012, .045)]
    b.loft(sections, sand, Surface.SAND, top_uv=True)
    for s in (-1, 1):
        root = [(s*w*.90, (hi+lo)*.5, z) for z, hi, lo, w in sections]
        margin = [(s*(w+f), .013, z-.018) for (z, _, _, w), f in
                  zip(sections, (.003, .023, .047, .064, .059, .047, .008))]
        b.fin(root, margin, fringe, arch=(0, .009, 0))
    b.fin([(-.042, .03, -.335), (.042, .03, -.335)],
          [(-.108, .017, -.446), (-.071, .022, -.49), (.068, .021, -.486), (.103, .016, -.44)], fringe)
    # Both eyes sit on the exposed side. The blind side rests against the bottom.
    for x, y, z in ((-.047, .104, .247), (.024, .10, .284)):
        b.oval((x, y, z), (.035, .027, .036), sand, Surface.SAND, small=True)
        b.eye((x, y+.016, z+.006), .023, (.14, .86, .52))
    b.fin([(.04, .097, .22), (.08, .088, .201)],
          [(.064, .139, .127), (.119, .126, .096), (.149, .09, .13)], fringe)
    b.tube([(-.065, .053, .328), (-.018, .043, .368), (.039, .04, .356)], [.003]*3, INK, smooth=True)


def lanternfish(b):
    steel, fin = (.32, .58, .71), (.43, .62, .66)
    stations = [(.365, .033, -.025, .026), (.314, .097, -.066, .071),
                (.226, .126, -.106, .102), (.136, .131, -.132, .107),
                (-.012, .121, -.116, .092), (-.162, .084, -.081, .065),
                (-.26, .049, -.04, .042), (-.337, .036, -.026, .025)]
    body = _anatomical_fish_body(stations, (.252, .037, .062),
                                 (11, 25, 41)[b.level], b.radial)
    b.add(body, steel, Surface.SILVER)
    _midline(b, [(.08, .115), (-.106, .093)], [(.003, .232), (-.091, .18), (-.139, .113)], fin)
    _midline(b, [(-.212, .052), (-.274, .039)], [(-.245, .092), (-.283, .061)], fin)
    _midline(b, [(-.058, -.094), (-.255, -.029)], [(-.117, -.164), (-.281, -.056)], fin)
    _tail(b, -.324, .004, .144, .13, fin)
    for s in (-1, 1):
        b.eye((s*.085, .037, .252), .061, (s, .06, .18), (.76, .85, .87))
        b.tube([(s*.012, .000, .368), (s*.071, -.032, .316), (s*.09, -.048, .239)],
               [.003, .005, .002], INK, smooth=True)
        b.fin([(s*.096, .002, .123), (s*.087, -.058, .123)],
              [(s*.185, -.003, -.029), (s*.179, -.046, -.063), (s*.118, -.09, -.03)], fin)
        b.fin([(s*.025, -.104, .04), (s*.034, -.108, .006)],
              [(s*.072, -.176, -.023), (s*.045, -.14, -.09)], fin, fine=True)
        # Ventral photophores follow the taper of the actual flank.
        for i, (z, x, y) in enumerate(((.266, .069, -.061), (.19, .08, -.079),
                                       (.122, .084, -.084), (.064, .078, -.085),
                                       (.008, .073, -.082), (-.055, .068, -.072),
                                       (-.12, .058, -.062), (-.17, .05, -.049),
                                       (-.222, .041, -.035), (-.289, .032, -.014))):
            if b.level == 0 and i % 2:
                continue
            b.oval((s*x, y, z), (.012, .011, .013), AQUA, small=True, glow=1.65)


def _gape(b, width, height, center_z, rake, color):
    """Recessed throat, sloping lip and two interleaved rows of inward-pointing teeth."""
    def lip(a):
        return np.array((width*math.sin(a), height*math.cos(a),
                         center_z - rake*math.cos(a) - .46*width*math.sin(a)**2))

    angles = np.linspace(0, math.tau, b.radial*2, endpoint=False)
    rim = np.array([lip(a) for a in angles])
    center = np.array([0, 0, center_z - width*.87])
    throat = [center + (rim-center)*r - [0, 0, .15*width*math.sin(r*math.pi)] for r in (1, .81, .49, .045)]
    b.add(grid(throat, wrap=True, cap=False, flip=True), (.23, .054, .091))
    b.oval(center, (width*.17, height*.17, width*.06), INK, small=True)
    b.tube([*rim, rim[0]], [width*.077]*(len(rim)+1), color)
    for side in (0, 1):
        count = (5 if b.level == 0 else 11) - side
        for i, a in enumerate(np.linspace(-1.28, 1.28, count) + side*math.pi):
            p = lip(a)
            d = np.array([-p[0]*.27, -p[1]*(.44 + .30*math.sin(1.96*i)**2), -width*.18])
            b.tube([p, p+d*.54+[0, 0, .061*width], p+d],
                   [width*.041, width*.021, .0008], IVORY, fine=True, smooth=True)


def _predator(b, angler):
    """Hollow front ring of the head joins the gape without a solid muzzle across it."""
    if angler:
        color, fin = (.26, .195, .245), (.44, .265, .25)
        jaw = (.195, .153, .316, .088)
        rings = [(.125, .262, -.244, .244), (-.048, .24, -.254, .219),
                 (-.216, .148, -.144, .132), (-.305, .071, -.058, .064),
                 (-.391, .049, -.032, .034)]
    else:
        color, fin = (.16, .17, .235), (.33, .245, .41)
        jaw = (.069, .057, .66, .018)
        rings = [(.56, .101, -.084, .094), (.45, .093, -.096, .092),
                 (.31, .073, -.084, .072), (.046, .071, -.075, .067),
                 (-.28, .046, -.064, .05), (-.526, .03, -.029, .027),
                 (-.655, .019, -.014, .013)]
    w, h, z0, rake = jaw
    a = np.linspace(0, math.tau, b.radial*2, endpoint=False)
    sn, cs = np.sin(a), np.cos(a)
    front = np.stack((w*sn, h*cs, z0 - rake*cs - .46*w*sn**2), axis=-1)
    sections = [front]
    for z, yt, yb, width in rings:
        sections.append(np.stack((width*sn, (yt+yb)*.5 + (yt-yb)*.5*cs, np.full_like(sn, z)), axis=-1))
    count = len(rings)*(b.level+1)+1
    points = _sample_polyline(np.reshape(sections, (len(sections), -1)), count).reshape(count, len(a), 3)
    uv = np.stack(((z0 - points[:, :, 2]) / (z0 - rings[-1][0]),
                   .5 + points[:, :, 1]/(2*rings[0][1])), axis=-1)
    # Taper to a pinched tail root, leaving the mouth open.
    points = np.concatenate((points, points[-1:] * [0.04, .04, 1] - [0, 0, .008]))
    b.add(grid(points, wrap=True, uv=np.vstack((uv, uv[-1:]))), color, Surface.DARK)
    _gape(b, *jaw, fin)
    if angler:
        _tail(b, -.38, .008, .153, .139, fin, 1.09)
        _midline(b, [(-.126, .177), (-.299, .051)], [(-.208, .248), (-.34, .19), (-.387, .068)], fin)
        _midline(b, [(-.181, -.153), (-.303, -.038)], [(-.29, -.16), (-.378, -.066)], fin)
        for s in (-1, 1):
            b.eye((s*.166, .164, .143), .034, (s*.76, .32, .7))
            b.fin([(s*.222, .019, .037), (s*.21, -.094, .02)],
                  [(s*.318, .022, -.102), (s*.334, -.101, -.18), (s*.24, -.168, -.125)], fin)
        b.tube([(0, .223, .107), (0, .395, .109), (0, .538, .216), (0, .54, .383), (0, .425, .46)],
               [.025, .015, .011, .009, .011], color, smooth=True)
        b.oval((0, .405, .46), (.042, .052, .044), AQUA, glow=2.25)
    else:
        _tail(b, -.641, .003, .124, .068, fin)
        _midline(b, [(-.14, .042), (-.54, .022)], [(-.25, .112), (-.493, .092), (-.62, .026)], fin)
        _midline(b, [(-.302, -.042), (-.561, -.019)], [(-.4, -.113), (-.604, -.041)], fin)
        axial, half_width = np.array(rings)[::-1, (0, 3)].T
        for s in (-1, 1):
            b.eye((s*.076, .042, .549), .035, (s, .18, .22))
            b.oval((s*.092, -.012, .518), (.01, .009, .029), (.98, .21, .09), small=True, glow=.82)
            for i in range(0, 19, 1 if b.level else 2):
                t = i / 18
                z = .43 - t*.985
                width = np.interp(z, axial, half_width)
                b.oval((s*width*.84, -width*.56-.004, z), (.007, .007, .01), AQUA, small=True, glow=1.65)
        b.tube([(0, -.063, .641), (0, -.173, .626), (.024, -.306, .49), (.038, -.338, .32)],
               [.009, .006, .004, .003], color, smooth=True)
        b.oval((.038, -.338, .315), (.014, .013, .028), AQUA, glow=1.65)


def angler(b):
    _predator(b, True)


def dragonfish(b):
    _predator(b, False)
