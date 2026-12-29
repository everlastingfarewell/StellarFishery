"""Carapaces, jointed appendages, mollusc shells and soft-bodied swimmers."""

import math

import numpy as np

from .habitat_geometry import GOLD, INK, IVORY, Surface, grid


def crab(b):
    olive, blue, red = (.395, .43, .24), (.19, .56, .73), (.89, .32, .15)
    b.loft([(.158, .134, .082, .078), (.123, .157, .069, .153),
            (.046, .191, .047, .207), (-.016, .188, .052, .233),
            (-.105, .139, .069, .14), (-.131, .111, .087, .084)], olive, Surface.SHELL, top_uv=True)
    for s in (-1, 1):
        def leg(points, radii, color, **kwargs):
            b.tube([(s*x, y, z) for x, y, z in points], radii, color, **kwargs)

        # Dentate edges lead into the two long lateral spines of a blue crab.
        for i in range(9):
            t = i/8
            x = .115 + .114*math.sin(1.45*t)
            z = .136 - .146*t
            leg([(x-.012, .122, z), (x+(.066 if i == 8 else .02), .126, z+.014)],
                [.019, .001], olive, fine=True)
        leg([(.064, .115, .11), (.098, .141, .17)], [.017, .011], olive)
        b.eye((s*.098, .144, .17), .016, (s*.32, .23, .95), (.31, .28, .16))
        for i in range(4):
            z = .064-i*.047
            end = .148-i*.115
            reach = (.424, .461, .414, .326)[i]
            leg([(.125, .082, z), (.239, .103, z-.02), (reach*.8, .125, end*.61),
                 (reach*.95, .062, end*.84), (reach, .014, end)],
                [.028, .022, .017, .012, .004], blue)
            if i == 3:
                b.oval((s*.324, .024, -.225), (.045, .014, .084), blue, Surface.SHELL, (0, -s*29, 0))
            else:
                leg([(reach*.95, .062, end*.84), (reach, .014, end), (reach+.03, .004, end+.01)],
                    [.011, .007, .001], IVORY, fine=True)
        leg([(.135, .087, .085), (.26, .081, .127), (.297, .118, .201), (.23, .144, .264)],
            [.038, .03, .034, .032], blue)
        b.oval((s*.208, .145, .278), (.052, .045, .083), blue, Surface.SHELL, (0, -s*48, 0))
        # Splay the two fingers in the plane of the carapace as well as vertically.
        leg([(.194, .132, .282), (.134, .125, .298), (.091, .13, .31), (.072, .137, .333)],
            [.028, .017, .009, .0015], IVORY, smooth=True)
        leg([(.189, .158, .31), (.164, .17, .35), (.119, .162, .374), (.084, .149, .36)],
            [.026, .02, .011, .002], red, smooth=True)
        if b.level:
            for i in range(3):
                leg([(.144-.017*i, .133, .305+.004*i), (.138-.017*i, .138, .324+.003*i)],
                    [.006, .001], IVORY, fine=True)
            for i in range(4):
                z = .064-.047*i
                b.oval((s*.239, .103, z-.02), (.023, .023, .027), blue, Surface.SHELL, small=True)
    b.tube([(-.056, .084, .15), (0, .072, .16), (.056, .084, .15)], [.009]*3, IVORY)


def horseshoe(b):
    bronze, edge = (.45, .394, .235), (.62, .512, .296)
    # A domed prosoma with a notched rear margin and swept genal spines.
    angles = np.linspace(0, math.tau, b.radial*2, endpoint=False)
    radius = np.linspace(.025, 1, (5, 10, 16)[b.level])[:, None]
    x = radius*.215*np.sin(angles)
    z = radius*.234*np.cos(angles)
    z = .049 + np.where(z < 0, z*(.31+.94*np.sin(angles)**2), z)
    y = .02 + .133*np.sqrt(1-radius**2) - .011*radius**3 * np.sin(angles)**2
    y += .012*np.exp(-((abs(x)-.094)/.019)**2)
    shell = np.stack((x, y, z), axis=-1)
    shell = np.concatenate((shell, shell[-1:]*[.98, 0, .98]+[0, .004, 0]))
    b.add(grid(shell, wrap=True, cap=True, flip=True, uv=shell[:, :, (0, 2)]*2+.42), bronze, Surface.SHELL)
    b.loft([(.012, .125, .02, .137), (-.06, .116, .015, .145),
            (-.178, .092, .012, .093), (-.214, .06, .027, .051)], bronze, Surface.SHELL, top_uv=True)
    for s in (-1, 1):
        b.tube([(s*.163, .043, .035), (s*.188, .036, -.041),
                (s*.188, .027, -.112), (s*.185, .014, -.19)],
               [.023, .024, .015, .001], bronze, smooth=True)
        b.oval((s*.105, .146, .084), (.014, .009, .024), INK, rot=(0, s*17, 0), small=True)
        b.tube([(s*.047, .119, .169), (s*.066, .15, .069), (s*.061, .098, -.032)],
               [.004, .006, .003], edge, smooth=True)
        for i in range(6):
            x, z = .138-.009*i, -.049-i*.026
            b.tube([(s*x, .051, z), (s*(x+.03), .036, z-.042)], [.012, .001], edge, fine=True)
        for i in range(5):
            z = .15-.043*i
            b.tube([(s*.041, .043, z), (s*.121, .028, z-.023), (s*.094, .005, z-.052)],
                   [.014, .009, .003], bronze, fine=True)
    b.tube([(0, .053, -.19), (0, .043, -.26), (0, .016, -.579)], [.021, .016, .001], edge)


def shrimp(b):
    vermilion, coral = (.85, .23, .105), (.98, .56, .36)
    b.loft([(.222, .087, .021, .034), (.16, .126, -.028, .063), (.05, .138, -.048, .076),
            (-.03, .129, -.03, .065)], vermilion, Surface.SHELL)
    b.tube([(0, .115, .113), (0, .102, .222), (0, .145, .337)], [.02, .009, .001], coral)
    if b.level:
        for i in range(6):
            z = .166+.023*i
            y = .114+.15*abs(z-.215)
            b.tube([(0, y-.011, z), (0, y+.012, z+.015)], [.006, .001], coral, fine=True)
    for i in range(6):
        z = -.032-.052*i
        y = .058-.0045*i*i
        r = .066-.0065*i
        b.oval((0, y, z), (r, r*1.1, .056), vermilion, Surface.SHELL, (i*-5, 0, 0))
        if b.level:
            # Thin pale posterior margin of each overlapping abdominal plate.
            a = np.linspace(-1.83, 1.83, 11)
            ridge = np.column_stack((r*.96*np.sin(a), y+r*1.06*np.cos(a), z-.017+.005*np.cos(a)))
            b.tube(ridge, [.003]*len(a), coral, fine=True)
    for s in (-1, 1):
        b.tube([(s*.032, .076, .165), (s*.057, .101, .205)], [.014, .009], coral)
        b.eye((s*.057, .101, .205), .022, (s*.86, .32, .51), (.33, .25, .19))
        for j in (1, -1):
            b.tube([(s*.024, .069, .2), (s*.071, .074+.065*j, .311),
                    (s*.126, .07+.099*j, .421), (s*.21, -.006+.074*j, .523)],
                   [.006, .004, .0025, .0008], coral, smooth=True, fine=True)
        for i in range(5):
            z = .156-.034*i
            b.tube([(s*.03, .003, z), (s*.07, -.062, z+.023), (s*.084, -.108, z+.108-i*.022)],
                   [.009, .005, .001], coral, fine=True)
            z = -.035-.049*i
            y = .002-.004*i*i
            b.fin([(s*.029, y+.011, z+.015), (s*.03, y+.011, z-.017)],
                  [(s*.048, y-.047, z-.012), (s*.059, y-.078, z-.067)], coral, fine=True)
        for j in (1, 2):
            b.fin([(0, -.064, -.29), (s*.025, -.06, -.28)],
                  [(s*(j-1)*.052, -.13, -.419), (s*j*.055, -.134, -.409),
                   (s*j*.065, -.112, -.37)], vermilion, fine=True)
    b.tube([(0, -.06, -.274), (0, -.15, -.43)], [.026, .002], coral)


def squid(b):
    rose, pearl = (.84, .42, .335), (.97, .724, .60)
    b.loft([(.45, .006, -.006, .007), (.39, .039, -.034, .037), (.26, .084, -.067, .078),
            (.074, .107, -.091, .098), (-.072, .094, -.081, .091),
            (-.112, .074, -.059, .063)], rose, Surface.MANTLE)
    b.oval((0, 0, -.157), (.09, .074, .096), pearl, Surface.MANTLE)
    b.tube([(0, -.062, -.073), (0, -.082, -.179)], [.027, .013], pearl)
    for s in (-1, 1):
        b.fin([(s*.004, 0, .447), (s*.052, 0, .32), (s*.063, .003, .13)],
              [(s*.034, 0, .438), (s*.18, .012, .31), (s*.182, .024, .237), (s*.089, .02, .132)],
              rose, arch=(0, .014, 0))
        b.eye((s*.078, .011, -.165), .045, (s, .03, -.15), (.76, .85, .87))
        # Two much longer feeding tentacles with expanded clubs.
        b.tube([(s*.04, -.018, -.197), (s*.09, -.08, -.326), (s*.114, -.057, -.504),
                (s*.169, -.017, -.594), (s*.193, -.034, -.667)],
               [.012, .007, .008, .019, .003], rose, smooth=True)
    for i in range(8):
        a = math.tau*i/8
        x, y = math.cos(a), math.sin(a)
        reach = .41+.061*math.cos(i*1.83)
        path = [(.046*x, .041*y, -.186), (.061*x, .06*y, -.26),
                (.094*x, .09*y, -.335), (.113*x-.02*y, .109*y+.013*x, -reach),
                (.09*x-.034*y, .085*y+.017*x, -reach-.04)]
        b.tube(path, [.02, .017, .012, .008, .001], pearl, smooth=True)
        if b.level:
            for t in (.1, .36, .63, .88):
                p = (1-t)*np.array(path[1]) + t*np.array(path[2]) - np.array([x, y, 0])*.014
                b.oval(p, (.005,)*3, IVORY, small=True)


def shell_bed(b, barnacles):
    # The colony attaches to a common low outcrop rather than hovering over loose sand.
    for x, z, w, d in ((-.116, -.05, .208, .184), (.096, .064, .208, .18), (.095, -.11, .147, .139),
                       (-.089, .119, .154, .108)):
        b.oval((x, -.032, z), (w, .077, d), (.29, .32, .30), Surface.SHELL, (0, x*330, 0))
    for i, (x, z, size) in enumerate(((-.164, -.068, .87), (.005, -.123, 1.06), (.164, -.046, .86),
                                       (-.118, .095, .85), (.063, .108, .94), (.208, .083, .61))):
        if barnacles:
            n = (12, 24, 48)[b.level]
            a = np.linspace(0, math.tau, n, endpoint=False)+i
            shell = []
            for r, h in ((.092, 0), (.082, .047), (.055, .117), (.049, .139), (.036, .125), (.034, .087)):
                radius = r*size*(1+.057*np.cos(6*a)+.022*np.sin(18*a))
                y = .018+size*h*(1+.077*np.sin(a*3)+.05*np.cos(6*a))
                shell.append(np.stack((x+radius*np.sin(a), y, z+radius*np.cos(a)), axis=-1))
            b.add(grid(shell, wrap=True), IVORY, Surface.PLATE)
            b.oval((x, .018+.093*size, z), (.035*size, .016*size, .035*size), INK, small=True)
            for s in (-1, 1):
                b.oval((x+s*.015*size, .018+.113*size, z), (.012*size, .012*size, .031*size),
                       GOLD, rot=(0, 0, -s*26), small=True)
        else:
            # Opposing blue-black valves with a pointed umbo at the attached end.
            yaw = (-39, -12, 26, -121, 156, 114)[i]
            angle = math.radians(yaw)
            for s in (-1, 1):
                offset = .018*size*s
                b.loft([(.124, .018, .003, .007), (.096, .063, -.015, .022),
                        (.033, .081, -.032, .032), (-.057, .05, -.038, .028),
                        (-.136, -.01, -.031, .009)], (.21, .29, .39), Surface.NACRE,
                       rot=(-15, yaw, 0), pos=(x+offset*math.cos(angle), .048, z-offset*math.sin(angle)))
            b.tube([(x, .027, z), (x-.14*math.sin(angle), .014, z-.14*math.cos(angle))],
                   [.014, .005], INK, fine=True)
