"""Radial animals, sea cucumbers, algae and seagrass."""

import math

import numpy as np

from .habitat_geometry import GOLD, IVORY, Surface, grid


def starfish(b):
    # Sample the five rounded rays as one continuous surface, including the web
    # between adjacent arms. Concentrate samples at the narrow arm tips.
    n = (12, 20, 32)[b.level]
    a = np.linspace(0, math.tau, n*5, endpoint=False)
    a -= .128*np.sin(5*a)
    lengths = .392+.018*np.sin(a*3+.45)
    outline = .098 + (lengths-.098) / (1+2.64*(1-np.cos(5*a)))
    rings = []
    for r in np.linspace(.025, 1, (5, 9, 14)[b.level]):
        reach = outline*r
        angle = a + .063*r*r*np.sin(a*2+.34)
        y = .028 + .083*(1-r**2)**.62*(1-.8*reach)
        rings.append(np.stack((reach*np.cos(angle), y, reach*np.sin(angle)), axis=-1))
    rings.append(rings[-1]*[.965, 0, .965]+[0, .007, 0])
    rings = np.array(rings)
    b.add(grid(rings, wrap=True, cap=True, uv=rings[:, :, (0, 2)]+.5), (.94, .366, .107), Surface.STAR)
    if b.level:
        for i in range(5):
            for ri in range(2, len(rings)-2):
                for j in (-3, 3) if b.level == 2 and ri % 2 and ri > 4 else (0,):
                    p = rings[ri, i*n+j]
                    b.oval(p, (.006, .005, .006), IVORY, small=True)


def urchin(b):
    purple = (.34, .16, .405)
    b.oval((0, .145, 0), (.169, .145, .169), purple, Surface.SHELL)
    # Equal-area spiral distribution over the test. Shorten the bottom spines
    # along their own axes so they end at the sediment.
    count = (52, 124, 198)[b.level]
    for i in range(count):
        a = i*2.399963
        y = 1 - (i+.5)*1.81/count
        r = math.sqrt(1-y*y)
        v = np.array([math.cos(a)*r, y, math.sin(a)*r])
        start = np.array([0, .145, 0]) + v*[.156, .134, .156]
        length = .097+.048*math.sin(i*3.53)+.028*math.cos(a*5)
        if y < 0:
            length = min(length, (start[1]-.002)/-y)
        tip = start + v*length
        b.tube([start, start+v*length*.30, tip], [.009, .007, .001],
               purple if i%3 else (.565, .315, .62), Surface.SPINE, fine=True)


def anemone(b):
    coral, lilac = (.76, .294, .397), (.82, .476, .84)
    a = np.linspace(0, math.tau, 2*b.radial, endpoint=False)
    rings = []
    for r, h in ((.164, -.008), (.176, .029), (.134, .132), (.154, .19), (.199, .215),
                 (.109, .199), (.056, .212), (.032, .193)):
        w = r*(1+.042*np.cos(12*a)+.04*np.sin(5*a+h*19))
        rings.append(np.stack((w*np.sin(a), h+.009*np.cos(6*a+h*26), w*np.cos(a)), axis=-1))
    b.add(grid(rings, wrap=True, cap=True), coral, Surface.SHELL)
    b.oval((0, .201, 0), (.034, .009, .012), (.275, .085, .106), small=True)
    for row, count in enumerate((17, 13, 9)):
        for i in range(count):
            angle = i*math.tau/count + .466*row
            d = np.array([math.cos(angle), 0, math.sin(angle)])
            side = np.array([-d[2], 0, d[0]])
            r = .167 - row*.043
            h = .133+.042*row+.031*math.cos(2.56*i+row)
            reach = .126-.039*row
            base = d*r+[0, .195, 0]
            tip = base + d*reach+[.043, h, .011] + side*.032*math.sin(i*1.77)
            b.tube([base, base+d*.023+[0, h*.41, 0], tip-d*.034-[0, .031, 0], tip, tip+[0, .013, 0]],
                   [.021, .017, .012, .014, .002], lilac if row != 1 else coral, Surface.TENTACLE,
                   smooth=True, fine=True)


def sea_cucumber(b):
    earth = (.615, .302, .17)
    b.loft([(.413, .097, .036, .052), (.341, .156, .008, .121), (.18, .192, .001, .157),
            (-.069, .188, .001, .159), (-.275, .156, .002, .133),
            (-.398, .113, .016, .076), (-.444, .082, .041, .021)], earth, Surface.SHELL)
    for i in range(7):
        a = (i-3)*.446
        for j in range(9):
            z = -.317+j*.075+.019*math.sin(i*3+j)
            t = 1-.34*(z/.4)**2
            p = np.array([.147*t*math.sin(a), .09*t*(1+math.cos(a)), z])
            v = np.array([math.sin(a), math.cos(a), .16*math.sin(j+i)])
            length = .044+.014*math.cos(j*2.69+i)
            b.tube([p, p+v*.023, p+v*length], [.022, .012, .002], earth, Surface.SPINE, fine=True)
    for i in range(12):
        a = math.tau*i/12
        d = np.array([math.sin(a), math.cos(a), 0])
        tip = d*(.055+.012*math.sin(3*i))+[0, .064, .436+.015*math.cos(i*1.9)]
        b.tube([d*.026+[0, .064, .38], d*.048+[0, .059, .42], tip],
               [.009, .006, .001], GOLD, fine=True)


def _blade(b, base, angle, height, reach, width, color, shape):
    """Twisted blades with a raised midrib and independently undulating margins."""
    rows, cols = (6, 12, 22)[b.level], (3, 5, 9)[b.level]
    t = np.linspace(0, 1, rows)[:, None]
    u = np.linspace(-1, 1, cols)[None, :]
    twist = angle + (.41 if shape == "eelgrass" else .88)*np.sin(t*4+angle)
    swell = np.sin(12*t+angle) * .065*height*t
    r = reach*t**1.48+swell
    if shape == "eelgrass":
        half = width*(1-.81*t**10)
        ripple = .06
    else:
        half = width*(.045+np.sin(math.pi*t**1.24)**.61)
        ripple = .29 if shape == "kelp" else .67
    side = u*half*(1+ripple*.27*np.sin(31*t+u*4))
    fold = half*(.15*(1-abs(u))+ripple*u*u*np.sin(21*t+u*3+angle))
    x = math.cos(angle)*r + np.cos(twist)*fold - np.sin(twist)*side
    z = math.sin(angle)*r + np.sin(twist)*fold + np.cos(twist)*side
    y = height*t + half*u*.13*np.cos(t*7) - .16*reach*t**4
    b.add(grid(np.stack((x, y, z), axis=-1)+base), color, Surface.BLADE)


def vegetation(b, kind):
    if kind == "kelp":
        gold, olive = (.66, .552, .174), (.43, .46, .128)
        for i in range(7):
            d = np.array([math.cos(i*2.4), 0, math.sin(i*2.4)])
            b.tube([(0, .105, 0), d*.074+[0, .038, 0], d*.161], [.02, .018, .006], olive, fine=True)
        for k in (-1, 1):
            def stalk(t):
                return np.array([(.18*k+.08*math.sin(6*t))*t, 1.96*t, k*.12*t**2])
            b.tube([stalk(i/10) for i in range(11)], [.018-.0013*i for i in range(11)], olive)
            for i in range(10):
                root = stalk(.13+.095*i)
                angle = 2.4*i+k*1.47
                b.oval(root, (.028, .046, .028), gold, small=True)
                _blade(b, root, angle, .553+.115*math.cos(i), .427+.124*math.sin(i+k),
                       .078, olive if i%3 else gold, kind)
    else:
        grass = kind == "eelgrass"
        for i in range(15 if grass else 9):
            angle = i*2.39996
            base = np.array([math.cos(angle), 0, math.sin(angle)])*(.048 if grass else .021)
            height = (.766 if grass else .285)*(1+.231*math.cos(i*3.68))
            reach = (.247 if grass else .176)*(.8+.48*math.sin(i*1.24))
            _blade(b, base, angle, height, reach, .017 if grass else .086,
                   (.274, .54, .235) if i%3 else (.49, .635, .182), kind)
