"""The two swords he fights with, a long katana in the right hand and a shorter blade in the left,
and their empty scabbards in the sash at his left hip.

Each sword is authored in the space of its own bone, lying along -Z through the grip, with the
cutting edge down and the back of the blade up.
"""
import math
import numpy as np
from kit import norm
from rig import SAYA_AT


def sword(B, bone, blade, hilt, segs):
    G = np.array(B.bones[bone].pivot)
    made = []
    with B.at(bone):
        at = lambda s, u=0.0: G + (0.0, u, -s)        # s forward along the sword, u towards the back of the blade
        s0 = 1.0                                       # the guard sits just ahead of the index finger
        made.append(B.box(bone, at(s0 - hilt / 2), (0.56, 0.86, hilt), mat='tsuka', name='hilt'))
        made.append(B.box(bone, at(s0 - hilt - 0.1), (0.66, 0.96, 0.3), mat='gold', name='pommel'))
        made.append(B.box(bone, at(s0 - 0.1), (0.66, 0.96, 0.24), mat='gold', name='hilt_collar'))
        made += B.prism(bone, at(s0 + 0.1), 1.02, 1.02, 0.16, 'iron', rot=(90, 0, 0), name='guard')
        made.append(B.box(bone, at(s0 + 0.42), (0.26, 0.76, 0.5), mat='gold', name='blade_collar'))
        # blade: straight pieces that each turn a little upwards, which gives the curve of a katana
        p = at(s0 + 0.18)
        L = (blade - 1.5) / segs
        for i in range(segs):
            a = math.radians(1.3 * i)
            d = np.array([0.0, math.sin(a), -math.cos(a)])
            h = 0.8 - 0.2 * (i + 0.5) / segs
            c = p + d * L / 2
            made.append(B.box(bone, c, (0.16 - 0.04 * i / segs, h, L + 0.02), (1.3 * i, 0, 0), mat='steel', blade=(i, segs), name='blade'))
            p = p + d * L
        a = math.radians(1.3 * (segs - 1))
        d = np.array([0.0, math.sin(a), -math.cos(a)])
        up = np.array([0.0, math.cos(a), math.sin(a)])
        for k, (h, ln) in enumerate(((0.5, 0.55), (0.36, 0.5), (0.2, 0.45))):       # the point: the edge sweeps up to the back
            c = p + d * ln / 2 + up * (0.6 - h) / 2
            made.append(B.box(bone, c, (0.12, h, ln + 0.02), (1.3 * (segs - 1), 0, 0), mat='steel', blade=(segs, segs), tipk=k, name='blade_tip'))
            p = p + d * ln
    return made


def scabbard(B, at, mouth, length, front, side):
    """Lacquered scabbard through the sash: `front` of its length lies ahead of the hip."""
    b = 'scabbards'
    d = norm(mouth)                                    # from the tip of the scabbard towards its mouth
    a, e = np.array(at) + d * front, np.array(at) - d * (length - front)
    sx = norm(np.cross(d, (0, 1, 0)))
    kw = dict(side=sx, name='scabbard')
    B.bar(b, a, e, 0.5, 0.86, 'lacquer', **kw)
    B.bar(b, a + d * 0.12, a - d * 0.34, 0.6, 0.96, 'gold', **kw)                     # mouth
    B.bar(b, e + d * 0.9, e - d * 0.1, 0.6, 0.96, 'gold', **kw)                       # end cap
    k = a - d * 2.3                                    # the knob the cord is tied to, and the cord
    B.bar(b, k + d * 0.3, k - d * 0.3, 0.62, 0.98, 'gold', **kw)
    B.bar(b, k + d * 0.02, k - d * 0.5, 0.74, 1.08, 'sageo', **kw)
    out = np.array([side, 0.0, 0.0])
    p0 = k - d * 0.25 + out * 0.33 - np.array([0, 0.35, 0])
    B.ribbon(b, [p0, p0 + (0.05 * side, -1.3, 0.25), p0 + (0.1 * side, -2.7, 0.2)], 0.3, 0.1, out, 'sageo', seg=1.4, tip=True,
             hide_root=False, name='scabbard_cord')


def build(B):
    sword(B, 'katana_r', 22.0, 5.6, 6)
    sword(B, 'kodachi_l', 15.0, 4.5, 4)
    x, y, z = SAYA_AT
    scabbard(B, (x, y, z), (0.16, 0.6, -1.0), 22.7, 4.0, -1)
    scabbard(B, (x - 0.45, y + 0.55, z + 0.25), (0.2, 0.5, -1.0), 15.7, 3.4, -1)
