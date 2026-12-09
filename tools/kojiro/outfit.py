"""Kimono collar, the sash, and the hakama: its straps and back board, the yoke and the two wide pleated legs."""
import numpy as np
from kit import support, catmull
from body import K8, tor
from rig import CZ, KNEE

# centre lines of the two collar bands on the chest (x, y); the left one lies on top
COLLAR_L = [(-1.5, 41.3), (-1.65, 40.0), (-0.95, 37.4), (0.5, 33.9), (1.9, 30.2)]
COLLAR_R = [(1.5, 41.3), (1.65, 40.0), (0.95, 37.4), (-0.2, 35.3)]
HEM = 7.7
# hakama leg: height, centre x, half width, front z, back z
TUBE = np.array([(26.6, 2.42, 2.28, -2.75, 3.1), (24.6, 2.6, 2.5, -3.0, 3.35), (20.2, 2.85, 2.75, -3.15, 3.5),
                 (KNEE, 3.0, 2.9, -3.25, 3.6), (11.6, 3.15, 3.05, -3.35, 3.75), (HEM, 3.3, 3.2, -3.45, 3.9)])


def collar_x(line, y):
    pts = np.array(line)
    return float(np.interp(-y, -pts[:, 1], pts[:, 0]))


def band_path(line, lift):
    """Collar centre line laid on the front of the kimono."""
    out = []
    for x, y in catmull([(px, py, 0) for px, py in line], 6)[:, :2]:
        out.append((x, y, tor(y)[1] - lift))
    return out


def collar(B):
    out = lambda t, mid: (0.0, 0.35 if mid[1] > 40.2 else 0.08, -1.0)
    B.ribbon('collar', band_path(COLLAR_R, 0.1), 1.0, 0.2, out, 'collar', seg=1.5, name='collar')
    B.ribbon('collar', band_path(COLLAR_L, 0.22), 1.0, 0.2, out, 'collar', seg=1.5, name='collar')
    # the pale under-kimono showing along the inside of the neckline
    for line, s, lift in ((COLLAR_R, 1, 0.04), (COLLAR_L, -1, 0.14)):
        pts = [(x - s * 0.42, y, z) for x, y, z in band_path(line[:4], lift) if y > 35.9]
        B.ribbon('collar', pts, 0.62, 0.14, out, 'juban', seg=1.5, name='under_collar')
    # standing collar round the back of the neck
    back = [0, 90, 135, 180, 225, 270]
    rs = [(42.05, support(K8, 1.52, 1.5, 1.72), (0.0, 0.45)), (41.2, support(K8, 1.72, 1.7, 1.95), (0.0, 0.5))]
    B.loft('collar', K8, rs, 'collar', t=0.24, inner=True, skip=lambda i, k: K8[k] in (0, 45, 315), name='collar')
    rs = [(42.2, support(K8, 1.34, 1.3, 1.52), (0.0, 0.45)), (41.2, support(K8, 1.5, 1.5, 1.72), (0.0, 0.5))]
    B.loft('collar', K8, rs, 'juban', t=0.2, inner=True, skip=lambda i, k: K8[k] in (0, 45, 315), name='under_collar')


def waist(B):
    w = 'hakama_waist'
    band = [(30.35, support(K8, 3.78, CZ + 2.32, 2.68 - CZ, 2.5), (0.0, CZ)), (28.3, support(K8, 3.98, CZ + 2.52, 2.88 - CZ, 2.5), (0.0, CZ))]
    B.loft(w, K8, band, 'sash', t=0.5, name='sash')
    B.cap(w, K8, band[0], 'sash', up=True, name='sash')
    yoke = [band[1], (26.6, support(K8, 4.8, CZ + 3.0, 3.35 - CZ, 2.5), (0.0, CZ)), (24.5, support(K8, 5.25, CZ + 3.2, 3.55 - CZ, 2.5), (0.0, CZ))]
    staves = B.loft(w, K8, yoke, 'hakama', t=0.35, inner=lambda i, k: i == 1, reg='yoke', name='hakama')
    pleats(B, [cu for cu in staves if cu.mp['facet'] == 0], (-2.1, -0.75, 0.75, 2.1), 1.0)
    # koshi-ita, the stiff board at the small of the back
    B.box(w, (0, 30.35, 3.02), (3.9, 1.5, 0.34), (-7, 0, 0), 'sash', board=1, name='koshi_ita')
    B.box(w, (0, 31.6, 2.9), (3.2, 1.2, 0.3), (-9, 0, 0), 'sash', board=1, name='koshi_ita')
    # the hakama's straps over the sash, knotted at the front with two short ends
    rib = [(29.72, support(K8, 3.93, CZ + 2.46, 2.82 - CZ, 2.5), (0.0, CZ)), (28.9, support(K8, 4.01, CZ + 2.54, 2.9 - CZ, 2.5), (0.0, CZ))]
    B.loft(w, K8, rib, 'ties', t=0.2, name='ties')
    k = 'tie_knot'
    B.box(k, (0, 29.3, -2.86), (0.86, 0.98, 0.46), mat='ties', name='tie_knot')
    B.box(k, (-0.92, 29.46, -2.8), (1.2, 0.6, 0.3), (0, -7, -14), 'ties', name='tie_knot')              # the two loops
    B.box(k, (0.92, 29.46, -2.8), (1.2, 0.6, 0.3), (0, 7, 14), 'ties', name='tie_knot')
    for bone, x0, x1, y1 in (('tie_end_a', -0.2, -0.55, 26.5), ('tie_end_b', 0.22, 0.7, 26.0)):
        pts = [(x0, 28.95, -3.0), ((x0 + x1) / 2, 27.7, -3.2), (x1, y1, -3.32)]
        B.ribbon(bone, pts, 0.6, 0.12, (0, 0.1, -1), 'ties', seg=1.5, tip=True, name='tie_end')


def pleats(B, staves, offsets, width, proud=0.1):
    """Raised pleat strips lying on the outer face of the given staves."""
    made = []
    for cu in staves:
        cu.mp['under'] = 1                                  # the cloth between the pleats lies in their shadow
        Rf, tf = np.linalg.inv(B.xf[:3, :3]), B.xf[:3, 3]
        for j, off in enumerate(offsets):
            if abs(off) + width / 2 > cu.h[0] + 0.05:
                continue
            O = cu.O - cu.R[:, 2] * (cu.h[2] + proud / 2) + cu.R[:, 0] * off
            made.append(B._add(cu.bone, Rf @ (O - tf), Rf @ cu.R, (width / 2, cu.h[1], proud / 2), 'hakama', hide=('south',),
                               reg='pleat', pleat=j, name='pleat'))
    return made


def tube_ring(y, s=1.0):
    cx, rx, zf, zb = [float(np.interp(-y, -TUBE[:, 0], TUBE[:, k])) for k in (1, 2, 3, 4)]
    cz = (zf + zb) / 2
    return (y, support(K8, rx, cz - zf, zb - cz, 2.6), (s * cx, cz))


def legs(B):
    """Right hakama leg: the thigh part swings with the hip, the lower part with the knee."""
    made = []
    upper = [tube_ring(y) for y in (26.6, 24.6, 20.2, KNEE - 0.25)]
    lower = [tube_ring(y) for y in (KNEE + 0.25, 11.6, HEM)]
    up = B.loft('hakama_r', K8, upper, 'hakama', t=0.35, reg='leg', name='hakama')
    lo = B.loft('hakama_r_lo', K8, lower, 'hakama', t=0.3, inner=lambda i, k: i == 1, reg='leg', name='hakama')
    made += up + lo
    made += B.cap('hakama_r', K8, upper[0], 'hakama', up=True, reg='leg', name='hakama')
    # lids where the two halves meet, so a bent knee never opens a hole; they stay just inside the cloth
    for bone, (y, h, c), top in (('hakama_r', upper[-1], False), ('hakama_r_lo', lower[0], True)):
        made += B.cap(bone, K8, (y, h - 0.16, c), 'hakama', up=top, reg='leg', ao=0.3, name='hakama')
    y, h, c = tube_ring(9.6)
    made += B.cap('hakama_r_lo', K8, (y, h - 0.28, c), 'dark', up=False, name='hakama_lining')
    front = [cu for cu in up + lo if cu.mp['facet'] == 0]
    made += pleats(B, front, (-0.72, 0.5), 0.95)
    diag = [cu for cu in up + lo if cu.mp['facet'] == 1]
    made += pleats(B, diag, (0.0,), 0.9, proud=0.08)
    return made


def build(B):
    collar(B)
    waist(B)
    B.mirror(legs(B))
