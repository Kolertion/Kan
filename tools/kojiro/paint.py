"""Procedural paint for Kojiro.

Materials receive a sampling context (kit.make_ctx); `pa` holds rest-pose model coordinates of the
samples, so features are placed by position and run across neighbouring cubes without seams. The
face is different: its features are small hand-placed sprites on a 16-texel grid.
"""
import math
import numpy as np
from kit import smoothstep
from head import FACE_D
from outfit import COLLAR_L, COLLAR_R, HEM
from rig import CZ


def C(*c):
    return np.array(c, np.float32)


SKIN, SKIN_SH, SKIN_DEEP, SKIN_HL = C(222, 178, 146), C(182, 130, 106), C(130, 84, 72), C(240, 206, 174)
HAIR, HAIR_HL, HAIR_DEEP, HAIR_GREY = C(50, 42, 44), C(104, 90, 88), C(22, 18, 22), C(164, 160, 160)
IND, IND_SH, IND_DEEP, IND_HL = C(52, 72, 124), C(36, 50, 94), C(20, 28, 60), C(82, 108, 164)      # indigo kimono
IKAT, IKAT_SOFT = C(216, 222, 234), C(120, 142, 190)
HAK, HAK_SH, HAK_DEEP, HAK_HL = C(112, 114, 126), C(80, 82, 96), C(44, 46, 58), C(152, 154, 166)   # grey striped hakama
STRIPE_DK, STRIPE_LT = C(58, 60, 76), C(176, 178, 188)
KAKI, KAKI_SH, KAKI_HL = C(204, 100, 44), C(142, 60, 30), C(240, 150, 84)                          # persimmon sash and cords
CREAM, CREAM_SH = C(238, 232, 218), C(188, 180, 168)
WRAP, WRAP_HL = C(34, 40, 62), C(66, 76, 108)
STRAW, STRAW_SH = C(200, 166, 102), C(146, 112, 62)
STEEL, STEEL_DK, STEEL_HL = C(196, 206, 220), C(120, 130, 150), C(246, 249, 252)
GOLD, GOLD_DK, GOLD_HL = C(214, 170, 76), C(142, 100, 36), C(252, 230, 150)
IRON, IRON_HL = C(46, 44, 52), C(96, 94, 106)
LACQ, LACQ_HL = C(24, 22, 28), C(92, 96, 118)


# ---------------------------------------------------------------- helpers
def mix(rgb, col, a):
    a = np.asarray(a, np.float32)
    if a.ndim == rgb.ndim - 1:
        a = a[..., None]
    return rgb * (1 - a) + np.asarray(col, np.float32) * a


def fill(c, col):
    return np.broadcast_to(np.asarray(col, np.float32), c.pa.shape).copy()


def hashf(ix, iy, seed=0):
    """Pseudo-random numbers in [0, 1) for integer lattice points."""
    n = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (seed * 83492791 + 2654435761)
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65536.0


def n2(a, b, seed=0):
    """Smooth value noise in [0, 1]."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ia, ib = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64)
    fa, fb = a - ia, b - ib
    fa, fb = fa * fa * (3 - 2 * fa), fb * fb * (3 - 2 * fb)
    return (hashf(ia, ib, seed) * (1 - fa) * (1 - fb) + hashf(ia + 1, ib, seed) * fa * (1 - fb)
            + hashf(ia, ib + 1, seed) * (1 - fa) * fb + hashf(ia + 1, ib + 1, seed) * fa * fb)


def tri(v):
    """Triangle wave in [0, 1] with period 1."""
    return np.abs(((v % 1.0) + 1.0) % 1.0 - 0.5) * 2


def band(v, lo, hi, aa=0.02):
    return smoothstep(lo - aa, lo + aa, v) * (1 - smoothstep(hi - aa, hi + aa, v))


def gauss(x, y, cx, cy, rx, ry):
    return np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))


def seg_dist(x, y, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    t = np.clip(((x - a[0]) * vx + (y - a[1]) * vy) / (vx * vx + vy * vy + 1e-12), 0, 1)
    return np.hypot(x - (a[0] + t * vx), y - (a[1] + t * vy))


def line_x(line, y):
    pts = np.array(line)
    return np.interp(-y, -pts[:, 1], pts[:, 0])


def shade_normal(c, rgb, dark, light, k=0.2):
    """A touch of top light so flat staves read as round forms."""
    ny = float(c.n[1])
    return mix(mix(rgb, dark, k * max(0.0, -ny)), light, 0.6 * k * max(0.0, ny))


# ---------------------------------------------------------------- face sprites
FX0, FY1, FW, FH = -1.75, 47.9375, 56, 88
EYE = ["...ssssssssss...",
       "..LLLLLLLLLLLL..",
       ".LwwwIHPPIwwwLL.",
       ".kWWWIPPPIWWWWL.",
       "..kWWIiiiIWWWk..",
       "...kkkkkkkkkk...",
       "................",
       "....bbbbbbbb...."]
BROW = ["...........BBBBB..",
        ".....BBBBBBGBBBBB.",
        ".BBBGBBBBBBBBb....",
        "..bBBBBBb........."]
PAL = {'L': (40, 28, 32, 1.0), 'W': (236, 228, 218, 1.0), 'w': (196, 184, 180, 1.0), 'I': (96, 62, 40, 1.0), 'i': (146, 98, 58, 1.0),
       'P': (30, 20, 18, 1.0), 'H': (255, 250, 240, 1.0), 's': (150, 100, 86, 0.55), 'k': (150, 98, 84, 0.8), 'b': (160, 110, 94, 0.4),
       'B': (46, 38, 40, 1.0), 'G': (122, 114, 114, 1.0)}
WHISKER = C(58, 50, 52)


def hair_line(x):
    ax = np.abs(x)
    return 47.22 + 0.2 * np.clip(ax / 0.4, 0, 1) - 0.55 * smoothstep(1.0, 1.75, ax)


def _face_canvas():
    rgb = np.zeros((FH, FW, 3), np.float32)
    al = np.zeros((FH, FW), np.float32)

    def put(col, row, color, a=1.0):
        """Composite one texel over what is already on the canvas."""
        if 0 <= col < FW and 0 <= row < FH:
            a0 = al[row, col]
            out = a + a0 * (1 - a)
            rgb[row, col] = (np.asarray(color[:3], np.float32) * a + rgb[row, col] * a0 * (1 - a)) / max(out, 1e-6)
            al[row, col] = out

    xcol = lambda x: int(math.floor((x - FX0) * FACE_D))
    yrow = lambda y: int(math.floor((FY1 - y) * FACE_D + 1e-6))

    def stamp(rows, x_inner, row0, side):
        for r, line in enumerate(rows):
            for i, ch in enumerate(line):
                if ch != '.':
                    p = PAL[ch]
                    put(xcol(side * (x_inner + (i + 0.5) / FACE_D)), row0 + r, p, p[3])

    def sym(ax0, ax1, row, color, a=1.0, sides=(1, -1)):
        """Horizontal run between two distances from the centre line, on one or both sides."""
        for s in sides:
            for i in range(int(round(ax0 * FACE_D)), int(round(ax1 * FACE_D))):
                put(xcol(s * (i + 0.5) / FACE_D), row, color, a)

    # hair line with a widow's peak; the swept-back hair starts from it
    for col in range(FW):
        x = FX0 + (col + 0.5) / FACE_D
        for row in range(yrow(float(hair_line(x))) + 1):
            tone = 0.82 + 0.3 * hashf(col, row // 3, 5)
            put(col, row, HAIR * tone, 1.0)
        put(col, yrow(float(hair_line(x))) + 1, SKIN_SH, 0.5)
    wr = (158, 112, 94)
    for row, a0, a1 in ((16, 0.2, 1.15), (20, 0.12, 1.3), (23, 0.3, 0.95)):       # forehead lines
        sym(a0, a1, row, wr, 0.5)
    for s in (1, -1):
        stamp(BROW, 0.25, 26, s)
        stamp(EYE, 0.4375, 33, s)
        for k, (dx, dy) in enumerate(((0, 0), (1, 1), (2, 1), (1, -1), (2, -2))):   # crow's feet
            put(xcol(s * (1.5 + (dx + 0.5) / FACE_D)), 37 + dy, wr, 0.55)
        for i in range(11):                                                          # line from the nose to the mouth corner
            put(xcol(s * (0.47 + 0.045 * i)), 56 + i, wr, 0.6)
    sym(0.06, 0.34, 57, (132, 84, 72), 0.85)                                         # shadow under the nose
    mo = tuple(WHISKER)
    sym(0.0, 0.5, 60, mo, 1.0)                                                       # moustache
    sym(0.12, 0.82, 61, mo, 1.0)
    sym(0.5, 0.95, 62, mo, 0.95)
    sym(0.82, 1.0, 63, mo, 0.8)
    sym(0.0, 0.56, 65, (104, 50, 48), 1.0)                                           # mouth
    sym(0.5, 0.69, 64, (104, 50, 48), 0.9, sides=(1,))                               # a slight smirk
    sym(0.56, 0.66, 65, (150, 98, 84), 0.7, sides=(-1,))
    sym(0.0, 0.4, 66, (196, 132, 112), 0.8)                                          # lower lip
    sym(0.0, 0.3, 68, (158, 108, 92), 0.6)
    for row in range(69, FH):                                                        # goatee
        t = (row - 69) / (FH - 69)
        hw = 0.16 + 0.34 * min(1.0, t * 4) - 0.32 * max(0.0, t - 0.5) * 2
        for i in range(int(round(hw * FACE_D))):
            tone = 0.85 + 0.35 * hashf(i, row // 2, 9)
            for s in (1, -1):
                put(xcol(s * (i + 0.5) / FACE_D), row, WHISKER * tone, 1.0)
    return rgb, al


_CANVAS = None


def face_overlay(x, y):
    global _CANVAS
    if _CANVAS is None:
        _CANVAS = _face_canvas()
    rgb, al = _CANVAS
    col = np.floor((x - FX0) * FACE_D).astype(int)
    row = np.floor((FY1 - y) * FACE_D + 1e-6).astype(int)
    ok = (col >= 0) & (col < FW) & (row >= 0) & (row < FH)
    col, row = np.clip(col, 0, FW - 1), np.clip(row, 0, FH - 1)
    return rgb[row, col], al[row, col] * ok


# ---------------------------------------------------------------- skin
def face_shading(rgb, x, y, z):
    """Soft modelling of an older, lean face: hollow cheeks, deep-set eyes, stubble along the jaw."""
    ax = np.abs(x)
    rgb = mix(rgb, SKIN_SH, 0.3 * gauss(ax, y, 1.45, 44.2, 0.42, 0.62))                 # hollow of the cheek
    rgb = mix(rgb, SKIN_HL, 0.22 * gauss(ax, y, 1.2, 45.0, 0.42, 0.2))                  # cheekbone
    rgb = mix(rgb, SKIN_SH, 0.34 * band(y, 45.5, 46.02, 0.06) * (ax < 1.6))             # under the brow
    rgb = mix(rgb, SKIN_SH, 0.26 * gauss(ax, y, 0.3, 45.1, 0.1, 0.6))                   # beside the nose
    rgb = mix(rgb, SKIN_HL, 0.14 * gauss(ax, y, 0.0, 46.9, 0.9, 0.3))                   # forehead
    stub = smoothstep(44.5, 43.6, y) * smoothstep(0.55, 1.1, ax + (44.2 - y) * 0.3)
    return mix(rgb, C(150, 128, 122), 0.3 * stub)


def chest_paint(c, x, y):
    """Bare chest inside the neckline: collar bones, breastbone and an old scar."""
    rgb = fill(c, SKIN) * (1 + 0.03 * (n2(x * 2, y * 2, 3) - 0.5))[..., None]
    ax = np.abs(x)
    cb = seg_dist(ax, y, (0.25, 40.55), (1.8, 40.95))
    rgb = mix(rgb, SKIN_HL, 0.4 * (1 - smoothstep(0.05, 0.14, cb)))
    rgb = mix(rgb, SKIN_SH, 0.4 * (1 - smoothstep(0.05, 0.16, seg_dist(ax, y, (0.25, 40.36), (1.8, 40.76)))))
    rgb = mix(rgb, SKIN_SH, 0.38 * gauss(x, y, 0, 40.45, 0.2, 0.16))                    # hollow of the throat
    rgb = mix(rgb, SKIN_SH, 0.3 * np.exp(-(x / 0.09) ** 2) * band(y, 36.0, 40.0, 0.3))  # breastbone
    rgb = mix(rgb, SKIN_SH, 0.2 * gauss(ax, y, 1.0, 37.6, 0.6, 0.14))                   # under the chest muscle
    sc = seg_dist(x, y, (-0.75, 39.5), (0.5, 37.7))
    rgb = mix(rgb, C(196, 128, 118), 0.75 * (1 - smoothstep(0.035, 0.085, sc)))
    return mix(rgb, SKIN_SH, 0.3 * smoothstep(37.2, 35.6, y))


def skin(c):
    mp = c.mp
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    reg = mp.get('reg')
    rgb = fill(c, SKIN) * (1 + 0.035 * (n2(x * 1.6 + z, y * 1.6, 3) - 0.5))[..., None]
    rgb = shade_normal(c, rgb, SKIN_SH, SKIN_HL, 0.24)
    if reg in ('face', 'cheek', 'nose', 'underjaw', 'jaw'):
        rgb = face_shading(rgb, x, y, z)
        if reg == 'face' and c.n[2] < -0.9:
            ov, a = face_overlay(x, y)
            rgb = mix(rgb, ov, a)
        if reg == 'nose':
            rgb = mix(rgb, SKIN_HL, 0.2 * (c.n[2] < -0.5))
            rgb = mix(rgb, SKIN_SH, 0.3 * (abs(c.n[0]) > 0.5))
        if reg == 'underjaw':
            rgb = mix(rgb, SKIN_SH, 0.35)
        if reg == 'jaw':
            rgb = mix(rgb, SKIN_SH, 0.12 + 0.2 * smoothstep(44.6, 43.4, y))
        if reg == 'cheek':
            rgb = mix(rgb, SKIN_SH, 0.16)
            rgb = mix(rgb, HAIR, smoothstep(-0.03, 0.03, y - (46.95 - 0.5 * smoothstep(-2.0, -1.0, z))))     # hair at the temple
    elif reg == 'head':          # the skull only shows around the ears; everywhere else it is under hair
        rgb = mix(rgb, HAIR * 0.8, 1.0 * ((y > 46.05) | (z > 1.2)))
    elif reg == 'ear':
        rgb = mix(rgb, SKIN_SH, 0.5 * gauss(y, z, 45.35, 0.5, 0.36, 0.2) * (abs(c.n[0]) > 0.5))
    elif reg == 'neck':
        rgb = mix(rgb, SKIN_SH, 0.42 * smoothstep(41.9, 42.5, y) * smoothstep(0.6, -0.4, z))
        rgb = mix(rgb, SKIN_SH, 0.18)
    elif reg == 'arm':
        rgb = mix(rgb, SKIN_SH, 0.22 * smoothstep(27.5, 29.0, y))
    elif reg == 'hand':
        rgb = mix(rgb, SKIN_SH, 0.16 * n2(x * 5, y * 5 + z * 5, 8))
        ax = {'east': 0, 'west': 0, 'up': 1, 'down': 1, 'north': 2, 'south': 2}[c.face]
        o = [k for k in range(3) if k != ax]
        q = np.abs(c.L) / np.maximum(c.size / 2, 1e-6)
        rgb = mix(rgb, SKIN_SH, 0.28 * smoothstep(0.55, 1.0, np.maximum(q[..., o[0]], q[..., o[1]])))        # seams between fingers
    elif reg == 'toe':
        q = np.abs(c.L[..., 0]) / max(c.size[0] / 2, 1e-6)
        rgb = mix(rgb, SKIN_SH, 0.3 * smoothstep(0.6, 1.0, q))
        if c.size[0] > 1.0:
            rgb = mix(rgb, SKIN_SH, 0.5 * (tri(c.L[..., 0] / 0.34 + 0.5) < 0.2) * (c.n[1] > 0.5))             # the four small toes
    return rgb * mp.get('tone', 1.0)


def nail(c):
    return fill(c, C(236, 208, 196))


def beard(c):
    x, y = c.pa[..., 0], c.pa[..., 1]
    st = n2(x * 14, y * 2.2, 9)
    rgb = mix(fill(c, WHISKER), HAIR_GREY, 0.4 * smoothstep(0.62, 0.92, st))
    return mix(rgb, HAIR_DEEP, 0.4 * smoothstep(0.35, 0.1, st))


# ---------------------------------------------------------------- hair
def hair(c):
    mp = c.mp
    seed = mp.get('seed', 0)
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    if mp.get('reg') == 'cap':                 # hair lying on the skull runs towards the tie at the back
        ang = np.arctan2(x, 3.6 - z + 1e-6 + np.abs(48.3 - y) * 1.2)
        st = n2(ang * 16 + 50, (y + z) * 0.25, 11)
        st2 = n2(ang * 42, (y + z) * 0.4, 13)
        rgb = mix(fill(c, HAIR), HAIR_HL, 0.4 * smoothstep(0.5, 0.9, st))
        rgb = mix(rgb, HAIR_DEEP, 0.45 * smoothstep(0.4, 0.12, st2))
        rgb = mix(rgb, HAIR_GREY, 0.5 * smoothstep(0.8, 0.95, st2) * smoothstep(2.6, 1.6, z))
        return rgb * 0.9
    u = c.L[..., 0] + seed * 3.7
    v = c.L[..., 1]
    s = mp.get('sa', 0.0) + (0.5 - v / max(c.size[1], 1e-6)) * (mp.get('sb', 1.0) - mp.get('sa', 0.0))
    f = s / max(mp.get('sl', 1.0), 1e-6)
    st = n2(u * 6.0, s * 0.12 + seed, 21)
    st2 = n2(u * 15.0, s * 0.2, 23)
    rgb = mix(fill(c, HAIR), HAIR_HL, 0.42 * smoothstep(0.45, 0.9, st))
    rgb = mix(rgb, HAIR_DEEP, 0.5 * smoothstep(0.38, 0.12, st2))
    rgb = mix(rgb, HAIR_GREY, 0.42 * smoothstep(0.88, 0.98, st2) * mp.get('grey', 1.0))  # a few grey strands
    rgb = mix(rgb, HAIR_HL, 0.3 * np.exp(-((f - mp.get('shine', 0.22)) / 0.09) ** 2) * (0.4 + 0.6 * st))
    q = np.abs(c.L[..., 0]) / max(c.size[0] / 2, 1e-6)
    rgb = mix(rgb, HAIR_DEEP, 0.4 * smoothstep(0.6, 1.0, q))                            # each lock is rounder at its edges
    rgb = mix(rgb, HAIR_DEEP, 0.25 * smoothstep(0.75, 1.0, f))
    if c.face in ('south', 'east', 'west', 'up', 'down'):
        rgb = mix(rgb, HAIR_DEEP, 0.4)
    return rgb * mp.get('tone', 1.0)


def tie(c):
    rgb = mix(fill(c, KAKI), KAKI_SH, 0.5 * (tri(c.L[..., 1] / 0.2) < 0.25))
    return shade_normal(c, rgb, KAKI_SH, KAKI_HL, 0.4)


# ---------------------------------------------------------------- cloth
def ikat(u, v, cell=1.5):
    """Small blurred crosses in staggered rows, the splash pattern of resist-dyed indigo cloth.
    Returns the coverage of the pale thread and of the soft halo round it."""
    row = np.floor(v / cell)
    fu = ((u / cell + 0.5 * (row % 2)) % 1.0) - 0.5
    fv = (v / cell) % 1.0 - 0.5
    au, av = np.abs(fu) * cell, np.abs(fv) * cell
    arm, thin = 0.22, 0.06

    def cross(grow):
        a = (1 - smoothstep(arm + grow - 0.04, arm + grow + 0.04, au)) * (1 - smoothstep(thin + grow - 0.025, thin + grow + 0.025, av))
        b = (1 - smoothstep(arm + grow - 0.04, arm + grow + 0.04, av)) * (1 - smoothstep(thin + grow - 0.025, thin + grow + 0.025, au))
        return np.maximum(a, b)

    return cross(0.0), cross(0.07)


def indigo_cloth(c, u, v, seed=0, fold=1.0):
    """Indigo cloth with the splash pattern; u runs around the garment, v is the height."""
    f = n2(u * 0.55 + seed, v * 0.16, 31)
    rgb = mix(fill(c, IND), IND_SH, 0.55 * fold * smoothstep(0.45, 0.85, f))
    rgb = mix(rgb, IND_HL, 0.3 * smoothstep(0.35, 0.1, f))
    rgb = rgb * (0.95 + 0.1 * n2(u * 9, v * 9, 33))[..., None]                          # weave
    mark, halo = ikat(u, v)
    tone = 1 - 0.3 * fold * smoothstep(0.45, 0.85, f)
    rgb = mix(rgb, IKAT_SOFT, 0.45 * halo)
    return mix(rgb, IKAT * tone[..., None], 0.9 * mark)


def kimono(c):
    mp = c.mp
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    reg = mp.get('reg')
    if reg == 'sleeve':
        s = mp.get('side', 1)
        axx = 5.75 + (39.5 - y) * 0.132                     # the arm's axis, to wrap the pattern round the sleeve
        th = np.arctan2((x * s - axx), -(z - 0.2))
        rgb = indigo_cloth(c, th * 1.9 + 11 * s + mp.get('fold', 0) * 1.7, y, 4 if s > 0 else 9)
        if mp.get('hem'):                                   # turned-in edge at the mouth of the sleeve
            rgb = mix(rgb, IND_DEEP, 0.55 * smoothstep(-c.size[1] / 2 + 0.4, -c.size[1] / 2 + 0.25, c.L[..., 1]))
        if c.face == 'south':
            rgb = mix(fill(c, IND_DEEP), IND_SH, 0.3)
    else:
        th = np.arctan2(x, -(z - CZ))
        if abs(c.n[1]) > 0.7:                               # shoulders seen from above: lay the pattern flat
            rgb = indigo_cloth(c, x, z + 40.0, 0)
        else:
            rgb = indigo_cloth(c, th * 4.3, y, 0)
        if reg == 'torso' and c.n[2] < -0.5:
            xl, xr = line_x(COLLAR_L, y), line_x(COLLAR_R, y)
            inside = (x > xl) & (x < xr) & (y > 35.42)
            rgb = np.where(inside[..., None], chest_paint(c, x, y), rgb)
        if reg == 'torso' and c.n[2] > 0.5:
            rgb = mix(rgb, IND_DEEP, 0.5 * (1 - smoothstep(0.03, 0.09, np.abs(x))))                # centre seam of the back
    rgb = shade_normal(c, rgb, IND_DEEP, IND_HL, 0.25)
    return rgb * mp.get('tone', 1.0)


def collar(c):
    rgb = fill(c, C(38, 52, 98))
    q = c.L[..., 0] / max(c.size[0] / 2, 1e-6)
    rgb = mix(rgb, IND_DEEP, 0.45 * smoothstep(0.5, 1.0, np.abs(q)))
    rgb = mix(rgb, C(70, 92, 148), 0.35 * np.exp(-(q / 0.3) ** 2))
    return shade_normal(c, rgb, IND_DEEP, IND_HL, 0.2)


def juban(c):
    rgb = fill(c, CREAM)
    q = np.abs(c.L[..., 0]) / max(c.size[0] / 2, 1e-6)
    return mix(rgb, CREAM_SH, 0.5 * smoothstep(0.5, 1.0, q))


def stripes(u):
    """Fine vertical stripes of a formal hakama: coverage of the dark and of the pale thread."""
    s = (u / 0.62) % 1.0
    return band(s, 0.06, 0.3, 0.03), band(s, 0.56, 0.68, 0.03)


def hakama(c):
    mp = c.mp
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    reg = mp.get('reg')
    u = c.L[..., 0]
    q = u / max(c.size[0] / 2, 1e-6)
    f = n2(x * 0.5 + z * 0.5, y * 0.1, 41)
    rgb = mix(fill(c, HAK), HAK_SH, 0.45 * smoothstep(0.4, 0.85, f))
    rgb = mix(rgb, HAK_HL, 0.22 * smoothstep(0.4, 0.1, f))
    rgb = rgb * (0.95 + 0.1 * n2(x * 9 + z * 9, y * 9, 43))[..., None]             # weave
    dk, lt = stripes(u + mp.get('facet', 0) * 0.17 + mp.get('pleat', 0) * 0.31)
    rgb = mix(mix(rgb, STRIPE_DK, 0.62 * dk), STRIPE_LT, 0.4 * lt)
    if reg == 'pleat':
        rgb = mix(rgb, HAK_HL, 0.2 * smoothstep(0.2, -0.9, q))
        rgb = mix(rgb, HAK_DEEP, 0.6 * smoothstep(0.7, 1.0, q))                     # the fold of each pleat
    else:
        rgb = mix(rgb, HAK_DEEP, 0.32 * smoothstep(0.75, 1.0, np.abs(q)))
        if mp.get('under') and c.face == 'north':
            rgb = mix(rgb, HAK_DEEP, 0.5)
    rgb = mix(rgb, HAK_DEEP, 0.3 * smoothstep(HEM + 0.5, HEM, y))
    rgb = mix(rgb, C(132, 116, 100), 0.16 * smoothstep(HEM + 3.0, HEM, y) * n2(x * 3, y * 3 + z * 3, 47))     # dust at the hem
    if c.face == 'south':
        rgb = mix(fill(c, HAK_DEEP), HAK_SH, 0.35)
    return shade_normal(c, rgb, HAK_DEEP, HAK_HL, 0.25) * mp.get('tone', 1.0)


def sash(c):
    """Persimmon sash wound round the waist; the board at the back wears the hakama's cloth."""
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    if c.mp.get('board'):
        rgb = fill(c, HAK_SH) * (0.94 + 0.12 * n2(x * 7 + z * 7, y * 7, 51))[..., None]
        q = np.maximum(np.abs(c.L[..., 0]) / max(c.size[0] / 2, 1e-6), np.abs(c.L[..., 1]) / max(c.size[1] / 2, 1e-6))
        rgb = mix(rgb, HAK_DEEP, 0.5 * band(q, 0.72, 0.84, 0.03))
        return shade_normal(c, rgb, HAK_DEEP, HAK_HL, 0.3)
    rgb = fill(c, KAKI) * (0.92 + 0.16 * n2(x * 7 + z * 7, y * 7, 51))[..., None]
    rgb = mix(rgb, KAKI_SH, 0.5 * (tri(y / 0.68) < 0.14))                           # the turns of the sash
    rgb = mix(rgb, KAKI_HL, 0.25 * (tri(y / 0.68 + 0.5) < 0.2))
    return shade_normal(c, rgb, KAKI_SH, KAKI_HL, 0.3)


def ties(c):
    """The hakama's own straps, knotted at the front."""
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    q = np.abs(c.L[..., 0]) / max(c.size[0] / 2, 1e-6)
    rgb = mix(fill(c, HAK_HL), HAK, 0.4 * n2(x * 1.5 + z * 1.5, y * 1.5, 61))
    dk, lt = stripes(c.L[..., 0] + 0.2)
    rgb = mix(rgb, STRIPE_DK, 0.4 * dk)
    rgb = mix(rgb, C(198, 200, 208), 0.3 * smoothstep(0.5, 0.0, q))
    rgb = mix(rgb, HAK_DEEP, 0.45 * smoothstep(0.75, 1.0, q))
    return shade_normal(c, rgb, HAK_DEEP, STRIPE_LT, 0.3)


def dark(c):
    return fill(c, C(18, 20, 30))


def wrap(c):
    """Indigo gaiters bound round the shins."""
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    rgb = mix(fill(c, WRAP), WRAP_HL, 0.55 * (tri((y + np.arctan2(x, -z) * 0.25) / 0.72) < 0.16))            # the binding's turns
    rgb = rgb * (0.92 + 0.16 * n2(x * 6 + z * 6, y * 6, 71))[..., None]
    return shade_normal(c, rgb, C(14, 16, 28), WRAP_HL, 0.3)


def tabi(c):
    """Split-toed white socks."""
    x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
    rgb = fill(c, CREAM) * (0.95 + 0.08 * n2(x * 7 + z * 7, y * 7, 75))[..., None]
    rgb = mix(rgb, CREAM_SH, 0.5 * smoothstep(4.3, 3.6, y))                          # grime towards the sole
    return shade_normal(c, rgb, CREAM_SH, C(250, 247, 240), 0.35)


def straw(c):
    x, z = c.pa[..., 0], c.pa[..., 2]
    rgb = mix(fill(c, STRAW), STRAW_SH, 0.6 * (tri(z / 0.42) < 0.3))
    rgb = rgb * (0.9 + 0.2 * n2(x * 8, z * 8, 81))[..., None]
    return shade_normal(c, rgb, STRAW_SH, C(232, 204, 140), 0.4)


def cord(c):
    rgb = fill(c, C(222, 200, 150))
    a = c.L[..., int(np.argmax(c.size))]
    return mix(rgb, STRAW_SH, 0.5 * (tri(a / 0.3) < 0.3))


# ---------------------------------------------------------------- swords
def steel(c):
    """Blade: dark back, polished flat, a wavy temper line and a bright edge."""
    mp = c.mp
    u = c.L[..., 1] / max(c.size[1] / 2, 1e-6)          # -1 at the cutting edge, +1 at the back
    i, n = mp.get('blade', (0, 1))
    along = i + 0.5 - c.L[..., 2] / max(c.size[2], 1e-6)   # runs on from one piece of the blade to the next
    if c.face in ('east', 'west'):
        ham = -0.42 + 0.16 * np.sin(along * 7.0) + 0.08 * np.sin(along * 17.0 + 1.0)
        rgb = mix(fill(c, STEEL), STEEL_HL, smoothstep(ham + 0.08, ham - 0.08, u))      # hardened edge
        rgb = mix(rgb, C(160, 172, 190), 0.6 * band(u, ham, ham + 0.12, 0.04))
        rgb = mix(rgb, STEEL_DK, 0.75 * smoothstep(0.3, 0.42, u))                       # ridge and back
        rgb = mix(rgb, STEEL_HL, 0.7 * band(u, 0.2, 0.3, 0.03))
        return rgb
    if c.face == 'up':
        return fill(c, STEEL_DK)
    return fill(c, STEEL_HL)


def tsuka(c):
    """Hilt: pale ray skin under a dark crossed wrap, with a small gold ornament."""
    s = c.L[..., 2]
    u = c.L[..., 1] / max(c.size[1] / 2, 1e-6)
    if c.face in ('up', 'down'):
        u = c.L[..., 0] / max(c.size[0] / 2, 1e-6)
    k = tri(s / 0.84 + 0.5 * (u > 0))
    diamond = (np.abs(u) * 0.9 + k) < 0.62
    rgb = mix(fill(c, C(44, 38, 62)), C(72, 64, 98), 0.5 * tri(s / 0.42 + u * 0.5))
    rgb = mix(rgb, C(232, 224, 204), diamond)
    if c.face in ('east', 'west'):
        rgb = mix(rgb, GOLD, (np.abs(s - 0.2) < 0.34) & (np.abs(u) < 0.2))
    return rgb


def metal(base, dk, hl):
    def paint(c):
        x, y, z = c.pa[..., 0], c.pa[..., 1], c.pa[..., 2]
        rgb = fill(c, base) * (0.9 + 0.2 * n2(x * 6 + z * 6, y * 6 + z * 3, 91))[..., None]
        q = [np.abs(c.L[..., k]) / max(c.size[k] / 2, 1e-6) for k in range(3)]
        ax = {'east': 0, 'west': 0, 'up': 1, 'down': 1, 'north': 2, 'south': 2}[c.face]
        o = [k for k in range(3) if k != ax]
        rim = np.maximum(q[o[0]], q[o[1]])
        rgb = mix(rgb, hl, 0.6 * band(rim, 0.78, 1.01, 0.04))
        return shade_normal(c, rgb, dk, hl, 0.4)
    return paint


def lacquer(c):
    """Black lacquered scabbard with one long glint along its length."""
    q = c.L[..., 0] / max(c.size[0] / 2, 1e-6)
    if c.face in ('east', 'west'):
        q = c.L[..., 2] / max(c.size[2] / 2, 1e-6)
    rgb = mix(fill(c, LACQ), LACQ_HL, 0.75 * np.exp(-((q - 0.35) / 0.16) ** 2))
    return shade_normal(c, rgb, C(8, 8, 12), LACQ_HL, 0.35)


def sageo(c):
    """Braided persimmon cord."""
    a = c.L[..., int(np.argmax(c.size))]
    b = c.L[..., int(np.argsort(c.size)[1])]
    rgb = mix(fill(c, KAKI), KAKI_SH, 0.55 * (tri(a / 0.26 + b / 0.26) < 0.3))
    return shade_normal(c, rgb, KAKI_SH, KAKI_HL, 0.35)


MATERIALS = {
    'skin': skin, 'nail': nail, 'beard': beard, 'hair': hair, 'tie': tie, 'kimono': kimono, 'collar': collar, 'juban': juban,
    'hakama': hakama, 'sash': sash, 'ties': ties, 'dark': dark, 'wrap': wrap, 'tabi': tabi, 'straw': straw, 'cord': cord,
    'steel': steel, 'tsuka': tsuka, 'gold': metal(GOLD, GOLD_DK, GOLD_HL), 'iron': metal(IRON, C(20, 18, 24), IRON_HL),
    'lacquer': lacquer, 'sageo': sageo, 'mouth': lambda c: fill(c, C(60, 20, 24)),
}
# texels per model unit; Thor uses about 6 on the body and 13 on the face
DENSITY = {'default': 8, 'hair': 7, 'hakama': 7, 'dark': 3, 'steel': 10, 'tsuka': 12, 'gold': 10, 'iron': 10, 'nail': 10, 'cord': 8,
           'sageo': 10}
