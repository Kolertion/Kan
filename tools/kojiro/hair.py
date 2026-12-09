"""Hair: swept back from the forehead into a high ponytail, with a long lock on each side of the face."""
import numpy as np
from kit import catmull, smoothstep
from rig import TOP

HEAD_C = np.array([0.0, 46.4, 0.6])
TIE = np.array([0.0, 48.0, 3.5])


def taper(w0, root=0.8, tip=0.4, t0=0.6):
    return lambda t: w0 * (root + (1 - root) * smoothstep(0.0, 0.15, t)) * (1 - (1 - tip) * smoothstep(t0, 1.0, t))


def radial(t, mid):
    d = mid - HEAD_C
    return (d[0], max(d[1], 0.0) + 0.05, d[2] * 0.8)


def cap(B):
    """Hair lying close to the skull; it leaves the ears free."""
    hm = dict(mat='hair', reg='cap', name='hair')
    B.rbox('hair', (0, 48.18, 0.8), (4.5, 0.95, 5.3), k=0.86, **hm)
    B.box('hair', (0, 47.82, -2.02), (3.4, 0.5, 0.62), (14, 0, 0), **hm)              # roll above the hair line
    B.box('hair', (0, 46.25, 3.32), (4.3, 3.9, 0.6), **hm)                            # back of the head
    for s in (1, -1):
        B.box('hair', (2.33 * s, 47.0, 0.7), (0.44, 1.95, 5.0), **hm)                 # above the ear
        B.box('hair', (2.3 * s, 45.2, 2.2), (0.46, 2.0, 2.0), **hm)                   # behind the ear
        B.box('hair', (2.3 * s, 45.7, -0.95), (0.3, 1.1, 0.9), **hm)                  # sideburn
        B.box('hair', (2.27 * s, 44.92, -0.9), (0.26, 0.6, 0.5), **hm)


def swept(B, rs):
    hm = dict(mat='hair', name='hair')
    seed = 0
    for phi in np.linspace(-66, 66, 9):          # from the hair line over the crown
        seed += 1
        a = np.radians(phi)
        x0, z0 = 2.15 * np.sin(a), -2.42 * np.cos(a)
        y0 = 47.6 - 0.55 * (abs(phi) / 66) ** 1.5
        pts = catmull([(x0, y0, z0), (0.82 * x0, 48.55, z0 * 0.45 - 0.5), (0.55 * x0, 48.92, 0.9), (0.28 * x0, 48.6, 2.6),
                       (0.12 * x0, 48.15, 3.45)], 5)
        B.ribbon('hair', pts, taper(0.86, 0.9, 0.62, 0.55), 0.24, radial, seg=1.45, seed=seed, tone=rs.uniform(0.94, 1.06), **hm)
    for s in (1, -1):                            # along the sides, above and behind the ears
        for y0, y1, z0 in ((46.95, 47.45, -1.7), (46.3, 46.85, -1.15)):
            seed += 1
            pts = catmull([(2.52 * s, y0, z0), (2.66 * s, y1, 0.9), (2.05 * s, y1 + 0.55, 2.7), (0.55 * s, 48.0, 3.55)], 5)
            B.ribbon('hair', pts, taper(0.8, 0.9, 0.6, 0.6), 0.22, radial, seg=1.5, seed=seed, tone=rs.uniform(0.94, 1.06), **hm)
    for x0 in (-1.7, -0.85, 0.0, 0.85, 1.7):     # from the nape up to the tie
        seed += 1
        pts = catmull([(x0, 44.35, 3.45), (0.85 * x0, 46.2, 3.85), (0.35 * x0, 47.75, 3.7)], 5)
        B.ribbon('hair', pts, taper(0.92, 0.9, 0.7, 0.6), 0.22, (x0 * 0.2, 0.1, 1.0), seg=1.5, seed=seed, tone=rs.uniform(0.9, 1.02), **hm)


def ponytail(B, rs):
    hm = dict(mat='hair', name='ponytail')
    spine = [(0, 47.95, 3.55), (0, 48.85, 4.25), (0, 48.35, 5.25), (0, 45.6, 5.65), (0, 41.5, 4.95), (0, 37.0, 4.55),
             (0, 33.2, 4.7), (0, 30.0, 4.95)]

    def bone(t, mid):
        y = mid[1]
        return 'ponytail' if y > 45.4 else ('ponytail_2' if y > 40.8 else ('ponytail_3' if y > 36.2 else 'ponytail_4'))

    seed = 40
    for dx, dz, w, y_end in ((-0.95, 0.0, 0.8, 33.0), (-0.55, 0.26, 0.85, 30.4), (-0.15, 0.0, 0.9, 31.6), (0.3, 0.3, 0.85, 29.6),
                             (0.7, 0.02, 0.85, 32.2), (1.05, 0.24, 0.7, 34.4), (0.0, 0.5, 0.7, 35.6)):
        seed += 1
        ctrl = []
        for i, (x, y, z) in enumerate(spine):
            if y < y_end:
                break
            f = min(1.0, i / 3.0)                # the bundle is tight at the tie and loosens below it
            ctrl.append((dx * (0.35 + 0.95 * f) + rs.uniform(-0.08, 0.08) * f, y, z + dz * f))
        ctrl.append((dx * 1.25, y_end, np.interp(-y_end, [-s[1] for s in spine], [s[2] for s in spine]) + dz))
        B.ribbon(bone, catmull(ctrl, 5), taper(w, 0.8, 0.34, 0.7), 0.26, (dx * 0.12, 0.15, 1.0), seg=lambda f: 1.7 + 1.3 * f, tip=True,
                 seed=seed, tone=rs.uniform(0.92, 1.06), **hm)
    # the crest of the tail is the highest point of the model and sits exactly at Thor's height
    B.box('ponytail', (0, TOP - 0.3, 4.3), (1.5, 0.6, 1.2), mat='hair', reg='cap', name='ponytail')
    B.box('ponytail', (0, 48.02, 3.62), (1.36, 0.56, 1.2), (38, 0, 0), mat='tie', name='hair_tie')
    for s in (1, -1):
        B.bar('ponytail', (0.5 * s, 47.9, 4.2), (0.85 * s, 46.9, 4.6), 0.22, 0.14, 'tie', side=(1, 0, 0), name='hair_tie')


def bangs(B, rs):
    hm = dict(mat='hair', name='bang')
    seed = 70
    for s in (1, -1):
        bone = lambda t, mid, s=s: ('bang_r' if s > 0 else 'bang_l') + ('' if mid[1] > 44.2 else '_lo')
        out = lambda t, mid, s=s: (0.45 * s, 0.5 if mid[1] > 47.2 else 0.1, -1.0)
        main = [(0.4 * s, 47.82, -2.3), (1.2 * s, 47.5, -2.72), (1.98 * s, 46.5, -2.84), (2.44 * s, 45.0, -2.76), (2.58 * s, 43.5, -2.64),
                (2.54 * s, 42.2, -2.66), (2.42 * s, 41.0 + 0.5 * (s < 0), -2.76)]
        seed += 1
        B.ribbon(bone, catmull(main, 5), taper(0.78, 0.85, 0.3, 0.6), 0.22, out, seg=1.4, tip=True, seed=seed, **hm)
        thin = [(0.75 * s, 47.8, -2.2), (1.7 * s, 47.35, -2.58), (2.4 * s, 46.3, -2.5), (2.74 * s, 44.9, -2.34), (2.84 * s, 43.6 + 0.4 * (s > 0), -2.3)]
        seed += 1
        B.ribbon(bone, catmull(thin, 5), taper(0.5, 0.85, 0.3, 0.55), 0.2, out, seg=1.3, tip=True, seed=seed, tone=1.06, **hm)
    # two short stray strands at the centre of the hair line
    for x0, x1, y1 in ((0.12, 0.42, 46.55), (-0.2, -0.62, 46.85)):
        seed += 1
        pts = catmull([(x0, 47.8, -2.32), ((x0 + x1) / 2, 47.35, -2.62), (x1, y1, -2.58)], 4)
        B.ribbon('hair', pts, taper(0.2, 0.9, 0.5, 0.4), 0.12, (0, 0.2, -1.0), seg=0.8, seed=seed, tone=1.05, **hm)


def build(B):
    rs = np.random.RandomState(7)
    cap(B)
    swept(B, rs)
    ponytail(B, rs)
    bangs(B, rs)
