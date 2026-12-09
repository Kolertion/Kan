"""Torso under the kimono, neck, sleeves and forearms, sword hands, shins and feet."""
import numpy as np
from kit import support
from rig import ARM_X, ARM_Z, WRIST, GRIP, FINGERS, FINGER_S, THUMB, LEG_X, SOLE, CZ, CHEST

K8 = [45 * k for k in range(8)]
# height, half width, front z, back z, squareness of the kimono body
TORSO = np.array([
    (28.4, 3.5, -2.1, 2.45, 2.5), (30.6, 3.5, -2.12, 2.45, 2.5), (33.4, 3.9, -2.35, 2.65, 2.5), (36.2, 4.4, -2.55, 2.85, 2.5),
    (38.6, 4.7, -2.55, 2.9, 2.5), (40.0, 4.55, -2.25, 2.7, 2.4), (40.75, 3.0, -1.95, 2.5, 2.3), (41.25, 2.2, -1.65, 2.2, 2.2),
    (41.6, 1.7, -1.4, 1.95, 2.0)])


def tor(y):
    """Kimono cross-section at height y: half width, front z, back z, squareness."""
    return [float(np.interp(y, TORSO[:, 0], TORSO[:, k])) for k in (1, 2, 3, 4)]


def tor_ring(y, grow=0.0, dirs=K8):
    rx, zf, zb, p = tor(y)
    return (y, support(dirs, rx + grow, CZ - zf + grow, zb - CZ + grow, p), (0.0, CZ))


def ring(y, rx, rzf, rzb, cx, cz, p=2.0, dirs=K8):
    return (y, support(dirs, rx, rzf, rzb, p), (cx, cz))


def torso(B):
    ys = list(TORSO[:, 0])
    bone = lambda i, k: 'torso' if (ys[i] + ys[i + 1]) / 2 < CHEST else 'chest'
    B.loft(bone, K8, [tor_ring(y) for y in ys], 'kimono', t=0.4, reg='torso', name='kimono')
    B.cap('chest', K8, tor_ring(41.6), 'kimono', up=True, reg='torso', name='kimono')
    B.cap('torso', K8, tor_ring(28.4), 'dark', up=False, name='kimono_lining')
    for s in (1, -1):          # the straight shoulder line of the kimono, from the collar out over the sleeve
        B.bar('chest', (1.35 * s, 41.09, 0.3), (4.0 * s, 40.39, 0.3), 4.5, 1.2, 'kimono', side=(0, 0, 1), reg='torso', name='shoulder')
        B.bar('chest', (3.7 * s, 40.47, 0.28), (5.6 * s, 39.97, 0.28), 3.7, 1.2, 'kimono', side=(0, 0, 1), reg='torso', name='shoulder')


def neck(B):
    rings = [ring(41.1, 1.2, 1.2, 1.3, 0, 0.5), ring(42.2, 1.06, 1.1, 1.15, 0, 0.42), ring(43.3, 1.04, 1.06, 1.1, 0, 0.36)]
    B.loft('chest', K8, rings, 'skin', t=0.5, reg='neck', name='neck')
    B.box('chest', (0, 42.0, -0.62), (0.42, 0.5, 0.3), (-8, 0, 0), 'skin', reg='neck', name='neck')        # adam's apple
    for s in (1, -1):
        B.box('chest', (0.62 * s, 41.9, -0.45), (0.34, 1.7, 0.4), (-16, 0, 14 * s), 'skin', reg='neck', name='neck')   # neck cords


def arm(B):
    """Right arm; the caller mirrors it."""
    made = []
    x, z = ARM_X, ARM_Z
    with B.at('bone14'):       # shoulder of the kimono
        rs = [ring(40.5, 0.75, 1.3, 1.45, x - 0.6, z), ring(40.1, 1.35, 1.65, 1.8, x - 0.35, z), ring(39.3, 1.58, 1.8, 1.95, x - 0.12, z)]
        made += B.loft('bone14', K8, rs, 'kimono', t=0.4, reg='sleeve', name='sleeve')
        made += B.cap('bone14', K8, rs[0], 'kimono', up=True, reg='sleeve', name='sleeve')
    with B.at('bone15'):       # upper sleeve
        rs = [ring(39.6, 1.56, 1.78, 1.93, x - 0.12, z), ring(37.4, 1.55, 1.8, 2.0, x, z), ring(34.2, 1.6, 1.85, 2.15, x, z),
              ring(30.8, 1.62, 1.9, 2.3, x, z + 0.05)]
        made += B.loft('bone15', K8, rs, 'kimono', t=0.4, reg='sleeve', name='sleeve')
    with B.at('bone23'):       # lower sleeve, forearm
        rs = [ring(31.5, 1.6, 1.9, 2.25, x, z + 0.1), ring(29.2, 1.6, 1.85, 2.3, x, z + 0.1), ring(26.9, 1.62, 1.85, 2.35, x, z + 0.1)]
        made += B.loft('bone23', K8, rs, 'kimono', t=0.3, inner=lambda i, k: i == 1, mpf=lambda i, k: {'hem': 1} if i == 1 else {},
                       reg='sleeve', name='sleeve')
        made += B.cap('bone23', K8, ring(28.4, 1.5, 1.7, 2.2, x, z + 0.1), 'dark', up=False, name='sleeve_lining')
        fa = [ring(29.0, 0.95, 1.0, 1.0, x, z + 0.1), ring(27.0, 0.86, 0.92, 0.92, x, z + 0.1), ring(25.4, 0.7, 0.86, 0.86, x, z + 0.07),
              ring(24.45, 0.6, 0.84, 0.84, x, z + 0.05)]
        made += B.loft('bone23', K8, fa, 'skin', t=0.5, reg='arm', name='forearm')
        # the hanging part of the sleeve: three overlapping folds that fan out behind the forearm
        for i, (zt, zb, yb, w) in enumerate(((1.7, 1.85, 26.75, 1.15), (2.3, 2.85, 26.55, 1.2), (2.8, 3.75, 26.85, 1.15))):
            made.append(B.bar('sleeve_r', (x + 0.05 * (i - 1), 30.75, zt), (x + 0.05 * (i - 1), yb, zb), 0.78 - 0.06 * i, w, 'kimono',
                              side=(1, 0, 0), reg='sleeve', fold=i, name='sleeve'))
    return made


def hand(B):
    """Right fist closed around the hilt; the caller mirrors it."""
    made = []
    W = np.array([ARM_X, WRIST, ARM_Z + 0.05])
    G = W + GRIP
    sk = dict(mat='skin', reg='hand', name='hand')
    with B.at('RightHand'):
        made.append(B.box('RightHand', W + (0.02, -0.35, 0), (1.12, 0.9, 1.66), **sk))                 # heel of the hand
        made.append(B.box('RightHand', W + (0.3, -1.1, 0), (0.62, 1.75, 2.02), **sk))                  # back of the hand
        made.append(B.box('RightHand', W + (-0.2, -0.78, -0.45), (0.62, 1.0, 0.9), **sk))              # ball of the thumb
        made.append(B.box('RightHand', W + (-0.16, -0.9, 0.62), (0.5, 1.2, 0.72), **sk))
    with B.at('katana_r'):     # fingers wrap square to the hilt, which lies slanted across the palm
        for (root, prox, mid, dist), s, k in zip(FINGERS, FINGER_S, (1.0, 1.04, 1.0, 0.88)):
            c = G + (0, 0, -s)
            w = 0.46 * (1 if k >= 1 else 0.92)
            made.append(B.box(prox, c + (0.33 * k, -0.67, 0), (1.3 * k, 0.44, w), **sk))
            made.append(B.box(prox, c + (0.93 * k, -0.5, 0), (0.34, 0.5, w), (0, 0, 28), **sk))       # knuckle
            made.append(B.box(mid, c + (-0.55 * k, -0.2, 0), (0.44, 1.15 * k, w - 0.01), **sk))
            made.append(B.box(dist, c + (-0.2 * k, 0.6 * k, 0), (0.9 * k, 0.4, w - 0.02), **sk))
            made.append(B.box(dist, c + (0.2 * k, 0.6 * k + 0.215, 0), (0.3, 0.04, w - 0.16), mat='nail', name='nail'))
        a, b, e = G + (0.55, 0.72, -0.3), G + (0.02, 0.8, -0.82), G + (-0.26, 0.74, -1.02)
        made.append(B.bar(THUMB[1], a, b, 0.56, 0.5, side=(0, 1, 0), ext=0.1, **sk))
        made.append(B.bar(THUMB[2], b, e, 0.5, 0.44, side=(0, 1, 0), ext=0.1, **sk))
    return made


def leg(B):
    """Right shin in its indigo gaiter, the white split-toed sock and the straw sandal; the caller mirrors it."""
    made = []
    x = LEG_X
    rs = [ring(10.9, 1.05, 1.0, 1.25, x, 0.15), ring(8.6, 0.96, 0.92, 1.16, x, 0.2), ring(6.7, 0.78, 0.8, 0.92, x, 0.28),
          ring(5.45, 0.74, 0.8, 0.9, x, 0.32)]
    made += B.loft('rightLeg', K8, rs, 'wrap', t=0.5, name='shin')
    f = 'RightFoot'
    made += B.rbox(f, (x, 4.5, 0.75), (1.75, 2.1, 2.2), mat='tabi', k=0.8, name='heel')
    made.append(B.box(f, (x, 4.55, -1.15), (1.9, 1.25, 2.9), (18, 0, 0), 'tabi', name='instep'))
    made.append(B.box(f, (x, 4.02, -2.55), (2.1, 0.8, 1.3), (6, 0, 0), 'tabi', name='instep'))
    made.append(B.box(f, (x - 0.68, 3.94, -3.55), (0.78, 0.62, 1.25), (4, 0, 0), 'tabi', name='toes'))               # big toe (inside)
    made.append(B.box(f, (x + 0.4, 3.9, -3.45), (1.3, 0.56, 1.1), (4, 0, 0), 'tabi', name='toes'))
    made.append(B.box(f, (x, SOLE + 0.2, -1.05), (2.36, 0.4, 6.3), mat='straw', name='sandal'))
    made.append(B.box(f, (x, 4.75, -1.0), (2.2, 0.16, 0.3), (18, 0, 0), 'cord', name='sandal'))                      # straps
    made.append(B.box(f, (x, 4.2, -2.35), (2.36, 0.16, 0.3), (10, 0, 0), 'cord', name='sandal'))
    made.append(B.bar(f, (x - 0.28, 4.6, -1.2), (x - 0.28, 3.72, -3.0), 0.16, 0.14, 'cord', name='sandal'))          # thong
    made += B.loft(f, K8, [ring(6.0, 0.86, 0.9, 1.0, x, 0.32), ring(5.72, 0.86, 0.9, 1.0, x, 0.32)], 'cord', t=0.2, name='sandal')
    return made


def build(B):
    torso(B)
    neck(B)
    B.mirror(arm(B) + hand(B) + leg(B))
