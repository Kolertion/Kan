"""Head: skull, the flat face plane that carries the pixel-art features, jaw, nose, ears and goatee.

The face plane is built on a 1/16 grid and baked at 16 texels per unit, so every painted feature
lands on whole texels (Thor's face is painted the same way).
"""
import math
import numpy as np
from kit import norm, rot_matrix

FZ = -2.4            # depth of the face plane
FACE_D = 16          # texels per unit on the face
CHIN = 42.4375
# rows of the face plane: bone, half width, bottom, top, depth. Below the cheekbones they step in along
# the jaw line; the mouth opens between the third and the fourth row.
ROWS = [('head', 1.75, 44.5, 47.9375, 1.8), ('head', 1.5625, 44.125, 44.5, 1.8), ('head', 1.375, 43.8125, 44.125, 1.8),
        ('head3', 1.25, 43.5, 43.8125, 1.06), ('head3', 1.0625, 43.1875, 43.5, 1.06), ('head3', 0.875, 42.8125, 43.1875, 1.06),
        ('head3', 0.6875, CHIN, 42.8125, 1.06)]
JAW_A, JAW_M, JAW_C = (1.75, 44.5), (1.4, 43.8125), (0.7, CHIN)     # the jaw line seen from the front
KEEL = 30.0          # how steeply the underside of the jaw rises towards the throat, degrees
KEEL_Z = FZ + 1.06   # where it starts, at the back of the chin


def build(B):
    h, j = 'head', 'head3'
    sk = dict(mat='skin', reg='head', name='head')
    fd = dict(mat='skin', reg='face', dens=FACE_D, fixed=True, name='face')
    B.rbox(h, (0, 46.9, 0.65), (4.4, 3.0, 5.2), k=0.8, **sk)                    # crown
    B.box(h, (0, 45.25, 0.6), (4.4, 1.7, 4.5), **sk)                            # the wide part of the skull, at the ears
    B.box(h, (0, 44.4, 1.35), (3.4, 1.9, 3.0), **sk)                            # back of the head down to the neck
    for bone, hw, y0, y1, d in ROWS:
        B.box(bone, (0, (y0 + y1) / 2, FZ + d / 2), (2 * hw, y1 - y0, d), **fd)
    B.box(h, (0, 46.1875, FZ + 0.2), (3.5, 0.375, 0.6), **fd)                   # brow ridge, a little proud of the face
    B.box(h, (0, 43.5, FZ + 0.6), (1.5, 0.8, 0.9), mat='mouth', name='mouth')   # dark inside, seen when the jaw drops
    t = math.radians(KEEL)
    keel = np.eye(4)                                                             # frame lying along the underside of the jaw
    keel[:3, :3] = rot_matrix((-KEEL, 0, 0))
    keel[:3, 3] = (0, CHIN, KEEL_Z)
    top = (FZ + 0.02 - KEEL_Z) / -math.sin(t)                                    # how far up the frame the face plane is reached
    slope = (JAW_A[0] - JAW_C[0]) / (JAW_A[1] - JAW_C[1]) * math.cos(t)
    for s in (1, -1):
        # jaw line: fills the steps of the rows so the outline runs straight from the cheek to the chin
        for bone, (ax, ay), (bx, by), d in ((h, JAW_A, JAW_M, 1.6), (j, JAW_M, JAW_C, 1.0)):
            a, b = np.array([ax * s, ay, FZ + 0.03 + d / 2]), np.array([bx * s, by, FZ + 0.03 + d / 2])
            inward = norm(np.cross(a - b, (0, 0, 1.0))) * -s
            B.bar(bone, a + inward * 0.3, b + inward * 0.3, 0.6, d, side=inward, mat='skin', reg='face', dens=FACE_D, name='jaw')
        # cheek plane, from the edge of the face back to the side of the skull
        B.box(h, (1.761 * s, 46.2, -1.897), (0.98, 3.4, 0.5), (0, -59 * s, 0), mat='skin', reg='cheek', name='cheek')
        # the muscle under the cheekbone takes the width of the skull down to the jaw
        a, b = np.array([2.2 * s, 45.3, -0.3]), np.array([1.72 * s, 44.36, -0.3])
        inward = norm(np.cross(a - b, (0, 0, 1.0))) * -s
        B.bar(h, a + inward * 0.35, b + inward * 0.35, 0.7, 2.4, side=inward, mat='skin', reg='jaw', name='cheek')
        B.box(h, (2.32 * s, 45.35, 0.6), (0.34, 1.4, 0.9), (0, -14 * s, -5 * s), mat='skin', reg='ear', name='ear')
    with B.at(keel):
        # the jaw behind the chin: its two side planes meet in the ridge that rises to the angle below the ear
        L = 2.5
        B.box(j, (0, 0.85, L / 2), (2 * JAW_C[0], 1.7, L), mat='skin', reg='underjaw', name='jaw')
        for s in (1, -1):
            up = top - 0.45                                                      # the square end of the bar stays behind the face
            a, b = np.array([(JAW_C[0] + slope * up) * s, up, L / 2]), np.array([JAW_C[0] * s, 0.0, L / 2])
            inward = norm(np.cross(a - b, (0, 0, 1.0))) * -s
            B.bar(j, a + inward * 0.5, b + inward * 0.5, 1.0, L, side=inward, mat='skin', reg='jaw', name='jaw')
    # nose
    n = 'nose'
    B.box(n, (0, 45.2, FZ - 0.1), (0.375, 1.45, 0.45), (11, 0, 0), mat='skin', reg='nose', dens=FACE_D, name='nose')
    B.box(n, (0, 44.6, FZ - 0.4), (0.5, 0.44, 0.5), mat='skin', reg='nose', dens=FACE_D, name='nose')
    for s in (1, -1):
        B.box(n, (0.3 * s, 44.52, FZ - 0.2), (0.28, 0.32, 0.42), mat='skin', reg='nose', dens=FACE_D, name='nose')
    # goatee
    B.box(j, (0, 43.0, FZ - 0.1), (0.5, 0.56, 0.24), mat='beard', dens=FACE_D, name='goatee')
    B.box(j, (0, 42.5, FZ - 0.06), (0.44, 0.62, 0.26), (-10, 0, 0), mat='beard', dens=FACE_D, name='goatee')
    B.box(j, (0, 42.08, FZ + 0.06), (0.26, 0.44, 0.2), (-16, 0, 0), mat='beard', dens=FACE_D, name='goatee')
