"""Cube modelling kit for GeckoLib / Blockbench entity models.

Geometry is authored in rest-pose model space (the character faces -Z, his right hand is at +X) or,
inside ``with B.at(bone):``, in the Blockbench space of a bone, which is handy for limbs that carry
a rest rotation. Everything is made of ordinary rotated cubes with opaque textures, like Thor.
"""
import math, json, copy, uuid, base64, contextlib
import numpy as np

FACES = ('north', 'east', 'south', 'west', 'up', 'down')
FACE_CORNERS = {      # TL, TR, BR, BL of each face as indexes into (lo, hi), matching Blockbench
    'north': [(1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)],
    'south': [(0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)],
    'east': [(1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)],
    'west': [(0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)],
    'up': [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
    'down': [(0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)],
}
FACE_NORMAL = {'north': (0, 0, -1), 'south': (0, 0, 1), 'east': (1, 0, 0), 'west': (-1, 0, 0), 'up': (0, 1, 0), 'down': (0, -1, 0)}
MIRROR_FACE = {'east': 'west', 'west': 'east'}
UP = np.array([0.0, 1.0, 0.0])
SIDES = ('east', 'west')
INSIDE = ('south', 'east', 'west')


# ---------------------------------------------------------------- math
def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rot_matrix(rot):
    """Blockbench euler angles in degrees -> matrix (R = Rz Ry Rx)."""
    if rot is None or not any(rot):
        return np.eye(3)
    x, y, z = [math.radians(a) for a in rot]
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mat_to_euler(R):
    sy = max(-1.0, min(1.0, -R[2, 0]))
    y = math.asin(sy)
    if abs(sy) < 0.999999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: fold everything into x
        z = 0.0
        x = math.atan2(-R[1, 2], R[1, 1])
    return [0.0 if abs(a) < 1e-9 else math.degrees(a) for a in (x, y, z)]


def pivot_xf(origin, rot):
    M = np.eye(4)
    R = rot_matrix(rot)
    o = np.asarray(origin, float)
    M[:3, :3] = R
    M[:3, 3] = o - R @ o
    return M


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a + 1e-12), 0, 1)
    return t * t * (3 - 2 * t)


def catmull(pts, n=8):
    """Catmull-Rom spline through pts with n samples per span."""
    P = [np.asarray(p, float) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def resample(poly, seg):
    """Points along a polyline spaced about `seg` apart (seg may be a function of the arc fraction)."""
    poly = np.asarray(poly, float)
    d = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    L = s[-1]
    ts = [0.0]
    while ts[-1] < L - 1e-6:
        step = seg(ts[-1] / L) if callable(seg) else seg
        ts.append(min(L, ts[-1] + step))
    last = seg(1.0) if callable(seg) else seg
    if len(ts) > 2 and ts[-1] - ts[-2] < 0.4 * last:
        ts.pop(-2)
    ts = np.array(ts)
    return np.stack([np.interp(ts, s, poly[:, k]) for k in range(3)], axis=1), ts / L


def dir_n(phi):
    """Horizontal unit normal for azimuth phi in degrees: 0 = front (-Z), 90 = his right (+X)."""
    a = math.radians(phi)
    return np.array([math.sin(a), 0.0, -math.cos(a)])


def dir_ex(phi):
    """Direction that reads as 'right' when the facet with azimuth phi is seen from outside."""
    a = math.radians(phi)
    return np.array([-math.cos(a), 0.0, -math.sin(a)])


def support(dirs, rx, rzf, rzb=None, p=2.0):
    """Support distances of a (super)ellipse with separate front/back depth for each direction."""
    rzb = rzf if rzb is None else rzb
    q = p / (p - 1.0)
    out = []
    for d in dirs:
        a = math.radians(d)
        nx, nz = math.sin(a), -math.cos(a)
        rz = rzf if nz < 0 else rzb
        out.append(((rx * abs(nx)) ** q + (rz * abs(nz)) ** q) ** (1 / q))
    return np.array(out)


def ring_vertices(dirs, h, y, c=(0.0, 0.0)):
    """Polygon circumscribed around the support distances; vertex j sits between direction j and j+1."""
    K = len(dirs)
    out = []
    for j in range(K):
        a, b = math.radians(dirs[j]), math.radians(dirs[(j + 1) % K])
        A = np.array([[math.sin(a), -math.cos(a)], [math.sin(b), -math.cos(b)]])
        x, z = np.linalg.solve(A, [h[j], h[(j + 1) % K]])
        out.append((x + c[0], y, z + c[1]))
    return np.array(out)


def frame_from(up, out):
    """Orientation whose local +Y is `up` and whose north face (local -Z) looks along `out`."""
    y = norm(up)
    z = -np.asarray(out, float)
    z = norm(z - y * (z @ y))
    return np.stack([np.cross(y, z), y, z], axis=1)


# ---------------------------------------------------------------- scene
class Bone:
    def __init__(self, name, parent, pivot, rot):
        self.name, self.parent = name, parent
        self.pivot = np.array(pivot, float)
        self.rot = [float(v) for v in rot]
        self.children = []


class Cube:
    __slots__ = ('bone', 'O', 'R', 'h', 'mat', 'mp', 'dens', 'hide', 'name', 'F')

    def __init__(self, bone, O, R, h, mat, mp, dens, hide, name):
        self.bone, self.O, self.R, self.h = bone, np.asarray(O, float), np.asarray(R, float), np.abs(np.asarray(h, float))
        self.mat, self.mp, self.dens, self.hide, self.name = mat, mp, dens, frozenset(hide), name
        self.F = {}


class Builder:
    def __init__(self):
        self.bones = {}
        self.cubes = []
        self.xf = np.eye(4)
        self.mirror_names = {}
        self._w = {}

    # -- bones
    def bone(self, name, parent, pivot, rot=(0, 0, 0)):
        assert name not in self.bones, name
        assert parent is None or parent in self.bones, parent
        self.bones[name] = Bone(name, parent, pivot, rot)
        if parent:
            self.bones[parent].children.append(name)
        return name

    def bone_pair(self, name, parent, pivot, rot=(0, 0, 0)):
        """A right-side bone and its mirror image on the left."""
        self.bone(name, parent, pivot, rot)
        self.bone(self.mirror_name(name), self.mirror_name(parent), (-pivot[0], pivot[1], pivot[2]), (rot[0], -rot[1], -rot[2]))
        return name

    def mirror_name(self, n):
        if n in self.mirror_names:
            return self.mirror_names[n]
        if n.endswith('_r'):
            return n[:-2] + '_l'
        if '_r_' in n:
            return n.replace('_r_', '_l_')
        return n

    def world(self, name):
        """Rest-pose matrix taking the bone's Blockbench space to model space."""
        if name not in self._w:
            b = self.bones[name]
            M = self.world(b.parent) if b.parent else np.eye(4)
            self._w[name] = M @ pivot_xf(b.pivot, b.rot)
        return self._w[name]

    def pivot_world(self, name):
        return (self.world(name) @ np.append(self.bones[name].pivot, 1.0))[:3]

    @contextlib.contextmanager
    def at(self, frame):
        """Author in the Blockbench space of a bone (or under any 4x4 matrix)."""
        old = self.xf
        self.xf = self.world(frame) if isinstance(frame, str) else np.asarray(frame, float)
        try:
            yield
        finally:
            self.xf = old

    def P(self, p):
        """A point of the current authoring frame in model space."""
        return self.xf[:3, :3] @ np.asarray(p, float) + self.xf[:3, 3]

    # -- cubes
    def _add(self, bone, O, R, h, mat, name=None, dens=None, hide=(), **mp):
        assert bone in self.bones, bone
        Rf, tf = self.xf[:3, :3], self.xf[:3, 3]
        mp.setdefault('side', 1)
        cu = Cube(bone, Rf @ np.asarray(O, float) + tf, Rf @ np.asarray(R, float), h, mat, mp, dens, hide, name or (mat if isinstance(mat, str) else 'cube'))
        self.cubes.append(cu)
        return cu

    def box(self, bone, c, s, rot=(0, 0, 0), mat=None, R=None, **kw):
        """Box from its centre and size, turned about its centre."""
        return self._add(bone, c, rot_matrix(rot) if R is None else R, np.asarray(s, float) / 2, mat, **kw)

    def bar(self, bone, a, b, w, d, mat, side=(1, 0, 0), ext=0.0, **kw):
        """Box running from a to b: `w` across along `side`, `d` the other way. Local +Y points at a."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        y = norm(a - b)
        x = np.asarray(side, float)
        x = norm(x - y * (x @ y))
        R = np.stack([x, y, np.cross(x, y)], axis=1)
        return self._add(bone, (a + b) / 2, R, (w / 2, np.linalg.norm(a - b) / 2 + ext, d / 2), mat, **kw)

    def rbox(self, bone, c, s, rot=(0, 0, 0), mat=None, k=0.76, **kw):
        """Chamfered box: three boxes that each keep one axis at full size."""
        s = np.asarray(s, float)
        out = []
        for i in range(3):
            f = np.full(3, k)
            f[i] = 1.0
            out.append(self.box(bone, c, s * f, rot, mat, **kw))
        return out

    def prism(self, bone, c, rx, rz, h, mat, rot=(0, 0, 0), **kw):
        """Octagonal prism built from four slabs; rx / rz are the half extents."""
        t = 0.4142
        R0 = rot_matrix(rot)
        out = [self._add(bone, c, R0, (rx, h / 2, rz * t), mat, **kw), self._add(bone, c, R0, (rx * t, h / 2, rz), mat, **kw)]
        n = math.hypot(rx, rz)
        ang = math.degrees(math.atan2(rz, rx))
        for a in (-ang, ang):
            out.append(self._add(bone, c, R0 @ rot_matrix((0, a, 0)), ((1 + t) / 2 * n, h / 2, (1 - t) / 2 * n * 0.98), mat, **kw))
        return out

    def loft(self, bone, dirs, rings, mat, t=0.3, inner=False, skip=None, mpf=None, wpad=0.0, **kw):
        """Staves between successive rings. ring = (height, support distances, (cx, cz)); every stave
        is one box lying in the plane of its facet, so limbs and cloth taper without stair steps.
        Only the outer face of a stave can be seen unless `inner` asks for the lining too."""
        K = len(dirs)
        V = [ring_vertices(dirs, h, y, c) for (y, h, c) in rings]
        made = []
        for i in range(len(rings) - 1):
            a, b = (i, i + 1) if rings[i][0] >= rings[i + 1][0] else (i + 1, i)
            for k in range(K):
                if skip and skip(i, k):
                    continue
                a0, a1, b0, b1 = V[a][k - 1], V[a][k], V[b][k - 1], V[b][k]
                mt, mb = (a0 + a1) / 2, (b0 + b1) / 2
                u = norm(mt - mb)
                ex = dir_ex(dirs[k])
                n = norm(np.cross(ex, u))
                if n @ dir_n(dirs[k]) < 0:
                    n = -n
                R = np.stack([np.cross(n, u), u, -n], axis=1)
                w = max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0)) + 2 * wpad
                if w < 1e-3:
                    continue
                extra = dict(mpf(i, k)) if mpf else {}
                bn = bone(i, k) if callable(bone) else bone
                lining = extra.pop('inner', inner(i, k) if callable(inner) else inner)
                hide = SIDES if lining else INSIDE
                cu = self._add(bn, (mt + mb) / 2 - n * t / 2, R, (w / 2, np.linalg.norm(mt - mb) / 2, t / 2), mat,
                               hide=hide, **dict(kw, facet=k, seg=i, **extra))
                made.append(cu)
        return made

    def cap(self, bone, dirs, ring, mat, up=True, t=0.1, **kw):
        """Flat lid over a ring: one thin slab per pair of opposite facets."""
        K = len(dirs)
        y, h, c = ring
        V = ring_vertices(dirs, h, y, c)
        sgn = 1.0 if up else -1.0
        made = []
        for k in range(K // 2):
            ex = dir_ex(dirs[k])
            n = dir_n(dirs[k])
            e = [(V[j] - V[0]) @ ex for j in (k - 1, k, k - 1 + K // 2, k + K // 2)]
            lo, hi = max(min(e[0], e[1]), min(e[2], e[3])), min(max(e[0], e[1]), max(e[2], e[3]))
            if hi - lo < 1e-3:
                continue
            d0, d1 = (V[k] - V[0]) @ n, (V[k + K // 2] - V[0]) @ n
            mid = V[0] + ex * (lo + hi) / 2 + n * (d0 + d1) / 2
            mid = np.array([mid[0], y - sgn * (t / 2 + 0.004 * k), mid[2]])
            R = np.stack([ex, UP, np.cross(ex, UP)], axis=1)
            made.append(self._add(bone, mid, R, ((hi - lo) / 2, t / 2, abs(d0 - d1) / 2), mat,
                                  hide=('north', 'south', 'east', 'west', 'down' if up else 'up'), **kw))
        return made

    def ribbon(self, bone, pts, width, thick, out, mat, seg=1.6, overlap=0.12, tip=False, roll=0.0, hide_root=True, **kw):
        """Chain of thin boxes along a path (root first), for hair, straps and cords.
        bone, width, thick and out may be functions of the arc fraction (bone and out also get the midpoint)."""
        P, T = resample(np.asarray(pts, float), seg)
        Ltot = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        made = []
        nseg = len(P) - 1
        for i in range(nseg):
            a, b = P[i], P[i + 1]
            t = (T[i] + T[i + 1]) / 2
            up = a - b
            L = np.linalg.norm(up)
            if L < 1e-6:
                continue
            mid = (a + b) / 2
            o = out(t, mid) if callable(out) else out
            R = frame_from(up, o)
            if roll:
                R = R @ rot_matrix((0, roll(t) if callable(roll) else roll, 0))
            w = width(t) if callable(width) else width
            th = thick(t) if callable(thick) else thick
            bn = bone(t, mid) if callable(bone) else bone
            hide = ('up',) if (i == 0 and hide_root) else ()
            made.append(self._add(bn, mid, R, (w / 2, (L + overlap) / 2, th / 2), mat, hide=hide,
                                  **dict(kw, sa=T[i] * Ltot, sb=T[i + 1] * Ltot, sl=Ltot)))
            if tip and i == nseg - 1:
                d = w / math.sqrt(2)
                made.append(self._add(bn, b, R @ rot_matrix((0, 0, 45)), (d / 2, d / 2, th * 0.45), mat,
                                      **dict(kw, sa=Ltot, sb=Ltot, sl=Ltot, tipd=1)))
        return made

    def mirror(self, cubes):
        """Mirror cubes onto the other side of the body (their bones need mirrored twins)."""
        M = np.diag([-1.0, 1.0, 1.0])
        out = []
        for cu in cubes:
            mp = dict(cu.mp, side=-cu.mp.get('side', 1))
            hide = frozenset(MIRROR_FACE.get(f, f) for f in cu.hide)
            m = Cube(self.mirror_name(cu.bone), M @ cu.O, M @ cu.R @ M, cu.h, cu.mat, mp, cu.dens, hide, cu.name)
            assert m.bone in self.bones, m.bone
            self.cubes.append(m)
            out.append(m)
        return out

    def corners(self):
        """All cube corners in model space, one row per corner."""
        sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return np.concatenate([cu.O + (sg * cu.h) @ cu.R.T for cu in self.cubes])


# ---------------------------------------------------------------- faces
class Face:
    __slots__ = ('cube', 'name', 'cw', 'wu', 'hu', 'n', 'ao', 'aol', 'state', 'x', 'y', 'w', 'h')


class Ctx:
    pass


VISIBLE, COVERED, BURIED = 0, 1, 2     # seen at rest / hidden at rest by another bone / never visible


def build_faces(B):
    faces = []
    for cu in B.cubes:
        b = (-cu.h, cu.h)
        for fname in FACES:
            f = Face()
            f.cube, f.name = cu, fname
            loc = np.array([[b[ix][0], b[iy][1], b[iz][2]] for ix, iy, iz in FACE_CORNERS[fname]])
            f.cw = loc @ cu.R.T + cu.O
            f.wu = float(np.linalg.norm(loc[1] - loc[0]))
            f.hu = float(np.linalg.norm(loc[3] - loc[0]))
            f.n = cu.R @ np.array(FACE_NORMAL[fname], float)
            f.ao, f.aol = None, None
            f.state = BURIED if fname in cu.hide else VISIBLE
            f.x = f.y = f.w = f.h = 0
            cu.F[fname] = f
            faces.append(f)
    return faces


def classify(B, faces, eps=0.03, n=6, log=print):
    """Find faces that sit inside other cubes. Inside a cube of the same bone a face can never be
    seen; inside a cube of another bone it is only hidden until that joint moves."""
    todo = [f for f in faces if f.state == VISIBLE]
    fr = (np.arange(n) + 0.5) / n * 0.84 + 0.08
    S, T = np.meshgrid(fr, fr)
    S, T = S.ravel()[:, None], T.ravel()[:, None]
    pts = np.concatenate([f.cw[0] + S * (f.cw[1] - f.cw[0]) + T * (f.cw[3] - f.cw[0]) + eps * f.n for f in todo])
    bone_ids = {name: i for i, name in enumerate(B.bones)}
    pb = np.repeat([bone_ids[f.cube.bone] for f in todo], n * n)
    any_in = np.zeros(len(pts), bool)
    same_in = np.zeros(len(pts), bool)
    for cu in B.cubes:
        r = np.linalg.norm(cu.h) + 1e-6
        near = np.abs(pts - cu.O).max(axis=1) <= r
        if not near.any():
            continue
        loc = (pts[near] - cu.O) @ cu.R
        ins = (np.abs(loc) <= cu.h - 1e-4).all(axis=1)
        idx = np.nonzero(near)[0][ins]
        any_in[idx] = True
        same_in[idx[pb[idx] == bone_ids[cu.bone]]] = True
    any_in, same_in = any_in.reshape(-1, n * n), same_in.reshape(-1, n * n)
    for f, a, s in zip(todo, any_in, same_in):
        if s.all():
            f.state = BURIED
        elif a.all():
            f.state = COVERED
    c = [sum(f.state == k for f in faces) for k in (VISIBLE, COVERED, BURIED)]
    log(f'  faces: {c[0]} visible, {c[1]} covered at rest, {c[2]} never visible')


def make_ctx(f, w, h, S=None, T=None):
    """Sampling context for a face at w x h samples (or at explicit face coordinates S, T)."""
    cu = f.cube
    c = Ctx()
    c.face, c.cube, c.mp, c.n = f.name, cu, cu.mp, f.n
    c.w, c.h = w, h
    if S is None:
        S, T = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    c.S, c.T = S, T
    c.pa = f.cw[0] + S[..., None] * (f.cw[1] - f.cw[0]) + T[..., None] * (f.cw[3] - f.cw[0])
    c.L = (c.pa - cu.O) @ cu.R
    c.size = cu.h * 2
    c.wu, c.hu = f.wu, f.hu
    c.px = max(f.wu / w, f.hu / h)
    c.cache = {}
    return c


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], axis=1)


def compute_ao(faces, ndirs=96, sdens=6.0, res=5.0, bias=0.2, log=print):
    """Shadow-map ambient occlusion on the corner grid of every visible face."""
    todo = [f for f in faces if f.state == VISIBLE]
    pts, nrm, shape, ofs = [], [], [], [0]
    for f in todo:
        n = max(1, int(math.ceil(f.wu * sdens)))
        m = max(1, int(math.ceil(f.hu * sdens)))
        f.aol = (n, m)
        S, T = np.meshgrid(np.arange(n + 1) / n, np.arange(m + 1) / m)
        S, T = 0.02 + 0.96 * S, 0.02 + 0.96 * T
        p = f.cw[0] + S[..., None] * (f.cw[1] - f.cw[0]) + T[..., None] * (f.cw[3] - f.cw[0])
        pts.append(p.reshape(-1, 3))
        nrm.append(np.repeat(f.n[None], (n + 1) * (m + 1), 0))
        shape.append((m + 1, n + 1))
        ofs.append(ofs[-1] + (n + 1) * (m + 1))
    P = np.concatenate(pts).astype(np.float32)
    N = np.concatenate(nrm).astype(np.float32)
    log(f'  ao samples {len(P)}')
    acc = np.zeros(len(P), np.float32)
    wsum = np.zeros(len(P), np.float32)
    seen = np.zeros(len(P), bool)
    for d in fib_sphere(ndirs):
        a = np.array([0, 1, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
        r = norm(np.cross(a, d))
        u = np.cross(d, r)
        pr, pu, dep = P @ r.astype(np.float32), P @ u.astype(np.float32), P @ d.astype(np.float32)
        ix = ((pr - pr.min()) * res).astype(np.int64)
        iy = ((pu - pu.min()) * res).astype(np.int64)
        W = ix.max() + 1
        idx = iy * W + ix
        dm = np.full((iy.max() + 1) * W, -1e9, np.float32)
        np.maximum.at(dm, idx, dep)
        cw = N @ d.astype(np.float32)
        cc = np.clip(cw, 0.12, 1.0)   # slope-scaled bias
        vis = dep >= dm[idx] - (bias + (1.3 / res) * np.sqrt(1 - cc * cc) / cc)
        wgt = np.clip(cw, 0, None) * (0.62 + 0.38 * d[1])
        acc += vis * wgt
        wsum += wgt
        seen |= vis & (cw > 0.08)
    ao = acc / np.maximum(wsum, 1e-6)
    hidden = 0
    for i, f in enumerate(todo):
        a, b = ofs[i], ofs[i + 1]
        f.ao = ao[a:b].reshape(shape[i])
        if not seen[a:b].any():       # enclosed: nothing can look at it in the rest pose
            f.state = COVERED
            hidden += 1
    log(f'  {hidden} more faces enclosed at rest')


def ao_lookup(f, c):
    n, m = f.aol
    x = np.clip(c.S * n, 0, n)
    y = np.clip(c.T * m, 0, m)
    x0, y0 = np.minimum(np.floor(x).astype(int), n - 1), np.minimum(np.floor(y).astype(int), m - 1)
    fx, fy = x - x0, y - y0
    a = f.ao
    return (a[y0, x0] * (1 - fy) * (1 - fx) + a[y0, x0 + 1] * (1 - fy) * fx
            + a[y0 + 1, x0] * fy * (1 - fx) + a[y0 + 1, x0 + 1] * fy * fx)


# ---------------------------------------------------------------- atlas
def size_faces(faces, density, scale=1.0, covered=3.0):
    """Texel size of every face. Faces that can never be seen get a single texel."""
    for f in faces:
        if f.state == BURIED:
            f.w = f.h = 1
            continue
        cu = f.cube
        if cu.dens:
            d = cu.dens if cu.mp.get('fixed') else cu.dens * scale
        else:
            d = density.get(cu.mat, density['default']) * scale
        if f.state == COVERED:
            d = min(d, covered)
        f.w = max(1, int(round(f.wu * d)))
        f.h = max(1, int(round(f.hu * d)))


def pack(faces, W, H):
    """Shelf packing with a one-texel gutter around visible faces. Returns used rows or None."""
    big = sorted([f for f in faces if f.state != BURIED], key=lambda f: (-f.h, -f.w))
    x, y, rowh = 1, 1, 0
    for f in big:
        if x + f.w + 1 > W:
            x, y, rowh = 1, y + rowh + 2, 0
        if y + f.h + 1 > H:
            return None
        f.x, f.y = x, y
        x += f.w + 2
        rowh = max(rowh, f.h)
    y += rowh + 1
    x = 0
    for f in faces:
        if f.state == BURIED:
            if x >= W:
                x, y = 0, y + 1
            if y >= H:
                return None
            f.x, f.y = x, y
            x += 1
    return y + 1


def bake(faces, W, H, materials, ss=4, ao_strength=0.5, log=print):
    atlas = np.zeros((H, W, 4), np.uint8)
    for f in faces:
        cu = f.cube
        mat = cu.mat if callable(cu.mat) else materials[cu.mat]
        if f.state == BURIED:
            rgb = np.asarray(mat(make_ctx(f, 1, 1)), np.float32).reshape(1, 1, 3) * 0.6
            atlas[f.y, f.x, :3] = np.clip(rgb[0, 0], 0, 255)
            atlas[f.y, f.x, 3] = 255
            continue
        k = ss if f.state == VISIBLE else 1
        c = make_ctx(f, f.w * k, f.h * k)
        c.px = max(f.wu / f.w, f.hu / f.h)
        rgb = np.asarray(mat(c), np.float32)
        strength = cu.mp.get('ao', 1.0) * ao_strength
        if f.state == VISIBLE and f.ao is not None:
            sh = 1 - strength * (1 - np.clip(ao_lookup(f, c), 0, 1) ** 0.85)
        else:
            sh = np.full(rgb.shape[:2], 1 - strength * 0.5, np.float32)     # only seen once a joint moves
        tint = np.array(cu.mp.get('aotint', (0.94, 0.90, 0.97)), np.float32)       # shadows lean cool
        rgb = rgb * (sh[..., None] * (1 - (1 - sh[..., None]) * (1 - tint)))
        if k > 1:
            rgb = rgb.reshape(f.h, k, f.w, k, 3).mean(axis=(1, 3))
        px = np.dstack([np.clip(rgb + 0.5, 0, 255), np.full(rgb.shape[:2], 255.0)]).astype(np.uint8)
        px = np.pad(px, ((1, 1), (1, 1), (0, 0)), mode='edge')
        atlas[f.y - 1:f.y + f.h + 1, f.x - 1:f.x + f.w + 1] = px
    return atlas


# ---------------------------------------------------------------- export
def _r(v, n=4):
    v = round(float(v), n)
    return 0.0 if v == 0 else v


def _uid(tag):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, 'kojiro-boss/' + tag))


def local_cube(B, cu):
    """Centre, euler rotation and half size of a cube in the Blockbench space of its bone."""
    Wb = B.world(cu.bone)
    Rb, tb = Wb[:3, :3], Wb[:3, 3]
    return Rb.T @ (cu.O - tb), mat_to_euler(Rb.T @ cu.R)


MARKERS = {'skin': 1, 'hair': 5, 'kimono': 7, 'hakama': 6, 'steel': 0, 'gold': 2}


def export_bbmodel(B, ref, png_bytes, name, identifier, size):
    """Blockbench project in the same GeckoLib format, and with the same settings, as the Thor project."""
    p = copy.deepcopy(ref['project'])
    elements, by_bone = [], {}
    for i, cu in enumerate(B.cubes):
        O, rot = local_cube(B, cu)
        e = dict(ref['element_template'])
        e['name'] = cu.name
        e['from'] = [_r(v) for v in O - cu.h]
        e['to'] = [_r(v) for v in O + cu.h]
        e['color'] = MARKERS.get(cu.mat if isinstance(cu.mat, str) else '', 4)
        if any(abs(a) > 1e-6 for a in rot):
            e['rotation'] = [_r(v) for v in rot]
        e['origin'] = [_r(v) for v in O]
        e['faces'] = {}
        for fname in FACES:
            f = cu.F[fname]
            e['faces'][fname] = {'uv': [f.x, f.y, f.x + f.w, f.y + f.h], 'texture': 0}
        e['uuid'] = _uid(f'cube/{i}')
        elements.append(e)
        by_bone.setdefault(cu.bone, []).append(e['uuid'])
    groups = []
    for bname, b in B.bones.items():
        g = {'name': bname, 'uuid': _uid('bone/' + bname)}
        g.update(copy.deepcopy(ref['group_template']))
        g.update({'origin': [_r(v) for v in b.pivot], 'rotation': [_r(v) for v in b.rot], 'color': 0, 'children': [],
                  'isOpen': b.parent is None})
        groups.append(g)

    def node(bname):
        return {'uuid': _uid('bone/' + bname), 'isOpen': B.bones[bname].parent is None,
                'children': [node(c) for c in B.bones[bname].children] + by_bone.get(bname, [])}

    tex = copy.deepcopy(ref['texture_template'])
    tex.update({'name': name + '.png', 'relative_path': name + '.png', 'width': size, 'height': size, 'uv_width': size,
                'uv_height': size, 'uuid': _uid('texture'), 'source': 'data:image/png;base64,' + base64.b64encode(png_bytes).decode()})
    out = {'meta': p.pop('meta'), 'name': name, 'model_identifier': identifier}
    p.pop('model_identifier', None)
    res = {'width': size, 'height': size}
    p.pop('resolution', None)
    tail = {k: p.pop(k) for k in ('display', 'geckolib_model_type') if k in p}
    out.update(p)
    out['geckolib_filepath_cache'] = {}      # never inherit Thor's export path
    out['resolution'] = res
    out['elements'] = elements
    out['groups'] = groups
    out['outliner'] = [node(n) for n, b in B.bones.items() if b.parent is None]
    out['textures'] = [tex]
    out.update(tail)
    return out


def export_geo(B, ref, identifier, size):
    """The .geo.json GeckoLib loads, converted the way Blockbench's exporter does it."""
    vb = ref['project'].get('visible_box', [3, 4.5, 1.75])
    by_bone = {}
    for cu in B.cubes:
        by_bone.setdefault(cu.bone, []).append(cu)
    bones = []

    def emit(bname):
        b = B.bones[bname]
        o = {'name': bname}
        if b.parent:
            o['parent'] = b.parent
        o['pivot'] = [_r(-b.pivot[0]), _r(b.pivot[1]), _r(b.pivot[2])]
        if any(b.rot):
            o['rotation'] = [_r(-b.rot[0]), _r(-b.rot[1]), _r(b.rot[2])]
        cubes = []
        for cu in by_bone.get(bname, []):
            O, rot = local_cube(B, cu)
            frm, to = O - cu.h, O + cu.h
            e = {'origin': [_r(-to[0]), _r(frm[1]), _r(frm[2])], 'size': [_r(v) for v in cu.h * 2]}
            if any(abs(a) > 1e-6 for a in rot):
                e['pivot'] = [_r(-O[0]), _r(O[1]), _r(O[2])]
                e['rotation'] = [_r(-rot[0]), _r(-rot[1]), _r(rot[2])]
            uv = {}
            for fname in FACES:
                f = cu.F[fname]
                u1, v1, u2, v2 = f.x, f.y, f.x + f.w, f.y + f.h
                if fname in ('up', 'down'):     # Bedrock stores these two faces turned half round
                    u1, v1, u2, v2 = u2, v2, u1, v1
                uv[fname] = {'uv': [u1, v1], 'uv_size': [u2 - u1, v2 - v1]}
            e['uv'] = uv
            cubes.append(e)
        if cubes:
            o['cubes'] = cubes
        bones.append(o)
        for c in b.children:
            emit(c)

    for n, b in B.bones.items():
        if b.parent is None:
            emit(n)
    desc = {'identifier': 'geometry.' + identifier, 'texture_width': size, 'texture_height': size,
            'visible_bounds_width': vb[0], 'visible_bounds_height': vb[1], 'visible_bounds_offset': [0, vb[2], 0]}
    return {'format_version': '1.12.0', 'minecraft:geometry': [{'description': desc, 'bones': bones}]}


def dump_geo(geo):
    """JSON with one cube per line, so diffs stay readable."""
    g = geo['minecraft:geometry'][0]
    js = lambda v: json.dumps(v, separators=(', ', ': '))
    L = ['{', f'\t"format_version": {js(geo["format_version"])},', '\t"minecraft:geometry": [', '\t\t{',
         f'\t\t\t"description": {js(g["description"])},', '\t\t\t"bones": [']
    for bi, b in enumerate(g['bones']):
        L.append('\t\t\t\t{')
        items = [(k, v) for k, v in b.items() if k != 'cubes']
        for i, (k, v) in enumerate(items):
            comma = ',' if (i < len(items) - 1 or 'cubes' in b) else ''
            L.append(f'\t\t\t\t\t{js(k)}: {js(v)}{comma}')
        if 'cubes' in b:
            L.append('\t\t\t\t\t"cubes": [')
            L += [f'\t\t\t\t\t\t{js(c)}{"," if i < len(b["cubes"]) - 1 else ""}' for i, c in enumerate(b['cubes'])]
            L.append('\t\t\t\t\t]')
        L.append('\t\t\t\t}' + (',' if bi < len(g['bones']) - 1 else ''))
    L += ['\t\t\t]', '\t\t}', '\t]', '}']
    return '\n'.join(L) + '\n'
