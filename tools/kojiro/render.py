"""Preview tools: loaders for .bbmodel and .geo.json plus a small software renderer.

The renderer is orthographic, z-buffered and samples the texture without filtering, so the result
shows the texel grid the way the game does.
"""
import json, math, base64, io
import numpy as np
from PIL import Image

FACE_CORNERS = {
    'north': [(1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)],
    'south': [(0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)],
    'east': [(1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)],
    'west': [(0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)],
    'up': [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
    'down': [(0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)],
}


def rot_matrix(rot):
    if rot is None or not any(rot):
        return np.eye(3)
    x, y, z = [math.radians(a) for a in rot]
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pivot_xf(origin, rot):
    M = np.eye(4)
    R = rot_matrix(rot)
    o = np.array(origin if origin is not None else [0, 0, 0], dtype=float)
    M[:3, :3] = R
    M[:3, 3] = o - R @ o
    return M


class Model:
    """A Blockbench project. `pose` maps bone names to euler angles added to the rest rotation."""

    def __init__(self, path=None, data=None, pose=None):
        self.d = data if data is not None else json.load(open(path))
        self.G = {g['uuid']: g for g in self.d.get('groups', [])}
        self.E = {e['uuid']: e for e in self.d['elements']}
        self.pose = pose or {}
        self.el_xf, self.el_path, self.bone_xf = {}, {}, {}
        for n in self.d['outliner']:
            self._walk(n, np.eye(4), [])

    def group(self, node):
        return self.G.get(node.get('uuid'), node)

    def _walk(self, n, M, path):
        if isinstance(n, str):
            self.el_xf[n], self.el_path[n] = M, path
            return
        g = self.group(n)
        rot = g.get('rotation') or [0, 0, 0]
        if g.get('name') in self.pose:
            rot = [a + b for a, b in zip(rot, self.pose[g['name']])]
        M2 = M @ pivot_xf(g.get('origin'), rot)
        self.bone_xf[g['name']] = M2
        for c in n.get('children', []):
            self._walk(c, M2, path + [g.get('name')])

    def texture(self, i=0):
        src = self.d['textures'][i]['source']
        return Image.open(io.BytesIO(base64.b64decode(src.split(',', 1)[1]))).convert('RGBA')

    def quads(self, filt=None):
        """(world corners TL TR BR BL, uv in 0..1, info) for every textured face."""
        W, H = self.d['resolution']['width'], self.d['resolution']['height']
        out = []
        for uid, M in self.el_xf.items():
            e = self.E[uid]
            if e.get('type', 'cube') != 'cube' or e.get('visibility') is False:
                continue
            if filt and not filt(e, self.el_path[uid]):
                continue
            inf = e.get('inflate', 0) or 0
            b = (np.array(e['from'], float) - inf, np.array(e['to'], float) + inf)
            Me = M @ pivot_xf(e.get('origin'), e.get('rotation'))
            for fname, f in e['faces'].items():
                if f.get('texture') is None:
                    continue
                u1, v1, u2, v2 = f['uv']
                if u1 == u2 or v1 == v2:
                    continue
                cs = np.array([[b[ix][0], b[iy][1], b[iz][2], 1.0] for ix, iy, iz in FACE_CORNERS[fname]])
                uvs = [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
                r = int(f.get('rotation', 0) or 0) // 90
                uvs = uvs[-r:] + uvs[:-r] if r else uvs
                out.append(((Me @ cs.T).T[:, :3], np.array(uvs, float) / [W, H], {'bone': self.el_path[uid][-1], 'face': fname, 'path': self.el_path[uid]}))
        return out

    def bounds(self, filt=None):
        pts = np.concatenate([q[0] for q in self.quads(filt)])
        return pts.min(0), pts.max(0)


class GeoModel:
    """A Bedrock / GeckoLib .geo.json, converted back the way Blockbench imports it."""

    def __init__(self, path=None, data=None, pose=None):
        self.d = data if data is not None else json.load(open(path))
        g = self.d['minecraft:geometry'][0]
        self.desc = g['description']
        self.tw, self.th = self.desc['texture_width'], self.desc['texture_height']
        self.bones = {b['name']: b for b in g['bones']}
        self.order = [b['name'] for b in g['bones']]
        self.pose = pose or {}
        self._w = {}

    def path(self, name):
        out = []
        while name:
            out.append(name)
            name = self.bones[name].get('parent')
        return out[::-1]

    def world(self, name):
        if name not in self._w:
            b = self.bones[name]
            par = b.get('parent')
            M = self.world(par) if par else np.eye(4)
            r = b.get('rotation') or [0, 0, 0]
            rot = [-r[0], -r[1], r[2]]
            if name in self.pose:
                rot = [a + c for a, c in zip(rot, self.pose[name])]
            p = b.get('pivot') or [0, 0, 0]
            self._w[name] = M @ pivot_xf([-p[0], p[1], p[2]], rot)
        return self._w[name]

    def quads(self, filt=None):
        out = []
        for name in self.order:
            b = self.bones[name]
            path = self.path(name)
            if filt and not filt(None, path):
                continue
            M = self.world(name)
            for c in b.get('cubes', []):
                o, s = c['origin'], c['size']
                inf = c.get('inflate', 0) or 0
                bx = (np.array([-(o[0] + s[0]), o[1], o[2]], float) - inf, np.array([-o[0], o[1] + s[1], o[2] + s[2]], float) + inf)
                p, r = c.get('pivot') or [0, 0, 0], c.get('rotation') or [0, 0, 0]
                Me = M @ pivot_xf([-p[0], p[1], p[2]], [-r[0], -r[1], r[2]])
                for fname, f in c['uv'].items():
                    u, v = f['uv']
                    w, h = f['uv_size']
                    if w == 0 or h == 0:
                        continue
                    u1, v1, u2, v2 = u, v, u + w, v + h
                    if fname in ('up', 'down'):
                        u1, v1, u2, v2 = u2, v2, u1, v1
                    cs = np.array([[bx[ix][0], bx[iy][1], bx[iz][2], 1.0] for ix, iy, iz in FACE_CORNERS[fname]])
                    uvs = [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
                    out.append(((Me @ cs.T).T[:, :3], np.array(uvs, float) / [self.tw, self.th], {'bone': name, 'face': fname, 'path': path}))
        return out

    def bounds(self, filt=None):
        pts = np.concatenate([q[0] for q in self.quads(filt)])
        return pts.min(0), pts.max(0)


def _basis(yaw, pitch):
    ya, pa = math.radians(yaw), math.radians(pitch)
    right = np.array([-math.cos(ya), 0, -math.sin(ya)])
    fwd0 = np.array([-math.sin(ya), 0, math.cos(ya)])
    fwd = fwd0 * math.cos(pa) - np.array([0, 1, 0]) * math.sin(pa)
    up = -np.cross(fwd, right)
    up = up / np.linalg.norm(up)
    return right, (up if up[1] >= 0 else -up), fwd


def render(quads, tex, yaw=0, pitch=0, size=(700, 1100), center=None, scale=None, bg=(58, 62, 74), light='studio', ss=2):
    """yaw 0 looks at the model's front. light: 'studio', 'mc' (Minecraft's two entity lights) or None."""
    w, h = size[0] * ss, size[1] * ss
    right, up, fwd = _basis(yaw, pitch)
    allp = np.concatenate([q[0] for q in quads])
    center = (allp.min(0) + allp.max(0)) / 2 if center is None else np.array(center, float)
    if scale is None:
        px, py = (allp - center) @ right, (allp - center) @ up
        scale = 0.94 * min(w / (2 * np.abs(px).max() + 1e-6), h / (2 * np.abs(py).max() + 1e-6))
    else:
        scale = scale * ss
    T = np.asarray(tex)
    th, tw = T.shape[:2]
    col = np.zeros((h, w, 3), np.float32)
    col[:] = bg
    zb = np.full((h, w), np.inf, np.float32)
    Lw = right * -0.35 + up * 0.6 - fwd * 0.72
    Lw = Lw / np.linalg.norm(Lw)
    L0 = np.array([0.2, 1.0, -0.7]) / np.linalg.norm([0.2, 1.0, -0.7])
    L1 = np.array([-0.2, 1.0, 0.7]) / np.linalg.norm([-0.2, 1.0, 0.7])
    for wc, uv, _ in quads:
        rel = wc - center
        sx = rel @ right * scale + w / 2
        sy = h / 2 - rel @ up * scale
        sz = rel @ fwd
        if sx.max() < 0 or sx.min() >= w or sy.max() < 0 or sy.min() >= h:
            continue
        n = np.cross(wc[3] - wc[0], wc[1] - wc[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        if n @ fwd > 0.0:
            continue
        if light == 'mc':
            shade = min(1.0, (max(0.0, float(n @ L0)) + max(0.0, float(n @ L1))) * 0.6 + 0.4)
        elif light:
            shade = 0.62 + 0.38 * max(0.0, float(n @ Lw)) + 0.08 * float(n @ up)
        else:
            shade = 1.0
        umin, umax = uv[:, 0].min(), uv[:, 0].max()
        vmin, vmax = uv[:, 1].min(), uv[:, 1].max()
        iu0, iv0 = int(math.floor(umin * tw + 1e-6)), int(math.floor(vmin * th + 1e-6))
        iu1, iv1 = max(int(math.ceil(umax * tw - 1e-6)) - 1, iu0), max(int(math.ceil(vmax * th - 1e-6)) - 1, iv0)
        for tri in ((0, 1, 2), (0, 2, 3)):
            ax, ay, bx, by, cx, cy = sx[tri[0]], sy[tri[0]], sx[tri[1]], sy[tri[1]], sx[tri[2]], sy[tri[2]]
            x0, x1 = max(int(math.floor(min(ax, bx, cx))), 0), min(int(math.ceil(max(ax, bx, cx))) + 1, w)
            y0, y1 = max(int(math.floor(min(ay, by, cy))), 0), min(int(math.ceil(max(ay, by, cy))) + 1, h)
            if x0 >= x1 or y0 >= y1:
                continue
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            l0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
            l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
            l2 = 1 - l0 - l1
            m = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
            if not m.any():
                continue
            z = l0 * sz[tri[0]] + l1 * sz[tri[1]] + l2 * sz[tri[2]]
            sub = zb[y0:y1, x0:x1]
            m &= z < sub
            if not m.any():
                continue
            u = l0 * uv[tri[0], 0] + l1 * uv[tri[1], 0] + l2 * uv[tri[2], 0]
            v = l0 * uv[tri[0], 1] + l1 * uv[tri[1], 1] + l2 * uv[tri[2], 1]
            ui = np.clip((u * tw).astype(int), iu0, iu1)
            vi = np.clip((v * th).astype(int), iv0, iv1)
            s = T[np.clip(vi, 0, th - 1), np.clip(ui, 0, tw - 1)]
            m &= s[..., 3] > 100
            if not m.any():
                continue
            sub[m] = z[m]
            col[y0:y1, x0:x1][m] = s[..., :3][m] * shade
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))
    return img.resize(size, Image.LANCZOS) if ss > 1 else img


def sheet(quads, tex, views, size=(420, 760), **kw):
    ims = [render(quads, tex, yaw=y, pitch=p, size=size, **kw) for y, p in views]
    out = Image.new('RGB', (size[0] * len(ims), size[1]))
    for i, im in enumerate(ims):
        out.paste(im, (i * size[0], 0))
    return out
