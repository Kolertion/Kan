"""Checks of the generated Kojiro model against the Thor project it is built to match.

    python3 tools/kojiro/check.py kojiro/source/Thor.bbmodel kojiro/Kojiro.bbmodel kojiro/Kojiro.geo.json kojiro/Kojiro.png
"""
import base64, io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from render import Model, GeoModel

thor, bb, geo = Model(sys.argv[1]), Model(sys.argv[2]), GeoModel(sys.argv[3])
tex = Image.open(sys.argv[4]).convert('RGBA')
ok = True


def check(name, cond, info=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


def tree(m):
    """bone -> parent, read from the outliner of a Blockbench project."""
    out = {}

    def walk(n, parent):
        if isinstance(n, str):
            return
        name = m.G[n['uuid']]['name']
        assert name not in out, name
        out[name] = parent
        for c in n.get('children', []):
            walk(c, name)

    for n in m.d['outliner']:
        walk(n, None)
    return out


T, K = tree(thor), tree(bb)
check('every Thor bone exists on Kojiro', set(T) <= set(K), f'{len(T)} of {len(T)}; missing: {sorted(set(T) - set(K))}')
check('every shared bone has the parent it has on Thor', all(K.get(n) == p for n, p in T.items()),
      f'different: {[n for n, p in T.items() if n in K and K[n] != p]}')
own = sorted(set(K) - set(T))
print(f'     {len(K)} bones: {len(T)} shared with Thor, {len(own)} of his own: {" ".join(own)}')
for k in ('meta', 'resolution', 'visible_box', 'geckolib_model_type'):
    check(f'project field {k} as in the Thor project', thor.d.get(k) == bb.d.get(k), json.dumps(bb.d.get(k)))

# size
(tl, th), (kl, kh) = thor.bounds(), bb.bounds()
check('feet on the same ground plane', abs(tl[1] - kl[1]) < 1e-3, f'{kl[1]:.4f} (Thor {tl[1]:.4f})')
check('same height', abs(th[1] - kh[1]) < 1e-3, f'{kh[1] - kl[1]:.4f} (Thor {th[1] - tl[1]:.4f})')
body = lambda e, p: not any(b in p for b in ('katana_r', 'kodachi_l', 'scabbards'))
(bl, bh) = bb.bounds(body)
check('narrower than Thor', bh[0] - bl[0] < th[0] - tl[0], f'{bh[0] - bl[0]:.2f} wide without the swords (Thor {th[0] - tl[0]:.2f})')

# the .geo.json GeckoLib loads says the same as the project
gt = {n: b.get('parent') for n, b in geo.bones.items()}
check('.geo.json has the same bones and parents', gt == K, f'{len(gt)} bones')
n_bb = sum(1 for e in bb.d['elements'] if e.get('type', 'cube') == 'cube')
n_geo = sum(len(b.get('cubes', [])) for b in geo.bones.values())
check('.geo.json has the same cubes', n_bb == n_geo, f'{n_geo} cubes (Thor {len(thor.d["elements"])})')
(gl, gh) = geo.bounds()
check('.geo.json occupies the same space', np.abs(gl - kl).max() < 2e-3 and np.abs(gh - kh).max() < 2e-3)
key = lambda qs: np.array([np.concatenate([q[0].mean(0), q[1].min(0), q[1].max(0)]) for q in qs])
ka, kb = key(bb.quads()), key(geo.quads())
far = max(float(np.abs(kb - a).max(axis=1).min()) for a in ka) if len(ka) == len(kb) else 1.0     # both files round to 4 places
check('.geo.json maps every face to the same texels', far < 1e-3, f'{len(kb)} faces, largest difference {far:.5f}')

# texture
W, H = bb.d['resolution']['width'], bb.d['resolution']['height']
check('texture is the size the project declares', tex.size == (W, H), str(tex.size))
emb = Image.open(io.BytesIO(base64.b64decode(bb.d['textures'][0]['source'].split(',', 1)[1]))).convert('RGBA')
check('texture embedded in the project equals the .png', np.array_equal(np.asarray(emb), np.asarray(tex)))
A = np.asarray(tex)
bad = empty = offgrid = 0
for e in bb.d['elements']:
    for f in e['faces'].values():
        u0, v0, u1, v1 = f['uv']
        if min(u0, u1) < 0 or max(u0, u1) > W or min(v0, v1) < 0 or max(v0, v1) > H or u0 == u1 or v0 == v1:
            bad += 1
            continue
        offgrid += any(abs(p - round(p)) > 1e-6 for p in (u0, v0, u1, v1))
        empty += A[int(min(v0, v1)):int(max(v0, v1)), int(min(u0, u1)):int(max(u0, u1)), 3].max() == 0
check('all face UVs inside the texture', bad == 0, f'bad={bad}')
check('all face UVs land on whole texels', offgrid == 0, f'off grid={offgrid}')
check('no face maps to a transparent area', empty == 0, f'empty={empty}')
check('texture is opaque wherever it is used, like Thor\'s', set(np.unique(A[..., 3]).tolist()) <= {0, 255})
check('no leftover file paths from another machine', not any(bb.d.get('geckolib_filepath_cache', {}).values()))
print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
