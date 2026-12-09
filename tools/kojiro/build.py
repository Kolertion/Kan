"""Generate the Kojiro Sasaki boss model.

    python3 tools/kojiro/build.py                      # kojiro/Kojiro.bbmodel, Kojiro.geo.json, Kojiro.png
    python3 tools/kojiro/build.py --fast --out /tmp/k  # quick pass while working on shapes
"""
import sys, os, io, json, time, argparse
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import kit, rig, paint

PARTS = ['body', 'outfit', 'head', 'hair', 'swords']
SIZE = 1024


def assemble(parts=PARTS):
    B = kit.Builder()
    rig.build_rig(B)
    for p in parts:
        __import__(p).build(B)
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true', help='coarser lighting bake')
    ap.add_argument('--parts', default=','.join(PARTS))
    ap.add_argument('--out', default=os.path.join(ROOT, 'kojiro'))
    ap.add_argument('--name', default='Kojiro')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f'[{time.time() - t0:6.1f}s]', *s, flush=True)
    B = assemble(a.parts.split(','))
    faces = kit.build_faces(B)
    log(f'bones {len(B.bones)} cubes {len(B.cubes)} faces {len(faces)}')
    kit.classify(B, faces, log=log)
    kit.compute_ao(faces, ndirs=32 if a.fast else 128, sdens=5.0 if a.fast else 8.0, res=4.0 if a.fast else 6.5, log=log)
    scale = 1.6                         # start above what fits and shrink until the atlas is full
    while True:
        kit.size_faces(faces, paint.DENSITY, scale)
        used = kit.pack(faces, SIZE, SIZE)
        if used is not None:
            break
        scale *= 0.98
    area = sum(f.w * f.h for f in faces)
    log(f'texel density x{scale:.2f}; atlas rows {used}/{SIZE}; {area / SIZE / SIZE * 100:.0f}% of the texels carry faces')
    atlas = kit.bake(faces, SIZE, SIZE, paint.MATERIALS, ss=2 if a.fast else 4, log=log)
    buf = io.BytesIO()
    Image.fromarray(atlas).save(buf, 'PNG', optimize=True)
    os.makedirs(a.out, exist_ok=True)
    ident = a.name.lower()
    bb = kit.export_bbmodel(B, rig.REF, buf.getvalue(), a.name, ident, SIZE)
    with open(os.path.join(a.out, a.name + '.bbmodel'), 'w') as fh:
        json.dump(bb, fh, separators=(',', ':'))
    with open(os.path.join(a.out, a.name + '.geo.json'), 'w') as fh:
        fh.write(kit.dump_geo(kit.export_geo(B, rig.REF, ident, SIZE)))
    with open(os.path.join(a.out, a.name + '.png'), 'wb') as fh:
        fh.write(buf.getvalue())
    pts = B.corners()
    log(f'wrote {a.name}.bbmodel / .geo.json / .png; height {pts[:, 1].min():.4f} .. {pts[:, 1].max():.4f}')


if __name__ == '__main__':
    main()
