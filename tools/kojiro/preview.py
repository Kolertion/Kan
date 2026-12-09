"""Render preview sheets with the bundled software renderer.

    python3 tools/kojiro/preview.py kojiro/Kojiro.geo.json kojiro/Kojiro.png kojiro/preview --thor kojiro/source/Thor.bbmodel
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from render import Model, GeoModel, render, sheet

BG = (58, 62, 74)
FRAME = dict(center=(0, 26.3, -2.5), scale=13.4)
SWORDS = ('katana_r', 'kodachi_l', 'scabbards')


def row(ims):
    out = Image.new('RGB', (sum(i.width for i in ims), max(i.height for i in ims)), BG)
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    return out


def stack(ims):
    out = Image.new('RGB', (max(i.width for i in ims), sum(i.height for i in ims)), BG)
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.height
    return out


def main():
    geo, tex, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    m, T = GeoModel(geo), Image.open(tex).convert('RGBA')
    q = m.quads()
    stack([sheet(q, T, [(0, 0), (90, 0), (180, 0), (270, 0)], size=(430, 680), **FRAME),
           sheet(q, T, [(35, 12), (145, 12), (215, 12), (325, 12)], size=(430, 680), **FRAME)]).save(os.path.join(out, 'turnaround.png'))
    head = dict(center=(0, 45.4, 0.4), scale=62, size=(430, 480))
    shots = [dict(yaw=0, pitch=0, **head), dict(yaw=38, pitch=5, **head), dict(yaw=90, pitch=0, **head), dict(yaw=200, pitch=10, **dict(head, scale=50))]
    more = [dict(yaw=0, pitch=0, center=(0, 36.2, 0), scale=38, size=(430, 480)), dict(yaw=70, pitch=5, center=(7.4, 23.6, -1.4), scale=62, size=(430, 480)),
            dict(yaw=205, pitch=8, center=(-3, 27, 3), scale=30, size=(430, 480)), dict(yaw=30, pitch=12, center=(0, 6.2, -1), scale=58, size=(430, 480))]
    stack([row([render(q, T, **s) for s in shots]), row([render(q, T, **s) for s in more])]).save(os.path.join(out, 'closeups.png'))
    if '--thor' in sys.argv:
        th = Model(sys.argv[sys.argv.index('--thor') + 1])
        qt, Tt = th.quads(), th.texture()
        (tl, thi), (kl, khi) = th.bounds(), m.bounds()
        body = m.bounds(lambda e, p: not any(b in p for b in SWORDS))
        kw = dict(size=(400, 700), center=(0, 26.3, 0.3), scale=13.6)
        ims = []
        for yaw in (0, 90):
            pair = row([render(qt, Tt, yaw=yaw, **kw), render([x for x in q if not any(b in x[2]['path'] for b in SWORDS)], T, yaw=yaw, **kw)])
            d = ImageDraw.Draw(pair)
            for yv in (tl[1], thi[1]):                     # the ground and the top of Thor, drawn across both figures
                py = kw['size'][1] / 2 - (yv - kw['center'][1]) * kw['scale']
                d.line([(0, py), (pair.width, py)], fill=(236, 200, 96), width=1)
            ims.append(pair)
        row(ims).save(os.path.join(out, 'thor_comparison.png'))
        print(f'Thor   height {thi[1] - tl[1]:.4f}  width {thi[0] - tl[0]:.2f}  depth {thi[2] - tl[2]:.2f}')
        print(f'Kojiro height {khi[1] - kl[1]:.4f}  width {body[1][0] - body[0][0]:.2f}  depth {body[1][2] - body[0][2]:.2f}  (without the swords)')


if __name__ == '__main__':
    main()
