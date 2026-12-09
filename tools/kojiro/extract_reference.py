"""Record what Kojiro has to match from the Thor project: size, skeleton and Blockbench project fields.

    python3 tools/kojiro/extract_reference.py path/to/Thor.bbmodel

Writes tools/kojiro/thor_reference.json. Local file paths cached in the project are not copied.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import Model


def main():
    src = sys.argv[1]
    m = Model(src)
    d = m.d
    lo, hi = m.bounds()
    G = {g['uuid']: g for g in d['groups']}
    bones = []

    def walk(n, parent):
        if isinstance(n, str):
            return
        g = G[n['uuid']]
        bones.append({'name': g['name'], 'parent': parent, 'origin': g['origin'], 'rotation': g['rotation']})
        for c in n.get('children', []):
            walk(c, g['name'])

    for n in d['outliner']:
        walk(n, None)
    project = {k: v for k, v in d.items() if k not in ('elements', 'groups', 'outliner', 'textures', 'name', 'geckolib_filepath_cache')}
    g0 = d['groups'][0]
    e0 = d['elements'][0]
    t0 = d['textures'][0]
    ref = {
        'source': os.path.basename(src),
        'bounds': {'lo': [round(float(v), 4) for v in lo], 'hi': [round(float(v), 4) for v in hi]},
        'cubes': len(d['elements']),
        'project': project,
        'group_template': {k: v for k, v in g0.items() if k not in ('name', 'uuid', 'origin', 'rotation', 'children', 'isOpen', 'color')},
        'element_template': {k: v for k, v in e0.items() if k not in ('name', 'uuid', 'from', 'to', 'origin', 'rotation', 'faces', 'color', 'inflate')},
        'texture_template': {k: v for k, v in t0.items() if k not in ('name', 'uuid', 'source', 'relative_path', 'path')},
        'bones': bones,
    }
    out = os.path.join(HERE, 'thor_reference.json')
    with open(out, 'w') as fh:
        json.dump(ref, fh, indent=1)
    print('wrote', out, '| bounds', ref['bounds'], '| bones', len(bones))


if __name__ == '__main__':
    main()
