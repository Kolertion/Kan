"""Copy a Blockbench project without the export paths it remembers from the machine it was saved on.

    python3 tools/kojiro/strip_paths.py in.bbmodel out.bbmodel
"""
import json, sys

d = json.load(open(sys.argv[1]))
if 'geckolib_filepath_cache' in d:
    d['geckolib_filepath_cache'] = {}
for t in d.get('textures', []):
    if t.get('path'):
        t['path'] = ''
with open(sys.argv[2], 'w') as fh:
    json.dump(d, fh, separators=(',', ':'))
