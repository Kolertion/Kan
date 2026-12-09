"""Pose test: rotate bones about their pivots, as an animation would, and render the result.

    python3 tools/kojiro/pose_test.py kojiro/Kojiro.geo.json kojiro/Kojiro.png out.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from render import GeoModel, sheet

# Blockbench degrees added to the rest rotation: a low two-sword guard with the right foot leading
GUARD = {
    'pelvis_connection': (0, 14, 0), 'torso': (6, -10, 0), 'chest': (4, -12, 0), 'head': (-6, 10, 2), 'head3': (-9, 0, 0),
    'right arm': (58, 0, 10), 'bone43': (42, 0, 0), 'RightHand': (-18, 0, 0),
    'left arm': (-14, 0, -34), 'bone19': (62, 0, 0), 'LeftHand': (10, 0, 0),
    'hip_right': (38, 0, 6), 'rightLeg': (-46, 0, 0), 'RightFoot': (8, 0, 0),
    'hip_left2': (-24, 0, -8), 'leftLeg2': (-14, 0, 0), 'LeftFoot2': (34, 0, 0),
    'ponytail': (8, 0, 6), 'ponytail_2': (12, 0, 8), 'ponytail_3': (10, 0, 6), 'ponytail_4': (10, 0, 0),
    'bang_r': (0, 0, 5), 'bang_r_lo': (-8, 0, 4), 'bang_l': (0, 0, 4), 'bang_l_lo': (-8, 0, 6),
    'sleeve_r': (-30, 0, 0), 'sleeve_l': (-18, 0, 0), 'tie_end_a': (0, 0, 10), 'tie_end_b': (-10, 0, 8),
}
# the long sword overhead, the short one held out in front, and an open left hand
STRIKE = {
    'torso': (-4, 8, 0), 'chest': (-6, 10, 0), 'head': (4, -8, 0),
    'right arm': (150, 0, 14), 'bone43': (48, 0, 0), 'RightHand': (20, 0, 0),
    'left arm': (64, 0, -8), 'bone19': (24, 0, 0),
    'past2': (0, 0, 55), 'pasr3': (0, 0, 60), 'past10': (0, 0, 55), 'past11': (0, 0, 60), 'past4': (0, 0, 55), 'past5': (0, 0, 60),
    'past7': (0, 0, 55), 'past8': (0, 0, 60), 'kodachi_l': (0, 0, 0),
    'hip_right': (-18, 0, 4), 'rightLeg': (-8, 0, 0), 'RightFoot': (22, 0, 0),
    'hip_left2': (30, 0, -4), 'leftLeg2': (-34, 0, 0),
    'ponytail': (-10, 0, 0), 'ponytail_2': (-14, 0, -4), 'ponytail_3': (-10, 0, -4), 'ponytail_4': (-8, 0, 0),
    'sleeve_r': (40, 0, 0), 'sleeve_l': (-20, 0, 0),
}


def main():
    src, tex, out = sys.argv[1:4]
    T = Image.open(tex).convert('RGBA')
    rows = []
    for pose, views in ((GUARD, [(25, 8), (115, 5), (205, 8), (300, 8)]), (STRIKE, [(20, 8), (100, 5), (200, 8), (290, 8)])):
        m = GeoModel(src, pose=pose)
        missing = sorted(set(pose) - set(m.bones))
        assert not missing, missing
        rows.append(sheet(m.quads(), T, views, size=(470, 640), center=(0, 27.5, -1.5), scale=10.6))
    im = Image.new('RGB', (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)


if __name__ == '__main__':
    main()
