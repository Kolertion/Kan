"""Kojiro's skeleton.

Every joint that also exists on Thor keeps Thor's bone name and Thor's parent bone, so the two
bosses are animated the same way; the main joints also sit at Thor's heights. Bones created with
`new` exist only on Kojiro.
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, 'thor_reference.json')))
THOR_PARENT = {t['name']: t['parent'] for t in REF['bones']}

# heights shared with Thor (model units, 16 per block)
SOLE = REF['bounds']['lo'][1]          # 3.22
TOP = REF['bounds']['hi'][1]           # 49.4346, the top of the hair
CROWN = 48.4                           # top of the skull
ANKLE, KNEE, HIP = 5.7, 15.9, 26.3
WAIST, CHEST, SHOULDER, NECK = 29.4, 33.4, 38.7, 42.3
ELBOW, WRIST = 30.6, 24.6
# Kojiro's own, narrower build
LEG_X = 2.5
SHOULDER_X, ARM_X, ARM_Z = 5.6, 5.85, 0.2
CZ = 0.2                               # depth of the body's centre line
GRIP = (-0.42, -1.45, 0.0)             # centre of the grip, relative to the wrist
SWORD_TILT = -16.0                     # how far the hilt lies across the palm, degrees
FINGER_S = (0.72, 0.24, -0.24, -0.72)  # where each finger sits along the hilt, index first

# right-side Thor bone -> left-side Thor bone
LEFT = {
    'hip_right': 'hip_left2', 'rightLeg': 'leftLeg2', 'RightFoot': 'LeftFoot2',
    'right arm': 'left arm', 'bone16': 'bone9', 'bone14': 'bone10', 'bone24': 'bone13', 'bone15': 'bone17',
    'bone43': 'bone19', 'bone67_r': 'bone67_l', 'bone23': 'bone20',
    'right_hand_fix_a': 'left_hand_fix_a', 'right_hand_fix_b': 'left_hand_fix_b', 'RightHand': 'LeftHand',
    'indexFinger2': 'indexFinger3', 'past14': 'past2', 'pasr2': 'pasr3', 'past15': 'past3',
    'meadelFinger': 'meadelFinger2', 'past31': 'past10', 'past16': 'past11', 'past17': 'past12',
    'RightHand2': 'LeftHand2', 'past20': 'past4', 'past19': 'past5', 'past18': 'past6',
    'RightHand3': 'LeftHand3', 'past23': 'past7', 'past22': 'past8', 'past21': 'past9',
    'bigFinger2': 'bigFinger3', 'past1': 'past24', 'past13': 'past25',
}
# (root, proximal, middle, distal) bones of the right hand's fingers, index first
FINGERS = [('indexFinger2', 'past14', 'pasr2', 'past15'), ('meadelFinger', 'past31', 'past16', 'past17'),
           ('RightHand2', 'past20', 'past19', 'past18'), ('RightHand3', 'past23', 'past22', 'past21')]
THUMB = ('bigFinger2', 'past1', 'past13')
SAYA_AT = (-3.9, 29.3, -0.6)           # where the scabbards pass through the sash, at his left hip
NEW, EMPTY = set(), set()              # bones only Kojiro has / Thor bones that carry no cubes here


def in_hand(G, lx, u, s):
    """A point given around the hilt (lx sideways, u towards the back of the blade, s towards the
    guard) in the space of the hand bone."""
    a = math.radians(SWORD_TILT)
    y, z = u, -s
    return (G[0] + lx, G[1] + y * math.cos(a) - z * math.sin(a), G[2] + y * math.sin(a) + z * math.cos(a))


def build_rig(B):
    B.mirror_names = dict(LEFT)

    def thor(name, pivot, rot=(0, 0, 0)):
        """A bone Thor also has, under the same parent as on Thor."""
        B.bone(name, THOR_PARENT[name], pivot, rot)
        if name in LEFT:
            left = LEFT[name]
            assert THOR_PARENT[left] == B.mirror_name(THOR_PARENT[name]), left
            B.bone(left, THOR_PARENT[left], (-pivot[0], pivot[1], pivot[2]), (rot[0], -rot[1], -rot[2]))

    def new(name, parent, pivot, rot=(0, 0, 0), pair=False):
        (B.bone_pair if pair else B.bone)(name, parent, pivot, rot)
        NEW.update((name, B.mirror_name(name)) if pair else (name,))

    thor('root', (0, -3.4, 0))
    # hips, legs and the hakama that rides on them
    thor('pelvis_connection', (0, 26.0, 0.2))
    new('hakama_waist', 'pelvis_connection', (0, 28.8, 0.2))
    new('tie_knot', 'hakama_waist', (0, 29.3, -2.7))
    new('tie_end_a', 'tie_knot', (-0.2, 28.95, -2.95))
    new('tie_end_b', 'tie_knot', (0.22, 28.95, -2.95))
    thor('hip_right', (LEG_X - 0.05, HIP, 0.1))
    new('hakama_r', 'hip_right', (LEG_X - 0.05, HIP, 0.1), pair=True)
    thor('rightLeg', (LEG_X, KNEE, -0.1))
    new('hakama_r_lo', 'rightLeg', (LEG_X, KNEE, -0.1), pair=True)
    thor('RightFoot', (LEG_X, ANKLE, 0.35))
    # spine and head
    thor('torso', (0, WAIST, 0.3))
    thor('chest', (0, CHEST, 0.5))
    new('collar', 'chest', (0, 40.6, 0.3))
    thor('head', (0, NECK, 0.5))
    thor('head3', (0, 44.0, -1.0))                    # jaw
    thor('nose', (0, 44.15, -2.3))
    thor('hair', (0, 47.0, 1.0))
    new('bang_r', 'hair', (0.55, 47.5, -2.2), pair=True)
    new('bang_r_lo', 'bang_r', (2.5, 44.2, -2.6), pair=True)
    new('ponytail', 'hair', (0, 48.2, 3.0))
    new('ponytail_2', 'ponytail', (0, 45.4, 5.1))
    new('ponytail_3', 'ponytail_2', (0, 40.8, 4.7))
    new('ponytail_4', 'ponytail_3', (0, 36.2, 4.4))
    # arms: shoulder -> elbow -> wrist -> fingers, with Thor's chain of bones
    S, E, W = (SHOULDER_X, SHOULDER, ARM_Z), (ARM_X, ELBOW, ARM_Z + 0.1), (ARM_X, WRIST, ARM_Z + 0.05)
    thor('right arm', S, (0, 0, 7.5))
    thor('bone16', S)
    thor('bone14', (ARM_X, 39.4, ARM_Z))              # shoulder
    thor('bone24', (ARM_X, 38.2, ARM_Z))
    thor('bone15', (ARM_X, 38.2, ARM_Z))              # upper arm
    thor('bone43', E, (10, 0, 0))                     # elbow
    thor('bone67_r', E)
    thor('bone23', E)                                 # forearm
    new('sleeve_r', 'bone23', (ARM_X, 30.4, 1.7), pair=True)
    thor('right_hand_fix_a', W)
    thor('right_hand_fix_b', W)
    thor('RightHand', W, (-26, -12, 0))
    G = (W[0] + GRIP[0], W[1] + GRIP[1], W[2] + GRIP[2])
    for (root, prox, mid, dist), s in zip(FINGERS, FINGER_S):
        thor(root, in_hand(G, 0.95, -0.5, s))
        thor(prox, in_hand(G, 0.95, -0.5, s))         # knuckle
        thor(mid, in_hand(G, -0.4, -0.75, s))
        thor(dist, in_hand(G, -0.62, 0.4, s))
    thor(THUMB[0], in_hand(G, 0.55, 0.75, 0.55))
    thor(THUMB[1], in_hand(G, 0.55, 0.75, 0.55))
    thor(THUMB[2], in_hand(G, -0.05, 0.72, 0.95))
    # the two swords, each on its own bone so it can be posed, swapped or hidden
    new('katana_r', 'RightHand', G, (SWORD_TILT, 0, 0))
    new('kodachi_l', 'LeftHand', (-G[0], G[1], G[2]), (SWORD_TILT, 0, 0))
    new('scabbards', 'hakama_waist', SAYA_AT)
    thor_only(B)


def thor_only(B):
    """Every other bone of Thor's rig (his robe, hair strands, arm segments, unused face bones) as an
    empty bone under the same parent, so anything written against Thor's skeleton finds its bones."""
    delta = {}
    for t in REF['bones']:
        name, parent = t['name'], t['parent']
        if name in B.bones:
            delta[name] = [a - b for a, b in zip(B.bones[name].pivot, t['origin'])]
            continue
        d = delta.get(parent, (0.0, 0.0, 0.0))        # keep it where it sits relative to its parent
        delta[name] = d
        B.bone(name, parent, [round(a + b, 4) for a, b in zip(t['origin'], d)], t['rotation'])
        EMPTY.add(name)
