"""A synthetic T-pose humanoid skeleton for tests and for trying the server without a model file."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

# world rest positions [m] of the left / centre bones, facing +Z, T pose (about 1.75 m)
_POS = {
    "hips": (0, 0.95, 0), "spine": (0, 1.05, 0), "chest": (0, 1.20, 0), "upperChest": (0, 1.33, 0),
    "neck": (0, 1.45, 0), "head": (0, 1.55, 0),
    "leftShoulder": (0.03, 1.40, 0), "leftUpperArm": (0.17, 1.40, 0), "leftLowerArm": (0.45, 1.40, 0),
    "leftHand": (0.71, 1.40, 0),
    "leftUpperLeg": (0.09, 0.90, 0), "leftLowerLeg": (0.09, 0.50, 0), "leftFoot": (0.09, 0.08, 0),
    "leftToes": (0.09, 0.01, 0.13),
}
_PARENT = {"spine": "hips", "chest": "spine", "upperChest": "chest", "neck": "upperChest", "head": "neck",
           "Shoulder": "upperChest", "UpperArm": "Shoulder", "LowerArm": "UpperArm", "Hand": "ForeArmTwist",
           "ForeArmTwist": "LowerArm", "HandIndex1": "Hand",
           "UpperLeg": "hips", "LowerLeg": "UpperLeg", "Foot": "LowerLeg", "Toes": "Foot"}
_MIXAMO = {"hips": "Hips", "spine": "Spine", "chest": "Spine1", "upperChest": "Spine2", "neck": "Neck",
           "head": "Head", "Shoulder": "Shoulder", "UpperArm": "Arm", "LowerArm": "ForeArm", "Hand": "Hand",
           "UpperLeg": "UpLeg", "LowerLeg": "Leg", "Foot": "Foot", "Toes": "ToeBase",
           "ForeArmTwist": "ForeArmTwist", "HandIndex1": "HandIndex1"}


def _world():
    P = {}
    for k, v in _POS.items():
        P[k] = np.array(v, float)
        if k.startswith("left"):
            P["right" + k[4:]] = np.array([-v[0], v[1], v[2]], float)
    for s in ("left", "right"):
        P[s + "ForeArmTwist"] = 0.5 * (P[s + "LowerArm"] + P[s + "Hand"])
        P[s + "HandIndex1"] = P[s + "Hand"] + np.array([0.09 if s == "left" else -0.09, 0, 0.02])
    return P


def t_pose_skeleton(*, names: str = "vrm", unit_scale: float = 1.0, facing: str = "+z", twist: bool = False,
                    tag_humanoid: bool = False, seed: int = 0) -> dict:
    """Skeleton dict (spec 3.2).

    names        : "vrm" (bone names = humanoid names, with extras) or "mixamo" ("mixamorig:LeftArm" ...)
    unit_scale   : file unit in metres (0.01 = centimetres; the numbers are scaled accordingly)
    facing       : "+z" or "-z" (VRM 0.x style, the whole body turned 180 degrees)
    twist        : random rest rotations on every bone (world positions unchanged), as many rigs have
    tag_humanoid : fill the "humanoid" field (otherwise the backend guesses from the names)
    """
    rng = np.random.default_rng(seed)
    P = _world()
    turn = np.eye(3) if facing == "+z" else R.from_euler("y", 180, degrees=True).as_matrix()
    P = {k: turn @ v for k, v in P.items()}

    def key(h):
        for s in ("left", "right"):
            if h.startswith(s):
                return h[len(s):], s
        return h, ""

    def bone_name(h):
        k, s = key(h)
        if names == "mixamo":
            return "mixamorig:" + s.capitalize() + _MIXAMO[k]
        return h

    def parent_of(h):
        k, s = key(h)
        p = _PARENT.get(k)
        if p is None:
            return None
        return (s + p) if p[0].isupper() else p

    order = ["hips", "spine", "chest", "upperChest", "neck", "head"]
    for s in ("left", "right"):
        order += [s + x for x in ("Shoulder", "UpperArm", "LowerArm", "ForeArmTwist", "Hand", "HandIndex1",
                                  "UpperLeg", "LowerLeg", "Foot", "Toes")]
    W = {h: (R.random(random_state=rng).as_matrix() if twist else np.eye(3)) for h in order}
    W_arm = turn
    bones = [{"name": "Armature", "parent": None, "t": [0.0, 0.0, 0.0],
              "r": list(R.from_matrix(W_arm).as_quat()), "s": [1.0, 1.0, 1.0], "humanoid": None}]
    for h in order:
        p = parent_of(h)
        Wp, Pp = (W_arm, np.zeros(3)) if p is None else (W[p], P[p])
        t = Wp.T @ (P[h] - Pp) / unit_scale
        r = R.from_matrix(Wp.T @ W[h]).as_quat()
        k, _ = key(h)
        is_h = k not in ("ForeArmTwist", "HandIndex1")
        bones.append({"name": bone_name(h), "parent": "Armature" if p is None else bone_name(p),
                      "t": [float(x) for x in t], "r": [float(x) for x in r], "s": [1.0, 1.0, 1.0],
                      "humanoid": h if (tag_humanoid and is_h) else None})
    return {"name": f"t_pose_{names}", "unit_scale": unit_scale, "facing": facing, "bones": bones}
