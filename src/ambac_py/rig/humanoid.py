"""Humanoid bones (VRM names), default ranges of motion, torque limits and name guessing.

Axes are the body frame of the character in its rest pose (spec/viewer_api.md 3.3):
+X = the character's left, +Y = up, +Z = the character's front. Angles are about those axes,
right-handed. Rest pose = T pose with palms down (VRM standard).

The ranges are common adult reference values put onto these axes for a T pose; they are a starting
point, not measurements. The right side mirrors the left (x kept, y and z negated).
"""
from __future__ import annotations

import re

import numpy as np

REQUIRED = ("hips", "spine", "head",
            "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand",
            "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot")
OPTIONAL = ("chest", "upperChest", "neck", "leftShoulder", "rightShoulder", "leftToes", "rightToes")
BONES = REQUIRED + OPTIONAL

# ---- ranges of motion, degrees, left side / centre -------------------------------------------------
_ROM_DEG = {
    "spine":      {"x": (-25, 45), "y": (-30, 30), "z": (-25, 25)},
    "chest":      {"x": (-15, 30), "y": (-20, 20), "z": (-15, 15)},
    "upperChest": {"x": (-15, 30), "y": (-20, 20), "z": (-15, 15)},
    "neck":       {"x": (-50, 60), "y": (-70, 70), "z": (-40, 40)},
    "head":       {"x": (-20, 30), "y": (-20, 20), "z": (-15, 15)},
    "Shoulder":   {"y": (-15, 15), "z": (-20, 20)},
    "UpperArm":   {"x": (-90, 90), "y": (-130, 45), "z": (-90, 90)},
    "LowerArm":   {"x": (-80, 80), "y": (-145, 0)},
    "Hand":       {"y": (-30, 30), "z": (-80, 70)},
    "UpperLeg":   {"x": (-120, 30), "y": (-40, 40), "z": (-30, 45)},
    "LowerLeg":   {"x": (0, 145)},
    "Foot":       {"x": (-20, 50), "y": (-15, 15), "z": (-25, 25)},
    "Toes":       {"x": (-60, 30)},
}

# torque limits [N m] for a 70 kg body (provisional, scaled by total mass / 70)
_TORQUE_70 = {"spine": 150, "chest": 100, "upperChest": 60, "neck": 40, "head": 20, "Shoulder": 60,
              "UpperArm": 70, "LowerArm": 50, "Hand": 15, "UpperLeg": 200, "LowerLeg": 200, "Foot": 120,
              "Toes": 20}
SPEED_DEFAULT = 12.0   # rad/s, provisional


def _key(bone: str) -> tuple[str, str | None]:
    for side in ("left", "right"):
        if bone.startswith(side):
            return bone[len(side):], side
    return bone, None


def default_rom(bone: str) -> dict[str, tuple[float, float]]:
    """{axis: (lo, hi)} in rad for a humanoid bone ({} for hips: it is the root)."""
    k, side = _key(bone)
    out = {}
    for ax, (lo, hi) in _ROM_DEG.get(k, {}).items():
        lo, hi = np.radians(lo), np.radians(hi)
        if side == "right" and ax in ("y", "z"):
            lo, hi = -hi, -lo
        out[ax] = (float(lo), float(hi))
    return out


def default_torque(bone: str, total_mass: float) -> float:
    k, _ = _key(bone)
    return float(_TORQUE_70[k] * total_mass / 70.0)


# ---- segment of each bone -----------------------------------------------------------------------
# bone -> (de Leva segment, the bone the segment points to (candidates), fallback direction in body frame)
SEGMENT_OF = {
    "hips": ("lower_trunk", ("spine",), (0, 1, 0)),
    "spine": ("mid_trunk", ("chest", "upperChest", "neck", "head"), (0, 1, 0)),
    "chest": ("upper_trunk", ("upperChest", "neck", "head"), (0, 1, 0)),
    "head": ("head", (), (0, 1, 0)),
    "UpperArm": ("upper_arm", ("LowerArm",), None),
    "LowerArm": ("forearm", ("Hand",), None),
    "Hand": ("hand", (), None),
    "UpperLeg": ("thigh", ("LowerLeg",), (0, -1, 0)),
    "LowerLeg": ("shank", ("Foot",), (0, -1, 0)),
    "Foot": ("foot", ("Toes",), (0, 0, 1)),
}


def segment_of(bone: str):
    """(de Leva segment, child bone candidates with the side prefix, fallback direction) or None."""
    k, side = _key(bone)
    if k not in SEGMENT_OF:
        return None
    seg, kids, fb = SEGMENT_OF[k]
    pre = side or ""
    return seg, tuple(pre + c if side else c for c in kids), fb


# ---- name guessing ------------------------------------------------------------------------------
_ALIASES = {
    "hips": ("hips", "hip", "pelvis"),
    "spine": ("spine", "spine0", "spine00", "spine01"),
    "chest": ("chest", "spine1", "spine02"),
    "upperChest": ("upperchest", "spine2", "spine03"),
    "neck": ("neck",),
    "head": ("head",),
    "Shoulder": ("shoulder", "clavicle", "collar", "collarbone"),
    "UpperArm": ("upperarm", "arm", "uparm"),
    "LowerArm": ("lowerarm", "forearm", "elbow"),
    "Hand": ("hand", "wrist"),
    "UpperLeg": ("upperleg", "upleg", "thigh"),
    "LowerLeg": ("lowerleg", "leg", "calf", "shin", "knee"),
    "Foot": ("foot", "ankle"),
    "Toes": ("toes", "toe", "toebase"),
}
_LOOKUP = {a: k for k, al in _ALIASES.items() for a in al}
_DROP = {"mixamorig", "j", "bip", "c", "def", "bone", "b", "jnt", "joint"}


def _tokens(name: str) -> list[str]:
    name = name.split(":")[-1].split("|")[-1]
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if t]


def guess(name: str) -> str | None:
    """Humanoid bone name for a bone name such as 'mixamorig:LeftArm', 'J_Bip_L_UpperArm', 'UpperArm_R'."""
    toks = _tokens(name)
    side = None
    rest = []
    for t in toks:
        if t in ("left", "l") and side is None:
            side = "left"
        elif t in ("right", "r") and side is None:
            side = "right"
        elif t not in _DROP:
            rest.append(t)
    base = "".join(rest)
    k = _LOOKUP.get(base)
    if k is None:
        return None
    if k[0].isupper():
        return (side + k) if side else None
    return None if side else k
