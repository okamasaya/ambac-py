"""Rig: a rigged 3D character (glTF / VRM / skeleton JSON) -> engine-neutral rigid-body humanoid.

    sk = rig.load_skeleton("model.vrm")          # or a skeleton dict from the viewer (spec 3.2)
    model = rig.build(sk, total_mass=60.0)       # RigModel: segments, joints, ranges
    xml = rig.to_mjcf(model)                     # MuJoCo; other engines get their own writer
"""
from __future__ import annotations

from .gltf import GltfError, load_skeleton
from .humanoid import BONES, OPTIONAL, REQUIRED, guess
from .mjcf import to_body, to_mjcf
from .model import RigError, RigModel, build
from .testmodel import t_pose_skeleton

__all__ = ["GltfError", "load_skeleton", "BONES", "OPTIONAL", "REQUIRED", "guess", "to_body", "to_mjcf",
           "RigError", "RigModel", "build", "t_pose_skeleton"]
