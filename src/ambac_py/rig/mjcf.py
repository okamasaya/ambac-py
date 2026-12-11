"""RigModel -> MJCF (MuJoCo). The model is written in the glTF world frame: gravity along -Y.

Joint damping is not written here: the session adds it as a passive torque through the engine adapter,
so every engine gets the same damping and the adapter's h stays gravity + Coriolis only.

Only this file knows MuJoCo's format; a MuJoCo upgrade that changes MJCF touches only here and
``ambac_py.engine.mujoco``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import units as u
from ..body import Body, Joint

# collision radius of each segment for a 1.7 m body [m]
_RADIUS = {"lower_trunk": 0.11, "mid_trunk": 0.10, "upper_trunk": 0.11, "head": 0.085, "upper_arm": 0.045,
           "forearm": 0.035, "hand": 0.03, "thigh": 0.07, "shank": 0.05, "foot": 0.035}


def _f(x):
    return " ".join(f"{float(v):.9g}" for v in np.ravel(x))


def _wxyz(Rm):
    x, y, z, w = R.from_matrix(Rm).as_quat()
    return np.array([w, x, y, z])


def _align_z(v):
    """Rotation matrix whose z column is v."""
    v = v / np.linalg.norm(v)
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, v)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(v, x), v])


def _capsule(rig, s, hscale):
    r = _RADIUS.get(s.kind, 0.0) * hscale
    a, b = s.axis * min(r, 0.3 * s.length), s.axis * max(s.length - r, 0.7 * s.length)
    return r, a, b


def heel(rig, s, hscale):
    """Heel sphere of a foot segment: (radius, centre in the bone frame). The foot capsule runs from the
    ankle towards the toes and slopes down, so only its front end reaches the sole; without a heel the
    body stands on its toes and tips backwards (F214). The heel sits 2.5 % of the height behind the
    ankle, with its bottom at the level of the capsule's front end in the rest pose."""
    r, _, b = _capsule(rig, s, hscale)
    bone = rig.bones[s.bone]
    sole_c = bone.P + bone.W @ b                              # front end centre, world (rest)
    back = -rig.F[:, 2] * (0.025 * rig.height)
    up = rig.F[:, 1]
    c = bone.P + back
    c = c - up * ((c - sole_c) @ up)                          # same height as the front end centre
    return r, bone.W.T @ (c - bone.P)


def floor_height(rig) -> float:
    """Floor level [m]: y = 0, lowered if the rest pose's collision shapes reach below it (so the model
    starts touching the floor, not inside it)."""
    hscale = rig.height / 1.7
    low = 0.0
    for nm, s in rig.segments.items():
        r, a, b = _capsule(rig, s, hscale)
        if r <= 0 or s.kind == "head":
            continue
        bone = rig.bones[nm]
        for p in (a, b):
            low = min(low, float((bone.P + bone.W @ p)[1] - r))
    return low


def to_mjcf(rig, dt: float = 1e-3, integrator: str = "implicitfast", gravity: float = u.g0) -> str:
    bones = rig.bones
    kids: dict = {}
    for nm in rig.sim:
        kids.setdefault(bones[nm].sim_parent, []).append(nm)
    hscale = rig.height / 1.7

    def emit(nm, depth):
        b = bones[nm]
        ind = "  " * depth
        if b.sim_parent is None:
            pos, Rl = b.P, b.W
        else:
            pb = bones[b.sim_parent]
            pos, Rl = pb.W.T @ (b.P - pb.P), pb.W.T @ b.W
        s = rig.segments[nm]
        out = [f'{ind}<body name="{nm}" pos="{_f(pos)}" quat="{_f(_wxyz(Rl))}">']
        if b.sim_parent is None and rig.root == "free":
            out.append(f'{ind}  <freejoint name="root"/>')
        for j in rig.joints_of(nm):
            ax = rig.local_axis(nm, j.axis)
            out.append(f'{ind}  <joint name="{j.name}" type="hinge" axis="{_f(ax)}" range="{j.lo:.9g} {j.hi:.9g}" '
                       f'armature="0.005"/>')
        out.append(f'{ind}  <inertial pos="{_f(s.com)}" quat="{_f(_wxyz(_align_z(s.axis)))}" mass="{s.mass:.9g}" '
                   f'diaginertia="{_f(np.maximum(s.inertia, 1e-7))}"/>')
        r = _RADIUS.get(s.kind, 0.0) * hscale
        if r > 0:
            if s.kind == "head":
                out.append(f'{ind}  <geom type="sphere" size="{r:.6g}" pos="{_f(s.com)}" mass="0"/>')
            else:
                _, a, bpt = _capsule(rig, s, hscale)
                out.append(f'{ind}  <geom type="capsule" size="{r:.6g}" fromto="{_f(a)} {_f(bpt)}" mass="0"/>')
                if s.kind == "foot":
                    rh, ch = heel(rig, s, hscale)
                    out.append(f'{ind}  <geom type="sphere" size="{rh:.6g}" pos="{_f(ch)}" mass="0"/>')
        for k in kids.get(nm, []):
            out.append(emit(k, depth + 1))
        out.append(f"{ind}</body>")
        return "\n".join(out)

    floor = (f'    <geom name="floor" type="plane" size="0 0 1" pos="0 {floor_height(rig):.9g} 0" zaxis="0 1 0" '
             f'contype="0" conaffinity="1"/>\n' if rig.floor else "")
    return (f'<mujoco model="{rig.name}">\n'
            f'  <compiler angle="radian" autolimits="true"/>\n'
            f'  <option timestep="{dt:.9g}" gravity="0 {-gravity:.9g} 0" integrator="{integrator}"/>\n'
            f'  <default><geom contype="1" conaffinity="0" friction="1 0.01 0.001"/></default>\n'
            f'  <worldbody>\n{floor}{emit(rig.sim[0], 2)}\n  </worldbody>\n</mujoco>\n')


def to_body(rig, xml: str | None = None) -> Body:
    """The ambac Body that the engine adapters load (joint order = rig.joints)."""
    return Body(rig.name, [Joint(j.name, 0.0, 0.0, lo=j.lo, hi=j.hi) for j in rig.joints], source=xml)
