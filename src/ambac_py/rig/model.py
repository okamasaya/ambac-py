"""Skeleton (spec/viewer_api.md 3.2) -> RigModel: an engine-neutral rigid-body humanoid.

Frames: everything is in the glTF world frame (+Y up, metres). ``F`` turns body-frame vectors
(+X left, +Y up, +Z front; spec 3.3) into world vectors (identity for models facing +Z).

Each simulated (humanoid) bone is a rigid segment. Its joints are 1-dof hinges about the body-frame
axes x, y, z (in that order, intrinsic), so the joint rotation of a bone is

    W(bone) = W(sim parent) * Rel_rest * C^T [Rx(qx) Ry(qy) Rz(qz)] C,   C = F^T W_rest(bone)

where Rel_rest is the rest rotation relative to the simulated parent. This is also how MuJoCo
composes several hinges in one body, which the tests check.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import humanoid as H
from .segments import segment

AXES = ("x", "y", "z")
_E = np.eye(3)


class RigError(ValueError):
    def __init__(self, msg, missing=None):
        super().__init__(msg)
        self.missing = list(missing or [])


@dataclass
class RigJoint:
    name: str            # "<humanoid>.<axis>"
    bone: str            # model bone name
    humanoid: str
    axis: str            # "x" | "y" | "z" (body frame)
    lo: float            # rad
    hi: float            # rad
    torque: float        # N m
    speed: float         # rad/s


@dataclass
class Segment:
    bone: str
    humanoid: str
    kind: str            # de Leva segment ("" for bones that carry no mass)
    mass: float
    length: float
    com: np.ndarray      # bone-local, m (rest pose)
    axis: np.ndarray     # bone-local unit vector along the segment
    inertia: np.ndarray  # (transverse, transverse, longitudinal) about the CoM, kg m^2


@dataclass
class RigBone:
    name: str
    parent: str | None       # glTF parent
    humanoid: str | None
    t: np.ndarray            # local rest translation (file units)
    r: np.ndarray            # local rest rotation [x,y,z,w]
    s: np.ndarray
    W: np.ndarray = None     # world rest rotation (3x3)
    P: np.ndarray = None     # world rest position, metres
    A: np.ndarray = None     # world rest affine (4x4, file units, with scale)
    sim_parent: str | None = None   # nearest simulated ancestor (sim bones only)


@dataclass
class RigModel:
    name: str
    unit_scale: float
    F: np.ndarray
    bones: dict                       # name -> RigBone (all bones, parents first)
    sim: list                         # simulated bone names, parents first; sim[0] = hips
    hmap: dict                        # humanoid -> bone name
    segments: dict                    # bone -> Segment
    joints: list                      # RigJoint, in engine order
    total_mass: float
    height: float
    root: str = "fixed"
    floor: bool = True
    warnings: list = field(default_factory=list)

    # ---- lookups --------------------------------------------------------------------------------
    @property
    def joint_names(self) -> tuple:
        return tuple(j.name for j in self.joints)

    def joints_of(self, bone: str) -> list:
        return [j for j in self.joints if j.bone == bone]

    def C(self, bone: str) -> np.ndarray:
        return self.F.T @ self.bones[bone].W

    def rel_rest(self, bone: str) -> np.ndarray:
        b = self.bones[bone]
        if b.sim_parent is None:
            return b.W
        return self.bones[b.sim_parent].W.T @ b.W

    def local_axis(self, bone: str, axis: str) -> np.ndarray:
        """Hinge axis in the bone's own (rest) frame."""
        return self.C(bone).T @ _E[AXES.index(axis)]

    # ---- kinematics -----------------------------------------------------------------------------
    def hinge_rot(self, bone: str, q: dict) -> np.ndarray:
        """Rotation of the bone's joints, in its own frame: C^T Rx Ry Rz C."""
        ang = [q.get(f"{self.bones[bone].humanoid}.{a}", 0.0) for a in AXES]
        E = R.from_euler("XYZ", ang).as_matrix()
        C = self.C(bone)
        return C.T @ E @ C

    def world_rotations(self, q: dict, root_rot: np.ndarray | None = None) -> dict:
        """World rotation of every bone for joint angles q ({joint name: rad})."""
        Wd = {}
        for nm in self.sim:
            b = self.bones[nm]
            if b.sim_parent is None:
                base = b.W if root_rot is None else root_rot
            else:
                base = Wd[b.sim_parent] @ self.rel_rest(nm)
            Wd[nm] = base @ self.hinge_rot(nm, q)
        out = {}
        for nm, b in self.bones.items():
            if nm in Wd:
                out[nm] = Wd[nm]
                continue
            anc = self._sim_ancestor(nm)
            out[nm] = b.W if anc is None else Wd[anc] @ self.bones[anc].W.T @ b.W
        return out

    def _sim_ancestor(self, nm):
        p = self.bones[nm].parent
        while p is not None and p not in self.sim:
            p = self.bones[p].parent
        return p

    def local_rotations(self, Wd: dict, bones=None) -> dict:
        """glTF local rotation [x,y,z,w] of the given bones (default: the simulated ones) from world rotations."""
        out = {}
        for nm in (bones or self.sim):
            b = self.bones[nm]
            Lm = Wd[nm] if b.parent is None else Wd[b.parent].T @ Wd[nm]
            out[nm] = R.from_matrix(Lm).as_quat()
        return out

    def angles_from_locals(self, local: dict, root_rot: np.ndarray | None = None, prev: dict | None = None) -> dict:
        """Joint angles that best reproduce target glTF local rotations ({bone: [x,y,z,w]}).

        Bones not given keep their rest local rotation. Axes a bone does not have are dropped
        (the projection is approximate for bones with fewer than 3 joints). Of the two Euler solutions
        the one that best fits the bone's ranges (then is nearest to ``prev``, the current angles) is used.
        """
        Wt = {}
        hips = self.sim[0]
        for nm, b in self.bones.items():
            L = R.from_quat(local[nm]).as_matrix() if nm in local else R.from_quat(b.r).as_matrix()
            Wt[nm] = L if b.parent is None else Wt[b.parent] @ L
            if nm == hips and root_rot is not None:
                Wt[nm] = root_rot
        q = {}
        for nm in self.sim:
            b = self.bones[nm]
            if b.sim_parent is None:
                continue
            rel_t = Wt[b.sim_parent].T @ Wt[nm]
            D = self.rel_rest(nm).T @ rel_t
            C = self.C(nm)
            with warnings.catch_warnings():   # gimbal lock at y = +-90 deg: scipy sets z = 0, which is fine here
                warnings.simplefilter("ignore", UserWarning)
                eul = R.from_matrix(C @ D @ C.T).as_euler("XYZ")
            ang = _best_euler(eul, self.joints_of(nm),
                              None if prev is None else [prev.get(f"{b.humanoid}.{a}", 0.0) for a in AXES])
            for j in self.joints_of(nm):
                q[j.name] = float(ang[AXES.index(j.axis)])
        return q

    def clamp(self, q: dict) -> dict:
        out = {}
        for j in self.joints:
            if j.name in q:
                out[j.name] = float(min(max(q[j.name], j.lo), j.hi))
        return out

    # ---- summary for the API ---------------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "name": self.name, "height": round(self.height, 4), "total_mass": self.total_mass,
            "mass_source": getattr(self, "mass_source", "table"),
            "root": self.root,
            "bones": [{"name": b.name, "humanoid": b.humanoid, "simulated": b.name in self.sim}
                      for b in self.bones.values()],
            "segments": [{"bone": s.bone, "humanoid": s.humanoid, "mass": s.mass, "length": s.length,
                          "com": [float(x) for x in s.com], "inertia": [float(x) for x in s.inertia]}
                         for s in self.segments.values()],
            "joints": [{"name": j.name, "bone": j.bone, "axis": j.axis, "lo": j.lo, "hi": j.hi,
                        "torque": j.torque, "speed": j.speed} for j in self.joints],
            "warnings": list(self.warnings),
        }


def _apply_mass_props(rig: RigModel, props: dict, density: float, total_mass: float | None) -> None:
    """Masses from the mesh (see build). Bones that are not simulated (fingers, hair, twist bones)
    are folded into their nearest simulated ancestor; simulated bones with no volume get a token
    mass, as the table path does for its small bones."""
    us = rig.unit_scale
    acc = {}                                   # sim bone -> [m, m*c, I about the world origin]
    for nm, pr in props.items():
        if nm not in rig.bones:
            rig.warnings.append(f"mass_props: no bone {nm!r}; ignored")
            continue
        try:
            v = float(pr["volume"]) * us**3
            c = np.asarray(pr["com"], float) * us
            xx, yy, zz, xy, xz, yz = (float(x) for x in pr.get("inertia", (0,) * 6))
        except (KeyError, TypeError, ValueError):
            raise RigError(f"mass_props[{nm!r}] needs volume, com [x,y,z] and inertia (6 numbers)") from None
        if not (np.isfinite(v) and v >= 0 and np.all(np.isfinite(c)) and c.shape == (3,)):
            raise RigError(f"mass_props[{nm!r}]: bad volume or com")
        if v == 0.0:
            continue
        owner = nm
        while owner is not None and owner not in rig.sim:
            owner = rig.bones[owner].parent
        if owner is None:
            rig.warnings.append(f"mass_props: bone {nm!r} is not under the humanoid bones; its volume is left out")
            continue
        m = density * v
        Ic = density * us**5 * np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        I0 = Ic + m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))   # parallel axis to the origin
        a = acc.setdefault(owner, [0.0, np.zeros(3), np.zeros((3, 3))])
        a[0] += m
        a[1] += m * c
        a[2] += I0
    if not acc:
        raise RigError("mass_props: no volume on any humanoid bone")
    total = sum(a[0] for a in acc.values())
    k = 1.0 if total_mass is None else total_mass / total
    for nm, s in rig.segments.items():
        b = rig.bones[nm]
        if nm not in acc:
            s.mass = 1e-3 * total * k / 70.0
            s.com = s.axis * (0.5 * s.length)
            s.inertia = np.array([1e-6, 1e-6, 1e-6])
            s.kind = s.kind or ""
            continue
        m, mc, I0 = acc[nm]
        c = mc / m
        Ic = I0 - m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
        Il = b.W.T @ Ic @ b.W                  # bone-local
        il = float(s.axis @ Il @ s.axis)
        it = max(0.5 * (np.trace(Il) - il), 1e-9)
        s.mass = m * k
        s.com = b.W.T @ (c - b.P)
        s.inertia = np.array([it, it, max(il, 1e-9)]) * k
    msum = sum(s.mass for s in rig.segments.values())
    rig.total_mass = float(msum if total_mass is None else total_mass)
    if total_mass is not None and abs(msum - total_mass) > 1e-9:
        kk = total_mass / msum
        for s in rig.segments.values():
            s.mass *= kk
            s.inertia = s.inertia * kk
    rig.mass_source = "volume"


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _best_euler(ang, joints, prev=None):
    """Pick between the two intrinsic XYZ solutions (x, y, z) and (x+pi, pi-y, z+pi)."""
    alt = _wrap(np.array([ang[0] + np.pi, np.pi - ang[1], ang[2] + np.pi]))
    have = {j.axis: j for j in joints}

    def cost(a):
        viol, lost = 0.0, 0.0
        for i, ax in enumerate(AXES):
            if ax in have:
                j = have[ax]
                viol += max(j.lo - a[i], 0.0) + max(a[i] - j.hi, 0.0)
            else:
                lost += abs(a[i])            # rotation about an axis the bone does not have
        near = 0.0 if prev is None else float(np.sum(np.abs(_wrap(np.asarray(a) - prev))))
        return (round(lost + viol, 9), near)

    return min((np.asarray(ang), alt), key=cost)


def _rot_of(A):
    a = A[:3, :3]
    s = np.linalg.norm(a, axis=0)
    return a / np.where(s > 0, s, 1.0)


def _affine(t, r, s):
    A = np.eye(4)
    A[:3, :3] = R.from_quat(r).as_matrix() * np.asarray(s, float)
    A[:3, 3] = t
    return A


def _facing(f: str) -> np.ndarray:
    if f in ("+z", "auto", None):
        return np.eye(3)
    if f == "-z":
        return R.from_euler("y", 180, degrees=True).as_matrix()
    raise RigError(f"facing must be 'auto', '+z' or '-z', not {f!r}")


def build(skeleton: dict, *, total_mass: float | None = None, sex: str = "male", height: float | None = None,
          root: str = "fixed", floor: bool = True, facing: str = "auto",
          mass_props: dict | None = None, density: float = 1000.0) -> RigModel:
    """Build the RigModel from a skeleton dict (spec 3.2).

    Masses come from the body segment table (de Leva) scaled to total_mass (default 60 kg), or,
    with mass_props (spec 4.5, v0.3), from the model's own volume: {bone: {"volume", "com",
    "inertia"}} measured on the mesh in the skeleton's frame and file units (inertia = the six
    entries xx, yy, zz, xy, xz, yz per unit density, about the bone's own com). Then the total is
    density x volume unless total_mass is given, in which case the masses are scaled to it.
    """
    if mass_props is not None and not isinstance(mass_props, dict):
        raise RigError("mass_props must be an object {bone: {volume, com, inertia}}")
    if total_mass is None and not mass_props:
        total_mass = 60.0
    if total_mass is not None and not (np.isfinite(total_mass) and total_mass > 0):
        raise RigError("total_mass must be > 0")
    if not (np.isfinite(density) and density > 0):
        raise RigError("density must be > 0")
    if root not in ("fixed", "free"):
        raise RigError("root must be 'fixed' or 'free'")
    if facing == "auto":
        facing = skeleton.get("facing", "+z")
    F = _facing(facing)
    us = float(skeleton.get("unit_scale", 1.0) or 1.0)
    warnings = []
    bones: dict[str, RigBone] = {}
    for bd in skeleton.get("bones", []):
        nm = bd["name"]
        if nm in bones:
            raise RigError(f"bone name {nm!r} appears twice")
        p = bd.get("parent")
        if p is not None and p not in bones:
            raise RigError(f"bone {nm!r}: parent {p!r} must come before it")
        vals = [*bd.get("t", (0, 0, 0)), *bd.get("r", (0, 0, 0, 1)), *bd.get("s", (1, 1, 1))]
        if not np.all(np.isfinite(np.asarray(vals, float))):
            raise RigError(f"bone {nm!r}: NaN or inf in its rest transform")
        b = RigBone(nm, p, bd.get("humanoid"), np.asarray(bd.get("t", (0, 0, 0)), float),
                    np.asarray(bd.get("r", (0, 0, 0, 1)), float), np.asarray(bd.get("s", (1, 1, 1)), float))
        b.r = b.r / np.linalg.norm(b.r)
        A = _affine(b.t, b.r, b.s)
        b.A = A if p is None else bones[p].A @ A
        b.W = _rot_of(b.A)
        b.P = us * b.A[:3, 3]
        bones[nm] = b
    if not bones:
        raise RigError("the skeleton has no bones")
    if any(not np.allclose(b.s, b.s[0]) for b in bones.values()):
        warnings.append("non-uniform bone scale is not supported; treated as uniform")

    # humanoid map: given names first, then guesses
    hmap: dict[str, str] = {}
    for b in bones.values():
        if b.humanoid in H.BONES and b.humanoid not in hmap:
            hmap[b.humanoid] = b.name
    for b in bones.values():
        if b.humanoid is None and b.name not in hmap.values():
            g = H.guess(b.name)
            if g is not None and g not in hmap:
                hmap[g] = b.name
    for b in bones.values():
        b.humanoid = None
    for h, nm in hmap.items():
        bones[nm].humanoid = h
    missing = [h for h in H.REQUIRED if h not in hmap]
    if missing:
        raise RigError("humanoid bones missing: " + ", ".join(missing), missing)

    # simulated tree (parents first)
    sim = [nm for nm in bones if bones[nm].humanoid is not None]
    hips = hmap["hips"]
    for nm in sim:
        p = bones[nm].parent
        while p is not None and bones[p].humanoid is None:
            p = bones[p].parent
        bones[nm].sim_parent = p
        if nm != hips:
            a = p
            while a is not None and a != hips:
                a = bones[a].sim_parent
            if a is None:
                raise RigError(f"bone {nm!r} ({bones[nm].humanoid}) is not under the hips bone {hips!r}")
    if bones[hips].sim_parent is not None:
        raise RigError(f"the hips bone {hips!r} has a humanoid ancestor; hips must be the top of the humanoid tree")
    sim.sort(key=lambda n: (n != hips, list(bones).index(n)))

    # height
    def P(h):
        return bones[hmap[h]].P

    up = F[:, 1]
    foot_y = min(P("leftFoot") @ up, P("rightFoot") @ up)
    if height is None:
        height = float((P("head") @ up - foot_y) / 0.841)
        if not height > 0.2:
            raise RigError("could not measure the height from the bones; pass options.height")
    rig = RigModel(skeleton.get("name", "model"), us, F, bones, sim, hmap, {}, [],
                   float(total_mass if total_mass is not None else 60.0), float(height), root, bool(floor), warnings)

    # segments
    for nm in sim:
        h = bones[nm].humanoid
        info = H.segment_of(h)
        seg_kind = info[0] if info else ""
        vec = None
        if info:
            for c in info[1]:
                if c in hmap:
                    vec = P(c) - bones[nm].P
                    break
        if vec is None or np.linalg.norm(vec) < 1e-6:
            vec = _fallback_vec(rig, h, info)
            if info and info[1]:
                warnings.append(f"{h}: no child bone, segment length estimated")
        L = float(np.linalg.norm(vec))
        ax_w = vec / L
        axis = bones[nm].W.T @ ax_w
        rig.segments[nm] = Segment(nm, h, seg_kind, 0.0, L, axis * 0.0, axis, np.zeros(3))

    # masses: de Leva, with missing segments folded into their neighbours
    owner = {"lower_trunk": hmap["hips"], "mid_trunk": hmap["spine"],
             "upper_trunk": hmap.get("chest", hmap.get("upperChest", hmap["spine"])), "head": hmap["head"]}
    if "chest" not in hmap and "upperChest" not in hmap:
        warnings.append("no chest bone: the upper trunk mass is put on the spine")
    for nm in sim:
        h = bones[nm].humanoid
        info = H.segment_of(h)
        if info and info[0] not in owner:
            owner_key = (info[0], h)
            owner[owner_key] = nm
    for key, nm in owner.items():
        kind = key if isinstance(key, str) else key[0]
        mf, cf, rt, rl = segment(sex, kind)
        s = rig.segments[nm]
        m = mf * (total_mass or 60.0)    # with mass_props these are replaced below
        L = s.length if s.kind == kind else _kind_length(rig, kind)
        com = s.axis * (cf * L) if s.kind == kind else bones[nm].W.T @ (up * cf * L)
        It, Il = m * (rt * L) ** 2, m * (rl * L) ** 2
        if s.mass > 0:   # fold: combine with the parallel-axis theorem (approximately, along the axis)
            mt = s.mass + m
            c_new = (s.mass * s.com + m * com) / mt
            d1, d2 = np.linalg.norm(s.com - c_new), np.linalg.norm(com - c_new)
            s.inertia = s.inertia + np.array([It, It, Il]) + np.array(
                [s.mass * d1**2 + m * d2**2] * 2 + [0.0])
            s.mass, s.com = mt, c_new
        else:
            s.kind, s.mass, s.com, s.inertia = kind, m, com, np.array([It, It, Il])
    for s in rig.segments.values():
        if s.mass == 0.0:
            s.mass = 1e-3 * (total_mass or 60.0) / 70.0       # small bones (neck, shoulder, toes, upperChest)
            s.com = s.axis * (0.5 * s.length)
            s.inertia = np.array([1e-6, 1e-6, 1e-6])
    if mass_props:
        _apply_mass_props(rig, mass_props, density, total_mass)
    elif abs(sum(s.mass for s in rig.segments.values()) - total_mass) > 1e-9:
        k = total_mass / sum(s.mass for s in rig.segments.values())
        for s in rig.segments.values():
            s.mass *= k
            s.inertia = s.inertia * k

    # joints
    for nm in sim:
        h = bones[nm].humanoid
        if nm == hips:
            continue
        for ax, (lo, hi) in H.default_rom(h).items():
            rig.joints.append(RigJoint(f"{h}.{ax}", nm, h, ax, lo, hi, H.default_torque(h, rig.total_mass),
                                       H.SPEED_DEFAULT))
    return rig


def _fallback_vec(rig, h, info):
    up = rig.F[:, 1]
    b = rig.bones[rig.hmap[h]]
    if h == "head":
        return up * 0.13 * rig.height
    if h.endswith("Hand"):
        la = rig.hmap.get(h.replace("Hand", "LowerArm"))
        d = b.P - rig.bones[la].P
        return d / np.linalg.norm(d) * 0.108 * rig.height
    if h.endswith("Foot"):
        return rig.F[:, 2] * 0.152 * rig.height * 0.75 - up * 0.039 * rig.height
    if h.endswith("Toes"):
        return rig.F[:, 2] * 0.04 * rig.height
    if info and info[2] is not None:
        return rig.F @ np.asarray(info[2], float) * 0.05 * rig.height
    # bones without a segment (shoulder, neck, upperChest): towards their first simulated child
    for nm in rig.sim:
        if rig.bones[nm].sim_parent == b.name:
            d = rig.bones[nm].P - b.P
            if np.linalg.norm(d) > 1e-6:
                return d
    return up * 0.03 * rig.height


def _kind_length(rig, kind):
    return {"upper_trunk": 0.17, "mid_trunk": 0.12, "lower_trunk": 0.11, "head": 0.13}.get(kind, 0.1) * rig.height
