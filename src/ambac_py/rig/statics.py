"""Statics of a posed RigModel, engine-neutral (numpy only): what a still pose asks of the body.

Used by the viewer API's ``check.stand`` and ``check.hold`` (spec/viewer_api.md 4.19-4.20).

* ``forward``: world position / rotation of every simulated bone and the world CoM of every segment.
* ``stand``: put the posed body on the floor (lowest collision point at y = floor) and ask whether the
  whole-body CoM lies over the support polygon (convex hull of the collision points that touch the
  floor). ``margin`` > 0 is the distance inside the polygon [m], < 0 how far outside.
* ``hold``: joint torque that gravity asks for to keep the pose still, with the hips held (the
  model's root), against each joint's torque limit. This is what a figure stand or a hand would
  have to take over when the ratio is above 1. With the hips held, the legs carry only themselves:
  standing on the legs is ``stand``'s question, not this one.

The collision shapes are the same capsules as the MuJoCo model (``mjcf._capsule``), so a pose that
``stand`` calls supported also rests on those points in the engine.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import units as u
from .mjcf import _capsule, heel

_E = np.eye(3)


@dataclass
class Posed:
    P: dict          # bone -> world position of the bone origin [m]
    W: dict          # bone -> world rotation (3x3)
    com: dict        # bone -> world CoM of its segment [m]
    com_total: np.ndarray
    mass: float


def forward(rig, q: dict, root_pos=None, root_rot=None) -> Posed:
    """Forward kinematics for joint angles q ({joint name: rad}).

    The root (hips) is at its rest place unless root_pos [m] / root_rot (3x3) are given."""
    Wd = rig.world_rotations(q, root_rot)
    P = {}
    for nm in rig.sim:
        b = rig.bones[nm]
        if b.sim_parent is None:
            P[nm] = np.asarray(b.P, float) if root_pos is None else np.asarray(root_pos, float)
            continue
        pb = rig.bones[b.sim_parent]
        D = Wd[b.sim_parent] @ pb.W.T                 # how far the parent has turned from rest
        P[nm] = P[b.sim_parent] + D @ (b.P - pb.P)
    com, msum, c = {}, 0.0, np.zeros(3)
    for nm, s in rig.segments.items():
        com[nm] = P[nm] + Wd[nm] @ s.com
        msum += s.mass
        c += s.mass * com[nm]
    return Posed(P, {k: Wd[k] for k in rig.sim}, com, c / msum, msum)


def contact_points(rig, posed: Posed) -> list:
    """Lowest point (world) of every collision capsule end and heel sphere, with its radius: [(point, radius, bone)]."""
    hscale = rig.height / 1.7
    out = []
    for nm, s in rig.segments.items():
        r, a, b = _capsule(rig, s, hscale)
        if r <= 0:
            continue
        ends = [(s.com, r)] if s.kind == "head" else [(a, r), (b, r)]
        if s.kind == "foot":
            rh, ch = heel(rig, s, hscale)
            ends.append((ch, rh))
        for e, re in ends:
            p = posed.P[nm] + posed.W[nm] @ e
            out.append((p - np.array([0.0, re, 0.0]), re, nm))
    return out


def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2D points, monotone chain."""
    pts = np.unique(np.round(pts, 9), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def _seg_dist(p, a, b):
    d = b - a
    t = 0.0 if not d.any() else float(np.clip((p - a) @ d / (d @ d), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * d)))


def signed_margin(p: np.ndarray, hull: np.ndarray) -> float:
    """Distance from p to the polygon's edge: > 0 inside, < 0 outside (points / segments: always < 0)."""
    n = len(hull)
    if n == 0:
        return -np.inf
    if n == 1:
        return -float(np.linalg.norm(p - hull[0]))
    edges = [(hull[i], hull[(i + 1) % n]) for i in range(n if n > 2 else 1)]
    d = min(_seg_dist(p, a, b) for a, b in edges)
    if n <= 2:
        return -d
    inside = all(_cross2(b - a, p - a) >= 0 for a, b in edges)
    return d if inside else -d


def stand(rig, q: dict, *, floor: float = 0.0, tol: float = 0.01, root_rot=None) -> dict:
    """Can the body, posed with q and set down on the floor, stand without falling over?

    The pose is lowered (or raised) so that its lowest collision point touches y = floor. Points
    within ``tol`` [m] of the floor are the support; the support polygon is their convex hull on the
    floor plane (x, z), widened by each capsule's radius (four points per contact)."""
    posed = forward(rig, q, root_rot=root_rot)
    cps = contact_points(rig, posed)
    low = min(p[1] for p, _, _ in cps)
    shift = floor - low
    sup = [(p, r, nm) for p, r, nm in cps if p[1] - low <= tol]
    flat = [[p[0] + dx, p[2] + dz] for p, r, _ in sup for dx, dz in ((r, 0), (-r, 0), (0, r), (0, -r))]
    hull = _hull(np.array(flat))
    c = posed.com_total + np.array([0.0, shift, 0.0])
    m = signed_margin(np.array([c[0], c[2]]), hull)
    return {"standing": bool(m > 0), "margin": float(m),
            "com": [float(x) for x in c],
            "support": [[float(x), float(floor), float(z)] for x, z in hull],
            "contacts": sorted({nm for _, _, nm in sup}), "lift": float(shift)}


def joint_axes(rig, q: dict, posed: Posed) -> dict:
    """World axis of every joint (the intrinsic x, y, z hinges of each bone, spec 3.3)."""
    out = {}
    for nm in rig.sim:
        b = rig.bones[nm]
        js = rig.joints_of(nm)
        if not js:
            continue
        base = posed.W[nm] @ rig.hinge_rot(nm, q).T     # world rotation before this bone's own hinges
        C = rig.C(nm)
        ang = [q.get(f"{b.humanoid}.{a}", 0.0) for a in "xyz"]
        Rx = R.from_rotvec(ang[0] * _E[0]).as_matrix()
        Ry = R.from_rotvec(ang[1] * _E[1]).as_matrix()
        pre = {"x": _E, "y": Rx, "z": Rx @ Ry}
        for j in js:
            out[j.name] = base @ C.T @ pre[j.axis] @ _E["xyz".index(j.axis)]
    return out


def gravity_torques(rig, q: dict, *, g: float = u.g0) -> dict:
    """Torque each joint needs to hold the pose still against gravity, hips held [N m].

    Sign: the torque the joint motor must apply about its +axis."""
    posed = forward(rig, q)
    axes = joint_axes(rig, q, posed)
    below = {nm: [nm] for nm in rig.sim}                  # segments carried by each bone
    for nm in reversed(rig.sim):
        p = rig.bones[nm].sim_parent
        if p is not None:
            below[p] += below[nm]
    G = np.array([0.0, -g, 0.0])
    out = {}
    for j in rig.joints:
        o = posed.P[j.bone]
        mom = np.zeros(3)
        for k in below[j.bone]:
            s = rig.segments.get(k)
            if s is not None:
                mom += np.cross(posed.com[k] - o, s.mass * G)
        out[j.name] = float(-(mom @ axes[j.name]))
    return out


def hold(rig, q: dict) -> dict:
    """Gravity torque / torque limit for every joint (hips held). Ratio > 1: the joint cannot hold it."""
    tau = gravity_torques(rig, q)
    rows = []
    for j in rig.joints:
        t = tau[j.name]
        rows.append({"name": j.name, "bone": j.bone, "tau": t, "limit": j.torque, "ratio": abs(t) / j.torque})
    rows.sort(key=lambda r: -r["ratio"])
    worst = rows[0] if rows else None
    return {"joints": rows, "worst": worst, "ok": bool(worst is None or worst["ratio"] <= 1.0)}


__all__ = ["Posed", "forward", "contact_points", "signed_margin", "stand", "joint_axes", "gravity_torques", "hold"]
