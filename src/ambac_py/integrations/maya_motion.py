"""Recorded robot motion (an ``ambac-motion`` JSON file, written by simulation_AMBAC's ROS 2 recorder) -> Maya keyframes.

    top, info = import_motion(cmds, "C:/tmp/yaw90.json", start=1)

builds the robot from simple shapes under one new group and keys every frame at the scene's frame rate:
the base's translate and rotate, and one rotate channel per joint. Nothing already in the scene is changed,
except that the playback range grows to hold the motion. Like maya.py, everything goes through ``cmds``,
so this module imports without Maya. The file format is described in simulation_AMBAC docs/49.
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np

from .maya import angle_scale, fps

FORMAT, VERSION = "ambac-motion", 1
_CM = {"mm": 0.1, "millimeter": 0.1, "cm": 1.0, "centimeter": 1.0, "m": 100.0, "meter": 100.0, "km": 1e5,
       "kilometer": 1e5, "in": 2.54, "inch": 2.54, "ft": 30.48, "foot": 30.48, "yd": 91.44, "yard": 91.44,
       "mi": 160934.4, "mile": 160934.4}
ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")         # Maya's rotateOrder values 0..5: the first letter turns first


# --- quaternions (x, y, z, w) and Euler angles; numpy only, Maya has no scipy ---

def _mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _euler(R, order):
    """Angles about x, y, z [rad] with R = R(last) R(middle) R(first)."""
    i, j, k = ("xyz".index(c) for c in order)
    e = 1.0 if (j - i) % 3 == 1 else -1.0
    a = np.zeros(3)
    a[i] = math.atan2(e * R[k, j], R[k, k])
    a[j] = math.asin(min(1.0, max(-1.0, -e * R[k, i])))
    a[k] = math.atan2(e * R[j, i], R[i, i])
    return a


def euler_curve(quats):
    """(rotateOrder index, N x 3 angles [rad]) for a turning body: the order that stays farthest from gimbal
    lock over the whole motion, and angles that never jump by a full turn between frames."""
    mats = [_matrix(q) for q in quats]
    away = []
    for order in ORDERS:
        i, k = "xyz".index(order[0]), "xyz".index(order[2])
        away.append(min(1.0 - abs(R[k, i]) for R in mats))
    n = int(np.argmax(away))
    order = ORDERS[n]
    i, j, k = ("xyz".index(c) for c in order)
    out = []
    for R in mats:
        a = _euler(R, order)
        if out:
            other = a.copy()                                    # the second solution of the same rotation
            other[i], other[j], other[k] = a[i] + math.pi, math.pi - a[j], a[k] + math.pi
            near = [c - 2 * math.pi * np.round((c - out[-1]) / (2 * math.pi)) for c in (a, other)]
            a = min(near, key=lambda c: np.abs(c - out[-1]).sum())
        out.append(a)
    return n, np.array(out)


def _slerp(t, q, when):
    """Orientation at the times ``when``."""
    q = np.array(q, float)
    q /= np.linalg.norm(q, axis=1)[:, None]
    for n in range(1, len(q)):                                  # q and -q are the same turn: take the short way
        if q[n] @ q[n - 1] < 0:
            q[n] = -q[n]
    out = []
    for w in when:
        n = min(max(int(np.searchsorted(t, w, side="right")) - 1, 0), len(t) - 2)
        s = min(max((w - t[n]) / (t[n + 1] - t[n]), 0.0), 1.0)
        ang = math.acos(min(1.0, float(q[n] @ q[n + 1])))
        c = (1 - s, s) if ang < 1e-6 else (math.sin((1 - s) * ang) / math.sin(ang), math.sin(s * ang) / math.sin(ang))
        v = c[0] * q[n] + c[1] * q[n + 1]
        out.append(v / np.linalg.norm(v))
    return np.array(out)


# --- the file ---

def load(path):
    """Read and check a motion file. Raises ValueError with the reason, before anything is made in the scene."""
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except ValueError as exc:
            raise ValueError(f"{path} is not a JSON file ({exc})") from exc
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError(f"{path} is not an {FORMAT} file (record one with simulation_AMBAC: record_motion)")
    if d.get("version") != VERSION:
        raise ValueError(f"{path}: version {d.get('version')} is not supported (this kit reads version {VERSION})")
    try:
        n, nj = len(d["time"]), len(d["joints"])
        a = {k: np.array(d[k], float).reshape(n, w) for k, w in
             (("time", 1), ("joint_pos", nj), ("base_pos", 3), ("base_quat", 4))}
        seen, joints = set(), []
        for p in d["parts"]:
            if (p["parent"] is not None and p["parent"] not in seen) or p["name"] in seen:
                raise ValueError(f"part {p['name']}: unknown parent or repeated name")
            seen.add(p["name"])
            joints += [p["joint"]["name"]] if p["joint"] else []
            for s in [p, *p["shapes"]]:
                ok = np.isfinite(np.array([*s["pos"], *s["quat"]], float)).all()
                if len(s["pos"]) != 3 or len(s["quat"]) != 4 or not ok or np.linalg.norm(s["quat"]) < 0.5:
                    raise ValueError(f"part {p['name']}: bad position or orientation")
            if any(s["type"] not in ("box", "sphere", "cylinder") for s in p["shapes"]):
                raise ValueError(f"part {p['name']}: unknown shape")
        if any(p["joint"] for p in d["parts"] if p["name"] == d["base"]) or sorted(joints) != sorted(d["joints"]) or (d["base"] is not None and d["base"] not in seen):
            raise ValueError("the joints or the base do not match the parts")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: broken motion file ({exc})") from exc
    if n < 2 or not all(np.isfinite(v).all() for v in a.values()) or (np.diff(a["time"][:, 0]) <= 0).any() \
            or (np.linalg.norm(a["base_quat"], axis=1) < 0.5).any():
        raise ValueError(f"{path}: broken motion file (times must grow and all values be finite)")
    d.update(a, time=a["time"][:, 0])
    return d


def _name(text):
    text = re.sub(r"\W", "_", str(text), flags=re.ASCII)
    return "m" + text if not text or text[0].isdigit() else text


def _axis(axis):
    """(channel, sign, extra turn): a hinge about ``axis`` is ``extra * rotate(channel, sign * angle)``."""
    a = np.array(axis, float) / np.linalg.norm(axis)
    k = int(np.argmax(np.abs(a)))
    if abs(a[k]) > 1 - 1e-9:
        return k, float(np.sign(a[k])), np.array([0.0, 0.0, 0.0, 1.0])
    q = np.array([-a[1], a[0], 0.0, 1.0 + a[2]])                # turns z onto the axis
    return 2, 1.0, q / np.linalg.norm(q)


# --- the scene ---

def import_motion(cmds, path, start=None, name=None):
    """Build the robot and key the motion from frame ``start`` (default: the start of the playback range).
    Returns (top group, info). If anything fails, what was made so far is deleted again."""
    d = load(path)
    made = []
    try:
        return _build(cmds, d, path, start, name, made)
    except Exception:
        for node in made:
            if cmds.objExists(node):
                cmds.delete(node)
        raise


def _build(cmds, d, path, start, name, made):
    rate, unit = fps(cmds), cmds.currentUnit(query=True, linear=True)
    if unit not in _CM:
        raise ValueError(f"unknown Maya length unit {unit!r}")
    m, ang = 100.0 / _CM[unit], 1.0 / angle_scale(cmds)         # metres and radians -> scene units
    first = int(round(cmds.playbackOptions(query=True, minTime=True) if start is None else start))
    frames = range(first, first + int(math.floor(d["time"][-1] * rate + 1e-6)) + 1)
    if len(frames) < 2:
        raise ValueError(f"{path}: the motion is shorter than one frame at {rate:g} fps")
    when = np.array([(f - first) / rate for f in frames])
    stem = _name(name or os.path.splitext(os.path.basename(path))[0])
    top, n = stem, 1
    while cmds.objExists(top):                                  # a second import stands next to the first
        n += 1
        top = f"{stem}_{n}"

    def node(label, parent, pos=(0, 0, 0), quat=(0, 0, 0, 1)):
        want = f"{top}_{_name(label)}" if parent else top
        got = cmds.createNode("transform", name=want, **({"parent": parent} if parent else {}))
        made.append(got)
        if got != want:
            raise ValueError(f"the name {want!r} is already used in the scene; import with another name")
        place(got, pos, quat)
        return got

    def place(target, pos, quat):
        cmds.setAttr(target + ".translate", *(float(v) * m for v in pos), type="double3")
        cmds.setAttr(target + ".rotate", *(float(v) * ang for v in _euler(_matrix(quat), "xyz")), type="double3")

    def key(target, attribute, values):
        for f, v in zip(frames, values):
            cmds.setKeyframe(target, attribute=attribute, time=f, value=float(v),
                             inTangentType="linear", outTangentType="linear")

    root = node(top, None)
    if cmds.upAxis(query=True, axis=True) == "y":               # the file has z up
        cmds.setAttr(root + ".rotate", math.radians(-90.0) * ang, 0.0, 0.0, type="double3")
    groups, keyed, shapes, paint = {}, {}, [], {}
    for p in d["parts"]:
        parent, undo = groups[p["parent"]] if p["parent"] is not None else (root, None)
        base = p["name"] == d["base"]
        pos, quat = ((0, 0, 0), (0, 0, 0, 1)) if base else (np.array(p["pos"], float), np.array(p["quat"], float))
        if undo is not None and not base:                       # the parent hinge's axis was turned onto z
            pos, quat = _matrix(undo) @ pos, _mul(undo, quat)
        turn = None
        if p["joint"]:
            channel, sign, extra = _axis(p["joint"]["axis"])
            quat = _mul(quat, extra)
            turn = _inv(extra) if extra[3] < 1 else None
        g = node(p["name"], root if base else parent, pos, quat)
        if base:
            for c, x in zip("XYZ", d["base_pos"].T):
                key(g, "translate" + c, np.interp(when, d["time"], x) * m)
            order, e = euler_curve(_slerp(d["time"], d["base_quat"], when))
            cmds.setAttr(g + ".rotateOrder", order)
            for c, x in zip("XYZ", e.T):
                key(g, "rotate" + c, x * ang)
        if p["joint"]:
            j = p["joint"]["name"]
            g = node(j if j != p["name"] else j + "_joint", g)
            values = d["joint_pos"][:, d["joints"].index(j)]
            key(g, "rotate" + "XYZ"[channel], np.interp(when, d["time"], values) * sign * ang)
            keyed[j] = f"{g}.rotate{'XYZ'[channel]}"
        groups[p["name"]] = g, turn
        for s in p["shapes"]:
            sp, sq = np.array(s["pos"], float), np.array(s["quat"], float)
            if turn is not None:
                sp, sq = _matrix(turn) @ sp, _mul(turn, sq)
            holder = node(f"{p['name']}_shape{len(shapes) + 1}", g, sp, sq)
            x, y, z = (float(v) * m for v in s["size"])
            if s["type"] == "box":
                mesh = cmds.polyCube(width=x, height=y, depth=z, constructionHistory=False)[0]
            elif s["type"] == "sphere":
                mesh = cmds.polySphere(radius=x / 2, constructionHistory=False)[0]
            else:
                mesh = cmds.polyCylinder(radius=x / 2, height=z, axis=(0, 0, 1), constructionHistory=False)[0]
            made.append(mesh)
            _paint(cmds, mesh, tuple(s["rgba"]), top, paint, made)
            made[made.index(mesh)] = cmds.parent(mesh, holder, relative=True)[0]
            shapes.append(holder)
    lo, hi = (cmds.playbackOptions(query=True, **{k: True}) for k in ("minTime", "maxTime"))
    if frames[-1] > hi or frames[0] < lo:
        a, b = min(lo, frames[0]), max(hi, frames[-1])
        cmds.playbackOptions(animationStartTime=min(a, cmds.playbackOptions(query=True, animationStartTime=True)),
                             animationEndTime=max(b, cmds.playbackOptions(query=True, animationEndTime=True)),
                             minTime=a, maxTime=b)
    cmds.select(clear=True)
    info = dict(top=root, frames=(frames[0], frames[-1]), fps=rate, seconds=float(when[-1]), joints=keyed, shapes=shapes,
                base=groups[d["base"]][0] if d["base"] else None,
                fixed=list(d.get("fixed", ())), scale=m, check=d.get("check", []))
    return root, info


def _paint(cmds, mesh, rgba, top, paint, made):
    if rgba not in paint:
        mat = cmds.shadingNode("lambert", asShader=True, name=f"{top}_colour{len(paint) + 1}")
        made.append(mat)
        cmds.setAttr(mat + ".color", *(float(c) for c in rgba[:3]), type="double3")
        cmds.setAttr(mat + ".transparency", *[1.0 - float(rgba[3])] * 3, type="double3")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=mat + "SG")
        made.append(group)
        cmds.connectAttr(mat + ".outColor", group + ".surfaceShader", force=True)
        paint[rgba] = group
    cmds.sets(mesh, edit=True, forceElement=paint[rgba])


def summary(info):
    a, b = info["frames"]
    text = [f"{info['top']}: frames {a}-{b} ({info['seconds']:.2f} s at {info['fps']:g} fps)"]
    text += [f"{j}: {plug}" for j, plug in info["joints"].items()]
    if info["fixed"]:
        text.append("not recorded, kept still: " + ", ".join(info["fixed"]))
    return "\n".join(text)


def verify(cmds, info):
    """Largest distance [mm] between the shapes in the scene and the positions the simulator itself computed
    (stored in the file at a few whole seconds). Moves the time slider and puts it back."""
    was, worst, z_up = cmds.currentTime(query=True), 0.0, cmds.upAxis(query=True, axis=True) == "z"
    done = 0
    try:
        for c in info["check"]:
            if c["time"] > info["seconds"] + 1e-6:
                continue
            cmds.currentTime(info["frames"][0] + c["time"] * info["fps"])
            for node, want in zip(info["shapes"], c["shape_pos"]):
                x, y, z = (v / info["scale"] for v in cmds.xform(node, query=True, worldSpace=True, translation=True))
                got = (x, y, z) if z_up else (x, -z, y)
                worst = max(worst, math.dist(got, want) * 1000)
                done += 1
    finally:
        cmds.currentTime(was)
    if not done:
        raise ValueError("the motion file has no positions to check against")
    return worst
