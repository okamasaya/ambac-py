"""Check a keyframed motion for joints that could not be stopped in time (no physics engine needed).

For animation tools (the Maya plugin in ``integrations/maya``) and any recorded motion: given the joint
angles at each frame, the speeds come from finite differences and every frame is judged with L1
(``braking.l1_assess``): if the motion were told to stop at that frame, could each joint stop inside its
range with its torque limit and delay, or would it need the end stop (ligament), the fuse, or hit the
hard end?

This is L1 only (each joint on its own, effective inertia given by the user, gravity ignored); it does
not see the whip between joints (docs/36 of simulation_AMBAC). Treat it as a first screen.

Config (JSON or dict), angles in degrees and times in ms for people writing it by hand:

    {"td_ms": 20,
     "joints": {"R_shoulder": {"attr": "rotateZ", "lo_deg": -90, "hi_deg": 150,
                               "torque": 60, "inertia": 0.30},
                "R_elbow":    {"attr": "rotateY", "lo_deg": 0, "hi_deg": 145,
                               "torque": 35, "inertia": 0.08, "fuse": false}}}

torque [N m] can be given as one number or as "torque_pos" / "torque_neg"; inertia [kg m^2] is the
effective inertia of what the joint moves; optional "stroke_deg" (end stop length, default 20),
"wn" (servo bandwidth, rad/s), "fuse" (true: a replaceable part that may slip).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import units as u
from .braking import LAYERS, BrakeJoint, l1_assess

_RANK = {k: i for i, k in enumerate(LAYERS)}       # control < ligament < fuse < over


@dataclass
class MotionJoint:
    brake: BrakeJoint
    inertia: float               # kg m^2
    attr: str = "rotateX"        # where the angle is read in the animation tool


@dataclass
class MotionConfig:
    joints: list
    td: float = 0.0              # s

    @property
    def names(self):
        return [j.brake.name for j in self.joints]


def load_config(src) -> MotionConfig:
    """Read the config from a dict, a JSON string or a path to a JSON file (degrees and ms, see the module doc)."""
    if isinstance(src, dict):
        cfg = src
    else:
        p = Path(str(src))
        cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(str(src))
    joints = []
    for name, j in cfg["joints"].items():
        tp = float(j.get("torque_pos", j.get("torque", 0.0)))
        tn = float(j.get("torque_neg", j.get("torque", 0.0)))
        bj = BrakeJoint(name, float(j["lo_deg"]) * u.deg, float(j["hi_deg"]) * u.deg, tp, tn,
                        stroke=float(j.get("stroke_deg", 20.0)) * u.deg, fuse=bool(j.get("fuse", False)),
                        wn=None if j.get("wn") is None else float(j["wn"]))
        inertia = float(j["inertia"])
        if not inertia > 0:
            raise ValueError(f"joint {name!r}: inertia must be > 0, got {inertia!r}")
        joints.append(MotionJoint(bj, inertia, str(j.get("attr", "rotateX"))))
    if not joints:
        raise ValueError("the config has no joints")
    return MotionConfig(joints, float(cfg.get("td_ms", 0.0)) * u.ms)


@dataclass
class MotionReport:
    names: list
    t: np.ndarray                # s, per frame
    q: np.ndarray                # rad, (frames, joints)
    v: np.ndarray                # rad/s
    reserve: np.ndarray          # rad, distance to the end minus the stopping angle (< 0: cannot stop inside)
    layer: list                  # per frame, list of layers per joint
    frames: list = field(default_factory=list)   # frame numbers of the animation tool (for the table)

    def worst(self):
        """Per joint: (worst layer, smallest reserve [rad], frame where the reserve is smallest)."""
        out = {}
        for k, n in enumerate(self.names):
            lay = max((row[k] for row in self.layer), key=_RANK.__getitem__)
            i = int(np.argmin(self.reserve[:, k]))
            out[n] = (lay, float(self.reserve[i, k]), self.frames[i] if self.frames else i)
        return out

    def counts(self):
        """Per joint: number of frames in each layer."""
        return {n: {lay: sum(row[k] == lay for row in self.layer) for lay in LAYERS}
                for k, n in enumerate(self.names)}

    def to_csv(self, path) -> Path:
        p = Path(path)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t_s", "joint", "angle_deg", "speed_deg_s", "reserve_deg", "layer"])
            for i in range(len(self.t)):
                fr = self.frames[i] if self.frames else i
                for k, n in enumerate(self.names):
                    w.writerow([fr, f"{self.t[i]:.6g}", n, f"{self.q[i, k] / u.deg:.6g}",
                                f"{self.v[i, k] / u.deg:.6g}", f"{self.reserve[i, k] / u.deg:.6g}", self.layer[i][k]])
        return p

    def summary(self) -> str:
        lines = ["joint: worst layer, smallest reserve [deg] at frame"]
        for n, (lay, r, fr) in self.worst().items():
            lines.append(f"  {n}: {lay}, {r / u.deg:.1f} at {fr}")
        return "\n".join(lines)


def speeds(t, q):
    """Joint speeds from angles by finite differences (spec v0.1, same formula in every language).

    Interior frames: the 3-point derivative for uneven spacing, with h1 = t[i] - t[i-1], h2 = t[i+1] - t[i],
    written with differences of q so that a joint that does not move gets exactly 0 (F193):
        v[i] = (h1^2 (q[i+1] - q[i]) + h2^2 (q[i] - q[i-1])) / (h1 h2 (h1 + h2))
    First and last frame: one-sided, (q[1] - q[0]) / h and (q[-1] - q[-2]) / h.
    """
    t = np.asarray(t, float)
    q = np.asarray(q, float)
    v = np.empty_like(q)
    h = np.diff(t)
    v[0] = (q[1] - q[0]) / h[0]
    v[-1] = (q[-1] - q[-2]) / h[-1]
    if len(t) > 2:
        h1, h2 = h[:-1, None], h[1:, None]
        v[1:-1] = (h1 * h1 * (q[2:] - q[1:-1]) + h2 * h2 * (q[1:-1] - q[:-2])) / (h1 * h2 * (h1 + h2))
    return v


def check_motion(config, t, angles, frames=None) -> MotionReport:
    """Judge every frame of a motion with L1.

    config : MotionConfig (or anything load_config accepts)
    t      : times of the frames [s], increasing
    angles : {joint: angles [rad] per frame} or an array (frames, joints) in config order
    frames : optional frame numbers to show in the table
    """
    cfg = config if isinstance(config, MotionConfig) else load_config(config)
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("t must be at least 2 increasing times")
    if isinstance(angles, dict):
        q = np.stack([np.asarray(angles[n], float) for n in cfg.names], 1)
    else:
        q = np.asarray(angles, float)
    if q.shape != (len(t), len(cfg.joints)):
        raise ValueError(f"angles must be (frames, joints) = {(len(t), len(cfg.joints))}, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("angles contain NaN or inf")
    v = speeds(t, q)
    joints = [j.brake for j in cfg.joints]
    I = np.array([j.inertia for j in cfg.joints])
    res = np.zeros_like(q)
    layers = []
    for i in range(len(t)):
        r = l1_assess(joints, q[i], v[i], I, td=cfg.td)
        res[i] = r.reserve
        layers.append(list(r.layer))
    return MotionReport(cfg.names, t, q, v, res, layers, list(frames) if frames is not None else [])
