"""Golden vectors (spec V3): reference inputs and outputs that every implementation must reproduce.

The Python package is the reference. ``build()`` computes the cases from fixed inputs, ``write()`` stores
them as ``spec/golden/<group>.json`` and ``compare()`` checks an implementation against a stored file.
The C++ and Rust ports read the same JSON files and must match within each case's tolerance.

File format (spec v0.1):

    {"spec": "0.1", "group": "...", "generator": "ambac-py <version>", "units": "SI",
     "cases": [{"id": "...", "func": "...", "in": {...}, "out": {...}, "rtol": r, "atol": a}, ...]}

Numbers are JSON numbers written with Python's repr (round-trips exactly); +inf / -inf / nan are written
as the strings "inf", "-inf", "nan". Arrays are lists in joint order; matrices are lists of rows.
A value passes when |got - want| <= atol + rtol |want| (inf must match exactly).

Regenerate only on purpose (python tools/make_golden.py): a changed golden file is a behaviour change and
needs a note in the PR.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import __version__
from . import limits as lim
from . import units as u
from .braking import (
    BrakeJoint,
    braking_angle,
    distance_to_end,
    l1_assess,
    l2_allocate,
    lookahead,
    per_joint_brake,
)
from .engine.contract import reference_arm
from .engine.dummy import DummyEngine

SPEC_VERSION = "0.1"

# tolerances (spec doc 6.1)
TOL_ANALYTIC = {"rtol": 1e-15, "atol": 0.0}      # closed-form arithmetic (sqrt is correctly rounded)
TOL_TRIG = {"rtol": 1e-12, "atol": 1e-14}        # uses sin / cos / linear solves
TOL_L2 = {"rtol": 1e-9, "atol": 1e-9}            # bounded least squares (iterative)
TOL_LOOKAHEAD = {"rtol": 0.0, "atol": 1e-6}      # time-stepped prediction [rad]
TOL_TRAJ = {"rtol": 0.0, "atol": 1e-9}           # RK4 trajectory of the reference arm [rad, rad/s]


# ---- JSON encoding ------------------------------------------------------------------------------
def _enc(x):
    if isinstance(x, dict):
        return {k: _enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_enc(v) for v in x]
    if isinstance(x, np.ndarray):
        return _enc(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    return x


def _dec(x):
    if isinstance(x, dict):
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_dec(v) for v in x]
    if x in ("inf", "-inf", "nan"):
        return float(x)
    return x


# ---- fixed inputs -------------------------------------------------------------------------------
def _arm_joints():
    """BrakeJoints of the 3-link reference arm (ranges and torque limits of a human-like arm)."""
    return [BrakeJoint("shoulder", -90 * u.deg, 150 * u.deg, 60.0, 60.0),
            BrakeJoint("elbow", 0.0, 145 * u.deg, 35.0, 35.0, wn=60.0),
            BrakeJoint("wrist", -70 * u.deg, 80 * u.deg, 8.0, 8.0, fuse=True)]


def _arm_states():
    """(q, v) of the reference arm, chosen so that every layer appears at least once.

    slow: all control. near: a fast swing toward the ends (L1 and L2 disagree). end: ligament + fuse.
    over: past what the end stops are sized for. whip: a still elbow next to a fast shoulder.
    """
    return [("slow", [0.3, 0.8, -0.2], [0.5, -0.4, 0.3]),
            ("near", [2.4, 2.3, 1.2], [8.0, 10.0, 14.0]),
            ("end", [2.5, 2.45, 1.3], [12.0, 14.0, 25.0]),
            ("over", [2.55, 2.5, 1.38], [25.0, 30.0, 40.0]),
            ("whip", [1.0, 0.4, 0.0], [9.0, 0.0, -3.0])]


def _arm_dyn(q, v):
    e = DummyEngine(dt=1e-4)
    e.load(reference_arm(3))
    e.reset({n: (qi, vi) for n, qi, vi in zip(e.names, q, v)})
    return e.mass_matrix(), e.bias()


def _bj(j):
    return {"name": j.name, "lo": j.lo, "hi": j.hi, "tau_pos": j.tau_pos, "tau_neg": j.tau_neg,
            "stroke": j.stroke, "fuse": j.fuse, "wn": j.wn}


# ---- groups ---------------------------------------------------------------------------------------
def _units():
    names = ["m", "cm", "mm", "km", "kg", "g", "s", "ms", "us", "minute", "rad", "deg", "N", "J", "W"]
    return [{"id": "units", "func": "units", "in": {}, "out": {n: getattr(u, n) for n in names}, **TOL_ANALYTIC}]


def _limits():
    cases = []
    grid = [(0.05, 20.0, 0.35, 0.0), (0.12, 35.0, 0.20, 0.02), (0.8, 60.0, 0.10, 0.05), (0.01, 8.0, 0.5, 0.005)]
    for k, (I, tau, s, td) in enumerate(grid):
        w = 3.0 + 2.0 * k
        cases.append({"id": f"omega_c/{k}", "func": "limits.omega_c", "in": {"I": I, "tau": tau, "s": s},
                      "out": {"value": lim.omega_c(I, tau, s)}, **TOL_ANALYTIC})
        cases.append({"id": f"theta_m/{k}", "func": "limits.theta_m", "in": {"w": w, "I": I, "tau": tau, "td": td},
                      "out": {"value": lim.theta_m(w, I, tau, td)}, **TOL_ANALYTIC})
        cases.append({"id": f"stop_reserve/{k}", "func": "limits.stop_reserve",
                      "in": {"w": w, "distance": s, "I": I, "tau": tau, "td": td},
                      "out": {"value": lim.stop_reserve(w, s, I, tau, td)}, **TOL_ANALYTIC})
    return cases


def _braking_scalar():
    q = np.array([0.1, -1.2, 1.5, 0.0])
    v = np.array([2.0, -3.0, -0.5, 0.0])
    lo, hi = np.array([-1.5] * 4), np.array([1.6] * 4)
    w = np.array([5.0, 10.0, 0.0, 20.0])
    I = np.array([0.1, 0.05, 0.2, 0.01])
    tau = np.array([20.0, 8.0, 30.0, 5.0])
    wn = np.array([np.inf, 60.0, 30.0, 100.0])
    return [{"id": "distance_to_end", "func": "braking.distance_to_end",
             "in": {"q": q, "v": v, "lo": lo, "hi": hi}, "out": {"value": distance_to_end(q, v, lo, hi)},
             **TOL_ANALYTIC},
            {"id": "braking_angle", "func": "braking.braking_angle",
             "in": {"w": w, "I": I, "tau": tau, "td": 0.02, "wn": wn},
             "out": {"value": braking_angle(w, I, tau, 0.02, wn)}, **TOL_ANALYTIC}]


def _arm():
    joints = _arm_joints()
    js = [_bj(j) for j in joints]
    cases = []
    for name, q, v in _arm_states():
        M, h = _arm_dyn(q, v)
        cases.append({"id": f"dummy_dynamics/{name}", "func": "dummy.reference_arm3.dynamics",
                      "in": {"q": q, "v": v}, "out": {"M": M, "h": h}, **TOL_TRIG})
        base = {"joints": js, "q": q, "v": v, "M": M, "h": h}
        r1 = l1_assess(joints, q, v, np.diag(M), h, td=0.02)
        cases.append({"id": f"l1_assess/{name}", "func": "braking.l1_assess", "in": {**base, "td": 0.02},
                      "out": {"dist": r1.dist, "theta_m": r1.theta_m, "reserve": r1.reserve,
                              "v_entry": r1.v_entry, "cap": r1.cap, "layer": r1.layer}, **TOL_TRIG})
        cases.append({"id": f"per_joint_brake/{name}", "func": "braking.per_joint_brake", "in": {**base, "tc": 0.01},
                      "out": {"tau": per_joint_brake(joints, v, M, h, tc=0.01)}, **TOL_TRIG})
        r2 = l2_allocate(joints, q, v, M, h, tc=0.01)
        cases.append({"id": f"l2_allocate/{name}", "func": "braking.l2_allocate", "in": {**base, "tc": 0.01},
                      "out": {"tau": r2.tau, "acc": r2.acc, "stop_dist": r2.stop_dist, "v_entry": r2.v_entry,
                              "layer": r2.layer}, **TOL_L2})
        r3 = lookahead(joints, q, v, M, h, policy="per_joint", td=0.02, horizon=0.3, dt=1e-3, tc=0.01)
        cases.append({"id": f"lookahead/{name}", "func": "braking.lookahead",
                      "in": {**base, "policy": "per_joint", "td": 0.02, "horizon": 0.3, "dt": 1e-3, "tc": 0.01},
                      "out": {"pen_max": r3.pen_max, "over": r3.over}, **TOL_LOOKAHEAD})
    return cases


def _trajectory():
    e = DummyEngine(dt=1e-4)
    e.load(reference_arm(3))
    init = {"shoulder": (0.6, 0.0), "elbow": (0.3, 1.0), "wrist": (-0.2, 0.0)}
    e.reset(init)
    tau = [1.5, -0.5, 0.1]
    e.apply(dict(zip(e.names, tau)))
    out = {"t": [], "q": [], "qd": []}
    for _ in range(5):
        s = e.step(400)                 # 5 x 40 ms
        out["t"].append(s.t)
        out["q"].append(s.q)
        out["qd"].append(s.qd)
    return [{"id": "dummy_trajectory", "func": "dummy.reference_arm3.step",
             "in": {"dt": 1e-4, "initial": init, "tau": tau, "steps": [400] * 5, "integrator": "RK4"},
             "out": out, **TOL_TRAJ}]


GROUPS = {"units": _units, "limits": _limits, "braking_scalar": _braking_scalar, "arm3": _arm,
          "dummy_trajectory": _trajectory}


def build(group: str) -> dict:
    return {"spec": SPEC_VERSION, "group": group, "generator": f"ambac-py {__version__}", "units": "SI",
            "cases": _enc(GROUPS[group]())}


def write(directory) -> list:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for g in GROUPS:
        p = d / f"{g}.json"
        p.write_text(json.dumps(build(g), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(p)
    return paths


def load(path) -> dict:
    return _dec(json.loads(Path(path).read_text(encoding="utf-8")))


def _close(got, want, rtol, atol, where, bad):
    if isinstance(want, dict):
        for k in want:
            _close(got[k], want[k], rtol, atol, f"{where}.{k}", bad)
    elif isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            bad.append(f"{where}: shape {got!r} vs {want!r}")
            return
        for i, (g, w) in enumerate(zip(got, want)):
            _close(g, w, rtol, atol, f"{where}[{i}]", bad)
    elif isinstance(want, (bool, str)) or want is None:
        if got != want:
            bad.append(f"{where}: {got!r} != {want!r}")
    else:
        if math.isinf(want) or math.isnan(want):
            if not (got == want or (math.isnan(want) and math.isnan(got))):
                bad.append(f"{where}: {got!r} != {want!r}")
        elif not abs(got - want) <= atol + rtol * abs(want):
            bad.append(f"{where}: {got!r} vs {want!r} (diff {abs(got - want):.3g})")


def compare(path) -> list:
    """Recompute every case of a stored golden file with this package; return the mismatches (empty = pass)."""
    stored = load(path)
    fresh = _dec(build(stored["group"]))
    bad = []
    if stored["spec"] != SPEC_VERSION:
        bad.append(f"spec version {stored['spec']} != {SPEC_VERSION}")
    want_ids = [c["id"] for c in stored["cases"]]
    got = {c["id"]: c for c in fresh["cases"]}
    for c in stored["cases"]:
        if c["id"] not in got:
            bad.append(f"{c['id']}: missing")
            continue
        _close(got[c["id"]]["in"], c["in"], 0.0, 0.0, f"{c['id']}.in", bad)
        _close(got[c["id"]]["out"], c["out"], c["rtol"], c["atol"], f"{c['id']}.out", bad)
    extra = set(got) - set(want_ids)
    if extra:
        bad.append(f"cases not in the stored file: {sorted(extra)}")
    return bad
