"""Golden vectors (spec V3): reference inputs and outputs that every implementation must reproduce.

The Python package is the reference. ``build()`` computes the cases from fixed inputs, ``write()`` stores
them as ``spec/golden/<group>.json`` and ``compare()`` evaluates the stored inputs (as read from the file) and
checks the outputs. Engine-dependent quantities (M, h) are stored as inputs of the braking cases, so a
platform whose sin / cos differ in the last bit still feeds the same numbers to them.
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


# ---- evaluation: inputs -> outputs (C++ / Rust implement the same, reading "in" from the file) ----------
def _joints_from(js):
    return [BrakeJoint(**j) for j in js]


def _ev_units(_):
    names = ["m", "cm", "mm", "km", "kg", "g", "s", "ms", "us", "minute", "rad", "deg", "N", "J", "W"]
    return {n: getattr(u, n) for n in names}


def _ev_l1(a):
    r = l1_assess(_joints_from(a["joints"]), a["q"], a["v"], np.diag(np.asarray(a["M"], float)), a["h"], td=a["td"])
    return {"dist": r.dist, "theta_m": r.theta_m, "reserve": r.reserve, "v_entry": r.v_entry, "cap": r.cap,
            "layer": r.layer}


def _ev_l2(a):
    r = l2_allocate(_joints_from(a["joints"]), a["q"], a["v"], a["M"], a["h"], tc=a["tc"])
    return {"tau": r.tau, "acc": r.acc, "stop_dist": r.stop_dist, "v_entry": r.v_entry, "layer": r.layer}


def _ev_lookahead(a):
    r = lookahead(_joints_from(a["joints"]), a["q"], a["v"], a["M"], a["h"], policy=a["policy"], td=a["td"],
                  horizon=a["horizon"], dt=a["dt"], tc=a["tc"])
    return {"pen_max": r.pen_max, "over": r.over}


def _ev_dynamics(a):
    M, h = _arm_dyn(a["q"], a["v"])
    return {"M": M, "h": h}


def _ev_trajectory(a):
    e = DummyEngine(dt=a["dt"])
    e.load(reference_arm(3))
    e.reset({k: tuple(v) for k, v in a["initial"].items()})
    e.apply(dict(zip(e.names, a["tau"])))
    out = {"t": [], "q": [], "qd": []}
    for n in a["steps"]:
        s = e.step(n)
        out["t"].append(s.t)
        out["q"].append(s.q)
        out["qd"].append(s.qd)
    return out


def _ev_motion(a):
    from .motion_check import check_motion, load_config
    cfg = load_config(a["config"])
    r = check_motion(cfg, a["t"], a["q"])
    return {"v": r.v, "reserve": r.reserve, "layer": r.layer}


EVAL = {
    "motion_check.check_motion": _ev_motion,
    "units": _ev_units,
    "limits.omega_c": lambda a: {"value": lim.omega_c(a["I"], a["tau"], a["s"])},
    "limits.theta_m": lambda a: {"value": lim.theta_m(a["w"], a["I"], a["tau"], a["td"])},
    "limits.stop_reserve": lambda a: {"value": lim.stop_reserve(a["w"], a["distance"], a["I"], a["tau"], a["td"])},
    "braking.distance_to_end": lambda a: {"value": distance_to_end(a["q"], a["v"], np.asarray(a["lo"], float),
                                                                   np.asarray(a["hi"], float))},
    "braking.braking_angle": lambda a: {"value": braking_angle(a["w"], np.asarray(a["I"], float),
                                                               np.asarray(a["tau"], float), a["td"], a["wn"])},
    "braking.l1_assess": _ev_l1,
    "braking.per_joint_brake": lambda a: {"tau": per_joint_brake(_joints_from(a["joints"]), a["v"], a["M"], a["h"],
                                                                 tc=a["tc"])},
    "braking.l2_allocate": _ev_l2,
    "braking.lookahead": _ev_lookahead,
    "dummy.reference_arm3.dynamics": _ev_dynamics,
    "dummy.reference_arm3.step": _ev_trajectory,
}


# ---- groups: the fixed inputs ---------------------------------------------------------------------
def _units():
    return [{"id": "units", "func": "units", "in": {}, **TOL_ANALYTIC}]


def _limits():
    cases = []
    grid = [(0.05, 20.0, 0.35, 0.0), (0.12, 35.0, 0.20, 0.02), (0.8, 60.0, 0.10, 0.05), (0.01, 8.0, 0.5, 0.005)]
    for k, (I, tau, s, td) in enumerate(grid):
        w = 3.0 + 2.0 * k
        cases += [{"id": f"omega_c/{k}", "func": "limits.omega_c", "in": {"I": I, "tau": tau, "s": s}, **TOL_ANALYTIC},
                  {"id": f"theta_m/{k}", "func": "limits.theta_m", "in": {"w": w, "I": I, "tau": tau, "td": td},
                   **TOL_ANALYTIC},
                  {"id": f"stop_reserve/{k}", "func": "limits.stop_reserve",
                   "in": {"w": w, "distance": s, "I": I, "tau": tau, "td": td}, **TOL_ANALYTIC}]
    return cases


def _braking_scalar():
    return [{"id": "distance_to_end", "func": "braking.distance_to_end",
             "in": {"q": [0.1, -1.2, 1.5, 0.0], "v": [2.0, -3.0, -0.5, 0.0], "lo": [-1.5] * 4, "hi": [1.6] * 4},
             **TOL_ANALYTIC},
            {"id": "braking_angle", "func": "braking.braking_angle",
             "in": {"w": [5.0, 10.0, 0.0, 20.0], "I": [0.1, 0.05, 0.2, 0.01], "tau": [20.0, 8.0, 30.0, 5.0],
                    "td": 0.02, "wn": [math.inf, 60.0, 30.0, 100.0]}, **TOL_ANALYTIC}]


def _arm():
    js = [_bj(j) for j in _arm_joints()]
    cases = []
    for name, q, v in _arm_states():
        M, h = _arm_dyn(q, v)           # stored as inputs: the braking cases do not depend on the engine
        base = {"joints": js, "q": q, "v": v, "M": M, "h": h}
        cases += [{"id": f"dummy_dynamics/{name}", "func": "dummy.reference_arm3.dynamics", "in": {"q": q, "v": v},
                   **TOL_TRIG},
                  {"id": f"l1_assess/{name}", "func": "braking.l1_assess", "in": {**base, "td": 0.02}, **TOL_TRIG},
                  {"id": f"per_joint_brake/{name}", "func": "braking.per_joint_brake", "in": {**base, "tc": 0.01},
                   **TOL_TRIG},
                  {"id": f"l2_allocate/{name}", "func": "braking.l2_allocate", "in": {**base, "tc": 0.01}, **TOL_L2},
                  {"id": f"lookahead/{name}", "func": "braking.lookahead",
                   "in": {**base, "policy": "per_joint", "td": 0.02, "horizon": 0.3, "dt": 1e-3, "tc": 0.01},
                   **TOL_LOOKAHEAD}]
    return cases


def _trajectory():
    init = {"shoulder": [0.6, 0.0], "elbow": [0.3, 1.0], "wrist": [-0.2, 0.0]}
    return [{"id": "dummy_trajectory", "func": "dummy.reference_arm3.step",
             "in": {"dt": 1e-4, "initial": init, "tau": [1.5, -0.5, 0.1], "steps": [400] * 5, "integrator": "RK4"},
             **TOL_TRAJ}]


def _motion():
    """A keyframed arm swing (uneven frame times on purpose) through all four layers."""
    cfg = {"td_ms": 20, "joints": {
        "shoulder": {"lo_deg": -60, "hi_deg": 170, "torque": 60, "inertia": 0.35},
        "elbow": {"lo_deg": 0, "hi_deg": 145, "torque": 40, "inertia": 0.07},
        "wrist": {"lo_deg": -70, "hi_deg": 80, "torque": 8, "inertia": 0.004, "fuse": True, "wn": 60.0}}}
    t = [0.0, 0.04, 0.08, 0.125, 0.16, 0.2, 0.25, 0.3]
    deg = math.pi / 180
    q = [[(20 + 1500 * x) * deg, (10 + 700 * x) * deg, (-30 + 900 * x) * deg] for x in t]
    q[-1] = [150 * deg, 144 * deg, 79 * deg]
    return [{"id": "motion/swing", "func": "motion_check.check_motion", "in": {"config": cfg, "t": t, "q": q},
             **TOL_TRIG}]


GROUPS = {"units": _units, "limits": _limits, "braking_scalar": _braking_scalar, "arm3": _arm,
          "dummy_trajectory": _trajectory, "motion": _motion}


def _with_out(case):
    """Fill in the outputs from the case's inputs as they are stored (after the JSON round trip)."""
    c = _dec(_enc(case))
    return {**c, "out": _enc(EVAL[c["func"]](c["in"]))}


def build(group: str) -> dict:
    cases = [_enc(_with_out(c)) for c in GROUPS[group]()]
    return {"spec": SPEC_VERSION, "group": group, "generator": f"ambac-py {__version__}", "units": "SI",
            "cases": [{k: c[k] for k in ("id", "func", "in", "out", "rtol", "atol")} for c in cases]}


def write(directory) -> list:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for g in GROUPS:
        p = d / f"{g}.json"
        p.write_text(json.dumps(build(g), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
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
    """Evaluate every case of a stored golden file from its stored inputs; return the mismatches (empty = pass).

    The inputs are taken from the file as they are (as a C++ or Rust port would), so a platform whose
    sin / cos differ in the last bit still sees exactly the same M and h.
    """
    stored = load(path)
    bad = []
    if stored["spec"] != SPEC_VERSION:
        bad.append(f"spec version {stored['spec']} != {SPEC_VERSION}")
    for c in stored["cases"]:
        if c["func"] not in EVAL:
            bad.append(f"{c['id']}: unknown func {c['func']!r}")
            continue
        got = _dec(_enc(EVAL[c["func"]](c["in"])))
        _close(got, c["out"], c["rtol"], c["atol"], f"{c['id']}.out", bad)
    ids = [c["id"] for c in GROUPS.get(stored["group"], list)()]
    if sorted(ids) != sorted(c["id"] for c in stored["cases"]):
        bad.append("the stored cases differ from the generator's list (regenerate on purpose)")
    return bad
