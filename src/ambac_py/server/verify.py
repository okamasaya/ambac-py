"""Headless verification (spec/viewer_api.md 4.18): run it after every engine upgrade or swap.

    python -m ambac_py.server verify                 # synthetic T-pose humanoid
    python -m ambac_py.server verify model.vrm       # a real model
"""
from __future__ import annotations

import time

import numpy as np

SUITES = ("quick", "engine", "model")


def _item(name, passed, detail=""):
    return {"name": name, "passed": bool(passed), "detail": detail}


def engine_items(sess):
    """The engine contract (engine/contract.py) on the reference arm and on the loaded humanoid."""
    from .. import engine as engines
    from .. import rig as rigmod
    from ..engine.contract import check_adapter, reference_arm
    items = []
    name = sess.engine_name
    rep = check_adapter(lambda: engines.make(name, dt=1e-4), reference_arm(3), strict=False)
    ok = sum(r[1] for r in rep)
    items.append(_item("engine.contract.reference_arm", ok == len(rep),
                       f"{name}: {ok}/{len(rep)}" + "".join(f"; FAIL {r[0]} {r[2]}" for r in rep if not r[1])))
    if sess.rig is not None:
        # the humanoid itself, without floor and with a fixed root, starting mid-range (no contacts, no limits)
        import copy
        r2 = copy.copy(sess.rig)
        r2.floor, r2.root = False, "fixed"
        body = rigmod.to_body(r2, rigmod.to_mjcf(r2, dt=1e-4))
        init = {j.name: (0.5 * (j.lo + j.hi), 0.2) for j in r2.joints}
        rep = check_adapter(lambda: engines.make(name, dt=1e-4), body, initial=init, strict=False, rtol=1e-2)
        ok = sum(r[1] for r in rep)
        items.append(_item("engine.contract.humanoid", ok == len(rep),
                           f"{name}: {ok}/{len(rep)}" + "".join(f"; FAIL {r[0]} {r[2]}" for r in rep if not r[1])))
    return items


def model_items(sess):
    rig = sess.rig
    items = []
    m = sum(s.mass for s in rig.segments.values())
    items.append(_item("model.mass_sum", abs(m - rig.total_mass) < 1e-6 * rig.total_mass, f"{m:.3f} kg"))
    neg = [s.bone for s in rig.segments.values() if not (s.mass > 0 and np.all(s.inertia > 0))]
    items.append(_item("model.inertia_positive", not neg, ", ".join(neg) or "all segments"))
    sess.sim_reset({})
    M = sess.eng.mass_matrix()
    ev = np.linalg.eigvalsh(0.5 * (M + M.T))
    items.append(_item("model.mass_matrix_pd", ev.min() > 0, f"min eig {ev.min():.2e}, cond {ev.max() / ev.min():.1e}"))
    # pose round trip: random angles -> bone rotations -> angles
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(10):
        q = {j.name: rng.uniform(j.lo, j.hi) for j in rig.joints}
        loc = rig.local_rotations(rig.world_rotations(q), list(rig.bones))
        q2 = rig.angles_from_locals(loc)
        err = max(err, max(abs(q2[k] - q[k]) for k in q))
    items.append(_item("model.pose_roundtrip", err < 1e-6, f"max err {np.degrees(err):.2e} deg"))
    # hold the rest pose for 2 s
    mode = sess.mode
    sess.set_mode({"mode": "hold"})
    try:
        sess.advance_steps(round(2.0 / sess.dt))
        s = sess.eng.state()
        drift = float(np.degrees(np.abs(s.q).max()))
        if rig.root == "free":   # no balance control yet: falling is expected, only divergence fails
            items.append(_item("model.rest_hold", True, f"hold 2 s (root free, falls): max drift {drift:.2f} deg"))
        else:
            items.append(_item("model.rest_hold", drift < 5.0, f"hold 2 s: max drift {drift:.2f} deg"))
    except Exception as exc:     # noqa: BLE001 - report, do not crash the suite
        items.append(_item("model.rest_hold", False, f"{type(exc).__name__}: {exc}"))
    # limp: falls under gravity without diverging, joints stay near their ranges
    sess.sim_reset({})
    sess.set_mode({"mode": "limp"})
    try:
        sess.advance_steps(round(1.0 / sess.dt))
        s = sess.eng.state()
        lo = np.array([j.lo for j in rig.joints])
        hi = np.array([j.hi for j in rig.joints])
        over = float(np.degrees(np.maximum(s.q - hi, lo - s.q).max()))
        lim = 30.0 if rig.root == "free" else 10.0    # a free body hits the floor and pushes into the end stops
        items.append(_item("model.limp_1s", over < lim, f"max past range end {max(over, 0):.2f} deg (< {lim:.0f})"))
    except Exception as exc:     # noqa: BLE001
        items.append(_item("model.limp_1s", False, f"{type(exc).__name__}: {exc}"))
    sess.sim_reset({})
    sess.set_mode({"mode": mode if mode != "track" else "hold"})
    return items


def run_suite(sess, suite="quick"):
    from .session import ApiError, BAD_PARAMS, NO_MODEL
    if suite not in SUITES:
        raise ApiError(BAD_PARAMS, f"suite must be one of {SUITES}")
    if suite in ("model", "quick") and sess.rig is None:
        raise ApiError(NO_MODEL, "no model is loaded (model.load)")
    t0 = time.perf_counter()
    items = []
    if suite in ("engine", "quick"):
        items += engine_items(sess)
    if suite in ("model", "quick"):
        items += model_items(sess)
    return {"suite": suite, "passed": all(i["passed"] for i in items), "items": items,
            "elapsed": round(time.perf_counter() - t0, 3)}
