"""Session: the backend state behind spec/viewer_api.md, without any networking.

The session talks to the physics engine only through ``EngineAdapter`` (engine/base.py), so a new engine
or a new MuJoCo version is a new adapter (and, for a new model format, a new writer next to rig/mjcf.py).
Every method here returns plain JSON-ready values; ``server.ws`` only routes messages to them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .. import __version__, braking, engine as engines, rig as rigmod
from ..rig import statics
from ..rig.mjcf import floor_height

PROTOCOL = "0.4"
MODES = ("limp", "hold", "track")
FIELDS = ("pose", "joints", "checks")
LEVEL = {"control": "ok", "ligament": "warn", "fuse": "warn", "over": "over"}
TOL = float(np.radians(1.0))   # a joint resting on its range end (knee, elbow at rest) is not flagged
_RANK = {"ok": 0, "warn": 1, "over": 2}


class ApiError(Exception):
    """An error with a JSON-RPC code (spec 2.1)."""

    def __init__(self, code: int, message: str, data=None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


NO_MODEL, NO_ENGINE, BAD_FILE, BAD_RIG, DIVERGED, BAD_PARAMS = -32001, -32002, -32003, -32004, -32005, -32602


def _need(params, key, kind=None):
    if key not in params:
        raise ApiError(BAD_PARAMS, f"'{key}' is required")
    v = params[key]
    if kind is not None and not isinstance(v, kind):
        raise ApiError(BAD_PARAMS, f"'{key}' has the wrong type")
    return v


def _quat(v, what):
    a = np.asarray(v, float)
    if a.shape != (4,) or not np.all(np.isfinite(a)) or np.linalg.norm(a) < 1e-9:
        raise ApiError(BAD_PARAMS, f"{what}: a quaternion [x, y, z, w] is needed")
    return a / np.linalg.norm(a)


def _vec3(v, what):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ApiError(BAD_PARAMS, f"{what}: [x, y, z] is needed")
    return a


def engine_table():
    out = []
    try:
        import mujoco
        out.append({"name": "mujoco", "available": True, "version": mujoco.__version__,
                    "capabilities": ["dynamics", "passive", "snapshot", "clone", "contact", "floating_base"]})
    except ImportError:
        out.append({"name": "mujoco", "available": False, "version": None, "capabilities": [],
                    "note": 'pip install "ambac-py[mujoco]"'})
    out.append({"name": "dummy", "available": True, "version": __version__,
                "capabilities": ["dynamics", "passive", "snapshot", "clone"],
                "note": "planar checking engine; cannot run a 3D humanoid"})
    return out


@dataclass
class Clip:
    name: str
    times: np.ndarray
    frames: list            # [{bone: quat}] with every frame filled (missing bones carried forward)
    loop: bool = False

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    def at(self, t: float) -> dict:
        ts = self.times
        if len(ts) == 1:
            return self.frames[0]
        t = ts[0] + (t % self.duration if self.loop and self.duration > 0 else min(t, self.duration))
        k = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
        a = (t - ts[k]) / max(ts[k + 1] - ts[k], 1e-12)
        out = {}
        for b, q0 in self.frames[k].items():
            q1 = self.frames[k + 1].get(b, q0)
            out[b] = Slerp([0.0, 1.0], R.from_quat([q0, q1]))(min(max(a, 0.0), 1.0)).as_quat()
        return out


@dataclass
class Session:
    engine_name: str = "mujoco"
    dt: float = 1e-3
    ctrl_dt: float = 2e-3
    check_delay: float = 0.02
    rig: object = None
    eng: object = None
    mode: str = "hold"
    stiffness: float = 1.0
    fps: float = 60.0
    fields: tuple = ("pose",)
    playing: bool = False
    speed: float = 1.0
    target: np.ndarray = None
    clips: dict = field(default_factory=dict)
    clip: Clip = None
    clip_t0: float = 0.0
    frame: int = 0
    realtime_factor: float = 1.0
    model_id: int = 0
    load_options: dict = field(default_factory=dict)
    skeleton: dict = None

    # ---- server ---------------------------------------------------------------------------------
    def hello(self, params):
        cp = str(params.get("protocol", PROTOCOL))
        if cp.split(".")[0] != PROTOCOL.split(".")[0]:
            raise ApiError(BAD_PARAMS, f"protocol {cp} is not compatible with {PROTOCOL}")
        return {"protocol": PROTOCOL, "server": "ambac_py.server", "server_version": __version__,
                "engines": [e["name"] for e in engine_table() if e["available"]], "engine": self.engine_name}

    # ---- engine ---------------------------------------------------------------------------------
    def engine_list(self, params=None):
        return {"engines": engine_table(), "current": self.engine_name}

    def engine_select(self, params):
        name = _need(params, "engine", str)
        dt = float(params.get("dt", self.dt))
        if not (np.isfinite(dt) and 1e-5 <= dt <= 0.02):
            raise ApiError(BAD_PARAMS, "dt must be between 1e-5 and 0.02 s")
        info = {e["name"]: e for e in engine_table()}
        if name not in info or not info[name]["available"]:
            raise ApiError(NO_ENGINE, f"engine {name!r} is not available", {"engines": list(info)})
        if name == "dummy" and self.rig is not None:
            raise ApiError(NO_ENGINE, "the dummy engine is planar and cannot run a 3D humanoid")
        self.engine_name, self.dt = name, dt
        reloaded = self.rig is not None
        if reloaded:
            self._make_engine()
        return {"engine": name, "dt": dt, "reloaded": reloaded}

    # ---- model ----------------------------------------------------------------------------------
    def model_load(self, params):
        opts = dict(params.get("options") or {})
        if "path" in params:
            try:
                sk = rigmod.load_skeleton(str(params["path"]))
            except (OSError, ValueError) as exc:
                raise ApiError(BAD_FILE, str(exc), {"path": params["path"]}) from None
        elif "skeleton" in params:
            sk = params["skeleton"]
            if not isinstance(sk, dict):
                raise ApiError(BAD_PARAMS, "'skeleton' must be an object")
        else:
            raise ApiError(BAD_PARAMS, "'path' or 'skeleton' is required")
        kw = {k: opts[k] for k in ("total_mass", "sex", "height", "root", "floor", "facing",
                                           "mass_props", "density") if k in opts}
        if kw.get("height") is None:
            kw.pop("height", None)
        try:
            model = rigmod.build(sk, **kw)
        except rigmod.RigError as exc:
            if exc.missing:
                raise ApiError(BAD_RIG, str(exc), {"missing": exc.missing}) from None
            raise ApiError(BAD_PARAMS, str(exc)) from None
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiError(BAD_PARAMS, f"bad skeleton or options: {exc}") from None
        self.rig, self.skeleton, self.load_options = model, sk, kw
        self.model_id += 1
        self._make_engine()
        out = {"model_id": f"m{self.model_id}"}
        out.update(model.summary())
        return out

    def _require(self):
        if self.rig is None:
            raise ApiError(NO_MODEL, "no model is loaded (model.load)")

    def _make_engine(self, keep_state=False):
        prev = self.eng.state() if (keep_state and self.eng is not None) else None
        root = self.eng.root_pose() if (prev is not None and self.eng.has("floating_base")) else None
        xml = rigmod.to_mjcf(self.rig, dt=self.dt)
        body = rigmod.to_body(self.rig, xml)
        if self.engine_name != "mujoco":
            raise ApiError(NO_ENGINE, f"engine {self.engine_name!r} cannot run a 3D humanoid")
        e = engines.make("mujoco", dt=self.dt)
        e.load(body)
        lim = np.array([j.torque for j in self.rig.joints])
        damp = 0.02 * lim
        e.set_passive(lambda q, qd: -damp * qd)        # joint damping (engine-neutral: a passive torque)
        self.eng = e
        self.names = e.names
        self.lim = lim
        self.brake_joints = [braking.BrakeJoint(j.name, j.lo, j.hi, j.torque, j.torque) for j in self.rig.joints]
        self.target = np.zeros(len(self.names))
        self.eng.reset(prev.as_dict() if prev is not None else {})
        if root is not None:
            self._set_root(root[0], root[1])
        self.frame = 0
        self.playing = False

    def model_info(self, params=None):
        self._require()
        out = {"model_id": f"m{self.model_id}"}
        out.update(self.rig.summary())
        return out

    def model_export(self, params):
        self._require()
        fmt = params.get("format", "mjcf")
        if fmt == "mjcf":
            return {"format": "mjcf", "text": rigmod.to_mjcf(self.rig, dt=self.dt)}
        if fmt == "json":
            import json
            return {"format": "json", "text": json.dumps(self.rig.summary(), ensure_ascii=False, indent=1)}
        raise ApiError(BAD_PARAMS, "format must be 'mjcf' or 'json' (URDF is not supported yet)")

    # ---- limits ---------------------------------------------------------------------------------
    def limits_get(self, params=None):
        self._require()
        return {"joints": {j.name: {"lo": j.lo, "hi": j.hi, "torque": j.torque, "speed": j.speed}
                           for j in self.rig.joints}}

    def limits_set(self, params):
        self._require()
        req = _need(params, "joints", dict)
        by = {j.name: j for j in self.rig.joints}
        new = {}
        for nm, v in req.items():
            if nm not in by:
                raise ApiError(BAD_PARAMS, f"unknown joint {nm!r}")
            j = by[nm]
            cur = {"lo": j.lo, "hi": j.hi, "torque": j.torque, "speed": j.speed}
            for k, x in (v or {}).items():
                if k in cur:
                    try:
                        cur[k] = float(x)
                    except (TypeError, ValueError):
                        raise ApiError(BAD_PARAMS, f"{nm}.{k} must be a number") from None
            if not all(np.isfinite(list(cur.values()))) or not cur["lo"] < cur["hi"] \
                    or cur["torque"] <= 0 or cur["speed"] <= 0:
                raise ApiError(BAD_PARAMS, f"{nm}: needs lo < hi, torque > 0, speed > 0 (finite)")
            new[nm] = cur
        for nm, cur in new.items():
            j = by[nm]
            j.lo, j.hi, j.torque, j.speed = cur["lo"], cur["hi"], cur["torque"], cur["speed"]
        target = self.target.copy()
        self._make_engine(keep_state=True)
        self.target = target
        return {"updated": sorted(new)}

    # ---- simulation -----------------------------------------------------------------------------
    def _set_root(self, pos, quat):
        e = self.eng
        if not e.has("floating_base"):
            return
        a = e._free
        e.d.qpos[a: a + 3] = pos
        x, y, z, w = quat
        e.d.qpos[a + 3: a + 7] = [w, x, y, z]

    def sim_reset(self, params=None):
        self._require()
        params = params or {}
        self.eng.reset({})
        pose = (params.get("pose") or {}).get("bones")
        root = params.get("root") or {}
        rr = _quat(root["rot"], "root.rot") if "rot" in root else None
        if pose:
            q = self._angles(pose, rr)
            self.eng.reset({k: (float(v), 0.0) for k, v in q.items()})
            self.target = self._qvec(q)
        else:
            self.target = np.zeros(len(self.names))
        if self.rig.root == "free" and ("pos" in root or rr is not None):
            p0, r0 = self.eng.root_pose()
            self._set_root(_vec3(root["pos"], "root.pos") if "pos" in root else p0, rr if rr is not None else r0)
        self.frame, self.playing, self.clip = 0, False, None
        return {"t": 0.0, "playing": False}

    def _qvec(self, q: dict) -> np.ndarray:
        return np.array([q.get(n, 0.0) for n in self.names])

    def _angles(self, bones: dict, root_rot=None) -> dict:
        local = {}
        for b, v in bones.items():
            if b in self.rig.bones:
                local[b] = _quat(v, f"bones.{b}")
        Rr = None if root_rot is None else R.from_quat(root_rot).as_matrix()
        cur = dict(zip(self.names, self.eng.state().q))
        return self.rig.angles_from_locals(local, Rr, prev=cur)

    def set_mode(self, params):
        self._require()
        mode = _need(params, "mode", str)
        if mode not in MODES:
            raise ApiError(BAD_PARAMS, f"mode must be one of {MODES}")
        st = float(params.get("stiffness", self.stiffness))
        if not (np.isfinite(st) and 0 < st <= 10):
            raise ApiError(BAD_PARAMS, "stiffness must be in (0, 10]")
        self.mode, self.stiffness = mode, st
        if mode == "hold":
            self.target = np.zeros(len(self.names))
        if mode != "track":
            self.clip = None
        return {"mode": mode}

    def pose_target(self, params):
        self._require()
        bones = params.get("bones") or {}
        root = params.get("root") or {}
        rr = _quat(root["rot"], "root.rot") if ("rot" in root and self.rig.root == "fixed") else None
        if bones:
            local = {}
            # bones not sent keep the previous target: start from the target's own pose
            prev = dict(zip(self.names, self.target))
            Wd = self.rig.world_rotations(prev)
            base = self.rig.local_rotations(Wd)
            base.update({b: _quat(v, f"bones.{b}") for b, v in bones.items() if b in self.rig.bones})
            local = base
            Rr = None if rr is None else R.from_quat(rr).as_matrix()
            q = self.rig.angles_from_locals(local, Rr, prev=prev)
            self.target = self._qvec(q)
        self.clip = None
        return {"t": self.t}

    def clip_load(self, params):
        self._require()
        name = str(params.get("name", "clip"))
        frames = _need(params, "frames", list)
        if not frames:
            raise ApiError(BAD_PARAMS, "frames is empty")
        ts, fr, cur = [], [], {}
        for i, f in enumerate(frames):
            try:
                t = float(f["t"])
            except (KeyError, TypeError, ValueError):
                raise ApiError(BAD_PARAMS, f"frames[{i}].t is required") from None
            if ts and not t > ts[-1]:
                raise ApiError(BAD_PARAMS, "frame times must increase")
            for b, v in (f.get("bones") or {}).items():
                if b in self.rig.bones:
                    cur[b] = _quat(v, f"frames[{i}].bones.{b}")
            ts.append(t)
            fr.append(dict(cur))
        # bones that appear late: fill earlier frames with their first value
        for b in cur:
            first = next(f[b] for f in fr if b in f)
            for f in fr:
                f.setdefault(b, first)
        c = Clip(name, np.array(ts), fr, bool(params.get("loop", False)))
        self.clips[name] = c
        return {"name": name, "frames": len(fr), "duration": c.duration}

    def clip_play(self, params):
        self._require()
        name = params.get("name") or (next(iter(self.clips)) if self.clips else None)
        if name not in self.clips:
            raise ApiError(BAD_PARAMS, f"no clip named {name!r} (clip.load first)")
        self.clip, self.clip_t0 = self.clips[name], self.t
        self.mode = "track"
        self.target = self._qvec(self._angles(self.clip.at(0.0)))
        return self.sim_play({"speed": params.get("speed", 1.0)})

    def sim_play(self, params=None):
        self._require()
        sp = float((params or {}).get("speed", 1.0))
        if not (np.isfinite(sp) and 0 < sp <= 10):
            raise ApiError(BAD_PARAMS, "speed must be in (0, 10]")
        self.speed, self.playing = sp, True
        return {"playing": True}

    def sim_pause(self, params=None):
        self.playing = False
        return {"playing": False}

    def sim_step(self, params=None):
        self._require()
        n = int((params or {}).get("n", 1))
        if not 1 <= n <= 1_000_000:
            raise ApiError(BAD_PARAMS, "n must be 1 .. 1e6")
        self.advance_steps(n)
        return {"t": self.t}

    @property
    def t(self) -> float:
        return float(self.eng.state().t) if self.eng is not None else 0.0

    def control(self, s):
        """Torques for the current mode (per joint: gravity/Coriolis + critically damped PD, clipped)."""
        if self.mode == "limp":
            return np.zeros(len(self.names))
        M, h = self.eng.mass_matrix(), self.eng.bias()
        I = 1.0 / np.diag(np.linalg.inv(M))     # inertia each joint sees with the others free (<= M_ii)
        wn = 2 * np.pi * 4.0 * self.stiffness
        tau = h + I * (wn * wn * (self.target - s.q) - 2 * wn * s.qd)
        return np.clip(tau, -self.lim, self.lim)

    def update_clip_target(self):
        """Clip target at the current time (once per frame; the controller holds it in between)."""
        if self.clip is not None and self.mode == "track":
            self.target = self._qvec(self._angles(self.clip.at(self.t - self.clip_t0)))

    def advance_steps(self, n: int):
        self.update_clip_target()
        nsub = max(1, round(self.ctrl_dt / self.dt))
        done = 0
        while done < n:
            k = min(nsub, n - done)
            s = self.eng.state()
            self.eng.apply(self.control(s))
            s = self.eng.step(k)
            done += k
            if not (np.all(np.isfinite(s.q)) and np.all(np.isfinite(s.qd))) or np.abs(s.qd).max() > 1e4:
                self.playing = False
                raise ApiError(DIVERGED, "the simulation diverged; call sim.reset", {"t": float(s.t)})

    def advance_wall(self, wall: float, budget: float):
        """Advance by speed * wall seconds of simulated time, spending at most `budget` s of real time."""
        want = self.speed * wall
        n = max(1, round(want / self.dt))
        t0 = time.perf_counter()
        nsub = max(1, round(self.ctrl_dt / self.dt))
        done = 0
        while done < n and time.perf_counter() - t0 < budget:
            k = min(nsub * 5, n - done)
            self.advance_steps(k)
            done += k
        rf = done * self.dt / max(wall, 1e-9)
        self.realtime_factor = 0.8 * self.realtime_factor + 0.2 * rf
        return done

    # ---- stream ---------------------------------------------------------------------------------
    def stream_subscribe(self, params):
        fps = float(params.get("fps", self.fps))
        if not (np.isfinite(fps) and 1 <= fps <= 240):
            raise ApiError(BAD_PARAMS, "fps must be 1 .. 240")
        fl = tuple(params.get("fields", self.fields))
        bad = [f for f in fl if f not in FIELDS]
        if bad:
            raise ApiError(BAD_PARAMS, f"unknown fields {bad}; use {FIELDS}")
        self.fps, self.fields = fps, fl
        return {"fps": fps, "fields": list(fl)}

    def pose_frame(self) -> dict:
        self._require()
        s = self.eng.state()
        q = dict(zip(self.names, s.q))
        rig = self.rig
        hips = rig.sim[0]
        hb = rig.bones[hips]
        if self.eng.has("floating_base"):
            pos, rq = self.eng.root_pose()
            Wr = R.from_quat(rq).as_matrix()
        else:
            pos, Wr = hb.P, hb.W
            rq = R.from_matrix(Wr).as_quat()
        self.frame += 1
        out = {"t": float(s.t), "frame": self.frame, "realtime_factor": round(self.realtime_factor, 3),
               "root": {"bone": hips, "pos": [float(x) for x in pos], "rot": [float(x) for x in rq]}}
        if "pose" in self.fields:
            Wd = rig.world_rotations(q, Wr if self.eng.has("floating_base") else None)
            loc = rig.local_rotations(Wd)
            out["bones"] = {b: [float(x) for x in v] for b, v in loc.items()}
            if self.eng.has("floating_base"):
                pf = np.append(np.asarray(pos) / rig.unit_scale, 1.0)
                if hb.parent is not None:
                    pf = np.linalg.solve(rig.bones[hb.parent].A, pf)
                out["translations"] = {hips: [float(x) for x in pf[:3]]}
        if "joints" in self.fields:
            tau = self.eng._tau if hasattr(self.eng, "_tau") else np.zeros(len(self.names))
            out["joints"] = {n: {"q": float(a), "qd": float(b), "tau": float(c)}
                             for n, a, b, c in zip(self.names, s.q, s.qd, tau)}
        if "checks" in self.fields:
            out["checks"] = self._bone_checks(self.l1(s))
        return out

    # ---- checks ---------------------------------------------------------------------------------
    def l1(self, s=None):
        s = s or self.eng.state()
        M, h = self.eng.mass_matrix(), self.eng.bias()
        return braking.l1_assess(self.brake_joints, s.q, s.qd, np.diag(M), h, self.check_delay)

    def _bone_checks(self, rep) -> dict:
        out = {}
        for j, layer, r in zip(self.rig.joints, rep.layer, rep.reserve):
            lv = LEVEL[layer] if r < -TOL else "ok"
            if lv == "ok":
                continue
            cur = out.get(j.bone)
            if cur is None or _RANK[lv] > _RANK[cur["level"]] or (lv == cur["level"] and r < cur["reserve"]):
                out[j.bone] = {"level": lv, "joint": j.name, "reserve": float(r), "layer": layer}
        return out

    def check_braking(self, params):
        self._require()
        delay = float(params.get("delay", self.check_delay))
        if not (np.isfinite(delay) and 0 <= delay <= 1):
            raise ApiError(BAD_PARAMS, "delay must be 0 .. 1 s")
        method = params.get("method", "l1")
        s = self.eng.state()
        rows = []
        if method == "l1":
            M, h = self.eng.mass_matrix(), self.eng.bias()
            rep = braking.l1_assess(self.brake_joints, s.q, s.qd, np.diag(M), h, delay)
            for j, layer, r, q, v in zip(self.rig.joints, rep.layer, rep.reserve, s.q, s.qd):
                if r >= -TOL:
                    layer = "control"
                rows.append({"name": j.name, "bone": j.bone, "level": LEVEL[layer], "layer": layer,
                             "reserve": float(r), "q": float(q), "qd": float(v)})
        elif method == "lookahead":
            res = braking.lookahead_engine(self.eng, self.brake_joints, td=delay, horizon=0.3, ctrl_dt=self.ctrl_dt)
            for j, p, q, v in zip(self.rig.joints, res.pen_max, s.q, s.qd):
                if p <= TOL:
                    lv, layer = "ok", "control"
                elif p <= braking._S_REF:
                    lv, layer = "warn", "ligament"
                else:
                    lv, layer = "over", "over"
                rows.append({"name": j.name, "bone": j.bone, "level": lv, "layer": layer,
                             "reserve": float(-p), "q": float(q), "qd": float(v)})
        else:
            raise ApiError(BAD_PARAMS, "method must be 'l1' or 'lookahead'")
        summ = {k: sum(r["level"] == k for r in rows) for k in ("ok", "warn", "over")}
        return {"t": float(s.t), "method": method, "delay": delay, "joints": rows, "summary": summ}

    # ---- still poses (protocol 0.2) -------------------------------------------------------------
    def pose_set(self, params):
        """Put the body in a pose at once (no dynamics), clamped to the ranges unless clamp is false."""
        self._require()
        bones = params.get("bones") or {}
        root = params.get("root") or {}
        clamp = bool(params.get("clamp", True))
        rr = _quat(root["rot"], "root.rot") if ("rot" in root and self.rig.root == "fixed") else None
        prev = dict(zip(self.names, self.target))
        base = self.rig.local_rotations(self.rig.world_rotations(prev))
        base.update({b: _quat(v, f"bones.{b}") for b, v in bones.items() if b in self.rig.bones})
        Rr = None if rr is None else R.from_quat(rr).as_matrix()
        q = self.rig.angles_from_locals(base, Rr, prev=prev)
        clamped = []
        if clamp:
            qc = self.rig.clamp(q)
            clamped = sorted(n for n in q if abs(qc[n] - q[n]) > 1e-9)
            q = qc
        return {"t": self.t, "clamped": clamped, "bones": self._apply_q(q)}

    def _apply_q(self, q: dict) -> dict:
        self.eng.reset({k: (float(v), 0.0) for k, v in q.items()})
        self.target = self._qvec(q)
        self.clip = None
        loc = self.rig.local_rotations(self.rig.world_rotations(q))
        return {b: [float(x) for x in v] for b, v in loc.items()}

    def pose_from_image(self, params):
        """Copy the pose of the person in a photo (MediaPipe Pose) onto the model, inside its ranges (v0.4)."""
        from ..rig import photo
        self._require()
        min_vis = float(params.get("min_visibility", 0.5))
        if not (np.isfinite(min_vis) and 0.0 <= min_vis <= 1.0):
            raise ApiError(BAD_PARAMS, "min_visibility must be in [0, 1]")
        out = {}
        if "landmarks" in params:
            lm = params["landmarks"]
            if not isinstance(lm, dict) or "world" not in lm:
                raise ApiError(BAD_PARAMS, "landmarks: {world: [[x,y,z] x 33], visibility: [...]} is needed")
            world = np.asarray(lm["world"], float)
            vis = np.asarray(lm.get("visibility", np.ones(33)), float)
            if world.shape != (33, 3) or vis.shape != (33,):
                raise ApiError(BAD_PARAMS, "landmarks: 33 points are needed")
        elif "path" in params:
            try:
                d = photo.detect(str(params["path"]), params.get("model"))
            except photo.PhotoError as exc:
                raise ApiError(BAD_FILE, str(exc), {"path": params["path"]}) from None
            world, vis = d["world"], d["vis"]
            out["image"] = {"size": d["size"], "points": [[float(x), float(y)] for x, y in d["image"]],
                            "visibility": [float(v) for v in vis], "names": photo.NAMES}
        else:
            raise ApiError(BAD_PARAMS, "'path' or 'landmarks' is required")
        cur = dict(zip(self.names, (float(x) for x in self.target)))
        try:
            q, rep = photo.fit(self.rig, world, vis, q0=cur, min_vis=min_vis)
        except photo.PhotoError as exc:
            raise ApiError(BAD_PARAMS, str(exc)) from None
        out["fit"] = rep
        out["world"] = [[float(c) for c in p] for p in world]
        if bool(params.get("apply", True)):
            out["bones"] = self._apply_q(self.rig.clamp(q))
        out["angles"] = self._angles_by_bone(q)
        out["t"] = self.t
        return out

    def _angles_by_bone(self, q: dict) -> dict:
        ang = {}
        for j in self.rig.joints:                       # same form as a pose file's "angles" (model bone names)
            if j.name in q:
                ang.setdefault(j.bone, {})[j.axis] = float(np.clip(q[j.name], j.lo, j.hi))
        return ang

    def pose_from_video(self, params):
        """Copy the pose frame by frame from a video (MediaPipe VIDEO mode), with the stand check per frame (v0.4)."""
        import base64

        from ..rig import photo
        self._require()
        fps = float(params.get("fps", 10.0))
        max_frames = int(params.get("max_frames", 150))
        sm = float(params.get("smooth", 0.3))
        thumb = int(params.get("thumb_width", 240))
        min_vis = float(params.get("min_visibility", 0.5))
        if not (np.isfinite(fps) and 1.0 <= fps <= 30.0):
            raise ApiError(BAD_PARAMS, "fps must be in [1, 30]")
        if not (1 <= max_frames <= 1000):
            raise ApiError(BAD_PARAMS, "max_frames must be in [1, 1000]")
        if not (np.isfinite(sm) and 0.0 <= sm <= 2.0):
            raise ApiError(BAD_PARAMS, "smooth must be in [0, 2] s")
        if not (0 <= thumb <= 640):
            raise ApiError(BAD_PARAMS, "thumb_width must be in [0, 640]")
        if "landmarks" in params:          # [{t, world, visibility}] from the app (phone)
            src = params["landmarks"]
            if not isinstance(src, list) or not src:
                raise ApiError(BAD_PARAMS, "landmarks: a list of frames {t, world, visibility} is needed")
            frames = []
            for f in src:
                w = None if f.get("world") is None else np.asarray(f["world"], float)
                if w is not None and w.shape != (33, 3):
                    raise ApiError(BAD_PARAMS, "landmarks: 33 points per frame are needed")
                frames.append({"t": float(f.get("t", len(frames) / fps)), "world": w, "image": None, "thumb": None,
                               "vis": None if w is None else np.asarray(f.get("visibility", np.ones(33)), float)})
            size = None
        elif "path" in params:
            try:
                d = photo.detect_video(str(params["path"]), fps, max_frames, params.get("model"), thumb)
            except photo.PhotoError as exc:
                raise ApiError(BAD_FILE, str(exc), {"path": params["path"]}) from None
            frames, size = d["frames"], d["size"]
        else:
            raise ApiError(BAD_PARAMS, "'path' or 'landmarks' is required")
        ts = [f["t"] for f in frames]
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0 / fps
        radius = int(round(sm / max(dt, 1e-3)))
        W, V = photo.smooth([f["world"] for f in frames], [f["vis"] for f in frames], radius)
        cur = dict(zip(self.names, (float(x) for x in self.target)))
        seq = photo.fit_sequence(self.rig, W, V, q0=cur, min_vis=min_vis)
        fl = floor_height(self.rig) if self.rig.floor else 0.0
        out_frames = []
        for f, (q, rep) in zip(frames, seq):
            qc = self.rig.clamp(q)
            st = statics.stand(self.rig, qc, floor=fl, tol=0.01)
            loc = self.rig.local_rotations(self.rig.world_rotations(qc))
            of = {"t": f["t"], "found": rep is not None,
                  "angles": self._angles_by_bone(qc),
                  "bones": {b: [float(x) for x in v] for b, v in loc.items()},
                  "stand": {"standing": bool(st["standing"]), "margin": float(st["margin"]), "lift": float(st["lift"])}}
            if rep is not None:
                of["fit"] = {k: rep[k] for k in ("rms_deg", "worst", "at_limit", "hidden", "planted")}
            if f["image"] is not None:
                of["image"] = {"points": [[float(x), float(y)] for x, y in f["image"]],
                               "visibility": [float(v) for v in f["vis"]]}
            if f.get("thumb"):
                of["thumb_png"] = base64.b64encode(f["thumb"]).decode("ascii")
            out_frames.append(of)
        qs = [self.rig.clamp(q) for q, _ in seq]
        if bool(params.get("apply", True)):
            self._apply_q(qs[0])
        m = [f["stand"]["margin"] for f in out_frames]
        return {"t": self.t, "size": size, "smooth_frames": radius, "frames": out_frames,
                "summary": {"frames": len(out_frames), "found": sum(f["found"] for f in out_frames),
                            "falls": sum(not f["stand"]["standing"] for f in out_frames),
                            "min_margin": float(min(m)), "jitter_deg": round(photo.jitter_deg(qs), 3)}}

    def _still_q(self, params) -> dict:
        use = (params or {}).get("use", "state")
        if use == "state":
            return dict(zip(self.names, (float(x) for x in self.eng.state().q)))
        if use == "target":
            return dict(zip(self.names, (float(x) for x in self.target)))
        raise ApiError(BAD_PARAMS, "use must be 'state' or 'target'")

    def check_stand(self, params=None):
        """Set the posed body down on the floor: is its CoM over the support polygon?"""
        self._require()
        q = self._still_q(params)
        tol = float((params or {}).get("tol", 0.01))
        if not (np.isfinite(tol) and 0 < tol <= 0.1):
            raise ApiError(BAD_PARAMS, "tol must be in (0, 0.1] m")
        fl = floor_height(self.rig) if self.rig.floor else 0.0
        return statics.stand(self.rig, q, floor=fl, tol=tol)

    def check_hold(self, params=None):
        """Gravity torque each joint needs to keep the pose (hips held), against its torque limit."""
        self._require()
        q = self._still_q(params)
        out = statics.hold(self.rig, q)
        out["t"] = self.t
        return out

    # ---- verification ---------------------------------------------------------------------------
    def verify_run(self, params=None):
        from .verify import run_suite
        suite = (params or {}).get("suite", "quick")
        return run_suite(self, suite)
