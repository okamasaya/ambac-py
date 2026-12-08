"""MuJoCo adapter (milestone M3, Python side). Needs ``pip install "ambac-py[mujoco]"`` (mujoco==4.1.0).

The model comes from, in this order:
  1. ``MujocoEngine(xml=...)`` or ``MujocoEngine(model=MjModel)``
  2. ``body.source``: an MJCF file path or an MJCF string
  3. a planar Body (``Joint.parent`` / ``link_length``, as for DummyEngine): the MJCF is generated, so the
     same body can run on both engines and their results can be compared.

The body's joints are looked up by name (``joint_map`` renames them: body name -> MuJoCo name); each must
be a 1-dof hinge or slide. Other degrees of freedom of the model stay in the simulation but are not part
of the adapter's vectors; ``mass_matrix`` returns the block of the body's joints, which is the full M only
when the other degrees of freedom are absent or welded.

Torques go through ``qfrc_applied`` (no actuators needed); the passive callback is added to them before
every ``mj_step``. ``mass_matrix`` and ``bias`` call ``mj_forward`` first, so they belong to the current
state (not to the start of the last step).
"""
from __future__ import annotations

import copy
import os

import numpy as np

from .. import units as u
from .base import EngineAdapter, State


def _mujoco():
    os.environ.setdefault("MUJOCO_GL", "disable")
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError('MujocoEngine needs mujoco: pip install "ambac-py[mujoco]"') from exc
    return mujoco


def planar_mjcf(body, dt: float, gravity: float = u.g0, integrator: str = "RK4") -> str:
    """MJCF of a planar Body (the DummyEngine model): hinges about -y, links hanging along -z at q = 0."""
    kids = {}
    for j in body.joints:
        kids.setdefault(j.parent, []).append(j)

    def emit(j, pos, depth):
        ic = max(j.inertia_com(), 1e-9)
        ind = "  " * depth
        inner = "".join(emit(k, -body.joint(j.name).link_length, depth + 1) for k in kids.get(j.name, []))
        return (f'{ind}<body name="{j.name}" pos="0 0 {pos:.17g}">\n'
                f'{ind}  <joint name="{j.name}" type="hinge" axis="0 -1 0"/>\n'
                f'{ind}  <inertial pos="0 0 {-j.length:.17g}" mass="{j.mass:.17g}" '
                f'diaginertia="{ic:.17g} {ic:.17g} {ic:.17g}"/>\n'
                f"{inner}{ind}</body>\n")

    for j in body.joints:
        body.chain(j.name)          # checks parents and link lengths
    tree = "".join(emit(j, 0.0, 2) for j in kids.get(None, []))
    return (f'<mujoco model="{body.name}">\n'
            f'  <option timestep="{dt:.17g}" gravity="0 0 {-gravity:.17g}" integrator="{integrator}"/>\n'
            f"  <worldbody>\n{tree}  </worldbody>\n</mujoco>\n")


class MujocoEngine(EngineAdapter):
    capabilities = frozenset({"dynamics", "passive", "snapshot", "clone"})

    def __init__(self, dt: float | None = None, *, xml: str | None = None, model=None,
                 joint_map: dict | None = None, integrator: str = "RK4", gravity: float = u.g0) -> None:
        self._mj = _mujoco()
        self._dt_req, self._xml, self._model = dt, xml, model
        self._map = dict(joint_map or {})
        self._integrator, self.gravity = integrator, gravity
        self._passive = None
        self.names = ()
        self.dt = dt if dt is not None else 0.0

    # ---- model ----------------------------------------------------------------------------
    def load(self, body) -> None:
        mj = self._mj
        if self._model is not None:
            m = self._model
        else:
            xml = self._xml
            if xml is None and body.source is not None:
                xml = open(body.source).read() if os.path.exists(str(body.source)) else body.source
            if xml is None:
                xml = planar_mjcf(body, self._dt_req or 1e-3, self.gravity, self._integrator)
            m = mj.MjModel.from_xml_string(xml)
        if self._dt_req is not None:
            m.opt.timestep = self._dt_req
        self.m = m
        self.d = mj.MjData(m)
        self.dt = float(m.opt.timestep)
        self.names = tuple(j.name for j in body.joints)
        qa, va = [], []
        for nm in self.names:
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, self._map.get(nm, nm))
            if jid < 0:
                raise KeyError(f"joint {self._map.get(nm, nm)!r} not in the MuJoCo model")
            if int(m.jnt_type[jid]) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"joint {nm!r} is not a 1-dof hinge or slide")
            qa.append(m.jnt_qposadr[jid])
            va.append(m.jnt_dofadr[jid])
        self._qa, self._va = np.array(qa), np.array(va)
        self._tau = np.zeros(len(self.names))
        self._body = body
        free = [i for i in range(m.njnt) if int(m.jnt_type[i]) == int(mj.mjtJoint.mjJNT_FREE)]
        self._free = int(m.jnt_qposadr[free[0]]) if free else None
        self.capabilities = type(self).capabilities | ({"floating_base"} if free else set())

    @classmethod
    def attach(cls, model, data, names, joint_map: dict | None = None) -> MujocoEngine:
        """Wrap an existing MjModel / MjData (not copied) whose joints include `names`.

        For code that already runs its own MuJoCo loop: the adapter reads the same data, so e.g.
        ``braking.lookahead_engine(MujocoEngine.attach(m, d, names), ...)`` predicts from the live state
        (on a clone; the live data is not changed).
        """
        from ..body import Body, Joint
        e = cls(model=model, joint_map=joint_map)
        e.load(Body("attached", [Joint(n, 0.0, 0.0) for n in names]))
        e.d = data
        return e

    # ---- contract -------------------------------------------------------------------------
    def reset(self, initial) -> State:
        mj = self._mj
        initial = initial or {}
        for k in initial:
            if k not in self.names:
                raise KeyError(f"unknown joint {k!r}")
        mj.mj_resetData(self.m, self.d)
        for i, nm in enumerate(self.names):
            a, b = initial.get(nm, (0.0, 0.0))
            self.d.qpos[self._qa[i]] = a
            self.d.qvel[self._va[i]] = b
        self._tau = np.zeros(len(self.names))
        mj.mj_forward(self.m, self.d)
        return self.state()

    def state(self) -> State:
        d = self.d
        return State(float(d.time), self.names, d.qpos[self._qa].copy(), d.qvel[self._va].copy())

    def apply(self, torques) -> None:
        self._tau = self.torque_vector(torques)

    def step(self, n: int = 1) -> State:
        mj, m, d = self._mj, self.m, self.d
        for _ in range(n):
            f = self._tau
            if self._passive is not None:
                f = f + np.asarray(self._passive(d.qpos[self._qa], d.qvel[self._va]), float)
            d.qfrc_applied[self._va] = f
            mj.mj_step(m, d)
        return self.state()

    def mass_matrix(self) -> np.ndarray:
        mj = self._mj
        mj.mj_forward(self.m, self.d)
        M = np.zeros((self.m.nv, self.m.nv))
        mj.mj_fullM(self.m, self.d, M)
        return M[np.ix_(self._va, self._va)]

    def bias(self) -> np.ndarray:
        self._mj.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self._va].copy()

    def set_passive(self, fn) -> None:
        self._passive = fn

    def root_pose(self):
        if self._free is None:
            return super().root_pose()
        a = self._free
        w, x, y, z = self.d.qpos[a + 3: a + 7]
        return self.d.qpos[a: a + 3].copy(), np.array([x, y, z, w])

    def snapshot(self):
        return (copy.copy(self.d), self._tau.copy())

    def restore(self, snap) -> State:
        d, tau = snap
        self.d = copy.copy(d)
        self._tau = tau.copy()
        return self.state()

    def clone(self) -> MujocoEngine:
        e = object.__new__(MujocoEngine)
        e.__dict__.update(self.__dict__)
        e.d = copy.copy(self.d)          # the model is shared (read only); the data is copied
        e._tau = self._tau.copy()
        return e
