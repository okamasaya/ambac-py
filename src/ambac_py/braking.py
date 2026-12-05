"""Braking allocation: which joint stops the motion, and which part takes what the servos cannot.

Design doc section 5.5 ("止める動作の割り振り"). Stopping is done in three layers, tried in order:

  control  : the servo stops the joint inside its range, keeping the reserve
             theta_m = w t_d + max(I w^2 / (2 tau), w / (e w_n))   (stage 36 of simulation_AMBAC)
  ligament : a passive end stop beyond the range end (no delay) absorbs the rest
  fuse     : a joint the user designated as replaceable slips instead (and a warning is raised)
  over     : the joint would reach the hard end; always reported, and the policy must be clamped

Two levels of calculation:

  L1 (per joint)   l1_assess(): reserve r = distance to the range end - theta_m, the layer,
                   and the speed at which the joint enters the end stop.
  L1w (whip)       whip_assess(): L1 plus the acceleration the per-joint braking of the other joints
                   throws onto each joint through M (one evaluation).
  look-ahead       lookahead(): a short time-stepped prediction with M and h frozen (per-joint or L2 braking).
                   lookahead_engine(): the same, but running a clone of the engine (M follows the motion);
                   docs/36 F187 found the frozen M picks the wrong whipped joints.
  L2 (coupled)     l2_allocate(): with the mass matrix M (M qdd = tau - h), choose all braking
                   torques at once by bounded least squares, so that braking a proximal joint does
                   not whip the distal ones. Joints that still cannot stop inside the range are
                   handed to layers 2 and 3.

Checked in simulation_AMBAC stage 37 (docs/36, arm + saber in MuJoCo): L2 cut range-end overruns by
about a third against per-joint full braking, mostly by keeping the still elbow from being whipped.
L1 alone missed half of the overruns (the whipped joints), and neither prediction is reliable yet;
treat the layers as a first estimate.

Only numpy and scipy are used; an engine passes M, h, q and v (MuJoCo: mj_fullM, qfrc_bias).
Angles in rad, speeds in rad/s, torques in N m, inertia in kg m^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .limits import omega_c

LAYERS = ("control", "ligament", "fuse", "over")
_E = float(np.e)
_S_REF = float(np.radians(20.0))   # stage 36: end-stop stroke
_D_MIN = float(np.radians(2.0))   # 2 deg: closest distance used for the L2 weights
_TOL = float(np.radians(1.0))     # 1 deg: "past the range end" in lookahead()
COND_MAX = 1e8                    # spec 1.3 (provisional): above this condition number of M, L2 falls back


@dataclass
class BrakeJoint:
    """One joint as the allocator sees it.

    lo, hi       : range ends [rad] (the end stop starts there)
    tau_pos      : torque limit in the + direction [N m] (> 0)
    tau_neg      : torque limit in the - direction [N m] (> 0)
    stroke       : length of the end stop beyond the range end [rad] (stage 36: 20 deg)
    fuse         : True if this joint is a designated replaceable part that may slip
    wn           : servo bandwidth [rad/s]; adds the w/(e w_n) floor to the braking angle (None: ideal servo)
    """

    name: str
    lo: float
    hi: float
    tau_pos: float
    tau_neg: float
    stroke: float = _S_REF
    fuse: bool = False
    wn: float | None = None

    def __post_init__(self):
        vals = {"lo": self.lo, "hi": self.hi, "tau_pos": self.tau_pos, "tau_neg": self.tau_neg,
                "stroke": self.stroke}
        for k, x in vals.items():
            if not np.isfinite(x):
                raise ValueError(f"BrakeJoint {self.name!r}: {k} must be finite, got {x!r}")
        if not self.lo < self.hi:
            raise ValueError(f"BrakeJoint {self.name!r}: needs lo < hi, got {self.lo!r}, {self.hi!r}")
        for k in ("tau_pos", "tau_neg", "stroke"):
            if not vals[k] > 0:
                raise ValueError(f"BrakeJoint {self.name!r}: {k} must be > 0, got {vals[k]!r}")
        if self.wn is not None and not self.wn > 0:      # wn = inf is allowed (ideal servo)
            raise ValueError(f"BrakeJoint {self.name!r}: wn must be > 0 or None, got {self.wn!r}")


def _finite(**arrays):
    """Spec 1.3: reject NaN / inf inputs (outputs may contain inf where it means 'does not stop')."""
    for k, x in arrays.items():
        if x is not None and not np.all(np.isfinite(np.asarray(x, float))):
            raise ValueError(f"{k} contains NaN or inf")


def _arr(joints, attr):
    return np.array([getattr(j, attr) for j in joints], dtype=float)


def distance_to_end(q, v, lo, hi):
    """Angle left to the range end in the direction of motion [rad] (< 0: already past it)."""
    q, v = np.asarray(q, float), np.asarray(v, float)
    return np.where(v >= 0, hi - q, q - lo)


def brake_torque(v, h, tau_pos, tau_neg, floor=1e-9):
    """Torque available to decelerate [N m]. With M qdd = tau - h, a joint moving + brakes with
    -tau_neg and the bias h helps (tau_neg + h); a joint moving - brakes with tau_pos - h."""
    v, h = np.asarray(v, float), np.asarray(h, float)
    return np.maximum(np.where(v >= 0, tau_neg + h, tau_pos - h), floor)


def braking_angle(w, I, tau, td, wn=None):
    """theta_m [rad]: travel during the delay + braking angle (with the bandwidth floor if wn is given)."""
    w = np.abs(np.asarray(w, float))
    full = I * w * w / (2 * tau)
    if wn is not None:
        full = np.maximum(full, w / (_E * np.asarray(wn, float)))   # wn = inf: ideal servo
    return w * td + full


@dataclass
class L1Report:
    names: list
    dist: np.ndarray        # angle left to the range end [rad]
    theta_m: np.ndarray     # reserve the servo needs [rad]
    reserve: np.ndarray     # dist - theta_m [rad] (< 0: the servo alone cannot stop inside the range)
    v_entry: np.ndarray     # speed when entering the end stop [rad/s] (0 if it stops before)
    cap: np.ndarray         # largest entry speed the end stop is sized for [rad/s] (2 omega_c, stage 36)
    layer: list             # one of LAYERS per joint

    def absorbing(self):
        """Names of the joints that need the end stop or the fuse (layers 2 and 3) or hit the hard end."""
        return [n for n, k in zip(self.names, self.layer) if k != "control"]


def _layer(reserve, v_entry, cap, fuse):
    out = []
    for r, ve, c, f in zip(reserve, v_entry, cap, fuse):
        if r >= 0:
            out.append("control")
        elif ve <= c:
            out.append("fuse" if f else "ligament")
        else:
            out.append("over")
    return out


def l1_assess(joints, q, v, I, h=None, td=0.0):
    """L1: judge each joint on its own.

    joints : list of BrakeJoint
    q, v   : joint angles and speeds
    I      : effective inertia per joint (e.g. the diagonal of M)
    h      : bias torques (gravity, Coriolis) in M qdd = tau - h; None = 0
    td     : delay before braking starts (sensing + decision + servo) [s]
    """
    _finite(q=q, v=v, I=I, h=h, td=td)
    q, v, I = (np.asarray(x, float) for x in (q, v, I))
    h = np.zeros_like(q) if h is None else np.asarray(h, float)
    lo, hi = _arr(joints, "lo"), _arr(joints, "hi")
    tp, tn, s = _arr(joints, "tau_pos"), _arr(joints, "tau_neg"), _arr(joints, "stroke")
    wn = np.array([np.inf if j.wn is None else j.wn for j in joints], float)
    w = np.abs(v)
    dist = distance_to_end(q, v, lo, hi)
    tb = brake_torque(v, h, tp, tn)
    th = braking_angle(w, I, tb, td, wn)
    res = dist - th
    d2 = dist - w * td                                  # angle left when braking starts
    ve2 = np.where(d2 <= 0, w * w, w * w - 2 * tb / I * np.maximum(d2, 0.0))
    ve = np.where(res >= 0, 0.0, np.sqrt(np.maximum(ve2, 0.0)))
    cap = np.array([2 * omega_c(Ii, ti, si) for Ii, ti, si in zip(I, tb, s)])
    layer = _layer(res, ve, cap, [j.fuse for j in joints])
    return L1Report([j.name for j in joints], dist, th, res, ve, cap, layer)


@dataclass
class L2Result:
    names: list
    tau: np.ndarray         # braking torques to apply [N m]
    acc: np.ndarray         # joint accelerations they give, M^-1 (tau - h)
    stop_dist: np.ndarray   # angle each joint still travels before stopping at acc [rad] (inf: not decelerating)
    dist: np.ndarray        # angle left to the range end [rad]
    v_entry: np.ndarray     # speed when entering the end stop [rad/s]
    cap: np.ndarray
    layer: list
    cost: float             # weighted residual of the least squares
    weights: np.ndarray = field(repr=False, default=None)
    fallback: str | None = None   # "ill_conditioned": M too ill-conditioned for L2, full per-joint braking used

    def absorbing(self):
        return [n for n, k in zip(self.names, self.layer) if k != "control"]


def l2_allocate(joints, q, v, M, h=None, *, tc=0.01, a_des=None, d_min=_D_MIN,
                weights=None, v_eps=1e-3, cond_max=COND_MAX):
    """L2: choose all braking torques at once with the coupled dynamics M qdd = tau - h.

    Minimises || W (M^-1 (tau - h) - a_des) ||^2 with tau within (-tau_neg, tau_pos).
    a_des defaults to -v / tc (bring every joint to rest with time constant tc, also the joints that
    are still now, so they are not whipped).
    weights: None (default) = all 1. "dist" = 1 / max(dist, d_min), normalised to max 1 (priority to joints
    close to their range end). Or an array.
    Caution (simulation_AMBAC docs/36, F182): with "dist" the joints far from their end get tiny weights and
    the solver uses them up to brake the others; on the arm + saber this drove the shoulder into gimbal lock
    and the run diverged (hard-end hits 6 -> 38). Equal weights did not diverge, hence the default.
    The joints whose resulting deceleration cannot stop them inside the range go to layers 2 and 3.
    If the condition number of M exceeds cond_max (spec 1.3, provisional 1e8), M^-1 is not used: every
    moving joint brakes at full torque on its own and the result says fallback="ill_conditioned".
    """
    from scipy.optimize import lsq_linear

    _finite(q=q, v=v, M=M, h=h, tc=tc, a_des=a_des)
    q, v = np.asarray(q, float), np.asarray(v, float)
    M = np.asarray(M, float)
    h = np.zeros_like(q) if h is None else np.asarray(h, float)
    lo, hi = _arr(joints, "lo"), _arr(joints, "hi")
    tp, tn, s = _arr(joints, "tau_pos"), _arr(joints, "tau_neg"), _arr(joints, "stroke")
    dist = distance_to_end(q, v, lo, hi)
    if a_des is None:
        a_des = -v / tc
    if weights is None:
        weights = np.ones_like(q)
    elif isinstance(weights, str):
        if weights != "dist":
            raise ValueError(f"weights must be None, 'dist' or an array, not {weights!r}")
        weights = 1.0 / np.maximum(dist, d_min)
        weights = weights / weights.max()
    weights = np.asarray(weights, float)
    fallback = None
    if not np.linalg.cond(M) <= cond_max:               # also catches inf / nan from a singular M
        # spec 1.3: do not trust M^-1; every moving joint brakes at full torque on its own (no M needed),
        # still joints hold with h. Accelerations by least squares, only for the report.
        fallback = "ill_conditioned"
        tau = np.clip(np.where(np.abs(v) > v_eps, np.where(v > 0, -tn, tp), h), -tn, tp)
        acc = np.linalg.lstsq(M, tau - h, rcond=None)[0]
        A = np.zeros((len(q), len(q)))
        b = np.zeros(len(q))
    else:
        Minv = np.linalg.inv(M)
        W = np.diag(weights)
        A = W @ Minv
        b = W @ (np.asarray(a_des, float) + Minv @ h)
        sol = lsq_linear(A, b, bounds=(-tn, tp), method="bvls")
        tau = sol.x
        acc = Minv @ (tau - h)
    w = np.abs(v)
    dec = -np.sign(v) * acc                             # > 0: decelerating
    moving = w > v_eps
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = np.where(~moving, 0.0, np.where(dec > 0, w * w / (2 * dec), np.inf))
    ve2 = np.where(dec > 0, w * w - 2 * dec * np.maximum(dist, 0.0), w * w)
    stops_inside = sd <= dist
    ve = np.where(stops_inside, 0.0, np.sqrt(np.maximum(ve2, 0.0)))
    tb = brake_torque(v, h, tp, tn)
    I = np.diag(M)
    cap = np.array([2 * omega_c(Ii, ti, si) for Ii, ti, si in zip(I, tb, s)])
    res = np.where(stops_inside, 0.0, -1.0)
    layer = _layer(res, ve, cap, [j.fuse for j in joints])
    cost = float("nan") if fallback else float(np.sum((A @ tau - b) ** 2))
    return L2Result([j.name for j in joints], tau, acc, sd, dist, ve, cap, layer, cost, weights, fallback)


def per_joint_brake(joints, v, M, h=None, tc=0.01):
    """Per-joint braking (each joint looks only at its own speed): tau = clip(h - I_e v / tc).

    The gain uses I_e = 1 / (M^-1)_jj (the joint's inertia with the others free). With the diagonal of M
    the loop can be unstable at 1 kHz on a strongly coupled arm (simulation_AMBAC docs/36, F181).
    """
    _finite(v=v, M=M, h=h, tc=tc)
    M = np.asarray(M, float)
    v = np.asarray(v, float)
    h = np.zeros_like(v) if h is None else np.asarray(h, float)
    Ie = 1.0 / np.diag(np.linalg.inv(M))
    return np.clip(h - Ie * v / tc, -_arr(joints, "tau_neg"), _arr(joints, "tau_pos"))


def whip_assess(joints, q, v, M, h=None, td=0.0, horizon=0.3):
    """L1w: L1 plus the whip term (one evaluation, no time stepping).

    Every joint brakes on its own at full torque (-sign(v) times its limit; still joints hold with h).
    The accelerations a = M^-1 (tau - h) include what the coupling throws onto the other joints.
    The braking lasts T = the longest stopping time of the decelerating moving joints (capped at horizon).
    Each joint then travels |v| td + its excursion under a during T, and finally needs its own braking
    angle from the speed it reached, I w'^2 / (2 tau). Overrun if that exceeds the distance to the end
    in the direction it goes. Returns an L1Report (layer 'control' or 'ligament'; 'over' if the entry speed
    exceeds 2 omega_c).
    """
    _finite(q=q, v=v, M=M, h=h, td=td)
    q, v = np.asarray(q, float), np.asarray(v, float)
    M = np.asarray(M, float)
    h = np.zeros_like(q) if h is None else np.asarray(h, float)
    lo, hi = _arr(joints, "lo"), _arr(joints, "hi")
    tp, tn, s = _arr(joints, "tau_pos"), _arr(joints, "tau_neg"), _arr(joints, "stroke")
    moving = np.abs(v) > 1e-3
    tau = np.where(moving, np.where(v > 0, -tn, tp), h)
    a = np.linalg.solve(M, tau - h)
    dec = -np.sign(v) * a
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = np.where(moving & (dec > 0), np.abs(v) / dec, 0.0)
    T = float(min(ts.max() if ts.size else 0.0, horizon))
    # excursion of each joint during T (stops at its turning point if decelerating)
    x_end = v * td + v * T + 0.5 * a * T * T
    w_end = v + a * T
    t_turn = np.where(moving & (dec > 0), np.minimum(ts, T), T)
    x_turn = v * td + v * t_turn + 0.5 * a * t_turn * t_turn
    I = np.diag(M)
    sgn = np.where(np.abs(x_end) >= np.abs(x_turn), np.sign(x_end), np.sign(x_turn))
    sgn = np.where(sgn == 0, np.where(v >= 0, 1.0, -1.0), sgn)
    exc = np.maximum(np.abs(x_end), np.abs(x_turn))
    wr = np.where(np.sign(w_end) == sgn, np.abs(w_end), 0.0)          # speed still toward the end after T
    tb = np.where(sgn > 0, tn, tp)
    th = exc + I * wr * wr / (2 * tb)
    dist = np.where(sgn > 0, hi - q, q - lo)
    res = dist - th
    ve = np.where(res >= 0, 0.0, np.sqrt(np.maximum(wr * wr + 2 * np.abs(a) * np.maximum(-res, 0.0), 0.0)))
    cap = np.array([2 * omega_c(Ii, ti, si) for Ii, ti, si in zip(I, tb, s)])
    layer = _layer(res, ve, cap, [j.fuse for j in joints])
    return L1Report([j.name for j in joints], dist, th, res, ve, cap, layer)


@dataclass
class LookaheadResult:
    names: list
    pen_max: np.ndarray     # deepest excursion past a range end within the horizon [rad] (<= 0: stays inside)
    over: np.ndarray        # pen_max > tol
    t: np.ndarray = field(repr=False, default=None)
    q: np.ndarray = field(repr=False, default=None)

    def absorbing(self):
        return [n for n, o in zip(self.names, self.over) if o]


def lookahead(joints, q, v, M, h=None, *, policy="per_joint", td=0.0, tau0=None, horizon=0.3, dt=1e-3,
              tc=0.01, tol=_TOL, keep=False, **l2kw):
    """Short look-ahead with M and h frozen at the current state (no engine).

    During td the last command tau0 is held (default h: coast); then `policy` brakes:
    'per_joint' (per_joint_brake), 'l2' (l2_allocate, extra keywords passed on) or a callable (q, v) -> tau.
    Semi-implicit Euler at dt. End stops are not modelled: the result is how far each joint would go past
    its range end if only the servos stopped it.
    """
    _finite(q=q, v=v, M=M, h=h, tau0=tau0, td=td)
    q = np.array(q, float)
    v = np.array(v, float)
    M = np.asarray(M, float)
    h = np.zeros_like(q) if h is None else np.asarray(h, float)
    tau0 = h.copy() if tau0 is None else np.asarray(tau0, float)
    lo, hi = _arr(joints, "lo"), _arr(joints, "hi")
    Minv = np.linalg.inv(M)
    n = round(horizon / dt)
    pen = np.full(q.shape, -np.inf)
    ts, qs = [], []
    for k in range(n + 1):
        t = k * dt
        pen = np.maximum(pen, np.maximum(q - hi, lo - q))
        if keep:
            ts.append(t)
            qs.append(q.copy())
        if k == n:
            break
        if t < td:
            tau = tau0
        elif policy == "per_joint":
            tau = per_joint_brake(joints, v, M, h, tc)
        elif policy == "l2":
            tau = l2_allocate(joints, q, v, M, h, tc=tc, **l2kw).tau
        else:
            tau = np.asarray(policy(q, v), float)
        v = v + dt * (Minv @ (tau - h))
        q = q + dt * v
    return LookaheadResult([j.name for j in joints], pen, pen > tol,
                           np.array(ts) if keep else None, np.array(qs) if keep else None)


def lookahead_engine(engine, joints, *, policy="per_joint", td=0.0, tau0=None, horizon=0.3, ctrl_dt=1e-3,
                     tc=0.01, tol=_TOL, passive=False, keep=False, **l2kw):
    """Look-ahead that runs the engine itself (M and h follow the motion), on a clone of `engine`.

    Needs the adapter capabilities "dynamics" and "clone" (ambac_py.engine.base). The clone starts from
    the engine's current state. During td it holds tau0 (default: the bias h, i.e. coast); then every
    ctrl_dt it asks `policy` for torques: 'per_joint', 'l2' or a callable (q, v, M, h) -> tau.
    passive=False removes the passive torques (end stops) from the clone, so the result is comparable
    with lookahead(): how far each joint would go past its range end with the servos alone.
    The engine given is not changed.
    """
    if not (engine.has("dynamics") and engine.has("clone")):
        raise ValueError("lookahead_engine needs an adapter with the 'dynamics' and 'clone' capabilities")
    e = engine.clone()
    if not passive and e.has("passive"):
        e.set_passive(None)
    nsub = max(1, round(ctrl_dt / e.dt))
    lo, hi = _arr(joints, "lo"), _arr(joints, "hi")
    s = e.state()
    t0 = s.t
    h0 = e.bias()
    e.apply(h0 if tau0 is None else tau0)
    pen = np.full(len(joints), -np.inf)
    ts, qs = [], []
    n = round(horizon / (nsub * e.dt))
    for k in range(n + 1):
        q, v = s.q, s.qd
        pen = np.maximum(pen, np.maximum(q - hi, lo - q))
        if keep:
            ts.append(s.t - t0)
            qs.append(q.copy())
        if k == n:
            break
        if s.t - t0 >= td - 1e-12:
            M, h = e.mass_matrix(), e.bias()
            if policy == "per_joint":
                tau = per_joint_brake(joints, v, M, h, tc)
            elif policy == "l2":
                tau = l2_allocate(joints, q, v, M, h, tc=tc, **l2kw).tau
            else:
                tau = np.asarray(policy(q, v, M, h), float)
            e.apply(tau)
        s = e.step(nsub)
    return LookaheadResult([j.name for j in joints], pen, pen > tol,
                           np.array(ts) if keep else None, np.array(qs) if keep else None)


class BrakeAllocator:
    """Holds the joints and the delay; call assess() (L1) and allocate() (L2) every control step."""

    def __init__(self, joints, td=0.0, tc=0.01):
        self.joints = list(joints)
        self.td, self.tc = td, tc

    @property
    def names(self):
        return [j.name for j in self.joints]

    def assess(self, q, v, M, h=None):
        return l1_assess(self.joints, q, v, np.diag(np.asarray(M, float)), h, self.td)

    def allocate(self, q, v, M, h=None, **kw):
        kw.setdefault("tc", self.tc)
        return l2_allocate(self.joints, q, v, M, h, **kw)
