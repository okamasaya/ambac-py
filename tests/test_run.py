import math

import numpy as np
import pytest

import ambac_py as ambac
from ambac_py import units as u


class Pendulum(ambac.BodyConstruction):
    def construct(self):
        return ambac.Body("pendulum", [ambac.Joint("hinge", mass=0.2 * u.kg, length=1.0 * u.m)])


class Limits(ambac.LimitList):
    def construct_limits(self):
        self.add(ambac.JointLimit("hinge", torque=2.0, speed=10.0))


class Counter(ambac.StepAction, ambac.TrialAction, ambac.RunAction):
    def __init__(self):
        self.steps = 0
        self.trials = []
        self.runs = 0

    def user_stepping_action(self, step):
        self.steps += 1

    def end_of_trial(self, trial_id, record):
        self.trials.append((trial_id, record.seed))

    def end_of_run(self, run, result):
        self.runs += 1


def make_run(**kw):
    run = ambac.RunManager(engine="dummy", **kw)
    run.set_user(Pendulum(), Limits(), ambac.MotionGenerator(initial_angle=0.1))
    return run


def test_small_angle_period():
    """Small-angle pendulum: period 2*pi*sqrt(L/g) within 0.1 %."""
    res = make_run().beam_on(duration=4.0)
    tr = res.trials[0]
    q = tr.q["hinge"]
    up = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]
    # linear interpolation of the upward zero crossings
    tz = tr.t[up] - q[up] * (tr.t[up + 1] - tr.t[up]) / (q[up + 1] - q[up])
    period = np.mean(np.diff(tz))
    expected = 2 * math.pi * math.sqrt(1.0 / u.g0)
    # finite amplitude 0.1 rad lengthens the period by ~ (1 + 0.1**2/16)
    assert period == pytest.approx(expected * (1 + 0.1**2 / 16), rel=1e-3)


def test_actions_and_seeds_reproducible():
    c1, c2 = Counter(), Counter()
    r1, r2 = make_run(seed=7), make_run(seed=7)
    r1.add_action(c1)
    r2.add_action(c2)
    r1.beam_on(n_trials=3, duration=0.01)
    r2.beam_on(n_trials=3, duration=0.01)
    assert c1.steps == 30 and c1.runs == 1
    assert c1.trials == c2.trials
    assert len({s for _, s in c1.trials}) == 3


def test_margin_tracks_speed_limit():
    res = make_run().beam_on(duration=1.0)
    # peak speed ~ 0.1 rad * sqrt(g/L) ~ 0.31 rad/s against a 10 rad/s limit
    assert res.trials[0].min_margin["hinge"] == pytest.approx(1 - 0.0313, abs=2e-3)


def test_unknown_joint_limit_rejected():
    class Bad(ambac.LimitList):
        def construct_limits(self):
            self.add(ambac.JointLimit("elbow", torque=1.0, speed=1.0))

    run = ambac.RunManager()
    with pytest.raises(KeyError):
        run.set_user(Pendulum(), Bad())
