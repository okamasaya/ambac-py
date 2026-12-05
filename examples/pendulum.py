"""Minimal example: a pendulum on the numpy-only engine, with a step monitor."""
import ambac_py as ambac
from ambac_py import units as u


class Pendulum(ambac.BodyConstruction):
    def construct(self):
        return ambac.Body("pendulum", [ambac.Joint("hinge", mass=0.2 * u.kg, length=1.0 * u.m)])


class Limits(ambac.LimitList):
    def construct_limits(self):
        self.add(ambac.JointLimit("hinge", torque=2.0 * u.N * u.m, speed=10 * u.rad / u.s))


class PeakSpeed(ambac.StepAction):
    def __init__(self):
        self.peak = 0.0

    def user_stepping_action(self, step):
        self.peak = max(self.peak, abs(step.state.speed("hinge")))


run = ambac.RunManager(engine="dummy")
run.set_user(Pendulum(), Limits(), ambac.MotionGenerator(initial_angle=30 * u.deg))
mon = PeakSpeed()
run.add_action(mon)
res = run.beam_on(n_trials=1, duration=2.0 * u.s)
print(f"peak speed {mon.peak:.3f} rad/s, min margin {res.trials[0].min_margin['hinge']:.3f}")
