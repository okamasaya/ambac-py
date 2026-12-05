"""RunManager: the counterpart of Geant4's G4RunManager."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import engine as _engine
from .actions import RunAction, StepAction, TrialAction
from .body import BodyConstruction
from .limits import LimitList
from .motion import MotionGenerator


@dataclass
class Step:
    trial: int
    state: object            # engine.State
    torques: dict[str, float]
    margins: dict[str, float]  # remaining fraction of each joint's limits


@dataclass
class TrialRecord:
    trial: int
    seed: int
    t: np.ndarray
    q: dict[str, np.ndarray]
    min_margin: dict[str, float]


@dataclass
class RunResult:
    trials: list[TrialRecord] = field(default_factory=list)


class RunManager:
    """Owns the user classes and the engine, and runs trials.

    Every trial records its random seed so that any trial can be replayed
    exactly (the Geant4 habit of storing the per-event seed).
    """

    def __init__(self, engine: str | _engine.EngineAdapter = "dummy", seed: int = 0, **engine_kwargs) -> None:
        self.engine = _engine.make(engine, **engine_kwargs) if isinstance(engine, str) else engine
        self.seed = seed
        self.body = None
        self.limits: LimitList | None = None
        self.motion: MotionGenerator | None = None
        self.step_actions: list[StepAction] = []
        self.trial_actions: list[TrialAction] = []
        self.run_actions: list[RunAction] = []

    def set_user(self, body: BodyConstruction, limits: LimitList | None = None,
                 motion: MotionGenerator | None = None) -> None:
        self.body = body.construct()
        self.limits = limits if limits is not None else LimitList()
        self.motion = motion if motion is not None else MotionGenerator()
        for lim in self.limits:
            self.body.joint(lim.joint)  # raises if the limit names an unknown joint
        self.engine.load(self.body)

    def add_action(self, action) -> None:
        if isinstance(action, StepAction):
            self.step_actions.append(action)
        if isinstance(action, TrialAction):
            self.trial_actions.append(action)
        if isinstance(action, RunAction):
            self.run_actions.append(action)

    def beam_on(self, n_trials: int = 1, duration: float = 1.0) -> RunResult:
        if self.body is None:
            raise RuntimeError("call set_user() before beam_on()")
        result = RunResult()
        for a in self.run_actions:
            a.begin_of_run(self)
        seeds = np.random.SeedSequence(self.seed).generate_state(n_trials)
        n_steps = int(round(duration / self.engine.dt))
        for trial in range(n_trials):
            seed = int(seeds[trial])
            for a in self.trial_actions:
                a.begin_of_trial(trial, seed)
            state = self.engine.reset(self.motion.initial_state(self.body))
            names = [j.name for j in self.body.joints]
            t = np.empty(n_steps + 1)
            q = {n: np.empty(n_steps + 1) for n in names}
            t[0] = state.t
            for i, n in enumerate(names):
                q[n][0] = state.q[i]
            min_margin = {n: 1.0 for n in names}
            for k in range(1, n_steps + 1):
                tau = self.motion.command(state.t, state)
                self.engine.apply(tau)
                state = self.engine.step()
                margins = {}
                for i, n in enumerate(names):
                    lim = self.limits.get(n)
                    if lim is not None:
                        margins[n] = lim.margin(tau.get(n, 0.0), state.qd[i])
                        min_margin[n] = min(min_margin[n], margins[n])
                step = Step(trial, state, tau, margins)
                for a in self.step_actions:
                    a.user_stepping_action(step)
                t[k] = state.t
                for i, n in enumerate(names):
                    q[n][k] = state.q[i]
            record = TrialRecord(trial, seed, t, q, min_margin)
            for a in self.trial_actions:
                a.end_of_trial(trial, record)
            result.trials.append(record)
        for a in self.run_actions:
            a.end_of_run(self, result)
        return result
