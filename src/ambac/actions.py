"""User hooks: the counterparts of Geant4's Stepping/Event/RunAction.

StepAction runs every engine step (where a real-time calibrator or a
monitor plugs in), TrialAction at the start and end of each trial, RunAction
at the start and end of the whole run.
"""
from __future__ import annotations


class StepAction:
    def user_stepping_action(self, step) -> None:
        """Called after every engine step with a Step record."""


class TrialAction:
    def begin_of_trial(self, trial_id: int, seed: int) -> None:
        pass

    def end_of_trial(self, trial_id: int, record) -> None:
        pass


class RunAction:
    def begin_of_run(self, run) -> None:
        pass

    def end_of_run(self, run, result) -> None:
        pass
