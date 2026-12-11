"""ambac_py: AMBAC physical-AI toolkit (Python API).

The user-facing structure follows Geant4: the user writes a few classes
(body, limits, motion, actions) and hands them to a RunManager, which drives
an engine adapter. See NOTICE for what is (and is not) taken from Geant4.
"""
from __future__ import annotations

from . import units
from .body import Body, BodyConstruction, Joint
from .limits import JointLimit, LimitList
from . import braking
from .motion import MotionGenerator
from .actions import RunAction, StepAction, TrialAction
from .run import RunManager, RunResult

__version__ = "0.0.2.dev0"

__all__ = [
    "units",
    "Body",
    "BodyConstruction",
    "Joint",
    "JointLimit",
    "LimitList",
    "braking",
    "MotionGenerator",
    "StepAction",
    "TrialAction",
    "RunAction",
    "RunManager",
    "RunResult",
    "__version__",
]
