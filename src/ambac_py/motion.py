"""Reference motion: the counterpart of Geant4's PrimaryGeneratorAction."""
from __future__ import annotations


class MotionGenerator:
    """User class: initial state, commands and disturbances.

    The default releases every joint from initial_angle (rad) with no command.
    """

    def __init__(self, initial_angle: float = 0.3) -> None:
        self.initial_angle = initial_angle

    def initial_state(self, body) -> dict[str, tuple[float, float]]:
        """Return {joint: (angle rad, angular velocity rad/s)} at t = 0."""
        return {j.name: (self.initial_angle, 0.0) for j in body.joints}

    def command(self, t: float, state) -> dict[str, float]:
        """Return {joint: torque N m} to apply at time t. Default: none."""
        return {}
