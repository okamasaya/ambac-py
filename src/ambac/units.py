"""Unit system in the style of CLHEP SystemOfUnits.

Values are stored internally in SI (m, kg, s, rad). Multiply by a unit when
writing a value, divide by a unit when reading it:

    length = 30 * cm          # stored as 0.3
    print(length / mm)        # 300.0

Independent re-implementation of the CLHEP convention; no CLHEP code is used.
"""
from __future__ import annotations

import math

# base units (internal = SI)
m = meter = 1.0
kg = kilogram = 1.0
s = second = 1.0
rad = radian = 1.0

# length
cm = 1e-2 * m
mm = 1e-3 * m
km = 1e3 * m

# mass
g = gram = 1e-3 * kg

# time
ms = 1e-3 * s
us = 1e-6 * s
minute = 60 * s

# angle
deg = degree = math.pi / 180.0 * rad

# derived
N = newton = kg * m / s**2
J = joule = N * m
W = watt = J / s
Hz = 1.0 / s
kHz = 1e3 * Hz
g0 = 9.80665 * m / s**2  # standard gravity

__all__ = [
    "m", "meter", "kg", "kilogram", "s", "second", "rad", "radian",
    "cm", "mm", "km", "g", "gram", "ms", "us", "minute",
    "deg", "degree", "N", "newton", "J", "joule", "W", "watt", "Hz", "kHz", "g0",
]
