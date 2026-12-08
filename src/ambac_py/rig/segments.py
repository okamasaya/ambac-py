"""Body segment parameters (mass fraction, centre of mass, radii of gyration).

Source: P. de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters",
J. Biomechanics 29(9), 1223-1230 (1996), Table 4 (segment ends at joint centres).
Values transcribed for this package. The male mass fractions sum to 100.00 %, the female ones to 99.99 %
(rounding in the table or a slip in the transcription; rig.build rescales the masses to the total either
way), and the three trunk parts sum to the trunk (checked in tests). Check against the original before
citing them.

Per segment: (mass %, CoM % of the length from the proximal end, r_sag %, r_trans %, r_long %),
radii of gyration as % of the segment length. de Leva's proximal ends: head = vertex, trunk parts =
upper end (CERV, XYPH, OMPH), limbs = the joint nearer the trunk, foot = heel.
"""
from __future__ import annotations

DE_LEVA_1996 = {
    "male": {
        "head":       (6.94, 59.76, 36.2, 37.6, 31.2),
        "trunk":      (43.46, 44.86, 37.2, 34.7, 19.1),
        "upper_trunk": (15.96, 29.99, 71.6, 45.4, 65.9),
        "mid_trunk":  (16.33, 45.02, 48.2, 38.3, 46.8),
        "lower_trunk": (11.17, 61.15, 61.5, 55.1, 58.7),
        "upper_arm":  (2.71, 57.72, 28.5, 26.9, 15.8),
        "forearm":    (1.62, 45.74, 27.6, 26.5, 12.1),
        "hand":       (0.61, 79.00, 62.8, 51.3, 40.1),
        "thigh":      (14.16, 40.95, 32.9, 32.9, 14.9),
        "shank":      (4.33, 44.59, 25.5, 24.9, 10.3),
        "foot":       (1.37, 44.15, 25.7, 24.5, 12.4),
    },
    "female": {
        "head":       (6.68, 58.94, 33.0, 35.9, 31.8),
        "trunk":      (42.57, 41.51, 35.7, 33.9, 17.1),
        "upper_trunk": (15.45, 20.77, 74.6, 50.2, 71.8),
        "mid_trunk":  (14.65, 45.12, 43.3, 35.4, 41.5),
        "lower_trunk": (12.47, 49.20, 43.3, 40.2, 44.4),
        "upper_arm":  (2.55, 57.54, 27.8, 26.0, 14.8),
        "forearm":    (1.38, 45.59, 26.1, 25.7, 9.4),
        "hand":       (0.56, 74.74, 53.1, 45.4, 33.5),
        "thigh":      (14.78, 36.12, 36.9, 36.4, 16.2),
        "shank":      (4.81, 44.16, 27.1, 26.7, 9.3),
        "foot":       (1.29, 40.14, 29.9, 27.9, 13.9),
    },
}

# segments whose de Leva proximal end is the upper end, while the rig bone sits at the lower end
# (the rig measures the segment upwards from the bone, so the CoM fraction is 1 - value)
REVERSED = frozenset({"head", "upper_trunk", "mid_trunk", "lower_trunk"})

WHOLE_BODY = ("head", "upper_trunk", "mid_trunk", "lower_trunk") + tuple(
    s for s in ("upper_arm", "forearm", "hand", "thigh", "shank", "foot") for _ in (0, 1))


def segment(sex: str, name: str):
    """(mass fraction, CoM fraction from the rig bone, r_trans, r_long) as fractions (not %)."""
    try:
        table = DE_LEVA_1996[sex]
    except KeyError:
        raise ValueError(f"sex must be 'male' or 'female', not {sex!r}") from None
    m, c, rs, rt, rl = table[name]
    c = c / 100.0
    if name in REVERSED:
        c = 1.0 - c
    return m / 100.0, c, 0.5 * (rs + rt) / 100.0, rl / 100.0
