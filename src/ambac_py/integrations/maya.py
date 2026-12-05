"""Maya side of the motion check (beta). Called by the plugin file integrations/maya/plug-ins/ambac_check.py.

Everything Maya-specific goes through the ``cmds`` object passed in (maya.cmds in Maya, a fake in the
tests), so this module imports without Maya.

    run(cmds, "C:/path/arm_config.json", start=1, end=120, csv_path="C:/tmp/ambac.csv")

reads the configured attribute of each joint at every frame, judges the motion with
``ambac_py.motion_check`` and colours each joint by its worst layer (wireframe override colour).
"""
from __future__ import annotations

import re

from .. import units as u
from ..motion_check import check_motion, load_config

# Maya time units -> frames per second (currentUnit -q -time)
_FPS = {"game": 15.0, "film": 24.0, "pal": 25.0, "ntsc": 30.0, "show": 48.0, "palf": 50.0, "ntscf": 60.0,
        "sec": 1.0, "millisec": 1000.0}
# wireframe override colours (index colours of Maya's default palette)
COLOURS = {"control": 14, "ligament": 17, "fuse": 21, "over": 13}   # green, yellow, orange, red


def fps(cmds) -> float:
    unit = cmds.currentUnit(query=True, time=True)
    if unit in _FPS:
        return _FPS[unit]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)fps", unit)
    if m:
        return float(m.group(1))
    raise ValueError(f"unknown Maya time unit {unit!r}")


def angle_scale(cmds) -> float:
    """Multiply getAttr values by this to get rad."""
    return u.deg if cmds.currentUnit(query=True, angle=True) in ("deg", "degree") else 1.0


def read_angles(cmds, cfg, frames):
    sc = angle_scale(cmds)
    out = {}
    for j in cfg.joints:
        plug = f"{j.brake.name}.{j.attr}"
        if not cmds.objExists(plug):
            raise ValueError(f"{plug} does not exist in the scene")
        out[j.brake.name] = [float(cmds.getAttr(plug, time=f)) * sc for f in frames]
    return out


def colour_joints(cmds, report):
    for name, (layer, _, _) in report.worst().items():
        cmds.setAttr(f"{name}.overrideEnabled", 1)
        cmds.setAttr(f"{name}.overrideColor", COLOURS[layer])


def clear_colours(cmds, config):
    for j in load_config(config).joints:
        cmds.setAttr(f"{j.brake.name}.overrideEnabled", 0)


def run(cmds, config, start=None, end=None, csv_path=None, colour=True):
    """Check the scene's animation between start and end (default: the playback range). Returns the report."""
    cfg = load_config(config)
    if start is None:
        start = cmds.playbackOptions(query=True, minTime=True)
    if end is None:
        end = cmds.playbackOptions(query=True, maxTime=True)
    frames = list(range(int(round(start)), int(round(end)) + 1))
    if len(frames) < 2:
        raise ValueError("need at least 2 frames")
    rate = fps(cmds)
    t = [(f - frames[0]) / rate for f in frames]
    report = check_motion(cfg, t, read_angles(cmds, cfg, frames), frames=frames)
    if colour:
        colour_joints(cmds, report)
    if csv_path:
        report.to_csv(csv_path)
    return report
