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


# --- the demo scene of BETA_TEST.md step 2 (three joints, elbow 0 -> 145 deg in frames 1-7 at 24 fps) ---
DEMO_JOINTS = (("R_shoulder", (0.0, 15.0, 0.0)), ("R_elbow", (3.0, 15.0, 0.0)), ("R_wrist", (6.0, 15.0, 0.0)))
DEMO_KEYS = {("R_elbow", "rotateY"): ((1, 0.0), (7, 145.0))}
DEMO_RANGE = (1, 24)


def build_demo(cmds):
    """Make the example arm in the current scene. Refuses if joints of the same names already exist,
    so nothing of the user's is overwritten (use File > New Scene first)."""
    taken = [n for n, _ in DEMO_JOINTS if cmds.objExists(n)]
    if taken:
        raise ValueError("the scene already has " + ", ".join(taken) +
                         "; open a new scene (File > New Scene) and run the demo again")
    cmds.currentUnit(time="film")                       # 24 fps
    cmds.playbackOptions(minTime=DEMO_RANGE[0], maxTime=DEMO_RANGE[1],
                         animationStartTime=DEMO_RANGE[0], animationEndTime=DEMO_RANGE[1])
    cmds.select(clear=True)
    for name, pos in DEMO_JOINTS:
        made = cmds.joint(name=name, position=pos)
        if made != name:
            raise ValueError(f"could not name the joint {name!r} (Maya made {made!r})")
    for (name, attr), keys in DEMO_KEYS.items():
        for frame, value in keys:
            cmds.setKeyframe(name, attribute=attr, time=frame, value=value,
                             inTangentType="linear", outTangentType="linear")
    cmds.select(clear=True)
    return [n for n, _ in DEMO_JOINTS]


# --- live mode: colour by the layer of the current frame (the plugin calls this on every time change) ---

def frame_index(report, frame) -> int:
    """Row of the report for a Maya frame; frames outside the checked range use the nearest end."""
    fr = report.frames or list(range(len(report.t)))
    f = int(round(float(frame)))
    if f <= fr[0]:
        return 0
    if f >= fr[-1]:
        return len(fr) - 1
    return fr.index(f) if f in fr else min(range(len(fr)), key=lambda i: abs(fr[i] - f))


def colour_frame(cmds, report, frame):
    """Colour each joint by its layer at this frame (not the worst over the range). Returns {joint: layer}."""
    row = report.layer[frame_index(report, frame)]
    out = {}
    for name, layer in zip(report.names, row):
        cmds.setAttr(f"{name}.overrideEnabled", 1)
        cmds.setAttr(f"{name}.overrideColor", COLOURS[layer])
        out[name] = layer
    return out
