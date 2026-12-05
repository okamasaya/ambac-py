"""AMBAC motion check for Maya (beta).

Load with Windows > Settings/Preferences > Plug-in Manager > Browse (this file). Then, in the Script Editor
(MEL or Python):

    ambacCheck -config "C:/ambac/examples/arm_config.json";
    ambacCheck -config "C:/ambac/examples/arm_config.json" -start 1 -end 120 -csv "C:/ambac/result.csv";
    ambacCheck -config "C:/ambac/examples/arm_config.json" -clear;    // remove the colours

Joints are coloured by their worst layer over the range: green = the servo can stop it in its range,
yellow = needs the end stop (ligament), orange = the replaceable part (fuse) slips, red = hits the hard end.
The table (one row per frame and joint) goes to -csv; a summary is printed in the Script Editor.
"""
import os
import sys

import maya.api.OpenMaya as om
import maya.cmds as cmds

# the kit keeps the ambac_py package in ../scripts next to this folder
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.normpath(os.path.join(_HERE, "..", "scripts"))
if os.path.isdir(_SCRIPTS) and _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

CMD = "ambacCheck"


def maya_useNewAPI():  # noqa: N802 - name required by Maya
    pass


class AmbacCheck(om.MPxCommand):
    def doIt(self, args):  # noqa: N802
        db = om.MArgDatabase(self.syntax(), args)
        if not db.isFlagSet("-config"):
            raise RuntimeError("ambacCheck: -config <path to the JSON> is required")
        config = db.flagArgumentString("-config", 0)
        try:
            from ambac_py.integrations import maya as am
        except ImportError as exc:
            raise RuntimeError("ambacCheck: cannot import ambac_py (" + str(exc) + "). "
                               "If numpy is missing: mayapy -m pip install numpy") from exc
        if db.isFlagSet("-clear"):
            am.clear_colours(cmds, config)
            return
        start = db.flagArgumentDouble("-start", 0) if db.isFlagSet("-start") else None
        end = db.flagArgumentDouble("-end", 0) if db.isFlagSet("-end") else None
        csv_path = db.flagArgumentString("-csv", 0) if db.isFlagSet("-csv") else None
        report = am.run(cmds, config, start=start, end=end, csv_path=csv_path)
        om.MGlobal.displayInfo("ambacCheck\n" + report.summary())
        self.setResult(report.summary())


def _syntax():
    s = om.MSyntax()
    s.addFlag("-cfg", "-config", om.MSyntax.kString)
    s.addFlag("-s", "-start", om.MSyntax.kDouble)
    s.addFlag("-e", "-end", om.MSyntax.kDouble)
    s.addFlag("-csv", "-csvPath", om.MSyntax.kString)
    s.addFlag("-clr", "-clear")
    return s


def initializePlugin(obj):  # noqa: N802
    om.MFnPlugin(obj, "AMBAC", "0.1-beta", "Any").registerCommand(CMD, AmbacCheck, _syntax)


def uninitializePlugin(obj):  # noqa: N802
    om.MFnPlugin(obj).deregisterCommand(CMD)
