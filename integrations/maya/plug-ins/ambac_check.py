"""AMBAC motion check for Maya (beta).

Install: drag install_ambac.py (in the kit's top folder) into the Maya viewport, or load this file with
Windows > Settings/Preferences > Plug-in Manager > Browse. An "AMBAC" menu appears in the main menu bar.

In the Script Editor (MEL or Python):

    ambacCheck -demo;                                                   // example arm in a new scene + check
    ambacCheck;                                                         // bundled examples/arm_config.json
    ambacCheck -config "C:/ambac/examples/arm_config.json";
    ambacCheck -config "C:/ambac/examples/arm_config.json" -start 1 -end 120 -csv "C:/ambac/result.csv";
    ambacCheck -live;                                                   // colours follow the time slider
    ambacCheck -clear;                                                  // remove the colours (and stop -live)

Joints are coloured by their worst layer over the range: green = the servo can stop it in its range,
yellow = needs the end stop (ligament), orange = the replaceable part (fuse) slips, red = hits the hard end.
The table (one row per frame and joint) goes to -csv; a summary is printed in the Script Editor.

    ambacMotion -file "C:/tmp/yaw90.json";                              // robot motion recorded from ROS 2 -> keyframes
    ambacMotion -file "C:/tmp/yaw90.json" -start 101 -name "try2";
"""
import os
import sys

import maya.api.OpenMaya as om
import maya.cmds as cmds

VERSION = "0.5-beta"

_KIT = EXAMPLE_CONFIG = ""


def _set_kit(plugin_path):
    """Find the kit from the plugin's file or folder; ambac_py is in ../scripts next to plug-ins/."""
    global _KIT, EXAMPLE_CONFIG
    here = os.path.abspath(plugin_path)
    if here.lower().endswith(".py"):
        here = os.path.dirname(here)
    _KIT = os.path.normpath(os.path.join(here, ".."))
    scripts = os.path.join(_KIT, "scripts")
    if os.path.isdir(scripts) and scripts not in sys.path:
        sys.path.insert(0, scripts)
    EXAMPLE_CONFIG = os.path.join(_KIT, "examples", "arm_config.json").replace("\\", "/")

CMD, CMD_MOTION = "ambacCheck", "ambacMotion"
MENU = "ambacMainMenu"
OPTVAR = "ambacConfigPath"
_LIVE = {"job": None, "report": None}     # live mode: the scriptJob and the report it shows


def maya_useNewAPI():  # noqa: N802 - name required by Maya
    pass


def _glue():
    try:
        from ambac_py.integrations import maya as am
    except ImportError as exc:
        raise RuntimeError("ambacCheck: cannot import ambac_py (" + str(exc) + "). Keep the kit's folders "
                           "together; if numpy is missing: mayapy -m pip install numpy") from exc
    return am


class AmbacCheck(om.MPxCommand):
    def doIt(self, args):  # noqa: N802
        db = om.MArgDatabase(self.syntax(), args)
        config = db.flagArgumentString("-config", 0) if db.isFlagSet("-config") else EXAMPLE_CONFIG
        am = _glue()
        if db.isFlagSet("-clear"):
            _stop_live()
            am.clear_colours(cmds, config)
            return
        if db.isFlagSet("-demo"):
            am.build_demo(cmds)
            config = EXAMPLE_CONFIG
        start = db.flagArgumentDouble("-start", 0) if db.isFlagSet("-start") else None
        end = db.flagArgumentDouble("-end", 0) if db.isFlagSet("-end") else None
        csv_path = db.flagArgumentString("-csv", 0) if db.isFlagSet("-csv") else None
        live = db.isFlagSet("-live")
        _stop_live()
        report = am.run(cmds, config, start=start, end=end, csv_path=csv_path, colour=not live)
        if live:
            _start_live(am, report)
        om.MGlobal.displayInfo("ambacCheck\n" + report.summary())
        self.setResult(report.summary())


def _syntax():
    s = om.MSyntax()
    s.addFlag("-cfg", "-config", om.MSyntax.kString)
    s.addFlag("-s", "-start", om.MSyntax.kDouble)
    s.addFlag("-end", "-endFrame", om.MSyntax.kDouble)      # Maya needs 4+ letters in long names, so "-end" is the short one
    s.addFlag("-csv", "-csvPath", om.MSyntax.kString)
    s.addFlag("-clr", "-clear")
    s.addFlag("-dm", "-demo")
    s.addFlag("-lv", "-live")
    return s


class AmbacMotion(om.MPxCommand):
    """Import a recorded motion (ambac-motion JSON) as keyframes; returns the new top group."""

    def doIt(self, args):  # noqa: N802
        db = om.MArgDatabase(self.syntax(), args)
        if not db.isFlagSet("-file"):
            raise RuntimeError("ambacMotion: give the motion file, e.g. ambacMotion -file \"C:/tmp/yaw90.json\"")
        _glue()
        from ambac_py.integrations import maya_motion as mm
        top, info = mm.import_motion(cmds, db.flagArgumentString("-file", 0),
                                     start=db.flagArgumentDouble("-start", 0) if db.isFlagSet("-start") else None,
                                     name=db.flagArgumentString("-name", 0) if db.isFlagSet("-name") else None)
        om.MGlobal.displayInfo("ambacMotion\n" + mm.summary(info))
        self.setResult(top)


def _syntax_motion():
    s = om.MSyntax()
    s.addFlag("-f", "-file", om.MSyntax.kString)
    s.addFlag("-s", "-start", om.MSyntax.kDouble)
    s.addFlag("-n", "-name", om.MSyntax.kString)
    return s


# --- live mode: recolour on every time change from the report computed once ---

def _stop_live():
    job = _LIVE["job"]
    if job is not None and cmds.scriptJob(exists=job):
        cmds.scriptJob(kill=job, force=True)
    _LIVE["job"] = _LIVE["report"] = None


def _start_live(am, report):
    _LIVE["report"] = report

    def on_time(*_):
        if _LIVE["report"] is None:
            return
        try:
            am.colour_frame(cmds, _LIVE["report"], cmds.currentTime(query=True))
        except Exception as exc:  # e.g. a joint was deleted: stop instead of failing on every frame
            _LIVE["report"] = None
            cmds.evalDeferred(_stop_live)  # not from inside the job's own callback
            om.MGlobal.displayWarning("ambacCheck -live stopped: " + str(exc))

    _LIVE["job"] = cmds.scriptJob(event=["timeChanged", on_time], killWithScene=True)
    on_time()


def _creator():
    return AmbacCheck()


def _creator_motion():
    return AmbacMotion()


# --- menu (interactive Maya only) ---

def _config():
    if cmds.optionVar(exists=OPTVAR):
        path = cmds.optionVar(query=OPTVAR)
        if os.path.isfile(path):
            return path
    return EXAMPLE_CONFIG


def _report(fn):
    def run(*_):
        try:
            fn()
        except Exception as exc:  # show it to the user instead of a silent menu click
            om.MGlobal.displayError("ambacCheck: " + str(exc))
    return run


def _menu_demo():
    cmds.ambacCheck(demo=True)


def _menu_check():
    cmds.ambacCheck(config=_config())


def _menu_choose():
    got = cmds.fileDialog2(fileMode=1, caption="AMBAC: 設定の JSON を選ぶ", fileFilter="JSON (*.json)",
                           startingDirectory=os.path.dirname(_config()))
    if got:
        cmds.optionVar(stringValue=(OPTVAR, got[0]))
        om.MGlobal.displayInfo("ambacCheck: config = " + got[0])
        cmds.ambacCheck(config=got[0])


def _menu_live():
    cmds.ambacCheck(config=_config(), live=True)
    om.MGlobal.displayInfo("ambacCheck: live; colours follow the time slider. After editing keys, "
                           "choose Live again. Clear colours stops it.")


def _menu_csv():
    got = cmds.fileDialog2(fileMode=0, caption="AMBAC: CSV の保存先", fileFilter="CSV (*.csv)")
    if got:
        cmds.ambacCheck(config=_config(), csv=got[0])
        om.MGlobal.displayInfo("ambacCheck: CSV -> " + got[0])


def _menu_clear():
    cmds.ambacCheck(config=_config(), clear=True)


def _menu_motion():
    got = cmds.fileDialog2(fileMode=1, caption="AMBAC: ROS 2 で記録した動きを選ぶ", fileFilter="JSON (*.json)",
                           startingDirectory=os.path.dirname(EXAMPLE_CONFIG))
    if got:
        cmds.ambacMotion(file=got[0])


def _menu_selftest():
    if cmds.file(query=True, modified=True):
        raise RuntimeError("保存していない変更があります。保存するか新しいシーンにしてから、もう一度選んでください")
    import importlib.util
    spec = importlib.util.spec_from_file_location("ambac_smoke_test", os.path.join(_KIT, "tools", "smoke_test.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok, path = mod.run_checks(cmds)
    cmds.confirmDialog(title="AMBAC", button=["OK"], message=(
        ("合格 / PASS" if ok else "失敗 / FAIL") + "\n\n結果のファイル（これを送ってください）:\n" + path))


def _menu_folder():
    path = _KIT
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606 - opens Explorer on the kit folder
    else:
        import subprocess
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


def _add_menu():
    if cmds.about(batch=True):
        return
    if cmds.menu(MENU, exists=True):
        cmds.deleteUI(MENU)
    cmds.menu(MENU, label="AMBAC", parent="MayaWindow", tearOff=True)
    cmds.menuItem(label="見本で試す（新しいシーンで） / Demo", command=_report(_menu_demo))
    cmds.menuItem(divider=True)
    cmds.menuItem(label="動きを調べる / Check", command=_report(_menu_check))
    cmds.menuItem(label="設定の JSON を選んで調べる… / Choose config…", command=_report(_menu_choose))
    cmds.menuItem(label="タイムラインで色を追う / Live", command=_report(_menu_live))
    cmds.menuItem(label="CSV に書き出す… / Export CSV…", command=_report(_menu_csv))
    cmds.menuItem(label="色を消す / Clear colours", command=_report(_menu_clear))
    cmds.menuItem(divider=True)
    cmds.menuItem(label="ROS 2 の動きを読み込む… / Import robot motion…", command=_report(_menu_motion))
    cmds.menuItem(divider=True)
    cmds.menuItem(label="動作を確かめて結果を保存 / Self-test", command=_report(_menu_selftest))
    cmds.menuItem(label="キットのフォルダを開く / Open kit folder", command=_report(_menu_folder))
    cmds.menuItem(label="AMBAC motion check " + VERSION, enable=False)


def initializePlugin(obj):  # noqa: N802
    fn = om.MFnPlugin(obj, "AMBAC", VERSION, "Any")
    _set_kit(globals().get("__file__") or fn.loadPath())   # not every Maya sets __file__ for plug-ins
    fn.registerCommand(CMD, _creator, _syntax)
    fn.registerCommand(CMD_MOTION, _creator_motion, _syntax_motion)
    try:
        _add_menu()
    except Exception as exc:  # the command still works without the menu
        om.MGlobal.displayWarning("ambacCheck: could not add the AMBAC menu (" + str(exc) + ")")


def uninitializePlugin(obj):  # noqa: N802
    _stop_live()
    if not cmds.about(batch=True) and cmds.menu(MENU, exists=True):
        cmds.deleteUI(MENU)
    fn = om.MFnPlugin(obj)
    fn.deregisterCommand(CMD)
    fn.deregisterCommand(CMD_MOTION)
