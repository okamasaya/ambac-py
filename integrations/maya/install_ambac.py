"""Install the AMBAC motion check in Maya: drag this file into the Maya viewport.

It loads plug-ins/ambac_check.py from this kit, ticks "Auto load" so Maya loads it again next time,
and the plugin adds an "AMBAC" menu to the main menu bar. Keep the kit's folders together; if you move
the kit, drag this file in again.

Without drag and drop (Script Editor, Python tab):
    exec(open(r"C:/ambac/ambac_maya_beta_x/install_ambac.py", encoding="utf-8").read()); install()
"""
import os

PLUGIN = "ambac_check"


def _kit_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # exec() from the Script Editor
        import inspect
        return os.path.dirname(os.path.abspath(inspect.getsourcefile(_kit_dir)))


def install():
    import maya.cmds as cmds
    import maya.api.OpenMaya as om
    path = os.path.join(_kit_dir(), "plug-ins", PLUGIN + ".py").replace("\\", "/")
    if not os.path.isfile(path):
        raise RuntimeError("AMBAC: " + path + " not found; keep the kit's folders together")
    if cmds.pluginInfo(PLUGIN, query=True, loaded=True):
        old = cmds.pluginInfo(PLUGIN, query=True, path=True).replace("\\", "/")
        if old != path:  # an older kit is loaded: swap it for this one
            cmds.unloadPlugin(PLUGIN, force=True)
    if not cmds.pluginInfo(PLUGIN, query=True, loaded=True):
        cmds.loadPlugin(path)
    cmds.pluginInfo(path, edit=True, autoload=True)
    om.MGlobal.displayInfo("AMBAC: installed " + path + ". Try the AMBAC menu > Demo, or: ambacCheck -demo;")
    return path


def onMayaDroppedPythonFile(*_):  # noqa: N802 - name required by Maya's drag and drop
    install()
