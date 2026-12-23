"""The Maya plugin file, installer and demo, run against a fake Maya (maya.cmds + maya.api.OpenMaya).

Real Maya is not available in CI; these catch layout, flag and glue mistakes before a tester does.
The real-Maya check is integrations/maya/tools/smoke_test.py (run with mayapy).
"""
import importlib.util
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from ambac_py.integrations import maya as am

ROOT = Path(__file__).resolve().parents[1]
EXPECT = "R_elbow: ligament, -7.1 at 7"


class Scene:
    """maya.cmds calls used by the plugin, the glue, the installer and the smoke test."""

    def __init__(self):
        self.attrs, self.keys, self.joints = {}, {}, []
        self.time_unit, self.rng, self.optvars, self.plugins, self.menus = "film", [1.0, 48.0], {}, {}, []
        self.commands, self.nodes, self.sizes = {}, {}, {}

    # units, time range
    def currentUnit(self, query=False, time=None, angle=None, linear=None):  # noqa: N802
        if query:
            return self.time_unit if time else self.linear if linear else "deg"
        if time:
            self.time_unit = time

    def playbackOptions(self, query=False, minTime=None, maxTime=None, animationStartTime=None, **_):  # noqa: N802, N803
        if query:
            return self.rng[0] if minTime or animationStartTime else self.rng[1]
        self.rng = [float(minTime), float(maxTime)]

    # scene
    def objExists(self, name):  # noqa: N802
        node = name.split(".")[0]
        return node in self.nodes or node in self.joints and ("." not in name or name.split(".")[1].startswith(("rotate", "over")))

    def select(self, clear=False):
        pass

    def joint(self, name, position):
        self.joints.append(name)
        return name

    def setKeyframe(self, node, attribute, time, value, **_):  # noqa: N802
        self.keys.setdefault(f"{node}.{attribute}", []).append((float(time), float(value)))
        self.keys[f"{node}.{attribute}"].sort()

    def getAttr(self, plug, time=None):  # noqa: N802
        if plug in self.keys:                                   # linear tangents
            k = self.keys[plug]
            if time is None or time <= k[0][0]:
                return k[0][1]
            for (t0, v0), (t1, v1) in zip(k, k[1:]):
                if time <= t1:
                    return v0 + (v1 - v0) * (time - t0) / (t1 - t0)
            return k[-1][1]
        return self.attrs.get(plug, 0.0)

    def setAttr(self, plug, *value, type=None):  # noqa: N802
        if plug.split(".")[0] not in [*self.joints, *self.nodes]:
            raise RuntimeError(f"No object matches name: {plug}")
        assert len(value) == (3 if type == "double3" else 1)
        for c, v in zip("XYZ", value if type else ()):
            self.attrs[plug + c] = v
        self.attrs[plug] = value if type else value[0]

    # DAG nodes (motion import): name -> parent; positions follow Maya's rules (rotateOrder: first letter first)
    linear, up = "cm", "y"

    def upAxis(self, query=False, axis=False):  # noqa: N802
        return self.up

    def createNode(self, kind, name, parent=None):  # noqa: N802
        while name in self.nodes or name in self.joints:
            name += "1"
        assert parent is None or parent in self.nodes
        self.nodes[name] = parent
        return name

    def _poly(self, kind, sizes, constructionHistory):  # noqa: N803
        assert constructionHistory is False and all(v > 0 for v in sizes)
        name = self.createNode("transform", f"{kind}{len(self.nodes)}")
        self.sizes[name] = (kind, *sizes)
        return [name]

    def polyCube(self, width, height, depth, **kw):  # noqa: N802
        return self._poly("cube", (width, height, depth), **kw)

    def polySphere(self, radius, **kw):  # noqa: N802
        return self._poly("sphere", (radius,), **kw)

    def polyCylinder(self, radius, height, axis, **kw):  # noqa: N802
        assert axis == (0, 0, 1)
        return self._poly("cylinder", (radius, height), **kw)

    def parent(self, node, to, relative):
        assert relative and node in self.nodes and to in self.nodes
        self.nodes[node] = to
        return [node]

    def shadingNode(self, kind, asShader, name):  # noqa: N802, N803
        return self.createNode(kind, name)

    def sets(self, *members, name=None, forceElement=None, **_):  # noqa: N803
        if name:
            return self.createNode("set", name)
        assert forceElement in self.nodes and members[0] in self.nodes

    def connectAttr(self, a, b, force):  # noqa: N802
        assert a.split(".")[0] in self.nodes and b.split(".")[0] in self.nodes

    def delete(self, node):
        for kid in [k for k, v in self.nodes.items() if v == node]:
            self.delete(kid)
        del self.nodes[node]

    def world(self, node):
        import numpy as np
        M = np.eye(4)
        while node:
            v = {k: self.getAttr(f"{node}.{k}", time=self.now) for k in (a + c for a in ("translate", "rotate") for c in "XYZ")}
            R = np.eye(3)
            for ax in ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")[int(self.attrs.get(node + ".rotateOrder", 0))]:
                a, (i, j) = np.radians(v["rotate" + ax.upper()]), {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[ax]
                T = np.eye(3)
                T[i, i] = T[j, j] = np.cos(a)
                T[j, i], T[i, j] = np.sin(a), -np.sin(a)
                R = T @ R
            L = np.eye(4)
            L[:3, :3], L[:3, 3] = R, [v["translate" + c] for c in "XYZ"]
            M, node = L @ M, self.nodes[node]
        return M

    def xform(self, node, query, worldSpace, translation):  # noqa: N803
        return self.world(node)[:3, 3].tolist()

    # time slider and script jobs (live mode)
    now, jobs = 1.0, {}
    no_file, modified, dialogs = False, False, ()

    def file(self, query=False, modified=False, new=False, force=False):
        if query:
            return self.modified
        self.joints, self.keys, self.attrs, self.nodes, self.sizes = [], {}, {}, {}, {}

    def confirmDialog(self, message, **_):  # noqa: N802
        self.dialogs += (message,)

    def currentTime(self, value=None, query=False):  # noqa: N802
        if query:
            return self.now
        self.now = float(value)
        for ev, cb in list(self.jobs.values()):
            if ev == "timeChanged":
                cb()

    def scriptJob(self, event=None, killWithScene=False, exists=None, kill=None, force=False):  # noqa: N802, N803
        if exists is not None:
            return exists in self.jobs
        if kill is not None:
            del self.jobs[kill]
            return None
        self.jobs = dict(self.jobs)
        n = max(self.jobs, default=0) + 1
        self.jobs[n] = (event[0], event[1])
        return n

    def evalDeferred(self, fn):  # noqa: N802
        fn()

    # UI and plugins
    def about(self, batch=False, **kw):
        return self.batch if batch else "fake " + next(iter(kw))

    def optionVar(self, exists=None, query=None, stringValue=None):  # noqa: N803
        if stringValue:
            self.optvars[stringValue[0]] = stringValue[1]
        return exists in self.optvars if exists else self.optvars.get(query)

    def menu(self, name, exists=False, **kw):
        if exists:
            return name in self.menus
        self.menus.append(name)

    def menuItem(self, **kw):  # noqa: N802
        pass

    def deleteUI(self, name):  # noqa: N802
        self.menus.remove(name)

    def pluginInfo(self, name, query=False, loaded=False, path=False, edit=False, autoload=None,  # noqa: N802
                   version=False):
        if version:
            return self.module.VERSION
        if edit:
            self.autoload = (name, autoload)
            return None
        stem = Path(name).stem
        if loaded:
            return stem in self.plugins
        return self.plugins[stem]

    def loadPlugin(self, path):  # noqa: N802
        spec = importlib.util.spec_from_file_location("ambac_check_plugin", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.load_path = str(path)
        if self.no_file:                                        # some Mayas do not set __file__ for plug-ins
            del mod.__file__
        mod.initializePlugin(object())
        self.plugins[Path(path).stem] = str(path).replace("\\", "/")
        self.module = mod

    def unloadPlugin(self, name, force=False):  # noqa: N802
        self.module.uninitializePlugin(object())
        del self.plugins[name]

    def __getattr__(self, cmd):                                 # registered commands: cmds.ambacCheck(**flags)
        if cmd in self.commands:
            cls, syntax = self.commands[cmd]
            def call(**flags):
                inst = cls()
                inst.syntax = lambda: syntax
                inst.doIt(flags)
                return getattr(inst, "result", None)
            return call
        raise AttributeError(cmd)


def fake_openmaya(scene):
    om = types.ModuleType("maya.api.OpenMaya")

    class MSyntax:
        kString, kDouble = "s", "d"

        def __init__(self):
            self.flags = {}

        def addFlag(self, short, long, kind=None):  # noqa: N802
            # Maya's rule: short names have at most 3 letters, long names at least 4
            if len(short.lstrip("-")) > 3 or len(long.lstrip("-")) < 4:
                raise RuntimeError(f"addFlag({short}, {long}) failed")
            self.flags[long.lstrip("-")] = (short.lstrip("-"), kind)

    class MArgDatabase:
        def __init__(self, syntax, args):
            self.s = syntax                                     # Maya takes short or long flag names
            self.a = {self._long(k): v for k, v in args.items()}

        def _long(self, name):
            n = name.lstrip("-")
            if n in self.s.flags:
                return n
            longs = [k for k, v in self.s.flags.items() if v[0] == n]
            assert longs, f"unknown flag {name}"
            return longs[0]

        def isFlagSet(self, name):  # noqa: N802
            return self._long(name) in self.a

        def flagArgumentString(self, name, i):  # noqa: N802
            assert self.s.flags[self._long(name)][1] == "s"
            return str(self.a[self._long(name)])

        def flagArgumentDouble(self, name, i):  # noqa: N802
            assert self.s.flags[self._long(name)][1] == "d"
            return float(self.a[self._long(name)])

    class MPxCommand:
        def setResult(self, r):  # noqa: N802
            self.result = r

    class MFnPlugin:
        def __init__(self, obj, *a):
            pass

        def loadPath(self):  # noqa: N802
            return scene.load_path

        def registerCommand(self, name, creator, syntax):  # noqa: N802
            scene.commands[name] = (lambda: creator(), syntax())

        def deregisterCommand(self, name):  # noqa: N802
            del scene.commands[name]

    class MGlobal:
        log = []
        displayInfo = displayWarning = displayError = staticmethod(lambda m: MGlobal.log.append(m))  # noqa: N815

    om.MSyntax, om.MArgDatabase, om.MPxCommand, om.MFnPlugin, om.MGlobal = (
        MSyntax, MArgDatabase, MPxCommand, MFnPlugin, MGlobal)
    return om


@pytest.fixture(params=[False, True], ids=["ui", "batch"])
def maya(request, monkeypatch, tmp_path):
    """A fake Maya, and the kit unpacked from the zip (so the test sees what the students get)."""
    scene = Scene()
    scene.batch = request.param
    pkg, api = types.ModuleType("maya"), types.ModuleType("maya.api")
    pkg.cmds, pkg.api, api.OpenMaya = scene, api, fake_openmaya(scene)
    for name, mod in {"maya": pkg, "maya.cmds": scene, "maya.api": api, "maya.api.OpenMaya": api.OpenMaya}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_maya_kit.py"), str(tmp_path)], check=True)
    (z,) = tmp_path.glob("ambac_maya_beta_*.zip")
    zipfile.ZipFile(z).extractall(tmp_path / "x")
    (kit,) = (tmp_path / "x").iterdir()
    return scene, kit


def _install(kit):
    spec = importlib.util.spec_from_file_location("install_ambac", kit / "install_ambac.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.onMayaDroppedPythonFile()                               # what Maya calls on drag and drop
    return mod


def test_install_then_demo_gives_the_documented_result(maya):
    scene, kit = maya
    _install(kit)
    assert scene.plugins["ambac_check"].endswith("plug-ins/ambac_check.py")
    assert scene.autoload[1] is True
    assert scene.menus == ([] if scene.batch else ["ambacMainMenu"])
    summary = scene.ambacCheck(demo=True)
    assert EXPECT in summary
    assert scene.rng == [1.0, 24.0] and scene.time_unit == "film"
    assert scene.attrs["R_elbow.overrideColor"] == am.COLOURS["ligament"]
    assert scene.attrs["R_shoulder.overrideColor"] == am.COLOURS["control"]
    csv = kit / "out.csv"
    scene.ambacCheck(csv=str(csv), start=1, end=24)
    assert len(csv.read_text(encoding="utf-8").splitlines()) == 1 + 24 * 3
    scene.ambacCheck(clear=True)
    assert scene.attrs["R_elbow.overrideEnabled"] == 0
    with pytest.raises(ValueError, match="New Scene"):
        scene.ambacCheck(demo=True)                             # never overwrites existing joints
    _install(kit)                                               # dragging in twice is harmless
    scene.unloadPlugin("ambac_check")
    assert scene.menus == [] and scene.commands == {}


def test_menu_items_run(maya):
    scene, kit = maya
    if scene.batch:
        pytest.skip("no menu in batch mode")
    _install(kit)
    mod = scene.module
    mod._report(mod._menu_demo)()
    assert scene.attrs["R_elbow.overrideColor"] == am.COLOURS["ligament"]
    mod._report(mod._menu_clear)()
    assert scene.attrs["R_elbow.overrideEnabled"] == 0
    mod._report(mod._menu_demo)()                               # error goes to displayError, not raised
    assert any("New Scene" in m for m in mod.om.MGlobal.log)


def test_live_mode_follows_the_time_slider(maya):
    scene, kit = maya
    _install(kit)
    scene.ambacCheck(demo=True, live=True)
    assert len(scene.jobs) == 1
    colour = lambda: scene.attrs["R_elbow.overrideColor"]  # noqa: E731
    scene.currentTime(1)
    assert colour() == am.COLOURS["control"]               # still at frame 1
    scene.currentTime(7)
    assert colour() == am.COLOURS["ligament"]              # the frame named in BETA_TEST.md
    scene.currentTime(500)                                 # past the range: last checked frame
    assert colour() in am.COLOURS.values()
    scene.ambacCheck(live=True)                            # again: still only one job
    assert len(scene.jobs) == 1
    scene.joints.remove("R_wrist")                         # a joint is deleted: live stops by itself
    scene.currentTime(2)
    assert scene.jobs == {} and any("live stopped" in m for m in scene.module.om.MGlobal.log)
    scene.joints.append("R_wrist")
    scene.ambacCheck(live=True)
    scene.ambacCheck(clear=True)                           # clear stops it too
    assert scene.jobs == {}
    scene.ambacCheck(live=True)
    scene.unloadPlugin("ambac_check")                      # and so does unloading
    assert scene.jobs == {}


def test_kit_is_found_without_dunder_file(maya):
    scene, kit = maya
    for path in (kit / "plug-ins" / "ambac_check.py", kit / "plug-ins"):       # loadPath: the file or its folder
        scene.no_file = True
        scene.loadPlugin(str(kit / "plug-ins" / "ambac_check.py"))
        scene.module._set_kit(str(path))
        assert Path(scene.module.EXAMPLE_CONFIG) == kit / "examples" / "arm_config.json"
        scene.unloadPlugin("ambac_check")


def _smoke(kit):
    spec = importlib.util.spec_from_file_location("smoke", kit / "tools" / "smoke_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_self_test_writes_a_report(maya):
    scene, kit = maya
    ok, path = _smoke(kit).run_checks(scene)
    text = Path(path).read_text(encoding="utf-8-sig")
    assert ok, text
    assert "OK  motion" in text
    assert Path(path).parent == kit and EXPECT in text and "SMOKE TEST: PASS" in text
    assert not list(kit.glob("*.csv"))
    # one broken step is reported, and the later steps still run
    scene.setAttr = lambda *a: (_ for _ in ()).throw(RuntimeError("locked in " + str(Path.home())))
    ok, path = _smoke(kit).run_checks(scene)
    text = Path(path).read_text(encoding="utf-8-sig")
    assert not ok and "SMOKE TEST: FAIL" in text and "locked" in text and "NG  demo" in text
    assert str(Path.home()) not in text                         # the user name is not in the file they send


def test_self_test_from_the_menu(maya):
    scene, kit = maya
    if scene.batch:
        pytest.skip("no menu in batch mode")
    _install(kit)
    scene.modified = True                                       # unsaved work: refuse, touch nothing
    scene.joints = ["mine"]
    scene.module._report(scene.module._menu_selftest)()
    assert scene.joints == ["mine"] and not scene.dialogs
    scene.modified = False
    scene.module._report(scene.module._menu_selftest)()
    assert len(scene.dialogs) == 1 and "PASS" in scene.dialogs[0], scene.module.om.MGlobal.log


def test_frame_index():
    import numpy as np
    from ambac_py.motion_check import check_motion
    r = check_motion(str(ROOT / "integrations/maya/examples/arm_config.json"), [0, 1 / 24, 2 / 24],
                     np.zeros((3, 3)), frames=[10, 11, 12])
    assert [am.frame_index(r, f) for f in (0, 10, 11.4, 12, 99)] == [0, 0, 1, 2, 2]


def test_smoke_test_and_installer_compile():
    for p in ("integrations/maya/tools/smoke_test.py", "integrations/maya/install_ambac.py"):
        compile((ROOT / p).read_text(encoding="utf-8"), p, "exec")
    assert EXPECT in (ROOT / "integrations/maya/tools/smoke_test.py").read_text(encoding="utf-8")
