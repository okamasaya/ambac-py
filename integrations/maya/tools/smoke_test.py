"""Check the kit inside real Maya, without the UI. Run with Maya's Python (mayapy), for example on Windows:

    "C:\\Program Files\\Autodesk\\Maya2025\\bin\\mayapy.exe" C:\\ambac\\ambac_maya_beta_x\\tools\\smoke_test.py

It loads the plugin, builds the demo arm in an empty scene, checks it, writes and reads the CSV and clears
the colours. The last line is "SMOKE TEST: PASS" or "SMOKE TEST: FAIL ..."; please send the whole output.
"""
import os
import sys
import tempfile
import traceback

KIT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXPECT = "R_elbow: ligament, -7.1 at 7"


def main():
    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as cmds
        print("Maya", cmds.about(version=True), "/", cmds.about(operatingSystemVersion=True))
        print("Python", sys.version.split()[0])
        import numpy
        print("numpy", numpy.__version__)
        cmds.loadPlugin(os.path.join(KIT, "plug-ins", "ambac_check.py"))
        cmds.file(new=True, force=True)
        summary = cmds.ambacCheck(demo=True)
        print(summary)
        assert EXPECT in summary, "summary differs from BETA_TEST.md"
        assert cmds.getAttr("R_elbow.overrideColor") == 17, "elbow should be yellow (17)"
        assert cmds.getAttr("R_shoulder.overrideColor") == 14, "shoulder should be green (14)"
        csv = os.path.join(tempfile.mkdtemp(), "ambac_smoke.csv")
        cmds.ambacCheck(csv=csv)
        with open(csv, encoding="utf-8") as f:
            rows = f.read().splitlines()
        assert rows[0].startswith("frame,") and len(rows) == 1 + 24 * 3, f"CSV has {len(rows)} lines"
        cmds.ambacCheck(clear=True)
        assert cmds.getAttr("R_elbow.overrideEnabled") == 0, "colours not cleared"
        cmds.unloadPlugin("ambac_check")
        print("SMOKE TEST: PASS")
        return 0
    except Exception as exc:
        traceback.print_exc()
        print("SMOKE TEST: FAIL", exc)
        return 1
    finally:
        try:
            maya.standalone.uninitialize()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
