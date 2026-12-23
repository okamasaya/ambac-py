"""Check the kit inside real Maya and save the result as a file to send back.

In Maya: AMBAC menu > Self-test. Without the UI, run with Maya's Python (mayapy), for example on Windows:

    "C:\\Program Files\\Autodesk\\Maya2025\\bin\\mayapy.exe" C:\\ambac\\ambac_maya_beta_x\\tools\\smoke_test.py

It loads the plugin, builds the demo arm in a new scene, checks it, writes and reads the CSV and clears
the colours; then it imports a robot motion recorded from ROS 2 and compares the scene with the positions
the simulator computed. The last line is "SMOKE TEST: PASS" or "SMOKE TEST: FAIL ...". The same text is saved as
ambac_report_*.txt in the kit's folder (or the home folder if that is read-only); please send that file.
"""
import os
import platform
import sys
import tempfile
import time
import traceback

KIT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXPECT = "R_elbow: ligament, -7.1 at 7"


def _save(text):
    home = os.path.expanduser("~")
    for form in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:   # do not send the user name
        text = text.replace(form, "~")
    name = "ambac_report_" + time.strftime("%Y%m%d_%H%M%S") + ".txt"
    for folder in (KIT, home):
        path = os.path.join(folder, name)
        try:
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write(text)
            return path
        except OSError:
            continue
    return "(could not save the file; copy the text from the output instead)"


def run_checks(cmds):
    """Run every step (a failed one does not stop the rest), save the report. Returns (passed, report path).
    Opens a new scene: the caller makes sure there is nothing unsaved."""
    lines, failed = [], []

    def log(text):
        lines.append(str(text))
        print(text)
        sys.stdout.flush()

    def step(name, fn):
        t = time.time()
        try:
            note = fn()
            log(f"OK  {name} ({time.time() - t:.2f} s)" + (f": {note}" if note else ""))
        except Exception as exc:
            failed.append(name)
            log(f"NG  {name}: {exc}")
            log(traceback.format_exc())

    def maya_version():
        return f"{cmds.about(version=True)}, {'no UI' if cmds.about(batch=True) else 'UI'}"

    def numpy_version():
        import numpy
        return numpy.__version__

    def load():
        if not cmds.pluginInfo("ambac_check", query=True, loaded=True):
            cmds.loadPlugin(os.path.join(KIT, "plug-ins", "ambac_check.py").replace("\\", "/"))

        return "plugin " + str(cmds.pluginInfo("ambac_check", query=True, version=True))

    def demo():
        cmds.file(new=True, force=True)
        summary = cmds.ambacCheck(demo=True)
        log(summary)
        assert EXPECT in summary, "summary differs from BETA_TEST.md"

    def colours():
        got = {n: cmds.getAttr(n + ".overrideColor") for n in ("R_shoulder", "R_elbow", "R_wrist")}
        assert got == {"R_shoulder": 14, "R_elbow": 17, "R_wrist": 14}, f"expected green 14, yellow 17, green 14: {got}"

    def csv():
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        try:
            cmds.ambacCheck(csv=path, start=1, end=24)
            with open(path, encoding="utf-8") as f:
                rows = f.read().splitlines()
        finally:
            os.remove(path)
        assert rows[0].startswith("frame,") and len(rows) == 1 + 24 * 3, f"CSV has {len(rows)} lines"

    def clear():
        cmds.ambacCheck(clear=True)
        assert cmds.getAttr("R_elbow.overrideEnabled") == 0, "colours not cleared"

    def motion():
        from ambac_py.integrations import maya_motion as mm
        cmds.file(new=True, force=True)
        _, info = mm.import_motion(cmds, os.path.join(KIT, "examples", "space_arm2_pitch90.json"), start=1)
        worst = mm.verify(cmds, info)
        assert worst < 1.0, f"the scene differs from the simulator by {worst:.3f} mm"
        assert cmds.ambacMotion(file=os.path.join(KIT, "examples", "space_arm2_pitch90.json").replace("\\", "/"))
        return f"frames {info['frames'][0]}-{info['frames'][1]}, up {cmds.upAxis(query=True, axis=True)}, worst {worst:.4f} mm"

    log("AMBAC motion check report " + time.strftime("%Y-%m-%d %H:%M"))
    log(f"OS {platform.platform()} / Python {sys.version.split()[0]}")
    for name, fn in (("Maya", maya_version), ("numpy", numpy_version), ("load", load), ("demo", demo),
                     ("colours", colours), ("csv", csv), ("clear", clear), ("motion", motion)):
        step(name, fn)
    log("SMOKE TEST: " + ("FAIL " + ", ".join(failed) if failed else "PASS"))
    return not failed, _save("\n".join(lines) + "\n")


def main():
    try:
        import maya.standalone
        maya.standalone.initialize(name="python")
        import maya.cmds as cmds
    except Exception:
        text = traceback.format_exc() + "SMOKE TEST: FAIL could not start Maya (run this with mayapy)"
        print(text)
        print("report:", _save(text + "\n"))
        return 1
    ok, path = run_checks(cmds)
    print("report:", path)
    sys.stdout.flush()
    try:
        maya.standalone.uninitialize()
    except Exception:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
