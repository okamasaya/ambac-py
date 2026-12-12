"""Freeze the viewer backend into one folder with PyInstaller: dist/ambac-server/ambac-server(.exe).

    pip install -e ".[server,photo]" pyinstaller
    python tools/windows_app/build_backend.py [--model pose_landmarker_full.task]

The MediaPipe pose model (Apache-2.0) is put into the bundle when given, so the app works offline.
Used by .github/workflows/windows-app.yml; also works on Linux / macOS for a local check."""
import argparse
import os
import sys
from pathlib import Path

import PyInstaller.__main__

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="pose_landmarker_full.task to bundle")
    ap.add_argument("--dist", default="dist")
    a = ap.parse_args()
    args = [str(HERE / "ambac_server_entry.py"), "--name", "ambac-server", "--onedir", "--noconfirm", "--clean",
            "--console", "--distpath", a.dist, "--workpath", "build/pyinstaller", "--specpath", "build",
            "--collect-all", "mujoco", "--collect-all", "mediapipe", "--collect-all", "av", "--collect-submodules", "ambac_py",
            "--collect-submodules", "websockets", "--hidden-import", "scipy.optimize",
            # not used by the backend (MediaPipe imports them only for its drawing helpers): -300 MB
            "--exclude-module", "tkinter", "--exclude-module", "matplotlib", "--exclude-module", "cv2",
            "--exclude-module", "sounddevice", "--exclude-module", "PIL"]
    if a.model:
        args += ["--add-data", f"{os.path.abspath(a.model)}{os.pathsep}."]
    PyInstaller.__main__.run(args)
    print("built", Path(a.dist) / "ambac-server", file=sys.stderr)


if __name__ == "__main__":
    main()
