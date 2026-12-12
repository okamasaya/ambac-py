"""Entry point of the frozen backend (backend/ambac-server.exe in the Windows draft of the pose app).

Same as ``python -m ambac_py.server``; built by tools/windows_app/build_backend.py with PyInstaller.

OpenCV and matplotlib are left out of the bundle (about 300 MB). MediaPipe imports them at the top of its
drawing helpers (mediapipe.tasks.python.vision.drawing_utils), which the backend never calls, so empty
stand-in modules are enough here. Only this entry does that; the library itself is unchanged."""
import importlib.util
import multiprocessing
import sys
import types


for _top, _names in (("cv2", ("cv2",)), ("matplotlib", ("matplotlib", "matplotlib.pyplot"))):
    if _top not in sys.modules and importlib.util.find_spec(_top) is None:
        for _m in _names:
            sys.modules[_m] = types.ModuleType(_m)

from ambac_py.server.__main__ import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
