"""python -m ambac_py.server  (serve)   |   python -m ambac_py.server verify [model]  (headless check)"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys


def main(argv=None):
    os.environ.setdefault("MUJOCO_GL", "disable")
    ap = argparse.ArgumentParser(prog="python -m ambac_py.server")
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    v = sub.add_parser("verify", help="headless verification (no viewer)")
    v.add_argument("model", nargs="?", help=".vrm / .glb / .gltf, or a skeleton .json; default: synthetic T pose")
    v.add_argument("--suite", default="quick", choices=("quick", "engine", "model"))
    v.add_argument("--root", default="fixed", choices=("fixed", "free"))
    v.add_argument("--mass", type=float, default=60.0)
    v.add_argument("--sex", default="male", choices=("male", "female"))
    v.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        return verify(a)
    from .ws import serve
    try:
        asyncio.run(serve(a.host, a.port))
    except KeyboardInterrupt:
        pass
    return 0


def verify(a):
    from .. import rig
    from .session import ApiError, Session
    s = Session()
    opts = {"root": a.root, "total_mass": a.mass, "sex": a.sex}
    try:
        if a.model is None:
            s.model_load({"skeleton": rig.t_pose_skeleton(), "options": opts})
        elif a.model.lower().endswith(".json"):
            with open(a.model, encoding="utf-8") as f:
                s.model_load({"skeleton": json.load(f), "options": opts})
        else:
            s.model_load({"path": a.model, "options": opts})
        res = s.verify_run({"suite": a.suite})
    except ApiError as exc:
        print(f"ERROR {exc.code}: {exc.message}" + (f" {exc.data}" if exc.data else ""))
        return 2
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        for i in res["items"]:
            print(f"{'PASS' if i['passed'] else 'FAIL'}  {i['name']:32s} {i['detail']}")
        print(f"VERIFY: {'PASS' if res['passed'] else 'FAIL'} ({res['elapsed']:.1f} s, engine {s.engine_name})")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
