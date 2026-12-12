"""Check a frozen backend (dist/ambac-server/ambac-server[.exe]) the way the app uses it.

    python tools/windows_app/smoke_backend.py dist/ambac-server/ambac-server.exe [photo.jpg]

Starts it with --port 0, waits for the READY line, then over WebSocket: server.hello, model.load (T pose),
pose.from_image with synthetic landmarks (no photo), and with the photo when given (MediaPipe and the
bundled model inside the exe), check.stand. Prints SMOKE: PASS / FAIL; exit 0 / 1."""
import asyncio
import json
import subprocess
import sys

import websockets

from ambac_py import rig
from ambac_py.rig import photo


async def run(exe, image):
    p = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", "0"], stdout=subprocess.PIPE, text=True)
    url = None
    for line in p.stdout:
        print("server:", line.rstrip())
        if line.startswith("AMBAC_SERVER_READY"):
            url = line.split()[1]
            break
    ok = url is not None
    if ok:
        async with websockets.connect(url, max_size=None) as ws:
            n = 0

            async def call(method, params):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}))
                while True:
                    r = json.loads(await asyncio.wait_for(ws.recv(), 180))
                    if r.get("id") == n:
                        if "error" in r:
                            print(method, "ERROR", r["error"])
                        return r.get("result")

            h = await call("server.hello", {"protocol": "0.4"})
            print("hello", h)
            sk = rig.t_pose_skeleton()
            m = await call("model.load", {"skeleton": sk, "options": {"root": "fixed", "floor": True}})
            ok &= m is not None
            model = rig.build(sk, root="fixed", floor=True)
            q = {"leftUpperArm.z": -0.6, "rightUpperArm.z": 0.6, "rightUpperLeg.x": -1.0, "rightLowerLeg.x": 1.2}
            w = photo.landmarks_from_rig(model, q)
            r = await call("pose.from_image", {"landmarks": {"world": w.tolist(), "visibility": [1.0] * 33}})
            ok &= r is not None and r["fit"]["rms_deg"] < 1.0
            print("landmarks fit", r and r["fit"]["rms_deg"])
            if image:
                r = await call("pose.from_image", {"path": image})
                ok &= r is not None and r["fit"]["rms_deg"] is not None
                print("photo fit", r and r["fit"])
            s = await call("check.stand", {"use": "target"})
            ok &= s is not None
            print("stand", s and (s["standing"], s["margin"]))
            await call("server.shutdown", {})
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()
    print("SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)))
