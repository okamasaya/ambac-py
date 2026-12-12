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


def _pan_video(image, out="smoke_pan.mp4"):
    """2 s of video that pans over a still photo (the person stays still)."""
    import av
    import numpy as np
    with av.open(image) as src:
        rgb = next(src.decode(video=0)).to_ndarray(format="rgb24")
    h, w = (rgb.shape[0] * 3 // 4) // 2 * 2, (rgb.shape[1] * 3 // 4) // 2 * 2
    with av.open(out, "w") as o:
        st = o.add_stream("mpeg4", rate=15)
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        for k in range(30):
            dx, dy = int(20 * np.sin(k / 5)), int(10 * np.cos(k / 7))
            y0, x0 = rgb.shape[0] // 8 + dy, rgb.shape[1] // 8 + dx
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb[y0:y0 + h, x0:x0 + w]), format="rgb24")
            for p in st.encode(fr):
                o.mux(p)
        for p in st.encode():
            o.mux(p)
    return out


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
            if image:                      # a short video panned over the photo (PyAV inside the exe)
                vid = _pan_video(image)
                r = await call("pose.from_video", {"path": vid, "fps": 10, "thumb_width": 120})
                ok &= r is not None and r["summary"]["found"] >= 5 and bool(r["frames"][0].get("thumb_png"))
                print("video", r and r["summary"])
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
