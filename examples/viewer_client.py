"""A minimal client of the viewer backend (spec/viewer_api.md), for frontend developers to see the traffic.

    pip install "ambac-py[server]"
    python examples/viewer_client.py                 # starts the backend itself, synthetic T-pose model
    python examples/viewer_client.py model.vrm       # a real model

It loads the model, bends the left elbow and knee with a short clip, plays it, prints a few pose.frame
messages (trimmed) and the braking check, then shuts the backend down.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

from ambac_py import rig


async def main(path=None):
    proc = subprocess.Popen([sys.executable, "-m", "ambac_py.server", "--port", "0"], stdout=subprocess.PIPE,
                            text=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    ready = proc.stdout.readline().strip()            # "AMBAC_SERVER_READY ws://127.0.0.1:<port>"
    print(ready)
    from websockets.asyncio.client import connect
    async with connect(ready.split()[1], max_size=2**26) as ws:
        nid = 0
        frames = []

        async def call(method, params=None):
            nonlocal nid
            nid += 1
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": nid, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == nid:
                    print(f"<- {method}: {json.dumps(msg.get('result', msg.get('error')), ensure_ascii=False)[:160]}")
                    return msg.get("result")
                frames.append(msg)

        await call("server.hello", {"client": "example", "protocol": "0.1"})
        if path:
            info = await call("model.load", {"path": path})
        else:
            info = await call("model.load", {"skeleton": rig.t_pose_skeleton(names="mixamo")})
        # build the clip's bone rotations from joint angles with the same rig code the backend uses
        model = rig.build(rig.load_skeleton(path) if path else rig.t_pose_skeleton(names="mixamo"))
        clip = []
        for k in range(11):
            t = 0.05 * k
            q = {"leftLowerArm.y": -2.4 * t / 0.5, "leftLowerLeg.x": 1.5 * t / 0.5}
            loc = model.local_rotations(model.world_rotations(q))
            clip.append({"t": t, "bones": {b: list(map(float, v)) for b, v in loc.items()}})
        await call("stream.subscribe", {"fps": 30, "fields": ["pose", "checks"]})
        await call("clip.load", {"name": "bend", "frames": clip})
        await call("clip.play", {"name": "bend"})
        while not any(m.get("method") == "sim.stopped" for m in frames):
            frames.append(json.loads(await ws.recv()))
        poses = [m["params"] for m in frames if m.get("method") == "pose.frame"]
        print(f"{len(poses)} pose.frame messages; last t = {poses[-1]['t']:.3f} s, "
              f"{len(poses[-1].get('bones', {}))} bones, checks = {poses[-1].get('checks')}")
        rep = await call("check.braking", {"delay": 0.02})
        print("braking summary:", rep["summary"], "| joints:", len(info["joints"]))
        await call("server.shutdown")
    proc.wait(timeout=10)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
