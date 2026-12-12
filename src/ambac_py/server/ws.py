"""WebSocket front of the session: JSON-RPC 2.0 over text frames (spec/viewer_api.md 2).

Needs ``pip install "ambac-py[server]"`` (websockets, scipy, mujoco).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

from .session import ApiError, Session

PARSE, INVALID, NO_METHOD, INTERNAL = -32700, -32600, -32601, -32603

# method -> (session attribute, runs in a worker thread (long), sends a pose.frame afterwards)
METHODS = {
    "server.hello": ("hello", False, False),
    "engine.list": ("engine_list", False, False),
    "engine.select": ("engine_select", False, True),
    "model.load": ("model_load", True, True),
    "model.info": ("model_info", False, False),
    "model.export": ("model_export", False, False),
    "limits.get": ("limits_get", False, False),
    "limits.set": ("limits_set", False, True),
    "sim.reset": ("sim_reset", False, True),
    "sim.step": ("sim_step", True, True),
    "sim.play": ("sim_play", False, False),
    "sim.pause": ("sim_pause", False, False),
    "sim.set_mode": ("set_mode", False, False),
    "pose.target": ("pose_target", False, False),
    "pose.set": ("pose_set", False, True),
    "pose.from_image": ("pose_from_image", True, True),
    "pose.from_video": ("pose_from_video", True, True),
    "check.stand": ("check_stand", False, False),
    "check.hold": ("check_hold", False, False),
    "clip.load": ("clip_load", False, False),
    "clip.play": ("clip_play", False, False),
    "stream.subscribe": ("stream_subscribe", False, False),
    "check.braking": ("check_braking", True, False),
    "verify.run": ("verify_run", True, True),
}


def _jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return 1e308 if x > 0 else -1e308
    return x


class Server:
    def __init__(self, session: Session | None = None):
        self.sess = session or Session()
        self.clients = set()
        self.lock = asyncio.Lock()
        self.stop = asyncio.Event()

    # ---- messages -------------------------------------------------------------------------------
    async def send(self, ws, obj):
        try:
            await ws.send(json.dumps(_jsonable(obj), ensure_ascii=False, allow_nan=False))
        except Exception:   # noqa: BLE001 - a closed client is dropped by its handler
            pass

    async def broadcast(self, method, params):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        for ws in list(self.clients):
            await self.send(ws, msg)

    async def frame(self):
        if self.sess.rig is not None and self.sess.eng is not None:
            await self.broadcast("pose.frame", self.sess.pose_frame())

    async def call(self, method, params):
        if method == "server.shutdown":
            self.stop.set()
            return {}
        if method not in METHODS:
            raise ApiError(NO_METHOD, f"no method {method!r}")
        attr, long, frame = METHODS[method]
        fn = getattr(self.sess, attr)
        async with self.lock:
            res = await asyncio.to_thread(fn, params) if long else fn(params)
            if frame and not self.sess.playing:
                await self.frame()
        return res

    async def handle(self, ws, raw):
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            await self.send(ws, {"jsonrpc": "2.0", "id": None, "error": {"code": PARSE, "message": "not JSON"}})
            return
        if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
            await self.send(ws, {"jsonrpc": "2.0", "id": msg.get("id") if isinstance(msg, dict) else None,
                                 "error": {"code": INVALID, "message": "a request needs 'method'"}})
            return
        mid, has_id = msg.get("id"), "id" in msg
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        try:
            res = await self.call(msg["method"], params)
            out = {"jsonrpc": "2.0", "id": mid, "result": res}
        except ApiError as exc:
            out = {"jsonrpc": "2.0", "id": mid, "error": {"code": exc.code, "message": exc.message,
                                                          **({"data": exc.data} if exc.data is not None else {})}}
        except Exception as exc:   # noqa: BLE001 - report instead of dropping the connection
            out = {"jsonrpc": "2.0", "id": mid,
                   "error": {"code": INTERNAL, "message": f"{type(exc).__name__}: {exc}"}}
        if has_id:
            await self.send(ws, out)
        elif "error" in out:
            await self.broadcast("log", {"level": "error", "method": msg["method"], **out["error"]})

    async def client(self, ws):
        self.clients.add(ws)
        try:
            async for raw in ws:
                await self.handle(ws, raw)
        except Exception:   # noqa: BLE001 - connection closed
            pass
        finally:
            self.clients.discard(ws)

    # ---- play loop ------------------------------------------------------------------------------
    async def play_loop(self):
        last = time.perf_counter()
        while not self.stop.is_set():
            period = 1.0 / self.sess.fps
            await asyncio.sleep(max(0.0, last + period - time.perf_counter()))
            now = time.perf_counter()
            wall, last = min(now - last, 0.25), now
            if not self.sess.playing or self.sess.rig is None:
                continue
            async with self.lock:
                try:
                    await asyncio.to_thread(self.sess.advance_wall, wall, 0.8 * period)
                except Exception as exc:   # noqa: BLE001 - stop playing, keep serving
                    if not isinstance(exc, ApiError):
                        exc = ApiError(INTERNAL, f"{type(exc).__name__}: {exc}")
                    self.sess.playing = False
                    await self.broadcast("sim.stopped", {"reason": "error", "code": exc.code,
                                                         "message": exc.message, "data": exc.data})
                    continue
                await self.frame()
                c = self.sess.clip
                if c is not None and not c.loop and self.sess.t - self.sess.clip_t0 >= c.duration:
                    self.sess.playing = False
                    await self.broadcast("sim.stopped", {"reason": "clip_end", "clip": c.name})


async def serve(host="127.0.0.1", port=8765, session=None, ready=print):
    from websockets.asyncio.server import serve as ws_serve
    srv = Server(session)
    async with ws_serve(srv.client, host, port, max_size=64 * 2**20) as s:
        real = s.sockets[0].getsockname()[1] if s.sockets else port
        ready(f"AMBAC_SERVER_READY ws://{host}:{real}")
        sys.stdout.flush()
        loop = asyncio.create_task(srv.play_loop())
        await srv.stop.wait()
        await asyncio.sleep(0.05)       # let the shutdown answer go out
        loop.cancel()
    return srv
