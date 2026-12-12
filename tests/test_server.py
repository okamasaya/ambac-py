"""Viewer backend (spec/viewer_api.md): session logic and the WebSocket round trip."""
import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
from ambac_py import rig                                       # noqa: E402
from ambac_py.server.session import ApiError, Session        # noqa: E402


def _session(**opts):
    s = Session()
    s.model_load({"skeleton": rig.t_pose_skeleton(names="mixamo", twist=True, unit_scale=0.01),
                  "options": opts})
    return s


def _locals(s, q):
    m = s.rig
    return {b: list(v) for b, v in m.local_rotations(m.world_rotations(q)).items()}


def test_hello_and_engines():
    s = Session()
    assert s.hello({"protocol": "0.1"})["protocol"] == "0.4"   # 0.x clients stay compatible
    with pytest.raises(ApiError):
        s.hello({"protocol": "1.0"})
    names = [e["name"] for e in s.engine_list()["engines"]]
    assert "mujoco" in names


def test_load_errors():
    s = Session()
    with pytest.raises(ApiError) as e:
        s.model_load({"path": "/no/such/file.vrm"})
    assert e.value.code == -32003
    sk = rig.t_pose_skeleton()
    sk["bones"] = [b for b in sk["bones"] if b["name"] != "head"]
    with pytest.raises(ApiError) as e:
        s.model_load({"skeleton": sk})
    assert e.value.code == -32004 and e.value.data == {"missing": ["head"]}
    with pytest.raises(ApiError) as e:
        s.sim_step({})
    assert e.value.code == -32001


def test_track_target_and_frame():
    s = _session()
    s.stream_subscribe({"fields": ["pose", "joints", "checks"]})
    s.set_mode({"mode": "track"})
    q = {"leftLowerArm.y": np.radians(-90), "leftUpperLeg.x": np.radians(-45)}
    s.pose_target({"bones": _locals(s, q)})
    s.sim_step({"n": 1500})
    f = s.pose_frame()
    assert f["joints"]["leftLowerArm.y"]["q"] == pytest.approx(np.radians(-90), abs=np.radians(3))
    assert f["joints"]["leftUpperLeg.x"]["q"] == pytest.approx(np.radians(-45), abs=np.radians(3))
    # the frame's bone rotations are the glTF locals of the simulated pose
    want = _locals(s, dict(zip(s.names, s.eng.state().q)))
    for b, v in f["bones"].items():
        assert abs(abs(np.dot(v, want[b])) - 1) < 1e-9
    assert "translations" not in f          # fixed root: hips stays where it is


def test_free_root_falls_and_reports_hips_translation():
    s = _session(root="free")
    s.set_mode({"mode": "limp"})
    # Since the feet have heels (F214) a straight-kneed limp body balances like a statue, so tip it
    # forward by 20 deg first (about the hips; the body frame's x axis is world x here).
    a = np.radians(20) / 2
    s.sim_reset({"root": {"rot": [np.sin(a), 0.0, 0.0, np.cos(a)]}})
    s.sim_step({"n": 800})
    f = s.pose_frame()
    hips = s.rig.sim[0]
    assert f["root"]["pos"][1] < 0.95 - 0.05
    # translation in file units (cm) under the Armature node
    assert f["translations"][hips][1] == pytest.approx(f["root"]["pos"][1] / 0.01, rel=1e-6)


def test_fast_swing_is_flagged():
    s = _session()
    s.stream_subscribe({"fields": ["checks"]})
    s.set_mode({"mode": "limp"})
    j = "leftLowerArm.y"           # elbow flexion, range -145..0 deg
    i = s.names.index(j)
    s.eng.reset({j: (np.radians(-120), -25.0)})
    rep = s.check_braking({"delay": 0.02})
    row = next(r for r in rep["joints"] if r["name"] == j)
    assert row["level"] in ("warn", "over") and row["reserve"] < 0
    assert s.pose_frame()["checks"][s.rig.hmap["leftLowerArm"]]["joint"] == j
    la = s.check_braking({"delay": 0.02, "method": "lookahead"})
    assert next(r for r in la["joints"] if r["name"] == j)["level"] != "ok"
    assert i >= 0


def test_limits_set_and_clip():
    s = _session()
    j = "leftLowerArm.y"
    with pytest.raises(ApiError):
        s.limits_set({"joints": {j: {"lo": 0.5, "hi": 0.0}}})
    s.limits_set({"joints": {j: {"lo": -1.0}}})
    assert s.limits_get()["joints"][j]["lo"] == -1.0
    assert 'range="-1 0"' in s.model_export({"format": "mjcf"})["text"]
    fr = [{"t": t, "bones": _locals(s, {j: -0.9 * t})} for t in (0.0, 0.5, 1.0)]
    assert s.clip_load({"name": "c", "frames": fr})["duration"] == 1.0
    s.clip_play({"name": "c"})
    for _ in range(40):              # 1 s of clip + 0.33 s holding its last frame
        s.advance_wall(1 / 30, 1.0)
    assert s.eng.state().q[s.names.index(j)] == pytest.approx(-0.9, abs=0.08)


def test_verify_quick():
    s = _session()
    res = s.verify_run({"suite": "quick"})
    assert res["passed"], res


def test_websocket_roundtrip():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    from ambac_py.server.ws import serve

    async def main():
        lines = []
        task = asyncio.create_task(serve("127.0.0.1", 0, ready=lines.append))
        for _ in range(100):
            if lines:
                break
            await asyncio.sleep(0.02)
        url = lines[0].split()[1]
        got = []
        async with connect(url, max_size=2**26) as ws:
            async def call(i, m, p=None):
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": i, "method": m, "params": p or {}}))
                while True:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), 10))
                    if msg.get("id") == i:
                        return msg
                    got.append(msg)
            assert (await call(1, "server.hello"))["result"]["protocol"] == "0.4"
            r = await call(2, "model.load", {"skeleton": rig.t_pose_skeleton()})
            assert len(r["result"]["joints"]) == 49
            assert (await call(3, "nope"))["error"]["code"] == -32601
            await ws.send("{bad json")
            await call(4, "stream.subscribe", {"fps": 30, "fields": ["pose", "checks"]})
            await call(5, "sim.play")
            while sum(m.get("method") == "pose.frame" for m in got) < 5:
                got.append(json.loads(await asyncio.wait_for(ws.recv(), 10)))
            await call(6, "server.shutdown")
        await asyncio.wait_for(task, 10)
        return got

    got = asyncio.run(main())
    frames = [m["params"] for m in got if m.get("method") == "pose.frame"]
    assert frames[-1]["t"] > 0 and "leftUpperArm" in frames[-1]["bones"]
    assert any(m.get("error", {}).get("code") == -32700 for m in got)


def test_pose_set_clamps_and_still_checks():
    """Protocol 0.2: pose.set places the pose at once, clamped; check.stand / check.hold read it."""
    s = _session()
    q = {"leftUpperArm.z": np.radians(-150), "leftLowerArm.y": np.radians(-60)}
    r = s.pose_set({"bones": _locals(s, q)})
    assert r["clamped"] == ["leftUpperArm.z"]
    st = dict(zip(s.names, s.eng.state().q))
    assert st["leftUpperArm.z"] == pytest.approx(np.radians(-90), abs=1e-6)
    assert st["leftLowerArm.y"] == pytest.approx(np.radians(-60), abs=1e-6)
    r = s.pose_set({"bones": _locals(s, q), "clamp": False})
    assert r["clamped"] == []
    # T-pose stands on both feet; one leg raised it does not, until the trunk leans over the foot
    s.pose_set({"bones": _locals(s, {})})
    a = s.check_stand()
    assert a["standing"] and set(a["contacts"]) == {"mixamorig:LeftFoot", "mixamorig:RightFoot"}
    one = {"leftUpperLeg.x": -1.2, "leftLowerLeg.x": 1.2}
    s.pose_set({"bones": _locals(s, one)})
    assert not s.check_stand()["standing"]
    s.pose_set({"bones": _locals(s, {**one, "spine.z": 0.4, "chest.z": 0.4})})
    assert s.check_stand()["standing"]
    h = s.check_hold()
    assert h["ok"] and 0 < h["worst"]["ratio"] < 1
    s.limits_set({"joints": {"leftUpperArm.z": {"torque": 1.0}}})
    s.pose_set({"bones": _locals(s, {})})
    h = s.check_hold({"use": "target"})
    assert not h["ok"] and h["worst"]["name"] == "leftUpperArm.z" and h["worst"]["ratio"] > 1
    with pytest.raises(ApiError):
        s.check_stand({"use": "nope"})
