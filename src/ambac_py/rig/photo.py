"""Pose from a reference photo: MediaPipe Pose landmarks -> joint angles of a RigModel (contract v0.4).

Two steps, kept apart so a phone (MediaPipe in the app) can send landmarks itself:

* ``detect(path)``: run MediaPipe Pose Landmarker (Apache-2.0, optional extra ``photo``) on one image and
  return its 33 world landmarks [m] (hip-centred, x = image right, y = down, z = away from the camera),
  their visibility, and the 2D image landmarks (0..1) for drawing.
* ``fit(rig, world, vis)``: joint angles that point every limb of the rig the way the photo's limbs point.
  Only directions are matched (the photo's body proportions differ from the model's). The fit is
  least squares inside the joint ranges, so a photo beyond the model's range ends at the range end
  (``at_limit``), and the leftover angle per limb says how far the model could not follow.

Frames. The pelvis of the model stays upright (``check.stand`` ignores the root's rotation, F221):
the photo's body frame is "left = hip line (made horizontal), up = against gravity" (the camera is
assumed level), and its yaw towards the camera is returned separately (``yaw``). A trunk lean in the photo
therefore goes to the spine joints and the hips, not to the root.

Limits of one photo (record F231-F235 in spec/records): depth along the camera axis is a guess by the
network, hidden limbs (visibility < ``min_vis``) keep their current angles, and a twist about a limb's own
axis (forearm turn) is not seen in landmarks; it stays near rest through a small pull to rest.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .statics import forward

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
NAMES = ["nose", "leftEyeInner", "leftEye", "leftEyeOuter", "rightEyeInner", "rightEye", "rightEyeOuter",
         "leftEar", "rightEar", "mouthLeft", "mouthRight", "leftShoulder", "rightShoulder", "leftElbow",
         "rightElbow", "leftWrist", "rightWrist", "leftPinky", "rightPinky", "leftIndex", "rightIndex",
         "leftThumb", "rightThumb", "leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle",
         "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex"]
I = {n: i for i, n in enumerate(NAMES)}

# limb: (rig bone from, rig bone to, landmark from, landmark to, weight)
LIMBS = {
    "leftUpperArm": ("leftUpperArm", "leftLowerArm", "leftShoulder", "leftElbow", 1.0),
    "leftLowerArm": ("leftLowerArm", "leftHand", "leftElbow", "leftWrist", 1.0),
    "rightUpperArm": ("rightUpperArm", "rightLowerArm", "rightShoulder", "rightElbow", 1.0),
    "rightLowerArm": ("rightLowerArm", "rightHand", "rightElbow", "rightWrist", 1.0),
    "leftUpperLeg": ("leftUpperLeg", "leftLowerLeg", "leftHip", "leftKnee", 1.0),
    "leftLowerLeg": ("leftLowerLeg", "leftFoot", "leftKnee", "leftAnkle", 1.0),
    "leftFoot": ("leftFoot", "leftToes", "leftAnkle", "leftFootIndex", 0.7),
    "rightUpperLeg": ("rightUpperLeg", "rightLowerLeg", "rightHip", "rightKnee", 1.0),
    "rightLowerLeg": ("rightLowerLeg", "rightFoot", "rightKnee", "rightAnkle", 1.0),
    "rightFoot": ("rightFoot", "rightToes", "rightAnkle", "rightFootIndex", 0.7),
}
CHAINS = (("spine", "chest", "upperChest"), ("neck", "head"))   # these share a bend evenly
W_REG = 0.05     # pull to rest [1/rad]: picks the twist a landmark cannot see
W_CHAIN = 0.5
W_FLOOR = 30.0    # [1/m]: both planted feet at one height
FLOOR_TOL = 0.05  # [m]
NOSE_PITCH = np.radians(15.0)   # nose below the ear line when the head is level (MediaPipe, neutral face)


class PhotoError(ValueError):
    pass


# ---- detection (MediaPipe) ----------------------------------------------------------------------
def model_path(path: str | None = None) -> str:
    """The pose landmarker model file: given, $AMBAC_POSE_MODEL, bundled in the app, or downloaded once into the user cache."""
    path = path or os.environ.get("AMBAC_POSE_MODEL")
    if path:
        if not Path(path).is_file():
            raise PhotoError(f"model file not found: {path}")
        return str(path)
    bundled = Path(getattr(sys, "_MEIPASS", "")) / "pose_landmarker_full.task"   # the Windows app bundle
    if getattr(sys, "frozen", False) and bundled.is_file():
        return str(bundled)
    cache = Path(os.environ.get("AMBAC_CACHE", Path.home() / ".cache" / "ambac_py"))
    dst = cache / "pose_landmarker_full.task"
    if not dst.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(dst)
    return str(dst)


def detect(image_path: str, model: str | None = None) -> dict:
    """MediaPipe Pose on one image -> {world (33x3), vis (33), image (33x2), size}. Raises PhotoError."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as exc:      # also libEGL missing on a bare Linux (F231)
        raise PhotoError(f'MediaPipe is not available ({exc}); pip install "ambac-py[photo]"') from None
    if not Path(image_path).is_file():
        raise PhotoError(f"image not found: {image_path}")
    opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path(model)),
                                       running_mode=vision.RunningMode.IMAGE, num_poses=1)
    lm = vision.PoseLandmarker.create_from_options(opt)
    try:
        img = mp.Image.create_from_file(str(image_path))
        r = lm.detect(img)
    finally:
        lm.close()
    if not r.pose_world_landmarks:
        raise PhotoError("no person was found in the image")
    w = np.array([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]], float)
    vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in r.pose_landmarks[0]], float)
    im = np.array([[p.x, p.y] for p in r.pose_landmarks[0]], float)
    return {"world": w, "vis": vis, "image": im, "size": [img.width, img.height]}


# ---- fit ----------------------------------------------------------------------------------------
class _Hum:
    """forward() result keyed by humanoid bone name (a VRM's bones are named J_Bip_L_UpperArm etc.)."""

    def __init__(self, rig, q):
        p = forward(rig, q)
        hb = {b.humanoid: nm for nm, b in rig.bones.items() if b.humanoid and nm in p.P}
        self.P = {h: p.P[nm] for h, nm in hb.items()}
        self.W = {h: p.W[nm] for h, nm in hb.items()}


def _hand_axis(rig):
    return {s.humanoid: s.axis for s in rig.segments.values() if s.humanoid in ("leftHand", "rightHand")}


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0.0


def body_frame_from_photo(world: np.ndarray):
    """Photo body axes (left, up, front) in MediaPipe world coords, and the yaw of the hip line [rad]."""
    up = np.array([0.0, -1.0, 0.0])                       # MediaPipe y is down (camera assumed level)
    h = world[I["leftHip"]] - world[I["rightHip"]]
    h[1] = 0.0
    if np.linalg.norm(h) < 1e-6:
        raise PhotoError("the hips are on top of each other in the photo")
    left = _unit(h)
    front = np.cross(left, up)
    yaw = float(np.arctan2(-left[2], left[0]))            # 0 = facing the camera
    return left, up, front, yaw


def model_axes(rig):
    """Model body axes (left, up, front) in the rig's world frame, from its rest pose."""
    P = _Hum(rig, {}).P
    up = np.array([0.0, 1.0, 0.0])
    left = P["leftUpperLeg"] - P["rightUpperLeg"]
    left[1] = 0.0
    left = _unit(left)
    return left, up, np.cross(left, up)


def to_model(world: np.ndarray, rig) -> np.ndarray:
    """Landmarks rotated from the photo's body frame into the model's world frame (directions only)."""
    l, u, f, _ = body_frame_from_photo(world)
    ml, mu, mf = model_axes(rig)
    A = np.stack([l, u, f])                  # photo world -> photo body components
    B = np.stack([ml, mu, mf]).T             # body components -> model world
    return (B @ (A @ world.T)).T


def _targets(L: np.ndarray, vis: np.ndarray, min_vis: float):
    """Unit direction per limb (None when hidden) plus trunk, shoulder line, hands, head."""
    ok = lambda *ns: all(vis[I[n]] >= min_vis for n in ns)     # noqa: E731
    mid = lambda a, b: 0.5 * (L[I[a]] + L[I[b]])               # noqa: E731
    t = {}
    for k, (_, _, la, lb, _) in LIMBS.items():
        t[k] = _unit(L[I[lb]] - L[I[la]]) if ok(la, lb) else None
    t["trunk"] = _unit(mid("leftShoulder", "rightShoulder") - mid("leftHip", "rightHip")) \
        if ok("leftShoulder", "rightShoulder", "leftHip", "rightHip") else None
    t["shoulders"] = _unit(L[I["leftShoulder"]] - L[I["rightShoulder"]]) if ok("leftShoulder", "rightShoulder") else None
    for s in ("left", "right"):
        t[f"{s}Hand"] = _unit(L[I[f"{s}Index"]] - L[I[f"{s}Wrist"]]) if ok(f"{s}Wrist", f"{s}Index") else None
    if ok("leftEar", "rightEar", "nose"):
        lat = _unit(L[I["leftEar"]] - L[I["rightEar"]])
        fwd = L[I["nose"]] - mid("leftEar", "rightEar")
        fwd = _unit(fwd - lat * (fwd @ lat))
        up = np.cross(fwd, lat)                    # the nose sits below the ears: undo that neutral tilt
        c, s = np.cos(NOSE_PITCH), np.sin(NOSE_PITCH)
        t["headLeft"], t["headFront"] = lat, _unit(c * fwd + s * up)
    else:
        t["headLeft"] = t["headFront"] = None
    # feet on the floor in the photo: both soles within FLOOR_TOL of the lowest one (heights = model up)
    low = {}
    for s in ("left", "right"):
        if ok(f"{s}Heel", f"{s}FootIndex"):
            low[s] = min(L[I[f"{s}Heel"]][1], L[I[f"{s}FootIndex"]][1])
    t["planted"] = sorted(s for s, h in low.items() if h - min(low.values()) < FLOOR_TOL) if len(low) == 2 else []
    return t


def fit(rig, world, vis=None, q0: dict | None = None, min_vis: float = 0.5, starts: int = 3):
    """Joint angles {name: rad} that copy the photo's limb directions; and a report.

    world: (33, 3) MediaPipe world landmarks. vis: (33,) visibility (default all 1).
    q0: current angles; hidden limbs keep them (and every joint starts from them)."""
    world = np.asarray(world, float)
    if world.shape != (33, 3) or not np.all(np.isfinite(world)):
        raise PhotoError("33 landmarks [x, y, z] are needed")
    vis = np.ones(33) if vis is None else np.asarray(vis, float)
    _, _, _, yaw = body_frame_from_photo(world)
    L = to_model(world, rig)
    T = _targets(L, vis, min_vis)
    hidden = sorted(k for k, v in T.items() if v is None and k in LIMBS)
    q0 = dict(q0 or {})

    # joints to fit: every joint of a bone whose direction is seen (hidden limbs keep q0)
    keep = set()
    for k in hidden:
        keep.add(LIMBS[k][0])
    for s in ("left", "right"):
        if T[f"{s}Hand"] is None:
            keep.add(f"{s}Hand")
        if T.get(f"{s}LowerArm") is None and T.get(f"{s}UpperArm") is None:
            keep.add(f"{s}Shoulder")
    if T["headLeft"] is None:
        keep |= {"neck", "head"}
    if T["trunk"] is None:
        keep |= {"spine", "chest", "upperChest"}
    free = [j for j in rig.joints if j.humanoid not in keep and not j.humanoid.endswith("Toes")]
    names = [j.name for j in free]
    lo = np.array([j.lo for j in free]); hi = np.array([j.hi for j in free])
    seg_axis = _hand_axis(rig)
    rest = _Hum(rig, {})
    Wh0 = rest.W["head"]
    ml, mu, mf = model_axes(rig)
    head_left0, head_front0 = Wh0.T @ ml, Wh0.T @ mf
    # the collarbone moves the shoulder point a little, the upper arm turns the whole arm: prefer the arm
    reg_w = np.array([4.0 if j.humanoid.endswith("Shoulder") else 1.0 for j in free])
    by_bone = {}
    for i, j in enumerate(free):
        by_bone.setdefault(j.humanoid, {})[j.axis] = i

    def angles(v):
        q = dict(q0)
        q.update(zip(names, v))
        return q

    def res(v):
        q = angles(v)
        P = _Hum(rig, q)
        e = []
        for k, (ba, bb, _, _, w) in LIMBS.items():
            if T[k] is not None:
                e += list(w * (_unit(P.P[bb] - P.P[ba]) - T[k]))
        if T["trunk"] is not None:
            hm = 0.5 * (P.P["leftUpperLeg"] + P.P["rightUpperLeg"])
            sm = 0.5 * (P.P["leftUpperArm"] + P.P["rightUpperArm"])
            e += list(1.0 * (_unit(sm - hm) - T["trunk"]))
        if T["shoulders"] is not None:
            e += list(1.0 * (_unit(P.P["leftUpperArm"] - P.P["rightUpperArm"]) - T["shoulders"]))
        for s in ("left", "right"):
            nm = f"{s}Hand"
            if T[nm] is not None and nm in seg_axis:
                e += list(0.5 * (_unit(P.W[nm] @ seg_axis[nm]) - T[nm]))
        if T["headLeft"] is not None:
            e += list(0.5 * (P.W["head"] @ head_left0 - T["headLeft"]))
            e += list(0.5 * (P.W["head"] @ head_front0 - T["headFront"]))
        if len(T["planted"]) == 2:
            e.append(W_FLOOR * (P.P["leftFoot"][1] - P.P["rightFoot"][1]))
            e.append(W_FLOOR * (P.P["leftToes"][1] - P.P["rightToes"][1]))
        for ch in CHAINS:
            for a, b in zip(ch, ch[1:]):
                for ax in "xyz":
                    ia, ib = by_bone.get(a, {}).get(ax), by_bone.get(b, {}).get(ax)
                    if ia is not None and ib is not None:
                        e.append(W_CHAIN * (v[ia] - v[ib]))
        e += list(W_REG * reg_w * v)
        return np.array(e)

    inits = [np.array([q0.get(n, 0.0) for n in names])]
    if starts > 1:     # bent elbows / knees: the straight limb is a saddle the solver can sit on
        b = inits[0].copy()
        for i, n in enumerate(names):
            if n.endswith("LowerLeg.x"):
                b[i] = np.radians(40)
            elif n == "leftLowerArm.y":
                b[i] = -np.radians(40)
            elif n == "rightLowerArm.y":
                b[i] = np.radians(40)
        inits.append(b)
    if starts > 2:
        inits.append(np.zeros(len(names)))
    best = None
    for x0 in inits:
        x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
        s = least_squares(res, x0, bounds=(lo, hi), x_scale=1.0, max_nfev=400)
        if best is None or s.cost < best.cost:
            best = s
    q = angles(best.x)
    P = _Hum(rig, q)
    err = {}
    for k, (ba, bb, _, _, _) in LIMBS.items():
        if T[k] is not None:
            c = float(np.clip(_unit(P.P[bb] - P.P[ba]) @ T[k], -1, 1))
            err[k] = round(float(np.degrees(np.arccos(c))), 2)
    if T["trunk"] is not None:
        hm = 0.5 * (P.P["leftUpperLeg"] + P.P["rightUpperLeg"]); sm = 0.5 * (P.P["leftUpperArm"] + P.P["rightUpperArm"])
        err["trunk"] = round(float(np.degrees(np.arccos(np.clip(_unit(sm - hm) @ T["trunk"], -1, 1)))), 2)
    tol = np.radians(0.5)
    # a joint whose range ends at rest (knee, elbow straight) sits there in most photos: not a limit hit
    at_limit = sorted(n for n, x, a, b in zip(names, best.x, lo, hi)
                      if (x - a < tol and abs(a) > tol) or (b - x < tol and abs(b) > tol))
    vals = list(err.values())
    report = {"yaw": round(float(np.degrees(yaw)), 2), "hidden": hidden, "planted": T["planted"], "at_limit": at_limit,
              "limb_error_deg": err, "worst": max(err, key=err.get) if err else None,
              "rms_deg": round(float(np.sqrt(np.mean(np.square(vals)))), 2) if vals else None,
              "cost": float(best.cost)}
    return q, report


def landmarks_from_rig(rig, q: dict) -> np.ndarray:
    """Synthetic MediaPipe-like world landmarks (33x3) of a posed rig facing the camera (for tests).

    Only the landmarks fit() reads are meaningful; the face points sit on the head."""
    P = _Hum(rig, q)
    ml, mu, mf = model_axes(rig)
    ax = _hand_axis(rig)
    out = np.zeros((33, 3))
    head = P.P["head"]
    Wh = P.W["head"]
    W0 = _Hum(rig, {}).W["head"]
    hl, hf = Wh @ (W0.T @ ml), Wh @ (W0.T @ mf)
    hu = np.cross(hf, hl)
    nose_dir = np.cos(NOSE_PITCH) * hf - np.sin(NOSE_PITCH) * hu
    put = {
        "leftShoulder": P.P["leftUpperArm"], "rightShoulder": P.P["rightUpperArm"],
        "leftElbow": P.P["leftLowerArm"], "rightElbow": P.P["rightLowerArm"],
        "leftWrist": P.P["leftHand"], "rightWrist": P.P["rightHand"],
        "leftHip": P.P["leftUpperLeg"], "rightHip": P.P["rightUpperLeg"],
        "leftKnee": P.P["leftLowerLeg"], "rightKnee": P.P["rightLowerLeg"],
        "leftAnkle": P.P["leftFoot"], "rightAnkle": P.P["rightFoot"],
        "leftFootIndex": P.P["leftToes"], "rightFootIndex": P.P["rightToes"],
        "leftHeel": P.P["leftFoot"], "rightHeel": P.P["rightFoot"],
        "leftEar": head + 0.07 * hl, "rightEar": head - 0.07 * hl, "nose": head + 0.1 * nose_dir,
    }
    for s in ("left", "right"):
        tip = P.P[f"{s}Hand"] + 0.08 * (P.W[f"{s}Hand"] @ ax[f"{s}Hand"])
        put[f"{s}Index"] = put[f"{s}Pinky"] = put[f"{s}Thumb"] = tip
    for n in NAMES:
        out[I[n]] = put.get(n, head)
    hip = 0.5 * (put["leftHip"] + put["rightHip"])
    rel = out - hip
    # model world -> MediaPipe world of a person facing the camera: left = +x, up = -y, front = -z
    A = np.stack([ml, mu, mf])
    comp = (A @ rel.T).T
    return np.stack([comp[:, 0], -comp[:, 1], -comp[:, 2]], axis=1)
