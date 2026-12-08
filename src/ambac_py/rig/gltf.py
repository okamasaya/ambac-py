"""Read the skeleton (node tree + rest transforms + VRM humanoid map) of a glTF / GLB / VRM file.

Only the JSON part is read: meshes, textures and animations are left to the viewer. The result is the
skeleton dict of spec/viewer_api.md 3.2, so files and skeletons sent by the viewer take the same path.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

_GLB_MAGIC = 0x46546C67   # b"glTF"
_CHUNK_JSON = 0x4E4F534A


class GltfError(ValueError):
    pass


def read_json(path: str) -> dict:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 12 and struct.unpack_from("<I", data, 0)[0] == _GLB_MAGIC:
        off = 12
        while off + 8 <= len(data):
            length, kind = struct.unpack_from("<II", data, off)
            if kind == _CHUNK_JSON:
                return json.loads(data[off + 8: off + 8 + length].decode("utf-8"))
            off += 8 + length
        raise GltfError(f"{path}: GLB has no JSON chunk")
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GltfError(f"{path}: not a glTF / GLB / VRM file") from exc


def _decompose(m):
    m = np.asarray(m, float).reshape(4, 4).T           # glTF matrices are column-major
    t = m[:3, 3]
    a = m[:3, :3]
    s = np.linalg.norm(a, axis=0)
    r = a / np.where(s > 0, s, 1.0)
    if np.linalg.det(r) < 0:
        s[0] = -s[0]
        r[:, 0] = -r[:, 0]
    from scipy.spatial.transform import Rotation
    return list(t), list(Rotation.from_matrix(r).as_quat()), list(s)


def humanoid_map(doc: dict) -> tuple[dict, str | None]:
    """{node index: humanoid name} from VRM 0.x / 1.0 extensions, and the VRM version (None if not VRM)."""
    ext = doc.get("extensions", {})
    out = {}
    if "VRMC_vrm" in ext:
        for name, v in ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {}).items():
            if isinstance(v, dict) and "node" in v:
                out[int(v["node"])] = name
        return out, "1.0"
    if "VRM" in ext:
        for v in ext["VRM"].get("humanoid", {}).get("humanBones", []):
            if "bone" in v and "node" in v and int(v["node"]) >= 0:
                out[int(v["node"])] = v["bone"]
        return out, "0.x"
    return out, None


def skeleton_from_doc(doc: dict, name: str = "model") -> dict:
    nodes = doc.get("nodes", [])
    if not nodes:
        raise GltfError("the file has no nodes")
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    # bones = skin joints and their ancestors; all nodes if there is no skin
    keep = set()
    for skin in doc.get("skins", []):
        for j in skin.get("joints", []):
            while j is not None and j not in keep:
                keep.add(j)
                j = parent.get(j)
    hmap, vrm = humanoid_map(doc)
    for j in hmap:
        while j is not None and j not in keep:
            keep.add(j)
            j = parent.get(j)
    if not keep:
        keep = set(range(len(nodes)))
    # parents before children
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        seen.add(i)
        if i in keep:
            order.append(i)
        for c in nodes[i].get("children", []):
            visit(c)

    roots = [i for i in range(len(nodes)) if i not in parent]
    for r in roots:
        visit(r)
    names, bones = {}, []
    for i in order:
        n = nodes[i]
        nm = n.get("name") or f"node{i}"
        if nm in names.values():
            nm = f"{nm}#{i}"
        names[i] = nm
    for i in order:
        n = nodes[i]
        if "matrix" in n:
            t, r, s = _decompose(n["matrix"])
        else:
            t = n.get("translation", [0.0, 0.0, 0.0])
            r = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
            s = n.get("scale", [1.0, 1.0, 1.0])
        p = parent.get(i)
        while p is not None and p not in keep:     # ancestors of kept nodes are kept, so this only skips roots
            p = parent.get(p)
        bones.append({"name": names[i], "parent": names.get(p), "t": [float(x) for x in t],
                      "r": [float(x) for x in r], "s": [float(x) for x in s], "humanoid": hmap.get(i)})
    out = {"name": name, "unit_scale": 1.0, "bones": bones}
    if vrm == "0.x":
        out["facing"] = "-z"
    elif vrm == "1.0":
        out["facing"] = "+z"
    out["vrm"] = vrm
    return out


def load_skeleton(path: str) -> dict:
    """Skeleton dict (spec 3.2) of a .gltf / .glb / .vrm file."""
    if not os.path.exists(path):
        raise GltfError(f"no such file: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        raise GltfError("FBX is read by the viewer (e.g. Assimp); send the skeleton instead (spec 3.2)")
    name = os.path.splitext(os.path.basename(path))[0]
    return skeleton_from_doc(read_json(path), name)
