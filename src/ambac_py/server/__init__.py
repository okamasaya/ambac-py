"""Backend for 3D viewers (spec/viewer_api.md): rigged model -> physics -> bone poses over WebSocket.

    python -m ambac_py.server [--host 127.0.0.1] [--port 8765]
    python -m ambac_py.server verify [model.vrm] [--root fixed|free]
"""
from __future__ import annotations

from .session import PROTOCOL, ApiError, Session

__all__ = ["PROTOCOL", "ApiError", "Session"]
