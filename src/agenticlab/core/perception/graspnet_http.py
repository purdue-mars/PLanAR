"""Optional: run GraspNet on another machine over HTTP. See docs/graspnet_server.md.

There is no authentication, so only expose the server on a trusted network.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, Optional, Sequence

import numpy as np
import yaml

from agenticlab.core.paths import resolve_repo_path
from agenticlab.core.perception.graspnet_wrapper import (
    GraspNetWrapper,
    GraspResult,
    NoGraspError,
)

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 64 * 1024 * 1024


def _pack(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _unpack(data: bytes) -> Dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return dict(arrays)


class GraspNetClient:
    """Same ``predict`` as ``GraspNetWrapper``, run by a remote server."""

    def __init__(self, server_url: str, timeout: float = 120.0):
        self.url = server_url.rstrip("/") + "/predict"
        self.timeout = timeout

    def predict(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        workspace_mask: np.ndarray,
        camera_cfg: Dict,
        which_camera: str,
        *,
        cur_eef_pose: Optional[np.ndarray] = None,
        angle_range: Optional[Sequence[float]] = None,
        grasp_max_width: Optional[float] = None,
        render: bool = True,
        show_window: bool = False,
    ) -> GraspResult:
        """See ``GraspNetWrapper.predict``. No window opens in this mode."""
        params = {
            "camera_cfg": camera_cfg,
            "which_camera": which_camera,
            "cur_eef_pose": (
                None if cur_eef_pose is None else np.asarray(cur_eef_pose).tolist()
            ),
            "angle_range": None if angle_range is None else list(angle_range),
            "grasp_max_width": grasp_max_width,
            "render": render,
        }
        body = _pack(
            color=color,
            depth=depth,
            workspace_mask=workspace_mask,
            params=json.dumps(params),
        )
        try:
            with urllib.request.urlopen(self.url, body, self.timeout) as response:
                result = _unpack(response.read())
        except urllib.error.HTTPError as e:
            message = e.read().decode("utf-8", "replace")
            error = NoGraspError if e.code == 422 else RuntimeError
            raise error(f"GraspNet server: {message}") from e
        return (
            result["translation"],
            result["rotation"],
            float(result["width"]),
            result.get("image"),
        )


def make_server(backend, host: str, port: int) -> HTTPServer:
    """Serve ``backend.predict``, one request at a time."""

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # a stalled client must not block the others forever

        def _reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", 0))
            if self.path != "/predict":
                self._reply(404, b"Use POST /predict")
                return
            if size > MAX_REQUEST_BYTES:
                self._reply(413, b"Request too large")
                return
            try:
                request = _unpack(self.rfile.read(size))
                params = json.loads(str(request.pop("params")))
                translation, rotation, width, image = backend.predict(
                    **request, **params
                )
                result = dict(translation=translation, rotation=rotation, width=width)
                if image is not None:
                    result["image"] = image
                status, body = 200, _pack(**result)
            except NoGraspError as e:
                status, body = 422, str(e).encode()
            except Exception as e:
                logger.exception("Grasp request failed")
                status, body = 500, f"{type(e).__name__}: {e}".encode()
            self._reply(status, body)

    return HTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="GraspNet HTTP server")
    parser.add_argument("--config", default="configs/graspnet_config.yaml")
    parser.add_argument("--camera", default="Kinect", choices=["Kinect", "RealSense"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    config = yaml.safe_load(resolve_repo_path(args.config).read_text(encoding="utf-8"))
    backend = GraspNetWrapper(config)
    backend.load(args.camera)  # fail at startup, not on the first request
    server = make_server(backend, args.host, args.port)
    logger.info("GraspNet server on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
