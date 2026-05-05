import base64
import io
import time

from fastapi.testclient import TestClient
from PIL import Image

from dinov3_runtime import HeatmapResult
from server import create_app, format_sse


class FakeRuntime:
    model_id = "fake/dinov3"
    target_long_edge = 64
    max_fps = 1000

    def __init__(self):
        self.frames = []
        self.loaded = False

    def load(self):
        self.loaded = True

    def health(self):
        return {
            "device": "mps",
            "model_id": self.model_id,
            "model_loaded": self.loaded,
            "model_loading": False,
            "model_error": None,
            "mps_available": True,
            "target_long_edge": self.target_long_edge,
            "max_fps": self.max_fps,
            "patch_size": 16,
            "num_register_tokens": 4,
            "num_layers": 2,
            "use_fp16": False,
        }

    def render_heatmap(self, frame):
        self.frames.append(frame)
        return HeatmapResult(
            frame_id=frame.frame_id,
            image=small_png_data_url(),
            latency_ms=3.5,
            block=frame.block,
        )


def small_jpeg_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buffer, format="JPEG")
    return buffer.getvalue()


def small_png_data_url():
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_format_sse():
    assert format_sse("heatmap", {"frame_id": 1}) == 'event: heatmap\ndata: {"frame_id":1}\n\n'


def test_health_endpoint_uses_runtime_state():
    runtime = FakeRuntime()
    app = create_app(runtime)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["device"] == "mps"
        assert data["model_loaded"] is True
        assert data["target_long_edge"] == 64


def test_websocket_accepts_control_and_frame():
    runtime = FakeRuntime()
    app = create_app(runtime)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/frames") as websocket:
            websocket.send_json({"type": "start"})
            assert websocket.receive_json()["active"] is True
            websocket.send_json({"type": "set_block", "block": "1"})
            assert websocket.receive_json()["block"] == 1
            websocket.send_json({"type": "set_reference", "x": 5, "y": 6, "mode": "patch"})
            state = websocket.receive_json()
            assert state["reference"] == {"x": 5.0, "y": 6.0, "mode": "patch"}
            websocket.send_json(
                {
                    "type": "frame",
                    "frame_id": 7,
                    "width": 16,
                    "height": 16,
                    "mime": "image/jpeg",
                    "timestamp": 1.0,
                }
            )
            websocket.send_bytes(small_jpeg_bytes())
            assert websocket.receive_json() == {"type": "ack", "frame_id": 7}

        deadline = time.time() + 1.0
        while time.time() < deadline and not runtime.frames:
            time.sleep(0.01)
        assert runtime.frames
        assert runtime.frames[0].frame_id == 7
        assert runtime.frames[0].block == 1
        assert runtime.frames[0].reference.x == 5
        assert runtime.frames[0].reference.y == 6
