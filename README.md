# DINOv3 MPS Webcam Heatmap Stream

Local FastAPI app for streaming webcam frames to a DINOv3 ViT backbone on Apple MPS and returning high-resolution reference-patch similarity heatmaps to the browser.

## Setup

DINOv3 weights are gated. Accept the model terms on Hugging Face for `facebook/dinov3-vits16-pretrain-lvd1689m`, then export a token for that account:

```bash
export HF_TOKEN=hf_...
python3 -m pip install -r requirements.txt
```

The local environment already has the required core packages in this workspace, but `requirements.txt` records the expected app dependencies.

The app performs its own resize and ImageNet normalization before calling `AutoModel`, so Torchvision is not required just to run inference.

## Run

```bash
python3 -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The browser will request webcam permission. The first webcam frame is captured and frozen so you can click the reference object patch on the left canvas. The server locks that DINOv3 patch descriptor, tracks the best matching patch in later frames, and moves the yellow marker with the tracked object. The right canvas shows a high-contrast cosine-similarity heatmap against the locked object descriptor.

## Configuration

Environment variables:

- `HF_TOKEN`: Hugging Face token with DINOv3 access.
- `DINO_MODEL_ID`: model id, default `facebook/dinov3-vits16-pretrain-lvd1689m`.
- `DINO_DEVICE`: override device, default prefers `mps`, then `cuda`, then `cpu`.
- `DINO_TARGET_LONG_EDGE`: inference/capture long edge, default `512`.
- `DINO_MAX_FPS`: inference throttle, default `5`.
- `DINO_USE_FP16`: set `1` to try fp16 model/tensors; default is fp32 for MPS reliability.

For more speed on slower Apple Silicon, try `DINO_TARGET_LONG_EDGE=384`.

## Streaming API

- `GET /`: HTML UI.
- `GET /health`: runtime state, device, model status, target size, FPS, and stream stats.
- `GET /events`: SSE stream emitting `heatmap` and `error` events.
- `WS /ws/frames`: browser-to-server control and frame stream.

WebSocket messages:

```json
{ "type": "start" }
{ "type": "stop" }
{ "type": "set_block", "block": "final" }
{ "type": "set_reference", "x": 123, "y": 80, "mode": "patch" }
{ "type": "frame", "frame_id": 123, "width": 256, "height": 192, "mime": "image/jpeg", "timestamp": 12345.6 }
```

After each `frame` metadata message, send the JPEG/WebP bytes as the next binary WebSocket message.

SSE heatmap payload:

```json
{
  "frame_id": 123,
  "image": "data:image/png;base64,...",
  "latency_ms": 87,
  "inference_fps": 8.1,
  "dropped_frames": 14,
  "block": "final",
  "reference": { "x": 123, "y": 80, "mode": "patch", "patch_x": 7, "patch_y": 5, "tracking": "locked-template", "confidence": 0.82 },
  "cache_hit": false
}
```

## Tests

```bash
python3 -m pytest
```
