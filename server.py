from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dinov3_runtime import Dinov3Runtime, HeatmapResult, PendingFrame, ReferencePoint, parse_block

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"


def format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


class EventHub:
    def __init__(self) -> None:
        self._clients: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self._lock = asyncio.Lock()

    async def subscribe(self) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=8)
        async with self._lock:
            self._clients.add(queue)
        return queue

    async def unsubscribe(self, queue: asyncio.Queue[tuple[str, dict[str, Any]]]) -> None:
        async with self._lock:
            self._clients.discard(queue)

    async def publish(self, event: str, data: dict[str, Any]) -> None:
        async with self._lock:
            clients = tuple(self._clients)
        for queue in clients:
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with suppress(asyncio.QueueFull):
                queue.put_nowait((event, data))


@dataclass
class ProcessorStats:
    dropped_frames: int = 0
    processed_frames: int = 0
    last_latency_ms: float = 0.0
    last_error: str | None = None


class LatestFrameProcessor:
    def __init__(self, runtime: Dinov3Runtime, hub: EventHub) -> None:
        self.runtime = runtime
        self.hub = hub
        self.stats = ProcessorStats()
        self.active = False
        self.block = "final"
        self.reference: ReferencePoint | None = None
        self._latest_frame: PendingFrame | None = None
        self._event = asyncio.Event()
        self._stop = False
        self._task: asyncio.Task[None] | None = None
        self._last_started_at = 0.0
        self._inference_times: deque[float] = deque(maxlen=24)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="dinov3-frame-processor")

    async def shutdown(self) -> None:
        self._stop = True
        self._event.set()
        if self._task is not None:
            await self._task

    def set_active(self, active: bool) -> None:
        self.active = active
        if not active:
            self._latest_frame = None
        self._event.set()

    def set_block(self, block: object) -> str | int:
        next_block = parse_block(block)
        if next_block != self.block and hasattr(self.runtime, "reset_tracker"):
            self.runtime.reset_tracker()
        self.block = next_block
        return self.block

    def set_reference(self, x: object, y: object, mode: object = "patch") -> ReferencePoint:
        if mode not in (None, "patch"):
            raise ValueError("only patch reference mode is supported")
        self.reference = ReferencePoint(x=float(x), y=float(y), mode="patch")
        if hasattr(self.runtime, "reset_tracker"):
            self.runtime.reset_tracker()
        self._event.set()
        return self.reference

    def submit(self, frame: PendingFrame) -> None:
        if not self.active:
            return
        if self._latest_frame is not None:
            self.stats.dropped_frames += 1
        self._latest_frame = frame
        self._event.set()

    def fps(self) -> float:
        if len(self._inference_times) < 2:
            return 0.0
        elapsed = self._inference_times[-1] - self._inference_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._inference_times) - 1) / elapsed

    async def _run(self) -> None:
        while not self._stop:
            await self._event.wait()
            self._event.clear()
            if self._stop:
                break
            if not self.active:
                continue

            min_interval = 1.0 / max(self.runtime.max_fps, 0.1)
            elapsed = time.perf_counter() - self._last_started_at
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)

            frame = self._latest_frame
            self._latest_frame = None
            if frame is None:
                continue
            if frame.reference is None:
                await self.hub.publish(
                    "status",
                    {
                        "frame_id": frame.frame_id,
                        "message": "Select a reference patch on the original frame",
                        "needs_reference": True,
                        "dropped_frames": self.stats.dropped_frames,
                    },
                )
                continue

            self._last_started_at = time.perf_counter()
            try:
                result = await asyncio.to_thread(self.runtime.render_heatmap, frame)
                if result.reference is not None:
                    self.reference = ReferencePoint(
                        x=float(result.reference["x"]),
                        y=float(result.reference["y"]),
                        mode="patch",
                    )
                self.stats.last_error = None
                self.stats.last_latency_ms = result.latency_ms
                self.stats.processed_frames += 1
                self._inference_times.append(time.perf_counter())
                await self.hub.publish("heatmap", self._payload(result))
            except Exception as exc:  # noqa: BLE001 - reported to the browser as stream state.
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                await self.hub.publish(
                    "error",
                    {
                        "frame_id": frame.frame_id,
                        "message": self.stats.last_error,
                        "dropped_frames": self.stats.dropped_frames,
                    },
                )

            if self._latest_frame is not None:
                self._event.set()

    def _payload(self, result: HeatmapResult) -> dict[str, Any]:
        return {
            "frame_id": result.frame_id,
            "image": result.image,
            "latency_ms": round(result.latency_ms, 2),
            "inference_fps": round(self.fps(), 2),
            "dropped_frames": self.stats.dropped_frames,
            "block": result.block,
            "reference": result.reference,
            "cache_hit": result.cache_hit,
        }


def create_app(runtime: Dinov3Runtime | None = None) -> FastAPI:
    model_runtime = runtime or Dinov3Runtime()
    hub = EventHub()
    processor = LatestFrameProcessor(model_runtime, hub)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        processor.start()
        load_task = asyncio.create_task(asyncio.to_thread(model_runtime.load), name="dinov3-loader")
        yield
        await processor.shutdown()
        load_task.cancel()
        with suppress(asyncio.CancelledError):
            await load_task

    app = FastAPI(title="DINOv3 MPS Webcam Heatmap", lifespan=lifespan)
    app.state.runtime = model_runtime
    app.state.processor = processor
    app.state.hub = hub
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health() -> JSONResponse:
        data = model_runtime.health()
        data.update(
            {
                "stream_active": processor.active,
                "selected_block": processor.block,
                "reference": (
                    {
                        "x": processor.reference.x,
                        "y": processor.reference.y,
                        "mode": processor.reference.mode,
                    }
                    if processor.reference is not None
                    else None
                ),
                "processed_frames": processor.stats.processed_frames,
                "dropped_frames": processor.stats.dropped_frames,
                "last_latency_ms": round(processor.stats.last_latency_ms, 2),
                "last_error": processor.stats.last_error,
            }
        )
        return JSONResponse(data)

    @app.get("/events")
    async def events(request: Request) -> StreamingResponse:
        queue = await hub.subscribe()

        async def generate():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event, data = await asyncio.wait_for(queue.get(), timeout=15)
                        yield format_sse(event, data)
                    except asyncio.TimeoutError:
                        yield ": heartbeat\n\n"
            finally:
                await hub.unsubscribe(queue)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/ws/frames")
    async def websocket_frames(websocket: WebSocket) -> None:
        await websocket.accept()
        pending_meta: dict[str, Any] | None = None
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    return
                if "text" in message and message["text"] is not None:
                    payload = json.loads(message["text"])
                    msg_type = payload.get("type")
                    if msg_type == "start":
                        processor.set_active(True)
                        await websocket.send_json({"type": "state", "active": True, "block": processor.block})
                    elif msg_type == "stop":
                        processor.set_active(False)
                        await websocket.send_json({"type": "state", "active": False, "block": processor.block})
                    elif msg_type == "set_block":
                        block = processor.set_block(payload.get("block", "final"))
                        await websocket.send_json({"type": "state", "active": processor.active, "block": block})
                    elif msg_type == "set_reference":
                        try:
                            reference = processor.set_reference(
                                payload.get("x"),
                                payload.get("y"),
                                payload.get("mode", "patch"),
                            )
                            await websocket.send_json(
                                {
                                    "type": "state",
                                    "active": processor.active,
                                    "block": processor.block,
                                    "reference": {
                                        "x": reference.x,
                                        "y": reference.y,
                                        "mode": reference.mode,
                                    },
                                }
                            )
                        except (TypeError, ValueError) as exc:
                            await websocket.send_json({"type": "error", "message": str(exc)})
                    elif msg_type == "frame":
                        pending_meta = payload
                    else:
                        await websocket.send_json({"type": "error", "message": f"unknown message type: {msg_type}"})
                elif "bytes" in message and message["bytes"] is not None:
                    if pending_meta is None:
                        await websocket.send_json({"type": "error", "message": "binary frame arrived without metadata"})
                        continue
                    frame = PendingFrame(
                        frame_id=int(pending_meta["frame_id"]),
                        image_bytes=message["bytes"],
                        width=int(pending_meta.get("width", 0)),
                        height=int(pending_meta.get("height", 0)),
                        mime=str(pending_meta.get("mime", "image/jpeg")),
                        timestamp=float(pending_meta.get("timestamp", 0.0)),
                        block=processor.block,
                        reference=processor.reference,
                    )
                    processor.submit(frame)
                    await websocket.send_json({"type": "ack", "frame_id": frame.frame_id})
                    pending_meta = None
        except WebSocketDisconnect:
            return
        except json.JSONDecodeError as exc:
            await websocket.close(code=1003, reason=f"invalid JSON: {exc}")

    return app


app = create_app()
