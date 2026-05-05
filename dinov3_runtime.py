from __future__ import annotations

import base64
import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from PIL import Image


BlockSelection = Literal["final"] | int

DEFAULT_MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HEATMAP_STOPS = np.array(
    [
        [18, 32, 96],
        [36, 107, 206],
        [38, 194, 219],
        [83, 220, 98],
        [244, 231, 74],
        [246, 138, 38],
        [194, 36, 36],
        [255, 245, 210],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class ReferencePoint:
    x: float
    y: float
    mode: Literal["patch"] = "patch"


@dataclass(frozen=True)
class PendingFrame:
    frame_id: int
    image_bytes: bytes
    width: int
    height: int
    mime: str
    timestamp: float
    block: BlockSelection = "final"
    reference: ReferencePoint | None = None


@dataclass(frozen=True)
class HeatmapResult:
    frame_id: int
    image: str
    latency_ms: float
    block: BlockSelection
    reference: dict[str, float | int | str] | None = None
    cache_hit: bool = False


def mps_available() -> bool:
    return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())


def choose_device() -> torch.device:
    preferred = os.getenv("DINO_DEVICE", "").strip().lower()
    if preferred:
        return torch.device(preferred)
    if mps_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_block(value: object) -> BlockSelection:
    if value in (None, "", "final"):
        return "final"
    if isinstance(value, int):
        if value < 0:
            raise ValueError("block must be 'final' or a non-negative integer")
        return value
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped == "final":
            return "final"
        if stripped.isdigit():
            return int(stripped)
    raise ValueError("block must be 'final' or a non-negative integer")


def resize_to_patch_multiple(
    width: int,
    height: int,
    target_long_edge: int,
    patch_size: int,
) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if target_long_edge <= 0:
        raise ValueError("target_long_edge must be positive")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    scale = target_long_edge / max(width, height)
    raw_width = max(patch_size, int(round(width * scale)))
    raw_height = max(patch_size, int(round(height * scale)))

    rounded_width = max(patch_size, int(round(raw_width / patch_size)) * patch_size)
    rounded_height = max(patch_size, int(round(raw_height / patch_size)) * patch_size)
    return rounded_width, rounded_height


def preprocess_image(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB")
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def slice_patch_tokens(
    hidden_state: torch.Tensor,
    num_register_tokens: int,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, sequence, channels]")
    expected = grid_height * grid_width
    start = 1 + num_register_tokens
    end = start + expected
    if hidden_state.shape[1] < end:
        raise ValueError(
            f"hidden_state has {hidden_state.shape[1]} tokens, expected at least {end}"
        )
    return hidden_state[:, start:end, :]


def robust_normalize(values: np.ndarray, low_percentile: float = 2.0, high_percentile: float = 98.0) -> np.ndarray:
    if values.size == 0:
        raise ValueError("cannot normalize an empty heatmap")
    lo, hi = np.percentile(values, [low_percentile, high_percentile])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    normalized = (values - lo) / (hi - lo)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def coordinate_to_patch(
    x: float,
    y: float,
    source_width: int,
    source_height: int,
    grid_width: int,
    grid_height: int,
) -> tuple[int, int]:
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    if grid_width <= 0 or grid_height <= 0:
        raise ValueError("patch grid dimensions must be positive")
    clipped_x = min(max(float(x), 0.0), max(source_width - 1, 0))
    clipped_y = min(max(float(y), 0.0), max(source_height - 1, 0))
    patch_x = min(int(clipped_x / source_width * grid_width), grid_width - 1)
    patch_y = min(int(clipped_y / source_height * grid_height), grid_height - 1)
    return patch_x, patch_y


def cosine_similarity_map(patch_tokens: torch.Tensor, patch_x: int, patch_y: int) -> np.ndarray:
    if patch_tokens.ndim != 3:
        raise ValueError("patch_tokens must have shape [grid_height, grid_width, channels]")
    grid_height, grid_width, _ = patch_tokens.shape
    if not (0 <= patch_x < grid_width and 0 <= patch_y < grid_height):
        raise ValueError("selected patch is outside the patch grid")
    features = torch.nn.functional.normalize(patch_tokens.float(), p=2, dim=-1)
    reference = features[patch_y, patch_x]
    similarity = torch.sum(features * reference, dim=-1)
    return similarity.detach().cpu().numpy().astype(np.float32)


def cosine_similarity_to_reference(patch_tokens: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if patch_tokens.ndim != 3:
        raise ValueError("patch_tokens must have shape [grid_height, grid_width, channels]")
    features = torch.nn.functional.normalize(patch_tokens.float(), p=2, dim=-1)
    reference = torch.nn.functional.normalize(reference.float(), p=2, dim=0)
    return torch.sum(features * reference, dim=-1)


def patch_center(
    patch_x: int,
    patch_y: int,
    source_width: int,
    source_height: int,
    grid_width: int,
    grid_height: int,
) -> tuple[float, float]:
    if grid_width <= 0 or grid_height <= 0:
        raise ValueError("patch grid dimensions must be positive")
    return (
        (patch_x + 0.5) * source_width / grid_width,
        (patch_y + 0.5) * source_height / grid_height,
    )


def similarity_to_visual(similarity: np.ndarray) -> np.ndarray:
    normalized = robust_normalize(similarity, low_percentile=1.0, high_percentile=99.0)
    if normalized.size:
        max_index = np.unravel_index(np.argmax(similarity), similarity.shape)
        normalized[max_index] = 1.0
    return normalized.astype(np.float32)


def colorize_heatmap(normalized: np.ndarray) -> np.ndarray:
    values = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def similarity_heatmap_image(source_size: tuple[int, int], visual_similarity: np.ndarray) -> Image.Image:
    heatmap_small = _high_contrast_heatmap(visual_similarity)
    heatmap = Image.fromarray(heatmap_small, mode="RGB")
    return heatmap.resize(source_size, Image.Resampling.BICUBIC)


def _high_contrast_heatmap(visual_similarity: np.ndarray) -> np.ndarray:
    values = np.clip(visual_similarity, 0.0, 1.0).astype(np.float32)
    scaled = values * (len(HEATMAP_STOPS) - 1)
    low = np.floor(scaled).astype(np.int32)
    high = np.clip(low + 1, 0, len(HEATMAP_STOPS) - 1)
    amount = (scaled - low)[..., None]
    rgb = HEATMAP_STOPS[low] * (1.0 - amount) + HEATMAP_STOPS[high] * amount
    return np.clip(rgb, 0, 255).astype(np.uint8)


def png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def format_load_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    lowered = message.lower()
    if "gated repo" in lowered or "restricted" in lowered or "403" in lowered:
        return (
            f"{message}. Accept the DINOv3 terms on Hugging Face for this model "
            "and export HF_TOKEN for that authorized account."
        )
    if "torchvision" in lowered:
        return (
            f"{message}. This app no longer uses AutoImageProcessor, so restart "
            "the server to pick up the updated loader. If this persists, install "
            "torchvision for your PyTorch build."
        )
    return message


class Dinov3Runtime:
    def __init__(
        self,
        model_id: str | None = None,
        target_long_edge: int | None = None,
        max_fps: float | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("DINO_MODEL_ID", DEFAULT_MODEL_ID)
        self.target_long_edge = target_long_edge or int(os.getenv("DINO_TARGET_LONG_EDGE", "512"))
        self.max_fps = max_fps or float(os.getenv("DINO_MAX_FPS", "5"))
        self.use_fp16 = os.getenv("DINO_USE_FP16", "").strip().lower() in {"1", "true", "yes"}
        self.device = choose_device()

        self.model = None
        self.loaded = False
        self.loading = False
        self.load_error: str | None = None
        self.patch_size = 16
        self.num_register_tokens = 4
        self.num_layers: int | None = None

        self._lock = threading.Lock()
        self._track_template: torch.Tensor | None = None
        self._track_block: BlockSelection | None = None
        self._track_source_patch: tuple[int, int] | None = None

    def load(self) -> None:
        if self.loaded or self.loading:
            return
        self.loading = True
        self.load_error = None
        try:
            from transformers import AutoModel

            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
            load_kwargs = {"token": token} if token else {}
            self.model = AutoModel.from_pretrained(self.model_id, **load_kwargs)

            self.patch_size = int(getattr(self.model.config, "patch_size", self.patch_size))
            self.num_register_tokens = int(
                getattr(self.model.config, "num_register_tokens", self.num_register_tokens)
            )
            self.num_layers = getattr(self.model.config, "num_hidden_layers", None)

            dtype = torch.float16 if self.use_fp16 else torch.float32
            self.model.to(device=self.device, dtype=dtype)
            self.model.eval()
            self._warmup(dtype)
            self.loaded = True
        except Exception as exc:  # noqa: BLE001 - show the exact model loading failure in UI.
            self.load_error = format_load_error(exc)
            self.loaded = False
        finally:
            self.loading = False

    def _warmup(self, dtype: torch.dtype) -> None:
        if self.model is None:
            return
        warm_edge = max(self.patch_size, self.target_long_edge)
        warm_edge = int(round(warm_edge / self.patch_size)) * self.patch_size
        dummy = torch.zeros((1, 3, warm_edge, warm_edge), device=self.device, dtype=dtype)
        with torch.inference_mode():
            _ = self.model(pixel_values=dummy)
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def health(self) -> dict[str, object]:
        return {
            "device": str(self.device),
            "model_id": self.model_id,
            "model_loaded": self.loaded,
            "model_loading": self.loading,
            "model_error": self.load_error,
            "mps_available": mps_available(),
            "target_long_edge": self.target_long_edge,
            "max_fps": self.max_fps,
            "patch_size": self.patch_size,
            "num_register_tokens": self.num_register_tokens,
            "num_layers": self.num_layers,
            "use_fp16": self.use_fp16,
        }

    def render_heatmap(self, frame: PendingFrame) -> HeatmapResult:
        if not self.loaded or self.model is None:
            error = self.load_error or "DINOv3 model is still loading"
            raise RuntimeError(error)
        if frame.reference is None:
            raise ValueError("select a reference patch on the source frame first")

        start_time = time.perf_counter()
        block = parse_block(frame.block)

        with Image.open(io.BytesIO(frame.image_bytes)) as decoded:
            source = decoded.convert("RGB")
        target_width, target_height = resize_to_patch_multiple(
            source.width,
            source.height,
            self.target_long_edge,
            self.patch_size,
        )
        resized = source.resize((target_width, target_height), Image.Resampling.BILINEAR)
        tensor = preprocess_image(resized).unsqueeze(0)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        tensor = tensor.to(device=self.device, dtype=dtype)
        grid_height = target_height // self.patch_size
        grid_width = target_width // self.patch_size
        patch_x, patch_y = coordinate_to_patch(
            frame.reference.x,
            frame.reference.y,
            source.width,
            source.height,
            grid_width,
            grid_height,
        )

        with self._lock:
            with torch.inference_mode():
                outputs = self.model(
                    pixel_values=tensor,
                    output_hidden_states=block != "final",
                    return_dict=True,
                )
                hidden_state = self._select_hidden_state(outputs, block)
                patch_tokens = slice_patch_tokens(
                    hidden_state,
                    self.num_register_tokens,
                    grid_height,
                    grid_width,
                )
                patch_tokens = patch_tokens.reshape(grid_height, grid_width, -1)
                if self._track_template is None or self._track_block != block:
                    self._track_template = patch_tokens[patch_y, patch_x].detach().float().cpu()
                    self._track_block = block
                    self._track_source_patch = (patch_x, patch_y)

                template = self._track_template.to(device=patch_tokens.device)
                similarity_tensor = cosine_similarity_to_reference(patch_tokens, template)
                tracked_flat = int(torch.argmax(similarity_tensor).item())
                tracked_y, tracked_x = divmod(tracked_flat, grid_width)
                confidence = float(similarity_tensor[tracked_y, tracked_x].detach().float().cpu().item())
                similarity = similarity_tensor.detach().float().cpu().numpy()

        visual_similarity = similarity_to_visual(similarity)
        heatmap = similarity_heatmap_image(source.size, visual_similarity)
        data_url = png_data_url(heatmap)
        tracked_x_center, tracked_y_center = patch_center(
            tracked_x,
            tracked_y,
            source.width,
            source.height,
            grid_width,
            grid_height,
        )
        reference_metadata = {
            "x": tracked_x_center,
            "y": tracked_y_center,
            "mode": frame.reference.mode,
            "patch_x": tracked_x,
            "patch_y": tracked_y,
            "source_patch_x": self._track_source_patch[0] if self._track_source_patch else patch_x,
            "source_patch_y": self._track_source_patch[1] if self._track_source_patch else patch_y,
            "tracking": "locked-template",
            "confidence": round(confidence, 4),
        }
        return HeatmapResult(
            frame_id=frame.frame_id,
            image=data_url,
            latency_ms=(time.perf_counter() - start_time) * 1000,
            block=block,
            reference=reference_metadata,
        )

    def reset_tracker(self) -> None:
        with self._lock:
            self._track_template = None
            self._track_block = None
            self._track_source_patch = None

    def _select_hidden_state(self, outputs: object, block: BlockSelection) -> torch.Tensor:
        if block == "final":
            return outputs.last_hidden_state
        if outputs.hidden_states is None:
            raise RuntimeError("selected block requires hidden states, but none were returned")
        if block >= len(outputs.hidden_states):
            raise ValueError(
                f"block {block} is unavailable; valid range is 0..{len(outputs.hidden_states) - 1}"
            )
        return outputs.hidden_states[block]
