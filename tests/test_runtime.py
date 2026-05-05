import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from dinov3_runtime import (
    PendingFrame,
    colorize_heatmap,
    coordinate_to_patch,
    cosine_similarity_map,
    cosine_similarity_to_reference,
    format_load_error,
    patch_center,
    png_data_url,
    preprocess_image,
    resize_to_patch_multiple,
    robust_normalize,
    similarity_heatmap_image,
    slice_patch_tokens,
)


def test_resize_to_patch_multiple_preserves_aspect_reasonably():
    assert resize_to_patch_multiple(640, 480, 256, 16) == (256, 192)
    assert resize_to_patch_multiple(480, 640, 256, 16) == (192, 256)


def test_slice_patch_tokens_skips_cls_and_register_tokens():
    hidden = torch.arange((1 + 4 + 6) * 2, dtype=torch.float32).reshape(1, 11, 2)
    patches = slice_patch_tokens(hidden, num_register_tokens=4, grid_height=2, grid_width=3)
    assert patches.shape == (1, 6, 2)
    torch.testing.assert_close(patches[0, 0], hidden[0, 5])


def test_slice_patch_tokens_rejects_short_sequence():
    hidden = torch.zeros((1, 5, 4))
    with pytest.raises(ValueError):
        slice_patch_tokens(hidden, num_register_tokens=4, grid_height=2, grid_width=2)


def test_robust_normalize_and_colorize_shape():
    values = np.array([[0, 1], [2, 100]], dtype=np.float32)
    normalized = robust_normalize(values)
    colored = colorize_heatmap(normalized)
    assert normalized.shape == values.shape
    assert colored.shape == (2, 2, 3)
    assert colored.dtype == np.uint8


def test_preprocess_image_outputs_chw_float_tensor():
    image = Image.new("RGB", (16, 16), "white")
    tensor = preprocess_image(image)
    assert tensor.shape == (3, 16, 16)
    assert tensor.dtype == torch.float32


def test_png_data_url_is_valid_png():
    image = Image.new("RGB", (4, 4), "red")
    data_url = png_data_url(image)
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    opened = Image.open(io.BytesIO(raw))
    assert opened.size == (4, 4)


def test_pending_frame_defaults_to_final_block():
    frame = PendingFrame(1, b"abc", 10, 10, "image/jpeg", 1.0)
    assert frame.block == "final"
    assert frame.reference is None


def test_format_load_error_does_not_call_torchvision_gated():
    message = format_load_error(ImportError("AutoImageProcessor requires the Torchvision library"))
    assert "gated-model" not in message
    assert "restart the server" in message


def test_coordinate_to_patch_maps_edges():
    assert coordinate_to_patch(0, 0, 256, 192, 16, 12) == (0, 0)
    assert coordinate_to_patch(255, 191, 256, 192, 16, 12) == (15, 11)
    assert coordinate_to_patch(128, 96, 256, 192, 16, 12) == (8, 6)
    assert coordinate_to_patch(-20, 999, 256, 192, 16, 12) == (0, 11)


def test_cosine_similarity_map_peaks_at_reference_patch():
    tokens = torch.zeros((2, 2, 3), dtype=torch.float32)
    tokens[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    tokens[0, 1] = torch.tensor([1.0, 0.0, 0.0])
    tokens[1, 0] = torch.tensor([0.0, 1.0, 0.0])
    tokens[1, 1] = torch.tensor([-1.0, 0.0, 0.0])
    similarity = cosine_similarity_map(tokens, patch_x=0, patch_y=0)
    assert similarity[0, 0] == pytest.approx(1.0)
    assert similarity[0, 1] == pytest.approx(1.0)
    assert similarity[1, 0] == pytest.approx(0.0)
    assert similarity[1, 1] == pytest.approx(-1.0)


def test_cosine_similarity_to_reference_tracks_best_patch():
    tokens = torch.zeros((2, 2, 3), dtype=torch.float32)
    tokens[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    tokens[0, 1] = torch.tensor([0.0, 1.0, 0.0])
    tokens[1, 0] = torch.tensor([0.9, 0.1, 0.0])
    tokens[1, 1] = torch.tensor([-1.0, 0.0, 0.0])
    similarity = cosine_similarity_to_reference(tokens, torch.tensor([1.0, 0.0, 0.0]))
    assert tuple(torch.nonzero(similarity == similarity.max())[0].tolist()) == (0, 0)


def test_patch_center_returns_source_coordinates():
    assert patch_center(0, 0, 512, 384, 32, 24) == pytest.approx((8, 8))
    assert patch_center(31, 23, 512, 384, 32, 24) == pytest.approx((504, 376))


def test_similarity_heatmap_image_is_opaque_rgb_at_source_size():
    similarity = np.array([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32)
    heatmap = similarity_heatmap_image((32, 24), similarity)
    assert heatmap.mode == "RGB"
    assert heatmap.size == (32, 24)
