"""Letterbox geometry, box rescaling, overlay blending and image decoding on synthetic arrays."""

import io

import numpy as np
import pytest
from PIL import Image

from caries_detection.imaging import (
    PAD_VALUE,
    decode_image,
    draw_overlay,
    encode_jpeg,
    letterbox,
    letterbox_geometry,
    round_up_to_stride,
    scale_boxes,
)


def test_round_up_to_stride():
    assert round_up_to_stride(416, 32) == 416
    assert round_up_to_stride(417, 32) == 448
    assert round_up_to_stride(720, 32) == 736
    assert round_up_to_stride(10, 32) == 32


@pytest.mark.parametrize(
    ("shape", "resized", "padding"),
    [
        # Landscape 16:9: long side to 416, short side padded only to the next multiple of 32.
        ((720, 1280), (234, 416), (11, 11, 0, 0)),
        # Portrait: the padding moves to the left and right.
        ((1280, 720), (416, 234), (0, 0, 11, 11)),
        # Square needs no padding.
        ((500, 500), (416, 416), (0, 0, 0, 0)),
        # Uneven padding puts the extra pixel at the bottom.
        ((301, 416), (301, 416), (9, 10, 0, 0)),
        # Small images are scaled up, as in YOLOv5.
        ((100, 200), (208, 416), (8, 8, 0, 0)),
    ],
)
def test_letterbox_geometry(shape, resized, padding):
    assert letterbox_geometry(shape, 416, 32) == (resized, padding)


def test_letterbox_geometry_rejects_empty_image():
    with pytest.raises(ValueError):
        letterbox_geometry((0, 100), 416, 32)


@pytest.mark.parametrize("shape", [(720, 1280), (1280, 720), (333, 517), (64, 48), (416, 416)])
def test_letterbox_output_is_stride_multiple_with_grey_border(shape):
    image = np.full((*shape, 3), 200, dtype=np.uint8)
    out = letterbox(image, 416, 32)
    (new_h, new_w), (top, bottom, left, right) = letterbox_geometry(shape, 416, 32)

    assert out.dtype == np.uint8
    assert out.shape == (new_h + top + bottom, new_w + left + right, 3)
    assert out.shape[0] % 32 == 0 and out.shape[1] % 32 == 0
    assert max(out.shape[:2]) == 416
    # A constant image stays constant inside the content area; the border is YOLOv5's grey.
    assert (out[top : top + new_h, left : left + new_w] == 200).all()
    border = np.ones(out.shape[:2], dtype=bool)
    border[top : top + new_h, left : left + new_w] = False
    assert (out[border] == PAD_VALUE).all()


@pytest.mark.parametrize("shape", [(720, 1280), (1280, 720), (333, 517), (64, 48), (2000, 3000)])
def test_scale_boxes_round_trip(shape):
    """Boxes mapped into the letterboxed image and back land within a pixel of where they began."""
    height, width = shape
    original = np.array(
        [
            [0, 0, width, height],
            [width * 0.25, height * 0.1, width * 0.5, height * 0.4],
            [width * 0.6, height * 0.7, width * 0.95, height * 0.99],
        ],
        dtype=np.float32,
    )
    (new_h, new_w), (top, bottom, left, right) = letterbox_geometry(shape, 416, 32)
    letterboxed_shape = (new_h + top + bottom, new_w + left + right)

    forward = original.copy()
    forward[:, [0, 2]] = forward[:, [0, 2]] * (new_w / width) + left
    forward[:, [1, 3]] = forward[:, [1, 3]] * (new_h / height) + top

    back = scale_boxes(forward, letterboxed_shape, shape)
    # One letterboxed pixel covers up to max(shape) / 416 original pixels.
    assert np.abs(back - original).max() <= max(1.0, max(shape) / 416)


def test_scale_boxes_clips_to_image_and_keeps_input():
    boxes = np.array([[-50.0, -20.0, 5000.0, 5000.0]], dtype=np.float32)
    before = boxes.copy()
    out = scale_boxes(boxes, (256, 416), (720, 1280))
    assert out.tolist() == [[0.0, 0.0, 1280.0, 720.0]]
    assert (boxes == before).all()


def test_scale_boxes_accepts_no_boxes():
    assert scale_boxes(np.zeros((0, 4)), (256, 416), (720, 1280)).shape == (0, 4)


def test_overlay_changes_only_pixels_inside_boxes():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
    boxes = [(10, 5, 30, 25), (50, 40, 70, 55)]

    out = draw_overlay(image, boxes, color=(255, 0, 0), alpha=0.2)

    inside = np.zeros((60, 80), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        inside[y1:y2, x1:x2] = True
    assert (out[~inside] == image[~inside]).all()
    expected = np.rint(0.8 * image[inside] + 0.2 * np.array([255, 0, 0])).astype(np.uint8)
    assert (out[inside] == expected).all()
    assert out.dtype == np.uint8 and out.shape == image.shape


def test_overlay_tints_white_pixels_and_does_not_modify_input():
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    out = draw_overlay(image, [(0, 0, 10, 10)])
    assert out[5, 5].tolist() == [255, 204, 204]
    assert out[15, 15].tolist() == [255, 255, 255]
    assert (image == 255).all()


def test_overlay_blends_overlapping_boxes_once():
    image = np.full((20, 20, 3), 100, dtype=np.uint8)
    single = draw_overlay(image, [(0, 0, 10, 10)])
    double = draw_overlay(image, [(0, 0, 10, 10), (5, 5, 15, 15)])
    assert (double[7, 7] == single[7, 7]).all()


def test_overlay_without_boxes_and_with_out_of_range_boxes():
    image = np.full((20, 30, 3), 50, dtype=np.uint8)
    assert (draw_overlay(image, []) == image).all()
    out = draw_overlay(image, [(-10, -10, 500, 500)])
    assert (out == out[0, 0]).all() and out[0, 0].tolist() == [91, 40, 40]


def _encode(image: np.ndarray, fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format=fmt)
    return buffer.getvalue()


def test_decode_image_returns_rgb_array():
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    image[..., 0] = 255
    decoded = decode_image(_encode(image, "PNG"))
    assert decoded.shape == (12, 20, 3) and decoded.dtype == np.uint8
    assert (decoded == image).all()


def test_decode_image_converts_greyscale_and_alpha_to_rgb():
    grey = Image.new("L", (8, 6), 128)
    buffer = io.BytesIO()
    grey.save(buffer, format="PNG")
    assert decode_image(buffer.getvalue()).shape == (6, 8, 3)

    rgba = Image.new("RGBA", (8, 6), (10, 20, 30, 255))
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG")
    assert decode_image(buffer.getvalue())[0, 0].tolist() == [10, 20, 30]


def test_decode_image_applies_exif_orientation():
    image = Image.new("RGB", (20, 10), (0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated; a viewer shows it as 10 wide, 20 high
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert decode_image(buffer.getvalue()).shape == (20, 10, 3)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\xff\xd8\xff\xe0 truncated jpeg"])
def test_decode_image_rejects_bad_bytes(data):
    with pytest.raises(ValueError, match="not a readable image"):
        decode_image(data)


def test_encode_jpeg_round_trip():
    image = np.full((16, 24, 3), 120, dtype=np.uint8)
    data = encode_jpeg(image)
    assert data[:2] == b"\xff\xd8"
    assert decode_image(data).shape == (16, 24, 3)
