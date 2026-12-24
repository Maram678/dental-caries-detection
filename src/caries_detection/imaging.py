"""Image helpers used around the model: decode, letterbox, rescale boxes, draw the overlay.

Everything here works on numpy arrays in RGB order and has no dependency on PyTorch or on the
YOLOv5 code, so it can be tested on its own. The letterbox and box-scaling maths follow
YOLOv5's `letterbox` and `scale_boxes`, which the original app imported from the YOLOv5 clone.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageOps

try:
    # YOLOv5 resizes with OpenCV, in training and at inference. Using the same call when OpenCV
    # is installed keeps the pixels fed to the model identical to the original app.
    import cv2
except ImportError:  # pragma: no cover - exercised only where OpenCV is absent
    cv2 = None

PAD_VALUE = 114  # grey border YOLOv5 pads with


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into an RGB uint8 array of shape (H, W, 3).

    Raises ValueError when the bytes are not a readable image.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            # cv2.imread, used by the original app, applies the EXIF orientation; Pillow does
            # not unless asked. Without this, phone photos taken in portrait come out rotated.
            image = ImageOps.exif_transpose(image)
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def encode_jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    """Encode an RGB uint8 array as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def round_up_to_stride(size: int, stride: int) -> int:
    """Smallest multiple of `stride` that is >= `size` (YOLOv5's check_img_size)."""
    return max(math.ceil(size / stride) * stride, stride)


def letterbox_geometry(
    shape: tuple[int, int], new_size: int, stride: int = 32
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Plan a letterbox for an image of `shape` (height, width).

    The longer side is scaled to `new_size` and the shorter side is padded only up to the next
    multiple of `stride` (YOLOv5's "minimum rectangle", `auto=True`), not to a full square.

    Returns the resized (height, width) and the padding (top, bottom, left, right).
    """
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError(f"Image has an empty dimension: {shape}")
    ratio = min(new_size / height, new_size / width)
    new_height, new_width = round(height * ratio), round(width * ratio)
    pad_w = ((new_size - new_width) % stride) / 2
    pad_h = ((new_size - new_height) % stride) / 2
    # The -0.1 / +0.1 puts the odd pixel of an uneven padding at the bottom or right, as in
    # YOLOv5.
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    return (new_height, new_width), (top, bottom, left, right)


def letterbox(image: np.ndarray, new_size: int = 416, stride: int = 32) -> np.ndarray:
    """Resize `image` (H, W, 3) keeping its aspect ratio and pad it to a multiple of `stride`."""
    (new_height, new_width), (top, bottom, left, right) = letterbox_geometry(
        image.shape[:2], new_size, stride
    )
    if image.shape[:2] != (new_height, new_width):
        image = _resize(image, new_width, new_height)
    padded = np.full(
        (new_height + top + bottom, new_width + left + right, image.shape[2]),
        PAD_VALUE,
        dtype=image.dtype,
    )
    padded[top : top + new_height, left : left + new_width] = image
    return padded


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize, with OpenCV when available and Pillow otherwise."""
    if cv2 is not None:
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    # Pillow's bilinear filter also smooths when shrinking, so values differ slightly from OpenCV.
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))


def scale_boxes(
    boxes: np.ndarray, from_shape: tuple[int, int], to_shape: tuple[int, int]
) -> np.ndarray:
    """Map xyxy boxes from the letterboxed image back to the original image.

    `from_shape` and `to_shape` are (height, width) of the letterboxed and original images.
    The result is clipped to the original image; it is not rounded.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    gain = min(from_shape[0] / to_shape[0], from_shape[1] / to_shape[1])
    pad_x = (from_shape[1] - to_shape[1] * gain) / 2
    pad_y = (from_shape[0] - to_shape[0] * gain) / 2
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, to_shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, to_shape[0])
    return boxes


def draw_overlay(
    image: np.ndarray,
    boxes,
    color: tuple[int, int, int] = (255, 0, 0),
    alpha: float = 0.2,
) -> np.ndarray:
    """Return a copy of `image` with every xyxy box filled with a translucent colour.

    Pixels inside any box become (1 - alpha) * pixel + alpha * color; pixels outside all boxes
    are untouched. Overlapping boxes are blended once, not once per box.
    """
    height, width = image.shape[:2]
    inside = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        x1, x2 = (int(np.clip(round(v), 0, width)) for v in (x1, x2))
        y1, y2 = (int(np.clip(round(v), 0, height)) for v in (y1, y2))
        inside[y1:y2, x1:x2] = True

    output = image.copy()
    blended = (1 - alpha) * image[inside].astype(np.float32) + alpha * np.asarray(
        color, dtype=np.float32
    )
    output[inside] = np.rint(blended).astype(image.dtype)
    return output
