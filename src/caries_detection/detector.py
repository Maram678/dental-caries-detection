"""YOLOv5 caries detector: lazy model loading, inference and post-processing."""

from __future__ import annotations

import contextlib
import logging
import pathlib
import platform
import threading
from dataclasses import dataclass

import numpy as np
import torch
import torchvision

from caries_detection.config import Settings
from caries_detection.imaging import letterbox, round_up_to_stride, scale_boxes

logger = logging.getLogger(__name__)

# YOLOv5 shifts each class's boxes by class_id * this many pixels so that one NMS call never
# suppresses a box of one class with a box of another. Must exceed any image side.
_CLASS_OFFSET = 7680
# YOLOv5 passes at most this many candidate boxes, highest confidence first, to NMS.
_MAX_NMS_CANDIDATES = 30000


class WeightsNotFoundError(FileNotFoundError):
    """The fine-tuned checkpoint is not at the configured path."""


@dataclass(frozen=True)
class Detection:
    """One detected region, in pixel coordinates of the uploaded image."""

    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    def to_dict(self) -> dict:
        """JSON-serialisable form used by the API."""
        return {
            "box": list(self.box),
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


def to_model_input(image: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """Turn a letterboxed RGB uint8 image (H, W, 3) into a float batch (1, 3, H, W) in [0, 1]."""
    chw = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(chw).to(device).float().div(255.0).unsqueeze(0)


def non_max_suppression(
    prediction: torch.Tensor,
    conf_threshold: float = 0.1,
    iou_threshold: float = 0.45,
    classes: tuple[int, ...] | None = None,
    max_detections: int = 1000,
) -> torch.Tensor:
    """Filter the raw YOLOv5 output for one image and return rows of (x1, y1, x2, y2, conf, class).

    `prediction` has shape (num_boxes, 5 + num_classes) with columns
    (centre x, centre y, width, height, objectness, class scores...). The steps are those of
    YOLOv5's own `non_max_suppression` with its defaults (one label per box, class-aware NMS):
    confidence is objectness times the best class score, boxes below `conf_threshold` and
    boxes of classes not in `classes` are dropped, and torchvision's NMS removes overlaps.
    """
    if prediction.ndim != 2 or prediction.shape[1] < 6:
        raise ValueError(f"Expected a (num_boxes, 5 + num_classes) tensor, got {prediction.shape}")

    rows = prediction[prediction[:, 4] > conf_threshold]
    class_conf, class_id = (rows[:, 5:] * rows[:, 4:5]).max(dim=1)
    keep = class_conf > conf_threshold
    if classes is not None:
        wanted = torch.tensor(classes, device=prediction.device)
        keep &= (class_id.unsqueeze(1) == wanted).any(dim=1)
    rows, class_conf, class_id = rows[keep], class_conf[keep], class_id[keep]
    if not len(rows):
        return prediction.new_zeros((0, 6))

    centre, half_size = rows[:, :2], rows[:, 2:4] / 2
    detections = torch.cat(
        (centre - half_size, centre + half_size, class_conf[:, None], class_id[:, None].float()),
        dim=1,
    )
    order = detections[:, 4].argsort(descending=True)[:_MAX_NMS_CANDIDATES]
    detections = detections[order]
    shifted = detections[:, :4] + detections[:, 5:6] * _CLASS_OFFSET
    kept = torchvision.ops.nms(shifted, detections[:, 4], iou_threshold)
    return detections[kept[:max_detections]]


@contextlib.contextmanager
def posix_paths_on_windows():
    """Let a checkpoint saved on Linux unpickle on Windows.

    YOLOv5 stores its training options inside the checkpoint, and some of them are pathlib
    paths. A checkpoint trained on Kaggle therefore contains PosixPath objects, which Windows
    refuses to create ("cannot instantiate 'PosixPath' on your system"). While the checkpoint
    is being read, PosixPath is aliased to WindowsPath; the alias is removed afterwards.
    On other systems this does nothing.
    """
    if platform.system() != "Windows":
        yield
        return
    original = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        yield
    finally:
        pathlib.PosixPath = original


class CariesDetector:
    """Detects caries regions in RGB images with the fine-tuned YOLOv5 model.

    The model is loaded on the first call to `detect` (or by calling `load`), so creating the
    detector, and with it the web app, is cheap and does not need the weights to be present.
    Pass `model` to use an already loaded model instead; the tests do this with a stand-in.
    """

    def __init__(self, settings: Settings, model=None):
        self.settings = settings
        self._model = model
        self._load_lock = threading.Lock()

    def load(self):
        """Load the model if it is not loaded yet and return it."""
        with self._load_lock:
            if self._model is None:
                self._model = self._load_model()
        return self._model

    def _load_model(self):
        weights = pathlib.Path(self.settings.weights)
        if not weights.is_file():
            raise WeightsNotFoundError(
                f"Model weights not found at '{weights}'. Copy the fine-tuned YOLOv5 checkpoint "
                "to that path, or set CARIES_WEIGHTS to where it is (see 'Model weights' in the "
                "README)."
            )

        source = self.settings.yolov5_source
        is_local_clone = pathlib.Path(source).is_dir()
        logger.info("Loading YOLOv5 code from %s and weights from %s", source, weights)
        # The checkpoint is a pickled YOLOv5 model object, so the YOLOv5 Python code has to be
        # importable to read it. torch.hub fetches that code once, caches it, and imports it;
        # the original app ran `git clone` through os.system at import time instead.
        # autoshape=False returns the bare model: pre- and post-processing are done here.
        # trust_repo=True because a server cannot answer torch.hub's interactive prompt.
        with posix_paths_on_windows():
            model = torch.hub.load(
                source,
                "custom",
                path=str(weights),
                autoshape=False,
                device=self.settings.device or None,
                source="local" if is_local_clone else "github",
                trust_repo=True,
            )
        model.eval()
        logger.info("Model ready: stride %d, classes %s", _stride(model), _class_names(model))
        return model

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the detections for one RGB uint8 image of shape (H, W, 3)."""
        model = self.load()
        settings = self.settings
        stride = _stride(model)
        names = _class_names(model)

        size = round_up_to_stride(settings.image_size, stride)
        letterboxed = letterbox(image, size, stride)
        batch = to_model_input(letterboxed, _device(model))
        with torch.no_grad():
            output = model(batch)
        # In eval mode YOLOv5 returns (predictions, raw feature maps); only the first is needed.
        prediction = output[0] if isinstance(output, (list, tuple)) else output
        rows = non_max_suppression(
            prediction[0],
            settings.conf_threshold,
            settings.iou_threshold,
            settings.classes,
            settings.max_detections,
        )
        rows = rows.cpu().numpy()
        boxes = scale_boxes(rows[:, :4], letterboxed.shape[:2], image.shape[:2]).round()
        return [
            Detection(
                box=tuple(int(v) for v in box),
                confidence=float(confidence),
                class_id=int(class_id),
                class_name=names.get(int(class_id), str(int(class_id))),
            )
            for box, confidence, class_id in zip(boxes, rows[:, 4], rows[:, 5])
        ]


def _stride(model) -> int:
    stride = getattr(model, "stride", 32)
    return int(stride.max()) if torch.is_tensor(stride) else int(stride)


def _class_names(model) -> dict[int, str]:
    names = getattr(model, "names", {})
    return dict(names) if isinstance(names, dict) else dict(enumerate(names))


def _device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")
