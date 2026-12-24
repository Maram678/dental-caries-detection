"""Post-processing and the detector pipeline, with a stand-in for the YOLOv5 model.

No YOLOv5 code and no weights are loaded here: the stand-in returns a hand-written prediction
tensor in YOLOv5's raw output format (centre x, centre y, width, height, objectness, class scores).
"""

import pathlib
import pickle
import platform

import numpy as np
import pytest
import torch

from caries_detection.config import Settings
from caries_detection.detector import (
    CariesDetector,
    Detection,
    WeightsNotFoundError,
    non_max_suppression,
    posix_paths_on_windows,
    to_model_input,
)


def _row(x1, y1, x2, y2, objectness, caries, sounds):
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, objectness, caries, sounds]


def test_to_model_input_shape_range_and_channel_order():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[..., 0] = 255  # red channel
    batch = to_model_input(image)
    assert batch.shape == (1, 3, 4, 6) and batch.dtype == torch.float32
    assert batch[0, 0].eq(1.0).all() and batch[0, 1:].eq(0.0).all()


def test_nms_keeps_best_of_overlapping_boxes_and_filters_class_and_confidence():
    prediction = torch.tensor(
        [
            _row(10, 10, 110, 110, 0.9, 0.9, 0.05),  # caries, conf 0.81: kept
            _row(15, 12, 112, 108, 0.8, 0.8, 0.05),  # overlaps the first, lower conf: suppressed
            _row(200, 200, 260, 260, 0.5, 0.6, 0.1),  # separate caries box, conf 0.30: kept
            _row(300, 50, 360, 110, 0.9, 0.2, 0.9),  # best class is "sounds": filtered out
            _row(50, 300, 90, 340, 0.3, 0.3, 0.1),  # objectness passes, conf 0.09 does not
            _row(120, 300, 160, 340, 0.05, 0.99, 0.0),  # objectness below the threshold
        ]
    )
    out = non_max_suppression(prediction, 0.1, 0.45, classes=(0,))

    assert out.shape == (2, 6)
    assert out[:, :4].tolist() == [[10, 10, 110, 110], [200, 200, 260, 260]]
    assert out[:, 4].tolist() == pytest.approx([0.81, 0.30])
    assert out[:, 5].tolist() == [0, 0]


def test_nms_is_class_aware_when_no_class_filter_is_given():
    # Two boxes in the same place with different classes must both survive.
    prediction = torch.tensor(
        [
            _row(10, 10, 110, 110, 0.9, 0.9, 0.0),
            _row(10, 10, 110, 110, 0.8, 0.0, 0.9),
        ]
    )
    out = non_max_suppression(prediction, 0.1, 0.45, classes=None)
    assert sorted(out[:, 5].tolist()) == [0, 1]


def test_nms_keeps_boxes_below_the_iou_threshold():
    # IoU of these two boxes is 1/3, below 0.45, so both stay.
    prediction = torch.tensor(
        [_row(0, 0, 100, 100, 0.9, 0.9, 0.0), _row(50, 0, 150, 100, 0.8, 0.9, 0.0)]
    )
    assert len(non_max_suppression(prediction, 0.1, 0.45, classes=(0,))) == 2
    assert len(non_max_suppression(prediction, 0.1, 0.30, classes=(0,))) == 1


def test_nms_respects_max_detections_and_orders_by_confidence():
    rows = [_row(i * 50, 0, i * 50 + 20, 20, 0.5 + i * 0.05, 1.0, 0.0) for i in range(6)]
    out = non_max_suppression(torch.tensor(rows), 0.1, 0.45, classes=(0,), max_detections=3)
    assert out[:, 4].tolist() == pytest.approx([0.75, 0.70, 0.65])


def test_nms_returns_empty_tensor_when_nothing_passes():
    prediction = torch.tensor([_row(0, 0, 10, 10, 0.01, 0.5, 0.5)])
    assert non_max_suppression(prediction, 0.1, 0.45, classes=(0,)).shape == (0, 6)
    assert non_max_suppression(torch.zeros((0, 7)), 0.1, 0.45).shape == (0, 6)


def test_nms_rejects_wrong_shape():
    with pytest.raises(ValueError):
        non_max_suppression(torch.zeros((1, 3, 7)))


class FakeYolo(torch.nn.Module):
    """Returns a fixed prediction and records the batch it was given."""

    def __init__(self, rows):
        super().__init__()
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.names = {0: "caries", 1: "sounds"}
        self.rows = torch.tensor(rows)
        self.seen_shape = None

    def forward(self, batch):
        self.seen_shape = tuple(batch.shape)
        assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0
        # Same structure as YOLOv5 in eval mode: (predictions, feature maps).
        return self.rows.unsqueeze(0), []


def test_detect_maps_boxes_back_to_the_original_image():
    # A 200 x 400 image is scaled by 1.04 to 208 x 416 and padded by 8 rows top and bottom.
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    model = FakeYolo(
        [
            _row(104, 60, 208, 164, 0.9, 0.9, 0.05),  # original box (100, 50, 200, 150)
            _row(300, 100, 380, 180, 0.9, 0.1, 0.9),  # "sounds": not reported
        ]
    )
    detections = CariesDetector(Settings(), model=model).detect(image)

    assert model.seen_shape == (1, 3, 224, 416)
    assert detections == [
        Detection(
            box=(100, 50, 200, 150), confidence=pytest.approx(0.81), class_id=0, class_name="caries"
        )
    ]
    assert detections[0].to_dict() == {
        "box": [100, 50, 200, 150],
        "confidence": 0.81,
        "class_id": 0,
        "class_name": "caries",
    }


def test_detect_returns_empty_list_when_nothing_is_found():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    model = FakeYolo([_row(0, 0, 10, 10, 0.01, 0.5, 0.5)])
    assert CariesDetector(Settings(), model=model).detect(image) == []


def test_missing_weights_raise_a_clear_error(tmp_path):
    missing = tmp_path / "weights" / "best.pt"
    detector = CariesDetector(Settings(weights=missing))
    with pytest.raises(WeightsNotFoundError) as error:
        detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    message = str(error.value)
    assert str(missing) in message and "CARIES_WEIGHTS" in message
    assert isinstance(error.value, FileNotFoundError)


# A pickle that builds pathlib.PosixPath("runs/train/exp"), as a Linux-trained checkpoint does.
_POSIX_PATH_PICKLE = b"cpathlib\nPosixPath\n(Vruns/train/exp\ntR."


@pytest.mark.skipif(platform.system() != "Windows", reason="the shim only acts on Windows")
def test_posix_path_shim_lets_linux_pickles_load_on_windows():
    with pytest.raises(Exception, match="PosixPath"):
        pickle.loads(_POSIX_PATH_PICKLE)

    original = pathlib.PosixPath
    with posix_paths_on_windows():
        loaded = pickle.loads(_POSIX_PATH_PICKLE)
    assert isinstance(loaded, pathlib.WindowsPath)
    assert pathlib.PosixPath is original


@pytest.mark.skipif(platform.system() == "Windows", reason="checks the no-op branch")
def test_posix_path_shim_does_nothing_elsewhere():
    original = pathlib.PosixPath
    with posix_paths_on_windows():
        assert pathlib.PosixPath is original


_STAND_IN_HUBCONF = '''
import torch


class StandIn(torch.nn.Module):
    """Mimics what YOLOv5's hub entry point returns with autoshape=False."""

    def __init__(self, path, device):
        super().__init__()
        self.stride = 32
        self.names = ["caries", "sounds"]
        self.loaded_from = path
        self.requested_device = device

    def forward(self, batch):
        # One caries box covering x 104-208, y 60-164 of the letterboxed image.
        return torch.tensor([[[156.0, 112.0, 104.0, 104.0, 0.9, 0.9, 0.05]]]), []


def custom(path="model.pt", autoshape=True, _verbose=True, device=None):
    assert autoshape is False, "the app does its own pre- and post-processing"
    return StandIn(path, device)
'''


def test_model_is_loaded_through_torch_hub_from_a_local_folder(tmp_path):
    """The loading call itself, against a stand-in for a local YOLOv5 clone."""
    repo = tmp_path / "yolov5"
    repo.mkdir()
    (repo / "hubconf.py").write_text(_STAND_IN_HUBCONF, encoding="utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"placeholder, never unpickled by the stand-in")

    detector = CariesDetector(Settings(weights=weights, yolov5_source=str(repo)))
    detections = detector.detect(np.zeros((200, 400, 3), dtype=np.uint8))

    model = detector.load()
    assert model.loaded_from == str(weights) and model.requested_device is None
    assert not model.training
    assert [d.box for d in detections] == [(100, 50, 200, 150)]
    assert detections[0].class_name == "caries"
    assert detector.load() is model  # loaded once, then reused
