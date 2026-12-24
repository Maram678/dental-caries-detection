"""Flask routes and upload validation, with the detector replaced by a fake."""

import io
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from caries_detection.app import UploadError, allowed_extension, create_app, unique_filename
from caries_detection.config import Settings, load_settings
from caries_detection.detector import CariesDetector, Detection
from caries_detection.imaging import decode_image

ALLOWED = Settings().allowed_extensions
REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeDetector:
    """Reports one fixed box and remembers the image it was asked about."""

    def __init__(self, detections=None):
        self.detections = (
            [Detection(box=(8, 4, 24, 20), confidence=0.5, class_id=0, class_name="caries")]
            if detections is None
            else detections
        )
        self.images = []

    def detect(self, image):
        self.images.append(image)
        return self.detections


def image_bytes(width=40, height=30, fmt="PNG", color=(200, 200, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(client, route, data, filename):
    return client.post(
        route, data={"file": (io.BytesIO(data), filename)}, content_type="multipart/form-data"
    )


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def client(detector):
    app = create_app(Settings(), detector=detector)
    app.config["TESTING"] = True
    return app.test_client()


def test_home_serves_the_upload_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b'id="uploadForm"' in response.data
    assert b"fetch('/predict'" in response.data


@pytest.mark.parametrize("route", ["/predict", "/predict/json"])
def test_post_without_file_is_rejected(client, route):
    response = client.post(route, data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "No file uploaded" in response.get_json()["error"]


@pytest.mark.parametrize("route", ["/predict", "/predict/json"])
def test_post_with_empty_filename_is_rejected(client, route):
    response = upload(client, route, image_bytes(), "")
    assert response.status_code == 400


@pytest.mark.parametrize(
    "filename", ["notes.txt", "scan.pdf", "shell.php", "noextension", "a.jpg.exe"]
)
def test_post_with_bad_extension_is_rejected(client, detector, filename):
    response = upload(client, "/predict", image_bytes(), filename)
    assert response.status_code == 400
    assert "Unsupported file type" in response.get_json()["error"]
    assert detector.images == []


def test_post_with_non_image_content_is_rejected(client, detector):
    response = upload(client, "/predict", b"this is not an image", "tooth.jpg")
    assert response.status_code == 400
    assert "not a readable image" in response.get_json()["error"]
    assert detector.images == []


def test_predict_returns_jpeg_with_overlay_inside_the_box_only(client, detector):
    response = upload(client, "/predict", image_bytes(), "tooth.png")

    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert detector.images[0].shape == (30, 40, 3)

    result = decode_image(response.data).astype(int)
    assert result.shape == (30, 40, 3)
    # Grey (200, 200, 200) blended with 20% red is about (211, 160, 160). JPEG is lossy, so
    # compare pixels away from the box edge with a tolerance.
    assert np.abs(result[12, 16] - [211, 160, 160]).max() <= 12
    assert np.abs(result[26, 35] - [200, 200, 200]).max() <= 12


def test_predict_with_no_detections_returns_the_image_unchanged():
    client = create_app(Settings(), detector=FakeDetector(detections=[])).test_client()
    response = upload(client, "/predict", image_bytes(), "tooth.jpeg")
    assert response.status_code == 200
    assert np.abs(decode_image(response.data).astype(int) - 200).max() <= 3


def test_predict_json_returns_boxes_and_confidences(client):
    response = upload(client, "/predict/json", image_bytes(fmt="JPEG"), "tooth.JPG")
    assert response.status_code == 200
    assert response.get_json() == {
        "image": {"width": 40, "height": 30},
        "count": 1,
        "detections": [
            {"box": [8, 4, 24, 20], "confidence": 0.5, "class_id": 0, "class_name": "caries"}
        ],
    }


def test_upload_larger_than_the_limit_is_rejected(detector):
    settings = replace(Settings(), max_upload_mb=0.001)  # about 1 kB
    client = create_app(settings, detector=detector).test_client()
    response = upload(client, "/predict", b"x" * 5000, "tooth.jpg")
    assert response.status_code == 413
    assert detector.images == []


def test_missing_weights_give_503_with_instructions(tmp_path):
    settings = replace(Settings(), weights=tmp_path / "best.pt")
    client = create_app(settings, detector=CariesDetector(settings)).test_client()
    response = upload(client, "/predict", image_bytes(), "tooth.png")
    assert response.status_code == 503
    assert "Model weights not found" in response.get_json()["error"]


def test_unexpected_errors_do_not_leak_details():
    class BrokenDetector:
        def detect(self, image):
            raise RuntimeError("secret internal path /srv/app")

    client = create_app(Settings(), detector=BrokenDetector()).test_client()
    response = upload(client, "/predict", image_bytes(), "tooth.png")
    assert response.status_code == 500
    assert response.get_json() == {"error": "Error processing image."}


def test_unknown_route_and_wrong_method_return_json_errors(client):
    assert client.get("/nope").status_code == 404
    response = client.get("/predict")
    assert response.status_code == 405 and "error" in response.get_json()


def test_copies_are_kept_only_when_save_dir_is_set(tmp_path, detector):
    client = create_app(Settings(), detector=detector).test_client()
    assert upload(client, "/predict", image_bytes(), "tooth.png").status_code == 200
    assert list(tmp_path.iterdir()) == []

    settings = replace(Settings(), save_dir=tmp_path)
    client = create_app(settings, detector=detector).test_client()
    assert upload(client, "/predict", image_bytes(), "../../evil name.png").status_code == 200

    (saved_upload,) = (tmp_path / "uploads").iterdir()
    (saved_result,) = (tmp_path / "results").iterdir()
    assert re.fullmatch(r"[0-9a-f]{32}_evil_name\.png", saved_upload.name)
    assert saved_result.name == saved_upload.name.replace(".png", ".jpg")
    assert saved_upload.read_bytes() == image_bytes()


def test_allowed_extension():
    assert allowed_extension("tooth.jpg", ALLOWED) == "jpg"
    assert allowed_extension("TOOTH.PNG", ALLOWED) == "png"
    assert allowed_extension("archive.tar.jpeg", ALLOWED) == "jpeg"
    assert allowed_extension("tooth.gif", ALLOWED) is None
    assert allowed_extension("tooth.jpg.exe", ALLOWED) is None
    assert allowed_extension("jpg", ALLOWED) is None
    assert allowed_extension("", ALLOWED) is None


@pytest.mark.parametrize(
    ("filename", "pattern"),
    [
        ("tooth.jpg", r"[0-9a-f]{32}_tooth\.jpg"),
        ("My Photo (1).JPG", r"[0-9a-f]{32}_My_Photo_1\.jpg"),
        ("../../etc/passwd.png", r"[0-9a-f]{32}_etc_passwd\.png"),
        ("..\\..\\windows\\system.png", r"[0-9a-f]{32}_windows_system\.png"),
        # secure_filename removes non-ASCII characters; the extension must survive that.
        ("\u0635\u0648\u0631\u0629.jpg", r"[0-9a-f]{32}\.jpg"),
        (".png", r"[0-9a-f]{32}\.png"),
    ],
)
def test_unique_filename_is_safe(filename, pattern):
    name = unique_filename(filename, ALLOWED)
    assert re.fullmatch(pattern, name), name
    assert "/" not in name and "\\" not in name and ".." not in name


def test_unique_filename_differs_between_uploads_and_rejects_bad_types():
    assert unique_filename("tooth.jpg", ALLOWED) != unique_filename("tooth.jpg", ALLOWED)
    with pytest.raises(UploadError):
        unique_filename("tooth.exe", ALLOWED)


def test_default_yaml_matches_the_built_in_defaults(monkeypatch):
    for variable in ("CARIES_CONFIG", "CARIES_WEIGHTS", "YOLOV5_SOURCE"):
        monkeypatch.delenv(variable, raising=False)
    assert load_settings(REPO_ROOT / "configs" / "default.yaml") == Settings()


def test_settings_overrides_and_errors(tmp_path, monkeypatch):
    for variable in ("CARIES_CONFIG", "YOLOV5_SOURCE"):
        monkeypatch.delenv(variable, raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("conf_threshold: 0.25\nclasses: [0, 1]\nsave_dir: kept\n", encoding="utf-8")
    monkeypatch.setenv("CARIES_WEIGHTS", "elsewhere/model.pt")

    settings = load_settings(config)
    assert settings.conf_threshold == 0.25
    assert settings.classes == (0, 1)
    assert settings.save_dir == Path("kept")
    assert settings.weights == Path("elsewhere/model.pt")
    assert settings.iou_threshold == 0.45

    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")
    config.write_text("confidence: 0.25\n", encoding="utf-8")
    with pytest.raises(ValueError, match="confidence"):
        load_settings(config)
