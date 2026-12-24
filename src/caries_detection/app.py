"""Flask app: upload a clinical photo, get it back with detected caries regions highlighted.

Run locally:      python -m caries_detection.app
Run with gunicorn: gunicorn --pythonpath src "caries_detection.app:create_app()"
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from caries_detection.config import Settings, load_settings
from caries_detection.detector import CariesDetector, WeightsNotFoundError
from caries_detection.imaging import decode_image, draw_overlay, encode_jpeg

logger = logging.getLogger(__name__)


class UploadError(ValueError):
    """The request did not contain a usable image; reported to the client as HTTP 400."""


def allowed_extension(filename: str, allowed: tuple[str, ...]) -> str | None:
    """Return the lower-case extension of `filename` if it is in `allowed`, else None."""
    if "." not in filename:
        return None
    extension = filename.rsplit(".", 1)[1].lower()
    return extension if extension in allowed else None


def unique_filename(filename: str, allowed: tuple[str, ...]) -> str:
    """Build a name that is safe to use in a path and does not collide with other uploads.

    The client's file name is never trusted: path separators and other unsafe characters are
    removed by werkzeug's secure_filename, and a random prefix keeps two uploads with the same
    name apart. The extension is checked on the raw name first, because secure_filename drops
    non-ASCII characters and would turn an all-Arabic name such as "<arabic>.jpg" into "jpg".
    """
    extension = allowed_extension(filename, allowed)
    if extension is None:
        raise UploadError(f"Unsupported file type. Allowed: {', '.join(sorted(allowed))}.")
    # Backslashes are path separators only on Windows; normalise them so the result is the same
    # on every platform.
    stem = secure_filename(filename.rsplit(".", 1)[0].replace("\\", "/"))
    prefix = uuid.uuid4().hex
    return f"{prefix}_{stem}.{extension}" if stem else f"{prefix}.{extension}"


def create_app(settings: Settings | None = None, detector=None) -> Flask:
    """Build the Flask app. `detector` only needs a `detect(image) -> list[Detection]` method."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = settings or load_settings()
    detector = detector or CariesDetector(settings)

    app = Flask(__name__)
    # Flask rejects larger request bodies with HTTP 413 before they are read into memory.
    app.config["MAX_CONTENT_LENGTH"] = int(settings.max_upload_mb * 1024 * 1024)

    def keep_copy(folder: str, name: str, data: bytes) -> None:
        if settings.save_dir is None:
            return
        target = Path(settings.save_dir) / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)

    def run_detection():
        """Validate the upload, run the detector and return (safe name, image, detections)."""
        file = request.files.get("file")
        if file is None:
            raise UploadError("No file uploaded. Send the image in a form field named 'file'.")
        if not file.filename:
            raise UploadError("No file selected.")
        name = unique_filename(file.filename, settings.allowed_extensions)
        data = file.read()
        try:
            image = decode_image(data)
        except ValueError as error:
            raise UploadError(str(error)) from error
        detections = detector.detect(image)
        # The client's file name can identify a patient, so only the random prefix is logged.
        logger.info("Upload %s: %d detection(s)", name[:32], len(detections))
        keep_copy("uploads", name, data)
        return name, image, detections

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/predict")
    def predict():
        """Return the uploaded image as a JPEG with the detected regions tinted."""
        name, image, detections = run_detection()
        result = draw_overlay(
            image, [d.box for d in detections], settings.overlay_color, settings.overlay_alpha
        )
        jpeg = encode_jpeg(result)
        keep_copy("results", f"{name.rsplit('.', 1)[0]}.jpg", jpeg)
        return send_file(io.BytesIO(jpeg), mimetype="image/jpeg")

    @app.post("/predict/json")
    def predict_json():
        """Return the detections as JSON: boxes in pixels of the uploaded image, and confidences."""
        _, image, detections = run_detection()
        return jsonify(
            image={"width": image.shape[1], "height": image.shape[0]},
            count=len(detections),
            detections=[d.to_dict() for d in detections],
        )

    @app.errorhandler(UploadError)
    def upload_error(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(WeightsNotFoundError)
    def weights_missing(error):
        logger.error("%s", error)
        return jsonify(error=str(error)), 503

    @app.errorhandler(Exception)
    def unexpected_error(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        # Details go to the log, not to the client.
        logger.exception("Unhandled error while processing a request")
        return jsonify(error="Error processing image."), 500

    return app


def main() -> None:
    """Start Flask's development server."""
    parser = argparse.ArgumentParser(description="Caries detection web app (development server).")
    parser.add_argument("--config", help="YAML settings file (default: configs/default.yaml)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    args = parser.parse_args()
    create_app(load_settings(args.config)).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
