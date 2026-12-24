# Dental Caries Detection from Clinical Photos

A YOLOv5s detector fine-tuned on a small set of labelled intraoral photos, served by a Flask web app: upload a photo and get it back with the regions the model flags as caries tinted red. It was built as a freelance project for a dental clinic and delivered as a working tool.

> **Medical disclaimer.** This is a decision-support aid, not a diagnostic device. It has not been clinically validated, it misses lesions and flags healthy surfaces (see [Results](#results)), and its output must not replace examination by a dentist.

## Problem

Caries can be overlooked when a clinician reviews photos quickly. This tool gives a second look: it marks the areas of a clinical photo that the model considers worth checking, so that a person can examine them.

## Where it is useful

- A prompt for the clinician to re-check specific surfaces during a photo review.
- A visual aid when explaining findings to a patient.

It is not suitable for screening without a clinician, for radiographs, or for any decision made from the overlay alone.

## Key features

- Web page with a one-click upload, in Arabic, the language of the tool's users.
- `POST /predict` returns the photo with detected regions highlighted; `POST /predict/json` returns the boxes and confidences.
- Detection logic split into small functions (letterbox, non-maximum suppression, box rescaling, overlay) that are tested without the model.
- Uploads are validated (file type, size, readable image) and processed in memory; nothing is stored unless you ask for it.
- All thresholds and paths in one YAML file.
- The training procedure is documented in [`training/`](training/README.md).

## How it works

```mermaid
flowchart LR
    A[Uploaded photo] --> B[Validate type,<br/>size, content]
    B --> C[Letterbox<br/>to 416 px]
    C --> D[YOLOv5s<br/>fine-tuned]
    D --> E[NMS, caries<br/>class only]
    E --> F[Rescale boxes<br/>to the photo]
    F --> G[Red overlay<br/>as JPEG]
    F --> H[Boxes as JSON]
```

| Setting | Value |
|---|---|
| Model | YOLOv5s, about 7.0M parameters, fine-tuned from COCO weights |
| Classes in the model | `caries` (0) and `sounds` (1); the app reports class 0 only |
| Input size | Longer side scaled to 416 px, shorter side padded to a multiple of the model stride (32) |
| Confidence threshold | 0.1 |
| NMS IoU threshold | 0.45 |
| Maximum detections per image | 1000 |
| Overlay | Box filled with red at 20% opacity |
| Upload limits | jpg, jpeg, png, bmp, webp; 10 MB |

These are the values of the delivered app and of the detect step in the training notebook. They live in [`configs/default.yaml`](configs/default.yaml).

The checkpoint is a pickled YOLOv5 model object, so the YOLOv5 code must be importable to load it. The app gets that code through `torch.hub.load("ultralytics/yolov5:master", "custom", path=..., autoshape=False)` the first time a photo is submitted. torch.hub downloads the repository once and caches it; a local clone can be used instead (see [Getting started](#getting-started)). Loading with `autoshape=False` returns the bare network, and the preprocessing and post-processing around it are this project's own code in [`imaging.py`](src/caries_detection/imaging.py) and [`detector.py`](src/caries_detection/detector.py).

## Dataset

The dataset is **not included** in this repository. It consists of clinical photos, which are sensitive, and it must not be committed here.

What the training log shows:

| Split | Images | Labelled boxes |
|---|---|---|
| Train | 72 | not shown in the log |
| Validation | 20 | 106 (56 `caries`, 50 `sounds`) |

There are two classes, `caries` and `sounds`. The second presumably marks sound tooth surfaces; the app ignores it. The notebooks also refer to a `test/images` folder in the same dataset, but no log evaluates it.

The author uploaded the dataset to Kaggle as `maramkhalid67/cariesdetection-dataset`.

The photos come from the clinic project this tool was built for. The dataset is not included in this repository, and details of how the images were collected and labelled are not published here.

Anyone reusing the data must check its licence and the consent under which the photos were taken. The folder layout and label format YOLOv5 expects are described in [`training/README.md`](training/README.md).

## Results

From the log of the original Kaggle training run (`cariesdetection-using-yolo`, YOLOv5s, 416 px, batch 16, 150 epochs, all completed). YOLOv5 validated the best checkpoint on the validation split and printed:

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 20 | 106 | 0.540 | 0.612 | 0.516 | 0.203 |
| caries | 20 | 56 | 0.543 | 0.445 | 0.431 | 0.154 |
| sounds | 20 | 50 | 0.537 | 0.780 | 0.601 | 0.252 |

How to read this:

- **Only the validation split was evaluated, and there is no held-out test evaluation.** The same 20 images were used to choose the best checkpoint, so these figures are optimistic, and with 56 caries boxes they are also noisy.
- The row that matters for the app is `caries`: mAP50 of 0.431, and a recall of 0.445 at the confidence threshold where YOLOv5 reports precision and recall (the one that maximises F1). At that point the model finds fewer than half of the labelled caries boxes.
- The app runs at a confidence threshold of 0.1, which finds more boxes and produces more false alarms. Precision and recall at that threshold were not measured.
- The log is of the notebook's latest saved run, dated 4 May 2026. The checkpoint used by the app has the size of the `best.pt` this run saved (14.3 MB), but the log cannot confirm that it came from this exact run, so treat the table as indicative of the deployed model, not as a measurement of it.
- The refactored app in this repository has not been run with the real weights (see [Limitations](#limitations)).

To measure the deployed checkpoint, including on a labelled test split, use the `val.py` commands in [`training/README.md`](training/README.md).

## Getting started

Requires Python 3.10 or later. A GPU is optional for inference.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The install includes `ultralytics`, which current YOLOv5 code imports and which declares the full `opencv-python` wheel as a dependency. On a server without GUI libraries you may need to remove that wheel afterwards and reinstall `opencv-python-headless`.

### Model weights

The fine-tuned checkpoint (`best.pt`, about 14 MB) is not tracked in git. Download it from the [v1.0 release](https://github.com/Maram678/dental-caries-detection/releases/tag/v1.0) and put it at:

```
weights/best.pt
```

or point the app at another location with `CARIES_WEIGHTS=/path/to/file.pt` or the `weights` key in the config. The earlier version of this project kept the file in the repository root as `best (1).pt`; the release asset is that same file, renamed. The COCO-pretrained `yolov5s.pt` is only a starting point for training and is not needed to run the app. If the weights are missing, the app still starts and answers uploads with HTTP 503 and a message naming the expected path.

Only load checkpoints you trust: a `.pt` file is a pickle and can run code when it is loaded.

### Run the app

```bash
python -m caries_detection.app            # http://127.0.0.1:5000
```

The model loads on the first upload, which takes longer than later ones. That first load needs internet access once, so that torch.hub can download the YOLOv5 code. To run offline, or to pin an exact YOLOv5 commit, clone it yourself and point the app at the folder:

```bash
git clone https://github.com/ultralytics/yolov5
YOLOV5_SOURCE=./yolov5 python -m caries_detection.app    # PowerShell: $env:YOLOV5_SOURCE = "./yolov5" first
```

With gunicorn (Linux or macOS), as in the `Procfile`:

```bash
gunicorn --pythonpath src --timeout 120 "caries_detection.app:create_app()"
```

### API

| Route | Request | Response |
|---|---|---|
| `GET /` | | Upload page |
| `POST /predict` | multipart form, image in field `file` | JPEG with detected regions tinted red |
| `POST /predict/json` | same | JSON with image size, count and detections |

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:5000/predict -o result.jpg
curl -F "file=@photo.jpg" http://127.0.0.1:5000/predict/json
```

```json
{
  "image": {"width": 1280, "height": 720},
  "count": 1,
  "detections": [
    {"box": [412, 233, 498, 310], "confidence": 0.3712, "class_id": 0, "class_name": "caries"}
  ]
}
```

The values above show the format only. Boxes are `[x1, y1, x2, y2]` in pixels of the uploaded photo. Errors come back as `{"error": "..."}` with status 400 (no file, unsupported type, unreadable image), 413 (file too large), 503 (weights missing) or 500.

### Train and evaluate

Training uses YOLOv5's own scripts. The commands, the dataset layout and a cleaned copy of the training notebook are in [`training/`](training/README.md).

### Tests

```bash
pytest
ruff check .
```

The tests use generated images and a stand-in for the model. They need neither the weights, nor YOLOv5, nor OpenCV.

## Project structure

```
dental-caries-detection/
├── README.md
├── pyproject.toml
├── requirements.txt              # runtime dependencies, read by pyproject.toml
├── Procfile                      # gunicorn start command
├── configs/default.yaml          # thresholds, paths, upload limits
├── src/caries_detection/
│   ├── app.py                    # Flask routes and upload validation
│   ├── detector.py               # lazy model loading, NMS, detection pipeline
│   ├── imaging.py                # decode, letterbox, box rescaling, overlay (numpy and Pillow)
│   ├── config.py                 # settings loader
│   └── templates/index.html      # upload page
├── training/
│   ├── README.md                 # dataset layout, exact commands, logged results
│   ├── data.example.yaml
│   └── cariesdetection_using_yolo.ipynb
├── weights/                      # put best.pt here (not tracked)
└── tests/
```

## Changes from the original

The model, its training settings and the inference thresholds are unchanged. The app was restructured, and these points behave differently from the version that was delivered:

| Change | Reason |
|---|---|
| YOLOv5 is no longer cloned with `os.system("git clone ...")` when the module is imported. The code is fetched and cached by `torch.hub` on first use, or read from a local clone. | Importing the app should not run shell commands or need the network, and a failed clone left the app broken with an unrelated import error. |
| Weights are read from a configurable path, default `weights/best.pt`, and are not stored in git. A missing file gives a clear HTTP 503. | The file was committed as `best (1).pt`, with the path hardcoded. |
| The uploaded file name is never used as a path. Type (extension allow-list), size (10 MB) and content (must decode as an image) are checked. | The original saved uploads under the client-supplied name, which allows path traversal and overwriting, and accepted any file. |
| Photos are processed in memory. Copies are kept only when `save_dir` is set, under a random prefix plus the sanitised name. | The original kept every upload and result on disk indefinitely, which is not appropriate for clinical photos by default. |
| The overlay is a true 20% blend of red over each box, as in the training notebook. | The original app added 20% red to the red channel once per box. Its comment says it matches the notebook, but that formula leaves pixels whose red channel is already saturated, such as bright enamel, unchanged, and it stacks where boxes overlap. |
| Letterbox, box rescaling and NMS are implemented in this package (numpy, and `torchvision.ops.nms`) following YOLOv5's `letterbox`, `scale_boxes` and `non_max_suppression` with the same thresholds. | The original imported them from the clone's top-level `utils` package, which cannot be relied on after a torch.hub load. Having them here also makes them testable. They have not been compared with YOLOv5's functions on real model output. |
| Photos are decoded with Pillow, applying the EXIF orientation as `cv2.imread` did, and the result is always encoded as JPEG. | The app's own code uses OpenCV only for the resize, and falls back to Pillow without it. The original wrote the result with the upload's extension but labelled every response `image/jpeg`. |
| The `PosixPath` to `WindowsPath` alias is applied only on Windows and only while the checkpoint is being read. | It is needed to load a checkpoint trained on Linux, which stores `pathlib` paths, on Windows. The original replaced the class for the whole process. |
| Error responses are JSON and do not include exception text. Debug `print` calls became `logging`, and the client's file name is not logged. | Exception text was sent to the browser. File names can identify patients. |
| Removed the unused `apply_overlay` function, duplicated imports and repeated globals. | Dead code. |
| Added `POST /predict/json`. | Lets other software use the detections; the image route is unchanged for the web page. |
| Dependencies rewritten; `runtime.txt` (Python 3.9) dropped. | The old list pinned torch 1.9 and numpy 1.21 and named a package, `yaml`, that does not exist under that name. |

In the training notebook: comments translated to English; paths and settings moved to one configuration cell; the unused `roboflow` install and unused imports removed; overlays written to their own folder (the original wrote into `yolov5/segment/`, which exists only because the YOLOv5 repository happens to contain a folder with that name); PNG and JPEG files accepted, not only `.jpg`; box coordinates clamped at zero; the detect output folder cleared before each run so label files are not appended to.

## Limitations

- **Small dataset, validation-only metrics.** 72 training and 20 validation images. Nothing was measured on held-out data, and it is not known whether photos of the same patient appear in both splits.
- **Modest accuracy.** On validation the model found fewer than half of the labelled caries boxes at its best-F1 threshold. Expect both missed lesions and false alarms.
- **Not clinically validated.** No comparison with dentists, no study on real clinic workflow, no regulatory assessment.
- **Refactor not run end to end.** The tests cover the pre- and post-processing, the loading call (against a stand-in for the YOLOv5 repository) and the routes with a fake detector. Real YOLOv5 inference with the fine-tuned weights was not executed with this code, so small differences from the delivered app are possible.
- **Boxes, not outlines.** The whole rectangle is tinted, including healthy tissue around a lesion.
- **Photos only.** The model was trained on clinical photos and says nothing about radiographs.
- **YOLOv5 dependency.** The default follows the YOLOv5 `master` branch, which can change; pin a commit through a local clone for anything long-lived. YOLOv5 is licensed under AGPL-3.0, which matters for commercial use.
- **No access control.** The app has no authentication or rate limiting and should sit behind something that does. The `Procfile` deployment has not been re-tested after the restructuring.
- **Interface language.** The upload page is in Arabic only.

## Next steps

- Label a held-out test set, split by patient, and report precision and recall at the app's threshold of 0.1.
- Collect and label more photos, with review of the labels by a dentist.
- Choose the confidence threshold from a precision-recall curve instead of a fixed 0.1.
- Finish the YOLOv9 comparison that was started (see [`training/README.md`](training/README.md)).
- Export the model to ONNX so that serving no longer needs the YOLOv5 code.

## Source and credits

- Training notebook: [CariesDetection_using_Yolo](https://www.kaggle.com/code/maramkhalid67/cariesdetection-using-yolo) on Kaggle. An inference-only notebook, [TestYoloModel](https://www.kaggle.com/code/maramkhalid67/testyolomodel), runs the same detect and overlay steps with the exported weights.
- The model and training scripts are YOLOv5 by Glenn Jocher and Ultralytics (AGPL-3.0). The app follows YOLOv5's `detect.py` for preprocessing and post-processing.
- The setup, train and detect cells of the notebook follow the public Roboflow tutorial notebook for training YOLOv5 on custom data. The overlay step and the web app were written for this project.

## Licence

Released under the [MIT License](LICENSE). This covers the code in this repository. The detector it loads is Ultralytics software under AGPL-3.0, whose terms apply to using the model.
