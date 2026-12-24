# How the model was trained

The detector is YOLOv5s (Ultralytics), fine-tuned from the COCO-pretrained `yolov5s.pt` checkpoint with
YOLOv5's own `train.py`. No training code was written for this project: its own parts are the choice
of settings below and the step that turns the detections into the red overlay.

- [`cariesdetection_using_yolo.ipynb`](cariesdetection_using_yolo.ipynb): cleaned copy of the Kaggle
  notebook (setup, train, detect, overlay, display). It has no outputs and has not been re-run after
  cleaning.
- [`data.example.yaml`](data.example.yaml): the dataset description YOLOv5 expects.

## Dataset layout

YOLOv5 reads images and labels from parallel folders. Each image has a text file with the same name
holding one line per box: `class x_center y_center width height`, all normalised to 0-1.

```
dataset/
├── train/
│   ├── images/    # 72 images in the logged run
│   └── labels/
└── valid/
    ├── images/    # 20 images, 106 labelled boxes (56 caries, 50 sounds)
    └── labels/
```

Copy `data.example.yaml` to `data.yaml` and set `path` to this folder. Class 0 is `caries` and class 1
is `sounds`.

## Commands

Run from a folder that contains a YOLOv5 clone (`git clone https://github.com/ultralytics/yolov5`,
then `pip install -r yolov5/requirements.txt`). A GPU is needed for training.

Train, with the settings of the original run:

```bash
python yolov5/train.py --img 416 --batch 16 --epochs 150 \
    --data data.yaml --weights yolov5s.pt --cache
```

Everything else was left at YOLOv5's defaults. The run log records them as:

| Setting | Value |
|---|---|
| Image size / batch size / epochs | 416 / 16 / 150 |
| Starting weights | `yolov5s.pt` (COCO); 343 of 349 items transferred, detection head rebuilt for 2 classes |
| Optimiser | SGD, lr0 0.01, final lr factor 0.01, momentum 0.937, weight decay 0.0005 |
| Warm-up | 3 epochs |
| Hyperparameter file | `data/hyps/hyp.scratch-low.yaml` |
| Augmentation | Mosaic 1.0, horizontal flip 0.5, HSV 0.015 / 0.7 / 0.4, translate 0.1, scale 0.5 |
| Early-stopping patience / seed | 100 / 0 |
| Environment | YOLOv5 v7.0-482-gebb9d2e4, Python 3.10.12, torch 2.5.1+cu121, one Tesla T4 |

Validate a checkpoint on the validation split:

```bash
python yolov5/val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 416
```

The original notebook did not call `val.py`. The figures below come from the validation that
`train.py` runs on the best checkpoint when training ends, which uses the same defaults (confidence
0.001, NMS IoU 0.6), so `val.py` should give close but not necessarily identical numbers.

Evaluate on a held-out test split, which has not been done yet. It needs a labelled `test` entry in
`data.yaml`:

```bash
python yolov5/val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 416 --task test
```

Detect on a folder of photos, caries class only, and save the boxes as text files:

```bash
python yolov5/detect.py --weights runs/train/exp/weights/best.pt --img 416 --conf 0.1 \
    --source path/to/photos --classes 0 --save-txt --name results
```

The notebook then reads those text files and fills each box with red at 20% opacity. The web app does
the same in one step.

## What the logged run shows

From the Kaggle log of `cariesdetection-using-yolo` (the run is dated 4 May 2026 in the log):

- 72 training images and 20 validation images were loaded.
- All 150 epochs completed, in 0.066 hours on a Tesla T4. No error or interruption appears.
- Validation of `best.pt` on the 20 validation images:

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 20 | 106 | 0.540 | 0.612 | 0.516 | 0.203 |
| caries | 20 | 56 | 0.543 | 0.445 | 0.431 | 0.154 |
| sounds | 20 | 50 | 0.537 | 0.780 | 0.601 | 0.252 |

- The detect step then ran on 8 unlabelled photos and reported between 2 and 13 caries boxes per
  photo. Those photos have no ground truth, so this step measures nothing.

The number of labelled boxes in the training split is not in the log, because the line that reports it
is cut off. The validation split is the only data the model was scored on, and it was also used to
pick the best checkpoint. Nothing was evaluated on a held-out test set.

## The YOLOv9 experiment

A second Kaggle notebook, `object-detection-using-yolo`, trains YOLOv5s again and then sets up a
YOLOv9 run (GELAN-C, 50 epochs at 640 px, batch 16, starting from `gelan-c.pt`). Its log shows that
only the first part ran: YOLOv5s trained for 150 epochs at 720 px (rounded up to 736), batch 20, on a different,
single-class version of the data with 82 training and 15 validation images, ending at precision 0.629,
recall 0.422, mAP50 0.427 and mAP50-95 0.162 on the 45 validation boxes at the last epoch. The next
cell then failed with `NameError: name 'model' is not defined` and the run stopped, so the YOLOv9
cells never executed and there are no YOLOv9 results to report. That notebook is not included here.
Its YOLOv9 cells follow the public Roboflow tutorial notebook on training YOLOv9 on a custom dataset
(by Piotr Skalski), and its later cells read from a hard-coded run folder (`exp7`) that a fresh run
would not create.

## Credits

- YOLOv5, by Glenn Jocher and Ultralytics, released under the AGPL-3.0 licence.
- The setup, train and detect cells follow the public Roboflow tutorial notebook for training YOLOv5
  on custom data. The overlay step was added for this project.
