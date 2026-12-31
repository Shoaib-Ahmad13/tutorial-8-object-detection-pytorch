# Labelling Guide: Creating Your Own Object-Detection Dataset

This guide covers Task A3: label about 150 images, then train and test your own detector.

## 1. Collect images

- Aim for **~150 images**. 30–50 or more per class gives better results.
- Pick **2–5 object classes**, e.g. `bottle`, `cup`, `phone`.
- Vary the background, lighting, angle, distance and number of objects per image.
- Use JPG or PNG. Any resolution works, because the training script resizes the images.

## 2. Label with a tool (Pascal VOC format)

Any of these tools works. Export or save in **Pascal VOC (.xml)** format.

### Option A: LabelImg (offline desktop app)
```bash
pip install labelImg
labelImg
```
1. **Open Dir** → choose your images folder.
2. **Change Save Dir** → choose an `annotations` folder.
3. Make sure the format button on the left says **PascalVOC**, not YOLO.
4. Press **W** to draw a box, type the class name, then **Ctrl+S** to save and **D** to go to the next image.

> LabelImg can crash on Python 3.10+. If it does, install it in a separate Python 3.9 environment or use Option B/C.

### Option B: Roboflow (website, free)
1. Create a project (**Object Detection**), upload your images and draw boxes in the annotation tool.
2. **Generate** a dataset version, then **Export** → format **Pascal VOC** → download the zip.

### Option C: CVAT (website or self-hosted)
1. Create a task with your labels and upload the images.
2. Annotate with rectangles.
3. **Export task dataset** → **PASCAL VOC 1.1**.

### Labelling tips
- Draw boxes **tight** around the visible object.
- Label **every** instance of your classes in every image. A missed object teaches the model that it is background.
- Use **exactly** the same class name every time. `Bottle` and `bottle` count as two different classes.

## 3. Put the data in the project

Any of these layouts works:

```
data/my_dataset/                 data/my_dataset/            data/my_dataset/
├── images/                      ├── img001.jpg              ├── JPEGImages/
│   ├── img001.jpg               ├── img001.xml              │   └── ...
│   └── ...                      ├── img002.jpg              └── Annotations/
└── annotations/                 └── img002.xml                  └── ...
    ├── img001.xml               (LabelImg default)          (VOC / CVAT export)
    └── ...
```

Each `.xml` must have the same file name as its image (`img001.jpg` ↔ `img001.xml`).
Class names are read from the XML files automatically.

> **Roboflow export:** the zip usually contains `train/`, `valid/` and `test/` folders, each with images and XMLs side by side.
> Copy the files from all three into one folder, because the training script makes its own 80/20 train/test split.

## 4. Train and test

```bash
# Train: 80% of the images for training, 20% held out for testing
python a5_task_train_custom_dataset.py --data-dir data/my_dataset --epochs 15

# Test: mAP, per-class AP, precision-recall curves, prediction pictures
python a6_task_test_custom_dataset.py --checkpoint outputs/train/my_dataset_mobilenet_v3_fpn/best_model.pth

# Try a brand-new photo
python a6_task_test_custom_dataset.py --checkpoint outputs/train/my_dataset_mobilenet_v3_fpn/best_model.pth --image path/to/photo.jpg
```

Optional comparisons:
```bash
# More accurate pre-trained model (slow on CPU; best with a GPU)
python a5_task_train_custom_dataset.py --data-dir data/my_dataset --model resnet50_fpn

# Your own CNN backbone from Part A, trained from scratch (expect a much lower mAP)
python a5_task_train_custom_dataset.py --data-dir data/my_dataset --model custom --epochs 30
```

## 5. Report your results

Copy these files from `outputs/train/<run>/` into `results/` and add your numbers to the README:
- `training_curves.png`: losses and test mAP per epoch
- `test_results/test_predictions.png`: predictions (coloured) vs. ground truth (dashed)
- `test_results/pr_curves.png` and `test_results/per_class_ap.csv`
- `test_results/map_summary.csv`: mAP@0.5, mAP@0.75, mAP@[0.5:0.95]
