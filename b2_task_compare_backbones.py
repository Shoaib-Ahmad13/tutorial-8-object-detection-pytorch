"""
Task B2: Take Another Two Models with Different Backbones
=========================================================

Compares three COCO pre-trained Faster R-CNN detectors on the same images:

    resnet50_fpn       ResNet-50 + FPN         (tutorial model)
    resnet50_fpn_v2    improved ResNet-50 + FPN (newer training recipe)
    mobilenet_v3_fpn   MobileNet-V3-Large + FPN (lightweight, fast)

Reports parameters, inference time and detections per model, and saves a
side-by-side picture (rows = models, columns = images).

Usage:
    python b2_task_compare_backbones.py
    python b2_task_compare_backbones.py --images img1.jpg img2.jpg --threshold 0.6
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.detection_models import (
    DISPLAY_NAMES,
    PRETRAINED_DETECTORS,
    coco_class_names,
    count_parameters,
    detect_objects,
    load_pretrained_detector,
)
from src.utils import get_device, print_header, timer
from src.visualization import plot_bar_comparison, plot_detection_grid

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "compare_backbones"


def parse_args():
    p = argparse.ArgumentParser(description="Compare Faster R-CNN backbones")
    p.add_argument("--images", nargs="+",
                   default=[str(ROOT / "images" / n) for n in ("dog.jpg", "dog_2.jpg", "dog_3.jpg")])
    p.add_argument("--models", nargs="+", choices=list(PRETRAINED_DETECTORS),
                   default=list(PRETRAINED_DETECTORS))
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    names = coco_class_names()
    images = [(Path(p), TF.to_tensor(Image.open(p).convert("RGB"))) for p in args.images]

    print_header("Task B2: Faster R-CNN with different backbones")
    print(f"Device: {device} | images: {', '.join(p.name for p, _ in images)}")

    rows, grid = [], []
    for model_name in args.models:
        print_header(PRETRAINED_DETECTORS[model_name][2], width=60)
        model = load_pretrained_detector(model_name, device)
        detect_objects(model, images[0][1])  # warm-up run (not timed)

        times, n_dets = [], 0
        for path, img in images:
            with timer() as t:
                boxes, labels, scores = detect_objects(model, img, args.threshold)
            times.append(t["seconds"] * 1000)
            n_dets += len(boxes)
            found = ", ".join(f"{names[int(l)]} {float(s):.2f}" for l, s in zip(labels, scores))
            print(f"  {path.name:<12s} {t['seconds'] * 1000:7.0f} ms | {found or 'nothing'}")
            grid.append({"image": img, "boxes": boxes, "labels": labels, "scores": scores,
                         "title": f"{DISPLAY_NAMES[model_name]} - {path.name}"})

        rows.append({"model": DISPLAY_NAMES[model_name],
                     "params_M": round(count_parameters(model)["total"] / 1e6, 1),
                     "avg_inference_ms": round(sum(times) / len(times), 0),
                     "detections": n_dets})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    print_header("Summary")
    print(df.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "backbone_comparison.csv", index=False)
    plot_detection_grid(grid, names, OUTPUT_DIR / "detections_by_backbone.png", cols=len(images))
    plot_bar_comparison(list(df["model"]), {"Parameters (M)": list(df["params_M"]),
                                            "Inference time (ms / image)": list(df["avg_inference_ms"])},
                        OUTPUT_DIR / "backbone_comparison.png")

    print_header("Observations")
    print("* All backbones share the same Faster R-CNN detection pipeline (RPN + ROI heads);\n"
          "  only the feature extractor changes.\n"
          "* MobileNet-V3 is several times faster and smaller, at the cost of lower accuracy,\n"
          "  especially on small objects (it works on lower-resolution images).\n"
          "* ResNet-50-FPN-v2 uses the same backbone with a better training recipe and gives\n"
          "  the most accurate boxes, but is the slowest.\n"
          "* For accuracy numbers (mAP) run b3_task_evaluate_map.py.")


if __name__ == "__main__":
    main()
