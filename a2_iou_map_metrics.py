"""
Tutorial 8 (Part A): IoU, Precision, Recall, AP and mAP
=======================================================

Steps 8-11 of the tutorial:

    Step 8  - Calculate Intersection over Union (IoU)
    Step 9  - Calculate precision and recall
    Step 10 - Calculate Average Precision (AP) and mean Average Precision (mAP)
    Step 11 - Sample values for obtaining mAP

Then a small multi-image example shows how mAP is computed on a dataset
(predictions ranked by confidence -> precision-recall curve -> area = AP).

Usage:
    python a2_iou_map_metrics.py
"""

from pathlib import Path

import numpy as np

from src.metrics import (
    calculate_ap,
    calculate_iou,
    calculate_map,
    calculate_precision_recall,
    evaluate_coco_style,
    evaluate_detections,
)
from src.utils import print_header
from src.visualization import plot_pr_curves

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "metrics"


def main():
    # ----------------------------------------------------------------------- #
    # Step 8 - IoU
    # ----------------------------------------------------------------------- #
    print_header("Step 8: Intersection over Union (IoU)")
    box_a = [0.10, 0.10, 0.40, 0.40]   # (xmin, ymin, xmax, ymax)
    box_b = [0.12, 0.12, 0.42, 0.42]
    box_c = [0.50, 0.50, 0.80, 0.80]
    print(f"IoU(A, B) = {calculate_iou(box_a, box_b):.4f}   (large overlap)")
    print(f"IoU(A, C) = {calculate_iou(box_a, box_c):.4f}   (no overlap)")
    print(f"IoU(A, A) = {calculate_iou(box_a, box_a):.4f}   (identical boxes)")

    # ----------------------------------------------------------------------- #
    # Step 9 - Precision & recall
    # ----------------------------------------------------------------------- #
    print_header("Step 9: Precision & Recall (one image)")
    pred_boxes = [[0.10, 0.10, 0.40, 0.40], [0.50, 0.50, 0.80, 0.80], [0.60, 0.10, 0.90, 0.30]]
    pred_scores = [0.9, 0.7, 0.6]
    pred_labels = [1, 2, 1]
    gt_boxes = [[0.12, 0.12, 0.42, 0.42], [0.50, 0.50, 0.80, 0.80]]
    gt_labels = [1, 2]
    precision, recall = calculate_precision_recall(pred_boxes, pred_scores, pred_labels,
                                                   gt_boxes, gt_labels)
    print("3 predictions, 2 ground-truth boxes -> 2 TP, 1 FP, 0 FN")
    print(f"Precision = TP / (TP + FP) = {precision:.3f}")
    print(f"Recall    = TP / (TP + FN) = {recall:.3f}")

    # ----------------------------------------------------------------------- #
    # Steps 10 & 11 - AP and mAP with the tutorial's sample values
    # ----------------------------------------------------------------------- #
    print_header("Steps 10-11: AP & mAP with the tutorial sample values")
    predictions = [
        {"boxes": [[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.8]], "scores": [0.9, 0.7], "labels": [1, 2]}
    ]
    ground_truths = [
        {"boxes": [[0.12, 0.12, 0.42, 0.42], [0.5, 0.5, 0.8, 0.8]], "labels": [1, 2]}
    ]
    num_classes = 80  # number of classes in the dataset (e.g. 80 for COCO)

    print(f"AP for a perfect P-R point (P=1, R=1): {calculate_ap([1.0], [1.0]):.2f}")
    mean_ap = calculate_map(predictions, ground_truths, num_classes)
    print(f"Mean Average Precision (mAP): {mean_ap:.2f}   <- tutorial output")
    mean_ap_present = calculate_map(predictions, ground_truths, num_classes,
                                    only_present_classes=True)
    print(f"mAP over classes present in the data: {mean_ap_present:.2f}")
    print("\nWhy 0.03? Both predictions are correct (AP = 1 for classes 1 and 2), but the\n"
          "tutorial averages over all 79 non-background classes, and the 77 classes that\n"
          "never appear get AP = 0:  (1 + 1) / 79 = 0.025.  Standard practice is to average\n"
          "only over classes that have ground-truth boxes, which gives 1.00.")

    # ----------------------------------------------------------------------- #
    # Dataset-level example: ranking by confidence -> P-R curve -> AP
    # ----------------------------------------------------------------------- #
    print_header("Dataset example: 4 images, 2 classes (cat=1, dog=2)")
    class_names = ["background", "cat", "dog"]
    gts = [
        {"boxes": np.array([[10, 10, 60, 60], [70, 20, 120, 80]]), "labels": np.array([1, 2])},
        {"boxes": np.array([[30, 30, 90, 90]]), "labels": np.array([1])},
        {"boxes": np.array([[5, 5, 50, 70], [60, 60, 110, 110]]), "labels": np.array([2, 2])},
        {"boxes": np.array([[20, 40, 80, 100]]), "labels": np.array([1])},
    ]
    preds = [
        {"boxes": np.array([[12, 8, 62, 58], [72, 25, 118, 82], [0, 0, 30, 30]]),
         "scores": np.array([0.95, 0.88, 0.40]), "labels": np.array([1, 2, 1])},
        {"boxes": np.array([[28, 35, 92, 95]]), "scores": np.array([0.80]), "labels": np.array([1])},
        {"boxes": np.array([[8, 2, 52, 66], [100, 0, 140, 40]]),
         "scores": np.array([0.91, 0.55]), "labels": np.array([2, 2])},
        {"boxes": np.array([[60, 60, 100, 100]]), "scores": np.array([0.65]), "labels": np.array([1])},
    ]
    result = evaluate_detections(preds, gts, class_ids=[1, 2], iou_threshold=0.5)
    print(f"{'class':<8}{'AP@0.5':>8}{'precision':>11}{'recall':>8}{'#GT':>6}{'#pred':>7}")
    for cls, r in result["per_class"].items():
        print(f"{class_names[cls]:<8}{r['ap']:>8.3f}{r['precision']:>11.3f}{r['recall']:>8.3f}"
              f"{r['num_gt']:>6}{r['num_pred']:>7}")
    print(f"\nmAP@0.5 = {result['mAP']:.3f}")
    for name, value in evaluate_coco_style(preds, gts, [1, 2]).items():
        print(f"{name:<15} = {value:.3f}")

    plot_pr_curves(result["curves"], class_names, OUTPUT_DIR / "pr_curves_example.png",
                   title=f"Precision-Recall (mAP@0.5 = {result['mAP']:.2f})")


if __name__ == "__main__":
    main()
