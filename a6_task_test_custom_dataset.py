"""
Task A3 (part 2): Test the Trained Detector and Show the Results
================================================================

Loads the checkpoint from a5_task_train_custom_dataset.py and, on the held-out
test images, reports:
    * mAP@0.5, mAP@0.75 and COCO-style mAP@[0.5:0.95]
    * AP, precision and recall per class
    * precision-recall curves
    * a grid of predictions (coloured) vs. ground truth (dashed white)

Usage:
    python a6_task_test_custom_dataset.py --checkpoint outputs/train/<run>/best_model.pth
    python a6_task_test_custom_dataset.py --checkpoint ... --image path/to/new_image.jpg
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from src.datasets import VOCDataset, collate_fn, get_transforms
from src.detection_models import build_trainable_detector, detect_objects
from src.engine import predict_dataset
from src.metrics import evaluate_coco_style, evaluate_detections
from src.utils import get_device, print_header
from src.visualization import plot_detection_grid, plot_pr_curves, plot_single_detection


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained detector on the test split")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default=None, help="Default: the folder used for training")
    p.add_argument("--score-threshold", type=float, default=0.5, help="Confidence for drawing and for the precision/recall columns")
    p.add_argument("--num-show", type=int, default=9, help="Test images to draw")
    p.add_argument("--image", default=None, help="Also predict a single new image")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    out_dir = ckpt_path.parent / "test_results"
    class_names = ckpt["class_names"]
    names_with_bg = ["background"] + class_names

    model = build_trainable_detector(ckpt["model_name"], len(class_names) + 1,
                                     min_size=ckpt["min_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    data_dir = args.data_dir or ckpt["data_dir"]
    test_ds = VOCDataset(data_dir, class_names, get_transforms(train=False), ckpt["test_files"])
    loader = DataLoader(test_ds, batch_size=2, shuffle=False, collate_fn=collate_fn)

    print_header("Task A3: Test results")
    print(f"Model      : {ckpt['model_name']} (epoch {ckpt['epoch']})")
    print(f"Test images: {len(test_ds)}  |  classes: {class_names}")

    # ---------------------------------------------------------------- metrics
    preds, gts = predict_dataset(model, loader, device)
    class_ids = list(range(1, len(class_names) + 1))
    result = evaluate_detections(preds, gts, class_ids, iou_threshold=0.5,
                                 score_threshold=args.score_threshold)
    coco = evaluate_coco_style(preds, gts, class_ids)

    rows = [{"class": names_with_bg[c], "AP@0.5": round(r["ap"], 3), "precision@0.5conf": round(r["precision"], 3),
             "recall@0.5conf": round(r["recall"], 3), "ground_truth": r["num_gt"], "predictions": r["num_pred"]}
            for c, r in result["per_class"].items()]
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    print()
    for name, value in coco.items():
        print(f"{name:<15} = {value:.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "per_class_ap.csv", index=False)
    pd.DataFrame([coco]).to_csv(out_dir / "map_summary.csv", index=False)
    plot_pr_curves(result["curves"], names_with_bg, out_dir / "pr_curves.png",
                   title=f"Test set (mAP@0.5 = {coco['mAP@0.5']:.3f})")

    # ---------------------------------------------------------------- pictures
    items = []
    for i in range(min(args.num_show, len(test_ds))):
        image, target = test_ds[i]
        p = preds[i]
        keep = p["scores"] >= args.score_threshold
        items.append({"image": image, "boxes": p["boxes"][keep], "labels": p["labels"][keep],
                      "scores": p["scores"][keep], "gt_boxes": target["boxes"],
                      "title": target["file_name"]})
    plot_detection_grid(items, names_with_bg, out_dir / "test_predictions.png")

    if args.image:
        image = TF.to_tensor(Image.open(args.image).convert("RGB"))
        boxes, labels, scores = detect_objects(model, image, args.score_threshold)
        print(f"\nDetections in {args.image}:")
        for b, l, s in zip(boxes, labels, scores):
            print(f"  {names_with_bg[int(l)]:<12s} {float(s):.2f}  {[round(v) for v in b.tolist()]}")
        plot_single_detection(image, boxes, labels, scores, names_with_bg,
                              out_dir / f"prediction_{Path(args.image).stem}.png")
    print(f"\nResults saved in {out_dir}")


if __name__ == "__main__":
    main()
