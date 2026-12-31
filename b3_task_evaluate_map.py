"""
Task B3: Take a Bunch of Data, Evaluate the Pre-trained Models and Find the mAP
==============================================================================

Default data: the Penn-Fudan pedestrian dataset (170 street images with
labelled people, ~50 MB, downloaded automatically into data/).
The COCO models already know the class 'person', so no training is needed.

Your own data: a Pascal VOC folder whose class names are COCO names
(e.g. person, car, dog, bicycle ...):
    python b3_task_evaluate_map.py --dataset voc --data-dir data/my_coco_images

Usage:
    python b3_task_evaluate_map.py                      # all 3 models, all 170 images
    python b3_task_evaluate_map.py --max-images 50      # quicker on a CPU
    python b3_task_evaluate_map.py --models mobilenet_v3_fpn
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets import PennFudanDataset, VOCDataset, collate_fn
from src.detection_models import (
    DISPLAY_NAMES,
    PRETRAINED_DETECTORS,
    coco_class_names,
    load_pretrained_detector,
)
from src.engine import predict_dataset
from src.metrics import evaluate_coco_style, evaluate_detections
from src.utils import get_device, print_header, timer
from src.visualization import plot_bar_comparison, plot_detection_grid, plot_pr_curves

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "evaluate_map"


def parse_args():
    p = argparse.ArgumentParser(description="mAP of pre-trained Faster R-CNN models")
    p.add_argument("--dataset", choices=["pennfudan", "voc"], default="pennfudan")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--models", nargs="+", choices=list(PRETRAINED_DETECTORS),
                   default=list(PRETRAINED_DETECTORS))
    p.add_argument("--max-images", type=int, default=0, help="0 = all images")
    p.add_argument("--score-threshold", type=float, default=0.5,
                   help="Confidence for precision/recall and drawings (AP uses all scores)")
    return p.parse_args()


def build_dataset(args):
    """Return (dataset, list of COCO class ids that appear in it)."""
    coco = coco_class_names()
    if args.dataset == "pennfudan":
        ds = PennFudanDataset(args.data_dir, max_images=args.max_images)
        return ds, [coco.index("person")]
    ds = VOCDataset(args.data_dir)
    unknown = [c for c in ds.class_names if c not in coco]
    if unknown:
        raise ValueError(f"Classes {unknown} are not COCO classes, the pre-trained model "
                         "cannot detect them. Rename them or train your own model (a5).")
    # map dataset label ids (1..K) to COCO ids so they match the model output
    ds.class_to_id = {name: coco.index(name) for name in ds.class_names}
    if args.max_images > 0:
        ds.pairs = ds.pairs[: args.max_images]
    return ds, [coco.index(n) for n in ds.class_names]


def keep_classes(predictions, class_ids):
    """Ignore predictions of classes that are not labelled in the dataset."""
    out = []
    for p in predictions:
        m = np.isin(p["labels"], class_ids)
        out.append({k: v[m] for k, v in p.items()})
    return out


def main():
    args = parse_args()
    device = get_device()
    names = coco_class_names()
    dataset, class_ids = build_dataset(args)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    n_gt = sum(len(dataset[i][1]["boxes"]) for i in range(len(dataset)))

    print_header("Task B3: mAP of pre-trained Faster R-CNN models")
    print(f"Device : {device}")
    print(f"Data   : {args.dataset} | {len(dataset)} images | {n_gt} labelled objects | "
          f"classes: {[names[c] for c in class_ids]}")

    rows, curves, examples = [], {}, []
    for model_name in args.models:
        print(f"\nEvaluating {DISPLAY_NAMES[model_name]} ...")
        model = load_pretrained_detector(model_name, device)
        with timer() as t:
            preds, gts = predict_dataset(model, loader, device)
        preds = keep_classes(preds, class_ids)

        res = evaluate_detections(preds, gts, class_ids, 0.5, args.score_threshold)
        coco = evaluate_coco_style(preds, gts, class_ids)
        prec = np.mean([r["precision"] for r in res["per_class"].values()])
        rec = np.mean([r["recall"] for r in res["per_class"].values()])
        rows.append({"model": DISPLAY_NAMES[model_name],
                     **{k: round(v, 3) for k, v in coco.items()},
                     f"precision@{args.score_threshold}": round(float(prec), 3),
                     f"recall@{args.score_threshold}": round(float(rec), 3),
                     "sec_per_image": round(t["seconds"] / len(dataset), 2)})
        print(f"  mAP@0.5 = {coco['mAP@0.5']:.3f} | mAP@[0.5:0.95] = {coco['mAP@[0.5:0.95]']:.3f}")

        # P-R curve of the first evaluated class for every model
        curves[len(curves)] = res["curves"][class_ids[0]]
        for i in range(min(3, len(dataset))):
            keep = preds[i]["scores"] >= args.score_threshold
            examples.append({"image": dataset[i][0], "boxes": preds[i]["boxes"][keep],
                             "labels": preds[i]["labels"][keep], "scores": preds[i]["scores"][keep],
                             "gt_boxes": gts[i]["boxes"],
                             "title": f"{DISPLAY_NAMES[model_name]} - {gts[i]['file_name']}"})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    print_header("Results")
    print(df.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / f"map_{args.dataset}.csv", index=False)
    plot_pr_curves(curves, [r["model"] for r in rows], OUTPUT_DIR / f"pr_curves_{args.dataset}.png",
                   title=f"Precision-Recall for '{names[class_ids[0]]}' (IoU 0.5)")
    plot_bar_comparison(list(df["model"]), {"mAP@0.5": list(df["mAP@0.5"]),
                                            "mAP@[0.5:0.95]": list(df["mAP@[0.5:0.95]"])},
                        OUTPUT_DIR / f"map_comparison_{args.dataset}.png")
    plot_detection_grid(examples, names, OUTPUT_DIR / f"examples_{args.dataset}.png", cols=3)
    print("\nDashed white boxes = ground truth, coloured boxes = model detections.")
    if args.dataset == "pennfudan":
        print("Note: Penn-Fudan does not label small / heavily occluded people. The models often\n"
              "find them anyway, and those correct detections count as false positives, which\n"
              "is why precision is much lower than recall while mAP stays high.")


if __name__ == "__main__":
    main()
