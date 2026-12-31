"""
Task A3 (part 1): Train an Object Detector on Your Own Labelled Images
=====================================================================

1. Label ~150 images with LabelImg / Roboflow / CVAT in Pascal VOC (.xml) format
   (see docs/LABELLING_GUIDE.md), e.g.

        data/my_dataset/
            images/       img001.jpg ...
            annotations/  img001.xml ...

2. Train:
        python a5_task_train_custom_dataset.py --data-dir data/my_dataset

3. Test & show results:
        python a6_task_test_custom_dataset.py --checkpoint outputs/train/<run>/best_model.pth

Models (--model):
    mobilenet_v3_fpn  COCO pre-trained Faster R-CNN, fine-tuned   (default, fast, good on CPU)
    resnet50_fpn      COCO pre-trained Faster R-CNN, fine-tuned   (more accurate, use a GPU)
    custom            Faster R-CNN with the hand-built CNN backbone from Part A,
                      trained from scratch (needs many epochs; for comparison)

No labelled data yet? Create a synthetic dataset to test the pipeline:
        python tools/make_synthetic_dataset.py
        python a5_task_train_custom_dataset.py --data-dir data/shapes
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets import VOCDataset, collate_fn, discover_voc_classes, get_transforms, train_test_split_files
from src.detection_models import TRAINABLE_MODELS, build_trainable_detector, count_parameters
from src.engine import LOSS_NAMES, predict_dataset, train_one_epoch
from src.metrics import evaluate_detections
from src.utils import get_device, print_header, set_seed
from src.visualization import plot_loss_history

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="Train Faster R-CNN on a Pascal VOC dataset")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "my_dataset"))
    p.add_argument("--model", choices=TRAINABLE_MODELS, default="mobilenet_v3_fpn")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=None,
                   help="Default: 0.005 for pre-trained models, 0.01 for custom")
    p.add_argument("--test-ratio", type=float, default=0.2, help="Fraction of images held out for testing")
    p.add_argument("--min-size", type=int, default=512, help="Images are resized so the short side = this")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    lr = args.lr or (0.01 if args.model == "custom" else 0.005)
    run_name = args.run_name or f"{Path(args.data_dir).name}_{args.model}"
    out_dir = ROOT / "outputs" / "train" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print_header("Task A3: Train Faster R-CNN on your labelled data")

    # 1. Data ----------------------------------------------------------------
    class_names = discover_voc_classes(args.data_dir)
    all_files = VOCDataset(args.data_dir, class_names).file_names
    train_files, test_files = train_test_split_files(all_files, args.test_ratio, args.seed)
    train_ds = VOCDataset(args.data_dir, class_names, get_transforms(train=True), train_files)
    test_ds = VOCDataset(args.data_dir, class_names, get_transforms(train=False), test_files)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate_fn)

    print(f"Device   : {device}")
    print(f"Dataset  : {args.data_dir}")
    print(f"Classes  : {class_names}")
    print(f"Images   : {len(train_ds)} train | {len(test_ds)} test")

    # 2. Model ----------------------------------------------------------------
    num_classes = len(class_names) + 1  # + background
    model = build_trainable_detector(args.model, num_classes, min_size=args.min_size).to(device)
    params = count_parameters(model)
    print(f"Model    : {args.model} | {params['total'] / 1e6:.1f} M params "
          f"({params['trainable'] / 1e6:.1f} M trainable)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 3. Train ----------------------------------------------------------------
    print_header("Training", width=50)
    print("Loss = RPN cls (BCE) + RPN box (Smooth L1) + Det cls (CE) + Det box (Smooth L1)\n")
    history = {k: [] for k in ["epoch", "loss", *LOSS_NAMES, "val_map50"]}
    best_map, class_ids = -1.0, list(range(1, num_classes))
    for epoch in range(1, args.epochs + 1):
        losses = train_one_epoch(model, optimizer, train_loader, device, epoch)
        scheduler.step()
        preds, gts = predict_dataset(model, test_loader, device)
        val_map = evaluate_detections(preds, gts, class_ids, 0.5)["mAP"]

        history["epoch"].append(epoch)
        for k in ["loss", *LOSS_NAMES]:
            history[k].append(losses[k])
        history["val_map50"].append(val_map)

        parts = " | ".join(f"{LOSS_NAMES[k].split(' (')[0]} {losses[k]:.3f}" for k in LOSS_NAMES)
        flag = ""
        if val_map >= best_map:  # on a tie keep the later (longer trained) model
            best_map, flag = val_map, "  <- best"
            torch.save({"state_dict": model.state_dict(), "model_name": args.model,
                        "class_names": class_names, "min_size": args.min_size,
                        "data_dir": str(Path(args.data_dir).resolve()),
                        "train_files": train_files, "test_files": test_files,
                        "epoch": epoch, "val_map50": val_map}, out_dir / "best_model.pth")
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {losses['loss']:.3f} ({parts}) | "
              f"test mAP@0.5 {val_map:.3f}{flag}")

    # 4. Save -----------------------------------------------------------------
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    plot_loss_history(history, out_dir / "training_curves.png")
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "lr": lr,
                                                     "class_names": class_names,
                                                     "best_test_map50": best_map}, indent=2))
    print(f"\nBest test mAP@0.5: {best_map:.3f}")
    print(f"Checkpoint -> {out_dir / 'best_model.pth'}")
    print(f"Next: python a6_task_test_custom_dataset.py --checkpoint \"{out_dir / 'best_model.pth'}\"")


if __name__ == "__main__":
    main()
