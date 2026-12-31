"""
Task A2: Take Some Data and Randomly Test What the Custom Model Shows
=====================================================================

Runs the UNTRAINED custom Faster R-CNN (randomly initialised weights) on real
images and visualises:
    1. the RPN objectness heat-map,
    2. the top region proposals,
    3. the final "detections".

Because nothing has been learned yet, the boxes and class scores are random
(class probabilities are ~1/num_classes). Running with two different seeds
gives completely different outputs - this shows why the model must be
trained (Task A3) or a pre-trained model used (Part B).

Usage:
    python a4_task_random_test.py
    python a4_task_random_test.py --images path/to/img1.jpg path/to/img2.jpg
    python a4_task_random_test.py --seeds 0 1 2
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from src.custom_faster_rcnn import CustomFasterRCNN
from src.detection_models import coco_class_names
from src.utils import print_header, set_seed
from src.visualization import draw_detections, save_figure

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "random_test"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_args():
    p = argparse.ArgumentParser(description="Test the untrained custom Faster R-CNN")
    p.add_argument("--images", nargs="+",
                   default=[str(ROOT / "images" / "dog.jpg"), str(ROOT / "images" / "dog_2.jpg")])
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--top-proposals", type=int, default=10)
    return p.parse_args()


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size))
    tensor = TF.to_tensor(img)
    return img, ((tensor - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0)


def main():
    args = parse_args()
    class_names = ["background"] + [c for c in coco_class_names()[1:] if c != "N/A"]  # 80 + bg
    print_header("Task A2: Random test of the untrained custom Faster R-CNN")

    for img_path in args.images:
        img, x = load_image(img_path, args.image_size)
        fig, axes = plt.subplots(len(args.seeds), 3, figsize=(13, 4.3 * len(args.seeds)))
        axes = axes.reshape(len(args.seeds), 3)
        print(f"\nImage: {img_path}")

        for row, seed in enumerate(args.seeds):
            set_seed(seed)
            model = CustomFasterRCNN(num_classes=len(class_names)).eval()
            with torch.no_grad():
                out = model(x)
                dets = model.detect(x, score_threshold=0.0)[0]
            probs = F.softmax(out["class_logits"], dim=1)

            # 1. Objectness heat-map: max over the 9 anchors at each location
            heat = out["rpn_objectness"][0].sigmoid().max(0).values
            axes[row, 0].imshow(img)
            axes[row, 0].imshow(heat, cmap="jet", alpha=0.5,
                                extent=(0, args.image_size, args.image_size, 0))
            axes[row, 0].set_title(f"seed {seed}: RPN objectness")
            axes[row, 0].axis("off")

            # 2. Top proposals
            props = out["rois"][0][: args.top_proposals]
            draw_detections(axes[row, 1], img, props, [0] * len(props), None, None,
                            f"seed {seed}: top {len(props)} proposals", show_labels=False)

            # 3. Final detections (top 5)
            k = min(5, len(dets["scores"]))
            draw_detections(axes[row, 2], img, dets["boxes"][:k], dets["labels"][:k],
                            dets["scores"][:k], class_names, f"seed {seed}: top-5 'detections'")

            print(f"  seed {seed}: {len(out['rois'][0])} proposals | "
                  f"max class probability {probs[:, 1:].max():.4f} "
                  f"(uniform would be {1 / len(class_names):.4f})")
            for i in range(k):
                print(f"      {class_names[int(dets['labels'][i])]:<15s} "
                      f"score {float(dets['scores'][i]):.4f}  box {dets['boxes'][i].round().tolist()}")

        fig.tight_layout()
        save_figure(fig, OUTPUT_DIR / f"random_test_{Path(img_path).stem}.png")

    print_header("What it shows")
    print("* Class probabilities are all close to 1/81 = 0.012 -> the model cannot tell classes apart.\n"
          "* Boxes and labels change completely with the random seed -> nothing is learned yet.\n"
          "* The objectness map has no relation to where the dog is.\n"
          "=> Train the model (a5_task_train_custom_dataset.py) or use a pre-trained one\n"
          "   (b1_pretrained_detection.py) to get meaningful detections.")


if __name__ == "__main__":
    main()
