"""
Tutorial 8_B: Object Detection using Faster R-CNN (Pre-Trained Model)
=====================================================================

PyTorch version of the tutorial steps:

    Step 1 - Import libraries
    Step 2 - Load the pre-trained Faster R-CNN model and the COCO class labels
             (torchvision's fasterrcnn_resnet50_fpn = PyTorch equivalent of the
              TF-Hub "faster_rcnn/resnet50_v1" model)
    Step 3 - Function for performing object detection
    Step 4 - Function for displaying the image with bounding boxes
    Step 5 - Evaluate the model on an image   (Task: test it with your own image)

Usage:
    python b1_pretrained_detection.py
    python b1_pretrained_detection.py --image "D:/my pictures/street.jpg" --threshold 0.6
"""

# --------------------------------------------------------------------------- #
# Step 1 - Import libraries
# --------------------------------------------------------------------------- #
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.detection_models import PRETRAINED_DETECTORS, coco_class_names, load_pretrained_detector
from src.utils import get_device, print_header, timer
from src.visualization import plot_single_detection

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="Detect objects with a pre-trained Faster R-CNN")
    p.add_argument("--image", default=str(ROOT / "images" / "dog.jpg"),
                   help="Path to your own image")
    p.add_argument("--model", choices=list(PRETRAINED_DETECTORS), default="resnet50_fpn")
    p.add_argument("--threshold", type=float, default=0.5, help="Minimum confidence score")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Step 3 - Function for performing object detection
# --------------------------------------------------------------------------- #
@torch.no_grad()
def detect_objects(image_path, model, threshold: float = 0.5):
    """Load an image, run the detector and keep detections with score >= threshold.

    Returns:
        image (tensor 3xHxW, 0..1), boxes (N,4) pixels (x1,y1,x2,y2), class ids (N,), scores (N,)
    """
    print(f"Loading image from: {image_path}")
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Could not load image at {image_path}. Please check the file path.")

    image = TF.to_tensor(Image.open(image_path).convert("RGB"))  # RGB, values 0..1
    device = next(model.parameters()).device
    detections = model([image.to(device)])[0]  # the model resizes/normalises internally

    boxes = detections["boxes"].cpu()
    class_indices = detections["labels"].cpu()  # already 1-based COCO ids (0 = background)
    scores = detections["scores"].cpu()

    # Filter out detections below the confidence threshold
    valid = scores >= threshold
    return image, boxes[valid], class_indices[valid], scores[valid]


# --------------------------------------------------------------------------- #
# Step 4 - Function for displaying the image with bounding boxes
# --------------------------------------------------------------------------- #
def display_image_with_detections(image, boxes, class_indices, scores, save_path, title=""):
    plot_single_detection(image, boxes, class_indices, scores, coco_class_names(), save_path, title)


def main():
    args = parse_args()
    device = get_device()
    print_header("Tutorial 8_B: Faster R-CNN (pre-trained on COCO)")
    print(f"Device: {device} | Model: {PRETRAINED_DETECTORS[args.model][2]}")

    # ----------------------------------------------------------------------- #
    # Step 2 - Load the pre-trained model + COCO class labels
    # ----------------------------------------------------------------------- #
    model = load_pretrained_detector(args.model, device)
    COCO_CLASSES = coco_class_names()
    print(f"COCO classes: {len([c for c in COCO_CLASSES if c not in ('__background__', 'N/A')])} "
          f"(e.g. {', '.join(COCO_CLASSES[1:8])}, ...)")

    # ----------------------------------------------------------------------- #
    # Step 5 - Evaluate the model with the given image
    # ----------------------------------------------------------------------- #
    try:
        with timer() as t:
            image_rgb, boxes, classes, scores = detect_objects(args.image, model, args.threshold)
    except FileNotFoundError as e:
        print(e)
        return

    print(f"\nFound {len(boxes)} objects with score >= {args.threshold} ({t['seconds']:.2f} s):")
    for box, cls, score in zip(boxes, classes, scores):
        print(f"  {COCO_CLASSES[int(cls)]:<15s} {float(score):.2f}   box {[round(v) for v in box.tolist()]}")

    out_path = ROOT / "outputs" / "pretrained" / f"detections_{Path(args.image).stem}_{args.model}.png"
    display_image_with_detections(image_rgb, boxes, classes, scores, out_path,
                                  title=f"Faster R-CNN {args.model} (score >= {args.threshold})")


if __name__ == "__main__":
    main()
