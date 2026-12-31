"""
Tutorial 8 (Part A): Object Detection using Faster R-CNN - Custom Model
=======================================================================

Steps 1-7 of the tutorial in PyTorch:

    Step 1 - Import libraries
    Step 2 - Construct the backbone (simple CNN feature extractor)
    Step 3 - Construct the Region Proposal Network (objectness + box regression)
    Step 4 - Implement the ROI pooling layer
    Step 5 - Create the classification and regression heads
    Step 6 - Assemble the complete Faster R-CNN model
    Step 7 - Print the model summary

The components live in src/custom_faster_rcnn.py.

Usage:
    python a1_custom_faster_rcnn.py
    python a1_custom_faster_rcnn.py --num-classes 3 --roi-mode align
"""

# --------------------------------------------------------------------------- #
# Step 1 - Import libraries
# --------------------------------------------------------------------------- #
import argparse

import torch
from torchinfo import summary

from src.custom_faster_rcnn import CustomFasterRCNN, describe_model
from src.utils import print_header, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Build and inspect a custom Faster R-CNN")
    p.add_argument("--num-classes", type=int, default=81,
                   help="Classes incl. background (81 = 80 COCO classes + background)")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--roi-mode", choices=["pool", "align"], default="pool",
                   help="'pool' = ROI Pooling, 'align' = ROI Align (like tf crop_and_resize)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(42)

    # ----------------------------------------------------------------------- #
    # Steps 2-6 - Build the components and assemble the model
    # ----------------------------------------------------------------------- #
    faster_rcnn = CustomFasterRCNN(num_classes=args.num_classes, roi_mode=args.roi_mode)
    faster_rcnn.eval()

    # Example inputs: one image and 3 ROIs (x1, y1, x2, y2) in image pixels
    image = torch.rand(1, 3, args.image_size, args.image_size)
    rois = [torch.tensor([[10.0, 20.0, 120.0, 150.0],
                          [50.0, 50.0, 200.0, 200.0],
                          [0.0, 0.0, 100.0, 60.0]])]

    # ----------------------------------------------------------------------- #
    # Step 7 - Model summary
    # ----------------------------------------------------------------------- #
    print_header("Step 7: Model summary")
    summary(faster_rcnn, input_data=[image, rois], depth=3,
            col_names=("output_size", "num_params"), row_settings=("var_names",))

    # ----------------------------------------------------------------------- #
    # Forward pass with given ROIs (like the Keras model with an `rois` input)
    # ----------------------------------------------------------------------- #
    print_header("Forward pass with 3 given ROIs")
    with torch.no_grad():
        out = faster_rcnn(image, rois)
    shapes = {
        "input image": tuple(image.shape),
        "feature map (Step 2)": tuple(out["feature_map"].shape),
        "RPN objectness (Step 3)": tuple(out["rpn_objectness"].shape),
        "RPN box deltas (Step 3)": tuple(out["rpn_bbox_deltas"].shape),
        "pooled ROIs (Step 4)": tuple(out["pooled_rois"].shape),
        "class scores (Step 5)": tuple(out["class_logits"].shape),
        "box regression (Step 5)": tuple(out["box_regression"].shape),
    }
    for name, shape in shapes.items():
        print(f"  {name:<26s} {shape}")

    # ----------------------------------------------------------------------- #
    # Forward pass using the RPN's own proposals (complete Faster R-CNN)
    # ----------------------------------------------------------------------- #
    print_header("Forward pass with RPN proposals")
    with torch.no_grad():
        out = faster_rcnn(image)
    info = describe_model(faster_rcnn, args.image_size)
    print(f"  anchors per location     : {faster_rcnn.num_anchors} "
          f"(sizes {faster_rcnn.anchor_sizes} x ratios {faster_rcnn.aspect_ratios})")
    print(f"  total anchors            : {info['num_anchors']:,}")
    print(f"  proposals kept after NMS : {len(out['rois'][0])}")
    print(f"  class scores             : {tuple(out['class_logits'].shape)}")
    print(f"  total parameters         : {info['total_params_M']:.2f} M")
    print("\nNote: the model is untrained, so its outputs are random. "
          "See a4_task_random_test.py and a5_task_train_custom_dataset.py.")


if __name__ == "__main__":
    main()
