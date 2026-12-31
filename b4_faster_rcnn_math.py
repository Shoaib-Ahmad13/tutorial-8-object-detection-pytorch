"""
Maths for Faster R-CNN - worked example in code
===============================================

Reproduces the numbers from the "Maths for Faster R-CNN" notes:

  Forward pass
    1. Input image -> feature map, number of anchors
    2. RPN objectness score (sigmoid) and box-regression targets (dx, dy, dw, dh)
    3. Region proposal (apply the deltas to the anchor)
    4. ROI pooling to a fixed 7x7 grid
    5. Detection head: class probabilities (softmax) + second box refinement
  Backward pass
    RPN loss (BCE + Smooth L1), detection loss (CE + Smooth L1), total loss,
    and one gradient-descent weight update (W_new = W_old - lr * dL/dW).

Boxes in this example are (x, y, w, h) with (x, y) = box centre.

Usage:
    python b4_faster_rcnn_math.py
"""

import math

import torch
import torch.nn.functional as F
from torchvision.ops import roi_pool

from src.box_ops import center_to_corners, corners_to_center, decode_boxes, encode_boxes
from src.utils import print_header

torch.set_printoptions(precision=4, sci_mode=False)


def fmt(t):
    return "(" + ", ".join(f"{v:.3f}" for v in torch.as_tensor(t).flatten().tolist()) + ")"


def main():
    # ------------------------------------------------------------------ #
    print_header("Step 1: Input image -> feature map -> anchors")
    image_size, feat_size, anchors_per_loc = 256, 64, 3
    print(f"Input image {image_size}x{image_size} -> CNN -> feature map {feat_size}x{feat_size}")
    print("Anchors per location: 128x128 (square), 256x128 (horizontal), 128x256 (vertical)")
    print(f"Total anchors = {feat_size} x {feat_size} x {anchors_per_loc} = "
          f"{feat_size * feat_size * anchors_per_loc:,}")

    # ------------------------------------------------------------------ #
    print_header("Step 2: RPN - objectness score and box-regression targets")
    logits = torch.tensor([2.197, -0.847, 0.0])  # chosen so that sigmoid gives 0.9, 0.3, 0.5
    p_object = torch.sigmoid(logits)
    print("p_object = sigmoid(W_cls . f_anchor + b_cls) = 1 / (1 + e^-x)")
    for i, (x, p) in enumerate(zip(logits, p_object), 1):
        print(f"  Anchor {i}: x = {x:+.3f} -> p_object = {p:.2f}")

    gt = torch.tensor([100.0, 100.0, 100.0, 100.0])      # (x, y, w, h)
    anchor = torch.tensor([80.0, 80.0, 120.0, 120.0])
    deltas = encode_boxes(center_to_corners(gt), center_to_corners(anchor))
    print(f"\nGround truth (x, y, w, h) = {fmt(gt)}")
    print(f"Anchor       (x, y, w, h) = {fmt(anchor)}")
    print("dx = (x_gt - x_a) / w_a,  dy = (y_gt - y_a) / h_a")
    print("dw = log(w_gt / w_a),     dh = log(h_gt / h_a)")
    print(f"(dx, dy, dw, dh) = {fmt(deltas)}   (notes: 0.167, 0.167, -0.182, -0.182)")

    # ------------------------------------------------------------------ #
    print_header("Step 3: Region proposal - apply the deltas to the anchor")
    rounded = torch.tensor([0.167, 0.167, -0.182, -0.182])  # rounded values used in the notes
    proposal = corners_to_center(decode_boxes(rounded, center_to_corners(anchor)))
    print("x = x_a + dx*w_a,  y = y_a + dy*h_a,  w = w_a*exp(dw),  h = h_a*exp(dh)")
    print(f"Proposal (x, y, w, h) = {fmt(proposal)}   (notes: 100.04, 100.04, 99.96, 99.96)")
    print("(w, h differ slightly: the notes round exp(-0.182) to 0.833; it is 0.8336 -> 100.03)")
    exact = corners_to_center(decode_boxes(deltas, center_to_corners(anchor)))
    print(f"With unrounded deltas  = {fmt(exact)}  -> exactly the ground-truth box")

    # ------------------------------------------------------------------ #
    print_header("Step 4: ROI pooling -> fixed 7x7 feature")
    feature_map = torch.rand(1, 512, feat_size, feat_size)  # stride 4 (256 / 64)
    roi = center_to_corners(proposal).unsqueeze(0)
    pooled = roi_pool(feature_map, [roi], output_size=(7, 7), spatial_scale=feat_size / image_size)
    print(f"Proposal (x1, y1, x2, y2) = {fmt(roi)} in image pixels")
    print(f"Feature map {tuple(feature_map.shape)} -> pooled ROI {tuple(pooled.shape)}")
    print("Every proposal, whatever its size, becomes 512 x 7 x 7 for the FC layers.")

    # ------------------------------------------------------------------ #
    print_header("Step 5: Detection network - class + second box refinement")
    class_logits = torch.tensor([math.log(0.9), math.log(0.1)])
    probs = F.softmax(class_logits, dim=0)
    print(f"softmax -> Car = {probs[0]:.2f}, Person = {probs[1]:.2f}")
    d2 = torch.tensor([0.05, 0.05, -0.1, -0.1])
    proposal = torch.tensor([100.04, 100.04, 99.96, 99.96])  # proposal exactly as in the notes
    notes_box = torch.tensor([proposal[0] + d2[0], proposal[1] + d2[1],
                              proposal[2] * math.exp(d2[2]), proposal[3] * math.exp(d2[3])])
    formula_box = corners_to_center(decode_boxes(d2, center_to_corners(proposal)))
    print(f"Proposal (x, y, w, h)   = {fmt(proposal)}")
    print(f"Deltas (dx, dy, dw, dh) = {fmt(d2)}")
    print(f"As written in the notes (x + dx)       : {fmt(notes_box)}")
    print(f"Same formula as the RPN (x + dx * w)   : {fmt(formula_box)}")
    print("(The notes add dx directly; the standard parameterisation multiplies by w.\n"
          " The notes' 90.38 is a rounding slip: 99.96 * exp(-0.1) = 90.45.)")

    # ------------------------------------------------------------------ #
    print_header("Backward pass: losses")
    # RPN classification: BCE over the 3 anchors (labels: anchor 1 object, others background)
    y_rpn = torch.tensor([1.0, 0.0, 0.0])
    l_rpn_cls = F.binary_cross_entropy(p_object, y_rpn, reduction="sum")
    print("L_cls^RPN = -sum[ y log(p) + (1-y) log(1-p) ]")
    print(f"  y = {y_rpn.tolist()}, p = {[round(v, 2) for v in p_object.tolist()]}"
          f"  ->  L_cls^RPN = {l_rpn_cls:.4f}")

    # RPN box regression: Smooth L1 between predicted and target deltas
    pred_deltas = torch.tensor([0.15, 0.20, -0.10, -0.25])
    l_rpn_box = F.smooth_l1_loss(pred_deltas, deltas, reduction="sum", beta=1.0)
    print("\nsmooth_L1(x) = 0.5 x^2 if |x| < 1 else |x| - 0.5")
    print(f"  predicted {fmt(pred_deltas)} vs target {fmt(deltas)}  ->  L_box^RPN = {l_rpn_box:.5f}")

    # Detection classification: cross-entropy (true class = car)
    l_det_cls = F.cross_entropy(class_logits.unsqueeze(0), torch.tensor([0]))
    print(f"\nL_cls^det = -log(p_true) = -log({probs[0]:.2f}) = {l_det_cls:.4f}")

    # Detection box regression
    target_d2 = torch.tensor([0.0, 0.0, 0.0, 0.0])
    l_det_box = F.smooth_l1_loss(d2, target_d2, reduction="sum")
    print(f"L_box^det = smooth_L1({fmt(d2)} - {fmt(target_d2)}) = {l_det_box:.4f}")

    l_rpn = l_rpn_cls + l_rpn_box
    l_det = l_det_cls + l_det_box
    print(f"\nL_RPN   = {l_rpn_cls:.4f} + {l_rpn_box:.5f} = {l_rpn:.4f}")
    print(f"L_det   = {l_det_cls:.4f} + {l_det_box:.4f} = {l_det:.4f}")
    print(f"L_total = L_RPN + L_det = {l_rpn + l_det:.4f}")

    # ------------------------------------------------------------------ #
    print_header("Weight update: W_new = W_old - lr * dL/dW")
    w = torch.tensor([0.5, -0.3], requires_grad=True)   # tiny objectness classifier
    f_anchor = torch.tensor([1.2, 0.8])
    b = torch.tensor(0.1)
    lr = 0.1
    p = torch.sigmoid(w @ f_anchor + b)
    loss = F.binary_cross_entropy(p, torch.tensor(1.0))
    loss.backward()
    w_new = w.detach() - lr * w.grad
    print(f"p_object = sigmoid(W . f + b) = {p.item():.4f}, loss = {loss.item():.4f}")
    print(f"dL/dW    = {fmt(w.grad)}   (= (p - y) * f)")
    print(f"W_old    = {fmt(w.detach())}")
    print(f"W_new    = {fmt(w_new)}  (lr = {lr})")
    p_new = torch.sigmoid(w_new @ f_anchor + b)
    print(f"New p_object = {p_new.item():.4f}  -> moved towards the label 1, loss decreased to "
          f"{F.binary_cross_entropy(p_new, torch.tensor(1.0)).item():.4f}")


if __name__ == "__main__":
    main()
