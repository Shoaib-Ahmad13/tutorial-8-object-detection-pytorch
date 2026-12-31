"""Bounding-box helpers used by Faster R-CNN.

Conventions (PyTorch / torchvision):
    * corner format  : (x1, y1, x2, y2)   = (xmin, ymin, xmax, ymax)
    * centre format  : (cx, cy, w, h)

The encode/decode formulas are the ones from the "Maths for Faster R-CNN" notes:

    dx = (x_gt - x_a) / w_a          x_pred = x_a + dx * w_a
    dy = (y_gt - y_a) / h_a          y_pred = y_a + dy * h_a
    dw = log(w_gt / w_a)             w_pred = w_a * exp(dw)
    dh = log(h_gt / h_a)             h_pred = h_a * exp(dh)
"""

import math

import torch

# Prevent exp() overflow when decoding very large width/height deltas
BBOX_XFORM_CLIP = math.log(1000.0 / 16)


def corners_to_center(boxes: torch.Tensor) -> torch.Tensor:
    """(x1, y1, x2, y2) -> (cx, cy, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    w, h = x2 - x1, y2 - y1
    return torch.stack([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dim=-1)


def center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def encode_boxes(gt_boxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Regression targets (dx, dy, dw, dh) that move `anchors` onto `gt_boxes` (both corner format)."""
    gx, gy, gw, gh = corners_to_center(gt_boxes).unbind(-1)
    ax, ay, aw, ah = corners_to_center(anchors).unbind(-1)
    return torch.stack([(gx - ax) / aw, (gy - ay) / ah,
                        torch.log(gw / aw), torch.log(gh / ah)], dim=-1)


def decode_boxes(deltas: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Apply predicted (dx, dy, dw, dh) to anchors -> refined boxes in corner format."""
    ax, ay, aw, ah = corners_to_center(anchors).unbind(-1)
    dx, dy, dw, dh = deltas.unbind(-1)
    dw = dw.clamp(max=BBOX_XFORM_CLIP)
    dh = dh.clamp(max=BBOX_XFORM_CLIP)
    pred = torch.stack([ax + dx * aw, ay + dy * ah, aw * torch.exp(dw), ah * torch.exp(dh)], dim=-1)
    return center_to_corners(pred)


def clip_boxes(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Keep boxes inside the image."""
    boxes = boxes.clone()
    boxes[..., 0::2] = boxes[..., 0::2].clamp(0, width)
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0, height)
    return boxes
