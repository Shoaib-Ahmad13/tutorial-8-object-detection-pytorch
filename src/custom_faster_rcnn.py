"""Part A - A Faster R-CNN built from scratch in PyTorch (Tutorial 8, Steps 2-6).

Architecture
------------
    image (3 x 224 x 224)
        |
    [Step 2] Backbone CNN  ---------------------------> feature map (512 x 28 x 28)
        |                                                    |
    [Step 3] Region Proposal Network (RPN)                   |
        - 3x3 conv                                           |
        - objectness score per anchor (sigmoid)              |
        - box regression (dx, dy, dw, dh) per anchor         |
        -> decode anchors, NMS -> proposals (ROIs) ----------+
                                                             |
    [Step 4] ROI Pooling  (fixed 7 x 7 feature per ROI) <----+
        |
    [Step 5] Heads: Flatten -> FC(1024) -> class scores (softmax)
                                        -> box regression (4 per class)

The number of backbone blocks / conv layers is configurable, which is used by
the "change the number of layers" task.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align, roi_pool

from .box_ops import clip_boxes, decode_boxes


# --------------------------------------------------------------------------- #
# Step 2 - Backbone (feature extractor)
# --------------------------------------------------------------------------- #
class Backbone(nn.Module):
    """Simple VGG-style CNN.

    Default = tutorial backbone:
        Conv(64)  -> MaxPool
        Conv(128) -> MaxPool
        Conv(256) -> MaxPool
        Conv(512)
    i.e. 4 conv layers, stride 8  (224x224 image -> 28x28 feature map).

    Args:
        channels: output channels of each block (one block per entry).
        convs_per_block: number of 3x3 conv layers inside every block.
    """

    def __init__(self, channels: Sequence[int] = (64, 128, 256, 512), convs_per_block: int = 1,
                 batch_norm: bool = False):
        super().__init__()
        layers, in_ch = [], 3
        for block_idx, out_ch in enumerate(channels):
            for _ in range(convs_per_block):
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))  # 'same' padding
                if batch_norm:
                    layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU(inplace=True))
                in_ch = out_ch
            if block_idx < len(channels) - 1:  # no pooling after the last block
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.body = nn.Sequential(*layers)
        self.out_channels = in_ch
        self.stride = 2 ** (len(channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #
def generate_anchors(feat_h: int, feat_w: int, stride: int, sizes: Sequence[int],
                     ratios: Sequence[float], device=None) -> torch.Tensor:
    """Anchor boxes for every feature-map location.

    Returns:
        Tensor (feat_h * feat_w * A, 4) in corner format, A = len(sizes) * len(ratios).
        Ordering matches the RPN outputs: location-major, anchor-minor.
    """
    base = []
    for size in sizes:
        for ratio in ratios:          # ratio = h / w, area kept at size^2
            w = size / ratio ** 0.5
            h = size * ratio ** 0.5
            base.append([-w / 2, -h / 2, w / 2, h / 2])
    base = torch.tensor(base, dtype=torch.float32, device=device)            # (A, 4)

    shift_x = (torch.arange(feat_w, device=device) + 0.5) * stride             # anchor centres
    shift_y = (torch.arange(feat_h, device=device) + 0.5) * stride
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 1, 4)           # (H*W, 1, 4)
    return (shifts + base.unsqueeze(0)).reshape(-1, 4)                         # (H*W*A, 4)


# --------------------------------------------------------------------------- #
# Step 3 - Region Proposal Network
# --------------------------------------------------------------------------- #
class RPNHead(nn.Module):
    """3x3 conv followed by two sibling 1x1 convs (objectness + box deltas)."""

    def __init__(self, in_channels: int, num_anchors: int, mid_channels: int = 512):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.objectness = nn.Conv2d(mid_channels, num_anchors, kernel_size=1)      # 1 score / anchor
        self.bbox_deltas = nn.Conv2d(mid_channels, num_anchors * 4, kernel_size=1)  # 4 values / anchor

    def forward(self, feature_map: torch.Tensor):
        x = F.relu(self.conv(feature_map))
        return self.objectness(x), self.bbox_deltas(x)  # logits; sigmoid gives p_object


# --------------------------------------------------------------------------- #
# Step 4 - ROI Pooling
# --------------------------------------------------------------------------- #
class ROIPooling(nn.Module):
    """Extract a fixed-size (e.g. 7x7) feature map for every ROI.

    mode="pool"  -> classic ROI Pooling (Fast/Faster R-CNN paper)
    mode="align" -> ROI Align (bilinear, like tf.image.crop_and_resize in the Keras tutorial)
    """

    def __init__(self, output_size=(7, 7), spatial_scale: float = 1 / 8, mode: str = "pool"):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.mode = mode

    def forward(self, feature_map: torch.Tensor, rois: List[torch.Tensor]) -> torch.Tensor:
        if self.mode == "align":
            return roi_align(feature_map, rois, self.output_size, self.spatial_scale,
                             sampling_ratio=2, aligned=True)
        return roi_pool(feature_map, rois, self.output_size, self.spatial_scale)


# --------------------------------------------------------------------------- #
# Step 5 - Classification and regression heads
# --------------------------------------------------------------------------- #
class DetectionHeads(nn.Module):
    """Flatten -> FC(1024) -> [class scores, box regression (4 per class)]."""

    def __init__(self, in_features: int, num_classes: int, hidden: int = 1024):
        super().__init__()
        self.fc = nn.Linear(in_features, hidden)
        self.classifier = nn.Linear(hidden, num_classes)
        self.bbox_regressor = nn.Linear(hidden, num_classes * 4)

    def forward(self, pooled_rois: torch.Tensor):
        x = F.relu(self.fc(torch.flatten(pooled_rois, start_dim=1)))
        return self.classifier(x), self.bbox_regressor(x)  # softmax applied at inference


# --------------------------------------------------------------------------- #
# Step 6 - Complete Faster R-CNN
# --------------------------------------------------------------------------- #
class CustomFasterRCNN(nn.Module):
    """Faster R-CNN assembled from the components above.

    forward(images, rois=None):
        * rois given  -> uses them (like the Keras model with an `rois` input)
        * rois None   -> uses the RPN's own proposals
    """

    def __init__(self, num_classes: int = 81, backbone_channels: Sequence[int] = (64, 128, 256, 512),
                 convs_per_block: int = 1, anchor_sizes: Sequence[int] = (64, 128, 256),
                 aspect_ratios: Sequence[float] = (0.5, 1.0, 2.0), pool_size=(7, 7),
                 roi_mode: str = "pool", pre_nms_top_n: int = 1000, post_nms_top_n: int = 100,
                 rpn_nms_thresh: float = 0.7):
        super().__init__()
        self.num_classes = num_classes
        self.anchor_sizes, self.aspect_ratios = tuple(anchor_sizes), tuple(aspect_ratios)
        self.num_anchors = len(anchor_sizes) * len(aspect_ratios)
        self.pre_nms_top_n, self.post_nms_top_n = pre_nms_top_n, post_nms_top_n
        self.rpn_nms_thresh = rpn_nms_thresh

        self.backbone = Backbone(backbone_channels, convs_per_block)
        self.rpn = RPNHead(self.backbone.out_channels, self.num_anchors)
        self.roi_pooling = ROIPooling(pool_size, 1.0 / self.backbone.stride, roi_mode)
        pooled_features = self.backbone.out_channels * pool_size[0] * pool_size[1]
        self.heads = DetectionHeads(pooled_features, num_classes)

    # ------------------------------------------------------------------ #
    def generate_proposals(self, objectness, bbox_deltas, image_size) -> List[torch.Tensor]:
        """Decode anchors with RPN deltas, keep the best boxes after NMS."""
        n, a, fh, fw = objectness.shape
        anchors = generate_anchors(fh, fw, self.backbone.stride, self.anchor_sizes,
                                   self.aspect_ratios, objectness.device)
        # (N, A, H, W) -> (N, H*W*A) ; (N, A*4, H, W) -> (N, H*W*A, 4)
        scores = objectness.permute(0, 2, 3, 1).reshape(n, -1).sigmoid()
        deltas = bbox_deltas.view(n, a, 4, fh, fw).permute(0, 3, 4, 1, 2).reshape(n, -1, 4)

        proposals = []
        for i in range(n):
            boxes = clip_boxes(decode_boxes(deltas[i], anchors), *image_size)
            top = scores[i].topk(min(self.pre_nms_top_n, scores.shape[1])).indices
            boxes_i, scores_i = boxes[top], scores[i][top]
            keep = nms(boxes_i, scores_i, self.rpn_nms_thresh)[: self.post_nms_top_n]
            proposals.append(boxes_i[keep])
        return proposals

    def forward(self, images: torch.Tensor, rois: Optional[List[torch.Tensor]] = None) -> Dict:
        feature_map = self.backbone(images)                                     # Step 2
        rpn_objectness, rpn_bbox = self.rpn(feature_map)                         # Step 3
        if rois is None:
            with torch.no_grad():
                rois = self.generate_proposals(rpn_objectness, rpn_bbox, images.shape[-2:])
        pooled = self.roi_pooling(feature_map, rois)                             # Step 4
        class_logits, box_regression = self.heads(pooled)                        # Step 5
        return {
            "feature_map": feature_map,
            "rpn_objectness": rpn_objectness,
            "rpn_bbox_deltas": rpn_bbox,
            "rois": rois,
            "pooled_rois": pooled,
            "class_logits": class_logits,
            "box_regression": box_regression,
        }

    @torch.no_grad()
    def detect(self, images: torch.Tensor, score_threshold: float = 0.05,
               nms_threshold: float = 0.5) -> List[Dict[str, torch.Tensor]]:
        """Full inference: proposals -> class probabilities -> refined boxes -> NMS."""
        self.eval()
        out = self.forward(images)
        probs = F.softmax(out["class_logits"], dim=1)
        deltas = out["box_regression"].view(-1, self.num_classes, 4)
        results, start = [], 0
        for rois in out["rois"]:
            end = start + len(rois)
            p, d = probs[start:end], deltas[start:end]
            scores, labels = p[:, 1:].max(dim=1)   # best non-background class
            labels = labels + 1
            boxes = decode_boxes(d[torch.arange(len(labels)), labels], rois)
            boxes = clip_boxes(boxes, *images.shape[-2:])
            keep = scores >= score_threshold
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            keep = nms(boxes, scores, nms_threshold)
            results.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
            start = end
        return results


def describe_model(model: CustomFasterRCNN, image_size: int = 224) -> Dict[str, float]:
    """Key facts about a model configuration (used when comparing layer counts)."""
    conv_layers = sum(isinstance(m, nn.Conv2d) for m in model.backbone.modules())
    feat = image_size // model.backbone.stride
    return {
        "backbone_conv_layers": conv_layers,
        "backbone_stride": model.backbone.stride,
        "feature_map": f"{model.backbone.out_channels}x{feat}x{feat}",
        "num_anchors": feat * feat * model.num_anchors,
        "backbone_params_M": sum(p.numel() for p in model.backbone.parameters()) / 1e6,
        "total_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
    }
