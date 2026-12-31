"""Part B - Pre-trained Faster R-CNN models (torchvision, trained on COCO)
and trainable detectors for your own dataset.

PyTorch equivalent of the TensorFlow-Hub model used in the tutorial
("faster_rcnn/resnet50_v1_640x640"):  torchvision.models.detection.fasterrcnn_resnet50_fpn
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from .custom_faster_rcnn import Backbone

# name -> (builder, COCO weights, description)
PRETRAINED_DETECTORS = {
    "resnet50_fpn": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                     "Faster R-CNN, ResNet-50 + FPN backbone (tutorial model)"),
    "resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                        "Faster R-CNN v2, improved ResNet-50 + FPN backbone"),
    "mobilenet_v3_fpn": (fasterrcnn_mobilenet_v3_large_fpn,
                         FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
                         "Faster R-CNN, MobileNet-V3-Large + FPN backbone (fast)"),
}

DISPLAY_NAMES = {
    "resnet50_fpn": "ResNet-50-FPN",
    "resnet50_fpn_v2": "ResNet-50-FPN-v2",
    "mobilenet_v3_fpn": "MobileNet-V3-FPN",
    "custom": "Custom CNN",
}


def coco_class_names() -> List[str]:
    """The 91 COCO category names used by torchvision (index 0 = background,
    some indices are 'N/A' because COCO skipped those ids).

    Unlike the TF-Hub tutorial, no '-1' shift is needed: label k -> names[k].
    """
    return FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]


def load_pretrained_detector(name: str = "resnet50_fpn", device=None,
                             box_score_thresh: float = 0.05) -> nn.Module:
    """Load a COCO pre-trained Faster R-CNN in eval mode."""
    if name not in PRETRAINED_DETECTORS:
        raise ValueError(f"Unknown detector '{name}'. Choose from {list(PRETRAINED_DETECTORS)}")
    builder, weights, _ = PRETRAINED_DETECTORS[name]
    model = builder(weights=weights, box_score_thresh=box_score_thresh)
    model.eval()
    return model.to(device) if device is not None else model


@torch.no_grad()
def detect_objects(model: nn.Module, image: torch.Tensor, threshold: float = 0.5
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a detector on one image tensor [3,H,W] (values 0..1).

    Returns boxes (N,4) in pixels (x1,y1,x2,y2), class ids (N,), scores (N,)
    for detections with score >= threshold.
    """
    device = next(model.parameters()).device
    output = model([image.to(device)])[0]
    keep = output["scores"] >= threshold
    return output["boxes"][keep].cpu(), output["labels"][keep].cpu(), output["scores"][keep].cpu()


# --------------------------------------------------------------------------- #
# Trainable models for your own dataset
# --------------------------------------------------------------------------- #
TRAINABLE_MODELS = ["mobilenet_v3_fpn", "resnet50_fpn", "custom"]


def build_trainable_detector(name: str, num_classes: int, min_size: int = 512,
                             max_size: int = 853, custom_channels=(64, 128, 256, 512),
                             custom_convs_per_block: int = 2) -> nn.Module:
    """Detector for `num_classes` (including background).

    * "mobilenet_v3_fpn" / "resnet50_fpn": COCO pre-trained Faster R-CNN, only the
      final box predictor is replaced -> transfer learning (recommended, works
      well with ~150 images).
    * "custom": Faster R-CNN with the hand-built CNN backbone from Part A, trained
      from scratch. torchvision supplies anchor matching and the RPN/detection
      losses. Needs many more epochs/images to reach good accuracy.
    """
    if name in ("mobilenet_v3_fpn", "resnet50_fpn"):
        builder, weights, _ = PRETRAINED_DETECTORS[name]
        model = builder(weights=weights, min_size=min_size, max_size=max_size)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if name == "custom":
        backbone = Backbone(custom_channels, custom_convs_per_block, batch_norm=True)
        anchor_generator = AnchorGenerator(sizes=((32, 64, 128, 256),),
                                           aspect_ratios=((0.5, 1.0, 2.0),))
        roi_pooler = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
        return FasterRCNN(backbone, num_classes=num_classes, min_size=min_size, max_size=max_size,
                          rpn_anchor_generator=anchor_generator, box_roi_pool=roi_pooler)

    raise ValueError(f"Unknown model '{name}'. Choose from {TRAINABLE_MODELS}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
