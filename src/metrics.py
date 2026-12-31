"""Detection metrics: IoU, Precision/Recall, Average Precision (AP) and mAP.

Part 1 - Tutorial functions (Steps 8-11), translated 1:1 so you can follow
         the tutorial and reproduce its sample output.
Part 2 - A complete evaluator (`evaluate_detections`) used for real datasets:
         predictions are ranked by confidence, a precision-recall curve is
         built and AP is its area (Pascal VOC all-point interpolation).

Box format everywhere: (x1, y1, x2, y2) = (xmin, ymin, xmax, ymax).
(The Keras tutorial used TensorFlow's (ymin, xmin, ymax, xmax); the IoU value
 is the same, only the order of the numbers changes.)
"""

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

import numpy as np


# =========================================================================== #
# Part 1 - Tutorial functions
# =========================================================================== #
def calculate_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    """Step 8 - Intersection over Union of two boxes.

        IoU = area(box1 ∩ box2) / area(box1 ∪ box2)
    """
    xmin1, ymin1, xmax1, ymax1 = box1
    xmin2, ymin2, xmax2, ymax2 = box2
    inter_xmin, inter_ymin = max(xmin1, xmin2), max(ymin1, ymin2)
    inter_xmax, inter_ymax = min(xmax1, xmax2), min(ymax1, ymax2)

    inter_area = max(0, inter_xmax - inter_xmin) * max(0, inter_ymax - inter_ymin)
    area1 = (xmax1 - xmin1) * (ymax1 - ymin1)
    area2 = (xmax2 - xmin2) * (ymax2 - ymin2)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area != 0 else 0.0


def calculate_precision_recall(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels,
                               iou_threshold: float = 0.5):
    """Step 9 - Precision and recall for one image.

    A prediction is a True Positive (TP) when it matches a not-yet-matched
    ground-truth box of the same class with IoU >= threshold, otherwise it is
    a False Positive (FP). Unmatched ground truths are False Negatives (FN).

        precision = TP / (TP + FP)      recall = TP / (TP + FN)
    """
    tp, fp = 0, 0
    matched_gt = set()
    for i, pred_box in enumerate(pred_boxes):
        # NOTE: the original tutorial compares the *score* with the IoU threshold
        # here, i.e. predictions with confidence < 0.5 are skipped.
        if pred_scores[i] < iou_threshold:
            continue
        best_iou, best_gt_index = 0.0, -1
        for j, gt_box in enumerate(gt_boxes):
            if pred_labels[i] == gt_labels[j] and j not in matched_gt:
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou, best_gt_index = iou, j
        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_index)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def calculate_ap(precisions: Sequence[float], recalls: Sequence[float]) -> float:
    """Step 10a - Average Precision = area under the precision-recall curve.

    Precision is first made monotonically decreasing ("interpolated"), then the
    area is summed wherever recall changes.
    """
    precisions = [0.0] + list(precisions) + [0.0]
    recalls = [0.0] + list(recalls) + [1.0]
    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])
    indices = [i for i in range(1, len(recalls)) if recalls[i] != recalls[i - 1]]
    return float(sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in indices))


def calculate_map(predictions: List[Dict], ground_truths: List[Dict], num_classes: int,
                  iou_threshold: float = 0.5, only_present_classes: bool = False) -> float:
    """Step 10b - mean Average Precision across classes (class 0 = background).

    only_present_classes=False reproduces the tutorial exactly (averages over all
    `num_classes - 1` classes, so classes that never appear count as AP = 0).
    only_present_classes=True averages only over classes found in the ground truth,
    which is how mAP is normally reported.
    """
    average_precisions = []
    present = {lbl for gt in ground_truths for lbl in gt["labels"]}
    for class_id in range(1, num_classes):
        if only_present_classes and class_id not in present:
            continue
        all_precisions, all_recalls = [], []
        for pred, gt in zip(predictions, ground_truths):
            pred_boxes = [b for i, b in enumerate(pred["boxes"]) if pred["labels"][i] == class_id]
            pred_scores = [s for i, s in enumerate(pred["scores"]) if pred["labels"][i] == class_id]
            gt_boxes = [b for i, b in enumerate(gt["boxes"]) if gt["labels"][i] == class_id]
            precision, recall = calculate_precision_recall(
                pred_boxes, pred_scores, [class_id] * len(pred_boxes),
                gt_boxes, [class_id] * len(gt_boxes), iou_threshold)
            all_precisions.append(precision)
            all_recalls.append(recall)
        average_precisions.append(calculate_ap(all_precisions, all_recalls))
    return float(np.mean(average_precisions)) if average_precisions else 0.0


# =========================================================================== #
# Part 2 - Full evaluator for datasets
# =========================================================================== #
def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of boxes -> (len(boxes1), len(boxes2))."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-9)


def average_precision_from_curve(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP (Pascal VOC 2010+)."""
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(predictions: List[Dict], ground_truths: List[Dict],
                        class_ids: Iterable[int], iou_threshold: float = 0.5,
                        score_threshold: float = 0.5) -> Dict:
    """Dataset-level AP per class and mAP at one IoU threshold.

    Args:
        predictions:   one dict per image: {"boxes": (N,4), "scores": (N,), "labels": (N,)}
        ground_truths: one dict per image: {"boxes": (M,4), "labels": (M,)}
        class_ids:     the class ids to evaluate (normally all non-background classes)
        score_threshold: confidence used for the reported precision / recall values
                         (AP itself uses every detection, ranked by confidence)

    Returns:
        {"mAP": float, "per_class": {class_id: {"ap", "precision", "recall", "num_gt", "num_pred"}},
         "curves": {class_id: (recall_array, precision_array)}}
    """
    per_class, curves = {}, {}
    for cls in class_ids:
        # collect all detections of this class over the whole dataset
        dets, n_gt = [], 0
        gt_by_image = {}
        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            g = np.asarray(gt["boxes"], dtype=float).reshape(-1, 4)[np.asarray(gt["labels"]) == cls]
            gt_by_image[img_idx] = g
            n_gt += len(g)
            p_boxes = np.asarray(pred["boxes"], dtype=float).reshape(-1, 4)
            p_mask = np.asarray(pred["labels"]) == cls
            for box, score in zip(p_boxes[p_mask], np.asarray(pred["scores"])[p_mask]):
                dets.append((float(score), img_idx, box))

        dets.sort(key=lambda d: -d[0])  # highest confidence first
        matched = defaultdict(set)
        tp = np.zeros(len(dets))
        for k, (_, img_idx, box) in enumerate(dets):
            gts = gt_by_image[img_idx]
            if len(gts) == 0:
                continue
            ious = box_iou_matrix(box[None, :], gts)[0]
            best = int(ious.argmax())
            if ious[best] >= iou_threshold and best not in matched[img_idx]:
                tp[k] = 1
                matched[img_idx].add(best)
        fp = 1 - tp
        cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
        recall = cum_tp / max(n_gt, 1)
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

        if n_gt == 0:  # class not present in ground truth -> skip from mAP
            continue
        ap = average_precision_from_curve(recall, precision)
        n_conf = sum(d[0] >= score_threshold for d in dets)  # dets are sorted by score
        per_class[cls] = {
            "ap": ap,
            "precision": float(precision[n_conf - 1]) if n_conf else 0.0,
            "recall": float(recall[n_conf - 1]) if n_conf else 0.0,
            "num_gt": int(n_gt),
            "num_pred": len(dets),
        }
        curves[cls] = (recall, precision)

    m_ap = float(np.mean([v["ap"] for v in per_class.values()])) if per_class else 0.0
    return {"mAP": m_ap, "per_class": per_class, "curves": curves}


def evaluate_coco_style(predictions, ground_truths, class_ids) -> Dict[str, float]:
    """mAP@0.5, mAP@0.75 and COCO-style mAP@[0.5:0.95] (average over 10 IoU thresholds)."""
    class_ids = list(class_ids)
    thresholds = np.arange(0.5, 0.96, 0.05)
    maps = [evaluate_detections(predictions, ground_truths, class_ids, t)["mAP"] for t in thresholds]
    return {"mAP@0.5": maps[0], "mAP@0.75": maps[5], "mAP@[0.5:0.95]": float(np.mean(maps))}
