"""Drawing detections and plotting results."""

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # save figures to files (works without a display)
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2a6fdb", "#e8553e", "#1fa774", "#f0a30a", "#8e5bd6",
           "#e04f9c", "#14a3b8", "#7a8b3a", "#c2410c", "#4b5563"]


def _to_numpy_image(image):
    """Accept a PIL image, HxWx3 array or a 3xHxW tensor (0..1)."""
    if hasattr(image, "permute"):
        image = image.permute(1, 2, 0).cpu().numpy()
    return np.asarray(image)


def draw_detections(ax, image, boxes, labels, scores=None, class_names: Optional[Sequence[str]] = None,
                    title: str = "", gt_boxes=None, show_labels: bool = True) -> None:
    """Draw boxes (x1,y1,x2,y2) with 'class: score' labels on a matplotlib axis.

    Ground-truth boxes (optional) are drawn as dashed white rectangles.
    """
    ax.imshow(_to_numpy_image(image))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    if gt_boxes is not None:
        for box in np.asarray(gt_boxes).reshape(-1, 4):
            x1, y1, x2, y2 = box
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           edgecolor="white", linewidth=1.5, linestyle="--"))
    for i, box in enumerate(np.asarray(boxes).reshape(-1, 4)):
        label = int(labels[i])
        color = PALETTE[label % len(PALETTE)]
        x1, y1, x2, y2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor=color, linewidth=2))
        if not show_labels:
            continue
        name = class_names[label] if class_names is not None else str(label)
        text = f"{name}: {float(scores[i]):.2f}" if scores is not None else name
        text_y = y1 - 3 if y1 > 15 else y1 + 12  # keep labels inside the image
        ax.text(x1, text_y, text, fontsize=8, color="white",
                bbox=dict(facecolor=color, edgecolor="none", pad=1.5, alpha=0.9))


def save_figure(fig, save_path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {save_path}")


def plot_single_detection(image, boxes, labels, scores, class_names, save_path, title=""):
    fig, ax = plt.subplots(figsize=(10, 8))
    draw_detections(ax, image, boxes, labels, scores, class_names, title)
    save_figure(fig, save_path)


def plot_detection_grid(items, class_names, save_path, cols: int = 3):
    """items: list of dicts with image, boxes, labels, scores, title, gt_boxes(optional)."""
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, it in zip(axes, items):
        draw_detections(ax, it["image"], it["boxes"], it["labels"], it.get("scores"),
                        class_names, it.get("title", ""), it.get("gt_boxes"))
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_pr_curves(curves: Dict[int, tuple], class_names, save_path, title="Precision-Recall"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (cls, (recall, precision)) in enumerate(curves.items()):
        ax.plot(recall, precision, color=PALETTE[i % len(PALETTE)], linewidth=2,
                label=class_names[cls] if class_names else str(cls))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, save_path)


def plot_bar_comparison(names, metrics: Dict[str, Sequence[float]], save_path):
    """One bar chart per metric, e.g. {"mAP@0.5": [...], "Inference (ms)": [...]}."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    for ax, (title, values) in zip(axes, metrics.items()):
        ax.bar(names, values, color=PALETTE[0])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_loss_history(history: Dict[str, list], save_path):
    """Total loss + the four Faster R-CNN loss components per epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = history["epoch"]
    ax1.plot(epochs, history["loss"], "o-", label="total loss")
    ax1.set_title("Training loss")
    ax1.set_xlabel("Epoch")
    for key, label in [("loss_objectness", "RPN cls"), ("loss_rpn_box_reg", "RPN box"),
                       ("loss_classifier", "Det cls"), ("loss_box_reg", "Det box")]:
        if key in history:
            ax2.plot(epochs, history[key], "o-", label=label)
    ax2.set_title("Loss components")
    ax2.set_xlabel("Epoch")
    if "val_map50" in history:
        ax3 = ax1.twinx()
        ax3.plot(epochs, history["val_map50"], "s--", color=PALETTE[1], label="val mAP@0.5")
        ax3.set_ylabel("mAP@0.5")
        ax3.set_ylim(0, 1)
        ax3.legend(loc="center right")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, save_path)
