"""
Task A1: Change the Number of Layers
====================================

Builds the custom Faster R-CNN with different backbone depths and compares:
number of conv layers, feature-map size, number of anchors, parameters and
forward-pass time.

    shallow    : 3 blocks x 1 conv  (64-128-256)          stride 4
    tutorial   : 4 blocks x 1 conv  (64-128-256-512)      stride 8   <- original
    deeper     : 4 blocks x 2 convs (64-128-256-512)      stride 8
    vgg16-like : 5 blocks x 3 convs (64-128-256-512-512)  stride 16

Usage:
    python a3_task_change_layers.py
    python a3_task_change_layers.py --summary deeper        # full layer table for one config
    python a3_task_change_layers.py --channels 32 64 128 --convs 2   # your own config
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torchinfo import summary

from src.custom_faster_rcnn import CustomFasterRCNN, describe_model
from src.utils import print_header, set_seed
from src.visualization import plot_bar_comparison

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "change_layers"

CONFIGS = {
    "shallow": {"backbone_channels": (64, 128, 256), "convs_per_block": 1},
    "tutorial": {"backbone_channels": (64, 128, 256, 512), "convs_per_block": 1},
    "deeper": {"backbone_channels": (64, 128, 256, 512), "convs_per_block": 2},
    "vgg16-like": {"backbone_channels": (64, 128, 256, 512, 512), "convs_per_block": 3},
}


def parse_args():
    p = argparse.ArgumentParser(description="Compare backbone depths of the custom Faster R-CNN")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-classes", type=int, default=81)
    p.add_argument("--summary", choices=list(CONFIGS) + ["custom"], default=None,
                   help="Print the full torchinfo summary of one configuration")
    p.add_argument("--channels", type=int, nargs="+", default=None,
                   help="Add your own config: channels per block, e.g. 32 64 128 256")
    p.add_argument("--convs", type=int, default=1, help="Conv layers per block for --channels")
    return p.parse_args()


@torch.no_grad()
def time_forward(model, image, runs: int = 3) -> float:
    model(image)  # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        model(image)
    return (time.perf_counter() - start) / runs * 1000


def main():
    args = parse_args()
    set_seed(42)
    configs = dict(CONFIGS)
    if args.channels:
        configs["custom"] = {"backbone_channels": tuple(args.channels), "convs_per_block": args.convs}

    print_header("Task A1: Changing the number of layers")
    image = torch.rand(1, 3, args.image_size, args.image_size)
    rows = []
    for name, cfg in configs.items():
        model = CustomFasterRCNN(num_classes=args.num_classes, **cfg).eval()
        info = describe_model(model, args.image_size)
        info["forward_ms"] = time_forward(model, image)
        with torch.no_grad():
            n_props = len(model(image)["rois"][0])
        rows.append({"config": name, "blocks": len(cfg["backbone_channels"]),
                     "convs_per_block": cfg["convs_per_block"], **info, "proposals": n_props})
        print(f"  built '{name}': {info['backbone_conv_layers']} conv layers, "
              f"feature map {info['feature_map']}")
        if args.summary == name:
            print_header(f"Summary: {name}")
            summary(model, input_data=[image], depth=3, col_names=("output_size", "num_params"))

    df = pd.DataFrame(rows)
    df["backbone_params_M"] = df["backbone_params_M"].round(2)
    df["total_params_M"] = df["total_params_M"].round(2)
    df["forward_ms"] = df["forward_ms"].round(1)
    print_header("Comparison")
    print(df.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "layer_comparison.csv", index=False)
    plot_bar_comparison(list(df["config"]), {
        "Backbone conv layers": list(df["backbone_conv_layers"]),
        "Total parameters (M)": list(df["total_params_M"]),
        "Forward time (ms, CPU/GPU)": list(df["forward_ms"]),
    }, OUTPUT_DIR / "layer_comparison.png")

    print_header("Observations")
    print("* Every extra max-pool halves the feature map: fewer anchors (positions) but a\n"
          "  larger receptive field, so deeper backbones see bigger context per location.\n"
          "* Fewer pooling stages (shallow) keep a large feature map -> 4x more anchors to score.\n"
          "* Most parameters sit in the first FC layer of the heads (channels x 7 x 7 x 1024),\n"
          "  so the last backbone channel count matters more than the number of conv layers.\n"
          "* Adding conv layers per block increases capacity and compute; with little training\n"
          "  data a deeper network overfits more easily, which is why pre-trained backbones\n"
          "  (Part B) are normally used.")


if __name__ == "__main__":
    main()
