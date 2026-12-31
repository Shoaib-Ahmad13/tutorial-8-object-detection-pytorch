"""Training and inference loops for torchvision-style detectors."""

import math
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

# torchvision loss names -> names used in the "Maths for Faster R-CNN" notes
LOSS_NAMES = {
    "loss_objectness": "RPN cls (BCE)",
    "loss_rpn_box_reg": "RPN box (Smooth L1)",
    "loss_classifier": "Det cls (CE)",
    "loss_box_reg": "Det box (Smooth L1)",
}


def _to_device(images, targets, device):
    images = [img.to(device) for img in images]
    targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()}
               for t in targets]
    return images, targets


def train_one_epoch(model, optimizer, loader, device, epoch: int,
                    warmup: bool = True) -> Dict[str, float]:
    """One epoch. Total loss = L_RPN(cls + box) + L_det(cls + box)."""
    model.train()
    lr_scheduler = None
    if warmup and epoch == 1:  # linear warm-up during the first epoch stabilises training
        warmup_iters = min(100, len(loader) - 1)
        if warmup_iters > 0:
            lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_iters)

    sums, n = {k: 0.0 for k in list(LOSS_NAMES) + ["loss"]}, 0
    progress = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for images, targets in progress:
        images, targets = _to_device(images, targets, device)
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Loss is {loss.item()}, stopping. Try a lower --lr.")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()

        for k, v in loss_dict.items():
            sums[k] += v.item()
        sums["loss"] += loss.item()
        n += 1
        progress.set_postfix(loss=f"{loss.item():.3f}")
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def predict_dataset(model, loader, device) -> Tuple[List[Dict], List[Dict]]:
    """Run the model over a loader -> (predictions, ground_truths) as numpy dicts."""
    model.eval()
    predictions, ground_truths = [], []
    for images, targets in tqdm(loader, desc="Predicting", leave=False):
        outputs = model([img.to(device) for img in images])
        for out, tgt in zip(outputs, targets):
            predictions.append({k: out[k].cpu().numpy() for k in ("boxes", "scores", "labels")})
            ground_truths.append({"boxes": tgt["boxes"].numpy(), "labels": tgt["labels"].numpy(),
                                  "file_name": tgt.get("file_name", "")})
    return predictions, ground_truths
