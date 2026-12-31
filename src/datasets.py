"""Datasets for object detection.

* VOCDataset       - your own images labelled with LabelImg / Roboflow / CVAT
                     (Pascal VOC .xml annotations). Used for the "label ~150
                     images and train your own model" task.
* PennFudanDataset - 170 street images with pedestrians (person boxes),
                     downloaded automatically. Used to measure the mAP of the
                     pre-trained models.

Each item is (image_tensor[3,H,W] in 0..1, target) where
    target = {"boxes": FloatTensor[N, 4] (x1, y1, x2, y2), "labels": Int64Tensor[N]}
which is exactly the format torchvision detection models expect.
"""

import random
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
PENNFUDAN_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


# --------------------------------------------------------------------------- #
# Transforms that also update the boxes
# --------------------------------------------------------------------------- #
class Compose:
    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        return TF.to_tensor(image), target


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            width = image.shape[-1]
            image = image.flip(-1)
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = width - target["boxes"][:, [2, 0]]
            target = {**target, "boxes": boxes}
        return image, target


class ColorJitter:
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2):
        self.brightness, self.contrast = brightness, contrast

    def __call__(self, image, target):
        image = TF.adjust_brightness(image, 1 + random.uniform(-self.brightness, self.brightness))
        image = TF.adjust_contrast(image, 1 + random.uniform(-self.contrast, self.contrast))
        return image, target


def get_transforms(train: bool) -> Compose:
    if train:
        return Compose([ToTensor(), RandomHorizontalFlip(0.5), ColorJitter()])
    return Compose([ToTensor()])


def collate_fn(batch):
    """Detection batches are lists (images have different sizes / box counts)."""
    return tuple(zip(*batch))


# --------------------------------------------------------------------------- #
# Pascal VOC (LabelImg / Roboflow / CVAT export)
# --------------------------------------------------------------------------- #
def parse_voc_xml(xml_path: Path) -> Tuple[str, List[List[float]], List[str]]:
    """Read one Pascal VOC annotation -> (image filename, boxes, class names)."""
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename", default="")
    boxes, names = [], []
    for obj in root.iter("object"):
        bnd = obj.find("bndbox")
        box = [float(bnd.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if box[2] > box[0] and box[3] > box[1]:  # skip degenerate boxes
            boxes.append(box)
            names.append(obj.findtext("name").strip())
    return filename, boxes, names


def _find_annotation_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """Find (image, xml) pairs.

    Supported layouts:
        root/images/*.jpg + root/annotations/*.xml      (recommended)
        root/*.jpg + root/*.xml                          (LabelImg default: xml next to image)
        root/JPEGImages/*.jpg + root/Annotations/*.xml   (classic VOC / CVAT export)
    """
    candidates = [("images", "annotations"), ("JPEGImages", "Annotations"), (".", ".")]
    for img_dir_name, ann_dir_name in candidates:
        img_dir, ann_dir = root / img_dir_name, root / ann_dir_name
        if not (img_dir.is_dir() and ann_dir.is_dir()):
            continue
        images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
        pairs = [(images[x.stem], x) for x in sorted(ann_dir.glob("*.xml")) if x.stem in images]
        if pairs:
            return pairs
    raise FileNotFoundError(
        f"No image + Pascal VOC .xml pairs found in '{root}'. "
        "See docs/LABELLING_GUIDE.md for the expected folder layout.")


def discover_voc_classes(root) -> List[str]:
    """All class names used in a VOC dataset (sorted, so the order is stable)."""
    names = set()
    for _, xml in _find_annotation_pairs(Path(root)):
        names.update(parse_voc_xml(xml)[2])
    return sorted(names)


class VOCDataset(Dataset):
    """Images + Pascal VOC annotations.

    Label ids: 0 = background, 1..K = `class_names` in order.
    """

    def __init__(self, root, class_names: Optional[List[str]] = None,
                 transforms: Optional[Callable] = None, files: Optional[List[str]] = None):
        self.root = Path(root)
        pairs = _find_annotation_pairs(self.root)
        if files is not None:  # restrict to a given split (list of image file names)
            wanted = set(files)
            pairs = [p for p in pairs if p[0].name in wanted]
        self.pairs = pairs
        self.class_names = class_names or discover_voc_classes(self.root)
        self.class_to_id = {name: i + 1 for i, name in enumerate(self.class_names)}
        self.transforms = transforms or get_transforms(train=False)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, xml_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        _, boxes, names = parse_voc_xml(xml_path)
        keep = [i for i, n in enumerate(names) if n in self.class_to_id]
        target = {
            "boxes": torch.tensor([boxes[i] for i in keep], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([self.class_to_id[names[i]] for i in keep], dtype=torch.int64),
            "image_id": idx,
            "file_name": img_path.name,
        }
        return self.transforms(image, target)

    @property
    def file_names(self) -> List[str]:
        return [p[0].name for p in self.pairs]


def train_test_split_files(file_names: List[str], test_ratio: float = 0.2,
                           seed: int = 42) -> Tuple[List[str], List[str]]:
    """Reproducible random split of image file names."""
    files = sorted(file_names)
    random.Random(seed).shuffle(files)
    n_test = max(1, int(round(len(files) * test_ratio)))
    return sorted(files[n_test:]), sorted(files[:n_test])


# --------------------------------------------------------------------------- #
# Penn-Fudan pedestrians (auto download, ~50 MB)
# --------------------------------------------------------------------------- #
def download_pennfudan(data_dir="data") -> Path:
    data_dir = Path(data_dir)
    root = data_dir / "PennFudanPed"
    if (root / "PNGImages").is_dir():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "PennFudanPed.zip"
    if not zip_path.exists():
        print(f"Downloading Penn-Fudan dataset (~50 MB) from {PENNFUDAN_URL} ...")
        urllib.request.urlretrieve(PENNFUDAN_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return root


class PennFudanDataset(Dataset):
    """170 images, class 1 = person (same id as 'person' in COCO)."""

    class_names = ["person"]
    _box_re = re.compile(r"\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)")

    def __init__(self, data_dir="data", transforms: Optional[Callable] = None,
                 max_images: int = 0):
        self.root = download_pennfudan(data_dir)
        self.images = sorted((self.root / "PNGImages").glob("*.png"))
        if max_images > 0:
            self.images = self.images[:max_images]
        self.transforms = transforms or get_transforms(train=False)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        ann_path = self.root / "Annotation" / f"{img_path.stem}.txt"
        boxes = [list(map(float, m.groups()))
                 for line in ann_path.read_text(encoding="latin-1").splitlines()
                 if line.startswith("Bounding box") and (m := self._box_re.search(line))]
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": idx,
            "file_name": img_path.name,
        }
        image = Image.open(img_path).convert("RGB")
        return self.transforms(image, target)
