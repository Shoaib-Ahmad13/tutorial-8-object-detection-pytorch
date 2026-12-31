"""Convert a LabelMe-annotated folder (image + .json per image) into the formats the tutorials use.

    python tools/convert_labelme.py --src "path/to/image data set" --out data/blue_marker --max-side 640

Writes, for every image:
    images/<name>.jpg                  EXIF orientation applied (as LabelMe shows it), longest side resized to --max-side
    annotations/<name>.xml             Pascal VOC boxes (what Tutorials 8 and 9 read)
    masks/<name>_class.png             pixel = class id (0 background, 1.. classes)       (Tutorial 11)
    masks/<name>_instance.png          pixel = instance id (0 background, 1.. objects)    (Tutorial 11)
and classes.txt. LabelMe shape types: polygon and oriented_rectangle become filled polygons; rectangle becomes a
filled box (its mask is only as precise as the box).
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def shape_polygon(s):
    pts = [tuple(p) for p in s["points"]]
    if s["shape_type"] == "rectangle":
        (x1, y1), (x2, y2) = pts[:2]
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if s["shape_type"] in ("polygon", "oriented_rectangle"):
        return pts
    raise ValueError(f"unsupported LabelMe shape_type {s['shape_type']}")


def write_voc(path, filename, w, h, objects):
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = "images"
    ET.SubElement(ann, "filename").text = filename
    sz = ET.SubElement(ann, "size")
    for t, v in (("width", w), ("height", h), ("depth", 3)):
        ET.SubElement(sz, t).text = str(v)
    for name, (x1, y1, x2, y2) in objects:
        o = ET.SubElement(ann, "object")
        ET.SubElement(o, "name").text = name
        ET.SubElement(o, "pose").text = "Unspecified"
        ET.SubElement(o, "truncated").text = "0"
        ET.SubElement(o, "difficult").text = "0"
        bb = ET.SubElement(o, "bndbox")
        for t, v in (("xmin", x1), ("ymin", y1), ("xmax", x2), ("ymax", y2)):
            ET.SubElement(bb, t).text = str(int(round(v)))
    ET.indent(ann)
    ET.ElementTree(ann).write(path, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", default="data/blue_marker")
    p.add_argument("--max-side", type=int, default=640)
    a = p.parse_args()
    src, out = Path(a.src), Path(a.out)
    for d in ("images", "annotations", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    jsons = sorted(src.glob("*.json"))
    classes = sorted({s["label"] for j in jsons for s in json.loads(j.read_text())["shapes"]})
    (out / "classes.txt").write_text("\n".join(classes) + "\n")
    stats = {"images": 0, "objects": 0, "shape_types": {}}
    for j in jsons:
        d = json.loads(j.read_text())
        img = ImageOps.exif_transpose(Image.open(src / d["imagePath"])).convert("RGB")
        assert img.size == (d["imageWidth"], d["imageHeight"]), j.name
        s = a.max_side / max(img.size)
        W, H = round(img.width * s), round(img.height * s)
        img = img.resize((W, H), Image.LANCZOS)
        cls_mask, inst_mask = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0)
        dc, di = ImageDraw.Draw(cls_mask), ImageDraw.Draw(inst_mask)
        objects = []
        for k, shp in enumerate(d["shapes"], start=1):
            poly = [(x * s, y * s) for x, y in shape_polygon(shp)]
            cid = classes.index(shp["label"]) + 1
            dc.polygon(poly, fill=cid); di.polygon(poly, fill=k)
            xs, ys = [x for x, _ in poly], [y for _, y in poly]
            objects.append((shp["label"], (max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys)))))
            stats["shape_types"][shp["shape_type"]] = stats["shape_types"].get(shp["shape_type"], 0) + 1
        stem = Path(d["imagePath"]).stem
        img.save(out / "images" / f"{stem}.jpg", quality=92)
        cls_mask.save(out / "masks" / f"{stem}_class.png"); inst_mask.save(out / "masks" / f"{stem}_instance.png")
        write_voc(out / "annotations" / f"{stem}.xml", f"{stem}.jpg", W, H, objects)
        stats["images"] += 1; stats["objects"] += len(objects)
    print(f"classes: {classes}"); print(stats)


if __name__ == "__main__":
    main()
