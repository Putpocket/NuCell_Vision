"""Convert the original MoNuSeg test ZIP into BBBC038-style RGB and per-nucleus masks.

Rasterization uses skimage.draw.polygon(y, x), on the original pixel grid.
Do not merge instances into a label image: overlapping polygons remain separate.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from skimage.draw import polygon

EXPECTED_SHA = "13e522387ae8b1bcc0530e13ff9c7b4d91ec74959ef6f6e57747368d7ee6f88a"


def convert(source: Path, output: Path):
    sha = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
    if sha != EXPECTED_SHA:
        raise ValueError(f"Unexpected ZIP SHA256: {sha}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".monuseg-", dir=output.parent))
    records = []
    try:
        with ZipFile(source) as z:
            files = {}
            for name in z.namelist():
                p = PurePosixPath(name)
                if p.suffix.lower() not in {".tif", ".tiff", ".xml"}:
                    continue
                key = (p.stem, "xml" if p.suffix.lower() == ".xml" else "image")
                if key in files:
                    raise ValueError(f"Duplicate archive entry: {key}")
                files[key] = name
            images = sorted(k[0] for k in files if k[1] == "image")
            xmls = sorted(k[0] for k in files if k[1] == "xml")
            if images != xmls or len(images) != 14:
                raise ValueError("Expected exactly 14 matched TIFF/XML pairs")
            for image_id in images:
                if not image_id.startswith("TCGA-"):
                    raise ValueError(f"Unexpected image ID: {image_id}")
                folder = temp / image_id
                (folder / "images").mkdir(parents=True)
                (folder / "masks").mkdir()
                with Image.open(io.BytesIO(z.read(files[(image_id, "image")]))) as im:
                    rgb = im.convert("RGB")
                w, h = rgb.size
                if (w, h) != (1000, 1000):
                    raise ValueError(f"{image_id}: unexpected size {(w, h)}")
                rgb.save(folder / "images" / f"{image_id}.png")
                root = ET.fromstring(z.read(files[(image_id, "xml")]))
                regions = root.findall(".//Region")
                if not regions:
                    raise ValueError(f"{image_id}: no Region annotations")
                coverage = np.zeros((h, w), dtype=np.uint32)
                clipped = 0
                for idx, region in enumerate(regions, 1):
                    if region.get("NegativeROA", "0").lower() not in {"0", "false", ""}:
                        raise ValueError(f"{image_id}: unsupported negative ROI at region {idx}")
                    vertices = region.findall("./Vertices/Vertex")
                    xy = np.asarray([(float(v.attrib["X"]), float(v.attrib["Y"])) for v in vertices])
                    if len(xy) < 3 or not np.isfinite(xy).all():
                        raise ValueError(f"{image_id}: invalid polygon {idx}")
                    if ((xy[:, 0] < 0) | (xy[:, 0] > w - 1) |
                        (xy[:, 1] < 0) | (xy[:, 1] > h - 1)).any():
                        clipped += 1
                    rr, cc = polygon(xy[:, 1], xy[:, 0], shape=(h, w))
                    if len(rr) == 0:
                        raise ValueError(f"{image_id}: empty rasterized mask at region {idx}")
                    mask = np.zeros((h, w), dtype=np.uint8)
                    mask[rr, cc] = 255
                    Image.fromarray(mask).convert("1").save(
                        folder / "masks" / f"{idx:05d}.png", compress_level=1
                    )
                    coverage[rr, cc] += 1
                row = dict(image_id=image_id, width=w, height=h,
                           instances=len(regions), foreground_pixels=int((coverage > 0).sum()),
                           overlap_pixels=int((coverage > 1).sum()),
                           polygons_touching_or_outside_pixel_bounds=clipped)
                records.append(row)
                print(json.dumps(row), flush=True)
        with (temp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        (temp / "image_ids.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
        (temp / "provenance.json").write_text(json.dumps({
            "source_zip_sha256": sha,
            "dataset": "MoNuSeg 2018 Test",
            "images": len(records),
            "instances": sum(r["instances"] for r in records),
            "rasterization": "skimage.draw.polygon; floating XY coordinates, clipped to original grid; independent masks",
        }, indent=2) + "\n", encoding="utf-8")
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(f"Completed: {len(records)} images, {sum(r['instances'] for r in records)} nuclei -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    convert(args.zip, args.output)
