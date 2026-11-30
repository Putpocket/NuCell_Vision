"""Prepare official NuInsSeg evaluation labels without rerasterizing ROI files."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

EXPECTED_MD5 = "08f9a33e23e983d82ee93aa58e69d095"
KINDS = {"tissue images": "image", "label masks modify": "label",
         "vague areas/mask binary": "vague"}


def read_array(z, name):
    with Image.open(io.BytesIO(z.read(name))) as im:
        return np.array(im)


def convert(source, output):
    with source.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    if md5 != EXPECTED_MD5:
        raise ValueError(f"Unexpected MD5: {md5}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".nuinsseg-", dir=output.parent))
    rows = []
    try:
        with ZipFile(source) as z:
            groups = {k: {} for k in KINDS.values()}
            for name in z.namelist():
                p = PurePosixPath(name)
                if p.suffix.lower() not in {".png", ".tif", ".tiff"} or len(p.parts) < 3:
                    continue
                kind = KINDS.get("/".join(p.parts[1:-1]))
                if kind is None:
                    continue
                organ = p.parts[0]
                if not organ.startswith(("human ", "mouse ")) or p.stem in {".", ".."}:
                    raise ValueError(f"Invalid archive path: {name}")
                key = (organ, p.stem)
                if key in groups[kind]:
                    raise ValueError(f"Duplicate {kind}: {key}")
                groups[kind][key] = name
            keys = sorted(groups["image"])
            for kind, mapping in groups.items():
                missing = set(keys) - mapping.keys()
                extra = mapping.keys() - set(keys)
                print(f"{kind}: {len(mapping)} files; missing={len(missing)} extra={len(extra)}", flush=True)
                if missing or extra:
                    raise ValueError(f"{kind} mismatch: missing {sorted(missing)[:8]}, extra {sorted(extra)[:8]}")
            if len(keys) != 665 or len({k[0] for k in keys}) != 31:
                raise ValueError("Expected 665 images across 31 organ folders")
            if len({k[1] for k in keys}) != 665:
                raise ValueError("Image stems must be globally unique")
            for n, key in enumerate(keys, 1):
                organ, image_id = key
                with Image.open(io.BytesIO(z.read(groups["image"][key]))) as im:
                    rgb = im.convert("RGB")
                labels = read_array(z, groups["label"][key])
                vague = read_array(z, groups["vague"][key])
                if rgb.size != (512, 512) or labels.shape != (512, 512) or vague.shape != (512, 512):
                    raise ValueError(f"{image_id}: invalid shape {rgb.size}, {labels.shape}, {vague.shape}")
                if labels.dtype.kind not in "ui" or labels.min() < 0 or labels.max() > 65535:
                    raise ValueError(f"{image_id}: invalid instance label values")
                if not set(np.unique(vague).tolist()) <= {0, 1, 255}:
                    raise ValueError(f"{image_id}: unexpected vague mask values")
                ids = np.unique(labels)
                ids = ids[ids != 0]
                if not len(ids):
                    raise ValueError(f"{image_id}: no annotated nuclei")
                folder = temp / image_id
                (folder / "images").mkdir(parents=True)
                (folder / "masks").mkdir()
                rgb.save(folder / "images" / f"{image_id}.png")
                Image.fromarray(labels.astype(np.uint16)).save(folder / "labels.png")
                Image.fromarray((vague > 0).astype(np.uint8) * 255).save(folder / "vague.png")
                for i in ids:
                    Image.fromarray((labels == i).astype(np.uint8) * 255).convert("1").save(
                        folder / "masks" / f"{int(i):05d}.png", compress_level=1)
                rows.append(dict(image_id=image_id, organ=organ, species=organ.split()[0],
                                 width=512, height=512, instances=len(ids),
                                 foreground_pixels=int((labels > 0).sum()),
                                 vague_pixels=int((vague > 0).sum()),
                                 foreground_in_vague_pixels=int(((labels > 0) & (vague > 0)).sum()),
                                 source_image=groups["image"][key],
                                 source_label=groups["label"][key],
                                 source_vague=groups["vague"][key]))
                if n % 25 == 0 or n == len(keys):
                    print(f"[{n}/{len(keys)}] {image_id}", flush=True)
        total = sum(r["instances"] for r in rows)
        if total != 30698:
            raise ValueError(f"Expected 30698 annotated instances; got {total}")
        with (temp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (temp / "image_ids.txt").write_text("\n".join(r["image_id"] for r in rows) + "\n", encoding="utf-8")
        (temp / "provenance.json").write_text(json.dumps(dict(
            dataset="NuInsSeg", source="https://zenodo.org/records/10518968",
            source_zip_md5=md5, images=len(rows), instances=total,
            organs=len({r["organ"] for r in rows}),
            annotation="Official label masks modify; one mask per nonzero label ID",
            vague_policy="Preserved independently; not removed from original images or ground truth",
            reference="https://doi.org/10.1038/s41597-024-03117-2",
        ), indent=2) + "\n", encoding="utf-8")
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(f"Completed: {len(rows)} images, {total} nuclei -> {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    convert(a.zip, a.output)
