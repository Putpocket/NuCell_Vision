"""Choose a single frozen SAM 3 text prompt/threshold on BBBC038 validation only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_unet import read_splits, load_sample, score
from evaluate_extension_baselines import sha256
from sam3_inference import PROMPTS, THRESHOLDS, load_model, candidates, source_commit

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    splits, hashes = read_splits(ROOT / "splits")
    a.output.mkdir(parents=True, exist_ok=False)
    model, processor = load_model(a.checkpoint, threshold=min(THRESHOLDS))
    rows = []
    for n, image_id in enumerate(splits["val"], 1):
        image, gt, gt_count = load_sample(ROOT / "data/stage1_train", image_id)
        image = np.asarray(image, dtype=np.uint8)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(image))
            for prompt in PROMPTS:
                processor.reset_all_prompts(state)
                masks, scores = candidates(processor, state, prompt)
                if masks.shape[1:] != gt.shape:
                    raise ValueError(f"Mask shape mismatch: {image_id}")
                for threshold in THRESHOLDS:
                    selected = masks[scores > threshold]
                    metrics = score(gt.astype(bool), selected.any(axis=0), gt_count, len(selected))
                    rows.append(dict(image_id=image_id, prompt=prompt, threshold=threshold, **metrics))
                del masks, scores, selected
            del state
        print(f"[{n:03d}/100] {image_id[:12]}", flush=True)
    groups = []
    for prompt in PROMPTS:
        for threshold in THRESHOLDS:
            subset = [r for r in rows if r["prompt"] == prompt and r["threshold"] == threshold]
            if len(subset) != 100:
                raise RuntimeError("Incomplete validation grid")
            groups.append(dict(prompt=prompt, threshold=threshold, images=len(subset),
                               mean_dice=float(np.mean([r["dice"] for r in subset])),
                               mean_iou=float(np.mean([r["iou"] for r in subset])),
                               count_mae=float(np.mean([r["count_abs_error"] for r in subset])),
                               zero_detection_images=sum(r["predicted_count"] == 0 for r in subset)))
    groups.sort(key=lambda r: (-r["mean_dice"], -r["mean_iou"], r["count_mae"], -r["threshold"], PROMPTS.index(r["prompt"])))
    for filename, data in (("per_image.csv", rows), ("grid.csv", groups)):
        with (a.output / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    settings = dict(model="sam3", dataset="bbbc038", split="val", **groups[0],
                    split_sha256=hashes, checkpoint_sha256=sha256(a.checkpoint),
                    source_commit=source_commit(), torch_version=torch.__version__,
                    precision="BF16 autocast", mask_threshold=0.5,
                    selection="maximize image-macro Dice; ties: IoU, count MAE, higher threshold, prompt order",
                    prompts=list(PROMPTS), thresholds=list(THRESHOLDS),
                    postprocessing="official text-only processor; discard empty masks, no added NMS or tiling")
    (a.output / "selected.json").write_text(json.dumps(settings, indent=2) + "\n")
    print("\nTop configurations:")
    for group in groups[:8]:
        print(group)
    print("\nSelected:", json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
