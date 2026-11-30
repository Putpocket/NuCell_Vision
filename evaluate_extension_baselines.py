"""Frozen baseline inference on BBBC038, MoNuSeg and NuInsSeg; preserve instances."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from classical_model import segment_classical
from evaluate_unet import make_unet, predict_unet, read_splits, score
from maskrcnn_utils import iter_prediction_masks, letterbox, load_sample

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized_split_hashes(folder):
    return {n: hashlib.sha256((folder / f"{n}.txt").read_bytes()
                              .replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()
            for n in ("train", "val", "test")}


def save_instances(path, shape, labels=None, masks=None):
    """Keep overlaps; pack each instance independently, without an exclusive label map."""
    if (labels is None) == (masks is None):
        raise ValueError("Provide exactly one representation")
    if labels is not None:
        ids = np.unique(labels)
        masks = (labels == i for i in ids if i != 0)
    packed = []
    for mask in masks:
        if mask.shape != shape or not mask.any():
            raise ValueError("Invalid instance mask")
        packed.append(np.packbits(np.asarray(mask, dtype=bool).ravel()))
    arr = np.stack(packed) if packed else np.empty((0, (int(np.prod(shape)) + 7) // 8), dtype=np.uint8)
    np.savez_compressed(path, packed=arr, shape=np.asarray(shape, dtype=np.int32))
    return len(arr)


def build_predictor(name, checkpoint, split_dir, device_name, sam3_settings=None):
    if name == "sam3":
        import torch
        from sam3_inference import load_model, predict as predict_sam3, source_commit, PROMPTS, THRESHOLDS
        cfg = json.loads(sam3_settings.read_text())
        _, split_hashes = read_splits(split_dir)
        if (cfg.get("model"), cfg.get("dataset"), cfg.get("split"), cfg.get("images")) != ("sam3", "bbbc038", "val", 100):
            raise ValueError("Expected frozen SAM 3 calibration from all 100 validation images")
        if cfg["split_sha256"] != split_hashes or cfg["checkpoint_sha256"] != sha256(checkpoint):
            raise ValueError("Calibration provenance mismatch")
        if cfg["source_commit"] != source_commit() or cfg["torch_version"] != torch.__version__:
            raise ValueError("SAM 3 runtime differs from calibration")
        if cfg["prompt"] not in PROMPTS or cfg["threshold"] not in THRESHOLDS or cfg["mask_threshold"] != 0.5 or cfg["precision"] != "BF16 autocast":
            raise ValueError("Unsupported SAM 3 configuration")
        if cfg["prompt"] != "cell nuclei" or cfg["threshold"] != 0.3:
            raise ValueError("Configuration differs from the frozen experiment protocol")
        model, processor = load_model(checkpoint, device=device_name, threshold=cfg["threshold"])
        def predict(image):
            return predict_sam3(processor, image, cfg["prompt"])
        settings = dict(prompt=cfg["prompt"], confidence_threshold=cfg["threshold"],
                        mask_threshold=cfg["mask_threshold"], source_commit=cfg["source_commit"],
                        calibration_sha256=sha256(sam3_settings), calibration_images=100,
                        input_resolution=int(processor.resolution),
                        postprocessing=cfg["postprocessing"])
        return predict, torch, torch.device(device_name), sum(p.numel() for p in model.parameters()), settings
    if name == "classical":
        def predict(image):
            labels, _ = segment_classical(image, polarity="auto", size=512, seed_ratio=0.7, min_area=16)
            return labels > 0, int(labels.max()), labels, None
        return predict, None, None, 0, dict(polarity="auto", size=512, seed_ratio=0.7, min_area=16)
    import torch
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if name == "unet":
        _, model, device = make_unet(checkpoint, device_name)
        def predict(image):
            union, count, _ = predict_unet(torch, model, device, image, 0.5)
            return union, count, None, None
        settings = dict(size=512, threshold=0.5, count_method="8-connected components")
    else:
        from maskrcnn_model import build_maskrcnn
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if cfg["size"] != 512 or cfg["num_classes"] != 2:
            raise ValueError("Unsupported Mask R-CNN checkpoint")
        if cfg["split_sha256"] != normalized_split_hashes(split_dir):
            raise ValueError("Training split hashes differ")
        model = build_maskrcnn(False, cfg["max_detections"], cfg["score_threshold"]).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        settings = dict(size=512, score_threshold=cfg["score_threshold"],
                        mask_threshold=cfg["mask_threshold"], max_detections=cfg["max_detections"],
                        checkpoint_epoch=ckpt["epoch"])
        def predict(image):
            padded, geometry = letterbox(image)
            tensor = torch.from_numpy(padded.transpose(2, 0, 1).copy()).float().div_(255).to(device)
            with torch.inference_mode():
                result = model([tensor])[0]
                masks = result["masks"][:, 0].cpu().numpy()
                scores = result["scores"].cpu().numpy()
            instances = list(iter_prediction_masks(masks, scores, cfg["score_threshold"],
                                                    cfg["mask_threshold"], geometry))
            union = np.zeros(image.shape[:2], dtype=bool)
            for mask in instances:
                union |= mask
            return union, len(instances), None, instances
    return predict, torch, device, sum(p.numel() for p in model.parameters()), settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["classical", "unet", "maskrcnn", "sam3"], required=True)
    p.add_argument("--dataset", choices=["bbbc038", "monuseg", "nuinsseg"], required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--split-dir", type=Path, default=ROOT / "splits")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sam3-settings", type=Path, help="Frozen calibration selected.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--limit", type=int, help="Validation-only smoke test")
    a = p.parse_args()
    if a.model != "classical" and not a.checkpoint:
        p.error("--checkpoint required")
    if a.model == "sam3" and not a.sam3_settings:
        p.error("--sam3-settings is required for SAM 3")
    if a.warmup < 1 or (a.limit is not None and (a.limit < 1 or a.dataset != "bbbc038" or a.split != "val")):
        p.error("Positive warmup; --limit is for BBBC038 validation only")
    splits, split_hashes = read_splits(a.split_dir)
    data = a.data_dir or ROOT / "data" / {
        "bbbc038": "stage1_train", "monuseg": "monuseg_test", "nuinsseg": "nuinsseg"
    }[a.dataset]
    metadata = {}
    if a.dataset == "bbbc038":
        ids = splits[a.split]
    else:
        if a.split != "test":
            p.error("External data are evaluation-only")
        ids = (data / "image_ids.txt").read_text().splitlines()
        expected = {"monuseg": 14, "nuinsseg": 665}[a.dataset]
        if len(ids) != expected or len(set(ids)) != expected or any(
                not i or i in {".", ".."} or Path(i).name != i or "\\" in i for i in ids):
            raise ValueError("Invalid external image list")
        with (data / "manifest.csv").open(newline="", encoding="utf-8") as f:
            entries = list(csv.DictReader(f))
        metadata = {r["image_id"]: r for r in entries}
        if len(entries) != expected or set(metadata) != set(ids):
            raise ValueError("External manifest does not match image list")
        if a.dataset == "nuinsseg":
            if sum(int(r["instances"]) for r in entries) != 30698 or len({r["organ"] for r in entries}) != 31:
                raise ValueError("Unexpected NuInsSeg annotation counts")
    if a.limit is not None:
        ids = ids[:a.limit]
    predict, torch, device, params, settings = build_predictor(a.model, a.checkpoint, a.split_dir, a.device, a.sam3_settings)
    a.output.mkdir(parents=True, exist_ok=False)
    cuda = torch is not None and device.type == "cuda"
    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    # Warm up with an independent validation image, not a test annotation.
    warm_image, _ = load_sample(ROOT / "data/stage1_train" / splits["val"][0])
    for _ in range(a.warmup):
        predict(warm_image)
    sync()
    rows = []
    for n, image_id in enumerate(ids, 1):
        image, gt_masks = load_sample(data / image_id)
        gt = gt_masks.any(axis=0)
        gt_count = len(gt_masks)
        del gt_masks
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        start = time.perf_counter()
        union, count, labels, instances = predict(image)
        sync()
        elapsed = (time.perf_counter() - start) * 1000
        allocated = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        reserved = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None
        metrics = score(gt, union, gt_count, count)
        if image_id in metadata:
            entry = metadata[image_id]
            if int(entry["instances"]) != gt_count or int(entry["foreground_pixels"]) != int(gt.sum()):
                raise ValueError(f"{image_id}: GT differs from conversion manifest")
        if a.dataset == "nuinsseg":
            with Image.open(data / image_id / "vague.png") as im:
                vague = np.asarray(im) > 0
            if vague.shape != gt.shape or int(vague.sum()) != int(entry["vague_pixels"]):
                raise ValueError(f"{image_id}: vague mask differs from manifest")
            valid = ~vague
            # Do not change predictions or counts. Only the auxiliary pixel metrics
            # exclude uncertain pixels from both prediction and ground truth.
            masked = score(gt[valid], union[valid], gt_count, count) if valid.any() else None
            metrics.update(organ=entry["organ"], species=entry["species"],
                           vague_pixels=int(vague.sum()), valid_pixels=int(valid.sum()),
                           dice_valid=masked["dice"] if masked else None,
                           iou_valid=masked["iou"] if masked else None)
        folder = a.output / "predictions" / image_id
        folder.mkdir(parents=True)
        if a.model == "unet":
            _, labels = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
        if save_instances(folder / "instances.npz", union.shape, labels=labels, masks=instances) != count:
            raise ValueError(f"{image_id}: saved instance count differs from metric")
        Image.fromarray(union.astype(np.uint8) * 255).save(folder / "prediction.png")
        Image.fromarray(gt.astype(np.uint8) * 255).save(folder / "ground_truth.png")
        overlay = image.copy()
        overlay[union] = (0.5 * overlay[union] + 0.5 * np.array([255, 64, 64])).astype(np.uint8)
        Image.fromarray(overlay).save(folder / "overlay.png")
        rows.append(dict(image_id=image_id, **metrics, time_ms=elapsed,
                         peak_allocated_mib=allocated, peak_reserved_mib=reserved))
        print(f"[{n}/{len(ids)}] {image_id[:24]} Dice={metrics['dice']:.4f} IoU={metrics['iou']:.4f} count={count}/{gt_count} time={elapsed:.2f}ms", flush=True)
        del labels, instances, union
    with (a.output / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(model=a.model, dataset=a.dataset, split=a.split, images=len(rows), smoke=a.limit is not None,
                   mean_dice=float(np.mean([r["dice"] for r in rows])),
                   mean_iou=float(np.mean([r["iou"] for r in rows])),
                   count_mae=float(np.mean([r["count_abs_error"] for r in rows])),
                   mean_time_ms=float(np.mean([r["time_ms"] for r in rows])),
                   median_time_ms=float(np.median([r["time_ms"] for r in rows])),
                   params=params, settings=settings, warmup=a.warmup,
                   checkpoint=str(a.checkpoint.resolve()) if a.checkpoint else None,
                   checkpoint_sha256=sha256(a.checkpoint) if a.checkpoint else None,
                   split_sha256=split_hashes, python=platform.python_version(), numpy=np.__version__,
                   opencv=cv2.__version__, torch=torch.__version__ if torch else None,
                   cuda_build=torch.version.cuda if torch else None,
                   device=torch.cuda.get_device_name(device) if cuda else "CPU",
                   precision="BF16 autocast" if a.model == "sam3" else "FP32" if torch else "classical",
                   peak_allocated_mib=max(r["peak_allocated_mib"] for r in rows) if cuda else None,
                   peak_reserved_mib=max(r["peak_reserved_mib"] for r in rows) if cuda else None,
                   timing_scope="RGB in RAM -> preprocessing -> model -> restore -> union/count; excludes scoring, file I/O and instance serialization")
    summary["dataset_manifest_sha256"] = sha256(data / "manifest.csv") if a.dataset != "bbbc038" else None
    summary["zero_detection_images"] = sum(r["predicted_count"] == 0 for r in rows)
    summary.update(total_true_count=sum(r["true_count"] for r in rows),
                   total_predicted_count=sum(r["predicted_count"] for r in rows),
                   normalized_count_abs_error=sum(r["count_abs_error"] for r in rows) /
                       max(1, sum(r["true_count"] for r in rows)))
    if a.dataset == "nuinsseg":
        def aggregate(group):
            valid_rows = [r for r in group if r["dice_valid"] is not None]
            return dict(images=len(group), true_count=sum(r["true_count"] for r in group),
                        predicted_count=sum(r["predicted_count"] for r in group),
                        mean_dice=float(np.mean([r["dice"] for r in group])),
                        mean_iou=float(np.mean([r["iou"] for r in group])),
                        count_mae=float(np.mean([r["count_abs_error"] for r in group])),
                        normalized_count_abs_error=sum(r["count_abs_error"] for r in group) /
                            max(1, sum(r["true_count"] for r in group)),
                        valid_images=len(valid_rows),
                        mean_dice_valid=float(np.mean([r["dice_valid"] for r in valid_rows])) if valid_rows else None,
                        mean_iou_valid=float(np.mean([r["iou_valid"] for r in valid_rows])) if valid_rows else None,
                        vague_pixels=sum(r["vague_pixels"] for r in group),
                        valid_pixels=sum(r["valid_pixels"] for r in group))
        summary.update(aggregate(rows))
        summary["vague_policy"] = ("Primary metrics: full image, original annotated counts; "
                                   "secondary Dice/IoU: exclude vague pixels from both masks; "
                                   "no count correction or prediction filtering")
        for key in ("organ", "species"):
            groups = [dict(group=g, **aggregate([r for r in rows if r[key] == g]))
                      for g in sorted({r[key] for r in rows})]
            with (a.output / f"by_{key}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(groups[0]))
                writer.writeheader()
                writer.writerows(groups)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    ranked = sorted(rows, key=lambda r: r["dice"])
    (a.output / "example_ids.json").write_text(json.dumps(dict(
        lowest_dice=[r["image_id"] for r in ranked[:3]],
        highest_dice=[r["image_id"] for r in ranked[-3:][::-1]]), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
