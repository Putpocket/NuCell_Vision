"""SAM 3 text-only inference: frozen official weights, BF16 autocast, batch size one."""
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

PROMPTS = ("cell nucleus", "nucleus", "cell nuclei", "cell")
THRESHOLDS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)


def source_commit():
    import sam3
    root = Path(sam3.__file__).resolve().parents[1]
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def load_model(checkpoint, device="cuda", threshold=0.5):
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SAM 3 evaluation requires CUDA")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected BF16-capable GPU")
    model = build_sam3_image_model(
        checkpoint_path=str(Path(checkpoint).resolve()), load_from_HF=False,
        device=device, eval_mode=True, enable_segmentation=True,
        enable_inst_interactivity=False, compile=False,
    )
    processor = Sam3Processor(model, confidence_threshold=threshold)
    return model, processor


def candidates(processor, state, prompt):
    """Scores are official detection confidence times presence confidence.
    Masks are already thresholded by the official processor at 0.5."""
    result = processor.set_text_prompt(state=state, prompt=prompt)
    masks = result["masks"]
    scores = result["scores"].float().cpu().numpy()
    if masks.ndim != 4 or masks.shape[1] != 1 or len(masks) != len(scores):
        raise ValueError("Unexpected SAM 3 output shape")
    if masks.dtype != torch.bool or not np.isfinite(scores).all():
        raise ValueError("Unexpected mask dtype or nonfinite confidence")
    masks = masks[:, 0].cpu().numpy()
    processor.reset_all_prompts(state)
    nonempty = masks.any(axis=(1, 2))
    return masks[nonempty], scores[nonempty]


def predict(processor, image, prompt):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(Image.fromarray(image))
        masks, scores = candidates(processor, state, prompt)
    if masks.shape[1:] != image.shape[:2]:
        raise ValueError("SAM 3 did not restore original resolution")
    return masks.any(axis=0), len(masks), None, list(masks)
