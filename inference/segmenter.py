"""Path segmentation (SegFormer, spec §4.2) → common-schema mask + walkable probability.

Works with
- a pretrained HF checkpoint whose classes are mapped by name (ADE20K / Cityscapes), or
- our fine-tuned checkpoint that already predicts the common schema (id2label == COMMON).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from inference.label_mapping import COMMON, WALKABLE_IDS, map_name


class PathSegmenter:
    def __init__(self, model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512",
                 device: str = "cuda", fp16: bool = True, input_size: tuple[int, int] | None = (512, 512)):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
        self.fp16 = fp16 and device.startswith("cuda")
        if self.fp16:
            self.model.half()
        self.input_size = input_size
        id2label = self.model.config.id2label
        names = [id2label[i] for i in range(len(id2label))]
        if [n.lower() for n in names] == COMMON:
            self.src2common = torch.arange(len(COMMON), device=device)
        else:
            self.src2common = torch.tensor([map_name(n) for n in names], device=device)
        self.n_src = len(names)
        self.model_id = model_id

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> dict:
        """rgb: HxWx3 uint8 (RGB). Returns common-class mask, walkable mask, walkable prob."""
        h, w = rgb.shape[:2]
        kw = {"size": {"height": self.input_size[0], "width": self.input_size[1]}} if self.input_size else {}
        x = self.processor(images=rgb, return_tensors="pt", **kw)["pixel_values"].to(self.device)
        if self.fp16:
            x = x.half()
        logits = self.model(pixel_values=x).logits.float()  # 1 x C x h/4 x w/4
        prob_src = logits.softmax(1)
        # aggregate source-class probabilities into common classes
        prob = torch.zeros(1, len(COMMON), *prob_src.shape[2:], device=self.device)
        prob.index_add_(1, self.src2common, prob_src)
        prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)[0]
        cls = prob.argmax(0)
        walk_prob = prob[WALKABLE_IDS].sum(0)
        return {
            "classes": cls.byte().cpu().numpy(),
            "walkable": (walk_prob > 0.5).cpu().numpy(),
            "walkable_prob": walk_prob.cpu().numpy().astype(np.float32),
            "stairs_frac_lower": float((cls[int(h * 0.4):] == COMMON.index("stairs")).float().mean()),
        }
