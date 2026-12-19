"""Metric depth (Depth Anything V2 Metric Small, spec §4.1 / §8.1-D).

IMPORTANT: only the *Metric* checkpoints output metres. Relative checkpoints are
refused here so that relative depth can never be shown as a distance.
If a device depth map (ARKit LiDAR sceneDepth) is supplied, it takes precedence.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

METRIC_MODELS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}


class MetricDepthEstimator:
    def __init__(self, model_id: str = METRIC_MODELS["indoor"], device: str = "cuda",
                 fp16: bool = True, input_size: int | None = None, max_depth: Optional[float] = None):
        if "metric" not in model_id.lower():
            raise ValueError(f"{model_id} is not a metric-depth checkpoint (spec §8.1-D)")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        self.device, self.input_size = device, input_size
        self.fp16 = fp16 and device.startswith("cuda")
        if self.fp16:
            self.model.half()
        self.max_depth = max_depth or (20.0 if "indoor" in model_id.lower() else 80.0)
        self.model_id = model_id

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray, device_depth: Optional[np.ndarray] = None,
                 device_conf: Optional[np.ndarray] = None) -> dict:
        h, w = rgb.shape[:2]
        if device_depth is not None:
            d = device_depth.astype(np.float32)
            if d.shape != (h, w):
                d = F.interpolate(torch.from_numpy(d)[None, None], size=(h, w), mode="nearest")[0, 0].numpy()
            valid = np.isfinite(d) & (d > 0.05)
            if device_conf is not None:
                c = device_conf
                if c.shape != (h, w):
                    c = F.interpolate(torch.from_numpy(c.astype(np.float32))[None, None], size=(h, w),
                                      mode="nearest")[0, 0].numpy()
                valid &= c >= 1  # ARKit confidence: 0 low, 1 medium, 2 high
            return {"depth": d, "valid": valid, "is_metric": True, "source": "device_lidar",
                    "valid_ratio": float(valid.mean())}

        # input_size=None → processor default (keeps aspect ratio, multiple of 14).
        kw = {} if self.input_size is None else {"size": {"height": self.input_size, "width": self.input_size}}
        x = self.processor(images=rgb, return_tensors="pt", **kw)["pixel_values"]
        x = x.to(self.device)
        if self.fp16:
            x = x.half()
        pred = self.model(pixel_values=x).predicted_depth.float()  # 1 x h' x w'
        d = F.interpolate(pred[:, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        d = d.clamp(0, self.max_depth).cpu().numpy()
        valid = (d > 0.1) & (d < self.max_depth * 0.98)
        return {"depth": d, "valid": valid, "is_metric": True, "source": self.model_id,
                "valid_ratio": float(valid.mean())}
