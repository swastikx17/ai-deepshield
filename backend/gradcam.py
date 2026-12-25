"""Grad-CAM explainability engine supporting CNN, ConvNeXt, Swin, and ViT backbones."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] activation map to an RGB Jet/Turbo-inspired heatmap."""
    v = np.clip(cam.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def find_target_layer(model: nn.Module) -> tuple[Optional[nn.Module], str]:
    """Automatically locate the best final spatial layer for Grad-CAM."""
    # 1. Hugging Face Swin (final encoder stage last block layernorm)
    if hasattr(model, "swin") and hasattr(model.swin, "encoder"):
        layers = getattr(model.swin.encoder, "layers", None)
        if layers and len(layers) > 0:
            last_stage = layers[-1]
            if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
                blk = last_stage.blocks[-1]
                if hasattr(blk, "layernorm_before"):
                    return blk.layernorm_before, "swin_tokens"
                return blk, "swin_tokens"

    # 2. Hugging Face ConvNeXt / ConvNeXtV2
    if hasattr(model, "convnext") and hasattr(model.convnext, "encoder"):
        stages = model.convnext.encoder.stages
        return stages[-1].layers[-1], "conv_4d"
    if hasattr(model, "convnextv2") and hasattr(model.convnextv2, "encoder"):
        stages = model.convnextv2.encoder.stages
        return stages[-1].layers[-1], "conv_4d"

    # 3. Hugging Face ViT (final encoder block layernorm_before)
    if hasattr(model, "vit") and hasattr(model.vit, "encoder"):
        layers = model.vit.encoder.layer
        return layers[-1].layernorm_before, "vit_tokens"

    # 4. Generic fallback: last Conv2d layer in the network
    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv, "conv_4d"

    return None, "none"


def _reshape_tokens_to_grid(
    tensor: torch.Tensor, has_cls_token: bool = False
) -> Optional[torch.Tensor]:
    """Convert [B, N, C] or [B, H, W, C] feature tensor into [B, C, H, W]."""
    if tensor.ndim == 4:
        # Either [B, C, H, W] or [B, H, W, C]
        if tensor.shape[1] <= tensor.shape[-1] and tensor.shape[1] == tensor.shape[2]:
            return tensor.permute(0, 3, 1, 2).contiguous()
        return tensor.contiguous()

    if tensor.ndim == 3:
        b, n, c = tensor.shape
        if has_cls_token and n > 1:
            tensor = tensor[:, 1:, :]
            n -= 1
        side = int(round(math.sqrt(n)))
        if side * side == n and side > 0:
            return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    return None


def summarize_cam(cam: np.ndarray) -> dict[str, Any]:
    """Produce human-readable spatial statistics describing where the model focused."""
    h, w = cam.shape
    mid_y, mid_x = h // 2, w // 2
    quadrants = {
        "top-left": float(np.mean(cam[:mid_y, :mid_x])),
        "top-right": float(np.mean(cam[:mid_y, mid_x:])),
        "bottom-left": float(np.mean(cam[mid_y:, :mid_x])),
        "bottom-right": float(np.mean(cam[mid_y:, mid_x:])),
    }
    cy0, cy1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_score = float(np.mean(cam[cy0:cy1, cx0:cx1]))
    dominant_region = max(quadrants, key=quadrants.get)
    if center_score > quadrants[dominant_region] * 1.12:
        dominant_region = "center"

    high_attention_pct = float(np.mean(cam >= 0.65) * 100.0)
    mean_activation = float(np.mean(cam) * 100.0)

    return {
        "dominant_region": dominant_region,
        "high_attention_percent": round(high_attention_pct, 1),
        "mean_activation_percent": round(mean_activation, 1),
        "quadrants": {k: round(v * 100.0, 1) for k, v in quadrants.items()},
        "center_score": round(center_score * 100.0, 1),
    }


def generate_gradcam(
    model: nn.Module,
    pixel_values: torch.Tensor,
    target_class: int,
    original_image: Image.Image,
    alpha: float = 0.48,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Run real Grad-CAM against `target_class` and return (overlay_img, heatmap_img, stats)."""
    target_layer, mode = find_target_layer(model)
    w, h = original_image.size

    if target_layer is None:
        # Input gradient saliency fallback (still genuinely derived from model gradients)
        inp = pixel_values.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        outputs = model(pixel_values=inp)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        score = logits[0, target_class]
        score.backward()
        grad = inp.grad[0].abs().mean(dim=0).detach().cpu().numpy()
        grad = (grad - grad.min()) / max(float(grad.max() - grad.min()), 1e-6)
        cam_img = Image.fromarray((grad * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
        cam = np.asarray(cam_img, dtype=np.float32) / 255.0
        method = "Gradient Saliency"
    else:
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_module, _inp, out):
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(tensor, torch.Tensor):
                activations.append(tensor)

        def bwd_hook(_module, _grad_in, grad_out):
            tensor = grad_out[0] if isinstance(grad_out, (tuple, list)) else grad_out
            if isinstance(tensor, torch.Tensor):
                gradients.append(tensor)

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(bwd_hook)

        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                outputs = model(pixel_values=pixel_values)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                score = logits[0, target_class]
                score.backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        act = activations[0].detach()
        grad = gradients[0].detach()

        has_cls = mode == "vit_tokens"
        act_grid = _reshape_tokens_to_grid(act, has_cls_token=has_cls)
        grad_grid = _reshape_tokens_to_grid(grad, has_cls_token=has_cls)

        if act_grid is None or grad_grid is None:
            # Fallback to norm saliency across captured tensor
            saliency = (act * grad).abs().mean(dim=-1)[0]
            if has_cls and saliency.numel() > 1:
                saliency = saliency[1:]
            side = max(1, int(round(math.sqrt(saliency.numel()))))
            cam_t = saliency[: side * side].reshape(1, 1, side, side)
            method = "Grad-Activation Map"
        else:
            # Standard Grad-CAM: global-average-pool gradients over spatial dims
            weights = grad_grid.mean(dim=(2, 3), keepdim=True)
            cam_t = F.relu((weights * act_grid).sum(dim=1, keepdim=True))
            # If ReLU collapsed everything to zero (rare on Swin layernorm), use abs weighted map
            if float(cam_t.max()) < 1e-7:
                cam_t = (weights.abs() * act_grid.abs()).sum(dim=1, keepdim=True)
            method = "Grad-CAM (Swin)" if mode == "swin_tokens" else (
                "Grad-CAM (ViT)" if mode == "vit_tokens" else "Grad-CAM"
            )

        cam_up = F.interpolate(cam_t, size=(h, w), mode="bicubic", align_corners=False)
        cam = cam_up[0, 0].cpu().numpy()
        cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        cam = (cam - cam_min) / max(cam_max - cam_min, 1e-6)
        # Gentle contrast curve so focal hotspots pop clearly
        cam = np.power(np.clip(cam, 0.0, 1.0), 1.15)

    heatmap_rgb = jet_colormap(cam)
    heatmap_img = Image.fromarray(heatmap_rgb, mode="RGB")

    orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.float32)
    heat_f = heatmap_rgb.astype(np.float32)
    # Weight alpha slightly by activation intensity so cool regions preserve original image detail
    eff_alpha = (alpha * (0.28 + 0.72 * cam))[..., None]
    overlay_arr = orig_rgb * (1.0 - eff_alpha) + heat_f * eff_alpha
    overlay_img = Image.fromarray(np.clip(overlay_arr, 0, 255).astype(np.uint8), mode="RGB")

    stats = summarize_cam(cam)
    stats["method"] = method
    stats["target_layer"] = target_layer.__class__.__name__ if target_layer is not None else "Input"
    return overlay_img, heatmap_img, stats
