"""

Script using the pretrained DINOv3 model to extract features from the forest area mosaics. 

The backbone use is the: DINOv3 ViT-L/16 pretrained on 493M Maxar satellite images, which is loaded with the transformers AutoModel
API. 

The model, is run on overlapping tiles of the mosaic, and the features are blended together with a Hann shaped window to avoid visible tile edges.

The output is a grid of 1024 dimensional vectors, one for each 16 x 16 pixel patch of the mosaic.


Sources:
  - DINOv3: Siméoni et al. 2025, https://arxiv.org/abs/2508.10104
  - Weights: facebook/dinov3-vitl16-pretrain-sat493m on Hugging Face
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

REPO = "facebook/dinov3-vitl16-pretrain-sat493m"


# ---------------- helpers -----------------------------------------------------

# Weights for blending overlapping tiles. Highest in the middle of a tile and close to 0 at the edges.
def window(side: int) -> np.ndarray:
    w = np.sin(np.pi * (np.arange(side) + 0.5) / side) ** 2
    return np.outer(w, w).astype(np.float32)


# Loads the pretrained DINOv3 model, and the mean and std its input images must be normalised with.
def load_backbone(model_dir, device):
    model = AutoModel.from_pretrained(model_dir).eval().to(device)
    proc = AutoImageProcessor.from_pretrained(model_dir)
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return model, mean, std


# ---------------- extraction --------------------------------------------------

# Runs DINOv3 on the whole mosaic in overlapping tiles and blends them into one grid of features.
# Returns one vector with 1024 values for each 16 x 16 px patch.
# The tiles overlap by half (stride_px), as patches near the edge of a tile see less of their surroundings.
# Without overlap, the features would change at every tile edge, which would look like boundaries.
# With half overlap the sin² windows add up to 1, so every patch is a smooth mix of four tiles.
# This costs four times the computation, but the features are only computed once and saved.
# The tiles are 512 px (tile_px), about 170 m, so a patch sees several neighbouring sections through
# self-attention, while keeping its cost down, as it grows with the square of the number of patches.



def extract(rgb, model, mean, std, tile_px=512, stride_px=256, batch_size=32, log=print) -> np.ndarray:
    device = mean.device
    patch = model.config.patch_size
    n_registers = model.config.num_register_tokens
    dim = model.config.hidden_size

    # pad so every patch is covered by four tiles
    margin = (tile_px - stride_px) // 2
    h, w = rgb.shape[:2]
    n_r, n_c = math.ceil(h / stride_px), math.ceil(w / stride_px)
    pad_rows = (margin, (n_r - 1) * stride_px + tile_px - margin - h)
    pad_cols = (margin, (n_c - 1) * stride_px + tile_px - margin - w)
    padded = np.pad(rgb, (pad_rows, pad_cols, (0, 0)), mode="reflect")

    side, keep, margin_p = tile_px // patch, stride_px // patch, margin // patch
    acc = np.zeros(((n_r - 1) * keep + side, (n_c - 1) * keep + side, dim), np.float32)
    weight_sum = np.zeros(acc.shape[:2], np.float32)
    win = window(side)
    positions = [(i, j) for i in range(n_r) for j in range(n_c)]

    t0 = time.time()
    for b0 in range(0, len(positions), batch_size):
        chunk = positions[b0:b0 + batch_size]
        tiles = np.stack([padded[i * stride_px:i * stride_px + tile_px, j * stride_px:j * stride_px + tile_px]
                          for i, j in chunk])
        x = (torch.from_numpy(tiles).to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16,
                                                    enabled=device.type == "cuda"):
            tokens = model(pixel_values=x).last_hidden_state[:, 1 + n_registers:]   # drop CLS + registers
        tokens = tokens.reshape(len(chunk), side, side, -1).float().cpu().numpy()

        # windowed sum of the tiles' patch vectors
        for (i, j), t in zip(chunk, tokens):
            acc[i * keep:i * keep + side, j * keep:j * keep + side] += t * win[..., None]
            weight_sum[i * keep:i * keep + side, j * keep:j * keep + side] += win

    rows, cols = math.ceil(h / patch), math.ceil(w / patch)
    grid = acc[margin_p:margin_p + rows, margin_p:margin_p + cols]
    grid = grid / weight_sum[margin_p:margin_p + rows, margin_p:margin_p + cols, None]
    if log:
        log(f"    {len(positions)} tiles in {time.time() - t0:.0f}s")
    return grid.astype(np.float16)


# Runs extract and saves the result. Written to a temporary file first, so a stopped job does not leave half a file.
def extract_to_file(rgb, path, model, mean, std, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npy")
    np.save(partial, extract(rgb, model, mean, std, **kw))
    partial.replace(path)
