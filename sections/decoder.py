"""

This is the script with the decoder, which is the only part of the model that is trained.

It takes the DINOv3 features and predicts two maps: where the boundaries are, and how far each cell is from the edge
of its section. The DINOv3 model is used as it is. The decoder has about 1.25 million parameters.

The decoder is quite simple:
  1. The 1024 values from DINOv3 are reduced to 64.
  2. They are put together with the original 1024 values again, and reduced to 64 once more.
  3. These are turned into one value for each map.
  4. The maps are made twice as large, to match the size of the labels.

The loss is called Tanimoto. It is a bit like IoU, and checks how well the predicted map overlaps with the right one:
    T(p, l) = (sum p*l + s) / (sum (p^2 + l^2 - p*l) + s)
    loss    = 1 - (T(p, l) + T(1 - p, 1 - l)) / 2
p is the prediction, l is the label, and s is a tiny number to avoid dividing by zero.

Sources:
  - Fully convolutional networks: Long, Shelhamer & Darrell 2015, https://arxiv.org/abs/1411.4038
  - FCNHead layout as mmseg/models/decode_heads/fcn_head.py (MMSegmentation,
    https://github.com/open-mmlab/mmsegmentation), re-implemented in plain PyTorch, no code copied
  - Batch normalisation: Ioffe & Szegedy 2015, https://arxiv.org/abs/1502.03167
  - Boundary + distance outputs followed by a watershed, and the Tanimoto loss: Waldner & Diakogiannis 2020,
    https://doi.org/10.1016/j.rse.2020.111741; Diakogiannis et al. 2020 (ResUNet-a),
    https://doi.org/10.1016/j.isprsjprs.2020.01.013. The authors' own Tanimoto code. 
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from sections.dataset import SUB

HEADS = ("boundary", "distance")


# ---------------- model -------------------------------------------------------

# One building block of the decoder: a 3x3 convolution, batch normalisation and ReLU.
def conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


# The decoder. Turns the DINOv3 features into a boundary map and a distance map.
class FCNHead(nn.Module):

    def __init__(self, in_dims=1024, channels=64, heads=HEADS, dropout_ratio=0.1):
        super().__init__()
        if list(heads) != list(HEADS):
            raise ValueError("FCNHead has exactly two outputs: heads = ['boundary', 'distance']")
        self.config = {
            "arch": "fcn",
            "in_dims": in_dims,
            "channels": channels,
            "heads": list(heads),
            "dropout_ratio": dropout_ratio,
        }

        self.convs = nn.Sequential(conv_bn_relu(in_dims, channels), conv_bn_relu(channels, channels))
        self.conv_cat = conv_bn_relu(in_dims + channels, channels)
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.conv_seg = nn.Conv2d(channels, len(heads), 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.conv_cat(torch.cat([x, self.convs(x)], 1))   # the input is concatenated back in
        out = self.conv_seg(self.dropout(out))
        out = F.interpolate(out, scale_factor=SUB, mode="bilinear", align_corners=False)   # to the label grid
        return {"boundary": out[:, 0], "distance": out[:, 1]}


# Counts how many parameters are trained.
def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Makes a new, untrained decoder from the settings in config.toml.
def new_model(cfg: dict) -> FCNHead:
    m = cfg["model"]
    return FCNHead(m["in_dims"], m["channels"], m["heads"], m["dropout"])


# ---------------- checkpoints -------------------------------------------------

# Saves the decoder together with the settings it was trained with.
def save_model(path: Path, model: FCNHead, cfg: dict, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model.config, "state": model.state_dict(), "cfg": cfg, "meta": meta}, path)


# Loads a saved decoder, ready for prediction. Also returns everything saved with it.
def load_model(path: str | Path, device="cpu") -> tuple[FCNHead, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c = ckpt["model_config"]
    model = FCNHead(c["in_dims"], c["channels"], c["heads"], c["dropout_ratio"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


# ---------------- loss --------------------------------------------------------

# Checks how well the predicted map overlaps with the right one, both for the boundaries and for everything else.
def tanimoto_loss(logit: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, smooth=1e-5) -> torch.Tensor:
    p = torch.sigmoid(logit.float())
    y = target.float()
    w = weight.float()
    dims = tuple(range(1, p.dim()))   # sum over each tile

    def tanimoto(a, b):
        ab = (a * b * w).sum(dims)
        return (ab + smooth) / ((a * a * w).sum(dims) + (b * b * w).sum(dims) - ab + smooth)

    per_tile = 1 - (tanimoto(p, y) + tanimoto(1 - p, 1 - y)) / 2
    keep = w.sum(dims) > 0            # tiles with no kept cell do not count
    if not keep.any():
        return logit.sum() * 0
    return per_tile[keep].mean()


# The loss for one map. The two maps count equally.
def head_loss(logit, target, weight, cfg: dict) -> torch.Tensor:
    return 0.5 * tanimoto_loss(logit, target, weight, cfg["loss"]["tanimoto_smooth"])
