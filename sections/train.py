"""

This is the script that trains the decoder.

In each step the decoder is shown 16 random crops from the training forests. A crop is 64 x 64 feature cells,
about 340 m. Larger forests are picked more often, so all labelled areas have about the same chance of being used.
The crops are randomly rotated and flipped to give more variation.

Every 50 steps the decoder is tested on the validation pieces. The version with the lowest validation loss is kept.
The training stops after 16 checks in a row without improvement, as the decoder is then most likely overfitting.

The forests are split by estate in dataset.py. During development there were four folds, one for each of the estates
Børglum, Skive, Sønderlund and Ringkøbing-Skjern. In each fold one estate is held out for testing, and the other three
are used for training and validation. The final model uses all four for training and validation, and is tested on
Hinge, Gammelskov and Rosenborg.

All the numbers can be changed in config.toml.

Sources:
  - AdamW: Loshchilov & Hutter 2019, https://arxiv.org/abs/1711.05101 (torch.optim.AdamW)
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from sections.dataset import SUB
from sections.decoder import head_loss, n_trainable, new_model


# ---------------- data on the device ------------------------------------------

# Puts the features and targets of one piece on the GPU, ready for training.
class PieceTensors:

    def __init__(self, piece, heads, device):
        self.piece = piece
        grid = np.asarray(piece.forest.grid[piece.r0:piece.r1, piece.c0:piece.c1])
        self.features = torch.from_numpy(np.ascontiguousarray(grid.transpose(2, 0, 1))).to(device)   # float16
        labels = piece.forest.labels
        self.targets = {h: torch.from_numpy(np.ascontiguousarray(labels[h][piece.label_window])).to(device)
                        for h in heads}
        self.masks = {h: torch.from_numpy(np.ascontiguousarray(labels[f"{h}_w"][piece.label_window])).to(device)
                      for h in heads}
        self.n_labelled = int(labels["distance_w"][piece.label_window].sum())   # labelled cells


# Makes an empty batch, which _put then fills with crops.
def _empty_batch(n, crop, in_dims, heads, device):
    x = torch.zeros((n, in_dims, crop, crop), device=device)
    t = {h: torch.zeros((n, SUB * crop, SUB * crop), device=device) for h in heads}
    w = {h: torch.zeros((n, SUB * crop, SUB * crop), dtype=torch.bool, device=device) for h in heads}
    return x, t, w


# Puts one crop into the batch. If the forest is smaller than the crop, the rest is left empty and not counted.
def _put(batch, k, piece, r, c, crop_h, crop_w):
    x, t, w = batch
    x[k, :, :crop_h, :crop_w] = piece.features[:, r:r + crop_h, c:c + crop_w].float()
    for h in t:
        t[h][k, :SUB * crop_h, :SUB * crop_w] = piece.targets[h][SUB * r:SUB * (r + crop_h),
                                                                 SUB * c:SUB * (c + crop_w)].float()
        w[h][k, :SUB * crop_h, :SUB * crop_w] = piece.masks[h][SUB * r:SUB * (r + crop_h),
                                                               SUB * c:SUB * (c + crop_w)]


# Turns and flips the crops at random, so the model sees more variation.
def _augment(batch, k, rng):
    x, t, w = batch
    turns, flip = int(rng.integers(4)), bool(rng.integers(2))
    arrays = [(x, (1, 2))] + [(a, (0, 1)) for d in (t, w) for a in d.values()]
    for arr, dims in arrays:
        v = torch.rot90(arr[k], turns, dims)
        arr[k] = v.flip(dims[1]) if flip else v


# Calculates the loss for each of the two maps.
def _losses(out, t, w, cfg):
    return {h: head_loss(out[h], t[h], w[h], cfg) for h in out}


# Cuts the validation forests into crops side by side, so everything is used once.
def _val_batches(pieces, crop, batch, in_dims, heads, device):
    slots = []
    for p in pieces:
        h, w = p.features.shape[1:]
        for r in range(0, h, crop):
            for c in range(0, w, crop):
                slots.append((p, r, c, min(crop, h - r), min(crop, w - c)))

    for i in range(0, len(slots), batch):
        chunk = slots[i:i + batch]
        val_batch = _empty_batch(len(chunk), crop, in_dims, heads, device)
        for k, (p, r, c, rows, cols) in enumerate(chunk):
            _put(val_batch, k, p, r, c, rows, cols)
        yield val_batch


# ---------------- training loop -----------------------------------------------

# Trains the decoder. It is checked on the validation forests along the way, and the best version is kept.
def train_model(train_pieces, val_pieces, cfg: dict, device, log=print):
    tc, heads = cfg["train"], cfg["model"]["heads"]
    torch.manual_seed(tc["seed"])
    rng = np.random.default_rng(tc["seed"])

    model = new_model(cfg).to(device)
    train_t = [PieceTensors(p, heads, device) for p in train_pieces]
    val_t = [PieceTensors(p, heads, device) for p in val_pieces]
    log(f"  model {model.config['arch']}: {n_trainable(model):,} trainable parameters")
    log(f"  training on {len(train_t)} pieces ({sum(p.n_labelled for p in train_t)} labelled cells), "
        f"validation {len(val_t)} pieces ({sum(p.n_labelled for p in val_t)} cells)")

    # Large forests are picked more often. Otherwise the small ones would be shown so many times that the model
    # just remembers them.
    weights = np.array([p.n_labelled for p in train_t], dtype=np.float64)
    weights /= weights.sum()
    # Other crop sizes were not tested. 340 m was judged to be big enough for most crops to have several sections in them,
    # so there are boundaries to learn from.
    crop, in_dims = tc["crop"], cfg["model"]["in_dims"]
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    use_amp = tc["amp"] and device.type == "cuda"

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    best, best_state, best_step, checks_without_improvement, history = float("inf"), None, 0, 0, []
    t0, recent_losses = time.time(), []
    for step in range(1, tc["max_steps"] + 1):
        # one training step on random crops ------------------------------
        model.train()
        batch = _empty_batch(tc["batch"], crop, in_dims, heads, device)
        for k, i in enumerate(rng.choice(len(train_t), size=tc["batch"], p=weights)):
            p = train_t[i]
            h, w = p.features.shape[1:]
            crop_h, crop_w = min(crop, h), min(crop, w)
            _put(batch, k, p, int(rng.integers(0, h - crop_h + 1)), int(rng.integers(0, w - crop_w + 1)),
                 crop_h, crop_w)
            if tc["augment"]:
                _augment(batch, k, rng)
        with amp():
            loss = sum(_losses(model(batch[0]), batch[1], batch[2], cfg).values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        recent_losses.append(loss.item())

        if step % tc["eval_every"] != 0 and step != tc["max_steps"]:
            continue

        # validation loss, weighted by batch size ------------------------
        model.eval()
        batch_results = []
        with torch.no_grad(), amp():
            for val_batch in _val_batches(val_t, crop, tc["batch"], in_dims, heads, device):
                map_losses = _losses(model(val_batch[0]), val_batch[1], val_batch[2], cfg)
                batch_results.append((sum(map_losses.values()), map_losses, val_batch[0].shape[0]))
        n = sum(k for _, _, k in batch_results)
        val_loss = sum(l.item() * k for l, _, k in batch_results) / max(n, 1)
        parts = {h: sum(map_losses[h].item() * k for _, map_losses, k in batch_results) / max(n, 1) for h in heads}
        history.append({"step": step, "train_loss": float(np.mean(recent_losses)), "val_loss": val_loss,
                        **{f"val_{h}": x for h, x in parts.items()}})

        # keep the best weights, stop after `patience` checks without improvement
        mark = ""
        if val_loss < best:
            best, best_step, checks_without_improvement, mark = val_loss, step, 0, " *"
            best_state = copy.deepcopy(model.state_dict())
        else:
            checks_without_improvement += 1
        log(f"    step {step:5d}  train {np.mean(recent_losses):.4f}  "
            f"val {val_loss:.4f} ({', '.join(f'{h} {x:.4f}' for h, x in parts.items())})  "
            f"{time.time() - t0:.0f}s{mark}")
        recent_losses = []
        if checks_without_improvement >= tc["patience"]:
            log(f"    early stop: no improvement for {checks_without_improvement} checks")
            break

    model.load_state_dict(best_state)
    return model.eval(), {"best_step": best_step, "best_val_loss": best, "history": history}
