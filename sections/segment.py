"""

This is the script that turns the two maps from the decoder into forest sections. It is the main part of StandEdge.

It is done in four steps:
  1. Predict    The decoder predicts the boundary map and the distance map for the whole forest.
  2. Markers    The peaks of the distance map are used as markers, hopefully one in the middle of each section.
  3. Watershed  The markers grow until they meet each other, which gives the boundaries.
  4. Merge      Regions that are too small are merged into a neighbour.

There are two settings: h, which is how much a peak has to stand out to count, and the smallest allowed area.
Different values are tried on the validation forests, and the best ones are used.

The hierarchical watershed is another way of doing it that only uses the boundary map. It is kept as commented-out code.

Sources:
  - h-maxima markers: Lotufo et al. 2023, Sec. 6.3.4.4-6.3.4.6; skimage.morphology reconstruction and
    local_maxima
  - Seeded watershed: Beucher & Meyer 1993; skimage.segmentation.watershed
  - Hierarchical watershed: Waldner et al. 2021 (DECODE), https://doi.org/10.3390/rs13112197; the Higra library
    (Perret et al. 2019), hg.watershed_hierarchy_by_dynamics
"""
from __future__ import annotations

# import higra as hg   # hierarchical watershed
import numpy as np
import torch
from skimage.measure import label as connected_components
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import relabel_sequential, watershed

from sections.dataset import SUB
from sections.evaluate import best_iou, f_beta
from sections.dino_extractor import window


# ---------------- inference ---------------------------------------------------

# Finds where the tiles start along one side of the forest. The last tile always ends at the edge.
def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


# Runs the decoder on the whole forest, one tile at a time. The tiles overlap and are blended together,
# in the same way as the DINOv3 features.
@torch.no_grad()
def predict_maps(model, grid, device, tile=64, stride=32, batch=8) -> dict[str, np.ndarray]:
    model.eval()
    h, w, c = grid.shape
    H, W = max(h, tile), max(w, tile)       # forests smaller than a tile are zero-padded

    blend_window = torch.from_numpy(window(SUB * tile)).to(device)
    weighted_sum = {k: torch.zeros((SUB * H, SUB * W), device=device) for k in model.config["heads"]}
    weight_sum = torch.zeros((SUB * H, SUB * W), device=device)

    positions = [(r, q) for r in tile_starts(H, tile, stride) for q in tile_starts(W, tile, stride)]
    for i in range(0, len(positions), batch):
        chunk = positions[i:i + batch]

        # feature tiles of this batch
        x = torch.zeros((len(chunk), c, tile, tile), device=device)
        for k, (r, q) in enumerate(chunk):
            tile_features = np.asarray(grid[r:min(r + tile, h), q:min(q + tile, w)], dtype=np.float32)
            x[k, :, :tile_features.shape[0], :tile_features.shape[1]] = (
                torch.from_numpy(tile_features.transpose(2, 0, 1)).to(device))

        # windowed sum of the predictions
        out = model(x)
        for k, (r, q) in enumerate(chunk):
            sl = np.s_[SUB * r:SUB * (r + tile), SUB * q:SUB * (q + tile)]
            for name, logits in out.items():
                weighted_sum[name][sl] += torch.sigmoid(logits[k].float()) * blend_window
            weight_sum[sl] += blend_window

    return {k: (v / weight_sum)[:SUB * h, :SUB * w].cpu().numpy() for k, v in weighted_sum.items()}


# Stores the maps as whole numbers from 0 to 255 to save space. The settings are tuned on these values.
def quantise(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: (np.clip(x, 0, 1) * 255).astype(np.uint8) for k, x in maps.items()}


# ---------------- StandEdge ---------------------------------------------------

# Finds the markers, hopefully one in the middle of each section. Small bumps are flattened first, so they don't
# get a marker of their own.
# Only the distance map is used, so that a mistake in the boundary map can't remove a marker.
# skimage has its own h_maxima, but it sometimes gave several markers for the same peak.
def hmax_markers(f_u8: np.ndarray, h_levels: int, mask: np.ndarray) -> np.ndarray:
    f = f_u8.astype(np.int16)
    filtered_distance = reconstruction(np.maximum(f - h_levels, 0), f, method="dilation")
    if filtered_distance.max() <= 0:
        return np.zeros(f.shape, np.int32)
    tops = (local_maxima(filtered_distance, connectivity=2, allow_borders=True).astype(bool)
            & mask & (filtered_distance > 0))
    return connected_components(tops, connectivity=2)


# The watershed. The markers grow until they meet, which is mostly where the decoder sees a boundary.
# An area without a marker only becomes its own region if it is not connected to the rest.
def standedge_regions(maps_u8: dict[str, np.ndarray], mask: np.ndarray, h: float) -> np.ndarray:
    dist = np.where(mask, maps_u8["distance"], 0).astype(np.uint8)
    boundary = maps_u8["boundary"].astype(np.float32) / 255
    markers = hmax_markers(dist, max(1, int(round(h * 255))), mask)
    labels = watershed(boundary, markers=markers, mask=mask)

    # areas without a marker that are not connected to the rest
    unreached = mask & (labels == 0)
    if unreached.any():
        new_regions = connected_components(unreached, connectivity=1)
        labels[unreached] = new_regions[unreached] + labels.max()
    return labels.astype(np.int32)


# Merges regions that are too small into the neighbour they share the longest border with.
# The smallest region is merged first.
# The longest border was chosen because it is simple. The maps don't show which regions look alike.
def merge_small(labels: np.ndarray, min_cells: float) -> np.ndarray:
    n = int(labels.max())
    counts = np.bincount(labels[labels > 0].ravel(), minlength=n + 1).astype(np.float64)

    # shared border length of every pair of neighbouring regions
    keys = []
    for a, b in ((labels[:, 1:], labels[:, :-1]), (labels[1:], labels[:-1])):
        is_border = (a != b) & (a > 0) & (b > 0)
        keys.append(np.minimum(a[is_border], b[is_border]).astype(np.int64) * (n + 1)
                    + np.maximum(a[is_border], b[is_border]))
    keys, length = np.unique(np.concatenate(keys), return_counts=True)
    border = {(int(k // (n + 1)), int(k % (n + 1))): float(c) for k, c in zip(keys, length)}

    neighbours = {i: set() for i in range(1, n + 1) if counts[i] > 0}
    for a, b in border:
        neighbours[a].add(b)
        neighbours[b].add(a)
    parent = np.arange(n + 1)

    def absorb(a, b):
        """Region b into region a; b's borders move to a."""
        counts[a] += counts[b]
        parent[b] = a
        for c in neighbours.pop(b):
            neighbours[c].discard(b)
            moved = border.pop((min(b, c), max(b, c)))
            if c == a:
                continue
            key = (min(a, c), max(a, c))
            border[key] = border.get(key, 0.0) + moved
            neighbours[c].add(a)
            neighbours[a].add(c)
        neighbours[a].discard(b)

    small = sorted((r for r in neighbours if counts[r] < min_cells), key=lambda r: counts[r])
    for r in small:
        if r not in neighbours or counts[r] >= min_cells or not neighbours[r]:
            continue   # already absorbed, grown big enough, or isolated
        longest = max(neighbours[r], key=lambda c: border[(min(r, c), max(r, c))])
        absorb(longest, r)

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    remap = np.array([0] + [root(i) for i in range(1, n + 1)])
    return relabel_sequential(remap[labels])[0]


# ---------------- hierarchical watershed (commented out) ------------------------
# To use it: uncomment this block, `import higra` above, the line in segment(), post.tb in config.toml and the
# hierarchical watershed lines in sections/__main__.py (fold) and analysis/ (common.py, results.py); add higra to requirements.
#
# def hierarchy(maps_u8: dict[str, np.ndarray], mask: np.ndarray):
#     """(tree, altitudes): the watershed hierarchy by dynamics of the boundary map (1 outside the outline)."""
#     boundary = maps_u8["boundary"].astype(np.float32) / 255
#     b = np.where(mask, boundary, 1.0).astype(np.float64)
#     graph = hg.get_4_adjacency_graph(b.shape)
#     weights = hg.weight_graph(graph, b, hg.WeightFunction.mean)
#     return hg.watershed_hierarchy_by_dynamics(graph, weights)
#
#
# def hierarchical_cut(tree, altitudes, mask: np.ndarray, tb: float) -> np.ndarray:
#     """The hierarchical watershed before the small-region step: the hierarchy cut at tb, split into connected parts."""
#     labels = hg.labelisation_horizontal_cut_from_threshold(tree, altitudes, tb).astype(np.int64) + 1
#     return connected_components(np.where(mask, labels, 0), background=0, connectivity=1).astype(np.int32)
#
#
# def tune_hierarchical(val_items, cfg: dict, log=print) -> tuple[dict, list[dict]]:
#     """As tune(), for the cut level tb of the hierarchical watershed."""
#     pc = cfg["post"]
#     trees = [hierarchy(maps, mask) for maps, mask, _, _ in val_items]
#     rows = []
#     for tb in pc["tb"]:
#         base = [hierarchical_cut(*tree, mask, tb) for tree, (_, mask, _, _) in zip(trees, val_items)]
#         for min_ha in pc["min_area_ha"]:
#             counts = [quick_counts(merge_small(lab, min_ha * 10_000 / cell_m ** 2), gt, pc["iou"])
#                       for lab, (_, _, gt, cell_m) in zip(base, val_items)]
#             p, r, f = pooled_prf(counts, pc["beta"])
#             rows.append({"tb": tb, "min_area_ha": min_ha, "precision": p, "recall": r, "f_beta": f,
#                          "n_pred": sum(c[3] for c in counts)})
#     best = max(rows, key=lambda r: r["f_beta"])
#     log(f"    hierarchical watershed: tb {best['tb']}, min area {best['min_area_ha']} ha: F{pc['beta']} {best['f_beta']:.3f}")
#     return {"tb": best["tb"], "min_area_ha": best["min_area_ha"]}, rows


# ---------------- final labels ------------------------------------------------

# The whole way from the predicted maps to the final regions.
def segment(maps_u8: dict[str, np.ndarray], mask: np.ndarray, cell_m: float, params: dict) -> np.ndarray:
    labels = standedge_regions(maps_u8, mask, params["h"])
    # if "tb" in params:   # hierarchical watershed
    #     labels = hierarchical_cut(*hierarchy(maps_u8, mask), mask, params["tb"])
    if not params["min_area_ha"]:
        return labels
    return merge_small(labels, params["min_area_ha"] * 10_000 / cell_m ** 2)


# ---------------- tuning on validation ----------------------------------------

# Counts how many sections are found. Only used when choosing the settings.
def quick_counts(labels, gt, iou: float) -> tuple[int, int, int, int]:
    best = best_iou(gt, labels)
    best_pred = best_iou(np.where(gt > 0, labels, 0), gt)
    return int((best > iou).sum()), len(best), int((best_pred > iou).sum()), len(best_pred)


# Precision, recall and F-score over all validation pieces together.
def pooled_prf(counts, beta: float) -> tuple[float, float, float]:
    hits, n_real, pred_hits, n_pred = (sum(c[i] for c in counts) for i in range(4))
    precision = pred_hits / max(n_pred, 1)
    recall = hits / max(n_real, 1)
    return precision, recall, f_beta(precision, recall, beta)


# Tries all the settings on the validation forests and picks the best one.
# F0.5 is used, as it is more important that the predicted sections are right than that all of them are found.
def tune(val_items, cfg: dict, log=print) -> tuple[dict, list[dict]]:
    pc = cfg["post"]
    rows = []
    for h in pc["h"]:
        unmerged_labels = [standedge_regions(maps, mask, h) for maps, mask, _, _ in val_items]
        for min_ha in pc["min_area_ha"]:
            counts = [quick_counts(merge_small(lab, min_ha * 10_000 / cell_m ** 2), gt, pc["iou"])
                      for lab, (_, _, gt, cell_m) in zip(unmerged_labels, val_items)]
            p, r, f = pooled_prf(counts, pc["beta"])
            rows.append({"h": h, "min_area_ha": min_ha, "precision": p, "recall": r, "f_beta": f,
                         "n_pred": sum(c[3] for c in counts)})

    best = max(rows, key=lambda r: r["f_beta"])   # max() keeps the first of equal rows
    log(f"    StandEdge: h {best['h']}, min area {best['min_area_ha']} ha: P {best['precision']:.3f} "
        f"R {best['recall']:.3f} F{pc['beta']} {best['f_beta']:.3f}, {best['n_pred']} regions")
    return {"h": best["h"], "min_area_ha": best["min_area_ha"]}, rows
