"""

This is the script that scores the predicted sections, by comparing them with the sections drawn by the forester.

A drawn section is found if one of the predicted regions overlaps it with an IoU above 0.5.
The sections that are not found get one of three outcomes:
  split    the section is cut into smaller pieces
  merged   the section is put together with its neighbours
  missed   neither of the two, the region just does not fit well enough

The boundaries are scored on their own. It is checked how many of the predicted boundaries are close to a drawn one,
and how many of the drawn boundaries are found. Close means within 2 cells, about 5 m.
The outer edge of the forest is not counted, as it is given by the user.

Sources:
  - Object metrics at IoU > 0.5 without the void rule: Kerner et al. 2025 (Fields of The World)
  - Nearest-cell distances: scipy.spatial.cKDTree
"""
from __future__ import annotations

import numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.spatial import cKDTree
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

IOU = 0.5
# The main tolerance is 2 cells, about 5 m. 4 cells was too forgiving, as a line through the middle of a narrow section
# could still count as correct.
BOUNDARY_TOLS = (1, 2, 4)            # label cells
OUTCOMES = ("found", "merged", "split", "missed")
SUM_COLS = (
    "sections", "regions", "o_tp", "o_fp", "o_fn", "os_sum", "us_sum", "b_pred", "b_ref",
    *(f"b_{k}_hit_{t}c" for t in BOUNDARY_TOLS for k in ("pred", "ref")),
)


# ---------------- grids -------------------------------------------------------

# The map stretches distances in Denmark, so this finds how big a cell really is in metres.
def cell_metres(transform) -> float:
    a, _, _, _, e, f = tuple(transform)[:6]
    lat = 2 * np.arctan(np.exp(f / 6378137.0)) - np.pi / 2
    return a * np.cos(lat)


# Draws the sections on the grid. Each cell gets the number of its section, or 0 if there is none.
def section_raster(area, out_shape, transform) -> np.ndarray:
    shapes = []
    for i, feature in enumerate(area.sections):
        geom = shape(feature["geometry"])
        if not geom.is_valid:
            geom = make_valid(geom)
        shapes.append((transform_geom("EPSG:4326", "EPSG:3857", mapping(geom)), i + 1))
    return rasterize(shapes, out_shape=out_shape, transform=transform, fill=0, dtype="int32")


# Marks the cells that are inside the forest outline.
def forest_mask(area, out_shape, transform) -> np.ndarray:
    geom = transform_geom("EPSG:4326", "EPSG:3857", mapping(area.outline))
    return rasterize([(geom, 1)], out_shape=out_shape, transform=transform, fill=0, dtype="uint8").astype(bool)


# ---------------- matching ----------------------------------------------------

# Finds the best match for each region in x, measured with IoU.
def best_iou(x, y) -> np.ndarray:
    x = np.asarray(x).ravel().astype(np.int64)
    y = np.asarray(y).ravel().astype(np.int64)
    area_x = np.bincount(x[x > 0], minlength=x.max() + 1)
    area_y = np.bincount(y[y > 0], minlength=y.max() + 1)

    # intersection of every overlapping (x, y) pair
    both = (x > 0) & (y > 0)
    keys, shared_cells = np.unique(x[both] * (y.max() + 1) + y[both], return_counts=True)
    px, py = keys // (y.max() + 1), keys % (y.max() + 1)

    best = np.zeros(len(area_x))
    np.maximum.at(best, px, shared_cells / (area_x[px] + area_y[py] - shared_cells))
    present = np.nonzero(area_x)[0]
    return best[present[present > 0]]


# Combines precision and recall into one score. With a beta below 1, precision counts the most.
def f_beta(p: float, r: float, beta: float) -> float:
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r > 0 else 0.0


# Finds which sections and regions overlap, and by how much.
def _overlaps(lab, gt):
    lab, gt = np.asarray(lab, np.int64), np.asarray(gt, np.int64)
    area_gt = np.bincount(gt.ravel(), minlength=gt.max() + 1)
    area_lab = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    both = (gt > 0) & (lab > 0)
    keys, shared_cells = np.unique(gt[both] * (lab.max() + 1) + lab[both], return_counts=True)
    return keys // (lab.max() + 1), keys % (lab.max() + 1), shared_cells, area_gt, area_lab


# Finds which sections are matched by a region. Above 0.5 IoU a section can only match one region,
# so nothing is counted twice.
def obj_match(lab, gt):
    overlap_section_ids, overlap_region_ids, shared_cells, area_gt, area_lab = _overlaps(lab, gt)
    iou = shared_cells / (area_gt[overlap_section_ids] + area_lab[overlap_region_ids] - shared_cells)
    is_match = iou > IOU
    matched_s, matched_r = (set(overlap_section_ids[is_match].tolist()),
                            set(overlap_region_ids[is_match].tolist()))
    sections, regions = np.unique(gt[gt > 0]), np.unique(lab[lab > 0])
    matches = list(zip(overlap_section_ids[is_match].tolist(), overlap_region_ids[is_match].tolist(),
                       iou[is_match].tolist()))
    unmatched_sections = [x for x in sections.tolist() if x not in matched_s]
    unmatched_regions = [x for x in regions.tolist() if x not in matched_r]
    return matches, unmatched_sections, unmatched_regions


# Finds out what happened to each drawn section: found, split, merged or missed.
def section_outcomes(lab, gt, cell_m: float) -> list[dict]:
    overlap_section_ids, overlap_region_ids, shared_cells, area_gt, area_lab = _overlaps(lab, gt)

    # E per section: the pair with the largest intersection
    order = np.lexsort((-shared_cells, overlap_section_ids))
    largest_overlap_rows = order[np.r_[True, overlap_section_ids[order][1:] != overlap_section_ids[order][:-1]]]
    largest = dict(zip(overlap_section_ids[largest_overlap_rows].tolist(),
                       zip(overlap_region_ids[largest_overlap_rows].tolist(),
                           shared_cells[largest_overlap_rows].tolist())))
    matched = {m[0] for m in obj_match(lab, gt)[0]}

    rows = []
    gt = np.asarray(gt)
    for section_id in np.unique(gt[gt > 0]).tolist():
        region_id, n_shared = largest.get(section_id, (0, 0))
        over = 1 - n_shared / area_gt[section_id]
        under = 1 - n_shared / area_lab[region_id] if region_id else 1.0
        iou = n_shared / (area_gt[section_id] + area_lab[region_id] - n_shared) if region_id else 0.0
        if section_id in matched:
            outcome = "found"
        elif over > 0.5:
            outcome = "split"
        elif under > 0.5:
            outcome = "merged"
        else:
            outcome = "missed"
        rows.append({"section": section_id, "area_ha": round(area_gt[section_id] * cell_m ** 2 / 1e4, 4),
                     "region": region_id, "iou_E": iou, "S_over": over, "S_under": under, "outcome": outcome})
    return rows


# ---------------- boundaries --------------------------------------------------

# Finds the cells that lie on a boundary.
def _internal_edges(labels, valid):
    edges = np.zeros(labels.shape, dtype=bool)
    change_across_cols = (labels[:, 1:] != labels[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    change_across_rows = (labels[1:] != labels[:-1]) & valid[1:] & valid[:-1]
    edges[:, 1:] |= change_across_cols
    edges[:, :-1] |= change_across_cols
    edges[1:] |= change_across_rows
    edges[:-1] |= change_across_rows
    return edges


# Counts how many of the predicted boundaries are close to a drawn one, and the other way around.
def boundary_counts(lab, gt) -> dict:
    inside = gt > 0
    pred_edges = _internal_edges(lab, inside & (lab > 0))
    ref_edges = _internal_edges(gt, inside)
    out = {"b_pred": int(pred_edges.sum()), "b_ref": int(ref_edges.sum())}

    if pred_edges.any() and ref_edges.any():
        pred_cells, drawn_cells = np.argwhere(pred_edges), np.argwhere(ref_edges)
        # each predicted boundary cell: distance to the nearest reference cell
        d_pred = cKDTree(drawn_cells).query(pred_cells)[0]
        d_ref = cKDTree(pred_cells).query(drawn_cells)[0]
    else:
        d_pred = d_ref = np.array([])

    for t in BOUNDARY_TOLS:
        out[f"b_pred_hit_{t}c"] = int((d_pred <= t).sum())
        out[f"b_ref_hit_{t}c"] = int((d_ref <= t).sum())
    return out


# ---------------- per forest and pooled ---------------------------------------

# Collects all the counts for one forest.
def forest_counts(lab, gt, cell_m: float) -> tuple[dict, list[dict]]:
    lab, gt = np.asarray(lab, np.int32), np.asarray(gt, np.int32)
    matches, fn, fp = obj_match(lab, gt)
    sections = section_outcomes(lab, gt, cell_m)
    counts = {
        "sections": len(sections),
        "regions": int(len(np.unique(lab[lab > 0]))),
        "o_tp": len(matches),
        "o_fp": len(fp),
        "o_fn": len(fn),
        "os_sum": float(sum(r["S_over"] for r in sections)),
        "us_sum": float(sum(r["S_under"] for r in sections)),
        **boundary_counts(lab, gt),
    }
    counts.update({o: sum(r["outcome"] == o for r in sections) for o in OUTCOMES})
    return counts, sections


# Calculates the scores from the counts.
def scores(c: dict) -> dict:
    tp, fp, fn = c["o_tp"], c["o_fp"], c["o_fn"]
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    out = {
        "P": p,
        "R": r,
        "F1": 2 * p * r / (p + r) if p + r else 0.0,
        "S_over": c["os_sum"] / c["sections"] if c["sections"] else np.nan,
        "S_under": c["us_sum"] / c["sections"] if c["sections"] else np.nan,
    }
    for t in BOUNDARY_TOLS:
        out[f"BP_{t}"] = c[f"b_pred_hit_{t}c"] / c["b_pred"] if c["b_pred"] else np.nan
        out[f"BR_{t}"] = c[f"b_ref_hit_{t}c"] / c["b_ref"] if c["b_ref"] else np.nan
    return out


# Adds up the counts from several forests before calculating the scores.
# This way a large forest counts more than a tiny one.
def pool(rows: list[dict]) -> dict:
    c = {k: sum(r[k] for r in rows) for k in SUM_COLS + OUTCOMES}
    return {**c, **scores(c)}


# Makes the line with the main scores that is printed.
def summary(r: dict) -> str:
    return (f"P {r['P']:.2f}  R {r['R']:.2f}  F1 {r['F1']:.2f}  BP2 {r['BP_2']:.2f}  BR2 {r['BR_2']:.2f}  "
            f"S_over {r['S_over']:.2f}  S_under {r['S_under']:.2f}  "
            f"{r['regions']} regions / {r['sections']} sections")
