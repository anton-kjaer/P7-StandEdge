"""

This is the script that calculates the results from the saved runs. Nothing is trained here.

The results are in three parts, and each gets its own folder of CSV files in out/results/:
  final      the final model, tested on Hinge, Gammelskov and Rosenborg
  folds      the four development folds, also with canopy height as an extra input
  more-data  the model trained with two extra forests, Gammelskov and Lystskoven

The difference between StandEdge and the baseline is tested with a bootstrap. The forest is divided into blocks of
about 200 m, and 10,000 times a random set of blocks is drawn, where the same block can be drawn more than once.
The F1 scores are calculated each time, which shows how much the difference depends on the exact forest it was tested on.
The interval that holds 95% of the differences is saved. Blocks are used instead of single sections, as sections
close to each other are often alike.

Sources:
  - Block bootstrap: Hastie, Tibshirani & Friedman 2009 (resampling), applied to spatial blocks
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import distance_transform_edt

from analysis.common import (METHODS, BaselineInputs, Saved, all_areas, estate_name, load_run, method_labels,
                             out_dir, run_settings)
from sections.data import NON_FOREST
from sections.dataset import polygonal
from sections.evaluate import _internal_edges, forest_counts, obj_match, pool
from sections.polygons import to_geojson, validate

BOUNDARY_TYPES = ("same", "different", "non_forest")


# ---------------- scoring -----------------------------------------------------

# Scores all methods on all test forests. Returns one table for the forests and one for the single sections.
def score(run: str, cfg: dict, items: list[Saved], labels: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, sections = [], []
    for item in items:
        for method, lab in labels[item.stem].items():
            counts, secs = forest_counts(lab, item.gt, item.cell_m)
            rows.append({"run": run, "estate": estate_name(cfg, item.area_id), "area_id": item.area_id,
                         "method": method, "cell_m": item.cell_m, **counts})
            sections += [{"run": run, "area_id": item.area_id, "method": method, **s} for s in secs]
    return pd.DataFrame(rows), pd.DataFrame(sections)


# Adds the forests from the same estate together and calculates the scores.
def pooled(forests: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, est, method), g in forests.groupby(["run", "estate", "method"], sort=False):
        rows.append({"run": run, "estate": est, "method": method, "forests": len(g),
                     **pool(g.to_dict("records"))})
    return pd.DataFrame(rows)


# ---------------- bootstrap ---------------------------------------------------

# Finds the block that each section or region mostly lies in, so it is only counted once.
def _majority_block(labels, blocks, n_blocks):
    sel = labels > 0
    lab, blk = labels[sel].astype(np.int64), blocks[sel].astype(np.int64)
    joint = np.bincount(lab * n_blocks + blk, minlength=(int(lab.max()) + 1) * n_blocks).reshape(-1, n_blocks)
    return joint.argmax(1), joint.sum(1) > 0


# Counts the correct regions, wrong regions and missed sections in each block.
def block_counts(lab, gt, blocks, n_blocks) -> np.ndarray:
    out = np.zeros((n_blocks, 3))
    matches, missed, wrong = obj_match(lab, gt)
    section_block, _ = _majority_block(gt, blocks, n_blocks)
    inside = np.where(gt > 0, lab, 0)
    region_block, has_inside = _majority_block(inside, blocks, n_blocks)

    for s, _, _ in matches:
        out[section_block[s], 0] += 1
    for s in missed:
        out[section_block[s], 2] += 1
    # a region with no cell inside the drawn sections goes to the block of its nearest drawn cell
    if any(not (r < len(has_inside) and has_inside[r]) for r in wrong):
        idx = distance_transform_edt(gt == 0, return_distances=False, return_indices=True)
        nearest_block, _ = _majority_block(np.asarray(lab, np.int64), blocks[idx[0], idx[1]], n_blocks)
    for r in wrong:
        out[region_block[r] if r < len(has_inside) and has_inside[r] else nearest_block[r], 1] += 1
    return out


# Calculates F1 from the counts.
def f1_of(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 2 * c[..., 0] + c[..., 1] + c[..., 2]
        return np.where(d > 0, 2 * c[..., 0] / d, np.nan)


# The bootstrap. The same random blocks are used for both methods, so the difference between them is fair.
# Blocks are only drawn within their own forest.
# The blocks are 200 m, so they are larger than most sections and neighbours that are merged often lie in the same block.
# Larger blocks would leave too few to draw from, as Hinge only has 20.
def bootstrap_f1(cfg: dict, items: list[Saved], labels: dict, pairs) -> pd.DataFrame:
    ac = cfg["analysis"]
    methods = sorted({m for p in pairs for m in p})
    counts, strata = {m: [] for m in methods}, []
    for item in items:
        side = max(1, int(round(ac["block_m"] / item.cell_m)))
        rr, cc = np.indices(item.gt.shape)
        block_ids = (rr // side) * (-(-item.gt.shape[1] // side)) + cc // side
        used = np.unique(block_ids[item.gt > 0])
        remap = np.full(block_ids.max() + 1, -1)
        remap[used] = np.arange(len(used))
        blocks = np.where(item.gt > 0, remap[block_ids], 0)
        for m in methods:
            counts[m].append(block_counts(labels[item.stem][m], item.gt, blocks, len(used)))
        strata += [item.stem] * len(used)
    counts = {m: np.concatenate(v) for m, v in counts.items()}
    strata = np.array(strata)

    # one draw of whole blocks per forest, shared by every method
    rng = np.random.default_rng(ac["seed"])
    weights = np.zeros((ac["n_boot"], len(strata)))
    for s in np.unique(strata):
        idx = np.nonzero(strata == s)[0]
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=ac["n_boot"])

    forest_groups = [(estate_name(cfg, it.area_id), strata == it.stem) for it in items]
    if len(items) > 1:
        forest_groups.append(("pooled", np.ones(len(strata), bool)))
    rows = []
    for name, in_group in forest_groups:
        boot = {m: f1_of(weights[:, in_group] @ c[in_group]) for m, c in counts.items()}
        point = {m: float(f1_of(c[in_group].sum(0))) for m, c in counts.items()}
        for meth, base in pairs:
            diff = boot[meth] - boot[base]
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            rows.append({"set": name, "method": meth, "baseline": base, "blocks": int(in_group.sum()),
                         "method_F1": point[meth], "baseline_F1": point[base], "diff": point[meth] - point[base],
                         "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                         "empty_resamples": int(np.isnan(diff).sum())})
    return pd.DataFrame(rows)


# ---------------- boundary recall by type -------------------------------------

# Divides the drawn boundaries into three types, and finds how many of each are found: between two stands with the
# same species, between two different species, and next to something that is not forest.
def boundary_types(item: Saved, labels: dict, tol: int) -> list[dict]:
    gt = item.gt
    props = [s.get("properties", {}) for s in item.area.sections]
    species = [p.get("mainSpecies") or None for p in props]
    forest = np.array([False] + [bool(s) and s not in NON_FOREST for s in species])
    codes, _ = pd.factorize(pd.Series(species))
    species_code = np.concatenate([[-1], codes])

    kinds = {k: np.zeros(gt.shape, bool) for k in BOUNDARY_TYPES}
    for a, b, ia, ib in ((gt[:, 1:], gt[:, :-1], np.s_[:, 1:], np.s_[:, :-1]),
                         (gt[1:], gt[:-1], np.s_[1:], np.s_[:-1])):
        change = (a != b) & (a > 0) & (b > 0)
        both = forest[a] & forest[b]
        sel = {"same": change & both & (species_code[a] == species_code[b]),
               "different": change & both & (species_code[a] != species_code[b]),
               "non_forest": change & (forest[a] != forest[b])}
        for k, m in sel.items():
            kinds[k][ia] |= m
            kinds[k][ib] |= m

    drawn = _internal_edges(gt, gt > 0)
    rows = []
    for method, lab in labels.items():
        pred = _internal_edges(lab, (gt > 0) & (lab > 0))
        near = distance_transform_edt(~pred) <= tol
        row = {"area_id": item.area_id, "method": method,
               "cells_all": int(drawn.sum()), "found_all": int((drawn & near).sum())}
        for k, m in kinds.items():
            row[f"cells_{k}"], row[f"found_{k}"] = int(m.sum()), int((m & near).sum())
        rows.append(row)
    return rows


# ---------------- runs --------------------------------------------------------

# Makes the final regions for each forest with each method.
def labels_for(items, settings, inputs, methods, log) -> dict:
    out = {}
    for item in items:
        log(f"  labels: {item.area.name[:40]}")
        out[item.stem] = method_labels(item, settings, inputs, methods)
    return out


# Results for the final model.
def run_final(cfg: dict, log=print) -> dict:
    ac = cfg["analysis"]
    val, test = load_run(cfg, "final", _areas(cfg))
    inputs = BaselineInputs(cfg, log)
    settings = run_settings(cfg, "final", val, inputs, log)
    labels = labels_for(test, settings, inputs, METHODS, log)

    forests, sections = score("final", cfg, test, labels)
    res = {"forests": forests, "sections": sections, "pooled": pooled(forests)}

    # boundary recall by type of boundary
    types = [r | {"estate": estate_name(cfg, it.area_id)} for it in test
             for r in boundary_types(it, labels[it.stem], ac["boundary_tol"])]
    res["boundary_types"] = pd.DataFrame(types)
    bt = res["boundary_types"].groupby(["estate", "method"], sort=False).sum(numeric_only=True)
    for k in BOUNDARY_TYPES:   # recall per type, and its share of all boundaries
        bt[f"recall_{k}"], bt[f"share_{k}"] = bt[f"found_{k}"] / bt[f"cells_{k}"], bt[f"cells_{k}"] / bt["cells_all"]
    res["boundary_types_pooled"] = bt.reset_index()

    # outline coverage of StandEdge's polygons
    cover = []
    for it in test:
        outline = polygonal(shapely.make_valid(it.area.outline))
        fc = to_geojson(labels[it.stem]["standedge"], 1, it.transform, outline)
        cover.append({"estate": estate_name(cfg, it.area_id), **validate(fc, outline)})
    res["polygons"] = pd.DataFrame(cover)

    # bootstrap: Gammelskov and Hinge together, Rosenborg (data.extra_dir) on its own
    pairs = [("standedge", "baseline")]   # also: ("hierarchical_watershed", ...), (..., "baseline_canopy")
    groups = sorted({it.group for it in test})
    res["bootstrap"] = pd.concat([bootstrap_f1(cfg, [it for it in test if it.group == g], labels, pairs)
                                  for g in groups], ignore_index=True)
    return res


# Results for the four development folds, with and without canopy height.
def run_folds(cfg: dict, log=print) -> dict:
    ac = cfg["analysis"]
    areas = _areas(cfg)
    inputs = BaselineInputs(cfg, log)
    all_forests = []
    for fold, estate_id in ac["folds"].items():
        log(f"fold {fold}")
        val, test = load_run(cfg, estate_id, areas)
        settings = run_settings(cfg, estate_id, val, inputs, log)
        labels = labels_for(test, settings, inputs, METHODS, log)
        all_forests.append(score("folds", cfg, test, labels)[0])

        # the same fold with canopy height as an extra input of the decoder (StandEdge only)
        val_h, test_h = load_run(cfg, f"{estate_id}_height", areas)
        settings_h = run_settings(cfg, f"{estate_id}_height", val_h, None, log)
        labels_h = labels_for(test_h, settings_h, None, ("standedge",), log)
        f_h = score("folds", cfg, test_h, labels_h)[0]
        all_forests.append(f_h.assign(method="standedge_height"))
    forests = pd.concat(all_forests, ignore_index=True)
    return {"forests": forests, "pooled": pooled(forests)}


# Results for the model trained with more data.
def run_more_data(cfg: dict, log=print) -> dict:
    val, test = load_run(cfg, "more_data", _areas(cfg))
    settings = run_settings(cfg, "more_data", val, None, log)
    labels = labels_for(test, settings, None, ("standedge",), log)   # also "hierarchical_watershed"
    forests = score("more-data", cfg, test, labels)[0]
    return {"forests": forests, "pooled": pooled(forests)}


_AREAS = {}


# Loads all forests once, so the three parts can share them.
def _areas(cfg: dict) -> dict:
    if not _AREAS:
        _AREAS.update(all_areas(cfg))
    return _AREAS


# Runs all three parts and saves the tables as CSV files.
def main(cfg: dict, log=print):
    for run, fn in (("final", run_final), ("folds", run_folds), ("more-data", run_more_data)):
        log(f"=== results: {run}")
        out = out_dir(cfg, "results", run)
        for name, df in fn(cfg, log).items():
            df.to_csv(out / f"{name}.csv", index=False)
