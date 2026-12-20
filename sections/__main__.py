"""

This is the script that connects all the others. It is run from the main folder with: python -m sections <command>

There are three commands:

  fetch     Downloads the orthophoto and calculates the DINOv3 features for the forests. What already exists is skipped.
              python -m sections fetch
              python -m sections fetch --area <forest id>

  fold      Trains the decoder, chooses the settings on the validation forests and scores the test forests.
            Either with one estate held out, or as the final test on Hinge, Gammelskov and Rosenborg.
              python -m sections fold --test-estate <estate id>
              python -m sections fold --final

  predict   Finds the sections in one forest with a trained model, and saves them as a GeoJSON file.
              python -m sections predict --checkpoint <model.pt> --area <forest id> --out <file.geojson>
            h and the minimum area are read from the model, or can be given with --h 0.2 --min-area-ha 0.1

All settings are in config.toml, and can be changed for a single run with --set section.key=value.
Everything from a fold is saved in out/runs/<fold>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from affine import Affine

from sections import baselines, data, dino_extractor, imagery  # , heights: canopy height (commented out)
from sections.dataset import Forest, fold_sets, make_split
from sections.evaluate import cell_metres, forest_counts, pool, scores, section_raster, summary
from sections.decoder import load_model, save_model
from sections.polygons import to_geojson, validate
from sections.segment import predict_maps, quantise, segment, tune
from sections.train import train_model

# ---------------- helpers -----------------------------------------------------

# Reads config.toml, and any settings that are changed with --set.
def load_config(path, overrides=()) -> dict:
    cfg = tomllib.loads(Path(path).read_text())
    for o in overrides:
        key, value = o.split("=", 1)
        section, name = key.split(".")
        try:
            cfg[section][name] = json.loads(value)
        except json.JSONDecodeError:
            cfg[section][name] = value
    return cfg


# Uses the GPU if there is one.
def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Where the orthophoto of a forest is saved.
def _mosaic_path(cfg, area_id) -> Path:
    return Path(cfg["data"]["mosaics"].format(run=cfg["data"]["run"], area=area_id))


# Where the DINOv3 features of a forest are saved.
def _feature_path(cfg, area_id) -> Path:
    return Path(cfg["data"]["features"].format(run=cfg["data"]["run"], area=area_id))


# All forests, including the extra test forest Rosenborg.
def all_areas(cfg: dict) -> list:
    return data.load_areas(cfg["data"]["local_dir"]) + data.load_areas(cfg["data"]["extra_dir"])


# Loads the forests that are ready to use. Forests without features and the excluded ones are left out.
def load_forests(cfg: dict, local_dir=None, log=print) -> list[Forest]:
    d = cfg["data"]
    exclude = set(d.get("exclude_areas", []))
    areas = data.load_areas(local_dir or d["local_dir"])
    unknown = exclude - {a.id for a in areas}
    if unknown and local_dir is None:
        raise SystemExit(f"data.exclude_areas: unknown area ids {sorted(unknown)}")
    if exclude:
        log(f"data.exclude_areas: {len(exclude)} forests left out of training, validation and scoring")

    forests, missing = [], []
    for a in areas:
        if a.id in exclude:
            continue
        if _feature_path(cfg, a.id).exists():
            forests.append(Forest(a, cfg))
        else:
            missing.append(a.id)
    if missing:
        log(f"WARNING: no features for {len(missing)} forests, left out: {', '.join(missing)} (run `fetch`)")
    return forests


# Saves a table as a CSV file.
def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Saves the predicted maps, so the results can be calculated again without the model.
def _save_maps(path, maps_u8, mask, transform, **extra):
    np.savez_compressed(path, mask=mask, transform=np.array(tuple(transform)[:6]), crs="EPSG:3857",
                        **extra, **maps_u8)


# ---------------- fetch -------------------------------------------------------

# Downloads the orthophoto and calculates the features for one forest, if they are missing.
def fetch_area(area, cfg: dict, device, backbone=None, log=print):
    d = cfg["data"]
    mosaic_path, feature_path = _mosaic_path(cfg, area.id), _feature_path(cfg, area.id)

    if not mosaic_path.exists():
        log(f"{area.name}: fetching the orthophoto mosaic")
        imagery.save_mosaic(mosaic_path, area.bbox, log=log)

    if not feature_path.exists():
        if backbone is None:
            backbone = dino_extractor.load_backbone(d["backbone_dir"], device)
        rgb = np.load(mosaic_path)["rgb"]
        log(f"{area.name}: DINOv3 features of {rgb.shape[1]}x{rgb.shape[0]} px on {device}")
        dino_extractor.extract_to_file(rgb, feature_path, *backbone, tile_px=d["tile_px"], stride_px=d["stride_px"],
                                       batch_size=cfg["infer"]["feature_batch"])

    # canopy height, only for the commented-out baseline / decoder with height:
    # if not heights.fine_path(cfg, area.id).exists():
    #     log(f"{area.name}: canopy height")
    #     heights.canopy_height(Forest(area, cfg), cfg, log=log)
    return backbone


# The fetch command.
def cmd_fetch(args, cfg: dict):
    areas = all_areas(cfg)
    if args.area:
        areas = [a for a in areas if a.id in set(args.area)]
        if len(areas) != len(set(args.area)):
            raise SystemExit("unknown area id")
    backbone = None
    for a in areas:
        backbone = fetch_area(a, cfg, torch.device(args.device), backbone)


# ---------------- fold --------------------------------------------------------

# The fold command. Goes through the whole process: split, training, choosing the settings and scoring.
def cmd_fold(args, cfg: dict):
    if bool(args.final) == bool(args.test_estate):
        raise SystemExit("give either --test-estate <id> or --final")
    device = _device()
    forests = load_forests(cfg)
    test, trainval, fold = fold_sets(forests, cfg, args.test_estate or (), args.final)
    if args.final:
        test += load_forests(cfg, cfg["data"]["extra_dir"])   # Rosenborg: only scored, never trained on
    out = Path(cfg["paths"]["out"]) / "runs" / fold
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "fold.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log(f"=== fold {fold}  device {device}  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    t0 = time.time()
    for f in test + trainval:
        f.labels   # build the targets once, up front
    log(f"{len(forests)} forests: {len(test)} test, {len(trainval)} train/val")

    # split and train -----------------------------------------------------
    train_p, val_p = make_split(trainval, cfg, cfg["train"]["seed"])
    split = {"test": [f.area.id for f in test], "train": [p.describe() for p in train_p],
             "val": [p.describe() for p in val_p]}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    log(f"split: {len(train_p)} train pieces, {len(val_p)} validation pieces")

    model, info = train_model(train_p, val_p, cfg, device, log)
    (out / "train_history.json").write_text(json.dumps(info, indent=2))

    infer, cache = cfg["infer"], {}

    def maps_for(f):
        if f.area.id not in cache:
            cache[f.area.id] = quantise(predict_maps(model, f.grid, device, infer["tile"], infer["stride"]))
        return cache[f.area.id]

    # tune StandEdge on validation ----------------------------------------
    log("  tuning StandEdge on validation")
    (out / "maps").mkdir(exist_ok=True)
    val_items = []
    for i, p in enumerate(val_p):
        maps = {k: v[p.label_window] for k, v in maps_for(p.forest).items()}
        t = p.fwd * Affine.scale(p.forest.label_px)
        gt = section_raster(p.forest.area, maps["boundary"].shape, t)
        val_items.append((maps, p.forest.mask[p.label_window], gt, cell_metres(t)))
        _save_maps(out / "maps" / f"val{i:02d}_{p.forest.area.id}.npz", maps, p.forest.mask[p.label_window], t,
                   gt=gt.astype(np.int32))
    post, rows = tune(val_items, cfg, log)
    _write_csv(out / "tuning.csv", rows)
    # post_hw, rows_hw = tune_hierarchical(val_items, cfg, log)   # hierarchical watershed
    # _write_csv(out / "tuning_hierarchical.csv", rows_hw)
    meta = {"fold": fold, "post": post, **{k: v for k, v in info.items() if k != "history"}}
    save_model(out / "model.pt", model.cpu(), cfg, meta)
    model.to(device)

    # tune the baseline on validation ------------------------------------
    settings = {"standedge": post}   # hierarchical watershed: , "hierarchical_watershed": post_hw
    if not args.no_baselines:
        log("  tuning the baseline on validation")
        proj = baselines.fit_projection(cfg, log)
        # the baseline with canopy height: pass height_of(p.forest)[p.label_window] and height_of(f) instead of None
        # def height_of(f):
        #     return heights.canopy_height(f, cfg, log=log)

        val_baseline = []
        for p, (_, mask, gt, cell_m) in zip(val_p, val_items):
            grid = p.forest.grid[p.r0:p.r1, p.c0:p.c1]
            val_baseline.append((baselines.Baseline(grid, mask, None, cell_m, proj), gt))
        baseline_settings, baseline_rows = baselines.tune(val_baseline, cfg, log)
        _write_csv(out / "tuning_baselines.csv", baseline_rows)
        settings.update(baseline_settings)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))

    # score the test forests ----------------------------------------------
    log("  scoring the test forests")
    (out / "geojson").mkdir(exist_ok=True)
    results, sections, validity = [], [], []
    for f in test:
        maps = maps_for(f)
        labels = {"standedge": segment(maps, f.mask, f.cell_m, post)}
        # labels["hierarchical_watershed"] = segment(maps, f.mask, f.cell_m, post_hw)
        if not args.no_baselines:
            u = baselines.Baseline(f.grid, f.mask, None, f.cell_m, proj)
            labels.update({m: u.segment(settings[m]) for m in settings if m not in ("standedge", "hierarchical_watershed")})

        gt = section_raster(f.area, f.mask.shape, f.t_label)
        for method, lab in labels.items():
            counts, secs = forest_counts(lab, gt, f.cell_m)
            results.append({"fold": fold, "method": method, "forest": f.area.name, "area_id": f.area.id,
                            "estate": data.estate(f.area.id), **counts, **scores(counts)})
            sections += [{"fold": fold, "method": method, "area_id": f.area.id, **s} for s in secs]

        # StandEdge as polygons, clipped to the user's outline (not the closed one)
        fc = to_geojson(labels["standedge"], f.label_px, f.fwd, f.drawn_outline)
        fc["properties"] = {"forest": f.area.name, "area_id": f.area.id, "crs": "EPSG:4326", "method": "standedge",
                            **post}
        (out / "geojson" / f"{f.area.id}.geojson").write_text(json.dumps(fc))
        v = validate(fc, f.drawn_outline)
        validity.append({"area_id": f.area.id, **v})
        _save_maps(out / "maps" / f"{f.area.id}.npz", maps, f.mask, f.t_label, labels=labels["standedge"].astype(np.int32))
        log(f"    {f.area.name[:30]:30s} StandEdge: {summary(results[-len(labels)])}  valid={v['ok']}")

    _write_csv(out / "scores.csv", results)
    _write_csv(out / "sections.csv", sections)
    _write_csv(out / "validity.csv", validity)

    # pooled per estate and over all test forests -------------------------
    pooled = []
    for method in labels:
        for est in sorted({r["estate"] for r in results}) + ["all"]:
            rows = [r for r in results if r["method"] == method and (est == "all" or r["estate"] == est)]
            pooled.append({"fold": fold, "method": method, "estate": est, "forests": len(rows), **pool(rows)})
    _write_csv(out / "pooled.csv", pooled)
    for r in pooled:
        if r["estate"] == "all":
            log(f"pooled {r['method']:9s} {summary(r)}")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


# ---------------- predict -----------------------------------------------------

# The predict command. Goes from the orthophoto of one forest to a file with its sections.
def cmd_predict(args, cfg: dict):
    device = _device()
    model, ckpt = load_model(args.checkpoint, device)
    run_cfg = ckpt["cfg"]
    run_cfg["data"].update({k: cfg["data"][k] for k in ("local_dir", "run", "backbone_dir")})   # local paths
    areas = all_areas(cfg)
    area = next((a for a in areas if a.id == args.area), None)
    if area is None:
        raise SystemExit(f"area {args.area} not found")

    # fetch the mosaic if missing (the download is not timed), then the features if missing
    d = run_cfg["data"]
    if not _mosaic_path(run_cfg, area.id).exists():
        imagery.save_mosaic(_mosaic_path(run_cfg, area.id), area.bbox)
    t0 = time.time()
    if not _feature_path(run_cfg, area.id).exists():
        backbone = dino_extractor.load_backbone(d["backbone_dir"], device)
        rgb = np.load(_mosaic_path(run_cfg, area.id))["rgb"]
        dino_extractor.extract_to_file(rgb, _feature_path(run_cfg, area.id), *backbone, tile_px=d["tile_px"],
                                       stride_px=d["stride_px"], batch_size=cfg["infer"]["feature_batch"])

    # StandEdge's settings: from the command line, else from the checkpoint
    params = ckpt["meta"]["post"]
    if args.h is not None or args.min_area_ha is not None:
        params = {"h": args.h, "min_area_ha": args.min_area_ha}
    if params.get("h") is None or params.get("min_area_ha") is None:
        raise SystemExit("this checkpoint holds no StandEdge settings: give --h and --min-area-ha "
                         "(the final system: --h 0.2 --min-area-ha 0.1)")
    params = {"h": params["h"], "min_area_ha": params["min_area_ha"]}

    f = Forest(area, run_cfg)
    maps = quantise(predict_maps(model, f.grid, device, run_cfg["infer"]["tile"], run_cfg["infer"]["stride"]))
    labels = segment(maps, f.mask, f.cell_m, params)
    fc = to_geojson(labels, f.label_px, f.fwd, f.drawn_outline)
    fc["properties"] = {"forest": area.name, "area_id": area.id, "crs": "EPSG:4326", "method": "standedge", **params}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(fc))
    print(f"{len(fc['features'])} sections -> {args.out} in {time.time() - t0:.1f} s  "
          f"validity: {validate(fc, f.drawn_outline)}")


# ---------------- CLI ---------------------------------------------------------

# The commands and options that can be used.
def parse_args():
    p = argparse.ArgumentParser(prog="python -m sections", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.toml")
    p.add_argument("--set", action="append", default=[], help="override, e.g. --set train.max_steps=200")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch")
    s.add_argument("--area", nargs="+")
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    s = sub.add_parser("fold")
    s.add_argument("--test-estate", nargs="+")
    s.add_argument("--final", action="store_true")
    s.add_argument("--no-baselines", action="store_true", help="StandEdge only")

    s = sub.add_parser("predict")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--area", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--h", type=float, help="StandEdge's h (default: the checkpoint's setting)")
    s.add_argument("--min-area-ha", type=float, help="StandEdge's minimum area (default: the checkpoint's)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    commands = {"fetch": cmd_fetch, "fold": cmd_fold, "predict": cmd_predict}
    commands[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
