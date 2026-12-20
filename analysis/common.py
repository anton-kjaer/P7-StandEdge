"""

This is the script with the parts that the other analysis scripts share. It loads the forests and the saved runs,
and makes the final sections with each method. Nothing is trained here.

A run is a folder in out/runs/ made by `python -m sections fold`. Its maps/ folder has one file for each validation
piece (val<number>_<area>.npz) and one for each test forest (<area>.npz).

The methods have the same names in all tables:
  standedge               StandEdge
  baseline                the baseline
Two more are commented out: hierarchical_watershed, and baseline_canopy, the baseline with canopy height.
"""
from __future__ import annotations

import json
import tomllib
from functools import cached_property
from pathlib import Path

import numpy as np
from affine import Affine

from sections import baselines, data  # , heights: the baseline with canopy height (commented out)
from sections.dataset import SUB, Forest
from sections.evaluate import cell_metres, section_raster
from sections.segment import segment, tune

METHODS = ("standedge", "baseline")   # commented out: "hierarchical_watershed", "baseline_canopy"


# ---------------- configuration and forests -----------------------------------

# Reads config.toml, and any settings that are changed with --set.
def load_config(path="config.toml", overrides=()) -> dict:
    cfg = tomllib.loads(Path(path).read_text())
    for o in overrides:
        key, value = o.split("=", 1)
        section, name = key.split(".")
        try:
            cfg[section][name] = json.loads(value)
        except json.JSONDecodeError:
            cfg[section][name] = value
    return cfg


# Makes a folder in out/ if it is not there, and returns it.
def out_dir(cfg: dict, *parts) -> Path:
    p = Path(cfg["paths"]["out"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# Loads all forests, including the extra test forest Rosenborg.
def all_areas(cfg: dict) -> dict:
    d = cfg["data"]
    return {a.id: a for a in data.load_areas(d["local_dir"]) + data.load_areas(d["extra_dir"])}


# The readable name of an estate, such as Hinge.
def estate_name(cfg: dict, area_id: str) -> str:
    return cfg["analysis"]["estate_names"].get(data.estate(area_id), data.estate(area_id))


# ---------------- saved maps of a run -----------------------------------------

# One saved map file with everything that belongs to it. Either a validation piece or a test forest.
class Saved:
    def __init__(self, path: Path, areas: dict, extra: set):
        z = np.load(path)
        self.path = path
        self.stem = path.stem
        self.is_val = self.stem.startswith("val")
        self.area_id = self.stem.split("_", 1)[1] if self.is_val else self.stem
        self.group = int(self.area_id in extra)   # 0: a forest of data.local_dir, 1: of data.extra_dir (Rosenborg)
        self.area = areas[self.area_id]
        self.maps = {"boundary": z["boundary"], "distance": z["distance"]}   # uint8, as StandEdge uses them
        self.mask = z["mask"].astype(bool)
        self.transform = Affine(*z["transform"][:6])
        self.cell_m = cell_metres(self.transform)
        if "gt" in z.files:
            self.gt = z["gt"].astype(np.int32)
        else:
            self.gt = section_raster(self.area, self.mask.shape, self.transform)

    # Makes the final sections from the saved maps.
    def labels(self, params: dict) -> np.ndarray:
        return segment(self.maps, self.mask, self.cell_m, params)


# Loads a saved run. Returns the validation pieces and the test forests.
def load_run(cfg: dict, run: str, areas: dict) -> tuple[list[Saved], list[Saved]]:
    extra = {a.id for a in data.load_areas(cfg["data"]["extra_dir"])}
    files = sorted((Path(cfg["paths"]["out"]) / "runs" / run / "maps").glob("*.npz"))
    items = [Saved(f, areas, extra) for f in files]
    return [s for s in items if s.is_val], [s for s in items if not s.is_val]


# ---------------- baselines on a saved item -----------------------------------

# Loads what the baseline needs. Each forest is only loaded once, as the features take up a lot of space.
class BaselineInputs:
    def __init__(self, cfg: dict, log=print):
        self.cfg, self.log = cfg, log
        self.forests = {}

    @cached_property
    def projection(self) -> dict:
        return baselines.fit_projection(self.cfg, self.log)

    def forest(self, area) -> Forest:
        if area.id not in self.forests:
            self.forests[area.id] = Forest(area, self.cfg)
        return self.forests[area.id]

    # the baseline with canopy height:
    # def height(self, forest: Forest) -> np.ndarray:
    #     return heights.canopy_height(forest, self.cfg, log=self.log)

    # Prepares the baseline for one forest or validation piece.
    def baseline(self, item: Saved) -> baselines.Baseline:
        forest = self.forest(item.area)
        # offset of the item's window in the forest, in label cells (0 for a whole forest)
        col = int(round((item.transform.c - forest.t_label.c) / forest.t_label.a))
        row = int(round((item.transform.f - forest.t_label.f) / forest.t_label.e))
        h, w = item.mask.shape
        if row % SUB or col % SUB or not np.array_equal(forest.mask[row:row + h, col:col + w], item.mask):
            raise SystemExit(f"{item.stem}: the saved grid does not match the forest's label grid")
        grid = forest.grid[row // SUB:(row + h) // SUB, col // SUB:(col + w) // SUB]
        height = None   # with canopy height: self.height(forest)[row:row + h, col:col + w]
        return baselines.Baseline(grid, item.mask, height, item.cell_m, self.projection)


# ---------------- settings and labels -----------------------------------------

# Finds the settings for each method on the validation pieces. They are saved, so it is only done once.
def run_settings(cfg: dict, run: str, val: list[Saved], inputs: BaselineInputs | None, log=print) -> dict:
    path = Path(cfg["paths"]["out"]) / "runs" / run / "settings.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    val_items = [(s.maps, s.mask, s.gt, s.cell_m) for s in val]

    if "standedge" not in settings:
        settings["standedge"] = tune(val_items, cfg, log)[0]
    # if "hierarchical_watershed" not in settings:
    #     settings["hierarchical_watershed"] = tune_hierarchical(val_items, cfg, log)[0]
    if inputs is not None and "baseline" not in settings:
        log(f"  {run}: tuning the baselines on {len(val)} validation pieces")
        chosen, _ = baselines.tune([(inputs.baseline(s), s.gt) for s in val], cfg, log)
        settings.update(chosen)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2))
    return settings


# Makes the final sections in one forest with each method.
def method_labels(item: Saved, settings: dict, inputs: BaselineInputs | None, methods=METHODS) -> dict:
    labels = {}
    baseline = None
    for m in methods:
        if m in ("standedge", "hierarchical_watershed"):
            labels[m] = item.labels(settings[m])
        elif inputs is not None and m in settings:
            if baseline is None:
                baseline = inputs.baseline(item)
            labels[m] = baseline.segment(settings[m])
    return labels

