"""

This is the script that prepares the training data for the decoder.

It makes the maps that the decoder is trained to predict, and splits the forests into training, validation and test.

Two grids are used, both in the EPSG:3857 system and placed on top of the mosaic:
  feature grid  one DINOv3 vector for each 16 x 16 pixel patch, about 5.3 m
  label grid    twice as fine, about 2.6 m, which is also the size of the decoder's output

The decoder is trained on two maps, made from the drawn sections:
  boundary  1 on the cells next to another section, so each line is about 5 m wide.
            The outer edge of the forest is not counted, as it is already given by the user.
  distance  0 at the edge of a section and 1 at its deepest point.

The outline of a forest is made from its drawn sections, so a road that is not drawn would leave a gap in it.
The model would then get the line of the road for free. To avoid this, gaps narrower than 30 m are filled,
and the filled areas are treated as sections of their own in the training.

The scoring still only uses the drawn sections, and the final polygons are cut to the user's own outline.

Sources:
  - Boundary + distance targets: Waldner & Diakogiannis 2020, https://doi.org/10.1016/j.rse.2020.111741
  - Distance transform: scipy.ndimage.distance_transform_edt
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from affine import Affine
from rasterio.warp import transform_geom
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, maximum
from shapely.geometry import mapping, shape
from skimage.measure import label as connected_components

from sections.data import METRIC_CRS, estate
from sections.evaluate import cell_metres, forest_mask, section_raster

PATCH = 16     # mosaic px per feature cell
# Labels are on a grid twice as fine as the features (about 2.6 m instead of 5.3 m).
# On the feature grid, a boundary could only lie on the edge of a patch, so the finer grid lets it lie in between.
# It does not add any image detail. Going even finer was tested, but did not give sharper boundaries.
SUB = 2        # label cells per feature cell side
LABEL_PX = PATCH // SUB


# ---------------- outline -----------------------------------------------------

# Keeps only the polygons of a shape, as repairing a shape can leave extra lines and points.
def polygonal(geom):
    parts = [p for p in getattr(geom, "geoms", [geom]) if p.geom_type in ("Polygon", "MultiPolygon")]
    polys = [q for p in parts for q in getattr(p, "geoms", [p])]
    return polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)


# Fills gaps and notches in the forest outline that are narrower than 2 * close_m.
# Done by growing the outline by close_m and then shrinking it back again.
# Small roads through the forest are often not drawn, so they became part of the outline.
# The model then looked better than it was, as it got the line of the road for free.
def close_outline(outline, close_m: float):
    metric = shape(transform_geom("EPSG:4326", METRIC_CRS, mapping(outline)))
    metric = metric.buffer(close_m, join_style="mitre").buffer(-close_m, join_style="mitre")
    metric = polygonal(shapely.make_valid(metric))
    lonlat = shape(transform_geom(METRIC_CRS, "EPSG:4326", mapping(metric)))
    return polygonal(shapely.make_valid(lonlat))


# ---------------- canopy height as input (test) --------------
# Adds canopy height to the DINOv3 features. 
# To use it: uncomment this function and the lines in Forest.__init__, and remember to set model.in_dims = 1026.
#
# def height_channels(chm: np.ndarray, shape: tuple) -> np.ndarray:
#     H, W = shape
#     h = chm.astype(np.float32).reshape(H, 8, W, 8)
#     ok = np.isfinite(h)
#     n = ok.sum((1, 3))
#     mean = np.where(ok, np.clip(h, 0, 40), 0).sum((1, 3)) / np.maximum(n, 1) / 20
#     return np.stack([np.where(n > 0, mean, 0), n / 64], -1)


# ---------------- forest ------------------------------------------------------

# One forest with everything the model needs: features, forest mask, map positions and training targets.
class Forest:

    def __init__(self, area, cfg: dict):
        area = dataclasses.replace(area, outline=polygonal(shapely.make_valid(area.outline)))
        self.drawn_outline = area.outline    # the user's outline (repaired): output polygons are clipped to it
        if cfg["data"].get("outline_close_m", 0):
            area = dataclasses.replace(area, outline=close_outline(area.outline, cfg["data"]["outline_close_m"]))
        self.area, self.cfg = area, cfg

        d = cfg["data"]
        self.feature_path = Path(d["features"].format(run=d["run"], area=area.id))
        self.mosaic_path = Path(d["mosaics"].format(run=d["run"], area=area.id))
        self.grid = np.load(self.feature_path, mmap_mode="r")
        # canopy height as input (see height_channels above):
        # from sections.heights import fine_path
        # chm = np.load(fine_path(cfg, area.id))["chm"]
        # self.grid = np.concatenate([self.grid, height_channels(chm, self.grid.shape[:2])], -1).astype(np.float16)
        self.fwd = Affine(*np.load(self.mosaic_path)["transform"])    # mosaic px -> EPSG:3857

        h, w = self.grid.shape[:2]
        self.shape = (SUB * h, SUB * w)
        self.label_px = LABEL_PX
        self.t_label = self.fwd * Affine.scale(LABEL_PX)
        self.cell_m = cell_metres(self.t_label)          # ground metres per label cell
        self.mask = forest_mask(area, self.shape, self.t_label)
        self._labels = None

    @property
    def labels(self) -> dict:
        if self._labels is None:
            self._labels = build_labels(self)
        return self._labels

    @property
    def labelled_cells(self) -> int:
        return int(self.labels["distance_w"].sum())


# ---------------- targets -----------------------------------------------------

# Scales the distances so that each unit goes from 0 at its edge to 1 at its deepest point.
# Scaled per section, as small and narrow sections would otherwise get low peaks and lose their marker.
def distance_target(dist_m: np.ndarray, units: np.ndarray) -> np.ndarray:
    peak = np.asarray(maximum(dist_m, units, index=np.arange(int(units.max()) + 1)))
    peak[0] = 1.0
    return (dist_m / np.maximum(peak[units], 1e-6)).astype(np.float32)


# Makes the boundary and distance maps that the decoder is trained to predict, and the masks
# that decide which cells count in the loss.
# The outer edge is left out of the boundary loss, as it is given by the user.
def build_labels(forest: Forest) -> dict[str, np.ndarray]:
    cfg = forest.cfg["labels"]
    gt = section_raster(forest.area, forest.shape, forest.t_label)
    units = connected_components(gt, background=0, connectivity=1)   # each polygon part its own unit
    if forest.cfg["data"].get("outline_close_m", 0):
        # cells inside the closed outline that no section covers (a road, a sliver): units of their own
        gaps = connected_components(forest.mask & (units == 0), background=0, connectivity=1)
        units = np.where(gaps > 0, gaps + units.max(), units)
    inside = forest.mask & (units > 0)

    # boundary: cells next to another unit; own_edge: cells next to anything else (for the distance)
    boundary = np.zeros(units.shape, dtype=bool)
    own_edge = np.zeros(units.shape, dtype=bool)
    for a, b, sl_a, sl_b in ((units[:, 1:], units[:, :-1], np.s_[:, 1:], np.s_[:, :-1]),
                             (units[1:], units[:-1], np.s_[1:], np.s_[:-1])):
        differ = a != b
        between = differ & (a > 0) & (b > 0)
        boundary[sl_a] |= between
        boundary[sl_b] |= between
        own_edge[sl_a] |= differ
        own_edge[sl_b] |= differ
    own_edge[[0, -1], :] = True
    own_edge[:, [0, -1]] = True

    # the outline's own edge is given, so it is left out of the boundary loss
    outline_edge = forest.mask & ~binary_erosion(forest.mask, border_value=0)
    if cfg["outline_ignore_cells"] > 1:
        outline_edge = binary_dilation(outline_edge, iterations=cfg["outline_ignore_cells"] - 1)

    dist_m = distance_transform_edt(~own_edge) * forest.cell_m
    return {
        "boundary": (boundary & inside).astype(np.float32),
        "boundary_w": inside & ~outline_edge,
        "distance": distance_target(dist_m, units),
        "distance_w": inside,
    }


# ---------------- pieces and split --------------------------------------------

# A rectangular part of a forest. Used to divide forests into training and validation.
@dataclass
class Piece:
    forest: Forest
    r0: int
    r1: int
    c0: int
    c1: int

    @classmethod
    def whole(cls, forest: Forest) -> "Piece":
        return cls(forest, 0, forest.grid.shape[0], 0, forest.grid.shape[1])

    @property
    def label_window(self):
        """The window on the label grid."""
        return np.s_[SUB * self.r0:SUB * self.r1, SUB * self.c0:SUB * self.c1]

    @property
    def fwd(self) -> Affine:
        """Mosaic-px transform of the window."""
        return self.forest.fwd * Affine.translation(self.c0 * PATCH, self.r0 * PATCH)

    def describe(self) -> dict:
        return {"area": self.forest.area.id, "rows": [self.r0, self.r1], "cols": [self.c0, self.c1]}


# Divides the forests into test and train/validation by estate.
# The final test estates are left out of every development fold.
def fold_sets(forests, cfg: dict, test_estates=(), final=False):
    final_test = set(cfg["split"]["final_test"])
    if final:
        test_estates = final_test
    elif final_test & set(test_estates):
        raise SystemExit("that is the final test set: use --final (once, at the end)")

    test = [f for f in forests if estate(f.area.id) in set(test_estates)]
    trainval = [f for f in forests if estate(f.area.id) not in set(test_estates) | final_test]
    if set(test_estates) - {estate(f.area.id) for f in test}:
        raise SystemExit(f"no forests for test estate(s) {sorted(test_estates)}")
    return test, trainval, "final" if final else "+".join(sorted(test_estates))


# Divides the training forests into training and validation pieces. Validation gets random whole forests,
# and the rest is taken as a strip from one end of the largest forest.
# The buffer makes sure that the area right next to the validation strip is not used for training.
# Validation is used to stop the training and choose the settings. Unseen estates are tested in fold_sets.
def make_split(forests, cfg: dict, seed: int) -> tuple[list[Piece], list[Piece]]:
    s = cfg["split"]
    rng = np.random.default_rng(seed)
    sizes = [f.labelled_cells for f in forests]
    total = sum(sizes)
    target = s["val_fraction"] * total
    largest = int(np.argmax(sizes))

    # whole forests to validation, in random order, while they fit
    val, train, val_cells = [], [], 0
    for i in rng.permutation(len(forests)):
        if i != largest and sizes[i] <= s["whole_forest_max_share"] * total and val_cells + sizes[i] <= target:
            val.append(Piece.whole(forests[i]))
            val_cells += sizes[i]
        elif i != largest:
            train.append(Piece.whole(forests[i]))

    # the rest: a strip at one end of the largest forest
    forest = forests[largest]
    cells_needed = target - val_cells
    h, w = forest.grid.shape[:2]
    per_cell = forest.labels["distance_w"].reshape(h, SUB, w, SUB).sum((1, 3))
    along_cols = w >= h
    cells_per_line = per_cell.sum(0 if along_cols else 1)
    axis_length = len(cells_per_line)
    from_start = bool(rng.random() < 0.5)
    if cells_needed > 0:
        strip_length = int(np.searchsorted(np.cumsum(cells_per_line if from_start else cells_per_line[::-1]),
                                           cells_needed)) + 1
    else:
        strip_length = 0

    buffer = s["buffer_cells"]
    if strip_length == 0 or strip_length < s["min_strip_cells"] or strip_length + buffer >= axis_length:
        train.append(Piece.whole(forest))
    else:
        val_range = (0, strip_length) if from_start else (axis_length - strip_length, axis_length)
        train_range = ((strip_length + buffer, axis_length) if from_start
                       else (0, axis_length - strip_length - buffer))
        if along_cols:
            make = lambda a, z: Piece(forest, 0, h, a, z)
        else:
            make = lambda a, z: Piece(forest, a, z, 0, w)
        val.append(make(*val_range))
        train.append(make(*train_range))
    return train, val
