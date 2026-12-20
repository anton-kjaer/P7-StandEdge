"""

This is the script with the baseline that StandEdge is compared to.

The baseline is not trained. It only uses the DINOv3 features, and puts areas together if they look alike:
  1. The forest is cut into many small pieces, along the lines where the features change the most.
  2. The two neighbours that look most alike are merged, again and again, until the rest are too different.
  3. Regions that are too small are merged into the neighbour they look most like.

There are two settings: how different two regions may be and still be merged, and the smallest allowed area.
They are chosen on the validation forests, in the same way as for StandEdge, so the comparison is fair.

There is also a version that uses the canopy height, which is commented out. To use it, pass the height to Baseline
(analysis/common.py, sections/__main__.py), set baseline.w_height in config.toml and uncomment the "baseline_canopy" lines
in tune().

Sources:
  - Watershed: skimage.segmentation.watershed; Gaussian smoothing and zoom: scipy.ndimage
  - PCA: eigen-decomposition of the sample covariance (numpy.linalg.eigh)
"""
from __future__ import annotations

import dataclasses
import heapq
from pathlib import Path

import numpy as np
import shapely
from affine import Affine
from scipy.ndimage import gaussian_filter, zoom
from skimage.segmentation import relabel_sequential, watershed

from sections import data
from sections.dataset import PATCH, SUB, close_outline, polygonal
from sections.evaluate import forest_mask
from sections.segment import pooled_prf, quick_counts

PCA_DIMS = 64
FEATURE_SIGMA = 1.0      # Gaussian smoothing of the projected features (feature cells)
PREMERGE = 0.03          # cosine distance below which watershed basins are merged first


# ---------------- features ----------------------------------------------------

# Finds the 64 most important directions in the 1024 values from DINOv3 (PCA), as all of them are not needed here.
# The drawn sections are not used, and the final test forests are left out.
def fit_projection(cfg: dict, log=print) -> dict:
    d, bc = cfg["data"], cfg["baseline"]
    final, exclude = set(cfg["split"]["final_test"]), set(d.get("exclude_areas", []))
    rng = np.random.default_rng(bc["pca_seed"])

    samples, n_forests = [], 0
    for area in data.load_areas(d["local_dir"]):
        feature_path = Path(d["features"].format(run=d["run"], area=area.id))
        if data.estate(area.id) in final or area.id in final or area.id in exclude or not feature_path.exists():
            continue
        grid = np.load(feature_path, mmap_mode="r")
        fwd = Affine(*np.load(Path(d["mosaics"].format(run=d["run"], area=area.id)))["transform"])
        if d.get("outline_close_m", 0):
            closed = close_outline(polygonal(shapely.make_valid(area.outline)), d["outline_close_m"])
            area = dataclasses.replace(area, outline=closed)

        # a random sample of the forest's feature cells
        mask = forest_mask(area, grid.shape[:2], fwd * Affine.scale(PATCH))
        idx = np.flatnonzero(mask)
        pick = np.sort(rng.choice(idx, min(bc["pca_per_forest"], len(idx)), replace=False))
        samples.append(np.asarray(grid.reshape(-1, grid.shape[-1])[pick], dtype=np.float32))
        n_forests += 1
    log(f"  baseline PCA on {n_forests} forests (no labels, final test set left out)")

    X = np.concatenate(samples).astype(np.float64)
    mean = X.mean(axis=0)
    vecs = np.linalg.eigh(np.cov(X - mean, rowvar=False))[1]
    components = vecs[:, ::-1][:, :PCA_DIMS].T          # largest eigenvalues first
    return {"mean": mean.astype(np.float32), "components": components.astype(np.float32)}


# Reduces the features to 64 values and smooths them a little, so small differences don't disturb too much.
def project(grid, mask, proj: dict, rows=64) -> np.ndarray:
    h, w, d = grid.shape
    F = np.zeros((h, w, proj["components"].shape[0]), dtype=np.float32)
    for r in range(0, h, rows):   # in row blocks, so the memory-mapped grid is not loaded at once
        X = np.asarray(grid[r:r + rows], dtype=np.float32).reshape(-1, d)
        F[r:r + rows] = ((X - proj["mean"]) @ proj["components"].T).reshape(-1, w, F.shape[-1])
    F /= np.linalg.norm(F, axis=-1, keepdims=True) + 1e-6
    F = gaussian_filter(F * mask[..., None], sigma=(FEATURE_SIGMA, FEATURE_SIGMA, 0))
    F /= np.linalg.norm(F, axis=-1, keepdims=True) + 1e-6
    F[~mask] = 0
    return F


# Finds how different each cell is from its neighbours. High values mean there could be a border.
def edge_map(F, mask) -> np.ndarray:
    edges = np.zeros(mask.shape, dtype=np.float32)
    dh = 1 - (F[:, 1:] * F[:, :-1]).sum(-1)
    dh[~(mask[:, 1:] & mask[:, :-1])] = 0
    dv = 1 - (F[1:] * F[:-1]).sum(-1)
    dv[~(mask[1:] & mask[:-1])] = 0
    edges[:, :-1] = np.maximum(edges[:, :-1], dh)
    edges[:, 1:] = np.maximum(edges[:, 1:], dh)
    edges[:-1] = np.maximum(edges[:-1], dv)
    edges[1:] = np.maximum(edges[1:], dv)
    return edges


# Cuts the forest into many small pieces with a watershed. They are put together again afterwards.
def oversegment(F, mask):
    edges_u = zoom(edge_map(F, mask), SUB, order=1)
    mask_u = np.kron(mask, np.ones((SUB, SUB), dtype=bool))
    labels = watershed(edges_u, mask=mask_u)
    F_cells = np.repeat(np.repeat(F, SUB, axis=0), SUB, axis=1).reshape(-1, F.shape[-1])
    return labels, F_cells, edges_u


# ---------------- region graph and greedy merge -------------------------------

# Keeps track of all the regions: which ones are neighbours, and what they look like on average.
# It is updated each time two regions are merged.
class RegionGraph:
    def __init__(self, labels, F_cells, edges_u):
        self.labels = labels
        n = int(labels.max())
        flat = labels.ravel()
        inside = flat > 0

        # feature sums and cell counts per region
        self.sums = np.zeros((n + 1, F_cells.shape[1]))
        for d in range(F_cells.shape[1]):
            self.sums[:, d] = np.bincount(flat[inside], weights=F_cells[inside, d], minlength=n + 1)
        self.counts = np.bincount(flat[inside], minlength=n + 1).astype(np.float64)

        # border length and summed edge strength per neighbouring pair
        keys, strengths = [], []
        for a, b, sa, sb in ((labels[:, 1:], labels[:, :-1], edges_u[:, 1:], edges_u[:, :-1]),
                             (labels[1:], labels[:-1], edges_u[1:], edges_u[:-1])):
            sel = (a != b) & (a > 0) & (b > 0)
            lo, hi = np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])
            keys.append(lo.astype(np.int64) * (n + 1) + hi)
            strengths.append((sa[sel] + sb[sel]) / 2)
        keys, pair_index = np.unique(np.concatenate(keys), return_inverse=True)
        border_length = np.bincount(pair_index)
        strength_sum = np.bincount(pair_index, weights=np.concatenate(strengths))
        self.border = {(int(k // (n + 1)), int(k % (n + 1))): [float(c), float(s)]
                       for k, c, s in zip(keys, border_length, strength_sum)}

        self.neighbours = {i: set() for i in range(1, n + 1) if self.counts[i] > 0}
        for a, b in self.border:
            self.neighbours[a].add(b)
            self.neighbours[b].add(a)
        self.parent = np.arange(n + 1)

    # How different two regions are: first the DINOv3 features, then the canopy height.
    def features(self, pairs) -> np.ndarray:
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        fa, fb = self.sums[a, :-2], self.sums[b, :-2]
        cos = 1 - (fa * fb).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1) + 1e-9)
        known_a, known_b = self.sums[a, -1], self.sums[b, -1]
        mean_h_a = self.sums[a, -2] / np.maximum(known_a, 1e-9)
        mean_h_b = self.sums[b, -2] / np.maximum(known_b, 1e-9)
        dh = np.where((known_a > 0) & (known_b > 0), np.abs(mean_h_a - mean_h_b), 0)
        return np.column_stack([cos, dh]).astype(np.float32)

    # Merges region b into region a.
    def absorb(self, a, b):
        self.sums[a] += self.sums[b]
        self.counts[a] += self.counts[b]
        self.parent[b] = a
        for c in self.neighbours.pop(b):
            self.neighbours[c].discard(b)
            moved = self.border.pop((min(b, c), max(b, c)))
            if c == a:
                continue
            key = (min(a, c), max(a, c))
            if key in self.border:
                self.border[key][0] += moved[0]
                self.border[key][1] += moved[1]
            else:
                self.border[key] = moved
            self.neighbours[c].add(a)
            self.neighbours[a].add(c)
        self.neighbours[a].discard(b)

    # Returns the finished map, where the regions are numbered from 1.
    def result(self) -> np.ndarray:
        def root(i):
            while self.parent[i] != i:
                i = self.parent[i]
            return i
        remap = np.array([0] + [root(i) for i in range(1, len(self.parent))])
        return relabel_sequential(remap[self.labels])[0]


# Merges the two neighbours that look most alike, until no pair is alike enough.
# After that, the small regions are merged into the neighbour they look most like.
def merge(labels, F_cells, edges_u, cell_m, w_h, threshold, min_area_m2=0.0) -> np.ndarray:
    graph = RegionGraph(labels, F_cells, edges_u)

    def score(X):
        return X[:, 0] + w_h * X[:, 1]

    # priority queue of pairs; a version number per region marks outdated entries
    version = {r: 0 for r in graph.neighbours}
    heap = []

    def push(pairs):
        if pairs:
            for (a, b), s in zip(pairs, score(graph.features(pairs))):
                heapq.heappush(heap, (float(s), a, b, version[a], version[b]))

    push(list(graph.border))
    while heap:
        s, a, b, version_a, version_b = heapq.heappop(heap)
        if s >= threshold:
            break
        if version.get(a) != version_a or version.get(b) != version_b:
            continue   # one of the two has changed since this entry was pushed
        graph.absorb(a, b)
        version[a] += 1
        version.pop(b)
        push([(min(a, c), max(a, c)) for c in graph.neighbours[a]])

    # small regions, smallest first, into their most alike neighbour
    min_cells = min_area_m2 / cell_m ** 2
    small = sorted((r for r in graph.neighbours if graph.counts[r] < min_cells), key=lambda r: graph.counts[r])
    for r in small:
        if r not in graph.neighbours or graph.counts[r] >= min_cells or not graph.neighbours[r]:
            continue
        neighbours = sorted(graph.neighbours[r])
        best = int(np.argmin(score(graph.features([(min(r, c), max(r, c)) for c in neighbours]))))
        graph.absorb(neighbours[best], r)
    return graph.result()


# ---------------- per forest and tuning ---------------------------------------

# The baseline for one forest. The small pieces are only made once, so it is quick to try different settings.
class Baseline:
    def __init__(self, grid, mask, height, cell_m, proj):
        if height is None:
            height = np.full(mask.shape, np.nan, dtype=np.float32)
        self.mask, self.cell_m = mask, cell_m
        h, w = grid.shape[:2]
        mask_patch = mask[:h * SUB, :w * SUB].reshape(h, SUB, w, SUB).any((1, 3))
        labels, F_cells, self.edges_u = oversegment(project(grid, mask_patch, proj), mask_patch)
        labels = np.where(mask, labels, 0)

        # canopy height as two extra columns: height x known, known
        known = np.isfinite(height) & mask
        self.F_cells = np.column_stack([F_cells, np.where(known, height, 0).ravel(), known.ravel()]
                                       ).astype(np.float32)
        self.base = self.merge(relabel_sequential(labels)[0], 0.0, PREMERGE)

    def merge(self, labels, w_h, d, min_ha=0.0):
        return merge(labels, self.F_cells, self.edges_u, self.cell_m, w_h, d, min_ha * 10_000)

    # Merges with several limits at once. Each one continues from the one before, which saves time.
    def levels(self, w_h, ds) -> dict:
        out, lab = {}, self.base
        for d in sorted(ds):
            lab = out[d] = self.merge(lab, w_h, d)
        return out

    def segment(self, settings: dict) -> np.ndarray:
        lab = self.merge(self.base, settings["w_h"], settings["d"])
        return self.merge(lab, settings["w_h"], -np.inf, settings["min_area_ha"])


# Tries all the settings on the validation forests and picks the best one, just like for StandEdge.
def tune(val, cfg: dict, log=print) -> tuple[dict, list[dict]]:
    bc, pc = cfg["baseline"], cfg["post"]
    rows = []
    for w_h in bc["w_height"]:
        levels = [u.levels(w_h, bc["merge_d"]) for u, _ in val]
        for d in bc["merge_d"]:
            for min_ha in bc["min_area_ha"]:
                counts = [quick_counts(u.merge(lv[d], w_h, -np.inf, min_ha), gt, pc["iou"])
                          for (u, gt), lv in zip(val, levels)]
                p, r, f = pooled_prf(counts, pc["beta"])
                rows.append({"w_h": w_h, "d": d, "min_area_ha": min_ha, "precision": p, "recall": r, "f_beta": f})

    chosen = {"baseline": max((r for r in rows if r["w_h"] == 0), key=lambda r: r["f_beta"])}
    # chosen["baseline_canopy"] = max(rows, key=lambda r: r["f_beta"])   # the baseline with canopy height
    settings = {name: {k: r[k] for k in ("w_h", "d", "min_area_ha")} for name, r in chosen.items()}
    for name, r in chosen.items():
        log(f"    {name}: w_h {r['w_h']}, d {r['d']}, min area {r['min_area_ha']} ha: "
            f"F{pc['beta']} {r['f_beta']:.3f}")
    return settings, rows
