"""

This is the script that calculates the statistics about the data. It covers the stand maps, the orthophotos and the
elevation model for the 66 forests that were received, and the forests that are left after the bad ones were excluded.

The tables are saved as CSV files in out/data/, and single numbers in out/data/numbers.csv. They are raw values that
are not rounded. The slow parts are saved in out/data/cache/, so they are only calculated once.
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from affine import Affine
from rasterio.features import rasterize
from rasterio.warp import transform as warp_xy
from rasterio.warp import transform_geom
from scipy.ndimage import map_coordinates
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

from analysis.common import out_dir
from sections import data
from sections.data import NON_FOREST

METRIC, MERC = "EPSG:25832", "EPSG:3857"
REF_YEAR = 2025
OPEN_LAND = {"Meadow", "Coastal meadow"}     # tree-less uses not in sections.data.NON_FOREST
ADJ_TOL_M, MIN_SHARED_M = 1.0, 2.0           # neighbours
NARROW_M = 10.0                              # narrow section
STRAIGHT_DEG, STRAIGHT_M = 5, 50             # straight runs of boundary
LOW_LUM = 10                                 # low brightness contrast
OFFSET_POINTS, OFFSET_HALF_M, OFFSET_STEP_M = 2000, 20.0, 0.5
OFFSET_ALONG_M, OFFSET_WIN_M, NULL_MIN_DIST_M = 5.0, 8.0, 30.0
CHM_BUFFER_M = 50.0
SPECIES_MIN = 15                             # species shown per species need this many sections
SHORT_M, OLD_Y = 2.0, 20                     # felled but not updated: median height < 2 m, older than 20 y
NOT_A_SPECIES = {"Uncultivated", "Forest edge", "Brushwood", "Meadow", "Coastal meadow", "Mixed foliage",
                 "Other foliage"}
LITRA_IN_TITLE = re.compile(r"(\d+)\s*([A-Za-zÆØÅæøå]{1,2})")


# ---------------- sections ----------------------------------------------------

# Keeps only the polygons of a shape.
def _polygonal(g):
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    polys = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(polys) if polys else shapely.Polygon()


# Removes very thin holes between the pieces of a section. They come from the drawing, and would add boundary
# that is not really there.
def _drop_seams(g, max_width_m=0.5):
    out, removed = [], 0
    for part in getattr(g, "geoms", [g]):
        keep = [h for h in part.interiors if 2 * shapely.Polygon(h).area >= max_width_m * h.length]
        removed += len(part.interiors) - len(keep)
        out.append(shapely.Polygon(part.exterior, keep))
    if not removed:
        return g
    return out[0] if g.geom_type == "Polygon" else shapely.MultiPolygon(out)


# Reads all the information about each section, as it was received.
def raw_records(local_dir) -> dict:
    records = {}
    for p in Path(local_dir).glob("*/features/*/_doc.json"):
        d = json.loads(p.read_text())["data"]
        records[d["id"]] = d
    for p in sorted((Path(local_dir) / "exports").glob("**/*.json")):
        for f in json.loads(p.read_text())["features"]:
            records[f["properties"]["id"]] = {**f["properties"], "type": (f.get("geometry") or {}).get("type")}
    return records


# Planting years that are missing or make no sense are left empty.
def _year(y):
    if y is None or y == "" or not isinstance(y, (int, float)) or y <= 0 or y > REF_YEAR:
        return np.nan
    return float(y)


# Makes the main table, with one row for each section.
def load_sections(cfg: dict) -> tuple[pd.DataFrame, list]:
    d = cfg["data"]
    skip = set(cfg["analysis"]["data_exclude"])
    areas = [a for a in data.load_areas(d["local_dir"]) if a.id not in skip]
    raw = raw_records(d["local_dir"])
    names = cfg["analysis"]["estate_names"]
    rows = []
    for a in areas:
        estate = names[data.estate(a.id)]
        for i, f in enumerate(a.sections):
            r = raw.get(f["properties"]["id"], {})
            g_raw = shape(f["geometry"])
            g = _polygonal(g_raw if g_raw.is_valid else make_valid(g_raw))
            gm = _drop_seams(_polygonal(make_valid(shape(transform_geom("EPSG:4326", METRIC, mapping(g))))))
            species = r.get("mainSpecies") or ""
            sec = r.get("section") or ["", ""]
            num, letter = (str(sec[0]).strip(), str(sec[1]).strip()) if len(sec) == 2 else ("", "")
            m = LITRA_IN_TITLE.fullmatch((r.get("title") or "").strip())
            if not num and not letter and m:            # Hinge keeps some litra codes in the title
                num, letter = m.groups()
            is_forest = bool(species) and species not in NON_FOREST
            rows.append({"area_id": a.id, "forest": a.name, "estate": estate, "id": f["properties"]["id"],
                         "mainSpecies": species, "year": _year(r.get("mainSpeciesYear")),
                         "is_forest": is_forest, "stand": is_forest and species not in OPEN_LAND,
                         "compartment_no": num, "compartment": f"{estate}:{num}" if num else None,
                         "raw_valid": g_raw.is_valid, "geom4326": g, "geom": gm})
    df = pd.DataFrame(rows)
    df["age"] = REF_YEAR - df["year"]
    df["area_ha"] = shapely.area(df["geom"].values) / 1e4
    df["n_parts"] = [len(getattr(g, "geoms", [g])) if not g.is_empty else 0 for g in df["geom"]]
    return df, areas


# Finds the sections that share a boundary, and how long it is.
def neighbour_pairs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, sub in df.groupby("area_id", sort=False):
        geoms = sub["geom"].values
        bnd, buf = shapely.boundary(geoms), shapely.buffer(geoms, ADJ_TOL_M)
        a, b = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=ADJ_TOL_M)
        a, b = a[a < b], b[a < b]
        ab, ba = shapely.intersection(bnd[a], buf[b]), shapely.intersection(bnd[b], buf[a])
        shared = (shapely.length(ab) + shapely.length(ba)) / 2
        idx = sub.index.values
        rows += [{"i": idx[x], "j": idx[y], "shared_m": s, "line": line}
                 for x, y, s, line in zip(a, b, shared, ab) if s >= MIN_SHARED_M]
    p = pd.DataFrame(rows)
    for c in ("mainSpecies", "year", "is_forest", "compartment"):
        p[c + "_i"], p[c + "_j"] = df.loc[p["i"], c].values, df.loc[p["j"], c].values
    p["area_id"], p["estate"] = df.loc[p["i"], "area_id"].values, df.loc[p["i"], "estate"].values
    named = p["compartment_i"].notna() & p["compartment_j"].notna()
    p["across"] = np.where(named, p["compartment_i"] != p["compartment_j"], np.nan)
    return p


# ---------------- stand maps --------------------------------------------------

def _largest(g):
    return max(getattr(g, "geoms", [g]), key=lambda p: p.area)


def _rings(g):
    for p in getattr(g, "geoms", [g]):
        yield np.asarray(p.exterior.coords)
        for r in p.interiors:
            yield np.asarray(r.coords)


# Finds how long the straight parts of a boundary are. Small turns below STRAIGHT_DEG still count as straight.
def _straight_runs(coords) -> np.ndarray:
    d = np.diff(coords, axis=0)
    seg = np.hypot(*d.T)
    d, seg = d[seg > 1e-6], seg[seg > 1e-6]
    if not len(seg):
        return np.array([])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((np.diff(ang) + 180) % 360 - 180)
    runs, cur = [], seg[0]
    for t, s in zip(turn, seg[1:]):
        if t < STRAIGHT_DEG:
            cur += s
        else:
            runs.append(cur)
            cur = s
    runs.append(cur)
    return np.array(runs)


# Statistics about the drawn sections: size, shape, species, age, boundaries and neighbours.
def stand_maps(df: pd.DataFrame, pairs: pd.DataFrame, cfg: dict, N: dict) -> dict:
    tables = {}
    # composition per estate
    rows = []
    for est, d in df.groupby("estate", sort=False):
        named = d["compartment_no"] != ""
        rows.append({"estate": est, "forests": d["area_id"].nunique(), "sections": len(d),
                     "compartments": (d.loc[named, "area_id"] + ":" + d.loc[named, "compartment_no"]).nunique(),
                     "area_ha": d["area_ha"].sum()})
    tables["table_3_2"] = pd.DataFrame(rows)
    forest_ha = df.groupby("area_id")["area_ha"].sum()
    N.update(sections=len(df), stands=int(df["stand"].sum()), non_forest=int((~df["stand"]).sum()),
             non_forest_area_pct=100 * df.loc[~df["stand"], "area_ha"].sum() / df["area_ha"].sum(),
             multi_part_pct=100 * (df["n_parts"] > 1).mean(), forest_ha_min=forest_ha.min(),
             forest_ha_max=forest_ha.max(), forest_ha_median=forest_ha.median(),
             compartments_with_999=int((df["compartment_no"] == "999").groupby(df["area_id"]).any().sum()))

    # size and shape
    a = df["area_ha"]
    big = np.array([_largest(g) for g in df["geom"]], dtype=object)
    width = 2 * shapely.length(shapely.maximum_inscribed_circle(big, 0.25))
    sides = []
    for r in shapely.oriented_envelope(big):
        c = np.asarray(r.exterior.coords) if r.geom_type == "Polygon" else None
        d = np.hypot(*np.diff(c[:3], axis=0).T) if c is not None and len(c) >= 4 else [np.nan, np.nan]
        sides.append((np.max(d), np.min(d)))
    sides = np.array(sides)
    elong = sides[:, 0] / np.maximum(sides[:, 1], 1e-6)
    N.update(median_section_ha=a.median(), mean_section_ha=a.mean(), pct_under_01=100 * (a < .1).mean(),
             pct_under_02=100 * (a < .2).mean(), pct_under_05=100 * (a < .5).mean(),
             area_pct_under_05=100 * a[a < .5].sum() / a.sum(),
             skive_pct_under_01=100 * (df.loc[df["estate"] == "Skive", "area_ha"] < .1).mean(),
             median_width_m=float(np.median(width)), pct_narrow=100 * (width < NARROW_M).mean(),
             pct_elongated=100 * (elong > 3).mean())

    # species and age (stands)
    stands = df[df["stand"]]
    forest_area = df[df["is_forest"]].groupby("mainSpecies")["area_ha"].sum().sort_values(ascending=False)
    by_estate = df.groupby(["estate", "mainSpecies"])["area_ha"].sum() / df.groupby("estate")["area_ha"].sum()
    N.update(species_classes=stands["mainSpecies"].nunique(),
             top5_species_area_pct=100 * forest_area.head(5).sum() / df["area_ha"].sum(),   # of the mapped area
             sitka_borglum_pct=100 * by_estate[("Børglum", "Sitka spruce")],
             norway_sonderlund_pct=100 * by_estate[("Sønderlund", "Norway spruce")],
             norway_gammelskov_pct=100 * by_estate[("Gammelskov", "Norway spruce")],
             year_usable_stands_pct=100 * df.loc[df["is_forest"], "year"].notna().mean(),
             median_age=df.loc[df["is_forest"], "age"].median(),
             age_p10=df.loc[df["is_forest"], "age"].quantile(.1), age_p90=df.loc[df["is_forest"], "age"].quantile(.9))

    # boundaries
    named = pairs["across"].notna()
    segs = np.concatenate([np.hypot(*np.diff(c, axis=0).T) for g in df["geom"] for c in _rings(g)])
    vpkm = []
    for g in df["geom"]:
        s = np.concatenate([np.hypot(*np.diff(c, axis=0).T) for c in _rings(g)])
        n_vertices = sum(len(c) - 1 for c in _rings(g))
        vpkm.append(n_vertices / (s.sum() / 1000) if s.sum() else np.nan)
    runs = np.concatenate([_straight_runs(np.asarray(x.coords)) for line in pairs["line"]
                           for x in _line_parts(line)])
    union_holes = []
    for _, sub in df.groupby("area_id"):
        u = shapely.union_all(sub["geom"].values)
        holes = [shapely.Polygon(r).area for p in getattr(u, "geoms", [u]) for r in p.interiors]
        union_holes.append((sum(holes), u.area + sum(holes)))
    overlap = 0.0
    for _, sub in df.groupby("area_id", sort=False):
        geoms = sub["geom"].values
        i, j = shapely.STRtree(geoms).query(geoms, predicate="intersects")
        inter = shapely.area(shapely.intersection(geoms[i[i < j]], geoms[j[i < j]]))
        overlap += inter[inter > 0.01].sum()
    N.update(internal_boundary_km=pairs["shared_m"].sum() / 1000,
             boundary_m_per_ha=pairs["shared_m"].sum() / df["area_ha"].sum(),
             between_compartments_pct=100 * pairs.loc[named & (pairs["across"] == 1), "shared_m"].sum()
             / pairs.loc[named, "shared_m"].sum(),
             vertices_per_km_median=float(np.nanmedian(vpkm)), median_segment_m=float(np.median(segs)),
             straight_50_pct=100 * runs[runs >= STRAIGHT_M].sum() / runs.sum(),
             invalid_pct=100 * (~df["raw_valid"]).mean(),
             overlap_m2=overlap,
             gap_pct=100 * sum(h for h, _ in union_holes) / sum(o for _, o in union_holes))

    # neighbours
    deg = pd.concat([pairs["i"], pairs["j"]]).value_counts().reindex(df.index, fill_value=0)
    L = pairs["shared_m"]
    known = (pairs["mainSpecies_i"] != "") & (pairs["mainSpecies_j"] != "")
    same = known & (pairs["mainSpecies_i"] == pairs["mainSpecies_j"])
    years = known & pairs["year_i"].notna() & pairs["year_j"].notna()
    close = same & years & ((pairs["year_i"] - pairs["year_j"]).abs() <= 5)
    both_forest = pairs["is_forest_i"] & pairs["is_forest_j"]
    ff_known = both_forest & known
    N.update(neighbour_pairs=len(pairs), mean_neighbours=deg.mean(),
             same_species_length_pct=100 * L[same].sum() / L[known].sum(),
             same_species_stands_length_pct=100 * L[same & ff_known].sum() / L[ff_known].sum(),
             same_species_5y_length_pct=100 * L[close].sum() / L[years].sum(),
             same_species_within_compartment_pct=100 * L[same & (pairs["across"] == 0)].sum()
             / L[same & pairs["across"].notna()].sum(),
             same_species_same_year_pct=100 * (same & years & (pairs["year_i"] == pairs["year_j"])).sum()
             / (same & years).sum(),
             non_forest_side_length_pct=100 * L[~both_forest].sum() / L.sum())
    return tables


def _line_parts(line):
    m = shapely.line_merge(line) if line.geom_type == "MultiLineString" else line
    return [x for x in getattr(m, "geoms", [m]) if x.geom_type == "LineString"]


# ---------------- orthophoto --------------------------------------------------

# The brightness of each pixel.
def _luma(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


# Picks random points along the boundaries. Long boundaries get more points.
def _sample_lines(lines, n, rng):
    lengths = np.array([l.length for l in lines])
    if not lengths.sum():
        return np.zeros((0, 4))
    pts = []
    for i in rng.choice(len(lines), size=n, p=lengths / lengths.sum()):
        line = lines[i]
        s = rng.uniform(1.0, max(line.length - 1.0, 1.0001))
        p0, p1, p = line.interpolate(s - 1.0), line.interpolate(s + 1.0), line.interpolate(s)
        t = np.array([p1.x - p0.x, p1.y - p0.y])
        t /= np.linalg.norm(t) + 1e-9
        pts.append((p.x, p.y, t[0], t[1]))
    return np.array(pts)


# Finds how much the brightness changes when crossing a boundary, at different distances from it.
def _step_profiles(pts, lum, fwd) -> np.ndarray:
    w = int(round(OFFSET_WIN_M / OFFSET_STEP_M))
    half = OFFSET_HALF_M + OFFSET_WIN_M
    off = np.arange(-half, half + 1e-9, OFFSET_STEP_M)
    along = np.arange(-OFFSET_ALONG_M, OFFSET_ALONG_M + 1e-9, 1.0)
    if not len(pts):
        return np.zeros((0, 0))
    x, y, tx, ty = pts.T
    nx, ny = -ty, tx
    X = x[:, None, None] + off[None, :, None] * nx[:, None, None] + along[None, None, :] * tx[:, None, None]
    Y = y[:, None, None] + off[None, :, None] * ny[:, None, None] + along[None, None, :] * ty[:, None, None]
    mx, my = warp_xy(METRIC, MERC, X.ravel(), Y.ravel())
    col, row = ~fwd * (np.asarray(mx), np.asarray(my))
    prof = map_coordinates(lum, [row, col], order=1, mode="nearest").reshape(X.shape).mean(axis=2)
    c = np.cumsum(np.pad(prof, ((0, 0), (1, 0))), axis=1)
    centre = np.arange(w, prof.shape[1] - w)
    left = (c[:, centre] - c[:, centre - w]) / w
    right = (c[:, centre + w] - c[:, centre]) / w
    return np.abs(right - left).astype(np.float32)


# Finds the brightness of each section in one forest, and how much it changes across the boundaries.
# The same is done at random places inside the sections, to have something to compare with.
def orthophoto_forest(aid, df, pairs, n_points, cfg, cache: Path, seed=0) -> dict:
    path = cache / f"ortho_{aid}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    sub, psub = df[df["area_id"] == aid], pairs[pairs["area_id"] == aid]
    d = cfg["data"]
    z = np.load(d["mosaics"].format(run=d["run"], area=aid))
    lum, fwd = _luma(z["rgb"]), Affine(*z["transform"])

    shapes = [(transform_geom("EPSG:4326", MERC, mapping(g)), i + 1) for i, g in zip(sub.index, sub["geom4326"])]
    lab = rasterize(shapes, out_shape=lum.shape, transform=fwd, fill=0, dtype="int32").ravel()
    keep = lab > 0
    n = int(sub.index.max()) + 2
    cnt = np.bincount(lab[keep], minlength=n).astype(float)
    mean = np.bincount(lab[keep], weights=lum.ravel()[keep], minlength=n) / np.maximum(cnt, 1)
    rows = sub.index.values + 1
    sections = pd.Series(np.where(cnt[rows] > 0, mean[rows], np.nan), index=sub.index)
    a, b = psub["i"].values + 1, psub["j"].values + 1
    lum_diff = pd.Series(np.where((cnt[a] > 0) & (cnt[b] > 0), np.abs(mean[a] - mean[b]), np.nan),
                         index=psub.index)

    # step profiles along the drawn boundaries, and inside the sections
    rng = np.random.default_rng(seed)
    lines = [x for line in psub["line"] for x in _line_parts(line) if x.length > 4]
    curves = _step_profiles(_sample_lines(lines, n_points, rng), lum, fwd)
    interior = shapely.buffer(shapely.union_all(sub["geom"].values), -NULL_MIN_DIST_M)
    all_lines = shapely.union_all(shapely.boundary(sub["geom"].values))
    null = []
    if not interior.is_empty and n_points:
        minx, miny, maxx, maxy = interior.bounds
        tries = 0
        while len(null) < n_points and tries < 200 * n_points:
            tries += 1
            x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            p = shapely.Point(x, y)
            if interior.contains(p) and all_lines.distance(p) >= NULL_MIN_DIST_M:
                ang = rng.uniform(0, np.pi)
                null.append((x, y, np.cos(ang), np.sin(ang)))
    null_curves = _step_profiles(np.array(null).reshape(-1, 4), lum, fwd)
    res = {"lum": sections, "lum_diff": lum_diff, "curves": curves, "null_curves": null_curves}
    path.write_bytes(pickle.dumps(res))
    return res


# Collects the brightness results from all forests.
def orthophoto(df, pairs, cfg, N, cache, log=print) -> dict:
    total = pairs["shared_m"].sum()
    res = {}
    for aid in dict.fromkeys(df["area_id"]):
        share = pairs.loc[pairs["area_id"] == aid, "shared_m"].sum() / total
        log(f"  orthophoto: {aid}")
        res[aid] = orthophoto_forest(aid, df, pairs, max(int(round(OFFSET_POINTS * share)), 5), cfg, cache)
    df["lum"] = pd.concat([r["lum"] for r in res.values()]).reindex(df.index)
    pairs["lum_diff"] = pd.concat([r["lum_diff"] for r in res.values()]).reindex(pairs.index)

    brightness = df[df["lum"].notna()].groupby("estate")["lum"].median()
    N.update({f"brightness_{e}": v for e, v in brightness.items()})

    # species relative to the estate median
    f = df[df["is_forest"] & (df["mainSpecies"] != "") & df["lum"].notna()].copy()
    f["lum_rel"] = f["lum"] - f.groupby("estate")["lum"].transform("median")
    counts = f["mainSpecies"].value_counts()
    f = f[f["mainSpecies"].isin(counts[counts >= SPECIES_MIN].index)]
    species = (f.groupby("mainSpecies").agg(sections=("id", "size"), relative=("lum_rel", "median"))
               .sort_values("relative").reset_index())

    known = (pairs["mainSpecies_i"] != "") & (pairs["mainSpecies_j"] != "")
    groups = {"all": pairs,
              "different species": pairs[known & (pairs["mainSpecies_i"] != pairs["mainSpecies_j"])],
              "same species": pairs[known & (pairs["mainSpecies_i"] == pairs["mainSpecies_j"])],
              "forest / non-forest": pairs[pairs["is_forest_i"] != pairs["is_forest_j"]]}
    for name, g in groups.items():
        ok = g["lum_diff"].notna()
        N[f"lum_diff_median_{name}"] = g["lum_diff"].median()
        N[f"low_contrast_length_pct_{name}"] = 100 * g.loc[ok & (g["lum_diff"] < LOW_LUM), "shared_m"].sum() \
            / g.loc[ok, "shared_m"].sum()

    # step profiles
    curves = np.concatenate([r["curves"] for r in res.values() if len(r["curves"])])
    null = np.concatenate([r["null_curves"] for r in res.values() if len(r["null_curves"])])
    x = np.arange(-OFFSET_HALF_M, OFFSET_HALF_M + 1e-9, OFFSET_STEP_M)
    off, null_off = x[curves.argmax(1)], x[null.argmax(1)]
    step, null_step = curves.max(1), null.max(1)
    base = null.mean()
    profile = pd.DataFrame({"position_m": x, "boundaries": curves.mean(0) / base, "inside": null.mean(0) / base})
    N.update(step_points=len(curves), null_points=len(null),
             strongest_within_5m_pct=100 * (np.abs(off) <= 5).mean(),
             null_strongest_within_5m_pct=100 * (np.abs(null_off) <= 5).mean(),
             step_ratio=np.median(step) / np.median(null_step), profile_peak_ratio=profile["boundaries"].max())
    return {"species_brightness": species, "step_profile": profile}


# ---------------- elevation model ---------------------------------------------

# Finds which elevation tiles cover the forest.
def _tiles(o, tile_m=800):
    x0, y0, x1, y1 = o.bounds
    return [(x, y) for x in range(int(x0 // tile_m * tile_m), int(x1) + 1, tile_m)
            for y in range(int(y0 // tile_m * tile_m), int(y1) + 1, tile_m)
            if o.intersects(shapely.box(x, y, x + tile_m, y + tile_m))]


# Finds the median canopy height of each section in one forest.
def canopy_forest(aid, df, cfg, cache: Path, keep_raster=False) -> dict:
    path = cache / f"chm_{aid}{'_raster' if keep_raster else ''}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from rasterio.merge import merge
    sub = df[df["area_id"] == aid]
    o = shapely.buffer(shapely.union_all(shapely.buffer(sub["geom"].values, 0.05)), CHM_BUFFER_M)
    x0, y0, x1, y1 = o.bounds
    res_m = 0.4
    bounds = (np.floor(x0 / res_m) * res_m, np.floor(y0 / res_m) * res_m, np.ceil(x1 / res_m) * res_m,
              np.ceil(y1 / res_m) * res_m)
    dhm = Path(cfg["heights"]["dhm_dir"])
    rasters = {}
    for kind in ("dsm", "dtm"):
        a, tr = merge([str(dhm / kind / f"{x}_{y}.tif") for x, y in _tiles(o)], bounds=bounds, res=res_m,
                      nodata=np.nan, dtype="float32")
        rasters[kind] = a[0]
    h = np.clip(rasters["dsm"] - rasters["dtm"], 0, None)
    h[~rasterize([(o, 1)], out_shape=h.shape, transform=tr, fill=0, dtype="uint8").astype(bool)] = np.nan

    lab = rasterize([(g, i + 1) for i, g in zip(sub.index, sub["geom"])], out_shape=h.shape, transform=tr,
                    fill=0, dtype="int32").ravel()
    v = h.ravel()
    keep = (lab > 0) & np.isfinite(v)
    lab, v = lab[keep], v[keep]
    order = np.argsort(lab, kind="stable")
    lab, v = lab[order], v[order]
    ids, start = np.unique(lab, return_index=True)
    medians = pd.Series({i - 1: float(np.median(s)) for i, s in zip(ids, np.split(v, start[1:]))})
    res = {"median": medians}
    if keep_raster:
        res["raster"], res["transform"] = h, tr
    path.write_bytes(pickle.dumps(res))
    return res


# Collects the canopy height results from all forests, and when the elevation was measured.
def elevation(df, pairs, cfg, N, cache, log=print) -> dict:
    acq = pd.read_csv(Path(cfg["heights"]["dhm_dir"]) / "acquisition.csv", dtype=str).fillna("")
    dates = {a: [x for x in s.split(";") if x] for a, s in zip(acq["area_id"], acq["flight_dates"])}
    flight_year = {a: max(int(x[:4]) for x in v) if v else np.nan for a, v in dates.items()}

    forests = df.groupby("area_id", sort=False).agg(estate=("estate", "first"), forest=("forest", "first"))
    forests["flight_dates"] = [", ".join(dates.get(a, [])) for a in forests.index]
    forests["flight_year"] = [flight_year.get(a, np.nan) for a in forests.index]
    forests["years_before_orthophoto"] = REF_YEAR - forests["flight_year"]   # grouped by flight year

    for aid in dict.fromkeys(df["area_id"]):
        log(f"  canopy height: {aid}")
        df.loc[df["area_id"] == aid, "h_median"] = canopy_forest(aid, df, cfg, cache)["median"]
    df["flight_year"] = df["area_id"].map(flight_year)

    stands = df[df["is_forest"] & (df["mainSpecies"] != "") & df["h_median"].notna()]
    by_estate = stands.groupby("estate")["h_median"].median()
    counts = stands["mainSpecies"].value_counts()
    trees = stands[~stands["mainSpecies"].isin(NOT_A_SPECIES)]
    by_species = (trees[trees["mainSpecies"].isin(counts[counts >= SPECIES_MIN].index)]
                  .groupby("mainSpecies")["h_median"].median().sort_values(ascending=False))
    N.update(chm_median_m=stands["h_median"].median(), **{f"chm_median_{e}": v for e, v in by_estate.items()})

    # height steps across boundaries
    p = pairs.copy()
    p["h_diff"] = np.abs(df["h_median"].reindex(p["i"]).values - df["h_median"].reindex(p["j"]).values)
    both = p["is_forest_i"] & p["is_forest_j"] & (p["mainSpecies_i"] != "") & (p["mainSpecies_j"] != "")
    groups = {"All": p, "Same species": p[both & (p["mainSpecies_i"] == p["mainSpecies_j"])],
              "Different species": p[both & (p["mainSpecies_i"] != p["mainSpecies_j"])],
              "Within compartment": p[p["across"] == 0], "Between compartments": p[p["across"] == 1],
              "Low brightness contrast": p[p["lum_diff"] < LOW_LUM]}
    steps = []
    for name, g in groups.items():
        ok = g["h_diff"].notna()
        L = g.loc[ok, "shared_m"]
        steps.append({"boundary": name, "above_2m_pct": 100 * L[g.loc[ok, "h_diff"] > 2].sum() / L.sum(),
                      "above_5m_pct": 100 * L[g.loc[ok, "h_diff"] > 5].sum() / L.sum()})

    # stands felled without the map being updated
    s = stands.assign(age_flight=stands["flight_year"] - stands["year"])
    s = s[(s["age_flight"] >= 0) & ~s["mainSpecies"].isin(NOT_A_SPECIES)]   # planted before the flight
    short_old = s[(s["h_median"] < SHORT_M) & (s["age_flight"] > OLD_Y)]
    N.update(stands_checked_for_felling=len(s), short_old=len(short_old), short_old_ha=short_old["area_ha"].sum())
    return {"table_3_3_per_forest": forests.reset_index(), "table_3_4": pd.DataFrame(steps),
            "chm_per_species": by_species.rename("median_height_m").reset_index()}


# ---------------- inspection and data used ------------------------------------

# Counts the forests that are excluded and the ones that are used.
def data_used(df, cfg, N) -> dict:
    excluded = set(cfg["data"]["exclude_areas"])
    ex = df[df["area_id"].isin(excluded)]
    N.update(excluded_forests=ex["area_id"].nunique(), excluded_sections=len(ex), excluded_ha=ex["area_ha"].sum(),
             excluded_sections_pct=100 * len(ex) / len(df), excluded_area_pct=100 * ex["area_ha"].sum() /
             df["area_ha"].sum())
    kept = df[~df["area_id"].isin(excluded)]
    t = kept.groupby("estate", sort=False).agg(forests=("area_id", "nunique"), sections=("id", "size"),
                                               area_ha=("area_ha", "sum")).reset_index()
    excl = df[df["area_id"].isin(excluded)].groupby("area_id").agg(estate=("estate", "first"),
                                                                   forest=("forest", "first"), sections=("id", "size"))

    # the extra test forest(s), compared with Hinge
    for a in data.load_areas(cfg["data"]["extra_dir"]):
        ha = np.array([shape(transform_geom("EPSG:4326", METRIC, mapping(make_valid(shape(s["geometry"]))))).area
                       for s in a.sections]) / 1e4
        name = cfg["analysis"]["estate_names"].get(data.estate(a.id), a.name)
        N.update({f"{name}_sections": len(ha), f"{name}_ha": ha.sum(), f"{name}_median_ha": np.median(ha),
                  f"{name}_under_02_pct": 100 * (ha < .2).mean()})
    hinge = df.loc[df["estate"] == "Hinge", "area_ha"]
    N.update(Hinge_median_ha=hinge.median(), Hinge_under_02_pct=100 * (hinge < .2).mean())
    return {"table_3_5": t, "table_b_3": excl.reset_index()}


# ---------------- attributes as received --------------------------------------

# Counts how often each field is filled in.
def attributes(cfg) -> dict:
    raw = raw_records(cfg["data"]["local_dir"])
    skip = set(cfg["analysis"]["data_exclude"])
    ids = {s["properties"]["id"] for a in data.load_areas(cfg["data"]["local_dir"])
           if a.id not in skip for s in a.sections}
    recs = [raw[i] for i in ids]

    def filled(v):
        return not (v is None or v == "" or v == [] or v == {})

    fields = sorted({k for r in recs for k in r} - {"coordinates", "bbox"})
    b1 = pd.DataFrame([{"field": k, "present": sum(filled(r.get(k)) for r in recs)} for k in fields])
    stands = [s for r in recs for s in (r.get("stands") or [])]
    sfields = sorted({k for s in stands for k in s})
    # nested stand records: 0 counts as not filled (numbers such as height, diameter, treeCount)
    b2 = pd.DataFrame([{"field": k, "filled": sum(filled(s.get(k)) and s.get(k) != 0 for s in stands)}
                       for k in sfields])
    return {"table_b_1": b1, "table_b_2": b2.assign(records=len(stands))}


# ---------------- main --------------------------------------------------------

def main(cfg: dict, log=print):
    out = out_dir(cfg, "data")
    cache = out_dir(cfg, "data", "cache")
    N = {}
    log("=== data: sections and neighbours")
    df, _ = load_sections(cfg)
    pairs = neighbour_pairs(df)
    N["forests"] = df["area_id"].nunique()
    tables = stand_maps(df, pairs, cfg, N)
    log("=== data: orthophotos")
    tables.update(orthophoto(df, pairs, cfg, N, cache, log))
    log("=== data: elevation model")
    tables.update(elevation(df, pairs, cfg, N, cache, log))
    tables.update(data_used(df, cfg, N))
    tables.update(attributes(cfg))

    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    pd.Series(N, name="value").rename_axis("number").to_csv(out / "numbers.csv")
    from analysis import figures as fig
    fig.data_figures(df, cfg, tables, cache)
