"""
This script loads forests from the two original data sources and
represents each forest as an Area object containing a list of sections.
Each section is represented by a polygon. Maps containing physically
separate forest areas are split into individual forests.

Two original data sources:

  <local_dir>/<mapId>/_doc.json, <local_dir>/<mapId>/features/<id>/_doc.json
      Firestore estate dumps. One map can contain several physically
      separate forests, which are split into individual forests.

  <local_dir>/exports/**/*.json
      GeoJSON exports (CRS84), with one forest per file and the ID
      "x_<estateId>_<mapId>". Management-zone polygons drawn on top
      of the stands are removed.

Only polygons are treated as sections. Lines and points are excluded.
"""

# Imports
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from rasterio.warp import transform_geom
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

METRIC_CRS = "EPSG:25832"   # Coordinate reference system UTM 32N, metres
FOREST_GAP_M = 500          # Maximum distance between section centroids when grouping forests (mainly relevant for Skive and Sønderlund)
OVERLAY_SHARE = 0.5         # Minimum share of a polygon's own area overlapping other polygons for it to be considered an overlay
OVERLAY_MIN_OTHERS = 2      # An overlay must overlap at least two other polygons (only one for non-forest polygons)
SLIVER_SHARE = 0.01         # Ignore overlaps smaller than 1% of the smaller polygon's area
NON_FOREST = {"Ditch", "Track", "Road poly", "Lake", "Field", "Bog", "Building", "Other use", "Trail",
              "Forest Road", "Road", "Car park", "House", "Timber yard", "Heath"}  # Polygon labels that we consider non-forest


# Forests are split into parts if they are physically separated, this is the dataclass that they are stored in. 
@dataclass
class Area:
    id: str # Unique id for area
    name: str
    outline: object # Outline stored as a shapely geometry object                                  
    sections: list = field(default_factory=list)     # List of sections

    # Boundary box around the outline
    @property
    def bbox(self):
        return self.outline.bounds


# geojson to shapely, and a handler for making invalid parts valid.
def _valid(geom):
    g = shape(geom)
    return g if g.is_valid else make_valid(g)


# Finds the estateID for each forest area. Needed to split the data, so that two forests from the same estate don't
# end up being split between training and test. This ensures there is no data leakage.
def estate(area_id: str) -> str:
    if area_id.startswith("x_"):
        return area_id.split("_")[1]
    return area_id.split("__")[0]


# ---------------- Firestore dumps ---------------------------------------------

# Reads one Firestore document and returns its data.
def _load(doc) -> dict:
    return json.loads(Path(doc).read_text())["data"]


# Converts a polygon from the Firestore format to lists of [lon, lat]. The outer ring comes first, then any holes.
def _rings(part) -> list:
    rings = [[[p["lng"], p["lat"]] for p in part["perimeter"]]]
    for k in sorted(part.get("holes") or {}, key=int):
        if part["holes"][k]:
            rings.append([[p["lng"], p["lat"]] for p in part["holes"][k]])
    return rings


# Builds a geojson geometry from the Firestore coordinates. Lines and points return None, as they are not sections.
def _geometry(kind, coords) -> dict | None:
    if kind == "Polygon":
        return {"type": "Polygon", "coordinates": _rings(coords)}
    if kind == "MultiPolygon":
        return {"type": "MultiPolygon", "coordinates": [_rings(coords[k]) for k in sorted(coords, key=int)]}
    return None   # lines and points are not sections


# Collects all sections from one map as geojson features, with their id and main species. 
# Including non-forest polygons, as there would otherwise be gaps in the outline of the forest area.
def map_sections(local_dir, map_id) -> list[dict]:
    features = []
    for doc in sorted((Path(local_dir) / map_id).glob("features/*/_doc.json")):
        d = _load(doc)
        geom = _geometry(d.get("type"), d.get("coordinates"))
        if geom is not None:
            features.append({"type": "Feature", "geometry": geom,
                             "properties": {"id": d.get("id"), "mainSpecies": d.get("mainSpecies")}})
    return features


# Center point of a section, used to find out which sections belong to the same forest.
def _centroid(geometry) -> tuple[float, float]:
    c = _valid(geometry).centroid
    return c.x, c.y


# Groups points that are within gap_m of each other. Points can also be linked through other points,
# so a large forest stays together even if its ends are far apart.
def _cluster_by_gap(points, gap_m) -> list[list[int]]:
    if not points:
        return []
    lat0 = math.radians(sum(p[1] for p in points) / len(points))
    xy = [(lon * 111320 * math.cos(lat0), lat * 110540) for lon, lat in points]   # approx. metres
    parent = list(range(len(xy)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            dx, dy = xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]
            if dx * dx + dy * dy <= gap_m * gap_m:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups = {}
    for i in range(len(xy)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# Loads all forests from the Firestore dumps. If a map has several separate forests, each one gets
# its own id (<mapId>__0, __1 etc). Skive has pretty large distances between its forest areas.
def _dump_forests(local_dir) -> list[tuple]:
    out = []
    for doc in sorted(Path(local_dir).glob("*/_doc.json")):
        m = _load(doc)
        sections = map_sections(local_dir, m["id"])
        if not sections:
            continue
        clusters = _cluster_by_gap([_centroid(f["geometry"]) for f in sections], FOREST_GAP_M)
        if len(clusters) <= 1:
            out.append((m["id"], m["name"], sections))
            continue
        clusters.sort(key=len, reverse=True)
        for k, members in enumerate(clusters):
            out.append((f"{m['id']}__{k}", f"{m['name']} (part {k + 1}/{len(clusters)})",
                        [sections[i] for i in members]))
    return out


# ---------------- GeoJSON exports ---------------------------------------------

# Finds how much each pair of polygons overlap, in square metres.
def _overlap_matrix(geoms) -> np.ndarray:
    n = len(geoms)
    a = np.zeros((n, n))
    tree = shapely.STRtree(geoms)
    for i, j in zip(*tree.query(geoms, predicate="intersects")):
        if i < j:
            a[i, j] = a[j, i] = shapely.intersection(geoms[i], geoms[j]).area
    return a


# Removes management zones drawn on top of the real sections. Management zones have nothing to do with the forest itself,
# and would just break the system of non overlapping sections.
def _drop_overlays(geoms, forest_cat) -> list[int]:
    overlap_area = _overlap_matrix(geoms)
    areas = np.array([g.area for g in geoms])
    overlap_area[overlap_area < SLIVER_SHARE * np.minimum.outer(areas, areas)] = 0   # ignore digitising slivers
    alive = np.ones(len(geoms), bool)
    while True:
        total_overlap = (overlap_area * alive).sum(1) * alive
        for i in np.argsort(-total_overlap):
            share, n = total_overlap[i] / areas[i], int(((overlap_area[i] > 0) & alive).sum())
            if total_overlap[i] == 0:
                return list(np.flatnonzero(alive))
            if share >= OVERLAY_SHARE and (n >= OVERLAY_MIN_OTHERS or (n == 1 and not forest_cat[i])):
                alive[i] = False
                break


# Loads one forest from a geojson export. Skips anything that is not a polygon or is smaller than 1 m2,
# and removes the management zones.
@lru_cache(maxsize=None)
def _export(path) -> tuple:
    fc = json.loads(Path(path).read_text())
    features, geoms = [], []
    for f in fc["features"]:
        if (f.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
            continue
        g = shapely.make_valid(shape(transform_geom("EPSG:4326", METRIC_CRS, f["geometry"])))
        if g.area < 1.0:
            continue
        features.append(f)
        geoms.append(g)

    keep = _drop_overlays(geoms, ["forest" in (f["properties"].get("categories") or []) for f in features])
    props = fc.get("properties", {})
    fid = f"x_{props.get('estateId', 'noestate')}_{props.get('id', Path(path).stem)}"
    sections = [{"type": "Feature", "geometry": features[i]["geometry"],
                 "properties": {"id": features[i]["properties"].get("id"),
                                "mainSpecies": features[i]["properties"].get("mainSpecies")}}
                for i in keep]
    return fid, props.get("name", Path(path).stem), sections


# ---------------- all forests -------------------------------------------------

# Loads all forests from both data sources as Area objects. The outline is all the sections joined together, 
# so that the model does not predict outside the area specified by the user.
def load_areas(local_dir) -> list[Area]:
    found = _dump_forests(local_dir)
    found += [_export(str(p.resolve())) for p in sorted((Path(local_dir) / "exports").glob("**/*.json"))]
    areas = []
    for fid, name, sections in found:
        if sections:
            areas.append(Area(fid, name, unary_union([_valid(s["geometry"]) for s in sections]), sections))
    return areas
