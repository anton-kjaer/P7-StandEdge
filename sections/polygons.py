"""

This is the script that turns the final sections into polygons, so they can be opened on a map.

The polygons are cut to the outline drawn by the user. At the end they are checked: they have to be valid,
not overlap each other, and cover the whole forest.

Sources:
  - Raster to polygons: rasterio.features.shapes; geometry operations: shapely (GEOS)
"""
from __future__ import annotations

import numpy as np
import shapely
from affine import Affine
from rasterio.features import shapes as raster_shapes
from rasterio.warp import transform_geom
from scipy.ndimage import distance_transform_edt
from shapely.geometry import mapping, shape

from sections.dataset import polygonal

METRIC_CRS = "EPSG:25832"


# Makes one polygon for each section, with a number and its area in hectares.
# The borders are not smoothed, so up close they look like small steps. If each polygon was smoothed on its own,
# there could be small gaps between neighbours.
def to_geojson(labels: np.ndarray, scale: int, mosaic_transform, outline) -> dict:
    # cells outside the mask take the nearest region
    if (labels == 0).any():
        idx = distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels = labels[tuple(idx)]

    # trace the cells of each region, in metres
    transform = mosaic_transform * Affine.scale(scale)
    by_region = {}
    for geom, value in raster_shapes(labels.astype(np.int32), mask=labels > 0, transform=transform):
        by_region.setdefault(int(value), []).append(shape(transform_geom("EPSG:3857", METRIC_CRS, geom)))

    outline_m = shapely.make_valid(shape(transform_geom("EPSG:4326", METRIC_CRS, mapping(outline))))
    outline_m = shapely.union_all([p for p in getattr(outline_m, "geoms", [outline_m])
                                   if p.geom_type in ("Polygon", "MultiPolygon")])

    features = []
    for region, parts in sorted(by_region.items()):
        # snapped to a 1 mm grid, so shared edges stay shared and GEOS cannot return only lines
        geom = shapely.make_valid(shapely.intersection(shapely.union_all(parts), outline_m, grid_size=1e-3))
        polys = [p for p in getattr(geom, "geoms", [geom]) if p.geom_type == "Polygon"]
        if not polys:
            continue
        geom = shapely.MultiPolygon(polys) if len(polys) > 1 else polys[0]

        lonlat = transform_geom(METRIC_CRS, "EPSG:4326", mapping(geom))
        if not shape(lonlat).is_valid:    # rings touching at a corner, or rounding in the reprojection
            lonlat = mapping(polygonal(shapely.make_valid(shape(lonlat))))
        features.append({"type": "Feature", "geometry": lonlat,
                         "properties": {"region": region, "area_ha": round(geom.area / 10_000, 3)}})
    return {"type": "FeatureCollection", "features": features}


# Checks the polygons. 99.5% has to be covered, so there is a little room for rounding. It doesn't fix anything.
def validate(fc: dict, outline) -> dict:
    invalid = sum(not shape(f["geometry"]).is_valid for f in fc["features"])
    geoms = [polygonal(shapely.make_valid(shape(transform_geom("EPSG:4326", METRIC_CRS, f["geometry"]))))
             for f in fc["features"]]
    outline_m = polygonal(shapely.make_valid(shape(transform_geom("EPSG:4326", METRIC_CRS, mapping(outline)))))

    union = shapely.union_all(geoms) if geoms else shapely.Polygon()
    overlap = sum(g.area for g in geoms) - union.area
    coverage = union.intersection(outline_m).area / outline_m.area
    out = {"n_polygons": len(geoms), "n_invalid": invalid, "overlap_m2": round(overlap, 3),
           "coverage": round(coverage, 6)}
    out["ok"] = invalid == 0 and overlap <= 1e-6 * outline_m.area + 1.0 and coverage >= 0.995
    return out
