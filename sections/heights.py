"""

This is the script that fetches the canopy height for a forest. It is not used in the final system, only in the
commented-out versions with height.

The Danish elevation model comes in two versions: the terrain, and the surface including trees and buildings.
The canopy height is the surface minus the terrain. Both are downloaded in tiles of 800 x 800 m, and each tile is
only downloaded once.

The heights are averaged to one value for each cell of the label grid. Cells with no data are left empty (NaN).

Needs a Datafordeler API key to work.

Sources:
  - Elevation model: Klimadatastyrelsen, Danmarks Højdemodel (DHM terræn and overflade), via Datafordeleren
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import requests
import shapely
from affine import Affine
from rasterio.io import MemoryFile
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape

from sections.imagery import api_key

WCS = "https://wcs.datafordeler.dk/DHMNedboer/dhm_wcs/1.0.0/WCS"
COVERAGES = {"dtm": "dhm_terraen", "dsm": "dhm_overflade"}
RES, TILE_M, BUFFER_M = 0.4, 800, 50.0
SCALE = 4                     # fine cells per label cell side


# ---------------- fetching tiles ----------------------------------------------

# Finds which tiles are needed to cover the forest and 50 m around it.
def _tiles(area) -> list[tuple[int, int]]:
    outline = shapely.buffer(shape(transform_geom("EPSG:4326", "EPSG:25832", mapping(area.outline))), BUFFER_M)
    x0, y0, x1, y1 = outline.bounds
    return [(x, y) for x in range(int(x0 // TILE_M * TILE_M), int(x1) + 1, TILE_M)
            for y in range(int(y0 // TILE_M * TILE_M), int(y1) + 1, TILE_M)
            if outline.intersects(shapely.box(x, y, x + TILE_M, y + TILE_M))]


# Downloads one tile. Tries again a few times if it fails, and never prints the address, as it contains the key.
def _get(params, what, tries=6) -> bytes:
    for k in range(tries):
        try:
            r = requests.get(WCS, params=params, timeout=180)
            if r.ok and r.content[:4] in (b"II*\x00", b"MM\x00*"):   # TIFF magic bytes
                return r.content
            status = f"HTTP {r.status_code}" + (" (not data)" if r.ok else "")
        except requests.RequestException as e:
            status = type(e).__name__
        print(f"    {what}: {status}, retry {k + 1}/{tries - 1}", flush=True)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{what}: giving up after {tries} tries")


# Saves a tile. Written to a temporary file first, so a stopped job does not leave half a file.
def _save_tiff(content: bytes, path: Path):
    import rasterio
    with MemoryFile(content) as mem, mem.open() as src:
        profile = src.profile | {"compress": "deflate", "predictor": 3, "tiled": True,
                                 "blockxsize": 512, "blockysize": 512}
        a = src.read(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(a, 1)
    tmp.rename(path)


# Downloads all tiles for a forest that are not there already.
def fetch_tiles(area, dhm_dir, log=print):
    tiles = _tiles(area)
    todo = [(kind, t) for kind in COVERAGES for t in tiles
            if not (Path(dhm_dir) / kind / f"{t[0]}_{t[1]}.tif").exists()]
    if not todo:
        return
    key = api_key()
    log(f"  {area.name}: {len(tiles)} elevation tiles of {TILE_M} m per model, {len(todo)} to fetch")
    for kind, (x, y) in todo:
        params = dict(
            service="WCS", version="1.0.0", request="GetCoverage", coverage=COVERAGES[kind], crs="epsg:25832",
            bbox=f"{x},{y},{x + TILE_M},{y + TILE_M}", width=int(TILE_M / RES), height=int(TILE_M / RES),
            format="GTiff", apikey=key,
        )
        content = _get(params, f"{kind} {x}_{y}")
        _save_tiff(content, Path(dhm_dir) / kind / f"{x}_{y}.tif")


# ---------------- canopy height on the grid -----------------------------------

# Calculates the canopy height from the tiles and places it on the grid.
def chm_on_grid(transform, shape_, dhm_dir) -> np.ndarray:
    from rasterio.merge import merge
    from rasterio.warp import Resampling, reproject, transform_bounds

    h, w = shape_
    x0, y0, x1, y1 = transform_bounds("EPSG:3857", "EPSG:25832", transform.c, transform.f + transform.e * h,
                                      transform.c + transform.a * w, transform.f)
    tiles = [(x, y) for x in range(int(x0 // TILE_M * TILE_M), int(x1) + 1, TILE_M)
             for y in range(int(y0 // TILE_M * TILE_M), int(y1) + 1, TILE_M)]

    out = {}
    for kind in ("dsm", "dtm"):
        paths = [str(Path(dhm_dir) / kind / f"{x}_{y}.tif") for x, y in tiles
                 if (Path(dhm_dir) / kind / f"{x}_{y}.tif").exists()]
        if not paths:
            return np.full(shape_, np.nan, np.float32)
        mosaic, mosaic_transform = merge(paths, bounds=(x0, y0, x1, y1), res=RES, nodata=np.nan, dtype="float32")
        dst = np.full(shape_, np.nan, np.float32)
        reproject(mosaic[0], dst, src_transform=mosaic_transform, src_crs="EPSG:25832", src_nodata=np.nan,
                  dst_transform=transform, dst_crs="EPSG:3857", dst_nodata=np.nan,
                  resampling=Resampling.average)
        out[kind] = dst
    return np.clip(out["dsm"] - out["dtm"], 0, None)


# Where the canopy height of a forest is saved.
def fine_path(cfg: dict, area_id: str) -> Path:
    return Path(cfg["heights"]["path"].format(run=cfg["data"]["run"], area=area_id))


# Returns the canopy height for each cell in a forest. Everything missing is downloaded and calculated first.
def canopy_height(forest, cfg: dict, fetch=True, log=print) -> np.ndarray:
    path = fine_path(cfg, forest.area.id)
    t_fine = forest.fwd * Affine.scale(forest.label_px // SCALE)
    H, W = forest.shape[0] * SCALE, forest.shape[1] * SCALE

    if not path.exists():
        dhm_dir = cfg["heights"]["dhm_dir"]
        if fetch:
            fetch_tiles(forest.area, dhm_dir, log)
        chm = chm_on_grid(t_fine, (H, W), dhm_dir).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, chm=chm, transform=np.array(tuple(t_fine)[:6]), crs="EPSG:3857")

    z = np.load(path)
    if not np.allclose(z["transform"], tuple(t_fine)[:6]) or z["chm"].shape[:2] != (H, W):
        raise SystemExit(f"{path}: canopy-height grid does not match the forest's label grid")

    # mean of the known fine cells per label cell
    blocks = z["chm"].astype(np.float32).reshape(forest.shape[0], SCALE, forest.shape[1], SCALE)
    known = np.isfinite(blocks).sum((1, 3))
    with np.errstate(invalid="ignore"):
        return np.where(known > 0, np.nansum(blocks, (1, 3)) / np.maximum(known, 1), np.nan).astype(np.float32)
