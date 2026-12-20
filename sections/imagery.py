"""

This script is the one that fetches the orthophoto mosaics for each forest area.

They are fetched from Datafordeleren, which is a new version of Dataforsyningen used at the start.

The tiles are fetched in the EPSG: 3857 system. At zoom level 18 each pixel is about 0.33 m.
The zoom level was chosen to more closely match the resolution that the pretrained DINO model was trained on.

The tiles are stitched into one mosaic covering the forest's bbox plus a ~30-50 m margin. 

Needs a Datafordeler API key to work.


Saved as <area>_z18_rgb.npz: rgb (H, W, 3) uint8 and the forward transform (mosaic px -> EPSG:3857 metres,
affine 6-tuple).

Sources:
  - Orthophoto: Klimadatastyrelsen / GeoDanmark, Ortofoto forår 2025, via Datafordeleren
  - lon/lat -> tile index: the standard Web Mercator tiling,
    https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames
"""
from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

WMS = "https://wms.datafordeler.dk/GeoDanmarkOrto/orto_foraar/1.0.0/WMS"
LAYER = "geodanmark_2025_12_5cm"
TOKEN = "DATAFORDELEREN_TOKEN"
MERC = 20037508.342789244       # EPSG:3857 half-width (m)
TILE = 256

# This ensures that mosaic is slightly larger than the forest area,
# so that the model can see the edges of the forest.
MARGIN_DEG = 0.0005 


# ---------------- helpers -----------------------------------------------------

# Finds the Datafordeler key in the environment or in a .env file. The key is never printed.
def api_key() -> str:
    if os.environ.get(TOKEN, "").strip():
        return os.environ[TOKEN].strip()
    for env in (Path(".env"), Path("..") / ".env"):
        if not env.exists():
            continue
        for line in env.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip().removeprefix("export ").strip() == TOKEN and value.strip():
                return value.strip().strip("\"'")
    raise SystemExit(f"set {TOKEN} (environment or .env)")


# Downloads one 256 x 256 px tile from the orthophoto service and returns it as an RGB array.
def _tile(session, token, z, x, y) -> np.ndarray:
    size = 2 * MERC / 2 ** z
    bbox = (-MERC + x * size, MERC - (y + 1) * size, -MERC + (x + 1) * size, MERC - y * size)
    params = dict(
        service="WMS", version="1.3.0", request="GetMap", layers=LAYER, styles="", crs="EPSG:3857",
        bbox=",".join(f"{v:.3f}" for v in bbox), width=TILE, height=TILE, format="image/jpeg", apikey=token,
    )
    r = session.get(WMS, timeout=10, params=params)
    r.raise_for_status()
    if not r.headers.get("Content-Type", "").startswith("image/"):   # WMS errors come as XML with HTTP 200
        raise requests.RequestException("no image returned")
    return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))


# Converts a longitude and latitude to the number of the tile that covers that point.
def _deg2tile(lon, lat, z) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


# ---------------- mosaic ------------------------------------------------------

# Downloads all tiles covering the forest plus a small margin, and puts them together in one image.
# Saved together with the transform, which converts a pixel position to a position on the map. 
# The failed tiles are left black, because I had difficulty getting it to return everything in one go.
# Would also be annoying for users if the whole process failed because of one download, should probably be retried a few times before giving up.

def save_mosaic(path, bbox, zoom=18, log=print):
    token = api_key()
    lon0, lat0 = bbox[0] - MARGIN_DEG, bbox[1] - MARGIN_DEG
    lon1, lat1 = bbox[2] + MARGIN_DEG, bbox[3] + MARGIN_DEG
    x0, y0 = _deg2tile(lon0, lat1, zoom)
    x1, y1 = _deg2tile(lon1, lat0, zoom)

    rgb = np.zeros(((y1 - y0 + 1) * TILE, (x1 - x0 + 1) * TILE, 3), np.uint8)
    failed, session = 0, requests.Session()
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            rows = slice((ty - y0) * TILE, (ty - y0 + 1) * TILE)
            cols = slice((tx - x0) * TILE, (tx - x0 + 1) * TILE)
            try:
                rgb[rows, cols] = _tile(session, token, zoom, tx, ty)
            except (requests.RequestException, OSError):
                failed += 1
    if failed:
        log(f"    warning: {failed} tiles failed (left black)")

    size = 2 * MERC / 2 ** zoom
    fwd = (size / TILE, 0.0, -MERC + x0 * size, 0.0, -size / TILE, MERC - y0 * size)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rgb=rgb, transform=np.array(fwd))
