#!/usr/bin/env python3
"""
Crop the full LAS to the focus area, download satellite imagery for texture and
detection, and produce scene.las + texture.png.

Usage:
    python3 prep_scene.py
    python3 prep_scene.py --tile-provider gee --gee-project YOUR_PROJECT
    python3 prep_scene.py --tile-provider mapbox --mapbox-token YOUR_TOKEN
    python3 prep_scene.py --center-latlon 35.7275 -78.6960 --crop-size-m 300 300

    pip install laspy numpy Pillow pyproj earthengine-api
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Mapping

import laspy
import numpy as np
from PIL import Image
from pyproj import Transformer

try:
    import ee
except ImportError:
    ee = None

INPUT_LAS = "Whole project/NC-State.las"
OUTPUT_LAS = "scene.las"
OUTPUT_TEXTURE = "texture.png"
DEFAULT_ENV_FILE = ".env"
DEFAULT_EE_CONFIG = Path.home() / ".config" / "earthengine" / "credentials"

CENTER_LAT = 35.72750947
CENTER_LON = -78.69595819
CROP_HALF_W_M = 600.0
CROP_HALF_H_M = 600.0

TEXTURE_SIZE = 4096
TILE_ZOOM = 18
NAIP_COLLECTION = "USDA/NAIP/DOQQ"
GEE_MAX_REQUEST_BYTES = 45 * 1024 * 1024
GEE_EST_BYTES_PER_PIXEL = 6

FT_TO_M = 0.3048006096012192


def lonlat_to_epsg2264(lon: float, lat: float) -> tuple[float, float]:
    tx = Transformer.from_crs("EPSG:4326", "EPSG:2264", always_xy=True)
    return tx.transform(lon, lat)


def epsg2264_to_lonlat(x_ft: float, y_ft: float) -> tuple[float, float]:
    """EPSG:2264 (US survey feet) -> WGS-84 (lon, lat)."""
    tx = Transformer.from_crs("EPSG:2264", "EPSG:4326", always_xy=True)
    return tx.transform(x_ft, y_ft)


def load_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value

    creds_path = values.get("GOOGLE_APPLICATION_CREDENTIALS")
    if creds_path:
        path_obj = Path(creds_path)
        if not path_obj.is_absolute():
            values["GOOGLE_APPLICATION_CREDENTIALS"] = str((env_path.parent / path_obj).resolve())
    return values


def load_earth_engine_config(config_path: Path = DEFAULT_EE_CONFIG) -> dict[str, str]:
    if not config_path.exists():
        return {}
    try:
        import json
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    values: dict[str, str] = {}
    for key in ("project", "refresh_token", "scopes", "redirect_uri"):
        value = raw.get(key)
        if isinstance(value, str) and value:
            values[key] = value
    return values


def apply_runtime_env(env_values: Mapping[str, str]) -> None:
    for key in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_EARTH_PROJECT",
    ):
        value = env_values.get(key)
        if value and key not in os.environ:
            os.environ[key] = value


def config_value(cli_value: str | None, env_values: Mapping[str, str], *env_keys: str) -> str | None:
    if cli_value:
        return cli_value
    for key in env_keys:
        value = env_values.get(key) or os.environ.get(key)
        if value:
            return value
    return None


def resolve_tile_provider(
    requested_provider: str,
    env_values: Mapping[str, str],
    ee_config: Mapping[str, str],
) -> str:
    if requested_provider != "auto":
        return requested_provider
    if ee_config.get("refresh_token") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return "gee"
    return "esri"


def bbox_ft_to_lonlat_bounds(bbox_ft: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = bbox_ft
    west, north = epsg2264_to_lonlat(xmin, ymax)
    east, south = epsg2264_to_lonlat(xmax, ymin)
    return west, south, east, north


def target_dimensions(
    bbox_ft: tuple[float, float, float, float],
    target_size: int,
) -> tuple[int, int]:
    xmin, ymin, xmax, ymax = bbox_ft
    width = max(1.0, xmax - xmin)
    height = max(1.0, ymax - ymin)
    longest = max(width, height)
    width_px = max(1, int(round(target_size * width / longest)))
    height_px = max(1, int(round(target_size * height / longest)))
    return width_px, height_px


def split_extent(total: int, parts: int) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    for idx in range(parts):
        start = int(round(total * idx / parts))
        end = int(round(total * (idx + 1) / parts))
        if end > start:
            bounds.append((start, end))
    return bounds


def gee_tile_grid(width_px: int, height_px: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    max_pixels_per_request = max(1, GEE_MAX_REQUEST_BYTES // GEE_EST_BYTES_PER_PIXEL)
    tiles = max(1, int(math.ceil((width_px * height_px) / max_pixels_per_request)))
    x_parts = max(1, int(math.ceil(math.sqrt(tiles * width_px / max(height_px, 1)))))
    y_parts = max(1, int(math.ceil(tiles / x_parts)))
    return split_extent(width_px, x_parts), split_extent(height_px, y_parts)


def _latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2 ** zoom
    tx = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    ty = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return tx, ty


def _latlon_to_pixel(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2 ** zoom
    px = (lon + 180.0) / 360.0 * n * 256
    lat_r = math.radians(lat)
    py = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n * 256
    return px, py


def _tile_url(tx: int, ty: int, zoom: int, provider: str, token: str | None) -> str:
    if provider == "mapbox":
        if not token:
            raise ValueError("Mapbox requires --mapbox-token or MAPBOX_TOKEN in .env")
        return (
            f"https://api.mapbox.com/v4/mapbox.satellite/"
            f"{zoom}/{tx}/{ty}.jpg90?access_token={token}"
        )
    return (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        f"World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
    )


def _fetch_image(url: str, retries: int = 2) -> Image.Image | None:
    headers = {"User-Agent": "Mozilla/5.0 (LiDAR-Scene-Builder)"}
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as exc:
            if attempt == retries:
                print(f"    WARN image request failed: {exc}")
                return None
            time.sleep(0.3)
    return None


def download_web_tiles(
    bbox_ft: tuple[float, float, float, float],
    zoom: int,
    provider: str,
    token: str | None,
    output_path: Path,
    target_size: int,
) -> bool:
    west, south, east, north = bbox_ft_to_lonlat_bounds(bbox_ft)
    print(f"  WGS-84 NW ({north:.6f}, {west:.6f})  SE ({south:.6f}, {east:.6f})")

    tx0, ty0 = _latlon_to_tile(north, west, zoom)
    tx1, ty1 = _latlon_to_tile(south, east, zoom)
    n_tiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    print(f"  Downloading {n_tiles} tiles at zoom {zoom} ({provider}) ...")

    tile_width = 256
    img_w = (tx1 - tx0 + 1) * tile_width
    img_h = (ty1 - ty0 + 1) * tile_width
    stitched = Image.new("RGB", (img_w, img_h), (128, 128, 128))
    downloaded = 0

    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = _fetch_image(_tile_url(tx, ty, zoom, provider, token))
            if tile is None:
                continue
            tile = tile.resize((tile_width, tile_width), Image.Resampling.LANCZOS)
            stitched.paste(tile, ((tx - tx0) * tile_width, (ty - ty0) * tile_width))
            downloaded += 1

    print(f"  Downloaded {downloaded}/{n_tiles} tiles")
    if downloaded == 0:
        print("  ERROR: no tiles downloaded")
        return False

    nw_px, nw_py = _latlon_to_pixel(north, west, zoom)
    se_px, se_py = _latlon_to_pixel(south, east, zoom)
    ox, oy = tx0 * tile_width, ty0 * tile_width
    crop = (
        int(nw_px - ox),
        int(nw_py - oy),
        int(se_px - ox),
        int(se_py - oy),
    )
    crop = (
        max(0, crop[0]),
        max(0, crop[1]),
        min(img_w, crop[2]),
        min(img_h, crop[3]),
    )
    cropped = stitched.crop(crop)
    longest = max(cropped.size)
    if longest > target_size:
        scale = target_size / longest
        cropped = cropped.resize(
            (
                max(1, int(round(cropped.width * scale))),
                max(1, int(round(cropped.height * scale))),
            ),
            Image.Resampling.LANCZOS,
        )

    cropped.save(output_path)
    print(f"  Saved {output_path} ({cropped.width}x{cropped.height})")
    return True


def initialize_earth_engine(api_key: str | None, project: str | None) -> str:
    if ee is None:
        raise RuntimeError("earthengine-api is not installed")

    attempts: list[tuple[str, dict[str, str | None]]] = []
    if project:
        attempts.append(("persistent credentials", {"project": project}))
    attempts.append(("persistent credentials (implicit project)", {}))
    if api_key and project:
        attempts.append(
            (
                "api-key only",
                {
                    "credentials": None,
                    "cloud_api_key": api_key,
                    "project": project,
                },
            )
        )
    if api_key:
        attempts.append(
            (
                "api-key + persistent credentials",
                {
                    "cloud_api_key": api_key,
                    "project": project,
                },
            )
        )
    errors: list[str] = []
    for label, kwargs in attempts:
        ee.Reset()
        try:
            ee.Initialize(**kwargs)
            return label
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise RuntimeError(" | ".join(errors))


def download_gee_texture(
    bbox_ft: tuple[float, float, float, float],
    output_path: Path,
    target_size: int,
    api_key: str | None,
    project: str | None,
) -> bool:
    west, south, east, north = bbox_ft_to_lonlat_bounds(bbox_ft)
    print(f"  WGS-84 NW ({north:.6f}, {west:.6f})  SE ({south:.6f}, {east:.6f})")

    init_mode = initialize_earth_engine(api_key=api_key, project=project)
    print(f"  Earth Engine initialized via {init_mode}")

    region = ee.Geometry.BBox(west, south, east, north)
    collection = ee.ImageCollection(NAIP_COLLECTION).filterBounds(region)
    count = int(collection.size().getInfo())
    if count == 0:
        print(f"  WARN no {NAIP_COLLECTION} imagery intersects the scene bbox")
        return False

    latest_ts = collection.aggregate_max("system:time_start").getInfo()
    latest_date = ee.Date(latest_ts)
    latest_year = int(latest_date.format("YYYY").getInfo())
    latest_label = latest_date.format("YYYY-MM-dd").getInfo()

    latest_collection = (
        collection
        .filter(ee.Filter.calendarRange(latest_year, latest_year, "year"))
        .sort("system:time_start")
    )
    latest_count = int(latest_collection.size().getInfo())
    if latest_count == 0:
        latest_collection = collection.sort("system:time_start")
        latest_count = count

    image = latest_collection.select(["R", "G", "B"]).mosaic().clip(region)
    width_px, height_px = target_dimensions(bbox_ft, target_size)
    x_tiles, y_tiles = gee_tile_grid(width_px, height_px)
    print(
        f"  Downloading latest {NAIP_COLLECTION} imagery "
        f"({latest_label}, {latest_count} source tile(s)) as "
        f"{len(x_tiles)}x{len(y_tiles)} request tile(s) ..."
    )

    stitched = Image.new("RGB", (width_px, height_px))
    for y_idx, (py0, py1) in enumerate(y_tiles):
        north_t = north - (north - south) * (py0 / height_px)
        south_t = north - (north - south) * (py1 / height_px)
        for x_idx, (px0, px1) in enumerate(x_tiles):
            west_t = west + (east - west) * (px0 / width_px)
            east_t = west + (east - west) * (px1 / width_px)
            params = {
                "region": [west_t, south_t, east_t, north_t],
                "dimensions": f"{px1 - px0}x{py1 - py0}",
                "format": "jpg",
                "min": 0,
                "max": 255,
            }
            url = image.getThumbURL(params)
            tile = _fetch_image(url)
            if tile is None:
                print(f"  ERROR: Earth Engine tile {x_idx + 1},{y_idx + 1} download failed")
                return False
            if tile.size != (px1 - px0, py1 - py0):
                tile = tile.resize((px1 - px0, py1 - py0), Image.Resampling.LANCZOS)
            stitched.paste(tile, (px0, py0))

    stitched.save(output_path)
    print(f"  Saved {output_path} ({stitched.width}x{stitched.height})")
    return True


def crop_las(
    input_path: Path,
    output_path: Path,
    bbox_ft: tuple[float, float, float, float],
) -> bool:
    xmin, ymin, xmax, ymax = bbox_ft
    print(f"[prep] Reading {input_path.name} ...")
    las = laspy.read(str(input_path))
    x = np.asarray(las.x)
    y = np.asarray(las.y)
    mask = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    n_keep = int(mask.sum())
    print(f"[prep] Keeping {n_keep:,} of {len(x):,} points ({100 * n_keep / len(x):.1f}%)")
    if n_keep == 0:
        print("ERROR: no points in crop window", file=sys.stderr)
        return False

    cropped = las.points[mask]
    header = laspy.LasHeader(
        point_format=las.header.point_format,
        version=las.header.version,
    )
    header.offsets = las.header.offsets
    header.scales = las.header.scales
    for vlr in las.header.vlrs:
        header.vlrs.append(vlr)
    out = laspy.LasData(header)
    out.points = cropped
    out.write(str(output_path))
    print(f"[prep] Wrote {output_path}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop LAS + download satellite texture for build_sionna_scene.py",
    )
    parser.add_argument("--input", default=INPUT_LAS)
    parser.add_argument("--output-las", default=OUTPUT_LAS)
    parser.add_argument("--output-texture", default=OUTPUT_TEXTURE)
    parser.add_argument(
        "--center-latlon",
        type=float,
        nargs=2,
        metavar=("LAT", "LON"),
        default=[CENTER_LAT, CENTER_LON],
    )
    parser.add_argument(
        "--crop-size-m",
        type=float,
        nargs=2,
        metavar=("HALF_W", "HALF_H"),
        default=[CROP_HALF_W_M, CROP_HALF_H_M],
    )
    parser.add_argument("--texture-size", type=int, default=TEXTURE_SIZE)
    parser.add_argument(
        "--tile-provider",
        choices=["auto", "esri", "mapbox", "gee"],
        default="auto",
        help="Texture source: auto prefers Earth Engine when cached EE credentials are available",
    )
    parser.add_argument(
        "--mapbox-token",
        default=None,
        help="Mapbox access token (required if --tile-provider mapbox)",
    )
    parser.add_argument(
        "--gee-api-key",
        default=None,
        help="Optional Earth Engine Cloud API key override. Normally not needed after earthengine authenticate",
    )
    parser.add_argument(
        "--gee-project",
        default=None,
        help="Earth Engine Cloud project override. Defaults to GOOGLE_EARTH_PROJECT/GOOGLE_CLOUD_PROJECT",
    )
    parser.add_argument(
        "--env-file",
        default=DEFAULT_ENV_FILE,
        help=f"Optional env file to read provider credentials from (default: {DEFAULT_ENV_FILE})",
    )
    parser.add_argument(
        "--zoom",
        type=int,
        default=TILE_ZOOM,
        help=f"Tile zoom level for ESRI/Mapbox downloads (default: {TILE_ZOOM})",
    )
    parser.add_argument(
        "--lidar-texture",
        action="store_true",
        help="Use LiDAR RGB instead of satellite tiles",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    input_path = script_dir / args.input
    output_las = script_dir / args.output_las
    output_tex = script_dir / args.output_texture

    env_path = Path(args.env_file)
    if not env_path.is_absolute():
        env_path = script_dir / env_path
    env_values = load_env_file(env_path)
    ee_config = load_earth_engine_config()
    if env_values:
        apply_runtime_env(env_values)
        print(f"[prep] Loaded environment from {env_path}")
    if ee_config.get("refresh_token"):
        print(f"[prep] Found Earth Engine credentials in {DEFAULT_EE_CONFIG}")

    if not input_path.exists():
        print(f"ERROR: {input_path} not found", file=sys.stderr)
        return 1

    lat, lon = args.center_latlon
    half_w, half_h = args.crop_size_m
    print(f"[prep] Centre lat/lon: {lat}, {lon}")
    cx, cy = lonlat_to_epsg2264(lon, lat)
    print(f"[prep] Centre in EPSG:2264: ({cx:.2f}, {cy:.2f}) ft")

    half_w_ft = half_w / FT_TO_M
    half_h_ft = half_h / FT_TO_M
    bbox_ft = (
        cx - half_w_ft,
        cy - half_h_ft,
        cx + half_w_ft,
        cy + half_h_ft,
    )

    if not crop_las(input_path, output_las, bbox_ft):
        return 1

    if args.lidar_texture:
        print("[prep] Generating LiDAR RGB texture ...")
        print("[prep] LiDAR texture generation is unchanged in this script.")
        return 0

    gee_api_key = config_value(args.gee_api_key, env_values, "GOOGLE_EARTH_API_KEY")
    gee_project = config_value(
        args.gee_project,
        env_values,
        "GOOGLE_EARTH_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
    )
    if not gee_project:
        gee_project = ee_config.get("project")
    mapbox_token = config_value(
        args.mapbox_token,
        env_values,
        "MAPBOX_TOKEN",
        "MAPBOX_ACCESS_TOKEN",
    )
    provider = resolve_tile_provider(args.tile_provider, env_values, ee_config)
    print(f"[prep] Downloading texture via {provider} ...")

    ok = False
    if provider == "gee":
        try:
            ok = download_gee_texture(
                bbox_ft=bbox_ft,
                output_path=output_tex,
                target_size=args.texture_size,
                api_key=gee_api_key,
                project=gee_project,
            )
        except Exception as exc:
            print(f"[prep] Earth Engine download failed: {exc}")
            if not gee_project:
                print("[prep] Earth Engine usually also needs a Cloud project. Run: earthengine set_project YOUR_PROJECT_ID")
            if args.tile_provider == "auto":
                print("[prep] Falling back to ESRI web tiles ...")
                ok = download_web_tiles(
                    bbox_ft=bbox_ft,
                    zoom=args.zoom,
                    provider="esri",
                    token=None,
                    output_path=output_tex,
                    target_size=args.texture_size,
                )
    else:
        ok = download_web_tiles(
            bbox_ft=bbox_ft,
            zoom=args.zoom,
            provider=provider,
            token=mapbox_token,
            output_path=output_tex,
            target_size=args.texture_size,
        )

    if not ok:
        print("[prep] Texture download failed", file=sys.stderr)
        return 1

    print("\n[prep] Done!")
    print("  1. python3 build_sionna_scene.py")
    print("  2. Copy export/ to your Blender machine")
    print("  3. Run export/import_sionna_scene.py in Blender 4.x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
