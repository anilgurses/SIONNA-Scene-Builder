#!/usr/bin/env python3
"""
LiDAR point cloud → scene_layout.json + texture + object assets

Reads a LAS point cloud, detects terrain, places the cell tower from a given
location, detects buildings (LangSAM on the satellite texture) and trees
(canopy height model from trees/NC_State_Trees.las), then writes
scene_data.json, scene_layout.json, terrain_texture.png, and packaged object
assets into an export/ directory.

Usage:
    python3 build_sionna_scene.py

Dependencies:
    pip install laspy numpy scipy Pillow pyproj rasterio segment-geospatial
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import laspy
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from pyproj import Transformer

import rasterio
from rasterio.windows import from_bounds

from PIL import Image as PILImage, ImageDraw as PILImageDraw, ImageFilter as PILImageFilter
PILImage.MAX_IMAGE_PIXELS = None

from objects.src.build_assets import build_all_assets
from sionna_scene_objects import (
    ASSET_EXPORT_DIR_NAME,
    DETECTION_CONFIG,
    ENCLOSURE_OBJECT,
    FARM_BUILDING_OBJECT,
    FT_TO_M,
    FENCE_OBJECT,
    HUT_OBJECT,
    PRIMARY_TOWER_NAME,
    RENDER_CONFIG,
    SCENE_LAYOUT_FILENAME,
    TOWER_OBJECT,
    TOWER_REGISTRY,
    TREE_OBJECT,
)

LAS_FILE        = "scene.las"
TEXTURE         = "texture.png"
OBJECT_TEXTURE  = "texture_w_objects.png"
EXPORT_DIR      = "export"
TILE_RES_M      = DETECTION_CONFIG.tile_res_m
EXPORT_TEXTURE_MIN_LONGEST = DETECTION_CONFIG.export_texture_min_longest_px

TREES_DIR       = "trees"
TREES_LAS       = "NC_State_Trees.las"
TREES_DSM       = "NC_State_Trees_dsm.tif"

TOWER_EXCLUDE_PAD = max(FENCE_OBJECT.half_size_x_m, FENCE_OBJECT.half_size_y_m) + 1.0
TOWER_FENCE_HALF_X = FENCE_OBJECT.half_size_x_m
TOWER_FENCE_HALF_Y = FENCE_OBJECT.half_size_y_m
TOWER_ENCLOSURE_W = ENCLOSURE_OBJECT.width_m
TOWER_ENCLOSURE_D = ENCLOSURE_OBJECT.depth_m
TOWER_ENCLOSURE_H = ENCLOSURE_OBJECT.height_m

SCAN_EDGE_BUFFER = DETECTION_CONFIG.scan_edge_buffer_m
BUILDING_FENCE_CLEARANCE = DETECTION_CONFIG.building_fence_clearance_m
TREE_TOWER_EXCLUDE_PAD = DETECTION_CONFIG.tree_tower_exclude_pad_m
TREE_BUILDING_EXCLUDE_PAD = DETECTION_CONFIG.tree_building_exclude_pad_m

TREE_MIN_HT_M = DETECTION_CONFIG.tree_min_height_m
TREE_MAX_HT_M = DETECTION_CONFIG.tree_max_height_m
TREE_PLACE_GRID_M = DETECTION_CONFIG.tree_placement_grid_m
TREE_CROWN_OVERLAP = DETECTION_CONFIG.tree_crown_overlap_ratio

LANGSAM_MAX_SIDE = DETECTION_CONFIG.langsam_max_side_px
LANGSAM_PROMPT = DETECTION_CONFIG.langsam_prompt
LANGSAM_BOX_THR = DETECTION_CONFIG.langsam_box_threshold
LANGSAM_TEXT_THR = DETECTION_CONFIG.langsam_text_threshold
BLD_MIN_AREA_M2 = DETECTION_CONFIG.building_min_area_m2
BLD_MAX_AREA_M2 = DETECTION_CONFIG.building_max_area_m2
BLD_DEFAULT_HT_M = DETECTION_CONFIG.building_default_height_m
BLD_DUP_DIST_M = DETECTION_CONFIG.building_duplicate_distance_m
BLD_MIN_COMPACT = DETECTION_CONFIG.building_min_compactness
BLD_MIN_REAL_HT_M = DETECTION_CONFIG.building_min_real_height_m
BLD_MAX_REAL_HT_M = DETECTION_CONFIG.building_max_real_height_m

SCRIPT_DIR = Path(__file__).resolve().parent


class TerrainDEM:
    def __init__(self, grid, xmin, ymax, res):
        self.grid = grid.astype(np.float64)
        self.xmin, self.ymax, self.res = float(xmin), float(ymax), float(res)
        self.nrows, self.ncols = grid.shape
        self.xmax = self.xmin + (self.ncols - 1) * res
        self.ymin = self.ymax - (self.nrows - 1) * res

    def get_z(self, x, y):
        cf = (x - self.xmin) / self.res
        rf = (self.ymax - y) / self.res
        c0 = max(0, min(int(math.floor(cf)), self.ncols - 2))
        r0 = max(0, min(int(math.floor(rf)), self.nrows - 2))
        fx = max(0., min(1., cf - c0));  fy = max(0., min(1., rf - r0))
        return float(
            self.grid[r0, c0] * (1-fx)*(1-fy) + self.grid[r0, c0+1] * fx*(1-fy)
            + self.grid[r0+1, c0] * (1-fx)*fy + self.grid[r0+1, c0+1] * fx*fy)

    def get_z_array(self, xs, ys):
        cf = (xs - self.xmin) / self.res
        rf = (self.ymax - ys) / self.res
        c0 = np.clip(np.floor(cf).astype(int), 0, self.ncols - 2)
        r0 = np.clip(np.floor(rf).astype(int), 0, self.nrows - 2)
        fx = np.clip(cf - c0, 0, 1);  fy = np.clip(rf - r0, 0, 1)
        return (self.grid[r0, c0]*(1-fx)*(1-fy) + self.grid[r0, c0+1]*fx*(1-fy)
                + self.grid[r0+1, c0]*(1-fx)*fy + self.grid[r0+1, c0+1]*fx*fy)


class SatImage:
    def __init__(self, path, xmin, xmax, ymin, ymax):
        img = PILImage.open(path).convert("RGB")
        self.data = np.array(img, dtype=np.uint8)
        self.path = str(path)
        self.h, self.w = self.data.shape[:2]
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        print(f"  [sat] Loaded {path} ({self.w}x{self.h})")


def lonlat_to_epsg2264_m(lon: float, lat: float) -> tuple[float, float]:
    tx = Transformer.from_crs("EPSG:4326", "EPSG:2264", always_xy=True)
    x_ft, y_ft = tx.transform(lon, lat)
    return x_ft * FT_TO_M, y_ft * FT_TO_M

def point_in_rect(x, y, rect):
    rx0, ry0, rx1, ry1 = rect
    return rx0 <= x <= rx1 and ry0 <= y <= ry1

def rects_overlap(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0

def point_in_any_rect(x, y, rects):
    return any(point_in_rect(x, y, rect) for rect in rects)

def overlaps_any_exclude(cx, cy, rect, exclude_rects):
    for ex_rect in exclude_rects:
        if point_in_rect(cx, cy, ex_rect) or rects_overlap(rect, ex_rect):
            return True
    return False

def scene_to_pixel(x, y, xmin, xmax, ymin, ymax, width, height):
    if xmax <= xmin or ymax <= ymin:
        return 0, 0
    col = int(round((x - xmin) / (xmax - xmin) * (width - 1)))
    row = int(round((ymax - y) / (ymax - ymin) * (height - 1)))
    col = max(0, min(width - 1, col))
    row = max(0, min(height - 1, row))
    return col, row

def minimum_area_rectangle(points_2d):
    pts = np.asarray(points_2d, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("No points for minimum_area_rectangle")
    if len(pts) == 1:
        p = pts[0]
        rect = np.array([p, p, p, p], dtype=np.float64)
        return rect, 0.0, 0.0
    if len(pts) == 2:
        p0, p1 = pts
        edge = p1 - p0
        length = float(np.linalg.norm(edge))
        if length < 1e-9:
            rect = np.array([p0, p1, p1, p0], dtype=np.float64)
            return rect, 0.0, length
        normal = np.array([-edge[1], edge[0]], dtype=np.float64) / length
        eps = 0.05
        rect = np.array([p0 - normal * eps, p1 - normal * eps,
                         p1 + normal * eps, p0 + normal * eps], dtype=np.float64)
        return rect, length, 2 * eps

    hull = pts[ConvexHull(pts).vertices]
    hull_closed = np.vstack([hull, hull[0]])
    edges = np.diff(hull_closed, axis=0)
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), math.pi / 2.0))

    best = None
    for ang in angles:
        c = math.cos(ang)
        s = math.sin(ang)
        rot_x = pts[:, 0] * c + pts[:, 1] * s
        rot_y = -pts[:, 0] * s + pts[:, 1] * c
        min_x, max_x = float(rot_x.min()), float(rot_x.max())
        min_y, max_y = float(rot_y.min()), float(rot_y.max())
        area = (max_x - min_x) * (max_y - min_y)
        if best is None or area < best[0]:
            best = (area, ang, min_x, max_x, min_y, max_y)

    _, ang, min_x, max_x, min_y, max_y = best
    c = math.cos(ang)
    s = math.sin(ang)
    rect_rot = np.array([
        [min_x, min_y],
        [max_x, min_y],
        [max_x, max_y],
        [min_x, max_y],
    ], dtype=np.float64)
    rect = np.empty_like(rect_rot)
    rect[:, 0] = rect_rot[:, 0] * c - rect_rot[:, 1] * s
    rect[:, 1] = rect_rot[:, 0] * s + rect_rot[:, 1] * c
    return rect, float(max_x - min_x), float(max_y - min_y)

def split_structure_types(buildings, tower_xy):
    huts, farm_buildings = [], []
    tx, ty = tower_xy
    for b in buildings:
        hull = b["hull"]
        cx = float(hull[:, 0].mean())
        cy = float(hull[:, 1].mean())
        area = float(b["area"])
        if HUT_OBJECT.matches_detected_structure(cx, cy, area, tx, ty):
            huts.append(b)
        else:
            farm_buildings.append(b)
    return huts, farm_buildings

def structure_pose_from_hull(hull):
    pts = np.asarray(hull, dtype=np.float64)
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    if len(pts) < 2:
        return cx, cy, 1.0, 1.0, 0.0

    edge_a = pts[1] - pts[0]
    edge_b = pts[2] - pts[1] if len(pts) > 2 else np.array([0.0, 1.0])
    len_a = float(np.linalg.norm(edge_a))
    len_b = float(np.linalg.norm(edge_b))
    if len_a >= len_b:
        major, minor = edge_a, len_b
        length = max(len_a, 1e-3)
        width = max(len_b, 1e-3)
    else:
        major, minor = edge_b, len_a
        length = max(len_b, 1e-3)
        width = max(len_a, 1e-3)
    rotation_deg = math.degrees(math.atan2(float(major[1]), float(major[0])))
    return cx, cy, length, width, rotation_deg

def serialize_structure_list(structures, dem):
    out = []
    for s in structures:
        hull = s["hull"]
        cx, cy, length_m, width_m, rotation_deg = structure_pose_from_hull(hull)
        out.append({
            "hull": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in hull],
            "roof_z": round(float(s["roof_z"]), 2),
            "base_z": round(float(dem.get_z(cx, cy)), 2),
            "aspect": round(float(s["aspect"]), 2),
            "z_std": round(float(s["z_std"]), 2),
            "area": round(float(s["area"]), 1),
            "center": [round(cx, 2), round(cy, 2)],
            "size_m": [round(length_m, 2), round(width_m, 2)],
            "rotation_deg": round(rotation_deg, 2),
        })
    return out

def prepare_export_texture(src_path, dst_path, min_longest=EXPORT_TEXTURE_MIN_LONGEST):
    src = Path(src_path)
    if not src.exists():
        return None
    img = PILImage.open(src).convert("RGB")
    longest = max(img.size)
    if longest < min_longest:
        scale = min_longest / float(longest)
        img = img.resize(
            (max(1, int(round(img.width * scale))),
             max(1, int(round(img.height * scale)))),
            PILImage.Resampling.LANCZOS,
        )
    img = img.filter(PILImageFilter.UnsharpMask(radius=1.6, percent=130, threshold=3))
    img.save(dst_path)
    return img

def prepare_export_assets(exp_dir, tex_path):
    os.makedirs(exp_dir, exist_ok=True)
    export_tex_path = exp_dir / "terrain_texture.png"
    asset_out_dir = build_all_assets(SCRIPT_DIR / "objects")
    export_asset_dir = exp_dir / ASSET_EXPORT_DIR_NAME
    if tex_path.exists():
        prepared = prepare_export_texture(tex_path, export_tex_path)
        if prepared is not None:
            print(
                f"[export] Wrote enhanced texture -> {export_tex_path} "
                f"({prepared.width}x{prepared.height})"
            )
    else:
        print("[export] Warning: texture.png not found")

    shutil.copytree(asset_out_dir, export_asset_dir, dirs_exist_ok=True)
    print(f"[export] Copied object assets -> {export_asset_dir}")

    for filename, label in (
        ("sionna_blender.py", "Blender script"),
        ("sionna_scene_objects.py", "object classes"),
    ):
        src = SCRIPT_DIR / filename
        if src.exists():
            shutil.copy2(src, exp_dir / filename)
            print(f"[export] Copied {label} -> {exp_dir / filename}")
    return export_tex_path

def center_scene_coordinates(x, y):
    x_center = float((x.min() + x.max()) / 2)
    y_center = float((y.min() + y.max()) / 2)
    x_local = x - x_center
    y_local = y - y_center
    print(f"  Centred at state-plane ({x_center:.2f}, {y_center:.2f})")
    print(f"  Scene extent: {x_local.max()-x_local.min():.1f} x {y_local.max()-y_local.min():.1f} m")
    return x_local, y_local, x_center, y_center

def resolve_tower_registry(x_center, y_center, x_local, y_local):
    # Primary tower is lw-1
    if PRIMARY_TOWER_NAME not in TOWER_REGISTRY:
        raise KeyError(f"PRIMARY_TOWER_NAME={PRIMARY_TOWER_NAME} missing from TOWER_REGISTRY")

    xmin, xmax = float(x_local.min()), float(x_local.max())
    ymin, ymax = float(y_local.min()), float(y_local.max())

    primary = None
    secondaries = []
    for name, rec in TOWER_REGISTRY.items():
        ax, ay = lonlat_to_epsg2264_m(rec.lon, rec.lat)
        lx, ly = ax - x_center, ay - y_center
        shift = rec.shift_m
        lx += float(shift[0])
        ly += float(shift[1])
        in_bounds = (xmin <= lx <= xmax) and (ymin <= ly <= ymax)
        tower = {"name": name, "xy": (lx, ly), "height": float(rec.height_m)}
        if name == PRIMARY_TOWER_NAME:
            primary = tower
            print(f"  Primary tower {name}: local ({lx:.2f},{ly:.2f}) H={tower['height']:.1f}m")
            if not in_bounds:
                print(f"  [tower] Warning: primary tower {name} is outside the cropped scene bounds")
        elif in_bounds:
            secondaries.append(tower)
            print(f"  Secondary tower {name}: local ({lx:.2f},{ly:.2f}) H={tower['height']:.1f}m")
        else:
            print(f"  Skipping {name}: outside scene bounds (local {lx:.1f},{ly:.1f})")
    return primary, secondaries

def normalize_scene_heights(z, dem):
    z_origin = dem.get_z(0.0, 0.0)
    z_local = z - z_origin
    dem.grid -= z_origin
    print(f"  Z origin (ground at centroid): {z_origin:.2f} m")
    return z_local

def load_satellite_image(tex_path, dem):
    if tex_path.exists():
        return SatImage(str(tex_path), dem.xmin, dem.xmax, dem.ymin, dem.ymax)
    return None

def shift_buildings_clear_of_fence(buildings, fence_rects, clearance=BUILDING_FENCE_CLEARANCE):
    for fence_rect in fence_rects:
        fx0, fy0, fx1, fy1 = fence_rect
        for b in buildings:
            bb0, bb1 = b["bb_min"], b["bb_max"]
            if not (
                bb1[0] > fx0 - clearance and bb0[0] < fx1 + clearance and
                bb1[1] > fy0 - clearance and bb0[1] < fy1 + clearance
            ):
                continue

            cx = (bb0[0] + bb1[0]) / 2
            cy = (bb0[1] + bb1[1]) / 2
            hw = (bb1[0] - bb0[0]) / 2
            hh = (bb1[1] - bb0[1]) / 2
            shifts = [
                ("y-", (fy0 - clearance - hh) - cy),
                ("y+", (fy1 + clearance + hh) - cy),
                ("x-", (fx0 - clearance - hw) - cx),
                ("x+", (fx1 + clearance + hw) - cx),
            ]
            axis, delta = min(shifts, key=lambda item: abs(item[1]))
            if axis.startswith("x"):
                b["hull"][:, 0] += delta
                b["bb_min"][0] += delta
                b["bb_max"][0] += delta
            else:
                b["hull"][:, 1] += delta
                b["bb_min"][1] += delta
                b["bb_max"][1] += delta

def build_tree_exclusion_rects(tower_infos, fence_rects, enclosure_rects, buildings):
    exclude = []
    for t in tower_infos:
        tx, ty = t["x"], t["y"]
        exclude.append((tx - TREE_TOWER_EXCLUDE_PAD, ty - TREE_TOWER_EXCLUDE_PAD,
                        tx + TREE_TOWER_EXCLUDE_PAD, ty + TREE_TOWER_EXCLUDE_PAD))
    exclude.extend(fence_rects)
    exclude.extend(enclosure_rects)
    for b in buildings:
        bb0, bb1 = b["bb_min"], b["bb_max"]
        exclude.append((
            bb0[0] - TREE_BUILDING_EXCLUDE_PAD,
            bb0[1] - TREE_BUILDING_EXCLUDE_PAD,
            bb1[0] + TREE_BUILDING_EXCLUDE_PAD,
            bb1[1] + TREE_BUILDING_EXCLUDE_PAD,
        ))
    return exclude

def write_export_outputs(exp_dir, export_tex_path, dem, primary_tower, secondary_towers,
                         buildings, huts, farm_buildings, trees):
    write_scene_json(
        str(exp_dir / "scene_data.json"),
        dem, primary_tower, secondary_towers, buildings, huts, farm_buildings, trees,
    )
    write_scene_layout(
        str(exp_dir / SCENE_LAYOUT_FILENAME),
        dem, primary_tower, secondary_towers, buildings, huts, farm_buildings, trees,
    )
    object_texture_path = SCRIPT_DIR / OBJECT_TEXTURE
    write_texture_with_objects(
        str(object_texture_path), export_tex_path, dem, primary_tower, secondary_towers,
        buildings, trees,
    )
    shutil.copy2(object_texture_path, exp_dir / OBJECT_TEXTURE)
    print(f"[export] Copied object overlay -> {exp_dir / OBJECT_TEXTURE}")

def read_las(path):
    print("[terrain] Reading LAS ...")
    las = laspy.read(str(path))
    xm = np.asarray(las.x, np.float64) * FT_TO_M
    ym = np.asarray(las.y, np.float64) * FT_TO_M
    zm = np.asarray(las.z, np.float64) * FT_TO_M
    cls = np.asarray(las.classification, np.uint8) if hasattr(las, 'classification') else None
    print(f"  {len(xm):,} pts")
    return xm, ym, zm, cls

def classify_ground(x, y, z, cls):
    if cls is not None and np.any(cls == 2):
        m = cls == 2
        frac = m.sum() / len(m)
        if frac < 0.90:
            print(f"  [terrain] class-2 ground: {m.sum():,} pts ({frac:.0%})")
            return m
        print(f"  [terrain] class-2 covers {frac:.0%}")
    print("  [terrain] Running simple PMF ...")
    return _pmf(x, y, z)

def _pmf(x, y, z, cell=2.0, max_w=21, slope=0.15, thr=0.30):
    xmin, ymax = float(x.min()), float(y.max())
    nc = max(2, int(np.ceil((x.max()-xmin)/cell))+1)
    nr = max(2, int(np.ceil((ymax-y.min())/cell))+1)
    ci = np.clip(((x-xmin)/cell).astype(int), 0, nc-1)
    ri = np.clip(((ymax-y)/cell).astype(int), 0, nr-1)
    g = np.full((nr, nc), np.inf);  np.minimum.at(g.ravel(), ri*nc+ci, z)
    g[g==np.inf] = np.nan
    v = np.isfinite(g)
    if v.any() and not v.all():
        ix = ndimage.distance_transform_edt(~v, return_distances=False, return_indices=True)
        g[~v] = g[tuple(ix[:, ~v])]
    s = g.copy()
    for w in range(3, max_w+1, 2):
        o = ndimage.grey_opening(s, size=w)
        s = np.where(s-o > slope*w*cell, o, s)
    mask = (z - s[ri, ci]) <= thr
    print(f"  [terrain] PMF ground: {mask.sum():,} pts")
    return mask

def build_dem(xg, yg, zg, xa, ya):
    xmin, xmax = float(xa.min()), float(xa.max())
    ymin, ymax = float(ya.min()), float(ya.max())
    nc = max(2, int(np.ceil((xmax-xmin)/TILE_RES_M))+1)
    nr = max(2, int(np.ceil((ymax-ymin)/TILE_RES_M))+1)
    ci = np.clip(((xg-xmin)/TILE_RES_M).astype(int), 0, nc-1)
    ri = np.clip(((ymax-yg)/TILE_RES_M).astype(int), 0, nr-1)
    g = np.full((nr, nc), np.inf);  np.minimum.at(g.ravel(), ri*nc+ci, zg)
    g[g==np.inf] = np.nan
    v = np.isfinite(g)
    if v.any() and not v.all():
        ix = ndimage.distance_transform_edt(~v, return_distances=False, return_indices=True)
        g[~v] = g[tuple(ix[:, ~v])]
    print(f"  [terrain] DEM {nr}x{nc}, res {TILE_RES_M} m")
    return TerrainDEM(g, xmin, ymax, TILE_RES_M)

def place_tower(dem, tower):
    tx, ty = tower["xy"]
    bz = dem.get_z(tx, ty)
    h = tower["height"]
    print(f"[tower] {tower['name']} at ({tx:.1f},{ty:.1f}), ground {bz:.2f} m, H {h:.1f} m")
    return {
        "name": tower["name"],
        "x": float(tx),
        "y": float(ty),
        "base_z": float(bz),
        "height": float(h),
    }

def fence_rect_for_tower(tower_info):
    tx, ty = tower_info["x"], tower_info["y"]
    return (tx - TOWER_FENCE_HALF_X, ty - TOWER_FENCE_HALF_Y,
            tx + TOWER_FENCE_HALF_X, ty + TOWER_FENCE_HALF_Y)


def enclosure_rect_for_tower(tower_info):
    """Equipment enclosure rectangle for non-primary towers."""
    tx = tower_info["x"] 
    ty = tower_info["y"]
    hw = TOWER_ENCLOSURE_W / 2
    hd = TOWER_ENCLOSURE_D / 2
    return (tx - hw, ty - hd, tx + hw, ty + hd)

def build_scene_chm(dem, x_center_2264_m, y_center_2264_m):
    """Canopy Height Model

    DSM is read directly from the trees/ raster; DTM is rebuilt from
    class-2 ground returns in the LAS.  CHM = DSM − DTM.
    if the trees/ data is missing, this function won't work
    """
    trees_dir = SCRIPT_DIR / TREES_DIR
    dsm_path = trees_dir / TREES_DSM
    las_path = trees_dir / TREES_LAS
    if not dsm_path.exists():
        raise FileNotFoundError(
            f"Required tree DSM not found: {dsm_path}"
        )
    if not las_path.exists():
        raise FileNotFoundError(
            f"Required tree LAS not found: {las_path}"
        )

    transformer = Transformer.from_crs("EPSG:2264", "EPSG:32617", always_xy=True)
    margin = 20.0
    corners_local_x = np.array([dem.xmin - margin, dem.xmax + margin,
                                dem.xmax + margin, dem.xmin - margin])
    corners_local_y = np.array([dem.ymin - margin, dem.ymin - margin,
                                dem.ymax + margin, dem.ymax + margin])
    xs_2264_ft = (corners_local_x + x_center_2264_m) / FT_TO_M
    ys_2264_ft = (corners_local_y + y_center_2264_m) / FT_TO_M
    xs_u, ys_u = transformer.transform(xs_2264_ft, ys_2264_ft)
    utm_bbox = (float(xs_u.min()), float(ys_u.min()),
                float(xs_u.max()), float(ys_u.max()))
    print(f"[chm] Scene UTM-17N bbox: x=[{utm_bbox[0]:.0f},{utm_bbox[2]:.0f}] "
          f"y=[{utm_bbox[1]:.0f},{utm_bbox[3]:.0f}]")

    print(f"[chm] Reading DSM window from {dsm_path.name}")
    with rasterio.open(dsm_path) as src:
        if src.crs.to_string() != "EPSG:32617":
            raise RuntimeError(
                f"trees/{TREES_DSM} CRS is {src.crs}, expected EPSG:32617"
            )
        win = from_bounds(*utm_bbox, transform=src.transform).round_lengths().round_offsets()
        dsm = src.read(1, window=win).astype(np.float32)
        win_transform = src.window_transform(win)

    nr, nc = dsm.shape
    res = float(abs(win_transform.a))
    x_origin = float(win_transform.c)
    y_origin = float(win_transform.f)
    print(f"  DSM window: {nc}x{nr} cells at {res:.2f} m, origin=({x_origin:.0f},{y_origin:.0f})")

    cache_path = trees_dir / (
        f".dtm_cache_{int(round(x_origin))}_{int(round(y_origin))}_"
        f"{nc}x{nr}_{res:.2f}m.npy"
    )
    if cache_path.exists():
        print(f"[chm] Loading cached DTM: {cache_path.name}")
        dtm = np.load(cache_path)
    else:
        dtm = _build_dtm_from_las(las_path, x_origin, y_origin, res, nc, nr, utm_bbox)
        np.save(cache_path, dtm)
        print(f"[chm] Cached DTM -> {cache_path.name}")

    valid = np.isfinite(dtm)
    if not valid.any():
        raise RuntimeError("No ground points found in scene UTM bbox -- bad bbox?")
    if not valid.all():
        ix = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        dtm[~valid] = dtm[tuple(ix[:, ~valid])]

    chm_utm = (dsm - dtm).astype(np.float32)
    chm_utm = np.nan_to_num(chm_utm, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(chm_utm, 0.0, None, out=chm_utm)
    print(f"[chm] CHM stats: mean={chm_utm.mean():.2f} m  max={chm_utm.max():.2f} m")

    chm_on_dem = _resample_chm_to_dem(
        chm_utm, x_origin, y_origin, res, dem,
        x_center_2264_m, y_center_2264_m, transformer,
    )
    forest_pct = float((chm_on_dem >= TREE_MIN_HT_M).mean()) * 100.0
    print(f"[chm] Forest coverage on scene grid: {forest_pct:.1f}% "
          f"(CHM ≥ {TREE_MIN_HT_M} m)")
    return chm_on_dem


def _build_dtm_from_las(las_path, x_origin, y_origin, res, nc, nr, utm_bbox):
    """Builds a DTM by rasterising class-2 ground points from a LAS file"""
    print(f"[chm] Building DTM from {las_path.name} ...")
    xmin_u, ymin_u, xmax_u, ymax_u = utm_bbox
    dtm = np.full((nr, nc), np.inf, dtype=np.float32)
    n_ground = 0
    n_in_bbox = 0
    n_chunks = 0

    with laspy.open(str(las_path)) as f:
        for chunk in f.chunk_iterator(5_000_000):
            n_chunks += 1
            cls = np.asarray(chunk.classification)
            ground_mask = cls == 2
            if not ground_mask.any():
                continue
            xs = np.asarray(chunk.x)[ground_mask]
            ys = np.asarray(chunk.y)[ground_mask]
            zs = np.asarray(chunk.z)[ground_mask]
            n_ground += len(xs)

            in_bbox = (xs >= xmin_u) & (xs <= xmax_u) & (ys >= ymin_u) & (ys <= ymax_u)
            if not in_bbox.any():
                continue
            xs, ys, zs = xs[in_bbox], ys[in_bbox], zs[in_bbox]
            n_in_bbox += len(xs)

            ci = ((xs - x_origin) / res).astype(np.int32)
            ri = ((y_origin - ys) / res).astype(np.int32)
            valid = (ci >= 0) & (ci < nc) & (ri >= 0) & (ri < nr)
            if not valid.any():
                continue
            ci, ri, zs = ci[valid], ri[valid], zs[valid]
            np.minimum.at(dtm.ravel(), ri * nc + ci, zs.astype(np.float32))

            if n_chunks % 10 == 0:
                print(f"  ... {n_chunks} chunks, ground={n_ground:,}, in-bbox={n_in_bbox:,}")

    print(f"  Done: {n_chunks} chunks, {n_ground:,} ground pts, "
          f"{n_in_bbox:,} inside bbox")
    dtm[dtm == np.inf] = np.nan
    return dtm


def _resample_chm_to_dem(chm, x_origin, y_origin, res, dem,
                         x_center_2264_m, y_center_2264_m, transformer):
    """Bilinear resample CHM (UTM-17N) onto the scene-local DEM grid."""
    cols = np.arange(dem.ncols, dtype=np.float64)
    rows = np.arange(dem.nrows, dtype=np.float64)
    xs_local = dem.xmin + cols * dem.res
    ys_local = dem.ymax - rows * dem.res
    XX, YY = np.meshgrid(xs_local, ys_local)

    xs_2264_ft = (XX + x_center_2264_m) / FT_TO_M
    ys_2264_ft = (YY + y_center_2264_m) / FT_TO_M
    Xu, Yu = transformer.transform(xs_2264_ft, ys_2264_ft)

    nr_chm, nc_chm = chm.shape
    cf = (Xu - x_origin) / res
    rf = (y_origin - Yu) / res
    c0 = np.clip(np.floor(cf).astype(np.int32), 0, nc_chm - 2)
    r0 = np.clip(np.floor(rf).astype(np.int32), 0, nr_chm - 2)
    fx = np.clip(cf - c0, 0, 1)
    fy = np.clip(rf - r0, 0, 1)

    return (chm[r0,     c0    ] * (1 - fx) * (1 - fy) +
            chm[r0,     c0 + 1] *      fx  * (1 - fy) +
            chm[r0 + 1, c0    ] * (1 - fx) *      fy  +
            chm[r0 + 1, c0 + 1] *      fx  *      fy).astype(np.float32)


# Building detection
def _patch_transformers_for_groundingdino():
    from transformers import BertModel

    if not hasattr(BertModel, "get_head_mask"):
        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
            return head_mask
        BertModel.get_head_mask = get_head_mask

    # GroundingDINO calls get_extended_attention_mask(attn, shape, device),
    # but transformers>=5 dropped the `device` positional param and renamed
    # the third slot to `dtype`.  Wrap it to ignore the device.
    _orig_get_ext = BertModel.get_extended_attention_mask
    if not getattr(_orig_get_ext, "_groundingdino_patched", False):
        import torch as _torch
        def get_extended_attention_mask(self, attention_mask, input_shape,
                                        device=None, dtype=None):
            if isinstance(device, _torch.dtype):
                dtype = device
                device = None
            if dtype is None:
                dtype = self.dtype
            return _orig_get_ext(self, attention_mask, input_shape, dtype=dtype)
        get_extended_attention_mask._groundingdino_patched = True
        BertModel.get_extended_attention_mask = get_extended_attention_mask


def detect_buildings(sat, dem, chm_on_dem, exclude_rects=None):
    """Detect buildings with text-prompted SAM (LangSAM) on the texture"""
    print("[buildings] Running LangSAM 'building' segmentation ...")
    exclude_rects = exclude_rects or []

    if sat is None:
        print("  [buildings] No satellite texture -- skipping")
        return []

    _patch_transformers_for_groundingdino()
    from samgeo.text_sam import LangSAM
    import torch
    _orig_cuda_available = torch.cuda.is_available
    sam = LangSAM()

    # Downsample the 4k texture so SAM fits in VRAM.
    full = PILImage.fromarray(sat.data)
    longest = max(full.size)
    if longest > LANGSAM_MAX_SIDE:
        scale = LANGSAM_MAX_SIDE / float(longest)
        small_size = (max(1, int(round(full.width * scale))),
                      max(1, int(round(full.height * scale))))
        image_pil = full.resize(small_size, PILImage.Resampling.BILINEAR)
    else:
        image_pil = full
    lw, lh = image_pil.size
    print(f"  LangSAM input: {lw}x{lh} (original {sat.w}x{sat.h})")

    sam.predict(
        image_pil,
        text_prompt=LANGSAM_PROMPT,
        box_threshold=LANGSAM_BOX_THR,
        text_threshold=LANGSAM_TEXT_THR,
    )

    masks = sam.masks
    if masks is None or (hasattr(masks, "numel") and masks.numel() == 0) or len(masks) == 0:
        print("  No buildings detected")
        return []

    if hasattr(masks, "cpu"):
        mask_arr = masks.cpu().numpy()
    else:
        mask_arr = np.asarray(masks)
    mask_arr = mask_arr.astype(bool)
    n_raw = mask_arr.shape[0]
    print(f"  LangSAM raw masks: {n_raw}")

    # Use the scaled image dimensions for the pixel-to-world mapping.
    px_per_m_x = lw / max(sat.xmax - sat.xmin, 1e-6)
    px_per_m_y = lh / max(sat.ymax - sat.ymin, 1e-6)
    cell_area_m2 = 1.0 / (px_per_m_x * px_per_m_y)

    blds = []
    centres = []
    rej = {"tiny": 0, "area": 0, "edge": 0, "shape": 0,
           "compact": 0, "dup": 0, "excluded": 0, "hull": 0}

    for i in range(n_raw):
        mask = mask_arr[i]
        if not mask.any():
            continue

        labels, nl = ndimage.label(mask)
        for k in range(1, nl + 1):
            cells = np.argwhere(labels == k)
            if cells.shape[0] < 4:
                rej["tiny"] += 1
                continue
            area_m2 = cells.shape[0] * cell_area_m2

            rows = cells[:, 0].astype(np.float64)
            cols = cells[:, 1].astype(np.float64)
            xs_world = sat.xmin + cols / max(lw - 1, 1) * (sat.xmax - sat.xmin)
            ys_world = sat.ymax - rows / max(lh - 1, 1) * (sat.ymax - sat.ymin)
            cx = float(xs_world.mean())
            cy = float(ys_world.mean())

            if area_m2 < BLD_MIN_AREA_M2 or area_m2 > BLD_MAX_AREA_M2:
                rej["area"] += 1
                print(f"    [rej-area] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m²")
                continue

            if (cx < dem.xmin + SCAN_EDGE_BUFFER or cx > dem.xmax - SCAN_EDGE_BUFFER or
                cy < dem.ymin + SCAN_EDGE_BUFFER or cy > dem.ymax - SCAN_EDGE_BUFFER):
                rej["edge"] += 1
                continue

            pts2d = np.column_stack([xs_world, ys_world])
            try:
                hp, ext_x, ext_y = minimum_area_rectangle(pts2d)
            except Exception:
                rej["hull"] += 1
                continue
            if max(ext_x, ext_y) < 1e-3:
                rej["shape"] += 1
                continue

            bb_area = ext_x * ext_y
            compact = area_m2 / bb_area if bb_area > 0 else 0.0
            if compact < BLD_MIN_COMPACT:
                rej["compact"] += 1
                print(f"    [rej-compact] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m² "
                      f"{ext_x:.0f}x{ext_y:.0f} m compact={compact:.2f}")
                continue

            aspect = max(ext_x, ext_y) / max(min(ext_x, ext_y), 0.1)

            dup = False
            for ecx, ecy in centres:
                if math.hypot(cx - ecx, cy - ecy) < BLD_DUP_DIST_M:
                    dup = True
                    break
            if dup:
                rej["dup"] += 1
                print(f"    [rej-dup] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m²")
                continue

            bb_min, bb_max = hp.min(0), hp.max(0)
            cand_rect = (float(bb_min[0]), float(bb_min[1]),
                         float(bb_max[0]), float(bb_max[1]))
            if overlaps_any_exclude(cx, cy, cand_rect, exclude_rects):
                rej["excluded"] += 1
                print(f"    [rej-excluded] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m²")
                continue

            base_z = dem.get_z(cx, cy)
            bld_ht, raw_ht = _building_height_from_chm(bb_min, bb_max, dem, chm_on_dem)
            if raw_ht < BLD_MIN_REAL_HT_M:
                rej["flat"] = rej.get("flat", 0) + 1
                print(f"    [rej-flat] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m² "
                      f"raw_p90={raw_ht:.2f} m")
                continue
            if raw_ht > BLD_MAX_REAL_HT_M:
                rej["tall"] = rej.get("tall", 0) + 1
                print(f"    [rej-tall] ({cx:7.1f},{cy:7.1f}) area={area_m2:.0f} m² "
                      f"raw_p90={raw_ht:.1f} m (likely tree)")
                continue
            roof_z = base_z + bld_ht

            print(f"  Bld: ({cx:7.1f},{cy:7.1f})  area={area_m2:.0f} m²  "
                  f"{ext_x:.0f}x{ext_y:.0f} m  H={bld_ht:.1f} m")
            blds.append(dict(
                hull=hp, roof_z=roof_z, z_std=0.3,
                aspect=aspect, area=area_m2, lidar_ht=bld_ht,
                bb_min=bb_min, bb_max=bb_max,
            ))
            centres.append((cx, cy))

    print(f"  Detected {len(blds)} buildings (rejected: {rej})")
    return blds


def _building_height_from_chm(bb_min, bb_max, dem, chm_on_dem):
    """Return (height_used, raw_p90).  raw_p90 is the unclamped 90th-percentile
    CHM inside the footprint — callers use it to reject flat false positives."""
    if chm_on_dem is None:
        return BLD_DEFAULT_HT_M, BLD_DEFAULT_HT_M
    c0 = max(0, int(math.floor((bb_min[0] - dem.xmin) / dem.res)))
    c1 = min(dem.ncols - 1, int(math.ceil((bb_max[0] - dem.xmin) / dem.res)))
    r0 = max(0, int(math.floor((dem.ymax - bb_max[1]) / dem.res)))
    r1 = min(dem.nrows - 1, int(math.ceil((dem.ymax - bb_min[1]) / dem.res)))
    if c1 < c0 or r1 < r0:
        return BLD_DEFAULT_HT_M, 0.0
    patch = chm_on_dem[r0:r1 + 1, c0:c1 + 1]
    if patch.size == 0:
        return BLD_DEFAULT_HT_M, 0.0
    raw = float(np.percentile(patch, 90))
    return float(
        np.clip(
            raw,
            DETECTION_CONFIG.building_height_percentile_min_m,
            DETECTION_CONFIG.building_height_percentile_max_m,
        )
    ), raw


# Tree detection
def detect_trees(dem, chm_on_dem, exclude_rects=None):
    print("[trees] Placing trees from CHM ...")
    exclude_rects = exclude_rects or []

    forest = chm_on_dem >= TREE_MIN_HT_M
    if not forest.any():
        print("  No forest cells found")
        return []

    place_step = max(1, int(round(TREE_PLACE_GRID_M / dem.res)))
    trees = []
    for r in range(0, dem.nrows, place_step):
        for c in range(0, dem.ncols, place_step):
            r1 = min(dem.nrows, r + place_step)
            c1 = min(dem.ncols, c + place_step)
            cell_forest = forest[r:r1, c:c1]
            if cell_forest.mean() < 0.5:
                continue
            cell_chm = chm_on_dem[r:r1, c:c1]
            local_idx = int(np.argmax(cell_chm))
            local_r, local_c = np.unravel_index(local_idx, cell_chm.shape)
            rr = r + local_r
            cc = c + local_c
            tx_ = dem.xmin + cc * dem.res
            ty_ = dem.ymax - rr * dem.res
            if (tx_ < dem.xmin + SCAN_EDGE_BUFFER or tx_ > dem.xmax - SCAN_EDGE_BUFFER or
                ty_ < dem.ymin + SCAN_EDGE_BUFFER or ty_ > dem.ymax - SCAN_EDGE_BUFFER):
                continue
            if point_in_any_rect(tx_, ty_, exclude_rects):
                continue
            h = float(min(cell_chm.max(), TREE_MAX_HT_M))
            cr = float(np.clip(0.45 * TREE_PLACE_GRID_M, 1.5, 4.0))
            h, cr = TREE_OBJECT.normalize_dimensions(h, cr)
            trees.append((tx_, ty_, dem.get_z(tx_, ty_), h, cr))

    trees = _dedup_overlapping_trees(trees)
    print(f"  Total trees placed: {len(trees)}")
    return trees


def _dedup_overlapping_trees(trees):
    """Drop shorter trees whose crowns overlap a taller one.

    Two crowns overlap when the distance between centers is below
    TREE_CROWN_OVERLAP × (r1 + r2). Processing tallest-first keeps the
    dominant canopy and removes stacked duplicates on the same tree.
    """
    if len(trees) < 2:
        return trees

    order = sorted(range(len(trees)), key=lambda i: trees[i][3], reverse=True)
    kept = []
    dropped = 0
    for i in order:
        tx_, ty_, _, _, cr = trees[i]
        ok = True
        for kx, ky, kcr in kept:
            d = math.hypot(tx_ - kx, ty_ - ky)
            if d < TREE_CROWN_OVERLAP * (cr + kcr):
                ok = False
                break
        if ok:
            kept.append((tx_, ty_, cr))
        else:
            dropped += 1

    if dropped:
        print(f"  Removed {dropped} overlapping trees")
    kept_xy = {(round(kx, 3), round(ky, 3)) for kx, ky, _ in kept}
    return [t for t in trees if (round(t[0], 3), round(t[1], 3)) in kept_xy]

def _tower_payload(tower_info, fence_rect, enclosure_rect=None):
    payload = {
        "name":   tower_info["name"],
        "x":      round(float(tower_info["x"]), 2),
        "y":      round(float(tower_info["y"]), 2),
        "base_z": round(float(tower_info["base_z"]), 2),
        "height": round(float(tower_info["height"]), 2),
        "fence":  [round(float(v), 2) for v in fence_rect],
    }
    if enclosure_rect is not None:
        ex0, ey0, ex1, ey1 = enclosure_rect
        payload["enclosure"] = {
            "rect":   [round(float(ex0), 2), round(float(ey0), 2),
                       round(float(ex1), 2), round(float(ey1), 2)],
            "height": round(float(TOWER_ENCLOSURE_H), 2),
        }
    return payload


def _terrain_payload(dem):
    flipped = dem.grid[::-1, :]
    return {
        "grid_nx": int(dem.ncols),
        "grid_ny": int(dem.nrows),
        "xmin": round(float(dem.xmin), 3),
        "xmax": round(float(dem.xmax), 3),
        "ymin": round(float(dem.ymin), 3),
        "ymax": round(float(dem.ymax), 3),
        "step": float(dem.res),
        "z_min": round(float(dem.grid.min()), 2),
        "z_max": round(float(dem.grid.max()), 2),
        "elevations": [round(float(value), 2) for value in flipped.ravel()],
    }


def _instance_payload(instance_id, kind, asset_id, location, scale, rotation_z_deg=0.0, params=None):
    return {
        "id": instance_id,
        "kind": kind,
        "asset_id": asset_id,
        "location": [round(float(v), 3) for v in location],
        "scale": [round(float(v), 5) for v in scale],
        "rotation_deg": [0.0, 0.0, round(float(rotation_z_deg), 3)],
        "params": params or {},
    }


def _structure_instance(structure, instance_id, kind, asset_id, native_length_m, native_width_m, native_height_m):
    center_x, center_y = structure["center"]
    length_m, width_m = structure["size_m"]
    base_z = structure["base_z"]
    roof_z = structure["roof_z"]
    scale_x = max(length_m, 0.1) / max(native_length_m, 0.1)
    scale_y = max(width_m, 0.1) / max(native_width_m, 0.1)
    scale_z = max(roof_z - base_z, 0.1) / max(native_height_m, 0.1)
    return _instance_payload(
        instance_id=instance_id,
        kind=kind,
        asset_id=asset_id,
        location=(center_x, center_y, base_z),
        scale=(scale_x, scale_y, scale_z),
        rotation_z_deg=structure["rotation_deg"],
        params={
            "area_m2": structure["area"],
            "aspect": structure["aspect"],
            "roof_z": structure["roof_z"],
            "base_z": structure["base_z"],
        },
    )


def build_scene_layout(dem, primary_tower, secondary_towers, buildings, huts, farm_buildings, trees):
    serialized_buildings = serialize_structure_list(buildings, dem)
    serialized_huts = serialize_structure_list(huts, dem)
    serialized_farm_buildings = serialize_structure_list(farm_buildings, dem)

    instances = []
    all_towers = [primary_tower] + list(secondary_towers)
    for tower in all_towers:
        tower_slug = tower["name"].lower()
        instances.append(
            _instance_payload(
                instance_id=f"tower_{tower_slug}",
                kind="tower",
                asset_id=TOWER_OBJECT.asset_id,
                location=(tower["x"], tower["y"], tower["base_z"] + TOWER_OBJECT.base_clearance_m),
                scale=(1.0, 1.0, tower["height"] / max(TOWER_OBJECT.native_height_m, 0.1)),
                rotation_z_deg=TOWER_OBJECT.plan_rotation_deg,
                params={"tower_name": tower["name"], "height_m": tower["height"], "base_z": tower["base_z"]},
            )
        )

        fence_rect = fence_rect_for_tower(tower)
        fx0, fy0, fx1, fy1 = fence_rect
        instances.append(
            _instance_payload(
                instance_id=f"fence_{tower_slug}",
                kind="fence",
                asset_id=FENCE_OBJECT.asset_id,
                location=((fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0, tower["base_z"]),
                scale=(
                    (fx1 - fx0) / max(FENCE_OBJECT.footprint_size_x_m, 0.1),
                    (fy1 - fy0) / max(FENCE_OBJECT.footprint_size_y_m, 0.1),
                    1.0,
                ),
                params={"tower_name": tower["name"]},
            )
        )

    for tower in secondary_towers:
        ex0, ey0, ex1, ey1 = enclosure_rect_for_tower(tower)
        instances.append(
            _instance_payload(
                instance_id=f"enclosure_{tower['name'].lower()}",
                kind="enclosure",
                asset_id=ENCLOSURE_OBJECT.asset_id,
                location=((ex0 + ex1) / 2.0, (ey0 + ey1) / 2.0, tower["base_z"]),
                scale=(
                    (ex1 - ex0) / max(ENCLOSURE_OBJECT.width_m, 0.1),
                    (ey1 - ey0) / max(ENCLOSURE_OBJECT.depth_m, 0.1),
                    1.0,
                ),
                params={"tower_name": tower["name"]},
            )
        )

    for index, hut in enumerate(serialized_huts):
        instances.append(
            _structure_instance(
                hut,
                instance_id=f"hut_{index:03d}",
                kind="hut",
                asset_id=HUT_OBJECT.asset_id,
                native_length_m=HUT_OBJECT.native_length_m,
                native_width_m=HUT_OBJECT.native_width_m,
                native_height_m=HUT_OBJECT.roof_peak_height_m,
            )
        )

    for index, building in enumerate(serialized_farm_buildings):
        asset_id = (
            FARM_BUILDING_OBJECT.gable_asset_id
            if building["aspect"] > FARM_BUILDING_OBJECT.gable_aspect_threshold
            else FARM_BUILDING_OBJECT.flat_asset_id
        )
        native_height_m = (
            FARM_BUILDING_OBJECT.native_roof_peak_height_m
            if asset_id == FARM_BUILDING_OBJECT.gable_asset_id
            else FARM_BUILDING_OBJECT.native_wall_height_m
        )
        instances.append(
            _structure_instance(
                building,
                instance_id=f"farm_building_{index:03d}",
                kind="farm_building",
                asset_id=asset_id,
                native_length_m=FARM_BUILDING_OBJECT.native_length_m,
                native_width_m=FARM_BUILDING_OBJECT.native_width_m,
                native_height_m=native_height_m,
            )
        )

    serialized_trees = []
    for index, tree in enumerate(trees):
        x, y, ground_z, height_m, crown_radius_m = tree
        height_m, crown_radius_m = TREE_OBJECT.normalize_dimensions(height_m, crown_radius_m)
        is_pine = TREE_OBJECT.is_pine(height_m, crown_radius_m)
        serialized_trees.append(
            {"x": round(x, 2), "y": round(y, 2), "gz": round(ground_z, 2), "h": round(height_m, 2), "cr": round(crown_radius_m, 2)}
        )
        native_height_m = TREE_OBJECT.native_pine_height_m if is_pine else TREE_OBJECT.native_broadleaf_height_m
        native_radius_m = TREE_OBJECT.native_pine_crown_radius_m if is_pine else TREE_OBJECT.native_broadleaf_crown_radius_m
        asset_id = TREE_OBJECT.pine_asset_id if is_pine else TREE_OBJECT.broadleaf_asset_id
        instances.append(
            _instance_payload(
                instance_id=f"tree_{index:04d}",
                kind="tree",
                asset_id=asset_id,
                location=(x, y, ground_z),
                scale=(
                    crown_radius_m / max(native_radius_m, 0.1),
                    crown_radius_m / max(native_radius_m, 0.1),
                    height_m / max(native_height_m, 0.1),
                ),
                params={"height_m": height_m, "crown_radius_m": crown_radius_m, "tree_type": "pine" if is_pine else "broadleaf"},
            )
        )

    camera_origin = (
        primary_tower["x"] + RENDER_CONFIG.camera_offset_xy_m[0],
        primary_tower["y"] + RENDER_CONFIG.camera_offset_xy_m[1],
        primary_tower["base_z"] + primary_tower["height"] + RENDER_CONFIG.camera_extra_height_m,
    )
    camera_target = (
        primary_tower["x"] + RENDER_CONFIG.camera_target_offset_xy_m[0],
        primary_tower["y"] + RENDER_CONFIG.camera_target_offset_xy_m[1],
        primary_tower["base_z"] + primary_tower["height"] * RENDER_CONFIG.camera_target_height_ratio,
    )

    return {
        "schema_version": 1,
        "scene_name": PRIMARY_TOWER_NAME.lower(),
        "asset_directory": ASSET_EXPORT_DIR_NAME,
        "terrain": _terrain_payload(dem),
        "camera": {
            "origin": [round(float(v), 3) for v in camera_origin],
            "target": [round(float(v), 3) for v in camera_target],
            "lens_mm": RENDER_CONFIG.lens_mm,
            "near_clip_m": RENDER_CONFIG.near_clip_m,
            "far_clip_m": RENDER_CONFIG.far_clip_m,
        },
        "instances": instances,
        "debug": {
            "tower": _tower_payload(primary_tower, fence_rect_for_tower(primary_tower)),
            "extra_towers": [
                _tower_payload(tower, fence_rect_for_tower(tower), enclosure_rect_for_tower(tower))
                for tower in secondary_towers
            ],
            "buildings": serialized_buildings,
            "huts": serialized_huts,
            "farm_buildings": serialized_farm_buildings,
            "trees": serialized_trees,
        },
    }


def write_scene_json(path, dem, primary_tower, secondary_towers,
                     buildings, huts, farm_buildings, trees):
    terrain = _terrain_payload(dem)
    bld_list = serialize_structure_list(buildings, dem)
    hut_list = serialize_structure_list(huts, dem)
    farm_bld_list = serialize_structure_list(farm_buildings, dem)

    tree_list = [
        {"x": round(t[0], 2), "y": round(t[1], 2),
         "gz": round(t[2], 2), "h": round(t[3], 2), "cr": round(t[4], 2)}
        for t in trees
    ]

    primary_fence = fence_rect_for_tower(primary_tower)
    primary_payload = _tower_payload(primary_tower, primary_fence)
    extra_payload = [
        _tower_payload(t, fence_rect_for_tower(t), enclosure_rect_for_tower(t))
        for t in secondary_towers
    ]

    data = {
        **terrain,
        "tower":    {k: v for k, v in primary_payload.items() if k != "fence"},
        "fence":    primary_payload["fence"],
        "extra_towers": extra_payload,
        "buildings": bld_list,
        "huts": hut_list,
        "farm_buildings": farm_bld_list,
        "trees":     tree_list,
    }

    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))

    kb = os.path.getsize(path) / 1024
    print(f"[export] Wrote {path} ({kb:.1f} KB)")


def write_scene_layout(path, dem, primary_tower, secondary_towers, buildings, huts, farm_buildings, trees):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            build_scene_layout(dem, primary_tower, secondary_towers, buildings, huts, farm_buildings, trees),
            handle,
            separators=(",", ":"),
        )

    kb = os.path.getsize(path) / 1024
    print(f"[export] Wrote {path} ({kb:.1f} KB)")


def write_texture_with_objects(path, base_texture_path, dem, primary_tower,
                               secondary_towers, buildings, trees):
    if base_texture_path.exists():
        base = PILImage.open(base_texture_path).convert("RGBA")
    else:
        base = PILImage.new("RGBA", (max(512, dem.ncols), max(512, dem.nrows)),
                            (30, 30, 30, 255))

    overlay = PILImage.new("RGBA", base.size, (0, 0, 0, 0))
    draw = PILImageDraw.Draw(overlay, "RGBA")

    width, height = base.size
    px_per_m_x = (width - 1) / max(dem.xmax - dem.xmin, 1.0)
    px_per_m_y = (height - 1) / max(dem.ymax - dem.ymin, 1.0)
    line_w = max(2, int(round(min(width, height) / 512)))

    for b in buildings:
        poly = [scene_to_pixel(float(px), float(py),
                               dem.xmin, dem.xmax, dem.ymin, dem.ymax,
                               width, height)
                for px, py in b["hull"]]
        if len(poly) >= 3:
            draw.polygon(poly, fill=(255, 70, 70, 90), outline=(255, 40, 40, 255))

    for tx_, ty_, _, _, cr in trees:
        px, py = scene_to_pixel(tx_, ty_, dem.xmin, dem.xmax, dem.ymin, dem.ymax,
                                width, height)
        rx = max(2, int(round(cr * px_per_m_x)))
        ry = max(2, int(round(cr * px_per_m_y)))
        draw.ellipse((px - rx, py - ry, px + rx, py + ry),
                     fill=(40, 175, 80, 95), outline=(20, 110, 45, 190))

    all_towers = [primary_tower] + list(secondary_towers)
    for t in all_towers:
        tx, ty = scene_to_pixel(t["x"], t["y"], dem.xmin, dem.xmax, dem.ymin, dem.ymax,
                                width, height)
        tower_r = max(6, int(round(TOWER_EXCLUDE_PAD * max(px_per_m_x, px_per_m_y))))
        color = (40, 120, 255) if t["name"] == PRIMARY_TOWER_NAME else (255, 120, 40)
        draw.ellipse((tx - tower_r, ty - tower_r, tx + tower_r, ty + tower_r),
                     fill=(*color, 80), outline=(*color, 255))
        draw.line((tx - tower_r, ty, tx + tower_r, ty), fill=(255, 220, 60, 255), width=line_w)
        draw.line((tx, ty - tower_r, tx, ty + tower_r), fill=(255, 220, 60, 255), width=line_w)
        draw.text((tx + tower_r + 4, ty - tower_r - 4), t["name"],
                  fill=(255, 255, 255, 255))

    out = PILImage.alpha_composite(base, overlay).convert("RGB")
    out.save(path)
    print(f"[export] Wrote object overlay -> {path}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  LiDAR -> Sionna Scene Builder")
    print("=" * 60 + "\n")

    las_path = SCRIPT_DIR / LAS_FILE
    tex_path = SCRIPT_DIR / TEXTURE
    exp_dir  = SCRIPT_DIR / EXPORT_DIR

    if not las_path.exists():
        sys.exit(
            f"LAS file not found: {las_path}"
        )

    export_tex_path = prepare_export_assets(exp_dir, tex_path)

    x, y, z, cls = read_las(str(las_path))
    x, y, x_center, y_center = center_scene_coordinates(x, y)
    primary_req, secondary_reqs = resolve_tower_registry(x_center, y_center, x, y)

    gm = classify_ground(x, y, z, cls)
    dem = build_dem(x[gm], y[gm], z[gm], x, y)
    z = normalize_scene_heights(z, dem)
    sat = load_satellite_image(tex_path, dem)

    chm_on_dem = build_scene_chm(dem, x_center, y_center)

    primary_tower = place_tower(dem, primary_req)
    secondary_towers = [place_tower(dem, req) for req in secondary_reqs]
    all_towers = [primary_tower] + secondary_towers

    tower_rects = [
        (t["x"] - TOWER_EXCLUDE_PAD, t["y"] - TOWER_EXCLUDE_PAD,
         t["x"] + TOWER_EXCLUDE_PAD, t["y"] + TOWER_EXCLUDE_PAD)
        for t in all_towers
    ]
    fence_rects = [fence_rect_for_tower(t) for t in all_towers]
    enclosure_rects = [enclosure_rect_for_tower(t) for t in secondary_towers]

    blds = detect_buildings(sat, dem, chm_on_dem,
                            exclude_rects=tower_rects + enclosure_rects)
    # To avoid overlaps
    shift_buildings_clear_of_fence(blds, fence_rects)

    # Only the primary tower gets a hut (LW1). Others have only the enclosure.
    huts, farm_buildings = split_structure_types(
        blds, (primary_tower["x"], primary_tower["y"])
    )
    print(f"  Classified huts: {len(huts)}")
    print(f"  Classified farm buildings: {len(farm_buildings)}")

    exclude = build_tree_exclusion_rects(all_towers, fence_rects, enclosure_rects, blds)
    trees = detect_trees(dem, chm_on_dem, exclude_rects=exclude)
    write_export_outputs(exp_dir, export_tex_path, dem, primary_tower, secondary_towers,
                         blds, huts, farm_buildings, trees)

    print("\n" + "=" * 60)
    print("  BUILD COMPLETE")
    print("=" * 60)
    print(f"  Export dir  : {exp_dir}")
    print(f"  DEM         : {dem.nrows}x{dem.ncols}, res {TILE_RES_M} m")
    print(f"  Towers      : {len(all_towers)} "
          f"({primary_tower['name']} primary + {len(secondary_towers)} secondary)")
    for t in all_towers:
        tag = "primary" if t["name"] == PRIMARY_TOWER_NAME else "secondary"
        print(f"    {t['name']:>4} {tag:<9} ({t['x']:+7.1f},{t['y']:+7.1f}) H={t['height']:.1f} m")
    print(f"  Structures  : {len(blds)} total  ({len(huts)} huts, {len(farm_buildings)} farm buildings)")
    print(f"  Trees       : {len(trees)}")
