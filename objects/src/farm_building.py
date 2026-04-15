from __future__ import annotations

from sionna_scene_objects import FARM_BUILDING_OBJECT

from .common import MeshAsset, MeshPartAsset, box_mesh, mesh, polygon_walls_mesh


def build_assets() -> tuple[MeshAsset, MeshAsset]:
    return (_build_flat_asset(), _build_gable_asset())


def _build_flat_asset() -> MeshAsset:
    cfg = FARM_BUILDING_OBJECT
    half_length = cfg.native_length_m / 2.0
    half_width = cfg.native_width_m / 2.0
    footprint = [
        (-half_length, -half_width),
        (half_length, -half_width),
        (half_length, half_width),
        (-half_length, half_width),
    ]
    walls = polygon_walls_mesh(footprint, 0.0, cfg.native_wall_height_m)
    roof = mesh(
        [
            (-half_length, -half_width, cfg.native_wall_height_m),
            (half_length, -half_width, cfg.native_wall_height_m),
            (half_length, half_width, cfg.native_wall_height_m),
            (-half_length, half_width, cfg.native_wall_height_m),
        ],
        [(0, 1, 2, 3)],
    )
    slab = box_mesh(
        -half_length - cfg.slab_padding_m,
        -half_width - cfg.slab_padding_m,
        -cfg.slab_thickness_m,
        half_length + cfg.slab_padding_m,
        half_width + cfg.slab_padding_m,
        0.0,
    )
    return MeshAsset(
        asset_id=cfg.flat_asset_id,
        description="Flat-roof farm building.",
        native_size_m=(cfg.native_length_m, cfg.native_width_m, cfg.native_wall_height_m),
        parts=(
            MeshPartAsset("FarmBuilding_Walls", cfg.wall_material_key, walls.vertices, walls.faces),
            MeshPartAsset("FarmBuilding_Roof", cfg.roof_material_key, roof.vertices, roof.faces),
            MeshPartAsset("FarmBuilding_Slab", cfg.slab_material_key, slab.vertices, slab.faces, use_face_normals=True),
        ),
    )


def _build_gable_asset() -> MeshAsset:
    cfg = FARM_BUILDING_OBJECT
    half_length = cfg.native_length_m / 2.0
    half_width = cfg.native_width_m / 2.0
    footprint = [
        (-half_length, -half_width),
        (half_length, -half_width),
        (half_length, half_width),
        (-half_length, half_width),
    ]
    walls = polygon_walls_mesh(footprint, 0.0, cfg.native_wall_height_m)
    roof = _gable_roof_mesh(cfg.native_length_m, cfg.native_width_m, cfg.native_wall_height_m, cfg.native_roof_peak_height_m)
    slab = box_mesh(
        -half_length - cfg.slab_padding_m,
        -half_width - cfg.slab_padding_m,
        -cfg.slab_thickness_m,
        half_length + cfg.slab_padding_m,
        half_width + cfg.slab_padding_m,
        0.0,
    )
    return MeshAsset(
        asset_id=cfg.gable_asset_id,
        description="Gable-roof farm building.",
        native_size_m=(cfg.native_length_m, cfg.native_width_m, cfg.native_roof_peak_height_m),
        parts=(
            MeshPartAsset("FarmBuilding_Walls", cfg.wall_material_key, walls.vertices, walls.faces),
            MeshPartAsset("FarmBuilding_Roof", cfg.roof_material_key, roof.vertices, roof.faces),
            MeshPartAsset("FarmBuilding_Slab", cfg.slab_material_key, slab.vertices, slab.faces, use_face_normals=True),
        ),
    )


def _gable_roof_mesh(length_m: float, width_m: float, wall_height_m: float, peak_height_m: float):
    half_length = length_m / 2.0
    half_width = width_m / 2.0
    left_vertices = [
        (-half_length, -half_width, wall_height_m),
        (half_length, -half_width, wall_height_m),
        (half_length, 0.0, peak_height_m),
        (-half_length, 0.0, peak_height_m),
    ]
    right_vertices = [
        (-half_length, 0.0, peak_height_m),
        (half_length, 0.0, peak_height_m),
        (half_length, half_width, wall_height_m),
        (-half_length, half_width, wall_height_m),
    ]
    return mesh(left_vertices + right_vertices, [(0, 1, 2, 3), (4, 5, 6, 7)])
