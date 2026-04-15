from __future__ import annotations

from sionna_scene_objects import HUT_OBJECT

from .common import MeshAsset, MeshPartAsset, box_mesh, mesh, polygon_walls_mesh


def build_asset() -> MeshAsset:
    cfg = HUT_OBJECT
    half_length = cfg.native_length_m / 2.0
    half_width = cfg.native_width_m / 2.0
    footprint = [
        (-half_length, -half_width),
        (half_length, -half_width),
        (half_length, half_width),
        (-half_length, half_width),
    ]

    walls = polygon_walls_mesh(footprint, 0.0, cfg.wall_height_m)
    roof = _gable_roof_mesh(cfg.native_length_m, cfg.native_width_m, cfg.wall_height_m, cfg.roof_peak_height_m, cfg.roof_overhang_m)
    slab = box_mesh(
        -half_length - cfg.slab_padding_m,
        -half_width - cfg.slab_padding_m,
        -cfg.slab_thickness_m,
        half_length + cfg.slab_padding_m,
        half_width + cfg.slab_padding_m,
        0.0,
    )

    return MeshAsset(
        asset_id=cfg.asset_id,
        description="Rectangular hut with gable roof and slab.",
        native_size_m=(cfg.native_length_m, cfg.native_width_m, cfg.roof_peak_height_m),
        parts=(
            MeshPartAsset("Hut_Walls", cfg.shell_material_key, walls.vertices, walls.faces),
            MeshPartAsset("Hut_Roof", cfg.shell_material_key, roof.vertices, roof.faces),
            MeshPartAsset("Hut_Slab", cfg.slab_material_key, slab.vertices, slab.faces, use_face_normals=True),
        ),
    )


def _gable_roof_mesh(
    length_m: float,
    width_m: float,
    wall_height_m: float,
    roof_peak_height_m: float,
    overhang_m: float,
):
    half_length = length_m / 2.0
    half_width = width_m / 2.0
    peak_z = roof_peak_height_m
    left_vertices = [
        (-half_length - overhang_m, -half_width - overhang_m, wall_height_m),
        (half_length + overhang_m, -half_width - overhang_m, wall_height_m),
        (half_length, 0.0, peak_z),
        (-half_length, 0.0, peak_z),
    ]
    right_vertices = [
        (-half_length, 0.0, peak_z),
        (half_length, 0.0, peak_z),
        (half_length + overhang_m, half_width + overhang_m, wall_height_m),
        (-half_length - overhang_m, half_width + overhang_m, wall_height_m),
    ]
    return mesh(left_vertices + right_vertices, [(0, 1, 2, 3), (4, 5, 6, 7)])
