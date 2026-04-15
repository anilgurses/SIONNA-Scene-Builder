from __future__ import annotations

from sionna_scene_objects import TREE_OBJECT

from .common import MeshAsset, MeshPartAsset, combine_meshes, cone_mesh, cylinder_mesh, sphere_mesh, translated


def build_assets() -> tuple[MeshAsset, MeshAsset]:
    return (_build_broadleaf_asset(), _build_pine_asset())


def _build_broadleaf_asset() -> MeshAsset:
    cfg = TREE_OBJECT
    trunk = cylinder_mesh(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, cfg.native_broadleaf_height_m * cfg.trunk_ratio),
        cfg.native_broadleaf_crown_radius_m * cfg.broadleaf_trunk_radius_ratio,
        cfg.trunk_segments,
    )
    crown_base = cfg.native_broadleaf_height_m * cfg.trunk_ratio
    canopy = combine_meshes(
        sphere_mesh(0.0, 0.0, crown_base + cfg.native_broadleaf_crown_radius_m * 0.95, cfg.native_broadleaf_crown_radius_m, cfg.canopy_rings, cfg.canopy_segments),
        sphere_mesh(-cfg.native_broadleaf_crown_radius_m * 0.45, 0.10, crown_base + cfg.native_broadleaf_crown_radius_m * 0.70, cfg.native_broadleaf_crown_radius_m * 0.65, cfg.canopy_rings, cfg.canopy_segments),
        sphere_mesh(cfg.native_broadleaf_crown_radius_m * 0.45, 0.05, crown_base + cfg.native_broadleaf_crown_radius_m * 0.78, cfg.native_broadleaf_crown_radius_m * 0.62, cfg.canopy_rings, cfg.canopy_segments),
        sphere_mesh(0.10, -cfg.native_broadleaf_crown_radius_m * 0.45, crown_base + cfg.native_broadleaf_crown_radius_m * 0.60, cfg.native_broadleaf_crown_radius_m * 0.58, cfg.canopy_rings, cfg.canopy_segments),
        sphere_mesh(-0.12, cfg.native_broadleaf_crown_radius_m * 0.38, crown_base + cfg.native_broadleaf_crown_radius_m * 1.18, cfg.native_broadleaf_crown_radius_m * 0.48, cfg.canopy_rings, cfg.canopy_segments),
    )
    return MeshAsset(
        asset_id=cfg.broadleaf_asset_id,
        description="Broadleaf tree with clustered canopy.",
        native_size_m=(
            cfg.native_broadleaf_crown_radius_m * 2.0,
            cfg.native_broadleaf_crown_radius_m * 2.0,
            cfg.native_broadleaf_height_m,
        ),
        parts=(
            MeshPartAsset("Tree_Trunk", cfg.trunk_material_key, trunk.vertices, trunk.faces),
            MeshPartAsset("Tree_Canopy", cfg.canopy_material_key, canopy.vertices, canopy.faces),
        ),
    )


def _build_pine_asset() -> MeshAsset:
    cfg = TREE_OBJECT
    trunk_height = cfg.native_pine_height_m * cfg.trunk_ratio
    trunk = cylinder_mesh(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, trunk_height),
        cfg.native_pine_crown_radius_m * cfg.pine_trunk_radius_ratio,
        cfg.trunk_segments,
    )
    cone_a = cone_mesh(0.0, 0.0, trunk_height * 0.55, cfg.native_pine_crown_radius_m * 1.00, cfg.native_pine_height_m * 0.34, cfg.canopy_segments)
    cone_b = cone_mesh(0.0, 0.0, trunk_height * 0.92, cfg.native_pine_crown_radius_m * 0.74, cfg.native_pine_height_m * 0.28, cfg.canopy_segments)
    cone_c = cone_mesh(0.0, 0.0, trunk_height * 1.20, cfg.native_pine_crown_radius_m * 0.48, cfg.native_pine_height_m * 0.20, cfg.canopy_segments)
    canopy = combine_meshes(cone_a, cone_b, cone_c)
    return MeshAsset(
        asset_id=cfg.pine_asset_id,
        description="Pine tree with stacked conical canopy.",
        native_size_m=(
            cfg.native_pine_crown_radius_m * 2.0,
            cfg.native_pine_crown_radius_m * 2.0,
            cfg.native_pine_height_m,
        ),
        parts=(
            MeshPartAsset("Tree_Trunk", cfg.trunk_material_key, trunk.vertices, trunk.faces),
            MeshPartAsset("Tree_Canopy", cfg.canopy_material_key, canopy.vertices, canopy.faces),
        ),
    )
