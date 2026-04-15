from __future__ import annotations

from sionna_scene_objects import ENCLOSURE_OBJECT

from .common import MeshAsset, MeshPartAsset, box_mesh


def build_asset() -> MeshAsset:
    cfg = ENCLOSURE_OBJECT
    half_x = cfg.width_m / 2.0
    half_y = cfg.depth_m / 2.0
    enclosure_mesh = box_mesh(-half_x, -half_y, 0.0, half_x, half_y, cfg.height_m)
    return MeshAsset(
        asset_id=cfg.asset_id,
        description="Equipment enclosure box.",
        native_size_m=(cfg.width_m, cfg.depth_m, cfg.height_m),
        parts=(
            MeshPartAsset(
                part_id="Enclosure",
                material_key=cfg.material_key,
                vertices=enclosure_mesh.vertices,
                faces=enclosure_mesh.faces,
            ),
        ),
    )
