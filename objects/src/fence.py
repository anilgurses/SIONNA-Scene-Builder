from __future__ import annotations

from sionna_scene_objects import FENCE_OBJECT

from .common import MeshAsset, MeshPartAsset, box_mesh, combine_meshes, cylinder_mesh


def build_asset() -> MeshAsset:
    cfg = FENCE_OBJECT
    half_x = cfg.footprint_size_x_m / 2.0
    half_y = cfg.footprint_size_y_m / 2.0
    corners = [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)]
    meshes = [
        box_mesh(
            -half_x + cfg.pad_inset_m,
            -half_y + cfg.pad_inset_m,
            -cfg.pad_sink_depth_m,
            half_x - cfg.pad_inset_m,
            half_y - cfg.pad_inset_m,
            cfg.pad_raise_m,
        )
    ]

    for side_index in range(4):
        x0, y0 = corners[side_index]
        x1, y1 = corners[(side_index + 1) % 4]
        side_length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        post_count = max(2, int(round(side_length / cfg.post_spacing_m)) + 1)
        for post_index in range(post_count):
            t = post_index / (post_count - 1)
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            meshes.append(
                cylinder_mesh(
                    (px, py, 0.0),
                    (px, py, cfg.height_m + cfg.post_extra_height_m),
                    cfg.post_radius_m,
                    cfg.post_segments,
                )
            )
        for rail_height in cfg.rail_heights_m:
            meshes.append(
                cylinder_mesh(
                    (x0, y0, rail_height),
                    (x1, y1, rail_height),
                    cfg.rail_radius_m,
                    cfg.rail_segments,
                )
            )

    combined = combine_meshes(*meshes)
    return MeshAsset(
        asset_id=cfg.asset_id,
        description="Square perimeter fence with posts and rails.",
        native_size_m=(cfg.footprint_size_x_m, cfg.footprint_size_y_m, cfg.height_m + cfg.post_extra_height_m),
        parts=(
            MeshPartAsset(
                part_id="Fence",
                material_key=cfg.material_key,
                vertices=combined.vertices,
                faces=combined.faces,
            ),
        ),
    )
