from __future__ import annotations

import math

from sionna_scene_objects import TOWER_OBJECT

from .common import (
    MeshAsset,
    MeshPartAsset,
    box_mesh,
    combine_meshes,
    cylinder_mesh,
    rotated_z,
    translated,
)


def build_asset() -> MeshAsset:
    cfg = TOWER_OBJECT
    native_height = cfg.native_height_m
    base_half_width = cfg.base_half_width_m
    top_half_width = cfg.top_half_width_m
    segment_count = max(cfg.min_segment_count, int(round(native_height / cfg.segment_height_m)))
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]

    def half_width_at(height_m: float) -> float:
        ratio = max(0.0, min(1.0, height_m / max(native_height, 1e-6)))
        return base_half_width * (1.0 - ratio) + top_half_width * ratio

    def level_height(index: int) -> float:
        return native_height * index / segment_count

    tower_segments = []
    for sx, sy in corners:
        for index in range(segment_count):
            z0 = level_height(index)
            z1 = level_height(index + 1)
            s0 = half_width_at(z0)
            s1 = half_width_at(z1)
            tower_segments.append(
                cylinder_mesh(
                    (sx * s0, sy * s0, z0),
                    (sx * s1, sy * s1, z1),
                    cfg.leg_radius_m,
                    cfg.leg_segments,
                )
            )

    for index in range(0, segment_count + 1, cfg.ring_step_segments):
        level_z = level_height(index)
        half_width = half_width_at(level_z)
        ring = [(sx * half_width, sy * half_width, level_z) for sx, sy in corners]
        for corner_index in range(4):
            tower_segments.append(
                cylinder_mesh(
                    ring[corner_index],
                    ring[(corner_index + 1) % 4],
                    cfg.ring_radius_m,
                    cfg.ring_segments,
                )
            )

    for index in range(0, segment_count, cfg.cross_brace_step_segments):
        z0 = level_height(index)
        z1 = level_height(min(segment_count, index + cfg.cross_brace_step_segments))
        s0 = half_width_at(z0)
        s1 = half_width_at(z1)
        bottom = [(sx * s0, sy * s0, z0) for sx, sy in corners]
        top = [(sx * s1, sy * s1, z1) for sx, sy in corners]
        for face_index in range(4):
            next_index = (face_index + 1) % 4
            tower_segments.append(
                cylinder_mesh(
                    bottom[face_index],
                    top[next_index],
                    cfg.cross_brace_radius_m,
                    cfg.cross_brace_segments,
                )
            )
            tower_segments.append(
                cylinder_mesh(
                    bottom[next_index],
                    top[face_index],
                    cfg.cross_brace_radius_m,
                    cfg.cross_brace_segments,
                )
            )

    pad_size = cfg.foundation_pad_size_m / 2.0
    tower_segments.extend(
        box_mesh(
            sx * base_half_width - pad_size,
            sy * base_half_width - pad_size,
            -cfg.foundation_pad_depth_m,
            sx * base_half_width + pad_size,
            sy * base_half_width + pad_size,
            cfg.foundation_pad_raise_m,
        )
        for sx, sy in corners
    )
    tower_segments.append(
        cylinder_mesh(
            (0.0, 0.0, native_height + cfg.top_mast_base_offset_m),
            (0.0, 0.0, native_height + cfg.top_mast_height_m),
            cfg.top_mast_radius_m,
            cfg.top_mast_segments,
        )
    )

    tower_mesh = combine_meshes(*tower_segments)
    parts = [
        MeshPartAsset(
            part_id="Tower",
            material_key=cfg.metal_material_key,
            vertices=tower_mesh.vertices,
            faces=tower_mesh.faces,
        )
    ]

    top_reach = half_width_at(native_height * cfg.top_antenna_height_ratio) + cfg.antenna_reach_offset_m
    for index, azimuth_deg in enumerate(cfg.top_antenna_azimuths_deg):
        parts.append(
            _antenna_part(
                part_id=f"ant_top_{index}",
                material_key=cfg.antenna_material_key,
                azimuth_deg=azimuth_deg,
                radius=top_reach,
                center_z=native_height * cfg.top_antenna_height_ratio,
                length_m=cfg.antenna_length_m,
                width_m=cfg.antenna_width_m,
                depth_m=cfg.antenna_depth_m,
            )
        )

    mid_reach = half_width_at(native_height * cfg.mid_antenna_height_ratio) + cfg.antenna_reach_offset_m
    for index, azimuth_deg in enumerate(cfg.mid_antenna_azimuths_deg):
        parts.append(
            _antenna_part(
                part_id=f"ant_mid_{index}",
                material_key=cfg.antenna_material_key,
                azimuth_deg=azimuth_deg,
                radius=mid_reach,
                center_z=native_height * cfg.mid_antenna_height_ratio,
                length_m=cfg.antenna_length_m,
                width_m=cfg.antenna_width_m,
                depth_m=cfg.antenna_depth_m,
            )
        )

    return MeshAsset(
        asset_id=cfg.asset_id,
        description="Lattice tower with antenna panels.",
        native_size_m=(base_half_width * 2.0, base_half_width * 2.0, native_height + cfg.top_mast_height_m),
        parts=tuple(parts),
    )


def _antenna_part(
    part_id: str,
    material_key: str,
    azimuth_deg: float,
    radius: float,
    center_z: float,
    length_m: float,
    width_m: float,
    depth_m: float,
) -> MeshPartAsset:
    local = box_mesh(
        -depth_m / 2.0,
        -width_m / 2.0,
        -length_m / 2.0,
        depth_m / 2.0,
        width_m / 2.0,
        length_m / 2.0,
    )
    world = translated(
        rotated_z(local, azimuth_deg),
        radius * math.cos(math.radians(azimuth_deg)),
        radius * math.sin(math.radians(azimuth_deg)),
        center_z,
    )
    return MeshPartAsset(
        part_id=part_id,
        material_key=material_key,
        vertices=world.vertices,
        faces=world.faces,
        use_face_normals=True,
    )
