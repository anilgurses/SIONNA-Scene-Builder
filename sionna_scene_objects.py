from __future__ import annotations

from dataclasses import dataclass
import math
import re


ITU_PREVIEW_COLORS: dict[str, tuple[float, float, float]] = {
    "marble": (0.701, 0.644, 0.485),
    "concrete": (0.539, 0.539, 0.539),
    "wood": (0.266, 0.109, 0.060),
    "metal": (0.220, 0.220, 0.254),
    "brick": (0.402, 0.112, 0.087),
    "glass": (0.168, 0.139, 0.509),
    "floorboard": (0.539, 0.386, 0.025),
    "ceiling_board": (0.376, 0.539, 0.117),
    "chipboard": (0.509, 0.159, 0.323),
    "plasterboard": (0.051, 0.539, 0.133),
    "plywood": (0.136, 0.076, 0.539),
    "very_dry_ground": (0.539, 0.319, 0.223),
    "medium_dry_ground": (0.539, 0.181, 0.076),
    "wet_ground": (0.539, 0.027, 0.147),
}

ASSET_EXPORT_DIR_NAME = "object_assets"
SCENE_LAYOUT_FILENAME = "scene_layout.json"
SCENE_EXPORT_XML_NAME = "lw_1_aerpaw.xml"


@dataclass(frozen=True)
class ITUMaterialSpec:
    key: str
    itu_type: str
    thickness_m: float | None = None
    scattering_coefficient: float = 0.0
    xpd_coefficient: float = 0.0

    @property
    def preview_color(self) -> tuple[float, float, float]:
        return ITU_PREVIEW_COLORS[self.itu_type]

    @property
    def xml_id(self) -> str:
        return f"mat-itu_{self.itu_type}"

    def xml_block(self, indent: str = "\t") -> str:
        r, g, b = self.preview_color
        return (
            f'{indent}<bsdf type="twosided" id="{self.xml_id}" name="{self.xml_id}">\n'
            f'{indent}\t<bsdf type="diffuse">\n'
            f'{indent}\t\t<rgb name="reflectance" value="{r:.6f} {g:.6f} {b:.6f}"/>\n'
            f'{indent}\t</bsdf>\n'
            f'{indent}</bsdf>'
        )


@dataclass(frozen=True)
class BlenderMaterialStyle:
    base_color: tuple[float, float, float]
    metallic: float
    roughness: float


@dataclass(frozen=True)
class DetectionConfig:
    tile_res_m: float = 2.0
    export_texture_min_longest_px: int = 4096
    scan_edge_buffer_m: float = 8.0
    building_fence_clearance_m: float = 1.5
    tree_tower_exclude_pad_m: float = 10.0
    tree_building_exclude_pad_m: float = 1.0
    langsam_max_side_px: int = 2048
    langsam_prompt: str = "building . house . barn . shed . roof"
    langsam_box_threshold: float = 0.12
    langsam_text_threshold: float = 0.12
    building_min_area_m2: float = 8.0
    building_max_area_m2: float = 2500.0
    building_default_height_m: float = 4.0
    building_duplicate_distance_m: float = 3.0
    building_min_compactness: float = 0.22
    building_min_real_height_m: float = 1.5
    building_max_real_height_m: float = 15.0
    building_height_percentile_min_m: float = 2.5
    building_height_percentile_max_m: float = 30.0
    tree_min_height_m: float = 3.0
    tree_max_height_m: float = 15.0
    tree_placement_grid_m: float = 6.0
    tree_crown_overlap_ratio: float = 0.65


@dataclass(frozen=True)
class TowerRegistryEntry:
    lat: float
    lon: float
    height_m: float
    shift_m: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class TowerObject:
    asset_id: str = "tower_lattice"
    native_height_m: float = 12.0
    plan_rotation_deg: float = 45.0
    base_clearance_m: float = 0.05
    base_half_width_m: float = 1.2
    top_half_width_m: float = 0.4
    segment_height_m: float = 0.5
    min_segment_count: int = 10
    leg_radius_m: float = 0.038
    leg_segments: int = 5
    ring_step_segments: int = 2
    ring_radius_m: float = 0.022
    ring_segments: int = 5
    cross_brace_step_segments: int = 2
    cross_brace_radius_m: float = 0.018
    cross_brace_segments: int = 5
    foundation_pad_size_m: float = 0.50
    foundation_pad_depth_m: float = 0.16
    foundation_pad_raise_m: float = 0.04
    top_mast_base_offset_m: float = 0.05
    top_mast_height_m: float = 1.20
    top_mast_radius_m: float = 0.032
    top_mast_segments: int = 6
    top_antenna_height_ratio: float = 0.89
    mid_antenna_height_ratio: float = 0.63
    antenna_reach_offset_m: float = 0.30
    antenna_depth_m: float = 0.12
    antenna_width_m: float = 0.56
    antenna_length_m: float = 1.52
    top_antenna_azimuths_deg: tuple[float, float, float] = (45.0, 165.0, 285.0)
    mid_antenna_azimuths_deg: tuple[float, float, float] = (105.0, 225.0, 345.0)
    metal_material_key: str = "tower_metal"
    antenna_material_key: str = "antenna_metal"
    metal: ITUMaterialSpec = ITUMaterialSpec("tower-metal", "metal", thickness_m=0.05)
    antenna_material: ITUMaterialSpec = ITUMaterialSpec("tower-antenna-metal", "metal", thickness_m=0.01)


@dataclass(frozen=True)
class FenceObject:
    asset_id: str = "fence_square"
    footprint_size_x_m: float = 6.0
    footprint_size_y_m: float = 6.0
    height_m: float = 2.2
    post_extra_height_m: float = 0.3
    post_spacing_m: float = 2.0
    post_radius_m: float = 0.04
    post_segments: int = 5
    rail_heights_m: tuple[float, float] = (0.6, 1.8)
    rail_radius_m: float = 0.018
    rail_segments: int = 4
    pad_inset_m: float = 0.3
    pad_sink_depth_m: float = 0.02
    pad_raise_m: float = 0.06
    material_key: str = "fence_metal"

    @property
    def half_size_x_m(self) -> float:
        return self.footprint_size_x_m / 2.0

    @property
    def half_size_y_m(self) -> float:
        return self.footprint_size_y_m / 2.0


@dataclass(frozen=True)
class EnclosureObject:
    asset_id: str = "equipment_enclosure"
    width_m: float = 1.0
    depth_m: float = 1.0
    height_m: float = 1.5
    material_key: str = "fence_metal"


@dataclass(frozen=True)
class HutObject:
    asset_id: str = "hut_basic"
    native_length_m: float = 6.0
    native_width_m: float = 4.0
    max_area_m2: float = 60.0
    max_distance_to_tower_m: float = 30.0
    wall_height_m: float = 2.6
    roof_peak_height_m: float = 3.2
    roof_overhang_m: float = 0.18
    slab_padding_m: float = 0.18
    slab_thickness_m: float = 0.10
    shell_material_key: str = "hut_shell"
    slab_material_key: str = "hut_slab"
    shell: ITUMaterialSpec = ITUMaterialSpec("hut-shell-metal", "metal", thickness_m=0.010)
    slab: ITUMaterialSpec = ITUMaterialSpec("hut-slab-concrete", "concrete", thickness_m=0.180)

    def matches_detected_structure(
        self,
        centroid_x: float,
        centroid_y: float,
        area_m2: float,
        tower_x: float,
        tower_y: float,
    ) -> bool:
        return (
            area_m2 <= self.max_area_m2
            and math.hypot(centroid_x - tower_x, centroid_y - tower_y) <= self.max_distance_to_tower_m
        )


@dataclass(frozen=True)
class FarmBuildingObject:
    flat_asset_id: str = "farm_building_flat"
    gable_asset_id: str = "farm_building_gable"
    native_length_m: float = 16.0
    native_width_m: float = 10.0
    native_wall_height_m: float = 4.0
    native_roof_peak_height_m: float = 5.4
    gable_aspect_threshold: float = 1.5
    roof_rise_ratio: float = 0.20
    roof_rise_min_m: float = 0.50
    roof_rise_max_m: float = 1.50
    slab_padding_m: float = 0.25
    slab_thickness_m: float = 0.12
    wall_material_key: str = "farm_wall"
    roof_material_key: str = "farm_roof"
    slab_material_key: str = "farm_slab"
    wall: ITUMaterialSpec = ITUMaterialSpec("farm-wall-concrete", "concrete", thickness_m=0.200)
    roof: ITUMaterialSpec = ITUMaterialSpec("farm-roof-metal", "metal", thickness_m=0.010)
    slab: ITUMaterialSpec = ITUMaterialSpec("farm-slab-concrete", "concrete", thickness_m=0.200)


@dataclass(frozen=True)
class TreeObject:
    broadleaf_asset_id: str = "tree_broadleaf"
    pine_asset_id: str = "tree_pine"
    min_height_m: float = 4.0
    min_crown_radius_m: float = 0.9
    trunk_ratio: float = 0.34
    pine_ratio_threshold: float = 0.20
    broadleaf_trunk_radius_ratio: float = 0.07
    pine_trunk_radius_ratio: float = 0.05
    native_broadleaf_height_m: float = 8.0
    native_broadleaf_crown_radius_m: float = 2.4
    native_pine_height_m: float = 9.0
    native_pine_crown_radius_m: float = 1.8
    trunk_segments: int = 6
    canopy_segments: int = 6
    canopy_rings: int = 4
    trunk_material_key: str = "tree_trunk"
    canopy_material_key: str = "tree_canopy"
    trunk: ITUMaterialSpec = ITUMaterialSpec("tree-trunk-wood", "wood", thickness_m=0.150)
    canopy: ITUMaterialSpec = ITUMaterialSpec("tree-canopy-wood", "wood", thickness_m=0.250)

    def normalize_dimensions(self, height_m: float, crown_radius_m: float) -> tuple[float, float]:
        height_m = max(self.min_height_m, float(height_m))
        crown_radius_m = max(self.min_crown_radius_m, float(crown_radius_m), height_m * 0.18)
        return height_m, crown_radius_m

    def is_pine(self, height_m: float, crown_radius_m: float) -> bool:
        return crown_radius_m / max(height_m, 0.1) < self.pine_ratio_threshold


@dataclass(frozen=True)
class RenderConfig:
    spp: int = 4096
    res_x_px: int = 1920
    res_y_px: int = 1080
    max_depth: int = 12
    fov_deg: float = 58.715509
    camera_offset_xy_m: tuple[float, float] = (-35.0, -50.0)
    camera_extra_height_m: float = 22.0
    camera_target_offset_xy_m: tuple[float, float] = (2.0, 0.0)
    camera_target_height_ratio: float = 0.55
    lens_mm: float = 32.0
    near_clip_m: float = 0.5
    far_clip_m: float = 5000.0
    sun_location_m: tuple[float, float, float] = (60.0, -40.0, 80.0)
    sun_energy: float = 5.0
    sun_angle_deg: float = 0.5
    sun_rotation_deg: tuple[float, float, float] = (48.0, 0.0, 215.0)
    world_color: tuple[float, float, float] = (0.48, 0.65, 0.90)
    world_strength: float = 0.65
    constant_radiance: tuple[float, float, float] = (0.312, 0.4225, 0.585)
    directional_irradiance: tuple[float, float, float] = (5.0, 5.0, 5.0)
    directional_origin_m: tuple[float, float, float] = (60.0, 80.0, 40.0)
    directional_target_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


FT_TO_M = 0.3048006096012192
DETECTION_CONFIG = DetectionConfig()
TOWER_OBJECT = TowerObject()
FENCE_OBJECT = FenceObject()
ENCLOSURE_OBJECT = EnclosureObject()
HUT_OBJECT = HutObject()
FARM_BUILDING_OBJECT = FarmBuildingObject()
TREE_OBJECT = TreeObject()
RENDER_CONFIG = RenderConfig()

TOWER_REGISTRY: dict[str, TowerRegistryEntry] = {
    "LW1": TowerRegistryEntry(35.72750947, -78.69595819, 12.0, (0.0, -6.0)),
    "LW2": TowerRegistryEntry(35.72821305, -78.70090823, 10.0),
    "LW3": TowerRegistryEntry(35.72491205, -78.69190014, 20.0),
    "LW4": TowerRegistryEntry(35.73318358, -78.69836420, 12.0),
    "LW5": TowerRegistryEntry(35.74294142, -78.69962993, 18.0),
}
PRIMARY_TOWER_NAME = "LW1"

TERRAIN_GROUND = ITUMaterialSpec("terrain-ground", "medium_dry_ground", thickness_m=0.300)
FENCE_METAL = ITUMaterialSpec("fence-metal", "metal", thickness_m=0.004)

MATERIAL_LIBRARY: dict[str, ITUMaterialSpec] = {
    "terrain_ground": TERRAIN_GROUND,
    "tower_metal": TOWER_OBJECT.metal,
    "antenna_metal": TOWER_OBJECT.antenna_material,
    "hut_shell": HUT_OBJECT.shell,
    "hut_slab": HUT_OBJECT.slab,
    "farm_wall": FARM_BUILDING_OBJECT.wall,
    "farm_roof": FARM_BUILDING_OBJECT.roof,
    "farm_slab": FARM_BUILDING_OBJECT.slab,
    "fence_metal": FENCE_METAL,
    "tree_trunk": TREE_OBJECT.trunk,
    "tree_canopy": TREE_OBJECT.canopy,
}

MATERIAL_STYLES: dict[str, BlenderMaterialStyle] = {
    "terrain_ground": BlenderMaterialStyle(TERRAIN_GROUND.preview_color, metallic=0.0, roughness=0.92),
    "tower_metal": BlenderMaterialStyle(TOWER_OBJECT.metal.preview_color, metallic=0.88, roughness=0.28),
    "antenna_metal": BlenderMaterialStyle(TOWER_OBJECT.antenna_material.preview_color, metallic=0.86, roughness=0.24),
    "hut_shell": BlenderMaterialStyle(HUT_OBJECT.shell.preview_color, metallic=0.82, roughness=0.34),
    "hut_slab": BlenderMaterialStyle(HUT_OBJECT.slab.preview_color, metallic=0.0, roughness=0.82),
    "farm_wall": BlenderMaterialStyle(FARM_BUILDING_OBJECT.wall.preview_color, metallic=0.0, roughness=0.80),
    "farm_roof": BlenderMaterialStyle(FARM_BUILDING_OBJECT.roof.preview_color, metallic=0.78, roughness=0.38),
    "farm_slab": BlenderMaterialStyle(FARM_BUILDING_OBJECT.slab.preview_color, metallic=0.0, roughness=0.84),
    "fence_metal": BlenderMaterialStyle(FENCE_METAL.preview_color, metallic=0.82, roughness=0.36),
    "tree_trunk": BlenderMaterialStyle((0.28, 0.19, 0.10), metallic=0.0, roughness=0.92),
    "tree_canopy": BlenderMaterialStyle((0.16, 0.38, 0.15), metallic=0.0, roughness=0.96),
}


def blender_material_style(material_key: str) -> BlenderMaterialStyle:
    return MATERIAL_STYLES[material_key]


def sanitize_identifier(text: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", text.strip())
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe or "scene_part"
