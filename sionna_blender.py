from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
import shutil
import struct
import sys
import time

import bpy
import mathutils
import numpy as np


def write_ply_binary(path, vertices, faces):
    verts = np.asarray(vertices, dtype=np.float32)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(verts.tobytes())
        if not faces:
            return
        unique_lens = {len(face) for face in faces}
        if len(unique_lens) == 1:
            n = unique_lens.pop()
            record = np.empty(len(faces), dtype=[("c", "u1"), ("i", "<i4", n)])
            record["c"] = n
            record["i"] = np.asarray(faces, dtype=np.int32)
            handle.write(record.tobytes())
        else:
            for face in faces:
                handle.write(struct.pack(f"<B{len(face)}i", len(face), *face))


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for block in list(bpy.data.meshes):
    bpy.data.meshes.remove(block)
for block in list(bpy.data.materials):
    bpy.data.materials.remove(block)
for block in list(bpy.data.images):
    bpy.data.images.remove(block)

_script_dir = os.path.dirname(os.path.abspath(__file__))
_here = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else _script_dir
_candidates = [
    os.path.join(_here, "scene_layout.json"),
    os.path.join(_here, "export", "scene_layout.json"),
]

_layout_path = next((path for path in _candidates if os.path.isfile(path)), None)
if _layout_path is None:
    raise FileNotFoundError("scene_layout.json not found.")
with open(_layout_path, encoding="utf-8") as handle:
    LAYOUT = json.load(handle)
_data_dir = os.path.dirname(_layout_path)
print(f"[scene] Loaded: {_layout_path}")

for _module_dir in (_data_dir, _script_dir):
    if _module_dir and _module_dir not in sys.path:
        sys.path.insert(0, _module_dir)

import sionna_scene_objects as _scene_objects  # noqa: E402


_FALLBACK_ITU_PREVIEW_COLORS = {
    "metal": (0.220, 0.220, 0.254),
    "concrete": (0.539, 0.539, 0.539),
    "wood": (0.266, 0.109, 0.060),
    "medium_dry_ground": (0.539, 0.181, 0.076),
}


@dataclass(frozen=True)
class _FallbackITUMaterialSpec:
    key: str
    itu_type: str

    @property
    def preview_color(self):
        return _FALLBACK_ITU_PREVIEW_COLORS[self.itu_type]

    @property
    def xml_id(self):
        return f"mat-itu_{self.itu_type}"

    def xml_block(self, indent="\t"):
        r, g, b = self.preview_color
        return (
            f'{indent}<bsdf type="twosided" id="{self.xml_id}" name="{self.xml_id}">\n'
            f'{indent}\t<bsdf type="diffuse">\n'
            f'{indent}\t\t<rgb name="reflectance" value="{r:.6f} {g:.6f} {b:.6f}"/>\n'
            f'{indent}\t</bsdf>\n'
            f'{indent}</bsdf>'
        )


@dataclass(frozen=True)
class _FallbackMaterialStyle:
    base_color: tuple[float, float, float]
    metallic: float
    roughness: float


@dataclass(frozen=True)
class _FallbackRenderConfig:
    spp: int = 4096
    res_x_px: int = 1920
    res_y_px: int = 1080
    max_depth: int = 12
    fov_deg: float = 58.715509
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


_DEFAULT_MATERIAL_LIBRARY = {
    "terrain_ground": _FallbackITUMaterialSpec("terrain-ground", "medium_dry_ground"),
    "tower_metal": _FallbackITUMaterialSpec("tower-metal", "metal"),
    "antenna_metal": _FallbackITUMaterialSpec("tower-antenna-metal", "metal"),
    "hut_shell": _FallbackITUMaterialSpec("hut-shell-metal", "metal"),
    "hut_slab": _FallbackITUMaterialSpec("hut-slab-concrete", "concrete"),
    "farm_wall": _FallbackITUMaterialSpec("farm-wall-concrete", "concrete"),
    "farm_roof": _FallbackITUMaterialSpec("farm-roof-metal", "metal"),
    "farm_slab": _FallbackITUMaterialSpec("farm-slab-concrete", "concrete"),
    "fence_metal": _FallbackITUMaterialSpec("fence-metal", "metal"),
    "tree_trunk": _FallbackITUMaterialSpec("tree-trunk-wood", "wood"),
    "tree_canopy": _FallbackITUMaterialSpec("tree-canopy-wood", "wood"),
}

_DEFAULT_MATERIAL_STYLES = {
    "terrain_ground": _FallbackMaterialStyle((0.539, 0.181, 0.076), 0.0, 0.92),
    "tower_metal": _FallbackMaterialStyle((0.220, 0.220, 0.254), 0.88, 0.28),
    "antenna_metal": _FallbackMaterialStyle((0.220, 0.220, 0.254), 0.86, 0.24),
    "hut_shell": _FallbackMaterialStyle((0.220, 0.220, 0.254), 0.82, 0.34),
    "hut_slab": _FallbackMaterialStyle((0.539, 0.539, 0.539), 0.0, 0.82),
    "farm_wall": _FallbackMaterialStyle((0.539, 0.539, 0.539), 0.0, 0.80),
    "farm_roof": _FallbackMaterialStyle((0.220, 0.220, 0.254), 0.78, 0.38),
    "farm_slab": _FallbackMaterialStyle((0.539, 0.539, 0.539), 0.0, 0.84),
    "fence_metal": _FallbackMaterialStyle((0.220, 0.220, 0.254), 0.82, 0.36),
    "tree_trunk": _FallbackMaterialStyle((0.28, 0.19, 0.10), 0.0, 0.92),
    "tree_canopy": _FallbackMaterialStyle((0.16, 0.38, 0.15), 0.0, 0.96),
}


def _fallback_sanitize_identifier(text):
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(text).strip())
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe or "scene_part"


def _fallback_blender_material_style(material_key):
    return _DEFAULT_MATERIAL_STYLES[material_key]


ASSET_EXPORT_DIR_NAME = getattr(_scene_objects, "ASSET_EXPORT_DIR_NAME", "object_assets")
SCENE_EXPORT_XML_NAME = getattr(_scene_objects, "SCENE_EXPORT_XML_NAME", "lw_1_aerpaw.xml")
RENDER_CONFIG = getattr(_scene_objects, "RENDER_CONFIG", _FallbackRenderConfig())
MATERIAL_LIBRARY = getattr(_scene_objects, "MATERIAL_LIBRARY", _DEFAULT_MATERIAL_LIBRARY)
sanitize_identifier = getattr(_scene_objects, "sanitize_identifier", _fallback_sanitize_identifier)
_style_fn = getattr(_scene_objects, "blender_material_style", None)
blender_material_style = _style_fn if callable(_style_fn) else _fallback_blender_material_style


TERRAIN = LAYOUT["terrain"]
NX, NY = TERRAIN["grid_nx"], TERRAIN["grid_ny"]
XMIN, XMAX = TERRAIN["xmin"], TERRAIN["xmax"]
YMIN, YMAX = TERRAIN["ymin"], TERRAIN["ymax"]
STEP = TERRAIN["step"]
ELEVS = TERRAIN["elevations"]
Z_MIN, Z_MAX = TERRAIN["z_min"], TERRAIN["z_max"]
RELIEF = Z_MAX - Z_MIN

TEX_PATH = os.path.join(_data_dir, "terrain_texture.png")
HAVE_TEX = os.path.isfile(TEX_PATH)

SIONNA_EXPORT_DIR = os.path.join(_data_dir, "sionna_scene")
SIONNA_MESH_DIR = os.path.join(SIONNA_EXPORT_DIR, "meshes")
SIONNA_TEX_DIR = os.path.join(SIONNA_EXPORT_DIR, "textures")
os.makedirs(SIONNA_MESH_DIR, exist_ok=True)
os.makedirs(SIONNA_TEX_DIR, exist_ok=True)

BLENDER_VIZ_KINDS = {"tower", "fence", "enclosure", "farm_building", "hut"}
BLENDER_AGGREGATE_KINDS = {"tree"}

ASSET_DIR = os.path.join(_data_dir, LAYOUT.get("asset_directory", ASSET_EXPORT_DIR_NAME))
REGISTRY_PATH = os.path.join(ASSET_DIR, "registry.json")
if not os.path.isfile(REGISTRY_PATH):
    raise FileNotFoundError(f"Object asset registry not found: {REGISTRY_PATH}")
with open(REGISTRY_PATH, encoding="utf-8") as handle:
    _registry_data = json.load(handle)
ASSET_REGISTRY = {entry["asset_id"]: entry for entry in _registry_data["assets"]}
ASSET_CACHE = {}

CAMERA = LAYOUT.get("camera", {})
CAMERA_ORIGIN = CAMERA.get("origin", [0.0, 0.0, 50.0])
CAMERA_TARGET = CAMERA.get("target", [0.0, 0.0, 0.0])
print(f"[scene] Terrain {NX}x{NY}, relief={RELIEF:.1f} m, instances={len(LAYOUT.get('instances', []))}")


def get_terrain_z(x, y):
    col_f = (x - XMIN) / STEP
    row_f = (y - YMIN) / STEP
    c0 = max(0, min(NX - 2, int(math.floor(col_f))))
    r0 = max(0, min(NY - 2, int(math.floor(row_f))))
    fc = max(0.0, min(1.0, col_f - c0))
    fr = max(0.0, min(1.0, row_f - r0))
    z00 = ELEVS[r0 * NX + c0]
    z10 = ELEVS[r0 * NX + (c0 + 1)]
    z01 = ELEVS[(r0 + 1) * NX + c0]
    z11 = ELEVS[(r0 + 1) * NX + (c0 + 1)]
    return z00 * (1 - fc) * (1 - fr) + z10 * fc * (1 - fr) + z01 * (1 - fc) * fr + z11 * fc * fr


def make_mat(name, color, metallic=0.0, roughness=0.5):
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


MATERIAL_CACHE = {}


def material_spec_for_key(material_key):
    spec = MATERIAL_LIBRARY.get(material_key)
    if spec is None:
        spec = _DEFAULT_MATERIAL_LIBRARY.get(material_key)
    if spec is None:
        raise KeyError(f"Unknown material key: {material_key}")
    return spec


def material_for_key(material_key):
    cached = MATERIAL_CACHE.get(material_key)
    if cached is not None:
        return cached
    try:
        style = blender_material_style(material_key)
    except Exception:
        style = _fallback_blender_material_style(material_key)
    mat = make_mat(f"ITU_{material_key}", style.base_color, metallic=style.metallic, roughness=style.roughness)
    MATERIAL_CACHE[material_key] = mat
    return mat


def ensure_col(name):
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(collection)
    return collection


def load_asset(asset_id):
    cached = ASSET_CACHE.get(asset_id)
    if cached is not None:
        return cached
    entry = ASSET_REGISTRY.get(asset_id)
    if entry is None:
        raise KeyError(f"Unknown asset id: {asset_id}")
    asset_path = os.path.join(ASSET_DIR, entry["file"])
    with open(asset_path, encoding="utf-8") as handle:
        asset_data = json.load(handle)
    ASSET_CACHE[asset_id] = asset_data
    return asset_data


def transform_vertices(vertices, location, scale, rotation_deg):
    rx, ry, rz = rotation_deg
    if abs(rx) > 1e-6 or abs(ry) > 1e-6:
        raise ValueError("Only Z-axis asset rotations are supported.")
    angle = math.radians(rz)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    out = []
    for vx, vy, vz in vertices:
        sx = vx * scale[0]
        sy = vy * scale[1]
        sz = vz * scale[2]
        out.append(
            (
                location[0] + sx * cos_a - sy * sin_a,
                location[1] + sx * sin_a + sy * cos_a,
                location[2] + sz,
            )
        )
    return out


def create_mesh_object(name, vertices, faces, material_key, use_face_normals, collection_name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    ensure_col(collection_name).objects.link(obj)
    if len(mesh.polygons):
        smooth = np.full(len(mesh.polygons), not use_face_normals, dtype=bool)
        mesh.polygons.foreach_set("use_smooth", smooth)
        mesh.update()
    assign(obj, material_for_key(material_key))
    return obj


CREATED_PARTS = []


def register_export_part(object_name, ply_filename, shape_name, material_key, use_face_normals):
    CREATED_PARTS.append(
        {
            "object_name": object_name,
            "ply_filename": ply_filename,
            "shape_name": shape_name,
            "material_key": material_key,
            "use_face_normals": use_face_normals,
        }
    )


_t0 = time.time()
print(f"[terrain] Building {NX}x{NY} mesh ...")
terrain_mesh = bpy.data.meshes.new("Terrain")
terrain_vertices = []
terrain_faces = []
for row_index in range(NY):
    y_value = YMIN + row_index * STEP
    for col_index in range(NX):
        x_value = XMIN + col_index * STEP
        terrain_vertices.append((x_value, y_value, ELEVS[row_index * NX + col_index]))
for row_index in range(NY - 1):
    for col_index in range(NX - 1):
        top_left = row_index * NX + col_index
        terrain_faces.append((top_left, top_left + 1, top_left + NX + 1, top_left + NX))
terrain_mesh.from_pydata(terrain_vertices, [], terrain_faces)
terrain_mesh.update()
terrain_obj = bpy.data.objects.new("Terrain", terrain_mesh)
ensure_col("Terrain").objects.link(terrain_obj)
assign(terrain_obj, material_for_key("terrain_ground"))
if len(terrain_mesh.polygons):
    terrain_smooth = np.ones(len(terrain_mesh.polygons), dtype=bool)
    terrain_mesh.polygons.foreach_set("use_smooth", terrain_smooth)
    terrain_mesh.update()

uv_layer = terrain_obj.data.uv_layers.new(name="UVMap")
n_loops = len(terrain_obj.data.loops)
vertex_indices = np.empty(n_loops, dtype=np.int32)
terrain_obj.data.loops.foreach_get("vertex_index", vertex_indices)
cols = (vertex_indices % NX).astype(np.float32) / max(NX - 1, 1)
rows = (vertex_indices // NX).astype(np.float32) / max(NY - 1, 1)
uvs = np.empty(n_loops * 2, dtype=np.float32)
uvs[0::2] = cols
uvs[1::2] = rows
uv_layer.data.foreach_set("uv", uvs.tolist())
terrain_obj.data.update()

if HAVE_TEX:
    sat_mat = bpy.data.materials.new("TerrainSatellite")
    sat_mat.use_nodes = True
    nodes = sat_mat.node_tree.nodes
    links = sat_mat.node_tree.links
    nodes.clear()
    output_node = nodes.new("ShaderNodeOutputMaterial")
    output_node.location = (400, 0)
    bsdf_node = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_node.location = (100, 0)
    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.location = (-300, 0)
    uv_node = nodes.new("ShaderNodeTexCoord")
    uv_node.location = (-550, 0)
    bsdf_node.inputs["Roughness"].default_value = 0.92
    tex_node.image = bpy.data.images.load(TEX_PATH)
    tex_node.image.colorspace_settings.name = "sRGB"
    links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
    links.new(tex_node.outputs["Color"], bsdf_node.inputs["Base Color"])
    links.new(bsdf_node.outputs["BSDF"], output_node.inputs["Surface"])
    assign(terrain_obj, sat_mat)
    print("[terrain] Satellite texture applied")
write_ply_binary(os.path.join(SIONNA_MESH_DIR, "Terrain.ply"), terrain_vertices, terrain_faces)
register_export_part("Terrain", "Terrain.ply", "terrain-mesh", "terrain_ground", False)
print(f"[terrain] Done ({time.time() - _t0:.1f}s)")


_t1 = time.time()
instance_counts = {}
aggregate_buckets = {}
for instance in LAYOUT.get("instances", []):
    asset = load_asset(instance["asset_id"])
    scale = instance.get("scale", [1.0, 1.0, 1.0])
    rotation_deg = instance.get("rotation_deg", [0.0, 0.0, 0.0])
    location = instance.get("location", [0.0, 0.0, 0.0])
    kind = instance.get("kind", "scene")
    create_in_blender = kind in BLENDER_VIZ_KINDS
    aggregate_in_blender = kind in BLENDER_AGGREGATE_KINDS
    collection_name = sanitize_identifier(kind).title().replace("_", "")
    for part in asset["parts"]:
        part_slug = sanitize_identifier(part["part_id"]).lower()
        object_name = sanitize_identifier(f"{instance['id']}__{part_slug}")
        vertices = transform_vertices(part["vertices"], location, scale, rotation_deg)
        faces = part["faces"]
        material_key = part["material_key"]
        use_face_normals = bool(part.get("use_face_normals", False))
        ply_filename = f"{object_name}.ply"
        write_ply_binary(os.path.join(SIONNA_MESH_DIR, ply_filename), vertices, faces)
        if create_in_blender:
            create_mesh_object(
                object_name,
                vertices,
                faces,
                material_key,
                use_face_normals,
                collection_name,
            )
        elif aggregate_in_blender:
            bucket_key = (kind, material_key)
            bucket = aggregate_buckets.get(bucket_key)
            if bucket is None:
                bucket = {
                    "verts": [],
                    "faces": [],
                    "use_face_normals": use_face_normals,
                    "collection_name": collection_name,
                }
                aggregate_buckets[bucket_key] = bucket
            base = len(bucket["verts"])
            bucket["verts"].extend(vertices)
            bucket["faces"].extend([tuple(idx + base for idx in face) for face in faces])
        register_export_part(
            object_name=object_name,
            ply_filename=ply_filename,
            shape_name=object_name.lower(),
            material_key=material_key,
            use_face_normals=use_face_normals,
        )
    instance_counts[kind] = instance_counts.get(kind, 0) + 1

for (kind, material_key), bucket in aggregate_buckets.items():
    if not bucket["faces"]:
        continue
    aggregate_name = sanitize_identifier(f"{kind}_{material_key}_aggregate")
    create_mesh_object(
        aggregate_name,
        bucket["verts"],
        bucket["faces"],
        material_key,
        bucket["use_face_normals"],
        bucket["collection_name"],
    )
    print(f"[assets] Aggregated {kind}/{material_key}: {len(bucket['verts'])} verts, {len(bucket['faces'])} faces")

print(f"[assets] Placed {sum(instance_counts.values())} instances ({time.time() - _t1:.1f}s)")
for kind, count in sorted(instance_counts.items()):
    print(f"  {kind}: {count}")


bpy.ops.object.light_add(type="SUN", location=RENDER_CONFIG.sun_location_m)
sun = bpy.context.active_object
sun.name = "Sun"
sun.data.energy = RENDER_CONFIG.sun_energy
sun.data.angle = math.radians(RENDER_CONFIG.sun_angle_deg)
sun.rotation_euler = tuple(math.radians(value) for value in RENDER_CONFIG.sun_rotation_deg)
sun.select_set(False)

world = bpy.context.scene.world
world.use_nodes = True
background = world.node_tree.nodes["Background"]
background.inputs["Color"].default_value = (*RENDER_CONFIG.world_color, 1.0)
background.inputs["Strength"].default_value = RENDER_CONFIG.world_strength

if bpy.data.objects.get("Camera"):
    cam3d = bpy.data.objects["Camera"]
else:
    bpy.ops.object.camera_add()
    cam3d = bpy.context.active_object
cam3d.name = "Camera"
cam3d.location = CAMERA_ORIGIN
target_vector = mathutils.Vector(CAMERA_TARGET)
direction = (target_vector - mathutils.Vector(cam3d.location)).normalized()
cam3d.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
cam3d.data.lens = CAMERA.get("lens_mm", RENDER_CONFIG.lens_mm)
cam3d.data.clip_start = CAMERA.get("near_clip_m", RENDER_CONFIG.near_clip_m)
cam3d.data.clip_end = CAMERA.get("far_clip_m", RENDER_CONFIG.far_clip_m)
bpy.context.scene.camera = cam3d
cam3d.select_set(False)


print("\n[export] Collecting materials ...")
_t_export = time.time()
used_materials = {}
for part in CREATED_PARTS:
    material_spec = material_spec_for_key(part["material_key"])
    used_materials[material_spec.xml_id] = material_spec

if HAVE_TEX:
    shutil.copy2(TEX_PATH, os.path.join(SIONNA_TEX_DIR, "terrain_texture.png"))
    print("[export] Copied terrain texture")

camera_origin_str = ", ".join(f"{value:.1f}" for value in CAMERA_ORIGIN)
camera_target_str = ", ".join(f"{value:.1f}" for value in CAMERA_TARGET)
xml_materials = "\n\n".join(material.xml_block("\t") for material in used_materials.values())
xml_shapes = []
for part in CREATED_PARTS:
    face_normals_attr = (
        '\n\t\t<boolean name="face_normals" value="true"/>'
        if part["use_face_normals"]
        else ""
    )
    material = material_spec_for_key(part["material_key"])
    xml_shapes.append(
        f'\t<shape type="ply" id="{part["shape_name"]}" name="{part["shape_name"]}">\n'
        f'\t\t<string name="filename" value="meshes/{part["ply_filename"]}"/>{face_normals_attr}\n'
        f'\t\t<ref id="{material.xml_id}" name="bsdf"/>\n'
        f"\t</shape>"
    )

xml_header = f"""\
<scene version="2.1.0">

\t<default name="spp" value="{RENDER_CONFIG.spp}"/>
\t<default name="resx" value="{RENDER_CONFIG.res_x_px}"/>
\t<default name="resy" value="{RENDER_CONFIG.res_y_px}"/>

\t<integrator type="path" id="elm__0" name="elm__0">
\t\t<integer name="max_depth" value="{RENDER_CONFIG.max_depth}"/>
\t</integrator>
\t<sensor type="perspective" id="elm__31" name="elm__31">
\t\t<string name="fov_axis" value="x"/>
\t\t<float name="fov" value="{RENDER_CONFIG.fov_deg:.6f}"/>
\t\t<float name="principal_point_offset_x" value="0.000000"/>
\t\t<float name="principal_point_offset_y" value="-0.000000"/>
\t\t<float name="near_clip" value="{CAMERA.get("near_clip_m", RENDER_CONFIG.near_clip_m):.6f}"/>
\t\t<float name="far_clip" value="{CAMERA.get("far_clip_m", RENDER_CONFIG.far_clip_m):.6f}"/>
\t\t<transform name="to_world">
\t\t\t<lookat origin="{camera_origin_str}"
\t\t\t        target="{camera_target_str}"
\t\t\t        up="0, 0, 1"/>
\t\t</transform>
\t\t<sampler type="independent" name="sampler">
\t\t\t<integer name="sample_count" value="$spp"/>
\t\t</sampler>
\t\t<film type="hdrfilm" name="film">
\t\t\t<integer name="width" value="$resx"/>
\t\t\t<integer name="height" value="$resy"/>
\t\t</film>
\t</sensor>

{xml_materials}

\t<emitter type="constant" id="elm__1" name="elm__1">
\t\t<rgb value="{RENDER_CONFIG.constant_radiance[0]:.6f} {RENDER_CONFIG.constant_radiance[1]:.6f} {RENDER_CONFIG.constant_radiance[2]:.6f}" name="radiance"/>
\t</emitter>
\t<emitter type="directional" id="elm__30" name="elm__30">
\t\t<rgb value="{RENDER_CONFIG.directional_irradiance[0]:.6f} {RENDER_CONFIG.directional_irradiance[1]:.6f} {RENDER_CONFIG.directional_irradiance[2]:.6f}" name="irradiance"/>
\t\t<transform name="to_world">
\t\t\t<lookat origin="{RENDER_CONFIG.directional_origin_m[0]}, {RENDER_CONFIG.directional_origin_m[1]}, {RENDER_CONFIG.directional_origin_m[2]}"
\t\t\t        target="{RENDER_CONFIG.directional_target_m[0]}, {RENDER_CONFIG.directional_target_m[1]}, {RENDER_CONFIG.directional_target_m[2]}"
\t\t\t        up="0, 0, 1"/>
\t\t</transform>
\t</emitter>

"""

xml_footer = """
</scene>
"""

xml_path = os.path.join(SIONNA_EXPORT_DIR, SCENE_EXPORT_XML_NAME)
with open(xml_path, "w", encoding="utf-8") as handle:
    handle.write(xml_header)
    handle.write("\n".join(xml_shapes))
    handle.write(xml_footer)

print(f"[export] Wrote {xml_path}")
print(f"[export] Done ({time.time() - _t_export:.1f}s)")
print(f"\n  Sionna scene ready at: {SIONNA_EXPORT_DIR}/")
