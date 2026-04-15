from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


ASSET_SCHEMA_VERSION = 1
REGISTRY_FILENAME = "registry.json"


Vec3 = tuple[float, float, float]
Face = tuple[int, ...]


@dataclass(frozen=True)
class MeshData:
    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]


@dataclass(frozen=True)
class MeshPartAsset:
    part_id: str
    material_key: str
    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]
    use_face_normals: bool = False

    def to_dict(self) -> dict:
        return {
            "part_id": self.part_id,
            "material_key": self.material_key,
            "use_face_normals": self.use_face_normals,
            "vertices": [list(v) for v in self.vertices],
            "faces": [list(face) for face in self.faces],
        }


@dataclass(frozen=True)
class MeshAsset:
    asset_id: str
    description: str
    native_size_m: tuple[float, float, float]
    parts: tuple[MeshPartAsset, ...]

    def to_dict(self) -> dict:
        return {
            "schema_version": ASSET_SCHEMA_VERSION,
            "asset_id": self.asset_id,
            "description": self.description,
            "native_size_m": list(self.native_size_m),
            "parts": [part.to_dict() for part in self.parts],
        }


def rounded_vertex(vertex: Vec3, digits: int = 6) -> Vec3:
    return tuple(round(float(value), digits) for value in vertex)


def mesh(vertices: list[Vec3], faces: list[Face]) -> MeshData:
    return MeshData(tuple(rounded_vertex(v) for v in vertices), tuple(tuple(face) for face in faces))


def combine_meshes(*meshes_in: MeshData) -> MeshData:
    vertices: list[Vec3] = []
    faces: list[Face] = []
    offset = 0
    for item in meshes_in:
        vertices.extend(item.vertices)
        for face in item.faces:
            faces.append(tuple(index + offset for index in face))
        offset += len(item.vertices)
    return mesh(vertices, faces)


def translated(item: MeshData, dx: float, dy: float, dz: float) -> MeshData:
    return mesh(
        [(x + dx, y + dy, z + dz) for x, y, z in item.vertices],
        list(item.faces),
    )


def scaled(item: MeshData, sx: float, sy: float, sz: float) -> MeshData:
    return mesh(
        [(x * sx, y * sy, z * sz) for x, y, z in item.vertices],
        list(item.faces),
    )


def rotated_z(item: MeshData, angle_deg: float) -> MeshData:
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return mesh(
        [
            (x * cos_a - y * sin_a, x * sin_a + y * cos_a, z)
            for x, y, z in item.vertices
        ],
        list(item.faces),
    )


def box_mesh(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> MeshData:
    vertices = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (0, 4, 7, 3),
    ]
    return mesh(vertices, faces)


def polygon_prism_mesh(points_xy: list[tuple[float, float]], z0: float, z1: float) -> MeshData:
    bottom = [(x, y, z0) for x, y in points_xy]
    top = [(x, y, z1) for x, y in points_xy]
    vertices = bottom + top
    faces: list[Face] = []
    count = len(points_xy)
    for index in range(count):
        next_index = (index + 1) % count
        faces.append((index, next_index, count + next_index, count + index))
    faces.append(tuple(reversed(range(count))))
    faces.append(tuple(range(count, 2 * count)))
    return mesh(vertices, faces)


def polygon_walls_mesh(points_xy: list[tuple[float, float]], z0: float, z1: float) -> MeshData:
    bottom = [(x, y, z0) for x, y in points_xy]
    top = [(x, y, z1) for x, y in points_xy]
    vertices = bottom + top
    faces: list[Face] = []
    count = len(points_xy)
    for index in range(count):
        next_index = (index + 1) % count
        faces.append((index, next_index, count + next_index, count + index))
    return mesh(vertices, faces)


def cylinder_mesh(
    p0: Vec3,
    p1: Vec3,
    radius: float,
    segments: int,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> MeshData:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9:
        return mesh([], [])

    ax = (dx / length, dy / length, dz / length)
    up = (0.0, 0.0, 1.0) if abs(ax[2]) < 0.9 else (1.0, 0.0, 0.0)
    e1 = normalize(cross(ax, up))
    e2 = cross(ax, e1)

    bottom: list[Vec3] = []
    top: list[Vec3] = []
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        offset = (
            radius * (cos_a * e1[0] + sin_a * e2[0]),
            radius * (cos_a * e1[1] + sin_a * e2[1]),
            radius * (cos_a * e1[2] + sin_a * e2[2]),
        )
        bottom.append((p0[0] + offset[0], p0[1] + offset[1], p0[2] + offset[2]))
        top.append((p1[0] + offset[0], p1[1] + offset[1], p1[2] + offset[2]))

    vertices = bottom + top
    faces: list[Face] = []
    for index in range(segments):
        next_index = (index + 1) % segments
        faces.append((index, next_index, segments + next_index, segments + index))
    if cap_bottom:
        faces.append(tuple(reversed(range(segments))))
    if cap_top:
        faces.append(tuple(range(segments, 2 * segments)))
    return mesh(vertices, faces)


def cone_mesh(cx: float, cy: float, base_z: float, radius: float, height: float, segments: int) -> MeshData:
    apex = (cx, cy, base_z + height)
    ring = []
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        ring.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle), base_z))

    vertices = ring + [apex]
    apex_index = len(ring)
    faces: list[Face] = []
    for index in range(segments):
        next_index = (index + 1) % segments
        faces.append((index, next_index, apex_index))
    faces.append(tuple(reversed(range(segments))))
    return mesh(vertices, faces)


def sphere_mesh(cx: float, cy: float, cz: float, radius: float, rings: int, segments: int) -> MeshData:
    top = (cx, cy, cz + radius)
    bottom = (cx, cy, cz - radius)
    layers: list[list[Vec3]] = []
    for ring_index in range(1, rings):
        phi = math.pi * ring_index / rings
        ring_radius = radius * math.sin(phi)
        ring_z = cz + radius * math.cos(phi)
        row: list[Vec3] = []
        for segment_index in range(segments):
            theta = 2.0 * math.pi * segment_index / segments
            row.append((cx + ring_radius * math.cos(theta), cy + ring_radius * math.sin(theta), ring_z))
        layers.append(row)

    vertices = [top]
    for row in layers:
        vertices.extend(row)
    vertices.append(bottom)

    faces: list[Face] = []
    top_row_offset = 1
    first_row = range(top_row_offset, top_row_offset + segments)
    for index in range(segments):
        next_index = (index + 1) % segments
        faces.append((0, first_row[index], first_row[next_index]))

    for layer_index in range(len(layers) - 1):
        start = 1 + layer_index * segments
        next_start = start + segments
        for index in range(segments):
            next_index = (index + 1) % segments
            faces.append(
                (
                    start + index,
                    next_start + index,
                    next_start + next_index,
                    start + next_index,
                )
            )

    bottom_index = len(vertices) - 1
    last_row_start = len(vertices) - 1 - segments
    for index in range(segments):
        next_index = (index + 1) % segments
        faces.append((bottom_index, last_row_start + next_index, last_row_start + index))

    return mesh(vertices, faces)


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def normalize(vector: Vec3) -> Vec3:
    length = math.sqrt(sum(value * value for value in vector))
    if length < 1e-9:
        return (0.0, 0.0, 1.0)
    return tuple(value / length for value in vector)


def write_asset(asset: MeshAsset, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_path = out_dir / f"{asset.asset_id}.json"
    with asset_path.open("w", encoding="utf-8") as handle:
        json.dump(asset.to_dict(), handle, separators=(",", ":"))
    return {
        "asset_id": asset.asset_id,
        "file": asset_path.name,
        "description": asset.description,
        "native_size_m": list(asset.native_size_m),
    }


def write_registry(entries: list[dict], out_dir: Path) -> Path:
    registry_path = out_dir / REGISTRY_FILENAME
    with registry_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": ASSET_SCHEMA_VERSION,
                "assets": entries,
            },
            handle,
            separators=(",", ":"),
        )
    return registry_path
