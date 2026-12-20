"""Wavefront OBJ import and export for the handheld scene.

Export writes one OBJ plus one MTL file; import reads the OBJ and the MTL it
references, including negative indices, multi-corner normals/UVs, polygons,
`o`/`g` groups and `usemtl` with Kd/Ns/Pm/Pr and StellarFishery texture tags.
"""
import math
import os

import numpy as np

from .scene import Material, Mesh, Scene, SceneObject, Transform


def _material_lines(materials, names):
    lines = []
    for name, material in zip(names, materials):
        r, g, b = material.color
        ks = 0.04 + 0.76 * material.metallic + 0.2 * (1.0 - material.roughness)
        ks = min(1.0, max(0.04, ks))
        lines += [
            f"newmtl {name}",
            f"Kd {r:.6f} {g:.6f} {b:.6f}",
            f"Ks {ks:.6f} {ks:.6f} {ks:.6f}",
            f"Ns {max(1.0, (1.0 - material.roughness) * 200.0):.2f}",
            f"Pm {material.metallic:.4f}",
            f"Pr {material.roughness:.4f}",
            f"# stellar_texture {material.texture}",
            f"# stellar_texture_scale {material.texture_scale:.4f}",
            "d 1.0",
            "illum 2",
            "",
        ]
    return lines


def export_scene(scene, path):
    """Write `scene` to `path.obj` and a companion `.mtl`; returns both paths."""
    base, _ = os.path.splitext(path)
    mtl_path = base + ".mtl"
    names = [f"mat{i}_{obj.primitive}" for i, obj in enumerate(scene.objects)]
    obj_lines = ["# StellarFishery scene", f"mtllib {os.path.basename(mtl_path)}"]
    index = 1
    for name, obj in zip(names, scene.objects):
        positions, normals = obj.world_positions()
        uvs = obj.mesh.uvs
        obj_lines += [f"o {obj.name}", f"usemtl {name}"]
        obj_lines += [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in positions]
        obj_lines += [f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}" for n in normals]
        obj_lines += [f"vt {uv[0]:.6f} {uv[1]:.6f}" for uv in uvs]
        for face in obj.mesh.faces:
            a, b, c = (int(i) + index for i in face)
            obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        index += len(positions)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(obj_lines) + "\n")
    with open(mtl_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(_material_lines(materials_of(scene), names)) + "\n")
    return path, mtl_path


def materials_of(scene):
    return [obj.material for obj in scene.objects]


def _parse_mtl(path):
    materials = {}
    current = None
    if not os.path.isfile(path):
        return materials
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if current and stripped.startswith("# stellar_texture_scale"):
                parts = stripped.split()
                if len(parts) >= 3:
                    try:
                        materials[current].texture_scale = max(0.5, float(parts[2]))
                    except ValueError:
                        pass
                continue
            if current and stripped.startswith("# stellar_texture"):
                parts = stripped.split()
                if len(parts) >= 3 and parts[2] in ("plain", "checker", "stripes", "grain"):
                    materials[current].texture = parts[2]
                continue
            if stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0] == "newmtl" and len(parts) >= 2:
                current = stripped.split(None, 1)[1].strip()
                materials[current] = Material()
            elif current and parts[0] == "Kd" and len(parts) >= 4:
                materials[current].color = tuple(
                    max(0.0, min(1.0, float(v))) for v in parts[1:4]
                )
            elif current and parts[0] == "Ns" and len(parts) >= 2:
                ns = float(parts[1])
                materials[current].roughness = max(0.05, min(1.0, 1.0 - ns / 200.0))
            elif current and parts[0] == "Pr" and len(parts) >= 2:
                materials[current].roughness = max(0.05, min(1.0, float(parts[1])))
            elif current and parts[0] == "Pm" and len(parts) >= 2:
                materials[current].metallic = max(0.0, min(1.0, float(parts[1])))
    return materials


def _resolve_index(token, count):
    idx = int(token)
    return count + idx if idx < 0 else idx - 1


def import_obj(path):
    """Read `path` into a list of (name, Mesh, Material)."""
    directory = os.path.dirname(os.path.abspath(path))
    positions, normals, uvs = [], [], []
    objects = []
    current = None
    active_material = "default"
    material_map = {}

    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            key = parts[0]
            if key == "v" and len(parts) >= 4:
                positions.append([float(v) for v in parts[1:4]])
            elif key == "vn" and len(parts) >= 4:
                normals.append([float(v) for v in parts[1:4]])
            elif key == "vt" and len(parts) >= 3:
                uvs.append([float(v) for v in parts[1:3]])
            elif key == "mtllib" and len(parts) >= 2:
                mtl_name = stripped.split(None, 1)[1].strip()
                material_map.update(_parse_mtl(os.path.join(directory, mtl_name)))
            elif key in ("o", "g"):
                name = stripped.split(None, 1)[1].strip() if len(parts) > 1 else "object"
                current = {"name": name, "faces": [], "material": active_material}
                objects.append(current)
            elif key == "usemtl" and len(parts) >= 2:
                active_material = stripped.split(None, 1)[1].strip()
                if current is not None:
                    if current["faces"] and current["material"] != active_material:
                        # Split into a new sub-object if material changes mid-object.
                        current = {
                            "name": f"{current['name']}_{active_material}",
                            "faces": [],
                            "material": active_material,
                        }
                        objects.append(current)
                    else:
                        current["material"] = active_material
            elif key == "f" and len(parts) >= 4:
                if current is None:
                    default_name = os.path.splitext(os.path.basename(path))[0] or "object"
                    current = {"name": default_name, "faces": [], "material": active_material}
                    objects.append(current)
                face = []
                n_pos, n_uv, n_nrm = len(positions), len(uvs), len(normals)
                for token in parts[1:]:
                    pieces = token.split("/")
                    vi = _resolve_index(pieces[0], n_pos)
                    ti = _resolve_index(pieces[1], n_uv) if len(pieces) > 1 and pieces[1] else -1
                    ni = _resolve_index(pieces[2], n_nrm) if len(pieces) > 2 and pieces[2] else -1
                    if 0 <= vi < n_pos:
                        face.append((vi, ti, ni))
                # Fan-triangulate convex/simple polygons.
                for k in range(1, len(face) - 1):
                    current["faces"].append((face[0], face[k], face[k + 1]))

    pos_array = np.array(positions, np.float32) if positions else np.zeros((0, 3), np.float32)
    norm_array = np.array(normals, np.float32) if normals else None
    uv_array = np.array(uvs, np.float32) if uvs else None

    result = []
    for entry in objects:
        faces = entry["faces"]
        if not faces:
            continue
        # Deduplicate per (vi, ti, ni) corner so hard edges & UV seams stay intact.
        corner_map = {}
        mesh_pos, mesh_nrm, mesh_uv, mesh_faces = [], [], [], []
        has_any_normal = False
        for tri in faces:
            tri_idx = []
            for vi, ti, ni in tri:
                key = (vi, ti, ni)
                idx = corner_map.get(key)
                if idx is None:
                    idx = len(mesh_pos)
                    corner_map[key] = idx
                    mesh_pos.append(pos_array[vi])
                    if uv_array is not None and 0 <= ti < len(uv_array):
                        mesh_uv.append(uv_array[ti])
                    else:
                        mesh_uv.append((0.0, 0.0))
                    if norm_array is not None and 0 <= ni < len(norm_array):
                        mesh_nrm.append(norm_array[ni])
                        has_any_normal = True
                    else:
                        mesh_nrm.append((0.0, 0.0, 0.0))
                tri_idx.append(idx)
            mesh_faces.append(tri_idx)

        mesh_positions = np.asarray(mesh_pos, np.float32)
        mesh_uvs = np.asarray(mesh_uv, np.float32)
        mesh_normals = np.asarray(mesh_nrm, np.float32)
        mesh_faces_arr = np.asarray(mesh_faces, np.int32)

        # Compute face normals for any vertices missing normals.
        missing = np.linalg.norm(mesh_normals, axis=1) < 1e-6
        if not has_any_normal or missing.any():
            acc = np.zeros_like(mesh_normals)
            v0 = mesh_positions[mesh_faces_arr[:, 0]]
            v1 = mesh_positions[mesh_faces_arr[:, 1]]
            v2 = mesh_positions[mesh_faces_arr[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(fn_len > 1e-9, fn / np.maximum(fn_len, 1e-9),
                          np.array([0.0, 1.0, 0.0], np.float32))
            for col in range(3):
                np.add.at(acc, mesh_faces_arr[:, col], fn)
            acc_len = np.linalg.norm(acc, axis=1, keepdims=True)
            acc = np.where(acc_len > 1e-6, acc / np.maximum(acc_len, 1e-6),
                           np.array([0.0, 1.0, 0.0], np.float32))
            mesh_normals[missing] = acc[missing]
        else:
            mesh_normals /= np.maximum(np.linalg.norm(mesh_normals, axis=1, keepdims=True), 1e-6)

        src_mat = material_map.get(entry["material"])
        material = Material(
            color=src_mat.color,
            metallic=src_mat.metallic,
            roughness=src_mat.roughness,
            texture=src_mat.texture,
            texture_scale=src_mat.texture_scale,
        ) if src_mat is not None else Material()
        result.append((entry["name"], Mesh(mesh_positions, mesh_normals, mesh_uvs, mesh_faces_arr),
                       material))
    return result


def load_into(scene, path, camera=None, ground_fn=None):
    """Append the objects of an OBJ file to `scene`, framing them near the camera."""
    loaded = import_obj(path)
    if not loaded:
        raise ValueError(f"{path} contains no faces")
    low = np.min([mesh.positions.min(axis=0) for _, mesh, _ in loaded], axis=0)
    high = np.max([mesh.positions.max(axis=0) for _, mesh, _ in loaded], axis=0)
    center = (low + high) / 2
    extent = float(np.max(high - low))
    # Normalize extreme external OBJ scales while leaving unit-scale scenes intact.
    scale = 1.0
    if extent > 1e-5 and (extent > 6.0 or extent < 0.2):
        scale = 2.0 / extent

    if camera is not None:
        dist = max(3.5, min(8.0, extent * scale * 1.4 + 2.0))
        tx = float(camera.x + math.sin(camera.yaw) * dist)
        tz = float(camera.z + math.cos(camera.yaw) * dist)
        ground = float(ground_fn(tx, tz)) if ground_fn is not None else 0.0
        base_y = max(0.0, ground) if camera.height >= 0 else max(ground + 0.3, camera.height - 0.5)
        half_h = float((high[1] - low[1]) * 0.5 * scale)
        target = np.array([tx, base_y + half_h, tz], np.float32)
    else:
        target = np.array([0.0, 0.0, -9.0], np.float32)

    for name, mesh, material in loaded:
        # Center each sub-mesh around the group's centroid so rotation/scaling pivot cleanly.
        centered = Mesh(
            positions=(mesh.positions - center).astype(np.float32),
            normals=mesh.normals,
            uvs=mesh.uvs,
            faces=mesh.faces,
        )
        transform = Transform(
            position=(float(target[0]), float(target[1]), float(target[2])),
            scale=(scale, scale, scale),
        )
        scene.objects.append(SceneObject(name=name, mesh=centered, material=material,
                                         transform=transform, primitive="obj"))
    scene.selected = len(scene.objects) - 1
    return len(loaded)
