"""Wavefront OBJ import and export for the handheld scene.

Export writes one OBJ plus one MTL file; import reads the OBJ and the MTL it
references. Only the pieces this project produces are supported: positions,
normals, uvs, triangle or polygon faces, `o`/`g` groups and `usemtl` with Kd/Ns.
"""
import os

import numpy as np

from .scene import Material, Mesh, Scene, SceneObject, Transform


def _material_lines(materials, names):
    lines = []
    for name, material in zip(names, materials):
        r, g, b = material.color
        lines += [
            f"newmtl {name}",
            f"Kd {r:.6f} {g:.6f} {b:.6f}",
            f"Ks 0.200000 0.200000 0.200000",
            f"Ns {max(1.0, (1.0 - material.roughness) * 200.0):.2f}",
            f"d 1.0",
            f"illum 2",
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
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "newmtl":
                current = parts[1]
                materials[current] = Material()
            elif current and parts[0] == "Kd" and len(parts) >= 4:
                materials[current].color = tuple(float(v) for v in parts[1:4])
            elif current and parts[0] == "Ns" and len(parts) >= 2:
                ns = float(parts[1])
                materials[current].roughness = max(0.05, min(1.0, 1.0 - ns / 200.0))
    return materials


def import_obj(path):
    """Read `path` into a list of (name, Mesh, Material)."""
    directory = os.path.dirname(os.path.abspath(path))
    positions, normals, uvs = [], [], []
    objects = []
    current = None
    material_map = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            key = parts[0]
            if key == "v":
                positions.append([float(v) for v in parts[1:4]])
            elif key == "vn":
                normals.append([float(v) for v in parts[1:4]])
            elif key == "vt":
                uvs.append([float(v) for v in parts[1:3]])
            elif key == "mtllib":
                material_map.update(_parse_mtl(os.path.join(directory, parts[1])))
            elif key in ("o", "g"):
                current = {"name": parts[1] if len(parts) > 1 else "object",
                           "faces": [], "material": "default"}
                objects.append(current)
            elif key == "usemtl" and current is not None:
                current["material"] = parts[1]
            elif key == "f":
                if current is None:
                    current = {"name": "object", "faces": [], "material": "default"}
                    objects.append(current)
                face = []
                for token in parts[1:]:
                    pieces = token.split("/")
                    vi = int(pieces[0]) - 1
                    ti = int(pieces[1]) - 1 if len(pieces) > 1 and pieces[1] else vi
                    ni = int(pieces[2]) - 1 if len(pieces) > 2 and pieces[2] else vi
                    face.append((vi, ni, ti))
                # Fan-triangulate polygons.
                for k in range(1, len(face) - 1):
                    current["faces"].append([face[0], face[k], face[k + 1]])

    pos_array = np.array(positions, np.float32) if positions else np.zeros((0, 3), np.float32)
    norm_array = np.array(normals, np.float32) if normals else None
    uv_array = np.array(uvs, np.float32) if uvs else None
    result = []
    for entry in objects:
        faces = entry["faces"]
        if not faces:
            continue
        used = sorted({i for face in faces for i, _, _ in face})
        remap = {old: new for new, old in enumerate(used)}
        mesh_positions = pos_array[used]
        mesh_uvs = np.zeros((len(used), 2), np.float32)
        if uv_array is not None:
            # Each OBJ vertex may carry several uvs; keep the first one used.
            for face in faces:
                for vi, _, ti in face:
                    if 0 <= ti < len(uv_array):
                        mesh_uvs[remap[vi]] = uv_array[ti]
        if norm_array is not None:
            mesh_normals = np.zeros((len(used), 3), np.float32)
            for face in faces:
                for vi, ni, _ in face:
                    if 0 <= ni < len(norm_array):
                        mesh_normals[remap[vi]] = norm_array[ni]
            missing = np.linalg.norm(mesh_normals, axis=1) < 1e-6
            mesh_normals[missing] = (0, 1, 0)
        else:
            mesh_normals = np.zeros((len(used), 3), np.float32)
            for face in faces:
                a, b, c = (mesh_positions[remap[f[0]]] for f in face)
                normal = np.cross(b - a, c - a)
                length = np.linalg.norm(normal)
                normal = normal / length if length > 1e-9 else np.array([0, 1, 0], np.float32)
                for vi, _, _ in face:
                    mesh_normals[remap[vi]] += normal
            mesh_normals /= np.maximum(np.linalg.norm(mesh_normals, axis=1, keepdims=True), 1e-6)
        mesh_faces = np.array([[remap[vi] for vi, _, _ in face] for face in faces], np.int32)
        material = material_map.get(entry["material"], Material())
        result.append((entry["name"], Mesh(mesh_positions, mesh_normals, mesh_uvs, mesh_faces),
                       material))
    return result


def load_into(scene, path):
    """Append the objects of an OBJ file to `scene`, framing them near the camera."""
    loaded = import_obj(path)
    if not loaded:
        raise ValueError(f"{path} contains no faces")
    low = np.min([mesh.positions.min(axis=0) for _, mesh, _ in loaded], axis=0)
    high = np.max([mesh.positions.max(axis=0) for _, mesh, _ in loaded], axis=0)
    center = (low + high) / 2
    target = np.array([0.0, 0.0, -9.0], np.float32)
    for name, mesh, material in loaded:
        transform = Transform(position=tuple(target - center), scale=(1.0, 1.0, 1.0))
        scene.objects.append(SceneObject(name=name, mesh=mesh, material=material,
                                         transform=transform, primitive="obj"))
    scene.selected = len(scene.objects) - 1
    return len(loaded)
