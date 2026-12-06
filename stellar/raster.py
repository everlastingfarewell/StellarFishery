"""Flat-shaded software rasterizer for the handheld scene.

Projection matches `stellar.handheld.Ocean` exactly, so meshes sit on the water
plane the CPU renderer draws. Faces are painted back to front with PIL's polygon
filler (C speed on the handheld) instead of a per-pixel numpy rasterizer, which
was an order of magnitude too slow on the A53. A cache keyed on the camera pose
and the scene contents skips the whole pass while nothing moves.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

NEAR = 0.08
MAX_T = 1e6

_cache = {"key": None, "rgb": None, "mask": None}


def basis(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c, 0.0, -s], np.float32), np.array([s, 0.0, c], np.float32)


def view_offsets(points, camera, yaw):
    eye = np.array([camera.x, camera.height, camera.z], np.float32)
    right, forward = basis(yaw)
    e = points - eye
    return e @ right, e[:, 1], e @ forward


def project(e_r, e_y, e_f, yaw, pitch, width, height):
    """Screen x/y and ray parameter t, mirroring the Ocean ray construction."""
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    safe_f = np.where(np.abs(e_f) > 1e-6, e_f, 1e-6)
    ratio = e_y / safe_f
    denom = cos_p - ratio * sin_p
    denom = np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    rd = -(sin_p + ratio * cos_p) / denom
    f = cos_p + rd * sin_p
    rr = e_r / safe_f * f
    t = e_f / np.where(np.abs(f) > 1e-6, f, 1e-6)
    x = rr / 0.82 * height + width / 2
    y = (rd / 0.82 + 0.26) * height
    return x, y, t


def _key(scene, camera, pitch, width, height):
    parts = [round(camera.x, 3), round(camera.height, 3), round(camera.z, 3),
             round(camera.yaw, 4), round(pitch, 4), width, height]
    for obj in scene.objects:
        t = obj.transform
        m = obj.material
        parts += [obj.name, *t.position, *t.rotation, *t.scale,
                  m.color, m.metallic, m.roughness, m.texture, m.texture_scale]
    light = scene.light
    parts += [*light.position, *light.color, light.intensity,
              *light.sun_direction, light.sun_intensity, light.ambient]
    return tuple(parts)


def render(scene, camera, pitch, width, height, water_t, rgb, mask):
    """Paint `scene` into `rgb`/`mask` (float32 HxWx3 and bool HxW), in place."""
    key = _key(scene, camera, pitch, width, height)
    if _cache["key"] != key:
        _cache["rgb"], _cache["mask"] = _paint(scene, camera, pitch, width, height)
        _cache["key"] = key
    layer, covered = _cache["rgb"], _cache["mask"]
    if covered.any():
        rgb[covered] = layer[covered]
        mask |= covered
    return rgb, mask


def _shadows(scene, camera, pitch, painter, width, height):
    """Soft ellipse on the water under each object, so its height reads."""
    for obj in scene.objects:
        positions, _ = obj.world_positions()
        base = positions.mean(axis=0)
        radius = float(np.max(positions[:, 0] - positions[:, 0].min())) or 0.5
        e_r, e_y, e_f = view_offsets(np.array([base], np.float32), camera, camera.yaw)
        if e_f[0] <= NEAR:
            continue
        x, y, t = project(e_r, e_y, e_f, camera.yaw, pitch, width, height)
        if not (0 <= x[0] <= width and 0 <= y[0] <= height):
            continue
        size = max(2.0, radius * width / (0.82 * t[0]))
        painter.ellipse((x[0] - size, y[0] - size * 0.34,
                         x[0] + size, y[0] + size * 0.34), fill=(26, 58, 63))


def _paint(scene, camera, pitch, width, height):
    colour = Image.new("RGB", (width, height))
    alpha = Image.new("L", (width, height), 0)
    painter = ImageDraw.Draw(colour)
    stamper = ImageDraw.Draw(alpha)
    light = scene.light
    sun = np.asarray(light.sun_direction, np.float32)
    lamp = np.asarray(light.position, np.float32)
    lamp_rgb = np.asarray(light.color, np.float32)
    pending = []
    for obj in scene.objects:
        positions, normals = obj.world_positions()
        mesh = obj.mesh
        faces = mesh.faces
        e_r, e_y, e_f = view_offsets(positions, camera, camera.yaw)
        x, y, t = project(e_r, e_y, e_f, camera.yaw, pitch, width, height)
        # All faces of this mesh are shaded in one vectorized pass.
        front = (e_f[faces] > NEAR).all(axis=1)
        fx, fy = x[faces], y[faces]
        signed = ((fx[:, 1] - fx[:, 0]) * (fy[:, 2] - fy[:, 0])
                  - (fx[:, 2] - fx[:, 0]) * (fy[:, 1] - fy[:, 0]))
        on_screen = ((fx.max(axis=1) >= 0) & (fx.min(axis=1) <= width)
                     & (fy.max(axis=1) >= 0) & (fy.min(axis=1) <= height))
        keep = front & on_screen & (np.abs(signed) > 0.05)
        if not keep.any():
            continue
        faces = faces[keep]
        fx, fy = fx[keep], fy[keep]
        centre = positions[faces].mean(axis=1)
        normal = normals[faces].mean(axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        uv = mesh.uvs[faces].mean(axis=1)
        albedo = obj.material.albedo(uv)
        to_light = lamp - centre
        to_light /= np.maximum(np.linalg.norm(to_light, axis=1, keepdims=True), 1e-4)
        diffuse = (np.maximum(normal @ sun, 0) * light.sun_intensity
                   + np.maximum((normal * to_light).sum(1), 0) * light.intensity)
        view = -centre
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-4)
        half = to_light + view
        half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-4)
        spec = np.maximum((normal * half).sum(1), 0) ** 24
        shade = np.clip(albedo * (light.ambient + diffuse[:, None] * lamp_rgb)
                        + spec[:, None] * 0.10 * light.intensity, 0, 1) * 255
        depth = t[faces].mean(axis=1)
        pending.append((depth, fx, fy, shade))
    if not pending:
        return (np.zeros((height, width, 3), np.float32),
                np.zeros((height, width), bool))
    depth = np.concatenate([entry[0] for entry in pending])
    order = np.argsort(-depth)
    fx = np.concatenate([entry[1] for entry in pending])
    fy = np.concatenate([entry[2] for entry in pending])
    shade = np.concatenate([entry[3] for entry in pending]).astype(np.uint8)
    for index in order:
        points = ((fx[index, 0], fy[index, 0]), (fx[index, 1], fy[index, 1]),
                  (fx[index, 2], fy[index, 2]))
        fill = (int(shade[index, 0]), int(shade[index, 1]), int(shade[index, 2]))
        painter.polygon(points, fill=fill)
        stamper.polygon(points, fill=255)
    layer = np.asarray(colour, np.float32) / 255.0
    covered = np.asarray(alpha) > 0
    return layer, covered
