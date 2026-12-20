"""Z-buffered software rasterizer for the handheld scene.

Projection matches `stellar.handheld.Ocean` and `stellar.coast.project`
identically so 3D meshes stay locked to the water and beach at every pitch
and height, and share the exact same ray-depth parameter `t` for terrain,
palm and seabed occlusion.

Uses a lightweight G-buffer (depth, world pos, normal, uv, object id) so the
triangle rasterization loop stays minimal and PBR/Blinn-Phong shading runs in
one vectorized pass per object over only the visible pixels.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

NEAR = 0.22
MAX_T = 1e6

_cache = {"key": None, "rgb": None, "mask": None, "shadow": None}


def basis(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c, 0.0, -s], np.float32), np.array([s, 0.0, c], np.float32)


def view_offsets(points, camera, yaw):
    eye = np.array([camera.x, camera.height, camera.z], np.float32)
    right, forward = basis(yaw)
    e = points - eye
    return e @ right, e[:, 1], e @ forward


def project(e_r, e_y, e_f, yaw, pitch, width, height):
    """Screen x/y and ray depth t, matching Ocean and coast.project exactly."""
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    depth = e_f * cos_p + e_y * sin_p
    cam_up = e_y * cos_p - e_f * sin_p
    safe_d = np.where(np.abs(depth) > 1e-6, depth, 1e-6)
    focal = height / 0.82
    x = width * 0.5 + (e_r / safe_d) * focal
    y = height * 0.26 - (cam_up / safe_d) * focal
    return x, y, depth


def _clip_triangle_near(pos, nrm, uv, cam):
    """Clip one triangle against cam_depth >= NEAR; returns list of (pos, nrm, uv, cam)."""
    d = cam[:, 2]
    count = int((d >= NEAR).sum())
    if count == 3:
        return [(pos, nrm, uv, cam)]
    if count == 0:
        return []
    out_p, out_n, out_u, out_c = [], [], [], []
    for i in range(3):
        j = (i + 1) % 3
        di, dj = float(d[i]), float(d[j])
        in_i, in_j = di >= NEAR, dj >= NEAR
        if in_i:
            out_p.append(pos[i])
            out_n.append(nrm[i])
            out_u.append(uv[i])
            out_c.append(cam[i])
        if in_i != in_j:
            t = (NEAR - di) / (dj - di)
            out_p.append(pos[i] + t * (pos[j] - pos[i]))
            out_n.append(nrm[i] + t * (nrm[j] - nrm[i]))
            out_u.append(uv[i] + t * (uv[j] - uv[i]))
            out_c.append(cam[i] + t * (cam[j] - cam[i]))
    if len(out_p) == 3:
        return [(np.asarray(out_p, np.float32), np.asarray(out_n, np.float32),
                 np.asarray(out_u, np.float32), np.asarray(out_c, np.float32))]
    if len(out_p) == 4:
        p = np.asarray(out_p, np.float32)
        n = np.asarray(out_n, np.float32)
        u = np.asarray(out_u, np.float32)
        c = np.asarray(out_c, np.float32)
        return [
            (p[[0, 1, 2]], n[[0, 1, 2]], u[[0, 1, 2]], c[[0, 1, 2]]),
            (p[[0, 2, 3]], n[[0, 2, 3]], u[[0, 2, 3]], c[[0, 2, 3]]),
        ]
    return []


def _clip_shadow_tri(cam):
    """Clip a 3x3 (e_r, cam_up, depth) shadow triangle against depth >= NEAR."""
    d = cam[:, 2]
    count = int((d >= NEAR).sum())
    if count == 3:
        return [cam]
    if count == 0:
        return []
    out = []
    for i in range(3):
        j = (i + 1) % 3
        di, dj = float(d[i]), float(d[j])
        if di >= NEAR:
            out.append(cam[i])
        if (di >= NEAR) != (dj >= NEAR):
            t = (NEAR - di) / (dj - di)
            out.append(cam[i] + t * (cam[j] - cam[i]))
    if len(out) == 3:
        return [np.asarray(out, np.float32)]
    if len(out) == 4:
        c = np.asarray(out, np.float32)
        return [c[[0, 1, 2]], c[[0, 2, 3]]]
    return []


def _key(scene, camera, pitch, width, height, highlight_selected, show_light, underwater):
    parts = [
        round(camera.x, 3), round(camera.height, 3), round(camera.z, 3),
        round(camera.yaw, 4), round(pitch, 4), width, height,
        scene.selected, bool(highlight_selected), bool(show_light), bool(underwater),
    ]
    for obj in scene.objects:
        t = obj.transform
        m = obj.material
        parts += [
            id(obj.mesh), obj.name, *t.position, *t.rotation, *t.scale,
            m.color, m.metallic, m.roughness, m.texture, m.texture_scale,
        ]
    light = scene.light
    parts += [
        *light.position, *light.color, light.intensity,
        *light.sun_direction, light.sun_intensity, light.ambient,
        bool(getattr(light, "shadows", True)),
    ]
    return tuple(parts)


def invalidate_cache():
    _cache["key"] = None


def render(scene, camera, pitch, width, height, scene_depth, rgb, mask,
           ground_fn=None, highlight_selected=False, show_light=False, underwater=False):
    """Paint `scene` into `rgb`/`mask` (float32 HxWx3 and bool HxW), in place."""
    if not scene.objects and not show_light:
        return rgb, mask
    key = _key(scene, camera, pitch, width, height, highlight_selected, show_light, underwater)
    if _cache["key"] != key:
        _cache["rgb"], _cache["mask"], _cache["shadow"] = _paint(
            scene, camera, pitch, width, height, scene_depth,
            ground_fn=ground_fn,
            highlight_selected=highlight_selected,
            show_light=show_light,
            underwater=underwater,
        )
        _cache["key"] = key
    layer, covered, shadow = _cache["rgb"], _cache["mask"], _cache["shadow"]
    if shadow is not None and shadow.any():
        rgb[shadow] *= 0.56
    if covered.any():
        rgb[covered] = layer[covered]
        mask |= covered
    return rgb, mask


def _paint_shadows(scene, camera, pitch, width, height, scene_depth, ground_fn):
    """Project object silhouettes along the sun using C-speed PIL polygon fill."""
    light = scene.light
    sun = np.asarray(light.sun_direction, np.float32)
    sun_len = float(np.linalg.norm(sun))
    if sun_len < 1e-6:
        return None
    sun = sun / sun_len
    if sun[1] <= 0.12:
        return None

    focal = height / 0.82
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    shadow = np.zeros((height, width), dtype=bool)
    any_drawn = False

    for obj in scene.objects:
        positions, _ = obj.world_positions()
        cx = float(positions[:, 0].mean())
        cz = float(positions[:, 2].mean())
        y_plane = max(0.0, float(ground_fn(cx, cz))) if ground_fn is not None else 0.0
        dy = np.maximum(0.0, positions[:, 1] - y_plane)
        if float(dy.max()) < 0.02:
            continue
        s = dy / sun[1]
        proj = np.empty_like(positions)
        proj[:, 0] = positions[:, 0] - sun[0] * s
        proj[:, 1] = y_plane + 0.02
        proj[:, 2] = positions[:, 2] - sun[2] * s

        e_r, e_y, e_f = view_offsets(proj, camera, camera.yaw)
        depth = e_f * cos_p + e_y * sin_p
        cam_up = e_y * cos_p - e_f * sin_p
        cam_pts = np.stack((e_r, cam_up, depth), axis=-1)

        faces = obj.mesh.faces
        d_tri = depth[faces]
        keep = ~(d_tri < NEAR).all(axis=1)
        if not keep.any():
            continue
        faces_k = faces[keep]
        all_in = (d_tri[keep] >= NEAR).all(axis=1)

        tris_in = cam_pts[faces_k[all_in]]
        clipped_list = [tris_in] if len(tris_in) else []
        for face in faces_k[~all_in]:
            for ct in _clip_shadow_tri(cam_pts[face]):
                clipped_list.append(ct[None, :, :])
        if not clipped_list:
            continue
        tris = np.concatenate(clipped_list, axis=0)
        inv_d = 1.0 / np.maximum(tris[:, :, 2], 1e-6)
        sx = width * 0.5 + tris[:, :, 0] * inv_d * focal
        sy = height * 0.26 - tris[:, :, 1] * inv_d * focal
        on_screen = ((sx.max(axis=1) >= 0) & (sx.min(axis=1) <= width)
                     & (sy.max(axis=1) >= 0) & (sy.min(axis=1) <= height))
        if not on_screen.any():
            continue

        sx = sx[on_screen]
        sy = sy[on_screen]
        mean_d = float(tris[on_screen, :, 2].min())
        mask_img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask_img)
        coords = np.stack((sx, sy), axis=-1).tolist()
        for tri in coords:
            draw.polygon([(tri[0][0], tri[0][1]), (tri[1][0], tri[1][1]), (tri[2][0], tri[2][1])], fill=255)
        obj_mask = np.asarray(mask_img) > 0
        # Prevent shadows from bleeding onto foreground hills/palms.
        obj_mask &= (mean_d <= scene_depth + 0.65)
        shadow |= obj_mask
        any_drawn = True

    return shadow if any_drawn else None


def _draw_light_marker(rgb, zbuf, covered, camera, pitch, width, height, light):
    """Draw a glowing orb at the point light's world position when lighting is edited."""
    pt = np.asarray([light.position], np.float32)
    e_r, e_y, e_f = view_offsets(pt, camera, camera.yaw)
    sx, sy, depth = project(e_r, e_y, e_f, camera.yaw, pitch, width, height)
    d = float(depth[0])
    if d < NEAR:
        return
    cx, cy = float(sx[0]), float(sy[0])
    radius = max(2.5, min(9.0, 0.28 * (height / 0.82) / d))
    x0 = max(0, int(math.floor(cx - radius - 1)))
    x1 = min(width, int(math.ceil(cx + radius + 1)))
    y0 = max(0, int(math.floor(cy - radius - 1)))
    y1 = min(height, int(math.ceil(cy + radius + 1)))
    if x0 >= x1 or y0 >= y1:
        return
    gx = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :] - cx
    gy = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None] - cy
    dist = np.hypot(gx, gy)
    hit = (dist <= radius) & (d < zbuf[y0:y1, x0:x1])
    if not hit.any():
        return
    core = np.clip(1.0 - dist[hit] / radius, 0.0, 1.0)
    col = np.asarray(light.color, np.float32)
    glow = np.clip(col * (0.55 + 0.45 * core[:, None]) + core[:, None] * 0.45, 0.0, 1.0)
    zbuf[y0:y1, x0:x1][hit] = d
    rgb[y0:y1, x0:x1][hit] = glow
    covered[y0:y1, x0:x1][hit] = True


def _paint(scene, camera, pitch, width, height, scene_depth,
           ground_fn=None, highlight_selected=False, show_light=False, underwater=False):
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    covered = np.zeros((height, width), dtype=bool)
    obj_id = np.full((height, width), -1, dtype=np.int16)
    pos_buf = np.zeros((height, width, 3), dtype=np.float32)
    nrm_buf = np.zeros((height, width, 3), dtype=np.float32)
    uv_buf = np.zeros((height, width, 2), dtype=np.float32)
    zbuf = (scene_depth.astype(np.float32, copy=True)
            if scene_depth is not None and scene_depth.shape == (height, width)
            else np.full((height, width), np.inf, dtype=np.float32))

    focal = height / 0.82
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    xs_all = np.arange(width, dtype=np.float32) + 0.5
    ys_all = np.arange(height, dtype=np.float32) + 0.5

    # Stage 1: Rasterize visible triangles into lightweight G-buffer.
    for idx, obj in enumerate(scene.objects):
        positions, normals = obj.world_positions()
        mesh = obj.mesh
        faces = mesh.faces
        if len(faces) == 0:
            continue

        e_r, e_y, e_f = view_offsets(positions, camera, camera.yaw)
        depth = e_f * cos_p + e_y * sin_p
        cam_up = e_y * cos_p - e_f * sin_p
        cam_pts = np.stack((e_r, cam_up, depth), axis=-1)

        d_tri = depth[faces]
        keep = ~(d_tri < NEAR).all(axis=1)
        if not keep.any():
            continue
        faces_k = faces[keep]
        all_in = (d_tri[keep] >= NEAR).all(axis=1)

        p_list, n_list, u_list, c_list = [], [], [], []
        if all_in.any():
            fi = faces_k[all_in]
            p_list.append(positions[fi])
            n_list.append(normals[fi])
            u_list.append(mesh.uvs[fi])
            c_list.append(cam_pts[fi])
        if (~all_in).any():
            for face in faces_k[~all_in]:
                for cp, cn, cu, cc in _clip_triangle_near(
                        positions[face], normals[face], mesh.uvs[face], cam_pts[face]):
                    p_list.append(cp[None])
                    n_list.append(cn[None])
                    u_list.append(cu[None])
                    c_list.append(cc[None])
        if not p_list:
            continue

        tri_p = np.concatenate(p_list, axis=0)
        tri_n = np.concatenate(n_list, axis=0)
        tri_u = np.concatenate(u_list, axis=0)
        tri_c = np.concatenate(c_list, axis=0)

        inv_d = 1.0 / np.maximum(tri_c[:, :, 2], 1e-6)
        sx = width * 0.5 + tri_c[:, :, 0] * inv_d * focal
        sy = height * 0.26 - tri_c[:, :, 1] * inv_d * focal

        area = ((sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0])
                - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0]))
        on_screen = ((sx.max(axis=1) >= 0) & (sx.min(axis=1) <= width)
                     & (sy.max(axis=1) >= 0) & (sy.min(axis=1) <= height))
        two_sided = obj.primitive == "obj"
        valid = on_screen & (np.abs(area) > 0.15 if two_sided else area > 0.15)
        if not valid.any():
            continue

        tri_p = tri_p[valid]
        tri_n = tri_n[valid]
        tri_u = tri_u[valid]
        inv_d = inv_d[valid]
        sx = sx[valid]
        sy = sy[valid]
        area = area[valid]

        for k in range(len(tri_p)):
            x0, x1, x2 = float(sx[k, 0]), float(sx[k, 1]), float(sx[k, 2])
            y0, y1, y2 = float(sy[k, 0]), float(sy[k, 1]), float(sy[k, 2])
            bx0 = max(0, int(math.floor(min(x0, x1, x2))))
            bx1 = min(width, int(math.ceil(max(x0, x1, x2))))
            by0 = max(0, int(math.floor(min(y0, y1, y2))))
            by1 = min(height, int(math.ceil(max(y0, y1, y2))))
            if bx0 >= bx1 or by0 >= by1:
                continue

            px = xs_all[bx0:bx1][None, :]
            py = ys_all[by0:by1][:, None]
            a_val = float(area[k])
            inv_a = 1.0 / a_val
            w0 = ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) * inv_a
            w1 = ((x0 - x2) * (py - y2) - (y0 - y2) * (px - x2)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue

            iz0, iz1, iz2 = float(inv_d[k, 0]), float(inv_d[k, 1]), float(inv_d[k, 2])
            iz = w0 * iz0 + w1 * iz1 + w2 * iz2
            pz = 1.0 / np.maximum(iz, 1e-6)
            sub_z = zbuf[by0:by1, bx0:bx1]
            vis = inside & (pz < sub_z)
            if not vis.any():
                continue

            z_v = pz[vis]
            b0 = (w0[vis] * iz0 * z_v)[:, None]
            b1 = (w1[vis] * iz1 * z_v)[:, None]
            b2 = 1.0 - b0 - b1

            sub_z[vis] = z_v
            pos_buf[by0:by1, bx0:bx1][vis] = b0 * tri_p[k, 0] + b1 * tri_p[k, 1] + b2 * tri_p[k, 2]
            nv = b0 * tri_n[k, 0] + b1 * tri_n[k, 1] + b2 * tri_n[k, 2]
            if two_sided and a_val < 0:
                nv = -nv
            nrm_buf[by0:by1, bx0:bx1][vis] = nv
            uv_buf[by0:by1, bx0:bx1][vis] = b0 * tri_u[k, 0] + b1 * tri_u[k, 1] + b2 * tri_u[k, 2]
            covered[by0:by1, bx0:bx1][vis] = True
            obj_id[by0:by1, bx0:bx1][vis] = idx

    # Stage 2: Deferred vectorized PBR-Blinn-Phong shading (once per visible object).
    if covered.any():
        light = scene.light
        eye = np.array([camera.x, camera.height, camera.z], np.float32)
        sun = np.asarray(light.sun_direction, np.float32)
        sun_norm = float(np.linalg.norm(sun))
        sun = sun / sun_norm if sun_norm > 1e-6 else np.array([0.38, 0.82, -0.42], np.float32)
        sun_rgb = np.array([1.0, 0.97, 0.90], np.float32)
        lamp = np.asarray(light.position, np.float32)
        lamp_rgb = np.asarray(light.color, np.float32)
        sky_env = np.array([0.62, 0.78, 0.88], np.float32)
        sea_env = np.array([0.12, 0.30, 0.36], np.float32)

        uw_depth = min(-camera.height / 40.0, 1.0) if underwater else 0.0
        uw_tint = np.array([1.0 - uw_depth * 0.8, 1.0 - uw_depth * 0.4,
                            1.0 - uw_depth * 0.2], np.float32)
        uw_fog_col = np.array([9.0 / 255.0, 57.0 / 255.0, 68.0 / 255.0], np.float32) * (1.0 - uw_depth * 0.8)

        for idx, obj in enumerate(scene.objects):
            omask = obj_id == idx
            if not omask.any():
                continue
            pos_v = pos_buf[omask]
            nrm_v = nrm_buf[omask]
            nrm_v /= np.maximum(np.linalg.norm(nrm_v, axis=1, keepdims=True), 1e-6)
            uv_v = uv_buf[omask]
            z_v = zbuf[omask]

            mat = obj.material
            metallic = float(np.clip(mat.metallic, 0.0, 1.0))
            roughness = float(np.clip(mat.roughness, 0.05, 1.0))
            shininess = 2.0 + ((1.0 - roughness) ** 3) * 126.0
            spec_scale = 0.20 + 1.15 * (1.0 - roughness)
            kd = 1.0 - 0.85 * metallic
            env_weight = metallic * (1.0 - 0.65 * roughness) * 0.65

            albedo = mat.albedo(uv_v)

            view_v = eye - pos_v
            view_v /= np.maximum(np.linalg.norm(view_v, axis=1, keepdims=True), 1e-5)

            to_lamp = lamp - pos_v
            dist2 = (to_lamp * to_lamp).sum(axis=1)
            dist = np.sqrt(np.maximum(dist2, 1e-6))
            l_lamp = to_lamp / dist[:, None]
            atten = (1.0 / (1.0 + 0.012 * dist2))[:, None]

            ndotl_sun = np.maximum(nrm_v @ sun, 0.0)[:, None]
            ndotl_lamp = np.maximum((nrm_v * l_lamp).sum(axis=1), 0.0)[:, None]

            h_sun = sun + view_v
            h_sun /= np.maximum(np.linalg.norm(h_sun, axis=1, keepdims=True), 1e-5)
            spec_sun = (np.maximum((nrm_v * h_sun).sum(axis=1), 0.0) ** shininess)[:, None]

            h_lamp = l_lamp + view_v
            h_lamp /= np.maximum(np.linalg.norm(h_lamp, axis=1, keepdims=True), 1e-5)
            spec_lamp = (np.maximum((nrm_v * h_lamp).sum(axis=1), 0.0) ** shininess)[:, None]

            f0 = 0.04 * (1.0 - metallic) + albedo * metallic
            hemi = 0.78 + 0.22 * nrm_v[:, 1:2]
            diffuse = albedo * kd * (
                light.ambient * hemi
                + ndotl_sun * light.sun_intensity * sun_rgb
                + ndotl_lamp * light.intensity * atten * lamp_rgb
            )
            specular = f0 * spec_scale * (
                spec_sun * light.sun_intensity * sun_rgb
                + spec_lamp * light.intensity * atten * lamp_rgb
            )
            if env_weight > 1e-4:
                ndotv = (nrm_v * view_v).sum(axis=1, keepdims=True)
                refl_y = np.clip((2.0 * ndotv * nrm_v[:, 1:2] - view_v[:, 1:2]) * 0.5 + 0.5, 0.0, 1.0)
                env_col = sea_env * (1.0 - refl_y) + sky_env * refl_y
                color = diffuse + specular + f0 * env_weight * env_col
            else:
                color = diffuse + specular

            if underwater:
                fog = np.clip((z_v - 2.0) / 26.0, 0.0, 1.0)[:, None]
                color = color * uw_tint * (1.0 - fog) + uw_fog_col * fog
            else:
                submerged = pos_v[:, 1] < 0.0
                if submerged.any():
                    water_tint = np.array([0.10, 0.36, 0.42], np.float32)
                    color[submerged] = color[submerged] * 0.55 + water_tint * 0.45

            rgb[omask] = np.clip(color, 0.0, 1.0)

    # Selection silhouette highlight
    if highlight_selected and scene.objects and 0 <= scene.selected < len(scene.objects):
        sel = obj_id == scene.selected
        if sel.any():
            edge = np.zeros_like(sel)
            edge[1:, :] |= sel[1:, :] & ~sel[:-1, :]
            edge[:-1, :] |= sel[:-1, :] & ~sel[1:, :]
            edge[:, 1:] |= sel[:, 1:] & ~sel[:, :-1]
            edge[:, :-1] |= sel[:, :-1] & ~sel[:, 1:]
            rgb[edge] = rgb[edge] * 0.25 + np.array([1.0, 0.85, 0.22], np.float32) * 0.75

    # Point light indicator when lighting page is open
    if show_light:
        _draw_light_marker(rgb, zbuf, covered, camera, pitch, width, height, scene.light)

    # Projected planar shadows (above water only)
    shadow = None
    if not underwater and getattr(scene.light, "shadows", True) and scene.objects:
        shadow = _paint_shadows(scene, camera, pitch, width, height, zbuf, ground_fn)
        if shadow is not None:
            shadow &= ~covered

    return rgb, covered, shadow
