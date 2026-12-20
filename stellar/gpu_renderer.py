"""Host GPU Vulkan/wgpu 1024x768 PBR + Shadow Map + Spectral Ocean renderer.

Powers Route B (local GPU rendering streamed over WebRTC to TrimUI Brick Pro
and/or web browsers) with hardware Z-buffer, 1024x1024 PCF soft shadow map,
animated directional spectral ocean, underwater caustics, PBR materials,
NURBS surfaces, architectural camp structures, and How to Fish 3D gameplay.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image
import wgpu

from .character import build_character_parts
from .config import SHADERS
from .handheld import bottom_height, palms
from .scene import Material, Mesh, Transform, sphere

SHADOW_SIZE = 1024
MAX_DRAWS = 768
OBJ_STRIDE = 256      # WebGPU minUniformBufferOffsetAlignment = 256 bytes
FRAME_BYTES = 304     # 2*mat4 (128) + 11*vec4 (176) = 304 bytes
TEX_IDS = {"plain": 0.0, "checker": 1.0, "stripes": 2.0, "grain": 3.0}


def camera_basis(camera, pitch=None):
    p = camera.pitch if pitch is None else pitch
    cy, sy = math.cos(camera.yaw), math.sin(camera.yaw)
    cp, sp = math.cos(p), math.sin(p)
    right = np.array([cy, 0.0, -sy], np.float32)
    up = np.array([-sy * sp, cp, -cy * sp], np.float32)
    fwd = np.array([sy * cp, sp, cy * cp], np.float32)
    return right, up, fwd


def view_proj_matrix(camera, width, height, pitch=None, near=0.15, far=260.0):
    right, up, fwd = camera_basis(camera, pitch)
    eye = np.array([camera.x, camera.height, camera.z], np.float32)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = -float(np.dot(fwd, eye))

    aspect = width / float(height)
    fy = 2.0 / 0.82
    fx = fy / aspect
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = fx
    P[1, 1] = fy
    P[1, 2] = 0.48          # horizon at 26% from top, matching handheld.py
    P[2, 2] = far / (far - near)
    P[2, 3] = -(far * near) / (far - near)
    P[3, 2] = 1.0
    return (P @ V).astype(np.float32)


def light_vp_matrix(sun_dir, center, extent=32.0, near=1.0, far=120.0):
    sun = np.asarray(sun_dir, np.float32)
    n = float(np.linalg.norm(sun))
    sun = sun / n if n > 1e-6 else np.array([0.38, 0.82, -0.42], np.float32)
    fwd = -sun
    ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(sun[1]) < 0.96 else np.array([1.0, 0.0, 0.0], np.float32)
    right = np.cross(ref, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(fwd, right)
    eye = np.asarray(center, np.float32) + sun * 50.0

    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = -float(np.dot(fwd, eye))

    O = np.zeros((4, 4), dtype=np.float32)
    O[0, 0] = 1.0 / extent
    O[1, 1] = 1.0 / extent
    O[2, 2] = 1.0 / (far - near)
    O[2, 3] = -near / (far - near)
    O[3, 3] = 1.0
    return (O @ V).astype(np.float32)


def build_terrain_mesh(cx, cz, span=76.0, cells=104):
    """Build world-anchored beach + seabed Mesh following bottom_height(x, z)."""
    xs = np.linspace(cx - span, cx + span, cells + 1, dtype=np.float32)
    zs = np.linspace(cz - span, cz + span, cells + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = bottom_height(gx, gz).astype(np.float32)

    # Smooth normals via finite differences
    eps = (2.0 * span) / cells
    hx = (bottom_height(gx + eps * 0.5, gz) - bottom_height(gx - eps * 0.5, gz)) / eps
    hz = (bottom_height(gx, gz + eps * 0.5) - bottom_height(gx, gz - eps * 0.5)) / eps
    nrm = np.stack((-hx, np.ones_like(hx), -hz), axis=-1).astype(np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)

    pos = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float32)
    nrm = nrm.reshape(-1, 3)
    uvs = np.stack(((gx - cx) / span, (gz - cz) / span), axis=-1).reshape(-1, 2).astype(np.float32)

    stride = cells + 1
    i = np.arange(cells, dtype=np.int32)
    j = np.arange(cells, dtype=np.int32)
    ii, jj = np.meshgrid(i, j, indexing="xy")
    a = (jj * stride + ii).ravel()
    b = a + 1
    c = a + stride
    d = c + 1
    # Ensure upward CCW winding
    faces = np.empty((len(a) * 2, 3), dtype=np.int32)
    faces[0::2] = np.stack((a, c, b), axis=-1)
    faces[1::2] = np.stack((b, c, d), axis=-1)
    return Mesh(pos, nrm, uvs, faces)


def build_water_mesh(cx, cz, span=88.0, cells=96):
    """Build flat grid at y=0 with seabed elevation baked in uv.x for wave damping & foam."""
    xs = np.linspace(cx - span, cx + span, cells + 1, dtype=np.float32)
    zs = np.linspace(cz - span, cz + span, cells + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    bed = bottom_height(gx, gz).astype(np.float32)

    pos = np.stack((gx, np.zeros_like(gx), gz), axis=-1).reshape(-1, 3).astype(np.float32)
    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (len(pos), 1))
    uvs = np.stack((bed, np.zeros_like(bed)), axis=-1).reshape(-1, 2).astype(np.float32)

    stride = cells + 1
    i = np.arange(cells, dtype=np.int32)
    j = np.arange(cells, dtype=np.int32)
    ii, jj = np.meshgrid(i, j, indexing="xy")
    a = (jj * stride + ii).ravel()
    b = a + 1
    c = a + stride
    d = c + 1
    faces = np.empty((len(a) * 2, 3), dtype=np.int32)
    faces[0::2] = np.stack((a, c, b), axis=-1)
    faces[1::2] = np.stack((b, c, d), axis=-1)
    return Mesh(pos, nrm, uvs, faces)


class GpuWorldRenderer:
    """Offscreen 1024x768 Vulkan/wgpu PBR + Shadow Map + Ocean renderer."""

    def __init__(self, width=1024, height=768):
        self.width = width
        self.height = height
        self.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if self.adapter is None:
            raise RuntimeError("No Vulkan/WebGPU adapter available on host")
        self.device = self.adapter.request_device_sync()
        self.queue = self.device.queue

        shader_code = (SHADERS / "world3d.wgsl").read_text(encoding="utf-8")
        self.module = self.device.create_shader_module(code=shader_code)

        # Render targets: RGBA8 color + Depth24Plus + 1024x1024 Depth32Float shadow map
        self.color_tex = self.device.create_texture(
            size=(width, height, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        self.color_view = self.color_tex.create_view()
        self.depth_tex = self.device.create_texture(
            size=(width, height, 1), format="depth24plus",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self.depth_view = self.depth_tex.create_view()
        self.shadow_tex = self.device.create_texture(
            size=(SHADOW_SIZE, SHADOW_SIZE, 1), format="depth32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.shadow_view = self.shadow_tex.create_view()
        self.shadow_sampler = self.device.create_sampler(
            compare="less", mag_filter="linear", min_filter="linear",
        )

        # Uniform buffers
        self.frame_buf = self.device.create_buffer(
            size=FRAME_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.obj_buf = self.device.create_buffer(
            size=MAX_DRAWS * OBJ_STRIDE,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self._obj_staging = np.zeros((MAX_DRAWS, OBJ_STRIDE // 4), dtype=np.float32)

        # Explicit bind group layouts (group 0 = frame + shadow map, group 1 = dynamic object uniform)
        self.bgl0 = self.device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "depth"}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": "comparison"}},
        ])
        self.bgl1 = self.device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform", "has_dynamic_offset": True, "min_binding_size": 112}},
        ])
        self.bgl0_shadow = self.device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": "uniform"}},
        ])
        self.bg0_shadow = self.device.create_bind_group(layout=self.bgl0_shadow, entries=[
            {"binding": 0, "resource": {"buffer": self.frame_buf}},
        ])
        self.bg0 = self.device.create_bind_group(layout=self.bgl0, entries=[
            {"binding": 0, "resource": {"buffer": self.frame_buf}},
            {"binding": 1, "resource": self.shadow_view},
            {"binding": 2, "resource": self.shadow_sampler},
        ])
        self.bg1 = self.device.create_bind_group(layout=self.bgl1, entries=[
            {"binding": 0, "resource": {"buffer": self.obj_buf, "offset": 0, "size": 112}},
        ])

        layout_shadow = self.device.create_pipeline_layout(bind_group_layouts=[self.bgl0_shadow, self.bgl1])
        layout_full = self.device.create_pipeline_layout(bind_group_layouts=[self.bgl0, self.bgl1])
        layout_sky = self.device.create_pipeline_layout(bind_group_layouts=[self.bgl0])

        vbuf_layout = [{
            "array_stride": 32,
            "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "float32x3", "offset": 12, "shader_location": 1},
                {"format": "float32x2", "offset": 24, "shader_location": 2},
            ],
        }]

        # 1. Shadow pipeline
        self.shadow_pipe = self.device.create_render_pipeline(
            layout=layout_shadow,
            vertex={"module": self.module, "entry_point": "shadow_vs", "buffers": vbuf_layout},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less",
                           "depth_bias": 2, "depth_bias_slope_scale": 1.5},
        )
        # 2. Sky pipeline
        self.sky_pipe = self.device.create_render_pipeline(
            layout=layout_sky,
            vertex={"module": self.module, "entry_point": "sky_vs"},
            fragment={"module": self.module, "entry_point": "sky_fs",
                      "targets": [{"format": "rgba8unorm"}]},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "always"},
        )
        # 3. 3D PBR Mesh pipeline
        self.mesh_pipe = self.device.create_render_pipeline(
            layout=layout_full,
            vertex={"module": self.module, "entry_point": "mesh_vs", "buffers": vbuf_layout},
            fragment={"module": self.module, "entry_point": "mesh_fs",
                      "targets": [{"format": "rgba8unorm"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
        )
        # 4. Translucent Spectral Water pipeline
        self.water_pipe = self.device.create_render_pipeline(
            layout=layout_full,
            vertex={"module": self.module, "entry_point": "water_vs", "buffers": vbuf_layout},
            fragment={"module": self.module, "entry_point": "water_fs",
                      "targets": [{"format": "rgba8unorm", "blend": {
                          "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
                          "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
                      }}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less"},
        )

        # GPU mesh buffer cache (keyed by mesh object id + version)
        self._mesh_cache = {}
        self._terrain_anchor = None
        self._terrain_gpu = None
        self._water_gpu = None
        self._lamp_mesh = sphere(0.26, rings=6, segments=10)
        self._avatar_body = sphere(0.32, rings=6, segments=10)

    def _upload_mesh(self, mesh: Mesh, cache_key=None):
        key = id(mesh) if cache_key is None else cache_key
        cached = self._mesh_cache.get(key)
        if cached is not None and cached[3] is mesh:
            return cached[:3]
        interleaved = np.concatenate((mesh.positions, mesh.normals, mesh.uvs), axis=1).astype(np.float32)
        vbuf = self.device.create_buffer_with_data(
            data=np.ascontiguousarray(interleaved), usage=wgpu.BufferUsage.VERTEX
        )
        idx = np.ascontiguousarray(mesh.faces.ravel(), dtype=np.uint32)
        ibuf = self.device.create_buffer_with_data(data=idx, usage=wgpu.BufferUsage.INDEX)
        entry = (vbuf, ibuf, int(idx.size), mesh)
        if len(self._mesh_cache) > 128:
            self._mesh_cache.clear()
        self._mesh_cache[key] = entry
        return entry[:3]

    def _ensure_terrain(self, camera):
        ax = round(camera.x / 6.0) * 6.0
        az = round(camera.z / 6.0) * 6.0
        if self._terrain_anchor == (ax, az):
            return
        self._terrain_anchor = (ax, az)
        t_mesh = build_terrain_mesh(ax, az)
        w_mesh = build_water_mesh(ax, az)
        self._terrain_gpu = self._upload_mesh(t_mesh, cache_key="__terrain__")
        self._water_gpu = self._upload_mesh(w_mesh, cache_key="__water__")

    def render_rgba(self, camera, scene, seconds, game=None, third_person=False,
                    highlight_selected=False, show_light=False, cam_state=None):
        """Render full 1024x768 GPU frame and return raw RGBA bytes."""
        # Smooth spring-damped boom camera when cam_state is supplied
        if cam_state is not None:
            eye_cam = cam_state.eye_camera(camera)
            show_char = cam_state.boom_blend >= 0.14
            show_vm = cam_state.boom_blend < 0.35
        else:
            eye_cam = camera
            show_char = third_person
            show_vm = not third_person
            if third_person:
                from .handheld import Camera
                boom_yaw = camera.yaw - camera.look_offset
                sy, cy = math.sin(boom_yaw), math.cos(boom_yaw)
                eye_cam = Camera(
                    camera.x - 3.2 * sy, camera.z - 3.2 * cy,
                    camera.yaw, max(-1.2, camera.pitch - 0.10),
                    camera.height + 1.35, max_height=max(camera.max_height, camera.height + 1.35),
                )
                eye_cam.constrain()

        self._ensure_terrain(eye_cam)

        light = scene.light
        sun = np.asarray(light.sun_direction, np.float32)
        sn = float(np.linalg.norm(sun))
        sun = sun / sn if sn > 1e-6 else np.array([0.38, 0.82, -0.42], np.float32)

        vp = view_proj_matrix(eye_cam, self.width, self.height)
        shadow_center = np.array([eye_cam.x + math.sin(eye_cam.yaw) * 6.0, 0.0,
                                  eye_cam.z + math.cos(eye_cam.yaw) * 6.0], np.float32)
        lvp = light_vp_matrix(sun, shadow_center)
        right, up, fwd = camera_basis(eye_cam)

        # Pack up to 4 live water ripple rings
        rip_vecs = [np.zeros(4, np.float32) for _ in range(4)]
        if game is not None and game.ripples:
            for i, r in enumerate(game.ripples[-4:]):
                rip_vecs[i] = np.array([r.x, r.z, seconds - r.born, r.strength], np.float32)

        frame_data = np.concatenate([
            vp.T.ravel(),
            lvp.T.ravel(),
            np.array([eye_cam.x, eye_cam.height, eye_cam.z, seconds], np.float32),
            np.array([sun[0], sun[1], sun[2], light.sun_intensity], np.float32),
            np.array([light.position[0], light.position[1], light.position[2], light.intensity], np.float32),
            np.array([light.color[0], light.color[1], light.color[2], light.ambient], np.float32),
            np.array([right[0], right[1], right[2], self.width / float(self.height)], np.float32),
            np.array([up[0], up[1], up[2], 1.0 if getattr(light, "shadows", True) else 0.0], np.float32),
            np.array([fwd[0], fwd[1], fwd[2], 1.0 if eye_cam.height < 0 else 0.0], np.float32),
            *rip_vecs,
        ]).astype(np.float32)
        self.queue.write_buffer(self.frame_buf, 0, frame_data.tobytes())

        # Collect draw calls: (slot_idx, vbuf, ibuf, idx_count, cast_shadow)
        draws = []
        slot = 0

        def push_draw(vbuf, ibuf, count, model_mat, color, metallic=0.0, roughness=0.55,
                      texture="plain", tex_scale=4.0, emissive=0.0, selected=False,
                      is_terrain=False, two_sided=False, cast_shadow=True):
            nonlocal slot
            if slot >= MAX_DRAWS:
                return None
            row = self._obj_staging[slot]
            row[:16] = model_mat.T.ravel()
            row[16:20] = (color[0], color[1], color[2], emissive)
            row[20:24] = (metallic, roughness, TEX_IDS.get(texture, 0.0), tex_scale)
            row[24:28] = (1.0 if selected else 0.0, 1.0 if is_terrain else 0.0,
                          1.0 if two_sided else 0.0, 0.0)
            s = slot
            slot += 1
            draws.append((s, vbuf, ibuf, count, cast_shadow))
            return s

        ident = np.eye(4, dtype=np.float32)

        # Slot 0: Terrain
        tv, ti, tc = self._terrain_gpu
        push_draw(tv, ti, tc, ident, (0.78, 0.72, 0.54), roughness=0.82, is_terrain=True, cast_shadow=False)

        # User Scene Objects (primitives, NURBS, imported OBJs)
        for i, obj in enumerate(scene.objects):
            vb, ib, cnt = self._upload_mesh(obj.mesh)
            m = obj.transform.matrix()
            mat = obj.material
            push_draw(
                vb, ib, cnt, m, mat.color,
                metallic=mat.metallic, roughness=mat.roughness,
                texture=mat.texture, tex_scale=mat.texture_scale,
                selected=(highlight_selected and i == scene.selected),
                two_sided=(obj.primitive == "obj"),
                cast_shadow=True,
            )

        # Articulated 15-part 3D fisherman/diver character (walk, auto-swim, dive, fishing poses!)
        if show_char and cam_state is not None:
            f_state = game.fishing.state if game is not None else "idle"
            f_tens = game.fishing.tension if game is not None else 0.0
            for part in build_character_parts(camera, cam_state, seconds, f_state, f_tens):
                vb, ib, cnt = self._upload_mesh(part.mesh)
                mat = part.material
                push_draw(
                    vb, ib, cnt, part.transform.matrix(), mat.color,
                    metallic=mat.metallic, roughness=mat.roughness,
                    texture=mat.texture, tex_scale=mat.texture_scale,
                    emissive=part.emissive, cast_shadow=part.cast_shadow,
                )

        # How to Fish world parts (cabin, pier, camp, forest, rocks, corals, palms, fish, rod, weapon)
        if game is not None:
            is_swim = cam_state is not None and cam_state.swim_blend > 0.4
            parts = game.world_parts(eye_cam, seconds, palms, include_viewmodel=show_vm,
                                     player_cam=camera, swimming=is_swim)
            for part in parts:
                vb, ib, cnt = self._upload_mesh(part.mesh)
                mat = part.material
                push_draw(
                    vb, ib, cnt, part.transform.matrix(), mat.color,
                    metallic=mat.metallic, roughness=mat.roughness,
                    texture=mat.texture, tex_scale=mat.texture_scale,
                    emissive=part.emissive, cast_shadow=part.cast_shadow,
                )

        # Glowing point-light orb marker when lighting menu is open
        if show_light:
            vb, ib, cnt = self._upload_mesh(self._lamp_mesh)
            push_draw(vb, ib, cnt, Transform(light.position).matrix(), light.color,
                      emissive=0.95, cast_shadow=False)

        # Reserve slot for Water surface (rendered last in alpha-blended pass)
        wv, wi, wc = self._water_gpu
        water_slot = slot
        if water_slot < MAX_DRAWS:
            row = self._obj_staging[water_slot]
            row[:16] = ident.ravel()
            row[16:28] = 0.0
            slot += 1

        # Upload all object uniforms in ONE single GPU write!
        self.queue.write_buffer(self.obj_buf, 0, self._obj_staging[:slot].tobytes())

        enc = self.device.create_command_encoder()

        # Pass 1: 1024x1024 Real-Time Shadow Map
        if getattr(light, "shadows", True):
            spass = enc.begin_render_pass(
                color_attachments=[],
                depth_stencil_attachment={
                    "view": self.shadow_view,
                    "depth_load_op": "clear",
                    "depth_store_op": "store",
                    "depth_clear_value": 1.0,
                },
            )
            spass.set_pipeline(self.shadow_pipe)
            spass.set_bind_group(0, self.bg0_shadow)
            for s, vb, ib, cnt, cast_shadow in draws:
                if not cast_shadow:
                    continue
                spass.set_bind_group(1, self.bg1, [s * OBJ_STRIDE])
                spass.set_vertex_buffer(0, vb)
                spass.set_index_buffer(ib, "uint32")
                spass.draw_indexed(cnt)
            spass.end()

        # Pass 2: Main 1024x768 Color + Hardware Depth Pass (Sky -> Terrain & Meshes -> Spectral Ocean)
        mpass = enc.begin_render_pass(
            color_attachments=[{
                "view": self.color_view,
                "load_op": "clear",
                "store_op": "store",
                "clear_value": (0.1, 0.25, 0.35, 1.0),
                "resolve_target": None,
            }],
            depth_stencil_attachment={
                "view": self.depth_view,
                "depth_load_op": "clear",
                "depth_store_op": "discard",
                "depth_clear_value": 1.0,
            },
        )
        # 2a. Sky Dome
        mpass.set_pipeline(self.sky_pipe)
        mpass.set_bind_group(0, self.bg0)
        mpass.draw(3)

        # 2b. Opaque PBR 3D Meshes & Terrain
        mpass.set_pipeline(self.mesh_pipe)
        mpass.set_bind_group(0, self.bg0)
        for s, vb, ib, cnt, _ in draws:
            mpass.set_bind_group(1, self.bg1, [s * OBJ_STRIDE])
            mpass.set_vertex_buffer(0, vb)
            mpass.set_index_buffer(ib, "uint32")
            mpass.draw_indexed(cnt)

        # 2c. Translucent Spectral Ocean Surface
        if water_slot < MAX_DRAWS:
            mpass.set_pipeline(self.water_pipe)
            mpass.set_bind_group(0, self.bg0)
            mpass.set_bind_group(1, self.bg1, [water_slot * OBJ_STRIDE])
            mpass.set_vertex_buffer(0, wv)
            mpass.set_index_buffer(wi, "uint32")
            mpass.draw_indexed(wc)

        mpass.end()
        self.queue.submit([enc.finish()])

        raw = self.queue.read_texture(
            {"texture": self.color_tex},
            {"bytes_per_row": self.width * 4},
            (self.width, self.height, 1),
        )
        return bytes(raw)

    def render_image(self, camera, scene, seconds, game=None, third_person=False,
                     highlight_selected=False, show_light=False, cam_state=None):
        raw = self.render_rgba(camera, scene, seconds, game=game, third_person=third_person,
                               highlight_selected=highlight_selected, show_light=show_light,
                               cam_state=cam_state)
        return Image.frombytes("RGBA", (self.width, self.height), raw).convert("RGB")
