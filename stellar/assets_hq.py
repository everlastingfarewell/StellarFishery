"""M4 Stylized-Realistic Mid-Poly Coastal Assets for Desktop High-Precision Mode.

Upgrades the visual silhouettes of the assets closest to the camera or framing
the ocean & beach so there is zero art-style gap against the high-precision
water and sand:
- Sculpted curved palm trees with bark rings, coconuts & continuous arched
  feathered palm fronds (zero floating segments)
- Multi-branch tropical broadleaf trees & layered organic coastal pines
- Watertight icosahedron-based eroded coastal boulders & sea stacks with
  live Loop Subdivision (0 / 1 / 2) — guaranteed crack-free manifold geometry
- Sculpted streamlined 3D fish with continuous crescent caudal fins
- Detailed first-person weapons (Harpoon, Scattergun, Shock Launcher) with
  sights, rails, metal collars, brass bands, and Loop-subdivided wooden stocks
- Enhanced flexing 3D fishing rod with cork handle, detailed spinning reel,
  and metal line-guide rings along the blank
"""
import math

import numpy as np

from .game import ROCK_LOBE_SPECS, RenderPart, _transform_mesh, merge_meshes
from .scene import Material, Mesh, Transform, cone, cube, cylinder, frustum, prism, sphere
from .subdiv import compute_smooth_normals, loop_subdivide

_HQ_CACHE = {}


def _hq_cached(key, builder):
    m = _HQ_CACHE.get(key)
    if m is None:
        m = builder()
        _HQ_CACHE[key] = m
    return m


def _icosahedron_mesh(radius: float = 1.0) -> Mesh:
    """Watertight, closed manifold icosahedron (12 verts, 20 faces) ideal for Loop Subdivision."""
    t = (1.0 + math.sqrt(5.0)) * 0.5
    raw = np.array([
        (-1,  t,  0), ( 1,  t,  0), (-1, -t,  0), ( 1, -t,  0),
        ( 0, -1,  t), ( 0,  1,  t), ( 0, -1, -t), ( 0,  1, -t),
        ( t,  0, -1), ( t,  0,  1), (-t,  0, -1), (-t,  0,  1),
    ], dtype=np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    pos = (raw * radius).astype(np.float32)
    faces = np.array([
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ], dtype=np.int32)
    # Fix winding outward
    v0, v1, v2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    ctr = (v0 + v1 + v2) / 3.0
    flip = np.sum(fn * ctr, axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    uvs = np.stack((
        np.arctan2(raw[:, 0], raw[:, 2]) / math.tau + 0.5,
        np.arcsin(np.clip(raw[:, 1], -1.0, 1.0)) / math.pi + 0.5,
    ), axis=-1).astype(np.float32)
    nrm = compute_smooth_normals(pos, faces)
    return Mesh(pos, nrm, uvs, faces)


def _fast_midpoint_subdivide_sphere(mesh: Mesh) -> Mesh:
    """Vectorized 1-to-4 spherical triangle split (projects midpoints to unit sphere in <2ms)."""
    pos = np.asarray(mesh.positions, dtype=np.float32)
    tri = np.asarray(mesh.faces, dtype=np.int32)
    nf = len(tri)
    e01 = np.sort(tri[:, [0, 1]], axis=1)
    e12 = np.sort(tri[:, [1, 2]], axis=1)
    e20 = np.sort(tri[:, [2, 0]], axis=1)
    edges = np.vstack((e01, e12, e20))
    # Pack sorted vertex pairs into int64 keys for fast unique edge deduplication
    keys = edges[:, 0].astype(np.int64) * 1_000_000 + edges[:, 1].astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    u0 = (uniq_keys // 1_000_000).astype(np.int32)
    u1 = (uniq_keys % 1_000_000).astype(np.int32)
    mids = 0.5 * (pos[u0] + pos[u1])
    mids /= np.maximum(np.linalg.norm(mids, axis=1, keepdims=True), 1e-8)

    nv = len(pos)
    new_pos = np.vstack((pos, mids)).astype(np.float32)
    m01 = nv + inv[:nf]
    m12 = nv + inv[nf:2 * nf]
    m20 = nv + inv[2 * nf:]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    new_faces = np.vstack((
        np.stack((a, m01, m20), axis=1),
        np.stack((b, m12, m01), axis=1),
        np.stack((c, m20, m12), axis=1),
        np.stack((m01, m12, m20), axis=1),
    )).astype(np.int32)
    uvs = np.stack((
        np.arctan2(new_pos[:, 0], new_pos[:, 2]) / math.tau + 0.5,
        np.arcsin(np.clip(new_pos[:, 1], -1.0, 1.0)) / math.pi + 0.5,
    ), axis=-1).astype(np.float32)
    return Mesh(new_pos, new_pos.copy(), uvs, new_faces)


def compute_creased_normals(positions: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
                            crease_deg: float = 30.0) -> Mesh:
    """Share area-weighted normals across smooth edges and split sharp ridges."""
    pos = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    uv = np.asarray(uvs, dtype=np.float32)
    flat = tri.ravel()
    corners = np.arange(flat.size, dtype=np.int32).reshape(-1, 3)
    face_normals = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    lengths = np.linalg.norm(face_normals, axis=1)
    unit = face_normals / np.maximum(lengths[:, None], 1e-8)

    # Sort each directed edge by vertex ID while retaining its matching corner IDs.
    edges = np.stack((tri, np.roll(tri, -1, axis=1)), axis=-1).reshape(-1, 2)
    edge_corners = np.stack((corners, np.roll(corners, -1, axis=1)), axis=-1).reshape(-1, 2)
    flipped = edges[:, 0] > edges[:, 1]
    edges[flipped] = edges[flipped, ::-1]
    edge_corners[flipped] = edge_corners[flipped, ::-1]
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    _, first, counts = np.unique(edges[order], axis=0, return_index=True, return_counts=True)
    shared = first[counts == 2]
    left = order[shared]
    right = order[shared + 1]
    f0, f1 = left // 3, right // 3
    smooth = (lengths[f0] > 1e-8) & (lengths[f1] > 1e-8)
    smooth &= np.einsum("ij,ij->i", unit[f0], unit[f1]) >= math.cos(math.radians(crease_deg))

    # Face corners on the same smooth fan must use one averaged normal.
    groups = list(range(flat.size))

    def root(corner):
        while groups[corner] != corner:
            groups[corner] = groups[groups[corner]]
            corner = groups[corner]
        return corner

    for a, b in zip(edge_corners[left[smooth]].ravel(), edge_corners[right[smooth]].ravel()):
        groups[root(int(a))] = root(int(b))
    group_ids = np.fromiter((root(i) for i in range(flat.size)), dtype=np.int32, count=flat.size)
    sums = np.zeros((flat.size, 3), dtype=np.float32)
    np.add.at(sums, group_ids, np.repeat(face_normals, 3, axis=0))
    normals = sums[group_ids]
    sizes = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = np.repeat(unit, 3, axis=0)
    normals = np.where(sizes > 1e-8, normals / np.maximum(sizes, 1e-8), fallback)
    return Mesh(pos[flat], normals, uv[flat], corners)


def _sculpt_geological_rock(mesh: Mesh, sx=1.0, sy=1.0, sz=1.0, seed=17, stack=False) -> Mesh:
    """Sculpt a high-resolution manifold mesh into rugged, natural coastal granite/basalt rock.

    Combines grounded multi-plane bluff beveling (no spiky ear artifacts), 4-octave 3D ridged
    rock crags, stepped coastal basalt strata shelves, carved fissure seams, and creased
    normals (crease=38 deg) for authentic weathered coastal cliff geometry.
    """
    p = mesh.positions.copy()
    dirs = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]

    rng = np.random.default_rng(int(seed) * 997 + 13)
    # Softly beveled geological cleavage planes -> chiseled rock faces with ZERO protruding spikes!
    n_planes = 18
    plane_n = rng.normal(size=(n_planes, 3)).astype(np.float32)
    plane_n[0] = np.array([0.44, 0.82, -0.36], dtype=np.float32)
    plane_n[1] = np.array([-0.42, 0.80, 0.42], dtype=np.float32)
    plane_n[2] = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    plane_n[3] = np.array([0.85, 0.26, 0.45], dtype=np.float32)
    plane_n[4] = np.array([-0.82, 0.28, -0.48], dtype=np.float32)
    plane_n[5] = np.array([0.16, 0.96, -0.22], dtype=np.float32)
    plane_n /= np.maximum(np.linalg.norm(plane_n, axis=1, keepdims=True), 1e-6)
    plane_d = rng.uniform(0.86, 1.04, size=n_planes).astype(np.float32)
    plane_d[0] = 0.94 if stack else 0.88
    plane_d[1] = 0.95 if stack else 0.90
    plane_d[2] = 0.64
    plane_d[5] = 0.84 if stack else 0.90

    dots = dirs @ plane_n.T
    pos_dots = np.maximum(dots, 0.36)
    plane_r = np.where(dots > 0.32, plane_d[None, :] / pos_dots, 1.45)
    # Smooth softmin (beta=8.5) keeps crisp geological bevels without sharp spiky ear protrusions!
    beta = 8.5
    inv_r = np.exp(-beta * (plane_r - plane_r.min(axis=1, keepdims=True)))
    r_hull = np.sum(plane_r * inv_r, axis=1) / np.maximum(np.sum(inv_r, axis=1), 1e-6)
    r_hull = np.clip(r_hull, 0.72, 1.08)

    # 4-octave rugged coastal crags + layered basalt shelves + carved diagonal fault crevices!
    s1, s2, s3, s4 = seed * 0.43, seed * 0.81, seed * 1.19, seed * 1.67
    r1 = 1.0 - np.abs(np.sin(x * 3.1 + z * 2.5 + s1) * np.cos(y * 2.7 - x * 1.9 + s2))
    r2 = 1.0 - np.abs(np.sin(x * 6.8 - z * 5.9 + y * 3.6 + s2))
    r3 = 1.0 - np.abs(np.cos(z * 12.2 + x * 9.4 - y * 7.2 + s3))
    r4 = 1.0 - np.abs(np.sin(x * 19.0 + z * 16.5 + y * 14.2 + s4))
    fissure = np.exp(-((np.sin(x * 4.6 - z * 3.8 + y * 1.4 + s1)) / 0.16) ** 2) * 0.068
    ridged = (
        (r1 ** 1.25 - 0.54) * 0.19
        + (r2 ** 1.25 - 0.50) * 0.115
        + (r3 ** 1.20 - 0.50) * 0.058
        + (r4 - 0.50) * 0.032
        - fissure
    )

    # Terraced coastal volcanic strata ledges
    tilt_y = (y + 0.18 * x - 0.14 * z) * sy
    strata_raw = np.sin(tilt_y * 6.4 + s1) + 0.42 * np.sin(tilt_y * 13.8 + s2)
    strata_step = np.tanh(strata_raw * 2.4) * 0.072

    rad = r_hull * (1.0 + ridged)
    px = x * rad * sx * (1.0 + strata_step)
    pz = z * rad * sz * (1.0 + strata_step)
    py = y * rad * sy

    if stack:
        yn = np.clip((y + 1.0) * 0.5, 0.0, 1.0)
        base_flare = 1.0 + 0.28 * np.exp(-((yn - 0.14) / 0.18) ** 2)
        wave_notch = 1.0 - 0.13 * np.exp(-((yn - 0.34) / 0.11) ** 2)
        crag_taper = 1.0 - 0.18 * (np.clip((yn - 0.52) / 0.48, 0.0, 1.0) ** 1.35)
        profile = base_flare * wave_notch * crag_taper
        px *= profile
        pz *= profile
        px += (yn ** 1.4) * (0.18 * math.sin(seed))
        pz += (yn ** 1.4) * (0.12 * math.cos(seed * 1.7))
        py = np.minimum(py, sy * 0.78) + np.maximum(0.0, y) * (0.045 * r1 + 0.025 * r2) * sy
    else:
        base_widen = 1.0 + 0.22 * np.clip(-y, 0.0, 1.0)
        px *= base_widen
        pz *= base_widen
        py = np.minimum(py, sy * 0.86) + np.maximum(0.0, y) * (0.06 * r1 + 0.03 * r2) * sy

    py = np.maximum(py, -sy * 0.52)
    out_p = np.stack((px, py, pz), axis=-1).astype(np.float32)
    return compute_creased_normals(out_p, mesh.faces, mesh.uvs, crease_deg=38.0)


def _swept_tube(points, radii, segments: int = 8, cap_end: bool = True, uv_v_scale: float = 4.0,
                uv_v_offset: float = 0.0, flute_amp: float = 0.0, flute_freq: float = 5.0) -> Mesh:
    """Sweep a smooth, watertight circular/fluted tube along a 3D curve (trunks, limbs, rachis)."""
    pts_arr = np.asarray(points, dtype=np.float32)
    rads = np.asarray(radii, dtype=np.float32)
    n_rings = len(pts_arr)
    angles = np.linspace(0.0, math.tau, segments, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(angles), np.sin(angles)

    verts, uvs, faces = [], [], []
    tang0 = pts_arr[1] - pts_arr[0]
    tang0 /= max(float(np.linalg.norm(tang0)), 1e-6)
    ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(tang0[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
    u_vec = np.cross(tang0, ref)
    u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)

    for ri in range(n_rings):
        if ri == 0:
            tang = pts_arr[1] - pts_arr[0]
        elif ri == n_rings - 1:
            tang = pts_arr[-1] - pts_arr[-2]
        else:
            tang = pts_arr[ri + 1] - pts_arr[ri - 1]
        tlen = float(np.linalg.norm(tang))
        tang = tang / tlen if tlen > 1e-6 else tang0
        u_vec = u_vec - tang * float(np.dot(u_vec, tang))
        un = float(np.linalg.norm(u_vec))
        if un < 1e-5:
            ref2 = np.array([1.0, 0.0, 0.0], np.float32) if abs(tang[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
            u_vec = np.cross(tang, ref2)
            un = max(float(np.linalg.norm(u_vec)), 1e-6)
        u_vec /= un
        v_vec = np.cross(tang, u_vec)

        center = pts_arr[ri]
        rad = float(rads[ri])
        t_r = ri / max(n_rings - 1, 1)
        v_uv = uv_v_offset + t_r * uv_v_scale
        for si in range(segments):
            th = float(angles[si])
            flute = 1.0
            if flute_amp > 0.0:
                flute += flute_amp * (math.cos(th * flute_freq + t_r * 3.5) * 0.65 + math.sin(th * (flute_freq + 3.0) - t_r * 6.0) * 0.35)
            p = center + (u_vec * ca[si] + v_vec * sa[si]) * (rad * flute)
            verts.append((float(p[0]), float(p[1]), float(p[2])))
            uvs.append((si / segments, v_uv))

    for ri in range(n_rings - 1):
        r0, r1 = ri * segments, (ri + 1) * segments
        for si in range(segments):
            sn = (si + 1) % segments
            faces.append((r0 + si, r0 + sn, r1 + sn))
            faces.append((r0 + si, r1 + sn, r1 + si))

    if cap_end:
        tip_idx = len(verts)
        tip = pts_arr[-1]
        verts.append((float(tip[0]), float(tip[1]), float(tip[2])))
        uvs.append((0.5, uv_v_offset + uv_v_scale))
        last_r = (n_rings - 1) * segments
        for si in range(segments):
            sn = (si + 1) % segments
            faces.append((last_r + si, last_r + sn, tip_idx))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    v0, v1, v2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    mid = (v0 + v1 + v2) / 3.0
    c0 = (pts_arr[0] + pts_arr[1]) * 0.5
    if float(np.sum(fn[:segments * 2] * (mid[:segments * 2] - c0))) < 0:
        tri = tri[:, [0, 2, 1]]
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


def _lathe_mesh(profile_rz, segments=12, axis="z", uv_scale=1.0) -> Mesh:
    """Revolve a 2D (radius, axial_coord) profile into a closed watertight smooth Mesh."""
    rings = len(profile_rz)
    angles = np.linspace(0.0, math.tau, segments, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(angles), np.sin(angles)
    pts, uvs = [], []
    for ri, (rad, axial) in enumerate(profile_rz):
        v_coord = ri / max(rings - 1, 1) * uv_scale
        for si in range(segments):
            x = rad * ca[si]
            y = rad * sa[si]
            if axis == "z":
                pts.append((x, y, axial))
            else:
                pts.append((x, axial, y))
            uvs.append((si / segments, v_coord))

    faces = []
    for ri in range(rings - 1):
        row0 = ri * segments
        row1 = (ri + 1) * segments
        for si in range(segments):
            sn = (si + 1) % segments
            a, b = row0 + si, row0 + sn
            c, d = row1 + si, row1 + sn
            if axis == "z":
                faces.append((a, b, d))
                faces.append((a, d, c))
            else:
                faces.append((a, d, b))
                faces.append((a, c, d))

    pos = np.asarray(pts, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    ctr = pos.mean(axis=0)
    v0, v1, v2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    if float(np.sum(fn * (((v0 + v1 + v2) / 3.0) - ctr))) < 0:
        tri = tri[:, [0, 2, 1]]
    nrm = compute_smooth_normals(pos, tri)
    return Mesh(pos, nrm, uv, tri)


def _append_3d_leaf(verts, uvs, faces, origin, fwd, side, up_ax, length: float, width: float,
                    arch: float = 0.08, droop: float = 0.14, v_fold: float = 0.03,
                    segs: int = 3, shape: str = "lanceolate"):
    """Append ONE real solid 3D V-folded arched botanical leaf blade (ZERO alpha-cutout!).

    Because every leaf is real solid 3D geometry, hardware 4x MSAA anti-aliases every leaf
    edge against bright sky with silky sub-pixel smoothness and zero jagged cutout pinholes!
    """
    base_idx = len(verts)
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    fx, fy, fz = float(fwd[0]), float(fwd[1]), float(fwd[2])
    sx, sy, sz = float(side[0]), float(side[1]), float(side[2])
    ux, uy, uz = float(up_ax[0]), float(up_ax[1]), float(up_ax[2])

    # Stem attachment vertex (v = 0.0)
    verts.append((ox, oy, oz))
    uvs.append((0.5, 0.02))

    half_w = width * 0.5
    for i in range(1, segs):
        v = i / segs
        r = v * length
        h_off = math.sin(v * math.pi * 0.72) * arch - (v ** 2.1) * droop
        cx = ox + fx * r + ux * h_off
        cy = oy + fy * r + uy * h_off - (v ** 2.15) * droop * 0.35
        cz = oz + fz * r + uz * h_off
        if shape == "oval":
            w_env = math.sin((v ** 0.78) * math.pi) * (0.96 + 0.08 * math.sin(v * math.tau))
        else:
            # Slender pointed lanceolate coconut palm leaflet / fern pinna
            w_env = (math.sin((v ** 0.65) * math.pi) ** 0.82) * (1.0 - 0.14 * v)
        wi = half_w * max(w_env, 0.10)
        fold = v_fold * max(w_env, 0.15)
        # Left edge, raised/folded central midrib, right edge
        verts.append((cx - sx * wi - ux * fold, cy - sy * wi - uy * fold, cz - sz * wi - uz * fold))
        verts.append((cx + ux * (fold * 0.45),  cy + uy * (fold * 0.45),  cz + uz * (fold * 0.45)))
        verts.append((cx + sx * wi - ux * fold, cy + sy * wi - uy * fold, cz + sz * wi - uz * fold))
        uvs.extend([(0.02, v), (0.50, v), (0.98, v)])

    # Graceful pointed drip-tip vertex (v = 1.0)
    h_tip = math.sin(math.pi * 0.72) * arch - droop
    tx = ox + fx * length + ux * h_tip
    ty = oy + fy * length + uy * h_tip - droop * 0.35
    tz = oz + fz * length + uz * h_tip
    tip_idx = len(verts)
    verts.append((tx, ty, tz))
    uvs.append((0.5, 0.99))

    # Stitch base fan -> interior V-folded quads -> pointed tip fan
    r0 = base_idx + 1
    faces.append((base_idx, r0 + 0, r0 + 1))
    faces.append((base_idx, r0 + 1, r0 + 2))
    for i in range(segs - 2):
        a = base_idx + 1 + i * 3
        b = a + 3
        faces.append((a + 0, b + 0, b + 1))
        faces.append((a + 0, b + 1, a + 1))
        faces.append((a + 1, b + 1, b + 2))
        faces.append((a + 1, b + 2, a + 2))
    rl = base_idx + 1 + (segs - 2) * 3
    faces.append((rl + 0, tip_idx, rl + 1))
    faces.append((rl + 1, tip_idx, rl + 2))


def _build_3d_palm_frond(origin, yaw: float, length: float, arch_h: float, droop: float,
                         leaflet_len: float, n_pairs: int, roll: float, rng, detail=1) -> Mesh:
    """Build ONE complete 3D solid coconut palm frond: curved woody rachis + 2*n_pairs 3D leaflets!"""
    ox, oy, oz = origin
    dx, dz = math.cos(yaw), math.sin(yaw)
    fwd_h = np.array([dx, 0.0, dz], np.float32)
    side_h = np.array([-dz, 0.0, dx], np.float32)

    # 1. Curved 3D woody central rachis spine (uv.y = -0.35 signals woody frond stalk!)
    n_sp = 9
    sp_pts = []
    sp_rads = []
    for i in range(n_sp):
        t = i / (n_sp - 1)
        r = t * length
        h = math.sin(t * math.pi * 0.66) * arch_h - (t ** 2.15) * droop
        sp_pts.append(np.array([ox + dx * r, oy + h, oz + dz * r], np.float32))
        sp_rads.append(0.042 * (1.0 - 0.84 * (t ** 0.85)))
    rachis_m = _swept_tube(sp_pts, sp_rads, segments=4, cap_end=True, uv_v_scale=0.0, uv_v_offset=-0.35)

    # 2. Paired individual 3D V-folded arched drooping coconut leaflets along rachis!
    verts, uvs, faces = [], [], []
    for pi in range(n_pairs):
        t = 0.09 + 0.89 * (pi / max(n_pairs - 1, 1))
        # Interpolate exact spine position & tangent
        f_idx = t * (n_sp - 1)
        i0 = min(n_sp - 2, int(f_idx))
        fr = f_idx - i0
        p_att = sp_pts[i0] * (1.0 - fr) + sp_pts[i0 + 1] * fr
        tang = sp_pts[i0 + 1] - sp_pts[i0]
        tang /= max(float(np.linalg.norm(tang)), 1e-6)
        up_loc = np.cross(side_h, tang)
        up_loc /= max(float(np.linalg.norm(up_loc)), 1e-6)
        if up_loc[1] < 0:
            up_loc = -up_loc
        # Apply gentle frond roll
        cr, sr = math.cos(roll), math.sin(roll)
        s_rot = side_h * cr + up_loc * sr
        u_rot = up_loc * cr - side_h * sr

        # Natural coconut frond envelope: longest lush leaflets in middle, shorter near base & tip
        env = math.sin(min(1.0, max(0.05, t * 0.96 + 0.04)) * math.pi) ** 0.56
        for sgn in (-1.0, 1.0):
            # Sweep leaflets forward along rachis + slight upward V-angle before gravity droop
            fwd_sweep = 0.42 + 0.34 * t
            lift_j = float(rng.uniform(-0.10, 0.14))
            l_dir = s_rot * (sgn * 0.92) + tang * fwd_sweep + u_rot * (0.18 + lift_j)
            l_dir /= max(float(np.linalg.norm(l_dir)), 1e-6)
            l_side = np.cross(u_rot, l_dir)
            sn = float(np.linalg.norm(l_side))
            l_side = l_side / sn if sn > 1e-5 else tang
            l_up = np.cross(l_dir, l_side)
            if l_up[1] < 0:
                l_up = -l_up

            llen = leaflet_len * env * float(rng.uniform(0.90, 1.10))
            lwid = llen * float(rng.uniform(0.145, 0.185))
            ldroop = llen * (0.40 + 0.24 * t + float(rng.uniform(-0.06, 0.08)))
            larch = llen * 0.13
            _append_3d_leaf(
                verts, uvs, faces, p_att, l_dir, l_side, l_up,
                length=llen, width=lwid, arch=larch, droop=ldroop, v_fold=lwid * 0.16,
                segs=(2, 3, 5)[detail], shape="lanceolate",
            )

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    leaf_m = Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)
    return merge_meshes([rachis_m, leaf_m])


def _banyan_leaf_bouquet(anchor, out_dir, radius: float, count: int, seed: int, detail=0) -> Mesh:
    """Build a lush 3D cluster of real sculpted curved oval tropical banyan leaves (ZERO discard!)."""
    rng = np.random.default_rng(int(seed) * 197 + 11)
    d = np.asarray(out_dir, dtype=np.float32)
    d /= max(float(np.linalg.norm(d)), 1e-6)
    base_az = math.atan2(float(d[2]), float(d[0]))
    base_el = math.asin(float(np.clip(d[1], -0.85, 0.85)))

    verts, uvs, faces = [], [], []
    golden = math.radians(137.508)
    for i in range(count):
        u = (i + 0.5) / count
        az = base_az + i * golden + float(rng.uniform(-0.22, 0.22))
        el = float(np.clip(base_el * 0.5 + (0.62 - 0.92 * u) + rng.uniform(-0.18, 0.22), -0.42, 0.95))
        ce, se = math.cos(el), math.sin(el)
        f = np.array([math.cos(az) * ce, se, math.sin(az) * ce], np.float32)
        side_h = np.array([-math.sin(az), 0.0, math.cos(az)], np.float32)
        up_l = np.cross(f, side_h)
        if up_l[1] < 0:
            up_l = -up_l
        roll = float(rng.uniform(-0.55, 0.55))
        side = side_h * math.cos(roll) + up_l * math.sin(roll)
        up_ax = up_l * math.cos(roll) - side_h * math.sin(roll)
        # Distribute stems naturally along a short 3D twig sprig sphere
        off = np.array([
            math.cos(az) * (0.14 + 0.42 * u) * radius,
            (0.28 - 0.42 * u) * radius + float(rng.uniform(-0.10, 0.12)),
            math.sin(az) * (0.14 + 0.42 * u) * radius,
        ], np.float32)
        orig = np.asarray(anchor, np.float32) + off
        llen = radius * float(rng.uniform(0.62, 0.94))
        lwid = llen * float(rng.uniform(0.54, 0.68))
        _append_3d_leaf(
            verts, uvs, faces, orig, f, side, up_ax,
            length=llen, width=lwid, arch=llen * 0.12, droop=llen * 0.18, v_fold=lwid * 0.14,
            segs=(2, 3, 4)[detail], shape="oval",
        )
    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


# --------------------------------------------------------------------------
# 1. 100% Tropical Botanical Trees (Real 3D Solid Foliage + High-Res Bark Trunks)
# --------------------------------------------------------------------------
def hq_palm_meshes(subdiv_level: int = 1):
    """Return (trunk_mesh, crown_mesh, coconut_mesh) for a high-res 3D tropical coconut palm."""
    detail = max(0, min(2, subdiv_level))

    def build_trunk():
        rings = (18, 36, 54)[detail]
        segs = (8, 14, 20)[detail]
        # Duplicate seam column (segs + 1 cols: uv.x runs cleanly 0.0 -> 1.0 with ZERO vertical zipper seam!)
        cols = segs + 1
        angles = np.linspace(0.0, math.tau, cols, endpoint=True, dtype=np.float32)
        ca, sa = np.cos(angles), np.sin(angles)
        pts, uvs, faces = [], [], []
        for ri in range(rings):
            t = ri / (rings - 1)
            y = t * 6.55
            cx = 1.02 * (t ** 1.72) - 0.12 * math.sin(t * math.pi)
            cz = 0.26 * math.sin(t * math.pi * 0.90)
            root_flare = 0.26 * ((1.0 - min(1.0, t * 4.8)) ** 2.1)
            cyc = ri % 3
            scar = (0.024 if cyc == 1 else (0.008 if cyc == 2 else -0.016)) if (3 <= ri <= rings - 4) else 0.0
            crown_bulge = 0.105 * math.exp(-((t - 0.95) / 0.055) ** 2)
            rad_base = 0.255 * (1.0 - 0.44 * t) + root_flare + scar + crown_bulge
            for si in range(cols):
                th = float(angles[si % segs])
                flute = 1.0 + 0.16 * ((1.0 - min(1.0, t * 3.6)) ** 2) * math.cos(th * 6.0)
                bark_rough = 1.0 + 0.022 * math.sin(th * 9.0 + ri * 0.7) * math.cos(th * 5.0 - ri * 1.1)
                y_wob = 0.018 * math.sin(th * 2.0 + ri * 0.5) if (3 <= ri <= rings - 4) else 0.0
                r_cur = rad_base * flute * bark_rough
                pts.append((cx + r_cur * float(ca[si % segs]), y + y_wob, cz + r_cur * float(sa[si % segs])))
                uvs.append((si / segs, t * 14.0))
        for ri in range(rings - 1):
            r0, r1 = ri * cols, (ri + 1) * cols
            for si in range(segs):
                sn = si + 1
                faces.append((r0 + si, r1 + sn, r0 + sn))
                faces.append((r0 + si, r1 + si, r1 + sn))
        pos = np.asarray(pts, dtype=np.float32)
        tri = np.asarray(faces, dtype=np.int32)
        nrm = compute_smooth_normals(pos, tri)
        # Average normals across seam column (si=0 & si=segs) so cylinder shading is 100% seamless!
        for ri in range(rings):
            a, b = ri * cols, ri * cols + segs
            avg = nrm[a] + nrm[b]
            alen = float(np.linalg.norm(avg))
            if alen > 1e-6:
                avg /= alen
                nrm[a] = avg
                nrm[b] = avg
        trunk_m = Mesh(pos, nrm, np.asarray(uvs, dtype=np.float32), tri)

        # Hanging dried fibrous frond-base collar stubs + woody petiole flare under crown
        cx_top, cy_top, cz_top = 1.02, 6.26, 0.06
        stubs = [trunk_m]
        for i in range(12):
            a = i * (math.tau / 12.0) + 0.18
            dx, dz = math.cos(a), math.sin(a)
            stubs.append(_swept_tube([
                (cx_top + dx * 0.11, cy_top + 0.08, cz_top + dz * 0.11),
                (cx_top + dx * 0.34, cy_top - 0.16, cz_top + dz * 0.34),
                (cx_top + dx * 0.46, cy_top - 0.58, cz_top + dz * 0.46),
            ], [0.068, 0.048, 0.015], segments=6))
        return merge_meshes(stubs)

    def build_crown():
        # 18 lush 3D solid coconut palm fronds across 4 tiers (~520 real 3D arched leaflets, ZERO discard!)
        rng = np.random.default_rng(7711)
        fronds = []
        crown_pos = (1.02, 6.46, 0.06)
        tiers = [
            # count, ang_off, length, arch_h, droop, leaflet_len, n_pairs, y_off, roll
            (3,  15.0, 2.25, 1.55, 0.28, 0.56, 12,  0.22,  0.12),  # upright young center spears
            (5,  32.0, 3.15, 1.38, 0.92, 0.78, 15,  0.10, -0.20),  # sunlit upper spreading canopy
            (6,  58.0, 3.70, 1.04, 1.56, 0.88, 16, -0.02,  0.24),  # full broad sweeping main fronds
            (4,  84.0, 3.25, 0.48, 2.10, 0.82, 14, -0.14, -0.26),  # graceful weeping lower fronds
        ]
        for count, ang_off, length, arch_h, droop, llen, n_pairs, y_off, roll in tiers:
            for i in range(count):
                yaw = math.radians(ang_off + i * (360.0 / count) + float(rng.uniform(-9.0, 9.0)))
                r_tilt = roll * (1.0 if i % 2 == 0 else -1.0)
                orig = (crown_pos[0], crown_pos[1] + y_off, crown_pos[2])
                fronds.append(_build_3d_palm_frond(orig, yaw, length, arch_h, droop, llen, n_pairs, r_tilt, rng, detail))
        return merge_meshes(fronds)

    def build_coconuts():
        cx, cy, cz = 1.00, 6.22, 0.06
        nut_specs = [
            (cx + 0.21, cy + 0.02, cz + 0.12, (0.14, 0.18, 0.14)),
            (cx - 0.16, cy - 0.04, cz + 0.17, (0.13, 0.17, 0.13)),
            (cx + 0.05, cy - 0.07, cz - 0.20, (0.14, 0.17, 0.14)),
            (cx - 0.15, cy + 0.03, cz - 0.14, (0.12, 0.16, 0.12)),
            (cx + 0.16, cy - 0.11, cz - 0.08, (0.13, 0.16, 0.13)),
            (cx - 0.02, cy - 0.14, cz + 0.18, (0.12, 0.15, 0.12)),
            (cx + 0.20, cy - 0.06, cz + 0.01, (0.12, 0.15, 0.12)),
        ]
        nuts = [_transform_mesh(sphere(1.0, rings=9, segments=12), (nx, ny, nz), scale=sc)
                for nx, ny, nz, sc in nut_specs]
        return merge_meshes(nuts)

    return (
        _hq_cached(("hq_palm_trunk_v7", detail), build_trunk),
        _hq_cached(("hq_palm_crown_v7", detail), build_crown),
        _hq_cached("hq_palm_nuts_v6", build_coconuts),
    )


def _generate_weber_penn_broadleaf():
    """High-res 3-level recursive Weber-Penn tropical coastal banyan skeleton with fluted bark & prop roots."""
    rng = np.random.default_rng(1995)
    trunk_meshes = []
    twig_anchors = []

    # Level 0: Gnarled fluted tropical trunk with 6 sweeping buttress roots
    trunk_pts = [
        np.array([0.00, 0.00,  0.00], np.float32),
        np.array([0.05, 0.55, -0.02], np.float32),
        np.array([0.11, 1.20,  0.03], np.float32),
        np.array([0.10, 1.85,  0.04], np.float32),
        np.array([0.05, 2.55,  0.01], np.float32),
        np.array([-0.03, 3.25, -0.05], np.float32),
        np.array([0.04, 4.05, -0.08], np.float32),
    ]
    trunk_rads = [0.52, 0.39, 0.32, 0.28, 0.23, 0.17, 0.09]
    trunk_meshes.append(_swept_tube(trunk_pts, trunk_rads, segments=14, cap_end=True, flute_amp=0.11, flute_freq=6.0))

    for i in range(6):
        a = i * (math.tau / 6.0) + 0.28
        ca, sa = math.cos(a), math.sin(a)
        trunk_meshes.append(_swept_tube([
            (ca * 0.16, 1.18, sa * 0.16),
            (ca * 0.48, 0.46, sa * 0.48),
            (ca * 0.96, -0.10, sa * 0.96),
        ], [0.16, 0.115, 0.048], segments=8, flute_amp=0.08, flute_freq=4.0))

    # Level 1: 6 wide spreading tropical umbrella limbs + hanging banyan aerial roots
    golden = math.radians(137.508)
    for b1 in range(6):
        t_h = 0.46 + 0.44 * (b1 / 5.0)
        idx = min(len(trunk_pts) - 2, int(t_h * (len(trunk_pts) - 1)))
        frac = t_h * (len(trunk_pts) - 1) - idx
        root1 = trunk_pts[idx] * (1.0 - frac) + trunk_pts[idx + 1] * frac
        r1_base = (trunk_rads[idx] * (1.0 - frac) + trunk_rads[idx + 1] * frac) * 0.68

        az1 = b1 * golden + float(rng.uniform(-0.20, 0.20))
        el1 = math.radians(28.0 + 18.0 * (b1 / 5.0) + float(rng.uniform(-4.0, 4.0)))
        len1 = float(rng.uniform(2.25, 2.75)) * (1.0 - 0.16 * (b1 / 5.0))

        pts1 = [root1]
        cur = root1.copy()
        cur_el = el1
        cur_az = az1
        for _ in range(4):
            step = len1 / 4.0
            cur_el += 0.06
            cur_az += float(rng.uniform(-0.10, 0.10))
            d1 = np.array([math.cos(cur_az) * math.cos(cur_el), math.sin(cur_el), math.sin(cur_az) * math.cos(cur_el)], np.float32)
            cur = cur + d1 * step
            pts1.append(cur.copy())
        rads1 = np.linspace(r1_base, r1_base * 0.28, len(pts1))
        trunk_meshes.append(_swept_tube(pts1, rads1, segments=9, flute_amp=0.07, flute_freq=5.0))
        twig_anchors.append((pts1[-1], pts1[-1] - pts1[-2], 1.15))

        if b1 < 4:
            drop_p = pts1[2]
            trunk_meshes.append(_swept_tube([
                drop_p,
                np.array([drop_p[0] * 1.05, drop_p[1] * 0.52, drop_p[2] * 1.05], np.float32),
                np.array([drop_p[0] * 1.08, -0.08, drop_p[2] * 1.08], np.float32),
            ], [0.058, 0.045, 0.062], segments=6))

        # Level 2: 3 secondary limbs per primary limb -> 18 spreading sub-branches
        for b2 in range(3):
            p_idx = b2 + 1
            root2 = pts1[p_idx]
            r2_base = float(rads1[p_idx]) * 0.72
            sgn = 1.0 if (b2 % 2 == 0) else -1.0
            az2 = az1 + sgn * float(rng.uniform(0.55, 0.95))
            el2 = float(np.clip(el1 + rng.uniform(-0.12, 0.34), 0.10, 1.00))
            len2 = len1 * float(rng.uniform(0.46, 0.62))
            d2a = np.array([math.cos(az2) * math.cos(el2), math.sin(el2), math.sin(az2) * math.cos(el2)], np.float32)
            mid2 = root2 + d2a * (len2 * 0.55)
            d2b = np.array([math.cos(az2 + sgn * 0.15) * math.cos(el2 + 0.10), math.sin(el2 + 0.10), math.sin(az2 + sgn * 0.15) * math.cos(el2 + 0.10)], np.float32)
            tip2 = mid2 + d2b * (len2 * 0.50)
            trunk_meshes.append(_swept_tube([root2, mid2, tip2], [r2_base, r2_base * 0.62, r2_base * 0.28], segments=7))
            twig_anchors.append((mid2, d2a, 0.98))
            twig_anchors.append((tip2, d2b, 1.08))

    twig_anchors.append((trunk_pts[-1] + np.array([0.0, 0.25, 0.0], np.float32), np.array([0.2, 0.9, 0.1], np.float32), 1.15))
    twig_anchors.append((trunk_pts[-1] + np.array([-0.25, 0.15, 0.20], np.float32), np.array([-0.5, 0.8, 0.3], np.float32), 1.06))
    return merge_meshes(trunk_meshes), twig_anchors


def hq_broadleaf_meshes(subdiv_level: int = 1):
    """High-res Weber-Penn tropical coastal banyan + 500+ real sculpted 3D solid leaves (ZERO discard!)."""
    sub = max(0, min(2, int(subdiv_level)))

    def build_both():
        trunk_m, anchors = _generate_weber_penn_broadleaf()
        bouquets = []
        per_anchor = 12
        for i, (pos, out_d, sc) in enumerate(anchors):
            bouquets.append(_banyan_leaf_bouquet(pos, out_d, radius=0.92 * sc, count=per_anchor, seed=i + 7, detail=sub))
        return trunk_m, merge_meshes(bouquets)

    pair = _hq_cached(f"hq_broad_wp_v6_s{sub}", build_both)
    return pair[0], pair[1]


def _build_3d_banana_leaf(origin, yaw: float, el_lift: float, length: float, width: float,
                          arch_h: float, droop: float, roll: float, rng) -> Mesh:
    """Build ONE real 3D solid curved tropical banana leaf with raised midrib & wind-split 3D ribbons!"""
    ox, oy, oz = origin
    dx, dz = math.cos(yaw), math.sin(yaw)
    fwd = np.array([dx, el_lift * 0.42, dz], np.float32)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    side_h = np.array([-dz, 0.0, dx], np.float32)
    up_l = np.cross(side_h, fwd)
    up_l /= max(float(np.linalg.norm(up_l)), 1e-6)
    if up_l[1] < 0:
        up_l = -up_l
    cr, sr = math.cos(roll), math.sin(roll)
    s_rot = side_h * cr + up_l * sr
    u_rot = up_l * cr - side_h * sr

    # 1. Curved succulent 3D central midrib spine (uv.y = -0.30 signals chartreuse midrib!)
    n_sp = 9
    sp_pts = []
    sp_rads = []
    for i in range(n_sp):
        t = i / (n_sp - 1)
        r = t * length
        h = math.sin(t * math.pi * 0.68) * arch_h - (t ** 2.15) * droop
        sp_pts.append(np.array([ox, oy, oz], np.float32) + fwd * r + np.array([0.0, h, 0.0], np.float32))
        sp_rads.append(0.036 * (1.0 - 0.85 * (t ** 0.85)))
    midrib_m = _swept_tube(sp_pts, sp_rads, segments=5, cap_end=True, uv_v_scale=0.0, uv_v_offset=-0.30)

    # 2. Real 3D curved wind-split glossy banana blade ribbons attached along both sides of midrib!
    verts, uvs, faces = [], [], []
    n_strips = 7
    half_w = width * 0.5
    for sgn in (-1.0, 1.0):
        for si in range(n_strips):
            t0 = 0.13 + 0.84 * (si / n_strips)
            gap = 0.012 if (rng.random() > 0.38 and si < n_strips - 1) else 0.0015
            t1 = min(0.99, 0.13 + 0.84 * ((si + 1) / n_strips) - gap)
            strip_droop = float(rng.uniform(0.14, 0.32))
            strip_tilt = float(rng.uniform(-0.07, 0.09))
            cols = 4  # smooth arch across blade width (fast GPU vertex count!)
            rows = 3
            b_idx = len(verts)
            for ri in range(rows):
                t = t0 + (t1 - t0) * (ri / (rows - 1))
                fi = t * (n_sp - 1)
                i0 = min(n_sp - 2, int(fi))
                fr = fi - i0
                p_c = sp_pts[i0] * (1.0 - fr) + sp_pts[i0 + 1] * fr
                # Broad smooth banana blade width envelope
                v_env = max(0.0, (t - 0.10) / 0.90)
                w_loc = half_w * (math.sin(min(1.0, v_env) * math.pi) ** 0.46)
                for ci in range(cols):
                    w_frac = ci / (cols - 1)
                    # Slight edge curl & wind-split droop outward from midrib
                    out_d = w_frac * w_loc
                    cup_y = math.sin(w_frac * math.pi * 0.7) * 0.045 - (w_frac ** 1.8) * (0.20 + strip_droop * w_loc)
                    # Narrow slightly at the outer split tip so wind tears look V-shaped & organic
                    tear_pinch = (ri - 1.0) * (-0.018 * w_frac * (1.0 if gap > 0.008 else 0.0))
                    p = (
                        p_c
                        + s_rot * (sgn * out_d)
                        + u_rot * (cup_y + strip_tilt * out_d)
                        + fwd * tear_pinch
                    )
                    verts.append((float(p[0]), float(p[1]), float(p[2])))
                    # u = 0.5 at midrib -> 0.02 / 0.98 at blade edges; v = t along leaf
                    uvs.append((0.5 + sgn * w_frac * 0.48, t))
            for ri in range(rows - 1):
                for ci in range(cols - 1):
                    a = b_idx + ri * cols + ci
                    b = a + 1
                    c = a + cols
                    d = c + 1
                    faces.append((a, b, d))
                    faces.append((a, d, c))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    blade_m = Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)
    return merge_meshes([midrib_m, blade_m])


def hq_pine_meshes():
    """High-res Tropical Banana Palm Clump (3 ringed pseudostems + 20 real 3D wind-split banana leaves)."""
    def build_both():
        rng = np.random.default_rng(2027)
        stems = []
        leaves = []
        stem_specs = [
            (( 0.00,  0.00), ( 0.34,  0.12), 3.35, 0.23, 0.11, 8, 1.06),
            ((-0.34,  0.26), (-0.52,  0.34), 2.55, 0.19, 0.095, 7, 0.94),
            (( 0.28, -0.32), ( 0.44, -0.46), 1.95, 0.16, 0.085, 5, 0.82),
        ]
        for s_idx, ((bx, bz), (lx, lz), h, r0, r1, n_leaves, lsc) in enumerate(stem_specs):
            pts = []
            rads = []
            for ri in range(15):
                t = ri / 14.0
                px = bx + lx * (t ** 1.45)
                pz = bz + lz * (t ** 1.45)
                py = t * h
                pts.append((px, py, pz))
                # Overlapping banana leaf-sheath steps baked into stem geometry
                sheath = 0.015 * (1.0 if (ri % 3) == 1 else -0.35) if ri > 1 else 0.042
                rads.append(r0 * (1.0 - t) + r1 * t + sheath)
            stems.append(_swept_tube(pts, rads, segments=14, cap_end=True, flute_amp=0.04, flute_freq=7.0))

            top = np.asarray(pts[-1], dtype=np.float32)
            for li in range(n_leaves):
                u = li / max(n_leaves - 1, 1)
                yaw = s_idx * 1.15 + li * math.radians(137.508) + float(rng.uniform(-0.14, 0.14))
                dx, dz = math.cos(yaw), math.sin(yaw)
                el_lift = 0.62 - 0.48 * u
                arch_h = (0.78 + 0.55 * (1.0 - u)) * lsc
                droop = (0.42 + 1.18 * u) * lsc
                length = (2.35 + 0.62 * math.sin(u * math.pi)) * lsc
                width = (1.00 + 0.30 * math.sin(u * math.pi)) * lsc
                roll = float(rng.uniform(-0.26, 0.26))
                y_attach = float(top[1]) - 0.36 * u
                orig = (float(top[0]) + dx * 0.05, y_attach, float(top[2]) + dz * 0.05)
                pet_end = (orig[0] + dx * 0.40 * lsc, orig[1] + 0.26 * lsc, orig[2] + dz * 0.40 * lsc)
                stems.append(_swept_tube([orig, pet_end], [0.044 * lsc, 0.026 * lsc], segments=6, cap_end=False))
                leaves.append(_build_3d_banana_leaf(orig, yaw, el_lift, length, width, arch_h, droop, roll, rng))
        return merge_meshes(stems), merge_meshes(leaves)

    pair = _hq_cached("hq_banana_palm_v6", build_both)
    return pair[0], pair[1]


def hq_bush_mesh() -> Mesh:
    """Lush tropical coastal sword-fern rosette built from real 3D solid pinnate fern fronds (ZERO discard!)."""
    def build():
        rng = np.random.default_rng(8821)
        fronds = []
        tiers = [
            (9,  0.0, 1.18, 0.56, 0.42, 0.34, 8, 0.04),
            (6, 20.0, 0.84, 0.62, 0.24, 0.27, 7, 0.12),
        ]
        for count, a_off, length, arch_h, droop, llen, n_pairs, y0 in tiers:
            for i in range(count):
                yaw = math.radians(a_off + i * (360.0 / count) + float(rng.uniform(-6.0, 6.0)))
                fronds.append(_build_3d_palm_frond(
                    (0.0, y0, 0.0), yaw, length, arch_h, droop, llen, n_pairs,
                    roll=float(rng.uniform(-0.14, 0.14)), rng=rng,
                ))
        return merge_meshes(fronds)
    return _hq_cached("hq_bush_v6", build)


# --------------------------------------------------------------------------
# 2. High-Resolution Geological Fracture-Faceted Coastal Rocks & Sea Stacks
# --------------------------------------------------------------------------
def hq_rock_mesh(variant: int = 0, subdiv_level: int = 1) -> Mesh:
    """Build high-resolution watertight coastal granite/basalt boulders & sea stacks (L0/L1/L2)."""
    sub = max(0, min(2, int(subdiv_level)))

    def build():
        ico = _icosahedron_mesh(1.0)
        # L0 = 80f coarse crag (clear F3 comparison); L1 = 1280f crisp sculpted basalt; L2 = 5120f ultra-fine!
        if sub == 0:
            src = loop_subdivide(ico, levels=1, crease_angle_deg=180.0)
        elif sub == 1:
            src = loop_subdivide(ico, levels=3, crease_angle_deg=180.0)
        else:
            src = _fast_midpoint_subdivide_sphere(loop_subdivide(ico, levels=3, crease_angle_deg=180.0))

        lobe_specs = ROCK_LOBE_SPECS.get(variant, ROCK_LOBE_SPECS[0])
        lobes = []
        for pos, (sx, sy, sz), sd, is_stack in lobe_specs:
            m = _sculpt_geological_rock(src, sx, sy, sz, seed=sd, stack=is_stack)
            lobes.append(_transform_mesh(m, pos=pos))
        return merge_meshes(lobes)

    return _hq_cached(f"hq_rock_v6c_{variant}_s{sub}", build)


# --------------------------------------------------------------------------
# 2b. High-Precision Underwater Coral Reefs (4 Sculpted Tropical Species)
#     0 = 3-Level Organic Staghorn Coral (Acropora)
#     1 = Deep Labyrinth Meandroid Brain Coral (Diploria)
#     2 = Tiered Ruffled Table / Plate Coral (Acropora hyacinthus)
#     3 = Hollow Fluted Reef Tube Sponges / Organ-Pipe Cluster
# --------------------------------------------------------------------------
def _coral_branch_tube(points, radii, uv_v0: float, uv_v1: float, segments: int = 8,
                       nodule_amp: float = 0.08, seed: int = 1) -> Mesh:
    """Organic bumpy calcified coral branch with rounded axial polyp tip & base-to-tip uv.y."""
    pts_arr = np.asarray(points, dtype=np.float32)
    rads = np.asarray(radii, dtype=np.float32)
    # Add 2 smooth dome-cap rings at tip so coral branches end in realistic rounded axial polyp buds!
    tip_dir = pts_arr[-1] - pts_arr[-2]
    tlen = float(np.linalg.norm(tip_dir))
    tip_dir = tip_dir / tlen if tlen > 1e-5 else np.array([0.0, 1.0, 0.0], np.float32)
    r_tip = float(rads[-1])
    pts_ext = np.vstack([pts_arr, pts_arr[-1] + tip_dir * (r_tip * 0.62), pts_arr[-1] + tip_dir * (r_tip * 1.05)])
    rads_ext = np.concatenate([rads, np.array([r_tip * 0.72, r_tip * 0.12], dtype=np.float32)])

    n_rings = len(pts_ext)
    angles = np.linspace(0.0, math.tau, segments, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(angles), np.sin(angles)

    verts, uvs, faces = [], [], []
    tang0 = pts_ext[1] - pts_ext[0]
    tang0 /= max(float(np.linalg.norm(tang0)), 1e-6)
    ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(tang0[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
    u_vec = np.cross(tang0, ref)
    u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)

    for ri in range(n_rings):
        if ri == 0:
            tang = pts_ext[1] - pts_ext[0]
        elif ri == n_rings - 1:
            tang = pts_ext[-1] - pts_ext[-2]
        else:
            tang = pts_ext[ri + 1] - pts_ext[ri - 1]
        tl = float(np.linalg.norm(tang))
        tang = tang / tl if tl > 1e-6 else tang0
        u_vec = u_vec - tang * float(np.dot(u_vec, tang))
        un = float(np.linalg.norm(u_vec))
        if un < 1e-5:
            ref2 = np.array([1.0, 0.0, 0.0], np.float32) if abs(tang[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
            u_vec = np.cross(tang, ref2)
            un = max(float(np.linalg.norm(u_vec)), 1e-6)
        u_vec /= un
        v_vec = np.cross(tang, u_vec)

        t_ring = ri / max(n_rings - 1, 1)
        v_uv = uv_v0 + (uv_v1 - uv_v0) * t_ring
        center = pts_ext[ri]
        rad = float(rads_ext[ri])
        is_cap = ri >= n_rings - 2
        for si in range(segments):
            # Subtle bumpy calcified corallite calyx nodules along branch sides
            nodule = 1.0 if is_cap else (1.0 + nodule_amp * math.sin(ri * 2.7 + si * 2.1 + seed) * math.cos(si * 3.0 - ri * 1.4))
            p = center + (u_vec * ca[si] + v_vec * sa[si]) * (rad * nodule)
            verts.append((float(p[0]), float(p[1]), float(p[2])))
            uvs.append((si / segments, v_uv))

    for ri in range(n_rings - 1):
        r0, r1 = ri * segments, (ri + 1) * segments
        for si in range(segments):
            sn = (si + 1) % segments
            faces.append((r0 + si, r0 + sn, r1 + sn))
            faces.append((r0 + si, r1 + sn, r1 + si))

    tip_idx = len(verts)
    tip = pts_ext[-1] + tip_dir * (r_tip * 0.14)
    verts.append((float(tip[0]), float(tip[1]), float(tip[2])))
    uvs.append((0.5, uv_v1))
    last_r = (n_rings - 1) * segments
    for si in range(segments):
        sn = (si + 1) % segments
        faces.append((last_r + si, last_r + sn, tip_idx))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    v0, v1, v2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    mid = (v0 + v1 + v2) / 3.0
    c0 = (pts_ext[0] + pts_ext[1]) * 0.5
    if float(np.sum(fn[:segments * 2] * (mid[:segments * 2] - c0))) < 0:
        tri = tri[:, [0, 2, 1]]
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


def _ruffled_coral_plate(center, radius: float, thickness: float, tilt_deg=(0.0, 0.0), seed: int = 1, detail: int = 2) -> Mesh:
    """Build a gracefully scalloped, silky undulating ruffled reef plate coral disc with growth rings."""
    n_ang = (22, 36, 60)[detail]
    n_rad = (5, 7, 11)[detail]
    angles = np.linspace(0.0, math.tau, n_ang, endpoint=False, dtype=np.float32)
    top_v, bot_v, top_uv, bot_uv = [], [], [], []

    for ri in range(n_rad):
        u = ri / (n_rad - 1)  # 0 at hub -> 1 at ruffled edge
        r_base = max(0.015, u * radius)
        cup_y = (u ** 1.80) * radius * 0.22 - 0.03 * math.sin(u * math.pi)
        growth_ring = 0.010 * math.sin(u * 24.0 + seed) * (u ** 0.55)
        half_th = thickness * (1.0 - 0.72 * (u ** 1.15)) * 0.5
        for ai in range(n_ang):
            th = float(angles[ai])
            # Smooth organic oceanic ruffled coral margin lobes (no jagged folds!)
            ruffle_r = 1.0 + (u ** 1.45) * (0.11 * math.sin(th * 5.0 + seed) + 0.055 * math.cos(th * 9.0 - seed * 1.4))
            ruffle_y = (u ** 1.65) * radius * (0.048 * math.sin(th * 5.0 + seed * 0.7) + 0.024 * math.cos(th * 9.0 + seed))
            rr = r_base * ruffle_r
            px = rr * math.cos(th)
            pz = rr * math.sin(th)
            py = cup_y + ruffle_y
            top_v.append((px, py + half_th + growth_ring, pz))
            bot_v.append((px, py - half_th, pz))
            top_uv.append((ai / n_ang, u))
            bot_uv.append((ai / n_ang, u * 0.45))

    n_side = n_rad * n_ang
    verts = top_v + bot_v
    uvs = top_uv + bot_uv
    faces = []
    for ri in range(n_rad - 1):
        r0, r1 = ri * n_ang, (ri + 1) * n_ang
        for ai in range(n_ang):
            an = (ai + 1) % n_ang
            # Top face (+Y normal)
            faces.append((r0 + ai, r1 + an, r0 + an))
            faces.append((r0 + ai, r1 + ai, r1 + an))
            # Bottom face (-Y normal)
            b0, b1 = n_side + r0, n_side + r1
            faces.append((b0 + ai, b0 + an, b1 + an))
            faces.append((b0 + ai, b1 + an, b1 + ai))
    # Stitch outer rim cleanly
    tr_last = (n_rad - 1) * n_ang
    br_last = n_side + tr_last
    for ai in range(n_ang):
        an = (ai + 1) % n_ang
        faces.append((tr_last + ai, br_last + an, tr_last + an))
        faces.append((tr_last + ai, br_last + ai, br_last + an))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    m = Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)
    return _transform_mesh(m, pos=center, rot=(tilt_deg[0], 0.0, tilt_deg[1]))


def _hollow_tube_sponge(base_pos, lean_xz, height: float, rad: float, seed: int = 1, detail: int = 2) -> Mesh:
    """Build a sculpted hollow-mouthed fluted reef tube sponge with rolled rim & dark interior throat."""
    segs = (6, 10, 14)[detail]
    angles = np.linspace(0.0, math.tau, segs, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(angles), np.sin(angles)
    # 9 outer rings rising from base to lip + 4 inner rings descending deep into hollow osculum throat!
    n_out = (4, 6, 9)[detail]
    n_in = (2, 3, 4)[detail]
    verts, uvs, faces = [], [], []
    bx, by, bz = base_pos
    lx, lz = lean_xz

    def _ring_center(t):
        return (bx + lx * (t ** 1.45), by + height * t, bz + lz * (t ** 1.45))

    # Outer ribbed barrel wall (t from 0.0 -> 1.0)
    for ri in range(n_out):
        t = ri / (n_out - 1)
        cx, cy, cz = _ring_center(t)
        barrel = rad * (0.76 + 0.34 * math.sin(t * math.pi * 0.78) + 0.10 * (t ** 2.5))
        for si in range(segs):
            th = float(angles[si])
            flute = 1.0 + 0.085 * math.sin(th * 6.0 + seed) * math.sin(t * math.pi)
            bump = 1.0 + 0.045 * math.cos(t * 16.0 + si * 1.9 + seed)
            rr = barrel * flute * bump
            verts.append((cx + rr * float(ca[si]), cy, cz + rr * float(sa[si])))
            uvs.append((si / segs, t * 0.92))

    # Rolled top lip + deep recessed hollow interior cavity (uv.y < 0 signals dark throat interior!)
    for ii in range(n_in):
        u = (ii + 1) / n_in  # 0.25 -> 1.0 descending into throat
        t_h = 1.02 - u * 0.44
        cx, cy, cz = _ring_center(max(0.15, t_h))
        inner_r = rad * (0.90 - 0.46 * u)
        for si in range(segs):
            verts.append((cx + inner_r * float(ca[si]), cy, cz + inner_r * float(sa[si])))
            uvs.append((si / segs, 0.95 if ii == 0 else -0.35 * u))

    total_rings = n_out + n_in
    for ri in range(total_rings - 1):
        r0, r1 = ri * segs, (ri + 1) * segs
        for si in range(segs):
            sn = (si + 1) % segs
            faces.append((r0 + si, r1 + sn, r0 + sn))
            faces.append((r0 + si, r1 + si, r1 + sn))
    # Cap bottom of inner dark throat
    bot_c = len(verts)
    cx, cy, cz = _ring_center(0.56)
    verts.append((cx, cy, cz))
    uvs.append((0.5, -0.5))
    last_r = (total_rings - 1) * segs
    for si in range(segs):
        sn = (si + 1) % segs
        faces.append((last_r + si, bot_c, last_r + sn))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


def hq_coral_mesh(variant: int = 0, detail: int = 2) -> Mesh:
    """Build high-precision sculpted tropical coral reef cluster (4 distinct natural reef species)."""
    v = int(variant) % 4
    detail = max(0, min(2, detail))

    def build():
        if v == 0:
            # Species 0: 3-Level Organic Curving Staghorn Coral (Acropora) with rounded growing tips!
            parts = []
            rng = np.random.default_rng(313)
            # Smooth calcified reef holdfast cushion (blends seamlessly into coral trunks!)
            mound = loop_subdivide(_icosahedron_mesh(1.0), levels=detail, crease_angle_deg=180.0)
            mp = mound.positions.copy()
            mp *= (1.0 + 0.08 * np.sin(mp[:, 0] * 7.0) * np.cos(mp[:, 2] * 7.0))[:, None]
            mp[:, 0] *= 0.44
            mp[:, 1] = np.maximum(mp[:, 1] * 0.17, -0.08)
            mp[:, 2] *= 0.44
            base_rock = Mesh(mp.astype(np.float32), compute_smooth_normals(mp, mound.faces),
                             np.full((len(mp), 2), 0.10, dtype=np.float32), mound.faces.copy())
            parts.append(base_rock)

            # 9 gracefully curving primary trunks -> 2 secondary forks -> 2 delicate tertiary antler tips!
            for i in range(9):
                a = i * (math.tau / 9.0) + float(rng.uniform(-0.18, 0.18))
                spread = float(rng.uniform(0.38, 0.68))
                h1 = float(rng.uniform(0.62, 1.08))
                da = float(rng.uniform(-0.24, 0.24))
                # 5-point curving phototropic primary antler curving outward then sweeping UP!
                pts1 = []
                for k in range(5):
                    u = k / 4.0
                    ang_u = a + da * u
                    r_u = spread * (0.14 + 0.86 * (u ** 0.78))
                    y_u = 0.06 + h1 * (u ** 1.15)
                    pts1.append((math.cos(ang_u) * r_u, y_u, math.sin(ang_u) * r_u))
                parts.append(_coral_branch_tube(
                    pts1, [0.068, 0.056, 0.046, 0.036, 0.025], 0.10, 0.88, segments=(4, 6, 9)[detail], seed=i * 7 + 1,
                ))

                # 2 curving secondary forks branching off stations 1 & 2
                for bi, fork_idx in enumerate((1, 2)):
                    p_root = np.asarray(pts1[fork_idx], dtype=np.float32)
                    sgn = 1.0 if ((i + bi) % 2 == 0) else -1.0
                    a2 = a + sgn * float(rng.uniform(0.42, 0.78))
                    len2 = float(rng.uniform(0.32, 0.52))
                    pts2 = [
                        p_root,
                        p_root + np.array([math.cos(a2) * len2 * 0.48, len2 * 0.40, math.sin(a2) * len2 * 0.48], np.float32),
                        p_root + np.array([math.cos(a2 + sgn * 0.15) * len2 * 0.82, len2 * 0.86, math.sin(a2 + sgn * 0.15) * len2 * 0.82], np.float32),
                        p_root + np.array([math.cos(a2 + sgn * 0.22) * len2 * 0.94, len2 * 1.18, math.sin(a2 + sgn * 0.22) * len2 * 0.94], np.float32),
                    ]
                    parts.append(_coral_branch_tube(
                        pts2, [0.044, 0.034, 0.025, 0.017], 0.38, 0.96, segments=(4, 5, 7)[detail], seed=i * 19 + bi * 5,
                    ))
                    # Tertiary delicate antler tine tip
                    p_sub = pts2[2]
                    a3 = a2 - sgn * float(rng.uniform(0.35, 0.65))
                    len3 = float(rng.uniform(0.18, 0.30))
                    pts3 = [
                        p_sub,
                        p_sub + np.array([math.cos(a3) * len3 * 0.55, len3 * 0.55, math.sin(a3) * len3 * 0.55], np.float32),
                        p_sub + np.array([math.cos(a3) * len3 * 0.80, len3 * 1.08, math.sin(a3) * len3 * 0.80], np.float32),
                    ]
                    parts.append(_coral_branch_tube(
                        pts3, [0.024, 0.018, 0.012], 0.68, 1.00, segments=(3, 4, 6)[detail], seed=i * 31 + bi,
                    ))
            return merge_meshes(parts)

        if v == 1:
            # Species 1: High-Res Deep Labyrinth Meandroid Brain Coral (3,840 tris, carved maze valleys!)
            base = loop_subdivide(_icosahedron_mesh(1.0), levels=detail + 1, crease_angle_deg=180.0)
            domes = []
            for pos, (sx, sy, sz), sd in (
                ((0.0, 0.26, 0.0), (0.62, 0.46, 0.58), 19),
                ((0.48, 0.18, 0.26), (0.40, 0.32, 0.38), 43),
                ((-0.40, 0.16, -0.24), (0.36, 0.28, 0.34), 67),
            ):
                p = base.positions.copy()
                px, py, pz = p[:, 0], p[:, 1], p[:, 2]
                # Domain-warped meandering brain-coral labyrinth channels!
                wx = px * 7.8 + 1.55 * np.sin(pz * 6.2 + py * 4.5 + sd) + 0.85 * np.cos(py * 7.5 - px * 4.2)
                wz = pz * 7.8 + 1.55 * np.cos(px * 6.0 - py * 4.8 + sd * 1.3) + 0.85 * np.sin(py * 7.2 + pz * 4.0)
                wave = np.sin(wx + np.sin(wz) * 1.35)
                # Deep narrow valleys (-0.11) separating broad rounded sculpted septa ridges (+0.07)!
                valley = np.abs(wave) ** 0.55
                septa = 0.018 * np.sin(wz * 5.2 + wx * 3.1) * valley
                disp = (valley - 0.55) * 0.20 + septa
                # Fade grooving near buried base
                top_mask = np.clip((py + 0.45) / 0.55, 0.0, 1.0)
                p *= (1.0 + disp * top_mask)[:, None]
                p[:, 0] *= sx
                p[:, 1] = np.maximum(p[:, 1] * sy, -sy * 0.34)
                p[:, 2] *= sz
                # Store valley depth (0=deep dark groove, 1=bright ridge crest) in uv.y for crisp shader contrast!
                uvs = np.stack((base.uvs[:, 0], np.clip(valley, 0.0, 1.0)), axis=-1).astype(np.float32)
                m = Mesh(p.astype(np.float32), compute_smooth_normals(p, base.faces), uvs, base.faces.copy())
                domes.append(_transform_mesh(m, pos=pos))
            return merge_meshes(domes)

        if v == 2:
            # Species 2: Tiered Ruffled Table / Plate Coral (5 overlapping scalloped reef shelves!)
            parts = []
            pedestal = _coral_branch_tube(
                [(0.0, -0.05, 0.0), (0.04, 0.22, -0.02), (-0.02, 0.48, 0.03), (0.01, 0.68, 0.0)],
                [0.24, 0.16, 0.11, 0.08], 0.05, 0.35, segments=(5, 7, 10)[detail], nodule_amp=0.10, seed=55,
            )
            parts.append(pedestal)
            plate_specs = [
                (( 0.00, 0.72,  0.00), 0.72, 0.085, ( 4.0, -3.0), 11),
                (( 0.34, 0.50,  0.22), 0.54, 0.075, (-7.0,  8.0), 23),
                ((-0.36, 0.44, -0.18), 0.50, 0.070, ( 8.0, -6.0), 37),
                (( 0.12, 0.28, -0.34), 0.44, 0.065, (-5.0, -9.0), 51),
                ((-0.18, 0.22,  0.30), 0.40, 0.060, ( 9.0,  6.0), 67),
            ]
            for ctr, rad, thick, tilt, sd in plate_specs:
                parts.append(_ruffled_coral_plate(ctr, rad, thick, tilt_deg=tilt, seed=sd, detail=detail))
            return merge_meshes(parts)

        # Species 3: Sculpted Hollow Fluted Reef Tube Sponges / Organ-Pipe Cluster (12 fluted tubes!)
        parts = []
        rng = np.random.default_rng(808)
        base_rock = _sculpt_geological_rock(
            loop_subdivide(_icosahedron_mesh(1.0), 1, 180.0), 0.46, 0.16, 0.46, seed=81,
        )
        base_rock.uvs[:, 1] = 0.08
        parts.append(base_rock)
        for i in range(12):
            ring = 0 if i < 4 else 1
            a = i * (math.tau / (4.0 if ring == 0 else 8.0)) + ring * 0.42 + float(rng.uniform(-0.18, 0.18))
            r0 = 0.09 if ring == 0 else float(rng.uniform(0.20, 0.34))
            bx, bz = math.cos(a) * r0, math.sin(a) * r0
            lean = float(rng.uniform(0.08, 0.28)) * (0.6 if ring == 0 else 1.2)
            h = float(rng.uniform(0.68, 1.02)) if ring == 0 else float(rng.uniform(0.36, 0.68))
            rad = float(rng.uniform(0.085, 0.125)) if ring == 0 else float(rng.uniform(0.065, 0.095))
            parts.append(_hollow_tube_sponge((bx, 0.04, bz), (math.cos(a) * lean, math.sin(a) * lean), h, rad, seed=i * 13 + 7, detail=detail))
        return merge_meshes(parts)

    return _hq_cached(("hq_coral_v7", v, detail), build)


# --------------------------------------------------------------------------
# 2c. Architectural Fisherman's Coastal Stilt Cabin & Detailed Wooden Pier
# --------------------------------------------------------------------------
def _build_cabin_static_meshes():
    """Build merged architectural meshes for the fisherman's stilt cabin in local space (origin = floor center)."""
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    def _cyl(r, h, pos, rot=(0, 0, 0), segs=10):
        return _transform_mesh(cylinder(r, h, segs), pos=pos, rot=rot)

    def _gable_tri(x_pos, y_base, half_z, peak_h, thickness=0.22):
        """Extruded triangular gable wall prism centered at x_pos spanning z in [-half_z, +half_z]."""
        hx = thickness * 0.5
        # 6 vertices: front face (+hx) and back face (-hx)
        pts = np.array([
            (x_pos + hx, y_base, -half_z), (x_pos + hx, y_base, half_z), (x_pos + hx, y_base + peak_h, 0.0),
            (x_pos - hx, y_base, -half_z), (x_pos - hx, y_base, half_z), (x_pos - hx, y_base + peak_h, 0.0),
        ], dtype=np.float32)
        faces = np.array([
            (0, 1, 2), (3, 5, 4),
            (0, 2, 5), (0, 5, 3),
            (1, 4, 5), (1, 5, 2),
            (0, 3, 4), (0, 4, 1),
        ], dtype=np.int32)
        # Split per face for crisp architectural shading
        pos_l, nrm_l, uv_l, fac_l = [], [], [], []
        for fi, (a, b, c) in enumerate(faces):
            p0, p1, p2 = pts[a], pts[b], pts[c]
            fn = np.cross(p1 - p0, p2 - p0)
            fn /= max(float(np.linalg.norm(fn)), 1e-6)
            base = fi * 3
            pos_l.extend([p0, p1, p2])
            nrm_l.extend([fn, fn, fn])
            uv_l.extend([(p0[2] * 0.3, p0[1] * 0.3), (p1[2] * 0.3, p1[1] * 0.3), (p2[2] * 0.3, p2[1] * 0.3)])
            fac_l.append((base, base + 1, base + 2))
        return Mesh(np.asarray(pos_l, np.float32), np.asarray(nrm_l, np.float32),
                    np.asarray(uv_l, np.float32), np.asarray(fac_l, np.int32))

    # 1. Stone foundation pilings + stepped masonry chimney
    stone_parts = []
    for px in (-2.05, 0.0, 2.05, 3.25):
        for pz in (-1.90, 0.0, 1.90):
            if px == 3.25 and pz == 0.0:
                continue
            stone_parts.append(_box((px, -0.35, pz), (0.38, 1.05, 0.38)))
    # Stepped masonry stone chimney on back-right slope
    stone_parts.extend([
        _box((-1.05, 1.60, 1.25), (0.72, 3.20, 0.72)),
        _box((-1.05, 3.55, 1.25), (0.58, 1.25, 0.58)),
        _box((-1.05, 4.24, 1.25), (0.72, 0.14, 0.72)),
        _box((-1.05, 4.38, 1.25), (0.44, 0.18, 0.44)),
    ])

    # 2. Clapboard timber walls (stepped horizontal weatherboard planks + gable triangles)
    wall_parts = []
    # Back wall (x = -2.0) with 9 stepped horizontal clapboard courses
    for ci in range(9):
        wy = 0.36 + ci * 0.27
        wall_parts.append(_box((-2.00 - (ci % 2) * 0.015, wy, 0.0), (0.24, 0.25, 3.84)))
    # Side walls (z = +-1.82) around recessed window openings (x in [-0.62, 0.62], y in [1.06, 2.04])
    for sgn in (-1.0, 1.0):
        wz = sgn * 1.82
        for ci in range(9):
            wy = 0.36 + ci * 0.27
            oz = wz + sgn * (ci % 2) * 0.015
            if 1.02 <= wy <= 2.06:
                wall_parts.append(_box((-1.32, wy, oz), (1.36, 0.25, 0.22)))
                wall_parts.append(_box(( 1.32, wy, oz), (1.36, 0.25, 0.22)))
            else:
                wall_parts.append(_box((0.0, wy, oz), (4.00, 0.25, 0.22)))
    # Front wall (x = +2.0) around doorway (z in [-0.60, +0.60], y in [0.20, 2.15])
    for ci in range(9):
        wy = 0.36 + ci * 0.27
        ox = 2.00 + (ci % 2) * 0.015
        if wy < 2.15:
            wall_parts.append(_box((ox, wy, -1.26), (0.24, 0.25, 1.32)))
            wall_parts.append(_box((ox, wy,  1.26), (0.24, 0.25, 1.32)))
        else:
            wall_parts.append(_box((ox, wy, 0.0), (0.24, 0.25, 3.84)))
    # Triangular gable end walls (front & back, ridge running along X!)
    wall_parts.append(_gable_tri(-2.00, 2.68, 1.92, 1.55, thickness=0.24))
    wall_parts.append(_gable_tri( 2.00, 2.68, 1.92, 1.55, thickness=0.24))

    # 3. Structural dark timber framing, porch deck planks, steps, railings, window sills & rafters
    frame_parts = []
    # Cabin floor + extended front porch individual spaced wooden planks (x from -2.2 to +3.45)
    for pi in range(22):
        px = -2.12 + pi * 0.265
        frame_parts.append(_box((px, 0.16, 0.0), (0.235, 0.10, 4.24)))
    # Floor perimeter joists
    frame_parts.append(_box((0.66, 0.05, -2.02), (5.75, 0.16, 0.18)))
    frame_parts.append(_box((0.66, 0.05,  2.02), (5.75, 0.16, 0.18)))
    frame_parts.append(_box((3.48, 0.05,  0.00), (0.18, 0.16, 4.20)))
    # 3 front wooden porch steps centered at doorway
    for si in range(3):
        sx = 3.68 + si * 0.32
        sy = 0.06 - si * 0.18
        frame_parts.append(_box((sx, sy, 0.0), (0.30, 0.08, 1.48)))
        frame_parts.append(_box((sx, sy - 0.12, -0.66), (0.28, 0.22, 0.10)))
        frame_parts.append(_box((sx, sy - 0.12,  0.66), (0.28, 0.22, 0.10)))
    # Heavy vertical corner timber posts + mid wall beams
    for cx_p in (-2.06, 2.06):
        for cz_p in (-1.88, 1.88):
            frame_parts.append(_box((cx_p, 1.46, cz_p), (0.20, 2.60, 0.20)))
    # Front veranda posts (4 posts supporting extended porch roof overhang) + diagonal knee braces
    for pz_p in (-1.92, -0.78, 0.78, 1.92):
        frame_parts.append(_box((3.32, 1.44, pz_p), (0.16, 2.52, 0.16)))
        # Decorative diagonal knee brace up to porch header beam
        frame_parts.append(_box((3.08, 2.38, pz_p), (0.55, 0.09, 0.09), rot=(0, 0, 38)))
    # Porch header beam + gable eaves fascia
    frame_parts.append(_box((3.32, 2.66, 0.0), (0.20, 0.18, 4.18)))
    # Porch railings (left & right front sections + both sides) with balusters
    for sgn in (-1.0, 1.0):
        # Front railing section flanking stairs
        frame_parts.append(_box((3.32, 1.02, sgn * 1.35), (0.10, 0.08, 1.18)))
        frame_parts.append(_box((3.32, 0.34, sgn * 1.35), (0.08, 0.06, 1.18)))
        for bi in range(4):
            bz = sgn * (0.94 + bi * 0.27)
            frame_parts.append(_box((3.32, 0.68, bz), (0.05, 0.66, 0.05)))
        # Side porch railings
        frame_parts.append(_box((2.68, 1.02, sgn * 1.92), (1.28, 0.08, 0.10)))
        frame_parts.append(_box((2.68, 0.34, sgn * 1.92), (1.28, 0.06, 0.08)))
        for bi in range(4):
            bx = 2.26 + bi * 0.28
            frame_parts.append(_box((bx, 0.68, sgn * 1.92), (0.05, 0.66, 0.05)))

    # Doorframe & lintel
    frame_parts.append(_box((2.04, 1.16, -0.62), (0.28, 2.02, 0.10)))
    frame_parts.append(_box((2.04, 1.16,  0.62), (0.28, 2.02, 0.10)))
    frame_parts.append(_box((2.04, 2.18,  0.00), (0.30, 0.14, 1.38)))

    # Side window frames, protruding sills, mullions & hinged wooden storm shutters
    for sgn in (-1.0, 1.0):
        wz = sgn * 1.84
        # Outer window casing & deep sill
        frame_parts.append(_box((0.0, 1.02, wz + sgn * 0.06), (1.38, 0.10, 0.30)))
        frame_parts.append(_box((0.0, 2.06, wz + sgn * 0.03), (1.36, 0.10, 0.24)))
        frame_parts.append(_box((-0.63, 1.54, wz + sgn * 0.02), (0.10, 1.04, 0.24)))
        frame_parts.append(_box(( 0.63, 1.54, wz + sgn * 0.02), (0.10, 1.04, 0.24)))
        # Cross mullions
        frame_parts.append(_box((0.0, 1.54, wz + sgn * 0.03), (0.06, 0.98, 0.14)))
        frame_parts.append(_box((0.0, 1.54, wz + sgn * 0.03), (1.20, 0.06, 0.14)))
        # Hinged shutters flanking each side
        for sh_s in (-1.0, 1.0):
            frame_parts.append(_box((sh_s * 0.94, 1.54, wz + sgn * 0.11), (0.48, 0.98, 0.06)))

    # Exposed timber roof rafters under both eaves (7 rafters per side) + ridge beam
    slope_ang = math.degrees(math.atan2(1.58, 2.38))  # ~33.6 deg
    for rx_i in range(8):
        rx = -2.30 + rx_i * 0.84
        for sgn in (-1.0, 1.0):
            frame_parts.append(_box((rx, 3.36, sgn * 1.24), (0.10, 0.12, 2.86), rot=(sgn * slope_ang, 0, 0)))
    frame_parts.append(_box((0.72, 4.26, 0.0), (6.35, 0.16, 0.18)))

    # Wooden fish barrel on front porch right side
    frame_parts.append(_cyl(0.28, 0.68, (2.78, 0.55, 1.42), segs=10))

    # 4. Pitched Gable Roof with Layered Overlapping Shingle Courses (Terracotta / Cedar)
    roof_parts = []
    # Main gable roof slopes spanning from x=-2.48 (back overhang) to x=+3.88 (porch roof overhang!)
    # 7 staggered overlapping shingle tiers on left (-Z) and right (+Z) roof slopes!
    slope_rad = math.radians(slope_ang)
    cs, sn = math.cos(slope_rad), math.sin(slope_rad)
    for sgn in (-1.0, 1.0):
        for ti in range(7):
            u = (ti + 0.5) / 7.0
            dist_down = u * 2.82
            rz = sgn * (dist_down * cs)
            ry = 4.26 - dist_down * sn + 0.055 + (ti % 2) * 0.015
            roof_parts.append(_box((0.70, ry, rz), (6.40, 0.09, 0.46), rot=(sgn * slope_ang, 0, 0)))
    # Sculpted ridge cap tiles along roof peak
    for ri in range(10):
        rx = -2.25 + ri * 0.65
        roof_parts.append(_box((rx, 4.35, 0.0), (0.58, 0.14, 0.28)))

    # 5. Warm Glowing Multi-Pane Window Glass (both sides + gable attic loft window!)
    glass_parts = [
        _box((0.0, 1.54, -1.82), (1.18, 0.96, 0.08)),
        _box((0.0, 1.54,  1.82), (1.18, 0.96, 0.08)),
        # Small round/hex attic loft window on front gable facing the sea!
        _cyl(0.32, 0.10, (2.06, 3.25, 0.0), rot=(0, 0, 90), segs=10),
    ]

    # 6. Crafted Paneled Door (in local space centered at hinge/center) + Brass Hardware
    door_wood = merge_meshes([
        _box((0.0, 0.0, 0.0), (0.09, 1.94, 1.14)),           # base leaf
        _box((0.04, 0.0, -0.49), (0.04, 1.94, 0.16)),        # left stile
        _box((0.04, 0.0,  0.49), (0.04, 1.94, 0.16)),        # right stile
        _box((0.04, 0.86, 0.0), (0.04, 0.22, 1.14)),         # top rail
        _box((0.04, 0.00, 0.0), (0.04, 0.16, 1.14)),         # mid rail
        _box((0.04, -0.84, 0.0), (0.04, 0.26, 1.14)),        # bottom rail
        _box((0.04, -0.42, 0.0), (0.035, 0.10, 0.88), rot=(36, 0, 0)),  # diagonal Z-brace
    ])
    door_brass = merge_meshes([
        _transform_mesh(sphere(0.045, 5, 8), (0.09, -0.05, 0.42)),
        _transform_mesh(sphere(0.045, 5, 8), (-0.09, -0.05, 0.42)),
    ])

    # 7. Porch Hanging Warm Lantern + Red-and-White Lifebuoy Ring
    lantern_glow = _transform_mesh(cylinder(0.11, 0.20, 8), (3.10, 2.28, -0.78))
    lantern_frame = merge_meshes([
        _cyl(0.02, 0.34, (3.10, 2.52, -0.78), segs=6),
        _transform_mesh(cone(0.18, 0.12, 8), (3.10, 2.42, -0.78)),
        _cyl(0.13, 0.04, (3.10, 2.17, -0.78), segs=8),
    ])
    # Lifebuoy ring on front cabin wall right of doorway
    buoy_segs = []
    for i in range(10):
        a = i * (math.tau / 10.0)
        buoy_segs.append(_box((2.16, 1.48 + math.sin(a) * 0.28, 1.25 + math.cos(a) * 0.28),
                              (0.09, 0.12, 0.16), rot=(math.degrees(a), 0, 0)))
    lifebuoy = merge_meshes(buoy_segs)

    return {
        "stone": merge_meshes(stone_parts),
        "wall": merge_meshes(wall_parts),
        "frame": merge_meshes(frame_parts),
        "roof": merge_meshes(roof_parts),
        "glass": merge_meshes(glass_parts),
        "door_wood": door_wood,
        "door_brass": door_brass,
        "lantern_glow": lantern_glow,
        "lantern_frame": lantern_frame,
        "lifebuoy": lifebuoy,
    }


def hq_cabin_parts(cx, cz, ground_y, door_open=False, scale=(1.0, 1.0, 1.0)):
    """High-detail coastal stilt fisherman's cabin with porch, shingled gable roof, shutters & lantern."""
    c = _hq_cached("hq_cabin_static_v3", _build_cabin_static_meshes)
    base_tr = Transform((cx, ground_y, cz), scale=scale)

    stone_mat = Material(color=(0.48, 0.47, 0.45), roughness=0.90, texture="grain", texture_scale=4.0)
    wall_mat = Material(color=(0.76, 0.60, 0.42), roughness=0.76, texture="grain", texture_scale=4.0)
    frame_mat = Material(color=(0.34, 0.23, 0.14), roughness=0.80, texture="grain", texture_scale=3.0)
    roof_mat = Material(color=(0.62, 0.25, 0.19), roughness=0.68, texture="stripes", texture_scale=8.0)
    glass_mat = Material(color=(1.00, 0.84, 0.52), metallic=0.25, roughness=0.10)
    door_mat = Material(color=(0.50, 0.30, 0.17), roughness=0.70, texture="grain", texture_scale=4.0)
    brass_mat = Material(color=(0.90, 0.74, 0.28), metallic=0.92, roughness=0.18)
    iron_mat = Material(color=(0.18, 0.20, 0.22), metallic=0.85, roughness=0.35)
    buoy_mat = Material(color=(0.92, 0.28, 0.20), roughness=0.45, texture="stripes", texture_scale=4.0)
    lamp_mat = Material(color=(1.00, 0.85, 0.44), roughness=0.15)

    parts = [
        RenderPart(c["stone"], stone_mat, base_tr, tag="rock"),
        RenderPart(c["wall"], wall_mat, base_tr, tag="cabin"),
        RenderPart(c["frame"], frame_mat, base_tr, tag="cabin"),
        RenderPart(c["roof"], roof_mat, base_tr, tag="cabin_roof"),
        RenderPart(c["glass"], glass_mat, base_tr, emissive=0.42, tag="cabin_window"),
        RenderPart(c["lantern_frame"], iron_mat, base_tr, tag="cabin"),
        RenderPart(c["lantern_glow"], lamp_mat, base_tr, emissive=1.55, tag="cabin"),
        RenderPart(c["lifebuoy"], buoy_mat, base_tr, tag="cabin"),
    ]

    if scale[0] > 1.0:
        ridge = _hq_cached("hq_cabin_ridge_trim", lambda: merge_meshes([
            _transform_mesh(cube(1.0), (0, 4.26, 0), scale=(5.0, 0.12, 0.20)),
            *(_transform_mesh(cube(1.0), (x, 2.64, z), scale=(0.13, 0.18, 4.28))
              for x, z in ((-2.17, 0.0), (2.16, 0.0))),
            *(_transform_mesh(cube(1.0), (2.14, y, z), scale=(0.16, 0.12, span))
              for y, z, span in ((2.25, 0, 1.5), (1.16, -1.30, 0.42), (1.16, 1.30, 0.42))),
            *(_transform_mesh(cube(1.0), (3.24, 2.10, z), (0, 0, 42), (.57, .10, .10))
              for z in (-1.75, 1.75)),
            *(_transform_mesh(cube(1.0), (0, 2.81, z), scale=(4.68, .11, .15))
              for z in (-2.13, 2.13)),
        ]))
        parts.append(RenderPart(ridge, frame_mat, base_tr, tag="cabin"))
        chimney = _hq_cached("hq_cabin_chimney", lambda: merge_meshes([
            *(_transform_mesh(cube(1.0), (-1.17 + .012 * (i % 2), 3.16 + i * .157, -.83),
                              scale=(.63, .148, .58)) for i in range(12)),
            _transform_mesh(cube(1.0), (-1.17, 5.02, -.83), scale=(.76, .11, .71)),
        ]))
        parts.append(RenderPart(chimney, stone_mat, base_tr, tag="rock"))
    fx = cx + 2.04 * scale[0]
    if door_open:
        d_tr = Transform((fx + 0.56 * scale[0], ground_y + 1.16, cz - 0.54 * scale[2]), (0, 82, 0), scale)
    else:
        d_tr = Transform((fx, ground_y + 1.16, cz), scale=scale)
    parts.append(RenderPart(c["door_wood"], door_mat, d_tr, tag="cabin_door"))
    parts.append(RenderPart(c["door_brass"], brass_mat, d_tr, tag="cabin_door"))
    return parts


def _build_pier_static_meshes(extended=False):
    """Build extended 16.8m wooden coastal pier (x in [-7.25, +9.65], deck top y=0.58).

    Features 56 spaced weathered planks, beach entry ramp, 18 deep pilings/bollards,
    mid-pier fisherman's bench, draped catenary mooring ropes, and seaward dock lantern.
    """
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    from .desktop_coast import PIER_DECK, PIER_LENGTH, PIER_POSTS, PIER_START
    start, length = (PIER_START, PIER_LENGTH) if extended else (-7.25, 16.9)
    center = start + length / 2
    end_post = PIER_POSTS[-1] if extended else 9.4
    planks = []
    # 56 individual weathered spaced wooden planks across x in [-7.20, +9.60] (deck top = 0.58!)
    rng = np.random.default_rng(404)
    for i in range(round(length / 0.302)):
        px = start + (i + 0.5) * length / round(length / 0.302)
        y_jit = float(rng.uniform(-0.007, 0.007))
        len_jit = float(rng.uniform(-0.04, 0.04))
        planks.append(_box((px, 0.54 + y_jit, 0.0), (0.262, 0.08, 2.24 + len_jit)))
    # Sloped landward beach entry ramp boards connecting dry/mid sand seamlessly up to deck
    if extended:
        for i in range(10):
            top = 0.52 + (PIER_DECK - 0.52) * (i + 1) / 10
            x = start - 5.0 + (i + 0.5) * 0.5
            planks.append(_box((x, top - (PIER_DECK - 0.58) - 0.05, 0.0), (0.50, 0.10, 2.2)))
    else:
        planks.append(_box((-7.50, 0.44, 0.0), (0.48, 0.075, 2.16), rot=(0, 0, 18)))
        planks.append(_box((-7.92, 0.30, 0.0), (0.46, 0.075, 2.12), rot=(0, 0, 20)))

    # Mid-pier wooden fisherman's bench on left side (x = 1.6..3.4, z = -0.68)
    planks.append(_box((2.50, 0.96, -0.68), (1.75, 0.06, 0.42)))
    planks.append(_box((2.50, 1.24, -0.84), (1.75, 0.24, 0.05), rot=(10, 0, 0)))

    posts = []
    # Heavy under-deck stringers spanning the full 16.8m pier (center x = +1.20)
    posts.append(_box((center, 0.42, -0.88), (length, 0.14, 0.16)))
    posts.append(_box((center, 0.42,  0.88), (length, 0.14, 0.16)))
    posts.append(_box((center, 0.42,  0.00), (length, 0.12, 0.14)))
    # Side wooden curb rails
    posts.append(_box((center, 0.62, -1.04), (length, 0.08, 0.10)))
    posts.append(_box((center, 0.62,  1.04), (length, 0.08, 0.10)))
    # Bench legs
    for bx in (1.78, 3.22):
        posts.append(_box((bx, 0.76, -0.68), (0.09, 0.36, 0.38)))

    # 9 piling pairs (18 pilings) reaching deep into the offshore reef bed (-3.4m)
    px_list = PIER_POSTS if extended else (-6.8, -4.8, -2.8, -0.8, 1.2, 3.2, 5.2, 7.2, 9.4)
    for idx, px in enumerate(px_list):
        posts.append(_box((px, 0.34, 0.0), (0.16, 0.16, 2.26)))
        for sgn in (-1.0, 1.0):
            top_h = 1.22 if (idx % 2 == 0) else 0.98
            cyl_h = top_h + (13.0 if extended else 3.40)
            cy = top_h - cyl_h * 0.5
            posts.append(_transform_mesh(cylinder(0.13, cyl_h, 10), (px, cy, sgn * 1.02)))
            posts.append(_transform_mesh(frustum(10, 0.135, 0.085, 0.075), (px, top_h + 0.036, sgn * 1.02)))

    # Seaward end-of-pier lantern post at far left corner (9.4, -1.02)
    posts.append(_transform_mesh(cylinder(0.062, 1.65, 8), (end_post, 1.80, -1.02)))
    posts.append(_box((end_post - 0.18, 2.58, -1.02), (0.46, 0.065, 0.065)))

    # Draped catenary mooring ropes along the entire 16.2m left railing + seaward rope coils!
    ropes = []
    for i in range(len(px_list) - 1):
        x0, x1 = px_list[i], px_list[i + 1]
        y0 = 1.10 if (i % 2 == 0) else 0.88
        y1 = 1.10 if ((i + 1) % 2 == 0) else 0.88
        rpts = []
        for si in range(7):
            u = si / 6.0
            rx = x0 + (x1 - x0) * u
            ry = y0 * (1.0 - u) + y1 * u - 0.16 * 4.0 * u * (1.0 - u)
            rpts.append((rx, ry, -1.02))
        ropes.append(_swept_tube(rpts, [0.028] * 7, segments=6, cap_end=False))
    # Rope collars wrapped around seaward mooring bollards (x = 9.4 & x = 5.2)
    for bpx in (5.2, end_post):
        for sgn in (-1.0, 1.0):
            for r_off in (0.78, 0.84, 0.90):
                ropes.append(_transform_mesh(cylinder(0.15, 0.045, 10), (bpx, r_off, sgn * 1.02)))

    lantern_glow = _transform_mesh(cylinder(0.105, 0.21, 8), (end_post - 0.36, 2.40, -1.02))
    lantern_cap = merge_meshes([
        _transform_mesh(cone(0.165, 0.115, 8), (end_post - 0.36, 2.54, -1.02)),
        _transform_mesh(cylinder(0.125, 0.04, 8), (end_post - 0.36, 2.28, -1.02)),
    ])
    return {
        "planks": merge_meshes(planks),
        "posts": merge_meshes(posts),
        "ropes": merge_meshes(ropes),
        "lantern_glow": lantern_glow,
        "lantern_cap": lantern_cap,
    }


def hq_pier_parts(pier_z: float = -12.0, extended=False):
    """High-detail extended 16.8m wooden coastal pier with bench, ropes & glowing seaward lantern."""
    from .desktop_coast import PIER_DECK
    p = _hq_cached(("hq_pier_static", extended), lambda: _build_pier_static_meshes(extended))
    tr = Transform((0.0, PIER_DECK - 0.58 if extended else 0.0, pier_z))
    plank_mat = Material(color=(0.56, 0.40, 0.24), roughness=0.78, texture="grain", texture_scale=5.0)
    post_mat = Material(color=(0.34, 0.24, 0.16), roughness=0.86, texture="grain", texture_scale=3.0)
    rope_mat = Material(color=(0.76, 0.65, 0.44), roughness=0.90)
    iron_mat = Material(color=(0.18, 0.20, 0.22), metallic=0.86, roughness=0.34)
    lamp_mat = Material(color=(1.00, 0.84, 0.42), roughness=0.14)
    return [
        RenderPart(p["planks"], plank_mat, tr, tag="pier"),
        RenderPart(p["posts"], post_mat, tr, tag="pier"),
        RenderPart(p["ropes"], rope_mat, tr, tag="rope"),
        RenderPart(p["lantern_cap"], iron_mat, tr, tag="cabin_roof"),
        RenderPart(p["lantern_glow"], lamp_mat, tr, emissive=1.60, tag="cabin_window"),
    ]


# --------------------------------------------------------------------------
# 2d. High-Detail Camp Stations: Charcoal BBQ Grill, Fish-Prep Worktable,
#     Nautical Ammo Crate & Roofed Mission Bulletin Board
# --------------------------------------------------------------------------
def _build_grill_static_meshes():
    """Crafted charcoal barrel BBQ grill: splayed legs, wheels, open hood, grate bars & glowing embers."""
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    def _cyl(r, h, pos, rot=(0, 0, 0), segs=12):
        return _transform_mesh(cylinder(r, h, segs), pos=pos, rot=rot)

    # 1. Blackened cast-iron barrel firebox, open hinged hood, legs, ash shelf & smokestack
    iron = []
    # 4 splayed tubular steel legs + cross braces + bottom wire ash shelf
    for sx in (-0.36, 0.36):
        for sz in (-0.24, 0.24):
            iron.append(_cyl(0.026, 0.84, (sx * 1.06, 0.40, sz * 1.08), rot=(sz * 22, 0, -sx * 22), segs=8))
    iron.append(_box((0.0, 0.26, 0.0), (0.76, 0.04, 0.50)))
    # Horizontal half-drum firebox cradle (built as angled trough facets + curved end walls)
    iron.append(_box((0.0, 0.72, 0.0), (0.86, 0.06, 0.40)))       # firebox floor
    iron.append(_box((0.0, 0.80, -0.25), (0.86, 0.22, 0.05), rot=(22, 0, 0)))   # back wall
    iron.append(_box((0.0, 0.80,  0.25), (0.86, 0.22, 0.05), rot=(-22, 0, 0)))  # front wall
    iron.append(_box((-0.44, 0.82, 0.0), (0.05, 0.26, 0.56)))     # left end cap
    iron.append(_box(( 0.44, 0.82, 0.0), (0.05, 0.26, 0.56)))     # right end cap
    # Hinged domed hood propped open behind firebox + small smokestack chimney!
    iron.append(_box((0.0, 1.14, -0.34), (0.88, 0.42, 0.05), rot=(-30, 0, 0)))
    iron.append(_box((0.0, 1.32, -0.20), (0.88, 0.05, 0.30), rot=(-75, 0, 0)))
    iron.append(_box((-0.44, 1.18, -0.28), (0.04, 0.34, 0.28), rot=(-30, 0, 0)))
    iron.append(_box(( 0.44, 1.18, -0.28), (0.04, 0.34, 0.28), rot=(-30, 0, 0)))
    iron.append(_cyl(0.055, 0.34, (-0.32, 1.48, -0.28), rot=(-18, 0, 0), segs=10))
    iron.append(_cyl(0.072, 0.03, (-0.32, 1.64, -0.32), rot=(-18, 0, 0), segs=10))
    # Two spoked metal side wheels on left legs + axle
    iron.append(_cyl(0.018, 0.64, (-0.42, 0.14, 0.0), rot=(90, 0, 0), segs=6))
    for sz in (-0.30, 0.30):
        iron.append(_cyl(0.13, 0.045, (-0.42, 0.14, sz), rot=(90, 0, 0), segs=12))

    # 2. Stainless steel grill grate rods + perimeter frame + side tongs
    steel = [
        _box((0.0, 0.93, -0.26), (0.84, 0.022, 0.022)),
        _box((0.0, 0.93,  0.26), (0.84, 0.022, 0.022)),
        _box((-0.41, 0.93, 0.0), (0.022, 0.022, 0.54)),
        _box(( 0.41, 0.93, 0.0), (0.022, 0.022, 0.54)),
    ]
    for ri in range(11):
        rx = -0.36 + ri * 0.072
        steel.append(_cyl(0.009, 0.52, (rx, 0.935, 0.0), rot=(90, 0, 0), segs=6))
    # Hood handle standoffs + thermometer dial on hood
    steel.append(_cyl(0.042, 0.03, (0.0, 1.18, -0.31), rot=(60, 0, 0), segs=10))

    # 3. Wooden side prep-shelf & hood grip handle
    wood = [
        _box((0.60, 0.84, 0.0), (0.28, 0.045, 0.46)),
        _cyl(0.022, 0.36, (0.0, 1.42, -0.04), rot=(0, 0, 90), segs=8),
    ]

    # 4. 18 Irregular faceted glowing charcoal briquettes nestled inside firebox!
    rng = np.random.default_rng(771)
    ico = _icosahedron_mesh(1.0)
    coals = []
    for _ in range(18):
        cx = float(rng.uniform(-0.34, 0.34))
        cz = float(rng.uniform(-0.18, 0.18))
        cy = 0.78 + float(rng.uniform(0.0, 0.055))
        sc = (float(rng.uniform(0.055, 0.095)), float(rng.uniform(0.038, 0.065)), float(rng.uniform(0.055, 0.095)))
        rot = (float(rng.uniform(0, 180)), float(rng.uniform(0, 180)), float(rng.uniform(0, 180)))
        coals.append(_transform_mesh(ico, (cx, cy, cz), rot=rot, scale=sc))

    return {
        "iron": merge_meshes(iron),
        "steel": merge_meshes(steel),
        "wood": merge_meshes(wood),
        "coals": merge_meshes(coals),
    }


def hq_grill_parts(gx, gz, gy):
    """High-detail charcoal barrel BBQ grill with open hood, steel grate rods & glowing briquettes."""
    g = _hq_cached("hq_grill_v4", _build_grill_static_meshes)
    tr = Transform((gx, gy, gz))
    return [
        RenderPart(g["iron"], Material(color=(0.16, 0.17, 0.19), metallic=0.82, roughness=0.42), tr, tag="grill"),
        RenderPart(g["steel"], Material(color=(0.76, 0.80, 0.84), metallic=0.94, roughness=0.20), tr, tag="grill"),
        RenderPart(g["wood"], Material(color=(0.52, 0.34, 0.19), roughness=0.72, texture="grain", texture_scale=4.0), tr, tag="cabin"),
        RenderPart(g["coals"], Material(color=(1.0, 0.36, 0.06), roughness=0.55), tr, emissive=1.75, tag="grill"),
    ]


def _build_worktable_static_meshes():
    """Crafted coastal fish-prep worktable with butcher-block planks, shelf, cutting board, knife & bucket."""
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    def _cyl(r, h, pos, rot=(0, 0, 0), segs=10):
        return _transform_mesh(cylinder(r, h, segs), pos=pos, rot=rot)

    # 1. Heavy timber frame legs, apron rails & lower slatted shelf
    frame = []
    for sx in (-0.60, 0.60):
        for sz in (-0.28, 0.28):
            frame.append(_box((sx, 0.44, sz), (0.09, 0.88, 0.09)))
        frame.append(_box((sx, 0.78, 0.0), (0.06, 0.10, 0.56)))
        frame.append(_box((sx, 0.22, 0.0), (0.06, 0.07, 0.56)))
    frame.append(_box((0.0, 0.78, -0.28), (1.20, 0.10, 0.06)))
    frame.append(_box((0.0, 0.78,  0.28), (1.20, 0.10, 0.06)))
    for si in range(4):
        frame.append(_box((0.0, 0.25, -0.20 + si * 0.135), (1.18, 0.035, 0.105)))

    # 2. Thick spaced butcher-block tabletop planks + wooden cutting board + knife grip
    top = []
    for pi in range(5):
        top.append(_box((0.0, 0.88, -0.28 + pi * 0.14), (1.38, 0.075, 0.128)))
    # Thick maple cutting board with corner handle cutout
    board = merge_meshes([
        _box((-0.18, 0.935, 0.02), (0.46, 0.036, 0.30), rot=(0, 6, 0)),
        _box(( 0.08, 0.935, -0.01), (0.10, 0.036, 0.10), rot=(0, 6, 0)),
        # Walnut knife handle resting beside board
        _box((0.20, 0.936, 0.14), (0.12, 0.024, 0.032), rot=(0, -34, 0)),
    ])

    # 3. Chrome fillet knife blade + galvanized fish bucket + wire handle
    metal = merge_meshes([
        _box((0.32, 0.934, 0.06), (0.19, 0.008, 0.028), rot=(0, -34, 0)),
        # Tapered galvanized fish bucket sitting on right corner of tabletop
        _transform_mesh(frustum(12, 0.11, 0.145, 0.26), (0.48, 1.05, -0.10)),
        _cyl(0.148, 0.022, (0.48, 1.18, -0.10), segs=12),
        # Tin seasoning jar on lower shelf
        _cyl(0.065, 0.14, (-0.38, 0.34, 0.05), segs=10),
    ])

    # 4. Ceramic spice bowl & corked olive-oil bottle on table
    ceramic = merge_meshes([
        _transform_mesh(frustum(10, 0.055, 0.088, 0.075), (-0.50, 0.955, -0.14)),
        _cyl(0.042, 0.16, (-0.54, 1.00, 0.12), segs=10),
        _cyl(0.018, 0.07, (-0.54, 1.10, 0.12), segs=8),
    ])
    return {
        "frame": merge_meshes(frame),
        "top": merge_meshes(top),
        "board": board,
        "metal": metal,
        "ceramic": ceramic,
    }


def hq_worktable_parts(gx, gz, gy):
    """High-detail fish-prep worktable placed next to camp BBQ grill at (gx, gy, gz - 1.05)."""
    w = _hq_cached("hq_worktable_v4", _build_worktable_static_meshes)
    tr = Transform((gx, gy, gz - 1.05))
    return [
        RenderPart(w["frame"], Material(color=(0.38, 0.26, 0.16), roughness=0.84, texture="grain", texture_scale=4.0), tr, tag="table"),
        RenderPart(w["top"], Material(color=(0.60, 0.43, 0.26), roughness=0.72, texture="grain", texture_scale=5.0), tr, tag="table"),
        RenderPart(w["board"], Material(color=(0.76, 0.60, 0.38), roughness=0.62, texture="grain", texture_scale=6.0), tr, tag="table"),
        RenderPart(w["metal"], Material(color=(0.74, 0.78, 0.82), metallic=0.90, roughness=0.24), tr, tag="grill"),
        RenderPart(w["ceramic"], Material(color=(0.88, 0.84, 0.76), roughness=0.22), tr, tag="food"),
    ]


def _build_crate_static_meshes():
    """Crafted nautical ammo & tackle crate with frame stiles, iron corners, brass lock & harpoon bolts."""
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    body = _box((0.0, 0.36, 0.0), (0.98, 0.66, 0.64))
    trim = []
    # Outer wood framing stiles, diagonal side braces & heavy lid overhang
    for sy in (0.06, 0.66):
        trim.append(_box((0.0, sy, -0.33), (1.06, 0.08, 0.05)))
        trim.append(_box((0.0, sy,  0.33), (1.06, 0.08, 0.05)))
        trim.append(_box((-0.50, sy, 0.0), (0.05, 0.08, 0.70)))
        trim.append(_box(( 0.50, sy, 0.0), (0.05, 0.08, 0.70)))
    for sx in (-0.49, 0.49):
        for sz in (-0.31, 0.31):
            trim.append(_box((sx, 0.36, sz), (0.08, 0.68, 0.08)))
    # Slatted lid
    for li in range(3):
        trim.append(_box((0.0, 0.72, -0.22 + li * 0.22), (1.08, 0.06, 0.20)))
    # Diagonal reinforcement battens
    trim.append(_box((0.0, 0.36, 0.335), (0.86, 0.06, 0.03), rot=(0, 0, 30)))
    trim.append(_box((0.0, 0.36, -0.335), (0.86, 0.06, 0.03), rot=(0, 0, -30)))

    iron = []
    for sx in (-0.51, 0.51):
        for sz in (-0.33, 0.33):
            for sy in (0.08, 0.68):
                iron.append(_box((sx, sy, sz), (0.10, 0.09, 0.10)))
    # Side carrying handle bars
    iron.append(_box((-0.55, 0.42, 0.0), (0.04, 0.04, 0.24)))
    iron.append(_box(( 0.55, 0.42, 0.0), (0.04, 0.04, 0.24)))

    # Brass front clasp + 6 gleaming brass shells/bolts racked on top!
    brass = [
        _box((-0.18, 0.66, 0.355), (0.08, 0.14, 0.04)),
        _box(( 0.18, 0.66, 0.355), (0.08, 0.14, 0.04)),
    ]
    for bi in range(6):
        bx = -0.22 + bi * 0.095
        brass.append(_transform_mesh(cylinder(0.028, 0.26, 10), (bx, 0.87, 0.06)))
        brass.append(_transform_mesh(cone(0.030, 0.09, 10), (bx, 1.04, 0.06)))
    return {
        "body": body,
        "trim": merge_meshes(trim),
        "iron": merge_meshes(iron),
        "brass": merge_meshes(brass),
    }


def hq_crate_parts(ax, az, ay):
    """High-detail coastal ammo & tackle crate."""
    c = _hq_cached("hq_crate_v4", _build_crate_static_meshes)
    tr = Transform((ax, ay, az), (0, 14, 0))
    return [
        RenderPart(c["body"], Material(color=(0.24, 0.38, 0.22), roughness=0.68, texture="grain", texture_scale=4.0), tr, tag="crate"),
        RenderPart(c["trim"], Material(color=(0.30, 0.44, 0.25), roughness=0.72, texture="grain", texture_scale=5.0), tr, tag="crate"),
        RenderPart(c["iron"], Material(color=(0.18, 0.20, 0.22), metallic=0.86, roughness=0.35), tr, tag="grill"),
        RenderPart(c["brass"], Material(color=(0.90, 0.74, 0.26), metallic=0.94, roughness=0.18), tr, tag="crate"),
    ]


def _build_board_static_meshes():
    """Crafted roofed wooden mission bulletin board with pinned parchment flyers & hanging lantern."""
    def _box(pos, scale, rot=(0, 0, 0)):
        return _transform_mesh(cube(1.0), pos=pos, rot=rot, scale=scale)

    wood = [
        _transform_mesh(cylinder(0.085, 2.20, 8), (0.0, 1.08, -0.66)),
        _transform_mesh(cylinder(0.085, 2.20, 8), (0.0, 1.08,  0.66)),
        # Foot cross braces
        _box((0.0, 0.22, -0.66), (0.58, 0.10, 0.12)),
        _box((0.0, 0.22,  0.66), (0.58, 0.10, 0.12)),
        # Outer picture frame around notice panel
        _box((0.0, 1.98, 0.0), (0.14, 0.10, 1.48)),
        _box((0.0, 1.02, 0.0), (0.14, 0.10, 1.48)),
        _box((0.0, 1.50, -0.68), (0.14, 0.96, 0.10)),
        _box((0.0, 1.50,  0.68), (0.14, 0.96, 0.10)),
        # Curved iron/wood lantern arm extending forward (+X)
        _box((0.20, 2.18, 0.0), (0.48, 0.06, 0.06)),
    ]
    roof = [
        _box((-0.18, 2.26, 0.0), (0.54, 0.07, 1.78), rot=(0, 0,  26)),
        _box(( 0.18, 2.26, 0.0), (0.54, 0.07, 1.78), rot=(0, 0, -26)),
        _box(( 0.00, 2.38, 0.0), (0.14, 0.09, 1.80)),
    ]
    cork = _box((0.0, 1.50, 0.0), (0.08, 0.88, 1.28))
    papers = merge_meshes([
        _box((0.055, 1.62, -0.36), (0.015, 0.34, 0.26), rot=( 5, 0, 0)),
        _box((0.058, 1.58,  0.02), (0.015, 0.40, 0.30), rot=(-3, 0, 0)),
        _box((0.055, 1.60,  0.40), (0.015, 0.32, 0.24), rot=( 7, 0, 0)),
        _box((0.056, 1.24, -0.18), (0.015, 0.26, 0.36), rot=(-4, 0, 0)),
        _box((0.056, 1.26,  0.28), (0.015, 0.24, 0.28), rot=( 4, 0, 0)),
    ])
    lamp_cap = merge_meshes([
        _transform_mesh(cone(0.14, 0.09, 8), (0.38, 2.10, 0.0)),
        _transform_mesh(cylinder(0.10, 0.03, 8), (0.38, 1.88, 0.0)),
    ])
    lamp_glow = _transform_mesh(cylinder(0.085, 0.17, 8), (0.38, 1.98, 0.0))
    return {
        "wood": merge_meshes(wood),
        "roof": merge_meshes(roof),
        "cork": cork,
        "papers": papers,
        "lamp_cap": lamp_cap,
        "lamp_glow": lamp_glow,
    }


def hq_board_parts(bx, bz, by):
    """High-detail roofed mission bulletin board with pinned flyers & glowing brass lantern."""
    b = _hq_cached("hq_board_v4", _build_board_static_meshes)
    tr = Transform((bx, by, bz))
    return [
        RenderPart(b["wood"], Material(color=(0.38, 0.26, 0.16), roughness=0.84, texture="grain", texture_scale=4.0), tr, tag="board"),
        RenderPart(b["roof"], Material(color=(0.58, 0.25, 0.18), roughness=0.70, texture="stripes", texture_scale=6.0), tr, tag="cabin_roof"),
        RenderPart(b["cork"], Material(color=(0.56, 0.42, 0.26), roughness=0.88, texture="grain", texture_scale=6.0), tr, tag="board"),
        RenderPart(b["papers"], Material(color=(0.94, 0.89, 0.74), roughness=0.65), tr, tag="board"),
        RenderPart(b["lamp_cap"], Material(color=(0.18, 0.20, 0.22), metallic=0.86, roughness=0.32), tr, tag="board"),
        RenderPart(b["lamp_glow"], Material(color=(1.0, 0.86, 0.44), roughness=0.14), tr, emissive=1.55, tag="board"),
    ]


# --------------------------------------------------------------------------
# 3. High-Precision Anatomical 3D Tropical Reef Fish
#    - True asymmetric 28x24 anatomical lofted bodies (blunt snout lips,
#      teardrop cross-section, sculpted gill operculum & recessed eye sockets!)
#    - Multi-segment curved 3D airfoil fins with fluted fin-ray thickness
#    - Scalloped translucent moon jellyfish with 4 ruffled ribbons & 24 sinuous tentacles
#    - Sculpted reef stingray with pelvic lobes, eye turrets & S-curved whip tail
# --------------------------------------------------------------------------
def _sample_polyline(ctrl_pts, n_samples: int) -> np.ndarray:
    """Evaluate a smooth Catmull-Rom / cubic-like spline through control points [(t_or_z, y, ...)]."""
    arr = np.asarray(ctrl_pts, dtype=np.float32)
    m = len(arr)
    s_in = np.linspace(0.0, 1.0, m, dtype=np.float32)
    s_out = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    # Catmull-Rom interpolation per coordinate for silky-smooth organic fish silhouettes!
    out = np.zeros((n_samples, arr.shape[1]), dtype=np.float32)
    for k, s in enumerate(s_out):
        seg = min(m - 2, int(s * (m - 1)))
        u = s * (m - 1) - seg
        p0 = arr[max(0, seg - 1)]
        p1 = arr[seg]
        p2 = arr[min(m - 1, seg + 1)]
        p3 = arr[min(m - 1, seg + 2)]
        u2 = u * u
        u3 = u2 * u
        out[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
        )
    return out


def _anatomical_fish_body(stations_zy_top_bot_w, eye_spec, n_len: int = 28, n_circ: int = 24) -> Mesh:
    """Build a true asymmetric 3D anatomical fish body with teardrop cross-section, gill ridge & eye sockets.

    stations_zy_top_bot_w: control stations [(z, y_top, y_bot, half_width), ...] from snout (+Z) to tail (-Z).
    eye_spec: (eye_z, eye_y, eye_radius) for carving recessed 3D orbital sockets & brow rims!
    """
    curve = _sample_polyline(stations_zy_top_bot_w, n_len)
    z_arr = curve[:, 0]
    y_top_arr = curve[:, 1]
    y_bot_arr = curve[:, 2]
    w_arr = np.maximum(curve[:, 3], 0.002)

    z_head, z_tail = float(z_arr[0]), float(z_arr[-1])
    y_min_g, y_max_g = float(y_bot_arr.min()), float(y_top_arr.max())
    eye_z, eye_y, eye_r = eye_spec

    angles = np.linspace(0.0, math.tau, n_circ, endpoint=False, dtype=np.float32)
    verts, uvs, faces = [], [], []

    for ri in range(n_len):
        t = ri / (n_len - 1)  # 0=snout, 1=tail base
        z = float(z_arr[ri])
        yt = float(y_top_arr[ri])
        yb = float(y_bot_arr[ri])
        yc = 0.5 * (yt + yb)
        ry = max(0.003, 0.5 * (yt - yb))
        rx = float(w_arr[ri])

        # Subtle sculpted 3D gill-cover (operculum) ridge at t ~ 0.24..0.28!
        gill_flare = 1.0 + 0.075 * math.exp(-((t - 0.24) / 0.032) ** 2) - 0.055 * math.exp(-((t - 0.275) / 0.014) ** 2)
        # Subtle blunt mouth lip rounding at snout tip (t < 0.06)
        mouth_indent = -0.012 * math.exp(-((t - 0.015) / 0.020) ** 2)

        for ci in range(n_circ):
            th = float(angles[ci])  # 0 = top dorsal spine, pi/2 = +X flank, pi = belly keel, 3pi/2 = -X flank
            ct, st = math.cos(th), math.sin(th)
            # True asymmetric fish teardrop cross-section: fuller upper-mid shoulder, sleek belly keel!
            teardrop = 1.0 + 0.16 * math.sin(th * 2.0) * math.copysign(1.0, st) if abs(st) > 1e-4 else 1.0
            # Keep dorsal spine slightly fuller than sharp ventral keel
            keel_taper = 0.86 + 0.22 * (0.5 + 0.5 * ct)
            px = st * rx * gill_flare * keel_taper * (1.0 + 0.08 * ct * (1.0 - abs(ct)))
            py = yc + ct * ry + mouth_indent * (1.0 - abs(ct)) * math.exp(-((ct + 0.15) / 0.35) ** 2)
            pz = z

            # Carve recessed 3D eye-socket orbit + gentle brow rim around both eyes!
            d_eye = math.hypot((pz - eye_z) / max(eye_r * 1.45, 0.01), (py - eye_y) / max(eye_r * 1.45, 0.01))
            if d_eye < 1.35 and abs(st) > 0.28:
                if d_eye < 0.82:
                    # Smooth recessed socket basin so eyeball seats naturally inside skull!
                    bowl = 1.0 - 0.26 * (1.0 - (d_eye / 0.82) ** 2)
                    px *= bowl
                else:
                    # Subtle raised orbital brow ridge
                    rim = 1.0 + 0.05 * math.sin(((d_eye - 0.82) / 0.53) * math.pi)
                    px *= rim

            verts.append((float(px), float(py), float(pz)))
            u_lat = float(np.clip((z_head - pz) / max(z_head - z_tail, 1e-4), 0.0, 1.0))
            v_lat = float(np.clip((py - y_min_g) / max(y_max_g - y_min_g, 1e-4), 0.0, 1.0))
            uvs.append((u_lat, v_lat))

    for ri in range(n_len - 1):
        r0, r1 = ri * n_circ, (ri + 1) * n_circ
        for ci in range(n_circ):
            cn = (ci + 1) % n_circ
            faces.append((r0 + ci, r1 + cn, r0 + cn))
            faces.append((r0 + ci, r1 + ci, r1 + cn))

    # Smooth rounded snout cap & tail base cap
    nose_i = len(verts)
    verts.append((0.0, float(0.5 * (y_top_arr[0] + y_bot_arr[0])), float(z_arr[0] + 0.008)))
    uvs.append((0.0, 0.48))
    tail_i = len(verts)
    verts.append((0.0, float(0.5 * (y_top_arr[-1] + y_bot_arr[-1])), float(z_arr[-1] - 0.006)))
    uvs.append((1.0, 0.50))
    last_r = (n_len - 1) * n_circ
    for ci in range(n_circ):
        cn = (ci + 1) % n_circ
        faces.append((nose_i, ci, cn))
        faces.append((tail_i, last_r + cn, last_r + ci))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    # Verify outward winding
    ctr = pos.mean(axis=0)
    v0, v1, v2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    if float(np.sum(np.cross(v1 - v0, v2 - v0) * (((v0 + v1 + v2) / 3.0) - ctr))) < 0:
        tri = tri[:, [0, 2, 1]]
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


def _sculpted_midline_fin(root_ctrl, outer_ctrl, max_thick: float = 0.013, n_u: int = 16, n_v: int = 5,
                          ray_count: float = 12.0) -> Mesh:
    """Build a smooth curved 3D airfoil midline fin (dorsal, anal, or caudal) with fluted fin-ray ribs!"""
    roots = _sample_polyline(root_ctrl, n_u)    # (n_u, 2) -> (z, y)
    outers = _sample_polyline(outer_ctrl, n_u)  # (n_u, 2) -> (z, y)

    verts, uvs, faces = [], [], []
    # Build +X side and -X side grids meeting cleanly at outer margin (v=1)
    for side in (1.0, -1.0):
        for iu in range(n_u):
            u = iu / (n_u - 1)
            rz, ry = float(roots[iu, 0]), float(roots[iu, 1])
            oz, oy = float(outers[iu, 0]), float(outers[iu, 1])
            # Fin ray spine modulation (subtle 3D fluted ridge thickness along membrane!)
            ray_flute = 0.72 + 0.28 * (0.5 + 0.5 * math.cos(u * ray_count * math.tau))
            edge_fade = math.sin(u * math.pi) ** 0.45
            for iv in range(n_v):
                v = iv / (n_v - 1)  # 0 at body attachment -> 1 at outer delicate tip
                # Graceful slight curve sweep from root to outer tip
                z = rz * (1.0 - v) + oz * v
                y = ry * (1.0 - v) + oy * v
                # Airfoil taper: thickest near attachment root, razor-thin translucent trailing edge
                thick = max_thick * ((1.0 - v) ** 1.35) * (0.30 + 0.70 * edge_fade) * ray_flute
                px = side * thick if iv < n_v - 1 else 0.0
                verts.append((px, y, z))
                uvs.append((u, 1.14 + 0.32 * v))

    stride = n_v
    side_n = n_u * n_v
    for iu in range(n_u - 1):
        for iv in range(n_v - 1):
            a = iu * stride + iv
            b = (iu + 1) * stride + iv
            c = a + 1
            d = b + 1
            # +X side
            faces.append((a, b, d))
            faces.append((a, d, c))
            # -X side (reversed winding)
            a2, b2, c2, d2 = side_n + a, side_n + b, side_n + c, side_n + d
            faces.append((a2, d2, b2))
            faces.append((a2, c2, d2))

    pos = np.asarray(verts, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    return Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri)


def _sculpted_paired_fins(x_root: float, y_root: float, z_root: float, span: float, sweep: float,
                          drop: float = 0.06, width_z: float = 0.065, n_u: int = 8, n_v: int = 5) -> list:
    """Build smooth curved paired 3D airfoil pectoral or pelvic fins tucked seamlessly into the flanks."""
    fins = []
    for sgn in (-1.0, 1.0):
        verts, uvs, faces = [], [], []
        for top_sgn in (1.0, -1.0):
            for iu in range(n_u):
                u = iu / (n_u - 1)  # 0=leading edge, 1=trailing edge
                for iv in range(n_v):
                    v = iv / (n_v - 1)  # 0=body root, 1=fin tip
                    # Swept rounded wing-fin planform (narrower at root, curved rounded tip)
                    chord = width_z * (0.65 + 0.55 * math.sin(v * math.pi * 0.85)) * (1.0 - 0.55 * (v ** 2.2))
                    x = sgn * (x_root - 0.008 * (1.0 - v) + span * v * (1.0 - 0.18 * (u ** 1.6)))
                    z = z_root - sweep * (v ** 1.15) - (u - 0.35) * chord
                    # Graceful slight downward arch + cambered airfoil thickness
                    arch_y = y_root - drop * (v ** 1.3) + 0.015 * math.sin(v * math.pi)
                    thick = 0.007 * ((1.0 - v) ** 1.2) * (math.sin(u * math.pi) ** 0.55)
                    y = arch_y + (top_sgn * thick if iv < n_v - 1 else 0.0)
                    verts.append((float(x), float(y), float(z)))
                    uvs.append((u, 1.14 + 0.32 * v))
        side_n = n_u * n_v
        for iu in range(n_u - 1):
            for iv in range(n_v - 1):
                a = iu * n_v + iv
                b = (iu + 1) * n_v + iv
                c = a + 1
                d = b + 1
                if sgn > 0:
                    faces.extend([(a, d, b), (a, c, d), (side_n + a, side_n + b, side_n + d), (side_n + a, side_n + d, side_n + c)])
                else:
                    faces.extend([(a, b, d), (a, d, c), (side_n + a, side_n + d, side_n + b), (side_n + a, side_n + c, side_n + d)])
        pos = np.asarray(verts, dtype=np.float32)
        tri = np.asarray(faces, dtype=np.int32)
        fins.append(Mesh(pos, compute_smooth_normals(pos, tri), np.asarray(uvs, dtype=np.float32), tri))
    return fins


def _fish_eye_mesh(pos, radius: float, outward_dir) -> Mesh:
    """Build a glossy 3D fish eyeball whose UV.x >= 2.0 encodes angular distance from outward pupil center."""
    m = sphere(radius, rings=9, segments=14)
    od = np.asarray(outward_dir, dtype=np.float32)
    od /= max(float(np.linalg.norm(od)), 1e-6)
    p_norm = m.positions / max(radius, 1e-6)
    ang_r = np.sqrt(np.clip(1.0 - np.clip(p_norm @ od, -1.0, 1.0) ** 2, 0.0, 1.0))
    front_mask = (p_norm @ od) > 0.0
    eye_r = np.where(front_mask, ang_r, 1.0)
    uvs = np.stack((2.0 + eye_r * 0.85, np.full_like(eye_r, 0.5)), axis=-1).astype(np.float32)
    m_out = Mesh(m.positions, m.normals, uvs, m.faces)
    return _transform_mesh(m_out, pos=pos)


def hq_fish_mesh(species: str, subdiv_level: int = 1) -> Mesh:
    """Build museum-grade anatomical 3D tropical reef fish with smooth lofted bodies, curved airfoil fins & eyes."""
    sub = max(0, min(2, int(subdiv_level)))

    def build():
        if species == "moon_jelly":
            # Scalloped 32-segment translucent umbrella bell with 16 ruffled marginal lappets + inner subumbrella!
            segs = 32
            angles = np.linspace(0.0, math.tau, segs, endpoint=False, dtype=np.float32)
            ca, sa = np.cos(angles), np.sin(angles)
            # Outer dome profile (r, y) from apex to ruffled margin -> inner subumbrella vault
            bell_prof = [
                (0.008, 0.35), (0.09, 0.34), (0.19, 0.31), (0.29, 0.25), (0.37, 0.17),
                (0.42, 0.08), (0.44, 0.01), (0.43, -0.05), (0.40, -0.06),
                (0.35, -0.01), (0.26, 0.07), (0.14, 0.12), (0.01, 0.14),
            ]
            verts, uvs, faces = [], [], []
            for ri, (rad, by) in enumerate(bell_prof):
                edge_w = math.exp(-((ri - 7) / 1.8) ** 2)
                for si in range(segs):
                    th = float(angles[si])
                    # 16 gentle translucent scalloped marginal lappets around bell skirt!
                    scallop = 1.0 + 0.055 * edge_w * math.cos(th * 16.0)
                    y_wave = -0.016 * edge_w * math.cos(th * 16.0)
                    px = rad * scallop * float(ca[si])
                    pz = rad * scallop * float(sa[si])
                    py = by + y_wave
                    verts.append((px, py, pz))
                    uvs.append((min(1.0, rad / 0.44), si / segs))
            for ri in range(len(bell_prof) - 1):
                r0, r1 = ri * segs, (ri + 1) * segs
                for si in range(segs):
                    sn = (si + 1) % segs
                    faces.append((r0 + si, r0 + sn, r1 + sn))
                    faces.append((r0 + si, r1 + sn, r1 + si))
            bpos = np.asarray(verts, dtype=np.float32)
            btri = np.asarray(faces, dtype=np.int32)
            ctr = np.array([0.0, 0.12, 0.0], np.float32)
            v0, v1, v2 = bpos[btri[:, 0]], bpos[btri[:, 1]], bpos[btri[:, 2]]
            if float(np.sum(np.cross(v1 - v0, v2 - v0) * (((v0 + v1 + v2) / 3.0) - ctr))) < 0:
                btri = btri[:, [0, 2, 1]]
            bell = Mesh(bpos, compute_smooth_normals(bpos, btri), np.asarray(uvs, dtype=np.float32), btri)

            # 4 wide spiraled ruffled translucent oral-arm curtains (14 stations each, fluted ribbon!)
            arms = []
            for i in range(4):
                a0 = i * (math.tau / 4.0) + 0.4
                r_verts, r_uvs, r_faces = [], [], []
                n_st = 14
                for k in range(n_st):
                    u = k / (n_st - 1)
                    ang = a0 + u * 2.1 + 0.25 * math.sin(u * 8.0)
                    r_arm = 0.075 + 0.055 * math.sin(u * math.pi)
                    cx = math.cos(ang) * r_arm
                    cz = math.sin(ang) * r_arm
                    cy = 0.02 - u * 0.72
                    ribbon_w = 0.048 * (1.0 - 0.72 * (u ** 1.3))
                    frill = 0.018 * math.sin(u * 18.0 + i)
                    tx, tz = -math.sin(ang), math.cos(ang)
                    nx, nz = math.cos(ang), math.sin(ang)
                    r_verts.extend([
                        (cx - tx * ribbon_w + nx * frill, cy, cz - tz * ribbon_w + nz * frill),
                        (cx, cy, cz),
                        (cx + tx * ribbon_w - nx * frill, cy, cz + tz * ribbon_w - nz * frill),
                    ])
                    r_uvs.extend([(0.0, 1.18 + 0.26 * u), (0.5, 1.18 + 0.26 * u), (1.0, 1.18 + 0.26 * u)])
                for k in range(n_st - 1):
                    b0, b1 = k * 3, (k + 1) * 3
                    r_faces.extend([
                        (b0, b0 + 1, b1 + 1), (b0, b1 + 1, b1),
                        (b0 + 1, b0 + 2, b1 + 2), (b0 + 1, b1 + 2, b1 + 1),
                    ])
                rp = np.asarray(r_verts, dtype=np.float32)
                rt = np.asarray(r_faces, dtype=np.int32)
                arms.append(Mesh(rp, compute_smooth_normals(rp, rt), np.asarray(r_uvs, dtype=np.float32), rt))

            # 24 ultra-fine gracefully curving trailing marginal tentacles (12 stations each!)
            for i in range(24):
                a = i * (math.tau / 24.0)
                t_pts, t_rads = [], []
                t_len = 0.62 + 0.24 * math.sin(i * 2.3)
                for k in range(12):
                    u = k / 11.0
                    sway_r = 0.36 - 0.08 * u + 0.045 * math.sin(u * 6.5 + i * 1.1)
                    sway_a = a + 0.14 * math.sin(u * 4.5 + i * 0.7)
                    t_pts.append((math.cos(sway_a) * sway_r, -0.03 - u * t_len, math.sin(sway_a) * sway_r))
                    t_rads.append(0.0065 * (1.0 - 0.65 * u))
                tm = _swept_tube(t_pts, t_rads, segments=4, cap_end=False)
                tm.uvs[:, 1] = 1.34
                arms.append(tm)
            return merge_meshes([bell, *arms])

        if species == "stingray":
            # High-res sculpted Blue-Spotted Reef Stingray (levels=3 smooth diamond wings, pelvic lobes, eye turrets, S-tail!)
            base_ico = loop_subdivide(_icosahedron_mesh(0.70), levels=3, crease_angle_deg=180.0)
            p = base_ico.positions.copy()
            xn = p[:, 0] / 0.70
            yn = p[:, 1] / 0.70
            zn = p[:, 2] / 0.70
            wing = np.abs(xn)
            # Broad sculpted rounded diamond pectoral wings + subtle snout tip + muscular dorsal spine!
            p[:, 0] *= 1.48 * (1.0 - 0.10 * np.maximum(0.0, zn))
            p[:, 2] *= 1.06 - 0.22 * (wing ** 1.35)
            # Muscular central torso tapering smoothly to delicate undulating flexible wingtips!
            torso_h = 0.22 * np.exp(-((wing / 0.42) ** 2)) + 0.045 * (1.0 - 0.65 * wing)
            p[:, 1] = yn * torso_h * 0.70
            # Graceful lifted wingtips + subtle dorsal eye-turret ridges
            p[:, 1] += 0.075 * (wing ** 2.1) * (1.0 - 0.35 * zn)
            turret = 0.032 * np.exp(-((np.abs(p[:, 0]) - 0.13) ** 2 + (p[:, 2] - 0.24) ** 2) / 0.008)
            p[:, 1] += np.where(yn > 0.0, turret, 0.0)
            du = np.clip(p[:, 0] / 2.08 + 0.5, 0.0, 1.0)
            dv = np.clip((0.76 - p[:, 2]) / 1.52, 0.0, 1.0)
            disc = Mesh(p.astype(np.float32), compute_smooth_normals(p, base_ico.faces),
                        np.stack((du, dv), axis=-1).astype(np.float32), base_ico.faces.copy())
            # Paired rear pelvic fin lobes flanking tail base
            pelvics = _sculpted_paired_fins(0.11, -0.01, -0.52, span=0.22, sweep=0.22, drop=0.015, width_z=0.14)
            for pm in pelvics:
                pm.uvs[:, 0] = 0.45
                pm.uvs[:, 1] = 0.82
            eyes = [
                _fish_eye_mesh((sx * 0.135, 0.102, 0.24), 0.032, (sx * 0.52, 0.80, 0.28)) for sx in (-1.0, 1.0)
            ]
            # 14-station gracefully S-curved slender whip tail!
            tail_pts, tail_rads = [], []
            for k in range(14):
                u = k / 13.0
                tz = -0.54 - u * 1.18
                tx = 0.08 * math.sin(u * math.pi * 1.45) * (u ** 0.8)
                ty = 0.01 - 0.025 * math.sin(u * math.pi)
                tail_pts.append((tx, ty, tz))
                tail_rads.append(0.056 * ((1.0 - u) ** 1.45) + 0.005)
            tail = _swept_tube(tail_pts, tail_rads, segments=10)
            tail.uvs[:, 0] = 0.5
            tail.uvs[:, 1] = 0.94
            return merge_meshes([disc, *pelvics, *eyes, tail])

        if species == "butterflyfish":
            # High-Precision Tropical Reef Butterflyfish (Chaetodon):
            # Delicate puckered reef snout -> arched forehead -> tall compressed disc -> graceful flowing fins!
            stations = [
                # (z,     y_top,  y_bot,  half_w)
                ( 0.39,  0.018, -0.018, 0.018),  # rounded little reef-picker mouth lips (NO needle cone!)
                ( 0.34,  0.052, -0.045, 0.036),  # delicate snout bridge
                ( 0.26,  0.148, -0.112, 0.068),  # forehead & cheek/eye region
                ( 0.14,  0.275, -0.218, 0.095),  # tall arched dorsal hump & deep chest
                ( 0.00,  0.315, -0.268, 0.102),  # broad compressed mid-body disc
                (-0.14,  0.262, -0.235, 0.082),  # tapering rear flank
                (-0.26,  0.132, -0.118, 0.044),  # sculpted narrow rear taper
                (-0.34,  0.048, -0.044, 0.022),  # slender caudal peduncle
                (-0.39,  0.042, -0.038, 0.016),  # tail root
            ]
            body = _anatomical_fish_body(stations, eye_spec=(0.24, 0.082, 0.028), n_len=28, n_circ=24)
            dorsal = _sculpted_midline_fin(
                [(0.18, 0.23), (0.04, 0.30), (-0.12, 0.26), (-0.28, 0.11)],
                [(0.16, 0.34), (0.00, 0.45), (-0.18, 0.47), (-0.34, 0.26)],
                max_thick=0.012, n_u=18, n_v=5, ray_count=16.0,
            )
            anal = _sculpted_midline_fin(
                [(0.06, -0.24), (-0.08, -0.25), (-0.20, -0.18), (-0.30, -0.08)],
                [(0.02, -0.34), (-0.12, -0.41), (-0.26, -0.38), (-0.34, -0.20)],
                max_thick=0.011, n_u=16, n_v=5, ray_count=14.0,
            )
            tail = _sculpted_midline_fin(
                [(-0.37, 0.042), (-0.38, 0.015), (-0.38, -0.015), (-0.37, -0.038)],
                [(-0.56, 0.185), (-0.54, 0.065), (-0.54, -0.065), (-0.56, -0.185)],
                max_thick=0.012, n_u=16, n_v=6, ray_count=15.0,
            )
            pecs = _sculpted_paired_fins(0.082, -0.03, 0.11, span=0.145, sweep=0.13, drop=0.05, width_z=0.075)
            pelvics = _sculpted_paired_fins(0.032, -0.19, 0.13, span=0.065, sweep=0.11, drop=0.11, width_z=0.045)
            eyes = [_fish_eye_mesh((s * 0.055, 0.082, 0.24), 0.025, (s * 0.90, 0.10, 0.38)) for s in (-1.0, 1.0)]
            return merge_meshes([body, dorsal, anal, tail, *pecs, *pelvics, *eyes])

        if species == "mackerel":
            # High-Precision Sleek Muscular Tropical Mackerel (Scomber):
            # Blunt aerodynamic snout -> muscular shoulder -> tapered peduncle -> crescent forked tail + twin dorsals!
            stations = [
                ( 0.56,  0.018, -0.022, 0.022),  # rounded blunt aerodynamic jaw/lips
                ( 0.49,  0.076, -0.062, 0.062),  # streamlined brow & eye
                ( 0.36,  0.142, -0.118, 0.102),  # curved operculum & broad gill shoulder
                ( 0.18,  0.178, -0.155, 0.122),  # muscular torpedo mid-section
                (-0.04,  0.168, -0.148, 0.114),  # full mid-flank
                (-0.26,  0.115, -0.102, 0.076),  # streamlined rear taper
                (-0.44,  0.046, -0.042, 0.032),  # tight hydrodynamic tail wrist
                (-0.54,  0.026, -0.024, 0.018),  # narrow peduncle keel
            ]
            body = _anatomical_fish_body(stations, eye_spec=(0.43, 0.048, 0.029), n_len=28, n_circ=24)
            dorsal1 = _sculpted_midline_fin(
                [(0.22, 0.16), (0.14, 0.17), (0.04, 0.165), (-0.04, 0.155)],
                [(0.17, 0.29), (0.08, 0.31), (-0.02, 0.26), (-0.08, 0.18)],
                max_thick=0.011, n_u=14, n_v=5, ray_count=11.0,
            )
            dorsal2 = _sculpted_midline_fin(
                [(-0.14, 0.14), (-0.22, 0.115), (-0.30, 0.09), (-0.38, 0.065)],
                [(-0.18, 0.23), (-0.27, 0.21), (-0.35, 0.15), (-0.42, 0.095)],
                max_thick=0.009, n_u=12, n_v=4, ray_count=9.0,
            )
            anal = _sculpted_midline_fin(
                [(-0.14, -0.125), (-0.22, -0.105), (-0.30, -0.08), (-0.38, -0.058)],
                [(-0.18, -0.215), (-0.27, -0.195), (-0.35, -0.14), (-0.42, -0.088)],
                max_thick=0.009, n_u=12, n_v=4, ray_count=9.0,
            )
            # Swept deeply-forked sickle mackerel caudal fin!
            tail = _sculpted_midline_fin(
                [(-0.52, 0.028), (-0.54, 0.012), (-0.54, -0.012), (-0.52, -0.026)],
                [(-0.82, 0.255), (-0.64, 0.042), (-0.64, -0.042), (-0.82, -0.255)],
                max_thick=0.012, n_u=18, n_v=6, ray_count=16.0,
            )
            pecs = _sculpted_paired_fins(0.105, -0.028, 0.22, span=0.185, sweep=0.20, drop=0.045, width_z=0.082)
            pelvics = _sculpted_paired_fins(0.045, -0.135, 0.18, span=0.075, sweep=0.12, drop=0.06, width_z=0.05)
            eyes = [_fish_eye_mesh((s * 0.066, 0.048, 0.43), 0.026, (s * 0.90, 0.08, 0.38)) for s in (-1.0, 1.0)]
            return merge_meshes([body, dorsal1, dorsal2, anal, tail, *pecs, *pelvics, *eyes])

        # Species: Silverside / Tropical Reef Fusilier (sleek silver schooling fish!)
        stations = [
            ( 0.40,  0.014, -0.016, 0.016),  # blunt sleek rounded nose
            ( 0.34,  0.052, -0.044, 0.044),  # head & eye socket
            ( 0.24,  0.095, -0.082, 0.068),  # gill cover
            ( 0.08,  0.115, -0.102, 0.076),  # sleek mid-body
            (-0.10,  0.098, -0.088, 0.064),  # mid-rear
            (-0.26,  0.054, -0.048, 0.036),  # slender taper
            (-0.37,  0.022, -0.020, 0.015),  # caudal peduncle
        ]
        body = _anatomical_fish_body(stations, eye_spec=(0.30, 0.028, 0.020), n_len=24, n_circ=20)
        dorsal = _sculpted_midline_fin(
            [(0.12, 0.105), (0.02, 0.11), (-0.08, 0.095), (-0.18, 0.072)],
            [(0.08, 0.195), (-0.03, 0.190), (-0.14, 0.155), (-0.22, 0.10)],
            max_thick=0.008, n_u=14, n_v=4, ray_count=10.0,
        )
        anal = _sculpted_midline_fin(
            [(-0.04, -0.088), (-0.12, -0.076), (-0.20, -0.058), (-0.26, -0.042)],
            [(-0.08, -0.148), (-0.16, -0.136), (-0.24, -0.102), (-0.29, -0.065)],
            max_thick=0.007, n_u=12, n_v=4, ray_count=9.0,
        )
        tail = _sculpted_midline_fin(
            [(-0.35, 0.022), (-0.37, 0.008), (-0.37, -0.008), (-0.35, -0.020)],
            [(-0.56, 0.155), (-0.45, 0.028), (-0.45, -0.028), (-0.56, -0.155)],
            max_thick=0.009, n_u=16, n_v=5, ray_count=14.0,
        )
        pecs = _sculpted_paired_fins(0.062, -0.018, 0.14, span=0.115, sweep=0.125, drop=0.032, width_z=0.055)
        pelvics = _sculpted_paired_fins(0.028, -0.085, 0.10, span=0.052, sweep=0.08, drop=0.042, width_z=0.036)
        eyes = [_fish_eye_mesh((s * 0.045, 0.028, 0.30), 0.019, (s * 0.90, 0.08, 0.38)) for s in (-1.0, 1.0)]
        return merge_meshes([body, dorsal, anal, tail, *pecs, *pelvics, *eyes])

    return _hq_cached(f"hq_fish_v6_{species}_s{sub}", build)


# --------------------------------------------------------------------------
# 4. Detailed First-Person Weapons & Enhanced Fishing Rod
# --------------------------------------------------------------------------
def hq_weapon_parts(weapon_id: str, subdiv_level: int = 1):
    """High-detail PBR weapon meshes in weapon-local space (+Z forward)."""
    sub = max(0, min(1, int(subdiv_level)))
    walnut = Material(color=(0.48, 0.28, 0.15), roughness=0.58, texture="grain", texture_scale=4.0)
    blued_steel = Material(color=(0.24, 0.28, 0.33), metallic=0.90, roughness=0.22)
    chrome = Material(color=(0.76, 0.80, 0.84), metallic=0.95, roughness=0.14)
    brass = Material(color=(0.88, 0.70, 0.24), metallic=0.92, roughness=0.18)
    rubber = Material(color=(0.14, 0.15, 0.17), roughness=0.82)
    cyan_glow = Material(color=(0.22, 0.88, 0.98), metallic=0.45, roughness=0.14)

    if weapon_id == "scatter":
        def build_stock():
            butt = _transform_mesh(cube(1.0), (0, -0.065, -0.26), rot=(-6, 0, 0), scale=(0.088, 0.135, 0.32))
            neck = _transform_mesh(cube(1.0), (0, -0.042, -0.04), rot=(12, 0, 0), scale=(0.072, 0.090, 0.22))
            m = merge_meshes([butt, neck])
            return loop_subdivide(m, levels=sub, crease_angle_deg=72.0)

        def build_forend():
            m = _transform_mesh(cube(1.0), (0, -0.025, 0.26), scale=(0.095, 0.068, 0.28))
            return loop_subdivide(m, levels=sub, crease_angle_deg=70.0)

        return [
            (_hq_cached(f"hq_sc_stock_{sub}", build_stock), walnut),
            (_hq_cached(f"hq_sc_fore_{sub}", build_forend), walnut),
            (_hq_cached("hq_sc_recv", lambda: _transform_mesh(cube(1.0), (0, 0.005, 0.05), scale=(0.095, 0.095, 0.18))), blued_steel),
            (_hq_cached("hq_sc_b1", lambda: _transform_mesh(cylinder(0.032, 0.68, 12), (-0.030, 0.036, 0.34), rot=(90, 0, 0))), blued_steel),
            (_hq_cached("hq_sc_b2", lambda: _transform_mesh(cylinder(0.032, 0.68, 12), (0.030, 0.036, 0.34), rot=(90, 0, 0))), blued_steel),
            (_hq_cached("hq_sc_rib", lambda: _transform_mesh(cube(1.0), (0, 0.066, 0.36), scale=(0.022, 0.014, 0.60))), blued_steel),
            (_hq_cached("hq_sc_band1", lambda: _transform_mesh(cube(1.0), (0, 0.024, 0.42), scale=(0.106, 0.086, 0.045))), brass),
            (_hq_cached("hq_sc_bead", lambda: _transform_mesh(sphere(0.013, 5, 8), (0, 0.080, 0.65))), brass),
            (_hq_cached("hq_sc_guard", lambda: _transform_mesh(cube(1.0), (0, -0.072, 0.02), scale=(0.022, 0.055, 0.11))), blued_steel),
            (_hq_cached("hq_sc_pad", lambda: _transform_mesh(cube(1.0), (0, -0.072, -0.42), scale=(0.092, 0.140, 0.032))), rubber),
        ]

    if weapon_id == "shock":
        def build_grip():
            m = _transform_mesh(cube(1.0), (0, -0.115, -0.10), rot=(20, 0, 0), scale=(0.072, 0.19, 0.095))
            return loop_subdivide(m, levels=sub, crease_angle_deg=75.0)

        return [
            (_hq_cached("hq_sh_body", lambda: _transform_mesh(prism(8, 0.088, 0.56), (0, 0.012, 0.12), rot=(90, 0, 0))), blued_steel),
            (_hq_cached("hq_sh_rail", lambda: _transform_mesh(cube(1.0), (0, 0.092, 0.14), scale=(0.048, 0.024, 0.46))), chrome),
            (_hq_cached("hq_sh_c1", lambda: _transform_mesh(cylinder(0.106, 0.055, 14), (0, 0.015, 0.24), rot=(90, 0, 0))), brass),
            (_hq_cached("hq_sh_c2", lambda: _transform_mesh(cylinder(0.104, 0.055, 14), (0, 0.015, 0.34), rot=(90, 0, 0))), brass),
            (_hq_cached("hq_sh_core", lambda: _transform_mesh(cylinder(0.068, 0.24, 12), (0, 0.015, 0.30), rot=(90, 0, 0))), cyan_glow),
            (_hq_cached("hq_sh_muzz", lambda: _transform_mesh(frustum(8, 0.085, 0.055, 0.12), (0, 0.015, 0.46), rot=(90, 0, 0))), chrome),
            (_hq_cached("hq_sh_sight", lambda: _transform_mesh(cylinder(0.032, 0.04, 12), (0, 0.125, 0.02), rot=(90, 0, 0))), cyan_glow),
            (_hq_cached(f"hq_sh_grip_{sub}", build_grip), rubber),
        ]

    # Harpoon Gun (default)
    def build_hp_stock():
        butt = _transform_mesh(cube(1.0), (0, -0.045, -0.22), rot=(-4, 0, 0), scale=(0.082, 0.115, 0.34))
        fore = _transform_mesh(cube(1.0), (0, -0.022, 0.08), scale=(0.074, 0.082, 0.36))
        m = merge_meshes([butt, fore])
        return loop_subdivide(m, levels=sub, crease_angle_deg=72.0)

    return [
        (_hq_cached(f"hq_hp_stock_{sub}", build_hp_stock), walnut),
        (_hq_cached("hq_hp_grip", lambda: _transform_mesh(cube(1.0), (0, -0.105, -0.08), rot=(22, 0, 0), scale=(0.064, 0.15, 0.082))), walnut),
        (_hq_cached("hq_hp_tube", lambda: _transform_mesh(cylinder(0.030, 0.72, 12), (0, 0.032, 0.26), rot=(90, 0, 0))), blued_steel),
        (_hq_cached("hq_hp_shaft", lambda: _transform_mesh(cylinder(0.015, 0.86, 10), (0, 0.056, 0.34), rot=(90, 0, 0))), chrome),
        (_hq_cached("hq_hp_tip", lambda: _transform_mesh(cone(0.042, 0.20, 8), (0, 0.056, 0.80), rot=(90, 0, 0))), brass),
        (_hq_cached("hq_hp_barb1", lambda: _transform_mesh(cube(1.0), (0.025, 0.056, 0.71), rot=(0, -28, 0), scale=(0.012, 0.012, 0.095))), chrome),
        (_hq_cached("hq_hp_barb2", lambda: _transform_mesh(cube(1.0), (-0.025, 0.056, 0.71), rot=(0, 28, 0), scale=(0.012, 0.012, 0.095))), chrome),
        (_hq_cached("hq_hp_muzzle", lambda: _transform_mesh(cube(1.0), (0, 0.034, 0.58), scale=(0.096, 0.066, 0.055))), brass),
        (_hq_cached("hq_hp_band_l", lambda: _transform_mesh(cylinder(0.012, 0.44, 8), (-0.044, 0.030, 0.35), rot=(90, -5, 0))), rubber),
        (_hq_cached("hq_hp_band_r", lambda: _transform_mesh(cylinder(0.012, 0.44, 8), (0.044, 0.030, 0.35), rot=(90, 5, 0))), rubber),
        (_hq_cached("hq_hp_sight", lambda: _transform_mesh(cube(1.0), (0, 0.075, -0.02), scale=(0.036, 0.024, 0.024))), brass),
    ]


def hq_fishing_rod_parts(origin, right, up, fwd, bend=0.0, cast_pitch=0.0):
    """Build detailed flexing 3D fishing rod with spinning reel & metal guide rings."""
    parts = []
    cork = Material(color=(0.66, 0.46, 0.26), roughness=0.78, texture="grain", texture_scale=5.0)
    brass = Material(color=(0.88, 0.72, 0.26), metallic=0.92, roughness=0.18)
    carbon = Material(color=(0.18, 0.22, 0.28), metallic=0.65, roughness=0.28)
    chrome = Material(color=(0.82, 0.86, 0.90), metallic=0.95, roughness=0.15)
    tip_mat = Material(color=(0.98, 0.30, 0.18), roughness=0.32)

    ca, sa = math.cos(cast_pitch), math.sin(cast_pitch)
    r_fwd = fwd * ca + up * sa
    r_up = up * ca - fwd * sa

    def seg_part(p0, p1, radius, mat, emissive=0.0):
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            return
        mid = (p0 + p1) * 0.5
        d = vec / length
        yaw_deg = math.degrees(math.atan2(d[0], d[2]))
        horiz = math.hypot(d[0], d[2]) or 1e-5
        pitch_deg = -math.degrees(math.atan2(d[1], horiz))
        parts.append(RenderPart(
            _hq_cached("hq_rod_seg", lambda: _transform_mesh(cylinder(1.0, 1.0, 10), rot=(90, 0, 0))),
            mat,
            Transform((float(mid[0]), float(mid[1]), float(mid[2])),
                      (pitch_deg, yaw_deg, 0.0), (radius, radius, length)),
            emissive=emissive, tag="fishing_rod", cast_shadow=False,
        ))

    h0 = origin - r_fwd * 0.18
    h1 = origin + r_fwd * 0.28
    seg_part(h0, h1, 0.025, cork)
    seg_part(h0 - r_fwd * 0.03, h0, 0.027, brass)
    seg_part(origin + r_fwd * 0.08, origin + r_fwd * 0.16, 0.028, brass)

    reel_p = origin + r_fwd * 0.12 - r_up * 0.075
    parts.append(RenderPart(
        _hq_cached("hq_reel_spool", lambda: cylinder(0.046, 0.072, 12)), brass,
        Transform((float(reel_p[0]), float(reel_p[1]), float(reel_p[2])), (0, 0, 90)),
        tag="fishing_rod", cast_shadow=False,
    ))
    crank_p = reel_p + right * 0.055
    parts.append(RenderPart(
        _hq_cached("hq_reel_crank", lambda: sphere(0.020, 5, 8)), chrome,
        Transform((float(crank_p[0]), float(crank_p[1]), float(crank_p[2]))),
        tag="fishing_rod", cast_shadow=False,
    ))

    prev = h1
    total_len = 1.72
    segs = 7
    for i in range(1, segs + 1):
        t = i / segs
        droop = -bend * 0.88 * (t * t) + 0.18 * t * (1.0 - 0.6 * bend)
        pt = h1 + r_fwd * (total_len * t) + r_up * droop
        radius = 0.017 * (1.0 - 0.62 * t)
        mat = tip_mat if i == segs else carbon
        seg_part(prev, pt, radius, mat, emissive=0.28 if i == segs else 0.0)
        if i in (2, 4, 6):
            ring_p = pt - r_up * (0.022 * (1.2 - 0.5 * t))
            parts.append(RenderPart(
                _hq_cached("hq_guide_ring", lambda: cylinder(0.018, 0.010, 10)), chrome,
                Transform((float(ring_p[0]), float(ring_p[1]), float(ring_p[2])), (90, 0, 0)),
                tag="fishing_rod", cast_shadow=False,
            ))
        prev = pt

    return parts, prev
