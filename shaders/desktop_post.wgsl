// StellarFishery Desktop High-Precision SSAO + HDR Bloom + ACES Tone Mapping + HUD Composite
// Passes:
//   - ssao_fs       : Half-resolution Screen-Space Ambient Occlusion from opaque G-Buffer
//   - ssao_blur_fs  : Depth-aware 5x5 bilateral blur to remove hemisphere sample noise
//   - ssao_apply_fs : Fullscreen multiplicative AO overlay onto opaque scene
//   - post_fs       : Bright-pass soft bloom + ACES Filmic Tone Mapping + Gamma + HUD overlay

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    csm_near_vp: mat4x4<f32>,
    csm_far_vp: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_dir_int: vec4<f32>,
    lamp_pos_int: vec4<f32>,
    lamp_col_amb: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    screen_flags: vec4<f32>,      // x = width, y = height, z = csm_en, w = ssao_en
    ocean_flags: vec4<f32>,       // x = ssr_en, y = caustics_en, z = foam_en, w = aces_en
    sim_grid: vec4<f32>,
    bath_rect: vec4<f32>,
    bath_meta: vec4<f32>,
    clip_center: vec4<f32>,       // w = exposure
    ui_fx: vec4<f32>,             // x = frosted-glass backdrop blur (0..1), yzw = reserved
};

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn full_vs(@builtin(vertex_index) vid: u32) -> FsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: FsOut;
    out.pos = vec4<f32>(p[vid], 0.0, 1.0);
    out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
    return out;
}

// ---------------------------------------------------------------------------
// Pass 3a: Half-Resolution SSAO (World-Space Hemisphere Projection)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var gbuf_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

const SSAO_KERNEL = array<vec3<f32>, 16>(
    vec3<f32>( 0.14,  0.18,  0.12), vec3<f32>(-0.22,  0.14,  0.16),
    vec3<f32>( 0.08, -0.25,  0.22), vec3<f32>(-0.18, -0.22,  0.28),
    vec3<f32>( 0.36,  0.12,  0.18), vec3<f32>(-0.34,  0.26,  0.24),
    vec3<f32>( 0.24, -0.38,  0.26), vec3<f32>(-0.42, -0.18,  0.34),
    vec3<f32>( 0.52,  0.28,  0.22), vec3<f32>(-0.48,  0.42,  0.30),
    vec3<f32>( 0.18,  0.58,  0.36), vec3<f32>(-0.28, -0.54,  0.40),
    vec3<f32>( 0.66, -0.24,  0.32), vec3<f32>(-0.62,  0.12,  0.44),
    vec3<f32>( 0.34,  0.64,  0.52), vec3<f32>(-0.14, -0.72,  0.58),
);

fn reconstruct_world(uv: vec2<f32>, linear_z: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let p_far = frame.inv_view_proj * vec4<f32>(ndc, 0.001, 1.0);
    let ray_dir = normalize(p_far.xyz / p_far.w - frame.eye_time.xyz);
    let cos_fwd = max(dot(ray_dir, frame.cam_fwd.xyz), 0.15);
    return frame.eye_time.xyz + ray_dir * (linear_z / cos_fwd);
}

@fragment
fn ssao_fs(in: FsOut) -> @location(0) vec4<f32> {
    if (frame.screen_flags.w < 0.5) {
        return vec4<f32>(1.0);
    }
    let g = textureSampleLevel(gbuf_tex, samp, in.uv, 0.0);
    let z0 = g.w;
    if (z0 > 180.0 || z0 < 0.1) {
        return vec4<f32>(1.0);
    }
    let N = normalize(g.xyz);
    let P = reconstruct_world(in.uv, z0);

    // Per-pixel tangent basis rotated by interleaved gradient noise
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.92);
    let T0 = normalize(cross(up_ref, N));
    let B0 = cross(N, T0);
    let ang = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let T = T0 * ca + B0 * sa;
    let B = -T0 * sa + B0 * ca;

    let radius = clamp(0.65 + z0 * 0.035, 0.55, 2.2);
    var occ = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let k = SSAO_KERNEL[i];
        let sp = P + (T * k.x + B * k.y + N * k.z) * radius;
        let clip = frame.view_proj * vec4<f32>(sp, 1.0);
        if (clip.w <= 0.1) {
            continue;
        }
        let suv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
        if (any(suv <= vec2<f32>(0.002)) || any(suv >= vec2<f32>(0.998))) {
            continue;
        }
        let sz = textureSampleLevel(gbuf_tex, samp, suv, 0.0).w;
        let dz = clip.w - sz;
        if (dz > 0.045 && dz < radius * 2.2) {
            let range_w = smoothstep(radius * 2.2, 0.045, dz);
            occ += range_w;
        }
    }
    let ao = clamp(1.0 - (occ / 16.0) * 0.85, 0.28, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 3b: Depth-Aware Bilateral Blur of SSAO
// ---------------------------------------------------------------------------
@group(0) @binding(3) var ssao_raw_tex: texture_2d<f32>;

@fragment
fn ssao_blur_fs(in: FsOut) -> @location(0) vec4<f32> {
    if (frame.screen_flags.w < 0.5) {
        return vec4<f32>(1.0);
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(ssao_raw_tex));
    let z0 = textureSampleLevel(gbuf_tex, samp, in.uv, 0.0).w;
    var sum = 0.0;
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let suv = clamp(in.uv + vec2<f32>(f32(dx), f32(dy)) * texel, vec2<f32>(0.001), vec2<f32>(0.999));
            let s_ao = textureSampleLevel(ssao_raw_tex, samp, suv, 0.0).r;
            let sz = textureSampleLevel(gbuf_tex, samp, suv, 0.0).w;
            let spatial = exp(-f32(dx * dx + dy * dy) * 0.22);
            let depth_w = exp(-abs(sz - z0) / max(0.35 + z0 * 0.08, 0.25));
            let w = spatial * depth_w;
            sum += s_ao * w;
            wsum += w;
        }
    }
    let ao = clamp(sum / max(wsum, 1e-4), 0.30, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 3c: Multiplicative AO Overlay onto Opaque Scene
// ---------------------------------------------------------------------------
@group(0) @binding(4) var ao_apply_tex: texture_2d<f32>;

@fragment
fn ssao_apply_fs(in: FsOut) -> @location(0) vec4<f32> {
    let ao = textureSampleLevel(ao_apply_tex, samp, in.uv, 0.0).r;
    return vec4<f32>(ao, ao, ao, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 5: HDR Bright-Pass Solar Bloom + ACES Filmic Tone Mapping + HUD Overlay
// ---------------------------------------------------------------------------
@group(0) @binding(5) var hdr_scene: texture_2d<f32>;
@group(0) @binding(6) var hud_tex: texture_2d<f32>;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn post_fs(in: FsOut) -> @location(0) vec4<f32> {
    var hdr = textureSampleLevel(hdr_scene, samp, in.uv, 0.0).rgb;

    // Frosted-glass GPU backdrop blur when Help modal is active (3-ring 24-tap Gaussian disk)
    let blur_t = clamp(frame.ui_fx.x, 0.0, 1.0);
    if (blur_t > 0.005) {
        let aspect = max(frame.cam_right.w, 0.5);
        let base_r = blur_t * 0.022;
        var acc = hdr * 0.14;
        var wsum = 0.14;
        for (var ring = 1; ring <= 3; ring = ring + 1) {
            let rf = f32(ring) / 3.0;
            let rad = base_r * rf;
            let ring_w = exp(-rf * rf * 1.35);
            let phase = f32(ring) * 0.392699;
            for (var k = 0; k < 8; k = k + 1) {
                let a = f32(k) * 0.78539816 + phase;
                let off = vec2<f32>(cos(a) / aspect, sin(a)) * rad;
                let suv = clamp(in.uv + off, vec2<f32>(0.002), vec2<f32>(0.998));
                acc += textureSampleLevel(hdr_scene, samp, suv, 0.0).rgb * ring_w;
                wsum += ring_w;
            }
        }
        hdr = (acc / wsum) * mix(1.0, 0.48, blur_t);
    }

    // Subtle soft bright-pass solar bloom (picks up sun disc, water glints, lantern & grill embers)
    let texel = 1.0 / vec2<f32>(textureDimensions(hdr_scene));
    var bloom = vec3<f32>(0.0);
    let offs = array<vec2<f32>, 8>(
        vec2<f32>( 2.5,  0.0), vec2<f32>(-2.5,  0.0),
        vec2<f32>( 0.0,  2.5), vec2<f32>( 0.0, -2.5),
        vec2<f32>( 4.5,  4.5), vec2<f32>(-4.5,  4.5),
        vec2<f32>( 4.5, -4.5), vec2<f32>(-4.5, -4.5),
    );
    for (var i = 0; i < 8; i = i + 1) {
        let s = textureSampleLevel(hdr_scene, samp, clamp(in.uv + offs[i] * texel, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;
        let lum = dot(s, vec3<f32>(0.2126, 0.7152, 0.0722));
        bloom += s * smoothstep(1.15, 2.8, lum);
    }
    hdr += (bloom / 8.0) * 0.24;

    // Gentle underwater vignette when diving
    if (frame.cam_fwd.w > 0.5) {
        let d_ctr = length((in.uv - 0.5) * vec2<f32>(1.25, 1.0));
        let vig = 1.0 - smoothstep(0.35, 0.95, d_ctr) * 0.35;
        hdr *= vig * vec3<f32>(0.88, 1.02, 1.06);
    }

    let exposed = hdr * max(frame.clip_center.w, 0.1);
    var mapped: vec3<f32>;
    if (frame.ocean_flags.w > 0.5) {
        mapped = aces_filmic(exposed);
    } else {
        mapped = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    var srgb = linear_to_srgb(mapped);

    // Crisp HUD / 8-page course assignment menu overlay
    let hud = textureSampleLevel(hud_tex, samp, in.uv, 0.0);
    srgb = mix(srgb, hud.rgb, hud.a);
    return vec4<f32>(srgb, 1.0);
}
