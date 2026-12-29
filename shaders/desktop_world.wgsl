// StellarFishery Desktop High-Precision World Shader (M1 + M2 + M3 + M4)
// Passes:
//   - csm_near_vs / csm_far_vs : 2-Cascade Shadow Maps (2048^2 near + 2048^2 far)
//   - sky_vs / sky_fs          : Physical Rayleigh + Mie atmosphere, solar disc & clouds
//   - opaque_vs / opaque_fs    : 4x MSAA HDR + G-Buffer (world_normal, linear_view_depth)
//     * High-precision beach sand: wind-ripple micro-normals, quartz sparkle glints,
//       GPU-simulated dynamic wet-sand swash zone, dune/forest biome blending
//     * Physical GPU-FFT-driven underwater caustics with RGB chromatic dispersion
//     * Cook-Torrance GGX PBR + Sky IBL + 16-tap Rotated Poisson CSM + Foliage SSS

const FFT_SIZE: u32 = 64u;
const FFT_CELLS: u32 = 4096u;
const PI: f32 = 3.14159265359;
const GRAVITY: f32 = 9.81;

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    csm_near_vp: mat4x4<f32>,
    csm_far_vp: mat4x4<f32>,
    eye_time: vec4<f32>,          // xyz = eye, w = sim_time
    sun_dir_int: vec4<f32>,       // xyz = normalized sun dir, w = sun intensity
    lamp_pos_int: vec4<f32>,      // xyz = point light pos, w = point light intensity
    lamp_col_amb: vec4<f32>,      // xyz = point light color, w = ambient
    cam_right: vec4<f32>,         // xyz = right, w = aspect
    cam_up: vec4<f32>,            // xyz = up, w = near_clip
    cam_fwd: vec4<f32>,           // xyz = forward, w = underwater (0/1)
    screen_flags: vec4<f32>,      // x = width, y = height, z = csm_en, w = ssao_en
    ocean_flags: vec4<f32>,       // x = ssr_en, y = caustics_en, z = foam_en, w = aces_en
    sim_grid: vec4<f32>,          // x = origin_x, y = origin_z, z = dx(0.125), w = N(128)
    bath_rect: vec4<f32>,         // x = x0, y = z0, z = 1/span_x, w = 1/span_z
    bath_meta: vec4<f32>,         // x = w, y = h, z = swell_amp, w = wind_factor
    clip_center: vec4<f32>,       // x = cx, y = cz, z = csm_split, w = exposure
    ui_fx: vec4<f32>,             // x = backdrop blur, y = daylight, z = moon active
    celestial: vec4<f32>,         // xyz = linear light RGB, w = mean water level
};

struct ObjectUniforms {
    model: mat4x4<f32>,
    color_emissive: vec4<f32>,    // rgb = base color, w = emissive
    pbr_tex: vec4<f32>,           // x = metallic, y = roughness, z = tex_id, w = tex_scale
    flags: vec4<f32>,             // x = selected_rim, y = is_terrain, z = mat_kind (0=std,1=foliage,2=rock,3=wood,4=fish,5=obj_2sided), w = wind_sway
};

struct OceanField {
    disp: vec4<f32>,
    slopes: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var csm_near_tex: texture_depth_2d;
@group(0) @binding(2) var csm_far_tex: texture_depth_2d;
@group(0) @binding(3) var shadow_samp: sampler_comparison;
@group(0) @binding(4) var<storage, read> ocean_field: array<OceanField>;
@group(0) @binding(5) var<storage, read> foam_state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> bath_field: array<f32>;

@group(1) @binding(0) var<uniform> obj: ObjectUniforms;

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

// ---------------------------------------------------------------------------
// Noise & Ocean Helpers
// ---------------------------------------------------------------------------
fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn hash33(p3_in: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p3_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v += a * value_noise(q);
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q + vec2<f32>(13.7, 7.3);
        a *= 0.5;
    }
    return v;
}

fn ocean_cell64(p: vec2<i32>, band: u32) -> OceanField {
    let q = p & vec2<i32>(63);
    return ocean_field[band * FFT_CELLS + u32(q.y * 64 + q.x)];
}

fn sample_ocean_band(xz: vec2<f32>, band: u32) -> OceanField {
    let lengths = array<f32, 3>(256.0, 32.0, 4.0);
    let uv = xz * (f32(FFT_SIZE) / lengths[band]);
    let cell = vec2<i32>(floor(uv));
    let f = fract(uv);
    let a = ocean_cell64(cell, band);
    let e = ocean_cell64(cell + vec2<i32>(1, 0), band);
    let c = ocean_cell64(cell + vec2<i32>(0, 1), band);
    let d = ocean_cell64(cell + vec2<i32>(1, 1), band);
    return OceanField(
        mix(mix(a.disp, e.disp, f.x), mix(c.disp, d.disp, f.x), f.y),
        mix(mix(a.slopes, e.slopes, f.x), mix(c.slopes, d.slopes, f.x), f.y),
    );
}

fn sample_foam_state(xz: vec2<f32>) -> vec4<f32> {
    let dx = frame.sim_grid.z;
    let n = i32(frame.sim_grid.w);
    let origin = vec2<i32>(i32(frame.sim_grid.x), i32(frame.sim_grid.y));
    let fc = xz / dx - vec2<f32>(origin);
    let edge = min(min(fc.x, fc.y), min(f32(n - 2) - fc.x, f32(n - 2) - fc.y));
    if (edge <= 0.0) {
        return vec4<f32>(0.0);
    }
    let mask = n - 1;
    let c0 = vec2<i32>(floor(fc));
    let f = fract(fc);
    let p00 = (c0 + origin) & vec2<i32>(mask);
    let p10 = (c0 + vec2<i32>(1, 0) + origin) & vec2<i32>(mask);
    let p01 = (c0 + vec2<i32>(0, 1) + origin) & vec2<i32>(mask);
    let p11 = (c0 + vec2<i32>(1, 1) + origin) & vec2<i32>(mask);
    let v00 = foam_state[u32(p00.y * n + p00.x)];
    let v10 = foam_state[u32(p10.y * n + p10.x)];
    let v01 = foam_state[u32(p01.y * n + p01.x)];
    let v11 = foam_state[u32(p11.y * n + p11.x)];
    let val = mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
    let fade = smoothstep(0.0, 6.0, edge);
    return vec4<f32>(val.x * fade, val.y * fade, val.z * fade, fade);
}

// Shared asymmetric coastal swash bore (matches desktop_water.wgsl & desktop_ocean_sim.wgsl!)
fn swash_pulse(ph: f32) -> vec2<f32> {
    let f = fract(ph);
    if (f < 0.26) {
        let u = f / 0.26;
        let h = pow(sin(u * 1.5707963), 1.35);
        let rush = sin(u * 3.14159265);
        return vec2<f32>(h, rush);
    }
    let u = (f - 0.26) / 0.74;
    return vec2<f32>(pow(1.0 - u, 1.65), 0.0);
}

fn eval_swash(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let bay_bend = xz.y * 0.022 + 0.16 * sin(xz.y * 0.14 + 0.5) + 0.08 * cos(xz.y * 0.31 - 0.4) - xz.x * 0.028;
    let p1 = swash_pulse(t * 0.165 + bay_bend);
    let p2 = swash_pulse(t * 0.102 - bay_bend * 0.65 + 0.37);
    let tide = frame.celestial.w;
    let lift = tide + 0.02 + p1.x * 0.21 + p2.x * 0.17;
    let rush = clamp(p1.y * 0.80 + p2.y * 0.65, 0.0, 1.0);
    let p1_prev = swash_pulse(t * 0.165 - 0.24 + bay_bend).x;
    let p2_prev = swash_pulse(t * 0.102 - 0.18 - bay_bend * 0.65 + 0.37).x;
    let wet_env = max(lift + 0.05, tide + 0.22 + max(p1.x, p1_prev * 0.90) * 0.14 + max(p2.x, p2_prev * 0.94) * 0.14);
    return vec3<f32>(lift, rush, wet_env);
}

fn safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

// ---------------------------------------------------------------------------
// High-Resolution 3D Triplanar & Smooth Cellular Helpers
// ---------------------------------------------------------------------------
fn triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let w = pow(abs(n), vec3<f32>(4.0));
    return w / max(w.x + w.y + w.z, 1e-5);
}

fn tri_noise(p: vec3<f32>, w: vec3<f32>, scale: f32) -> f32 {
    let q = p * scale;
    return value_noise(q.yz) * w.x + value_noise(q.xz) * w.y + value_noise(q.xy) * w.z;
}

fn tri_fbm(p: vec3<f32>, w: vec3<f32>, scale: f32) -> f32 {
    let q = p * scale;
    return fbm2(q.yz) * w.x + fbm2(q.xz) * w.y + fbm2(q.xy) * w.z;
}

// Smooth Voronoi edge distance (d2 - d1): yields C-infinity smooth organic webs & rock fracture seams!
fn voronoi_edge_dist(p: vec2<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    var best_seed = 0.5;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let h1 = hash21(n + g);
            let h2 = hash21(n + g + vec2<f32>(19.3, 47.1));
            let r = g + vec2<f32>(0.15 + 0.70 * h1, 0.15 + 0.70 * h2) - f;
            let dd = dot(r, r);
            if (dd < d1) {
                d2 = d1;
                d1 = dd;
                best_seed = hash21(n + g + vec2<f32>(73.1, 17.9));
            } else if (dd < d2) {
                d2 = dd;
            }
        }
    }
    return vec2<f32>(sqrt(d2) - sqrt(d1), best_seed);
}

// Animated smooth Voronoi caustic ridge web (0..1, buttery C-infinity Gaussian glow, zero hard edges!)
fn smooth_caustic_layer(p: vec2<f32>, t: f32, core_w: f32, halo_w: f32) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let cell = n + g;
            let h1 = hash21(cell);
            let h2 = hash21(cell + vec2<f32>(23.7, 51.3));
            let ph = h1 * 6.2831853 + t * (0.72 + 0.45 * h2);
            let pt = vec2<f32>(0.5 + 0.34 * cos(ph), 0.5 + 0.34 * sin(ph * 1.13 + h2 * 3.14));
            let r = g + pt - f;
            let dd = dot(r, r);
            if (dd < d1) {
                d2 = d1;
                d1 = dd;
            } else if (dd < d2) {
                d2 = dd;
            }
        }
    }
    let edge = sqrt(d2) - sqrt(d1);
    let core = exp(-(edge * edge) / max(core_w * core_w, 1e-4));
    let halo = exp(-(edge * edge) / max(halo_w * halo_w, 1e-4));
    return vec2<f32>(core, halo);
}

fn apply_wind_sway(local_pos: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let kind = i32(round(obj.flags.z));
    if (kind == 8 || kind == 9) {
        let phase = obj.flags.w * 0.96 + dot(world_pos.xz, vec2<f32>(0.23, 0.31));
        let rise = select(0.0, obj.pbr_tex.w, kind == 9);
        return world_pos + vec3<f32>(sin(phase) * 0.52, rise + sin(phase * 0.83) * 0.20, cos(phase) * 0.32);
    }
    // Organic species-aware marine motion for fish, stingrays & moon jellyfish (mat_kind == 4)
    if (kind == 4) {
        let t = obj.flags.w;
        let sp_id = i32(round(obj.pbr_tex.w));
        let seed_ph = world_pos.x * 0.7 + world_pos.z * 0.5;
        if (sp_id == 4) {
            // Stingray: graceful traveling-wave wing flapping + gentle S-sway whip tail!
            let wing = clamp(abs(local_pos.x) * 1.15, 0.0, 1.3);
            let flap = sin(t * 3.8 + seed_ph - local_pos.z * 3.2) * 0.14 * wing * wing;
            let tail_t = clamp((-0.50 - local_pos.z) * 0.9, 0.0, 1.2);
            let side = normalize(obj.model[0].xyz);
            let tail_sway = sin(t * 4.5 + seed_ph - local_pos.z * 4.0) * 0.08 * tail_t * tail_t;
            return world_pos + vec3<f32>(0.0, flap, 0.0) + side * tail_sway;
        }
        if (sp_id == 5) {
            // Moon Jellyfish: rhythmic umbrella bell pulse + flowing drifting trailing tentacles!
            let pulse = sin(t * 2.6 + seed_ph);
            let is_tent = smoothstep(0.02, -0.14, local_pos.y);
            let rad_dir = vec3<f32>(local_pos.x, 0.0, local_pos.z);
            let bell_expand = rad_dir * (pulse * 0.10 * (1.0 - is_tent));
            let tent_depth = clamp(-local_pos.y, 0.0, 1.0);
            let tent_sway = vec3<f32>(
                sin(t * 2.8 + seed_ph + local_pos.y * 5.2),
                0.0,
                cos(t * 2.4 + seed_ph + local_pos.y * 4.8),
            ) * (0.095 * tent_depth * tent_depth * is_tent);
            return world_pos + bell_expand + tent_sway;
        }
        // Tropical schooling fish: steady head, smooth S-wave sinusoidal tail propulsion!
        let tail_w = clamp((0.16 - local_pos.z) * 1.45, 0.0, 1.45);
        let swim_phase = t * 9.5 + seed_ph - local_pos.z * 5.4;
        let side = normalize(obj.model[0].xyz);
        return world_pos + side * (sin(swim_phase) * 0.088 * tail_w * tail_w);
    }
    if (obj.flags.w <= 0.001) {
        return world_pos;
    }
    let t = frame.eye_time.w;
    // Calm, smooth tropical breeze (world-height weighted so static batched trees sway gently without pixel jitter!)
    let h_weight = clamp((world_pos.y - 1.2) * 0.14, 0.18, 1.15);
    let gust = sin(t * 1.15 + world_pos.x * 0.22 + world_pos.z * 0.18);
    let amp = obj.flags.w * h_weight * (0.028 + 0.024 * frame.bath_meta.w);
    return world_pos + vec3<f32>(gust * amp, -abs(gust) * amp * 0.08, cos(t * 0.92 + world_pos.x * 0.25) * amp * 0.55);
}

// ---------------------------------------------------------------------------
// Pass 1: Dual-Cascade Shadow Map Shaders (Pre-Filtered Foliage Shadows -> Zero Flickering!)
// ---------------------------------------------------------------------------
struct CsmOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn csm_near_vs(in: MeshIn) -> CsmOut {
    let wp0 = (obj.model * vec4<f32>(in.pos, 1.0)).xyz;
    let wp = apply_wind_sway(in.pos, wp0);
    return CsmOut(frame.csm_near_vp * vec4<f32>(wp, 1.0), in.uv);
}

@vertex
fn csm_far_vs(in: MeshIn) -> CsmOut {
    let wp0 = (obj.model * vec4<f32>(in.pos, 1.0)).xyz;
    let wp = apply_wind_sway(in.pos, wp0);
    return CsmOut(frame.csm_far_vp * vec4<f32>(wp, 1.0), in.uv);
}

@fragment
fn csm_alpha_fs(in: CsmOut) {
    // All foliage is now real 3D solid sculpted geometry -> zero discard, full hardware Early-Z!
}

// ---------------------------------------------------------------------------
// Pass 2a: Physical Atmosphere Sky & Underwater Backdrop
// ---------------------------------------------------------------------------
struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct GBufferOut {
    @location(0) hdr_color: vec4<f32>,
    @location(1) normal_depth: vec4<f32>, // xyz = world normal, w = linear view depth
};

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> SkyOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SkyOut;
    out.pos = vec4<f32>(p[vid], 0.0, 1.0);
    out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
    return out;
}


@fragment
fn sky_fs(in: SkyOut) -> GBufferOut {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let p_far = frame.inv_view_proj * vec4<f32>(ndc, 0.001, 1.0);
    let rd = normalize(p_far.xyz / p_far.w - frame.eye_time.xyz);

    var col: vec3<f32>;
    if (frame.cam_fwd.w > 0.5) {
        let depth_t = 1.0 - exp(min(frame.eye_time.y - frame.celestial.w, 0.0) * 0.049);
        let deep = vec3<f32>(0.012, 0.085, 0.135) * (1.0 - depth_t * 0.65);
        let up_glow = vec3<f32>(0.06, 0.34, 0.40) * pow(clamp(rd.y * 0.5 + 0.5, 0.0, 1.0), 1.6);
        let sdot = max(dot(rd, normalize(frame.sun_dir_int.xyz)), 0.0);
        col = (deep + up_glow + vec3<f32>(0.18, 0.45, 0.48) * pow(sdot, 10.0) * frame.sun_dir_int.w)
              * (1.0 - depth_t * 0.96) * mix(0.09, 1.0, frame.ui_fx.y);
    } else {
        col = physical_sky_color(rd);
    }
    return GBufferOut(vec4<f32>(col, 1.0), vec4<f32>(0.0, 1.0, 0.0, 600.0));
}

// ---------------------------------------------------------------------------
// Pass 2b: Dual-Cascade Fast 5-Tap Rotated Poisson PCF Soft Shadows (1024^2)
// ---------------------------------------------------------------------------
const POISSON5 = array<vec2<f32>, 5>(
    vec2<f32>( 0.00000000,  0.00000000),
    vec2<f32>(-0.82588581,  0.48771432), vec2<f32>( 0.86558609, -0.58890725),
    vec2<f32>(-0.24418410, -0.89938870), vec2<f32>( 0.41495938,  0.81387760),
);

fn sample_cascade(tex: texture_depth_2d, vp: mat4x4<f32>, world_pos: vec3<f32>, normal: vec3<f32>,
                  bias: f32, radius_texels: f32, pixel_xy: vec2<f32>, norm_off: f32) -> f32 {
    let lp = vp * vec4<f32>(world_pos + normal * norm_off, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let z = ndc.z;
    let in_bounds = uv.x > 0.004 && uv.x < 0.996 && uv.y > 0.004 && uv.y < 0.996 && z > 0.001 && z < 0.999;

    let ang = fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rot = mat2x2<f32>(ca, -sa, sa, ca);
    let texel = radius_texels / 1024.0;

    var sum = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let off = (rot * POISSON5[i]) * texel;
        let suv = clamp(uv + off, vec2<f32>(0.001), vec2<f32>(0.999));
        sum += textureSampleCompare(tex, shadow_samp, suv, clamp(z - bias, 0.0, 1.0));
    }
    return select(1.0, sum / 5.0, in_bounds);
}

fn sample_csm_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>,
                     view_dist: f32, pixel_xy: vec2<f32>, is_foliage: bool) -> f32 {
    let ndl = max(dot(normal, sun_dir), 0.0);
    let slope_bias = clamp(0.0008 + (1.0 - ndl) * 0.0022, 0.0006, 0.0034);
    // Offset foliage slightly sunward so curved fronds NEVER self-shadow into dark zebra stripes!
    let r_dir = select(normal, sun_dir, is_foliage);
    let r_off = select(0.055, 0.16, is_foliage);
    let s_near = sample_cascade(csm_near_tex, frame.csm_near_vp, world_pos, r_dir, slope_bias, 1.65, pixel_xy, r_off);
    let s_far = sample_cascade(csm_far_tex, frame.csm_far_vp, world_pos, r_dir, slope_bias * 1.45, 2.05, pixel_xy, r_off * 1.3);
    if (frame.screen_flags.z < 0.5) {
        return 1.0;
    }
    let split = frame.clip_center.z;
    let blend = smoothstep(split * 0.72, split * 1.05, view_dist);
    return mix(s_near, s_far, blend);
}

// ---------------------------------------------------------------------------
// M1 Silky-Smooth Dappled Underwater Light Pools & Refracted Caustic Web
// Returns vec4(caustic_r, caustic_g, caustic_b, dapple_sun_multiplier)
//   - Zero blocky bilinear grid steps! Uses C-infinity Gaussian cellular ridges
//     advected smoothly by live GPU-FFT ocean swells + depth-adaptive optical blur
//     + energy-conserving light/shadow pool interweaving!
// ---------------------------------------------------------------------------
fn fft_caustic_focus(xz: vec2<f32>, depth: f32, sun_dir: vec3<f32>) -> vec4<f32> {
    if (frame.ocean_flags.y < 0.5 || depth <= 0.02) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let t = frame.eye_time.w;
    // Project point along refracted sun ray back up to the wave surface y = 0
    let refr_sun = refract(-sun_dir, vec3<f32>(0.0, 1.0, 0.0), 1.0 / 1.333);
    let surf_xz = xz - refr_sun.xz * (depth / max(-refr_sun.y, 0.22));

    // Smooth large-scale live GPU-FFT swell advection (no finite-difference grid artifacts!)
    let fft_disp = sample_ocean_band(surf_xz, 1u).disp.xz * 0.28 + sample_ocean_band(surf_xz, 0u).disp.xz * 0.14;
    let warp_a = fbm2(surf_xz * 0.26 + vec2<f32>(t * 0.09, -t * 0.06));
    let warp_b = fbm2(surf_xz * 0.26 - vec2<f32>(t * 0.07, t * 0.08) + vec2<f32>(7.3, 4.1));
    let p_fluid = surf_xz + fft_disp + vec2<f32>(warp_a - 0.5, warp_b - 0.5) * 0.85;

    // 1. Broad energy-conserving dappled light & shadow pools (interweaving sunlit pools & cool troughs!)
    let p_pool1 = p_fluid * 0.34 + vec2<f32>(t * 0.14, -t * 0.09);
    let p_pool2 = p_fluid * 0.56 + vec2<f32>(-t * 0.11, t * 0.12) + vec2<f32>(3.7, 8.2);
    let sw1 = fbm2(p_pool1);
    let sw2 = fbm2(p_pool2);
    let pool_raw = smoothstep(0.24, 0.78, sw1 * 0.58 + sw2 * 0.42);
    // Dapple multiplier: dims defocused troughs to ~0.46x and boosts sunlit pools to ~1.48x!
    let depth_dapple = smoothstep(0.03, 0.45, depth) * exp(-depth * 0.075);
    let dapple_mult = mix(1.0, mix(0.46, 1.48, pool_raw), depth_dapple);

    // 2. Depth-adaptive silky Gaussian refracted caustic web (sharp near shallow, smoothly softened deeper!)
    let blur_d = clamp(depth * 0.022, 0.0, 0.14);
    let core_w = 0.095 + blur_d;
    let halo_w = 0.30 + blur_d * 1.85;

    let p1 = p_fluid * 0.62 + vec2<f32>(t * 0.12, -t * 0.08);
    let p2 = p_fluid * 1.05 + vec2<f32>(-t * 0.15, t * 0.11) + vec2<f32>(5.4, 2.9);
    // Subtle physical RGB chromatic dispersion along sun azimuth in shallow clear water
    let disp_dir = safe_normalize3(vec3<f32>(sun_dir.x, 0.0, sun_dir.z), vec3<f32>(0.7, 0.0, 0.7)).xz;
    let chrom = 0.026 * exp(-depth * 0.25);

    let l1_g = smooth_caustic_layer(p1, t * 0.85, core_w, halo_w);
    let l2_g = smooth_caustic_layer(p2, t * 1.10, core_w * 1.08, halo_w * 1.05);
    let l1_r = smooth_caustic_layer(p1 - disp_dir * chrom, t * 0.85, core_w, halo_w);
    let l1_b = smooth_caustic_layer(p1 + disp_dir * chrom, t * 0.85, core_w, halo_w);

    // Combine dual layers smoothly: soft glowing turquoise halo + delicate golden-aqua focal ribbons
    let web_r = l1_r.x * 0.68 + l2_g.x * 0.34 + (l1_r.y * 0.55 + l2_g.y * 0.32) * 0.42;
    let web_g = l1_g.x * 0.70 + l2_g.x * 0.36 + (l1_g.y * 0.55 + l2_g.y * 0.32) * 0.45;
    let web_b = l1_b.x * 0.66 + l2_g.x * 0.36 + (l1_b.y * 0.55 + l2_g.y * 0.32) * 0.50;

    // Brightest ribbons shine inside sunlit pools and melt gracefully into shadowed troughs!
    let pool_gate = mix(0.24, 1.38, pool_raw);
    let depth_fade = smoothstep(0.03, 0.35, depth) * exp(-depth * 0.12);
    let sun_vis = smoothstep(0.06, 0.26, sun_dir.y);
    let caust_rgb = vec3<f32>(web_r * 0.98, web_g * 1.08, web_b * 1.14) * pool_gate * depth_fade * sun_vis * 1.28;
    return vec4<f32>(caust_rgb, dapple_mult);
}

// ---------------------------------------------------------------------------
// M2 High-Precision Soft Dry Beach Sand & Fluid Wave-Swept Seabed Sand Evaluator
// ---------------------------------------------------------------------------
struct SurfProps {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: f32,
    sparkle: f32,
    soft_sand: f32, // 0..1 powdery dry sand mask for Oren-Nayar soft velvet diffuse!
};

// Gently sloped soft pillowed dry-beach hollows (smooth powdery sand, NEVER pitted concrete!)
fn sand_crater_field(p: vec2<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var md = 8.0;
    var best_seed = 0.5;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let h1 = hash21(n + g);
            let h2 = hash21(n + g + vec2<f32>(17.3, 43.9));
            let r = g + vec2<f32>(h1, h2) - f;
            let d2 = dot(r, r);
            if (d2 < md) {
                md = d2;
                best_seed = hash21(n + g + vec2<f32>(61.7, 13.2));
            }
        }
    }
    let d = sqrt(md);
    let c_mask = smoothstep(0.38, 0.78, best_seed);
    // Broad silky Gaussian pillow hollow + ultra-soft displaced sand drift shoulder
    let bowl = -exp(-(d * d) / 0.11) * 0.58;
    let rim = exp(-pow((d - 0.48) / 0.18, 2.0)) * 0.16;
    let h = (bowl + rim) * c_mask;
    let ao = 1.0 - exp(-(d * d) / 0.10) * 0.16 * c_mask;
    return vec2<f32>(h, ao);
}

// Fluid wave-swept braided underwater seabed sand ripples (Y-junction tuning-fork interweaving!)
// Completely distinct from dry beach hollows: water smoothly sweeps and lifts undulating sand waves!
fn seabed_ripple_height(xz: vec2<f32>) -> f32 {
    // Organic shore-aligned curved bay contour phase
    let shore_x = -2.2 + 2.85 * sin(xz.y * 0.055 + 0.65) + 1.35 * sin(xz.y * 0.145 - 0.85);
    let d_shore = xz.x - shore_x;
    // Fluid turbulence warp causes sand ridges to weave, fork (Y-junctions) & smoothly merge!
    let w1 = fbm2(xz * 0.24 + vec2<f32>(2.1, 5.4));
    let w2 = fbm2(xz * 0.52 - vec2<f32>(4.7, 1.8));
    let braid_mix = smoothstep(0.25, 0.75, w1);

    // Primary smooth asymmetric water-swept sand waves (~0.85m wavelength)
    let ph1 = d_shore * 7.2 + xz.y * 1.15 + w1 * 6.8 + w2 * 2.2;
    let r1 = sin(ph1) + 0.24 * sin(2.0 * ph1 - 0.45);

    // Secondary braided cross-current oscillation ripples (~0.42m wavelength, angled ~22 deg)
    let ph2 = d_shore * 13.8 - xz.y * 4.4 + w2 * 5.6 - w1 * 3.2;
    let r2 = sin(ph2) + 0.20 * sin(2.0 * ph2 + 0.35);

    // Smooth interweaving blend so ridges naturally bifurcate instead of repeating like wallpaper
    return r1 * mix(0.048, 0.028, braid_mix) + r2 * mix(0.014, 0.028, braid_mix);
}

fn evaluate_terrain_material(world_pos: vec3<f32>, base_n: vec3<f32>, view_dir: vec3<f32>,
                             sun_dir: vec3<f32>, dist: f32) -> SurfProps {
    let xz = world_pos.xz;
    let y = world_pos.y;
    let t = frame.eye_time.w;

    // 1. 5-Tier Coastal Swash Wetness & Multi-Zone Beach Stratification!
    let foam_s = sample_foam_state(xz);
    let sw = eval_swash(xz, t);
    let macro_n = fbm2(xz * 0.085);
    let shore_jitter = (fbm2(xz * 0.34) - 0.5) * 0.08;
    let wet_edge = sw.z + shore_jitter;
    let mirror_wet = clamp(max(1.0 - smoothstep(wet_edge - 0.06, wet_edge + 0.10, y), foam_s.y), 0.0, 1.0);
    let damp_band = (1.0 - smoothstep(wet_edge + 0.08, wet_edge + 0.42, y)) * (1.0 - mirror_wet * 0.65);
    let dry_factor = clamp(1.0 - mirror_wet * 0.92 - damp_band * 0.42, 0.0, 1.0);
    let sand_zone = (1.0 - smoothstep(1.65, 2.55, y)) * smoothstep(-0.12, 0.18, y);
    let sub_t = 1.0 - smoothstep(-0.26, 0.06, y - frame.celestial.w);

    // 2. Soft Pillow-Like Dry Beach Hollows (warm sunlit soft sand scoops, NEVER cold stone pits!)
    let dimple_fade = (1.0 - smoothstep(14.0, 44.0, dist)) * sand_zone;
    var crater_grad = vec2<f32>(0.0);
    var cavity_ao = 1.0;
    if (dimple_fade > 0.01) {
        let de = 0.070;
        let c0 = sand_crater_field(xz * 0.78) * 0.72 + sand_crater_field(xz * 1.95 + vec2<f32>(7.3, 2.9)) * 0.28;
        let cx = sand_crater_field((xz + vec2<f32>(de, 0.0)) * 0.78) * 0.72
               + sand_crater_field((xz + vec2<f32>(de, 0.0)) * 1.95 + vec2<f32>(7.3, 2.9)) * 0.28;
        let cz = sand_crater_field((xz + vec2<f32>(0.0, de)) * 0.78) * 0.72
               + sand_crater_field((xz + vec2<f32>(0.0, de)) * 1.95 + vec2<f32>(7.3, 2.9)) * 0.28;
        let soft_k = clamp(0.12 + 0.88 * dry_factor, 0.10, 1.0);
        crater_grad = vec2<f32>(cx.x - c0.x, cz.x - c0.x) / de * 0.34 * dimple_fade * soft_k;
        cavity_ao = mix(1.0, clamp(c0.y, 0.74, 1.0), dimple_fade * soft_k);
    }

    // 3. Real-Time Dynamic Player Footprint Craters carved into soft sand!
    let fp = foam_s.z * sand_zone;
    var fp_grad = vec2<f32>(0.0);
    if (fp > 0.005 || (dist < 18.0 && sand_zone > 0.02)) {
        let fpe = 0.125;
        let fp_px = sample_foam_state(xz + vec2<f32>(fpe, 0.0)).z;
        let fp_mx = sample_foam_state(xz - vec2<f32>(fpe, 0.0)).z;
        let fp_pz = sample_foam_state(xz + vec2<f32>(0.0, fpe)).z;
        let fp_mz = sample_foam_state(xz - vec2<f32>(0.0, fpe)).z;
        fp_grad = vec2<f32>(fp_mx - fp_px, fp_mz - fp_pz) * 2.4 * sand_zone;
        cavity_ao *= (1.0 - fp * 0.30);
    }

    // 4a. Dry Beach Asymmetric Wind-Sculpted Aeolian Sand Ripples (silky golden sunlit wind waves!)
    let ripple_fade = 1.0 - smoothstep(12.0, 48.0, dist);
    let warp1 = fbm2(xz * 0.24);
    let warp2 = fbm2(xz * 0.58 + vec2<f32>(5.2, 1.7));
    let dry_ripple_mask = (0.48 + 0.52 * smoothstep(0.12, 0.72, warp1)) * smoothstep(wet_edge + 0.06, wet_edge + 0.38, y) * (1.0 - smoothstep(1.68, 2.42, y));
    let r_phase1 = xz.x * 4.2 + xz.y * 1.35 + warp1 * 5.2 + warp2 * 2.1;
    let r_phase2 = xz.x * 8.0 - xz.y * 2.4 + warp2 * 4.4;
    let dr_dx = ((cos(r_phase1) + 0.42 * cos(2.0 * r_phase1)) * 0.22 + cos(r_phase2) * 0.055) * ripple_fade * dry_ripple_mask;
    let dr_dz = ((cos(r_phase1) + 0.42 * cos(2.0 * r_phase1)) * 0.072 - cos(r_phase2) * 0.024) * ripple_fade * dry_ripple_mask;

    // 4b. Underwater Fluid Wave-Swept Braided Seabed Sand Ripples (completely distinct from dry beach!)
    var sb_grad = vec2<f32>(0.0);
    var sb_crest = 0.5;
    let sb_fade = (1.0 - smoothstep(14.0, 48.0, dist)) * sub_t;
    if (sb_fade > 0.01) {
        let sbe = 0.055;
        let h0 = seabed_ripple_height(xz);
        let hx = seabed_ripple_height(xz + vec2<f32>(sbe, 0.0));
        let hz = seabed_ripple_height(xz + vec2<f32>(0.0, sbe));
        sb_grad = vec2<f32>(hx - h0, hz - h0) / sbe * 1.38 * sb_fade;
        sb_crest = clamp(h0 * 9.5 + 0.5, 0.0, 1.0);
    }

    // 4c. Fine Powdery Coral-Sand Micro-Grain (silky tactile powder underfoot + subtle close underwater grain!)
    let grain_fade_m = (1.0 - smoothstep(2.2, 11.5, dist)) * (1.0 - sub_t * 0.45);
    let grain_fade_f = (1.0 - smoothstep(0.9, 5.2, dist)) * (1.0 - sub_t * 0.48);
    var grain_bump = vec2<f32>(0.0);
    if (grain_fade_m > 0.01) {
        let g_eps1 = 0.012;
        let g0 = value_noise(xz * 90.0);
        let gx = value_noise((xz + vec2<f32>(g_eps1, 0.0)) * 90.0);
        let gz = value_noise((xz + vec2<f32>(0.0, g_eps1)) * 90.0);
        grain_bump = vec2<f32>(gx - g0, gz - g0) * 1.05 * grain_fade_m;
        if (grain_fade_f > 0.01) {
            let g_fine0 = value_noise(xz * 215.0 + vec2<f32>(11.3, 5.7));
            let g_finex = value_noise((xz + vec2<f32>(0.0045, 0.0)) * 215.0 + vec2<f32>(11.3, 5.7));
            let g_finez = value_noise((xz + vec2<f32>(0.0, 0.0045)) * 215.0 + vec2<f32>(11.3, 5.7));
            grain_bump += vec2<f32>(g_finex - g_fine0, g_finez - g_fine0) * 0.72 * grain_fade_f;
        }
    }

    let wet_smooth = mix(1.0, 0.12, mirror_wet);
    var n = safe_normalize3(base_n + vec3<f32>(
        -(dr_dx + sb_grad.x + grain_bump.x * wet_smooth + crater_grad.x + fp_grad.x),
        0.0,
        -(dr_dz + sb_grad.y + grain_bump.y * wet_smooth + crater_grad.y + fp_grad.y),
    ), base_n);

    // 5. Layered Multi-Zone Tropical Coral Beach & Water-Sorted Seabed Palette!
    let fine_n = value_noise(xz * 9.5);
    let pebble_n = value_noise(xz * 26.0 + vec2<f32>(3.1, 7.4));
    let grain_speck = hash21(floor(xz * 135.0));

    // Tier 3: Warm creamy-ivory sunlit powdery coral beach sand (warmer & silkier than stone!)
    let dry_ivory = vec3<f32>(0.93, 0.83, 0.61);
    let dry_gold = vec3<f32>(0.81, 0.67, 0.45);
    let dry_sand_base = mix(dry_ivory, dry_gold, macro_n * 0.52 + fine_n * 0.48);
    // Tier 2: Warm honey-caramel damp mid-tide sand
    let damp_sand_base = mix(vec3<f32>(0.64, 0.49, 0.29), vec3<f32>(0.52, 0.38, 0.22), fine_n);
    var sand_col = mix(dry_sand_base, damp_sand_base, damp_band * 0.78);

    // Delicate fine warm coral-quartz flecks (soft creamy-amber powder contrast, zero grey gravel!)
    let grain_tint = mix(vec3<f32>(0.91, 0.87, 0.80), vec3<f32>(1.07, 1.04, 0.99), grain_speck);
    sand_col *= mix(vec3<f32>(1.0), grain_tint, grain_fade_m * 0.72 * wet_smooth);

    // High-tide shell-grit & broken-coral strandline
    let strandline = exp(-pow((y - (wet_edge + 0.13)) / 0.085, 2.0));
    let shell_fleck = smoothstep(0.80, 0.95, pebble_n) * (0.22 + 0.78 * strandline) * grain_fade_m;
    sand_col = mix(sand_col, vec3<f32>(0.95, 0.90, 0.82), shell_fleck * 0.42);
    let wrack_line = smoothstep(0.68, 0.92, fbm2(xz * 2.2)) * strandline * 0.26;
    sand_col = mix(sand_col, vec3<f32>(0.24, 0.18, 0.10), wrack_line);

    // Tier 0: Water-sorted braided seabed sand (pale sunlit coral-sand crests vs warm shell-hash troughs -> deeper seagrass!)
    let sb_crest_col = vec3<f32>(0.72, 0.64, 0.45);
    let sb_trough_col = vec3<f32>(0.45, 0.39, 0.26);
    var seabed_sand = mix(sb_trough_col, sb_crest_col, sb_crest);
    let deep_seagrass = mix(vec3<f32>(0.26, 0.34, 0.24), vec3<f32>(0.11, 0.21, 0.17), macro_n);
    let shelf_cover = smoothstep(-0.8, -4.0, y) * (1.0 - smoothstep(8.0, 12.0, -y));
    seabed_sand = mix(seabed_sand, deep_seagrass, shelf_cover * (0.40 + 0.60 * macro_n));
    let slope_silt = mix(vec3<f32>(0.30, 0.33, 0.35), vec3<f32>(0.19, 0.21, 0.24), macro_n);
    seabed_sand = mix(seabed_sand, slope_silt, smoothstep(8.0, 24.0, -y));
    sand_col = mix(sand_col, seabed_sand, sub_t);
    let inlet = max(exp(-pow((xz.y + 227.0) / 18.0, 2.0)),
                    max(exp(-pow((xz.y - 74.0) / 16.0, 2.0)), exp(-pow((xz.y - 233.0) / 21.0, 2.0))));
    let tidal_flat = (1.0 - smoothstep(0.14, 0.58, abs(y)))
                   * max(inlet, smoothstep(0.42, 0.72, value_noise(vec2<f32>(xz.y * 0.069, 0.42))));
    let tidal_mud = mix(vec3<f32>(0.38, 0.31, 0.24), vec3<f32>(0.50, 0.41, 0.31), fine_n);
    sand_col = mix(sand_col, tidal_mud, tidal_flat * 0.75);

    // Warm golden-ochre bounced hollow tint (soft sand hollows glow warm honey-gold inside, never cold grey!)
    let warm_hollow = mix(vec3<f32>(0.84, 0.72, 0.54), vec3<f32>(1.0), cavity_ao);
    sand_col *= warm_hollow;

    // Tier 1: Rich dark caramel mirror-glossy wet swash sand where waves surge & recede!
    let eff_wet = clamp(max(mirror_wet, fp * 0.58), 0.0, 1.0);
    let wet_tint = vec3<f32>(0.34, 0.29, 0.24);
    sand_col = mix(sand_col, sand_col * wet_tint, eff_wet * (1.0 - sub_t * 0.45));

    // Tier 4 & 5: Inland coastal dune grass -> lush tropical palm-grove jungle floor
    let grass_t = smoothstep(1.52 + (macro_n - 0.5) * 0.55, 2.55 + (macro_n - 0.5) * 0.45, y);
    let forest_t = smoothstep(2.85 + (macro_n - 0.5) * 0.50, 3.75, y);
    let dune_grass = mix(vec3<f32>(0.24, 0.38, 0.12), vec3<f32>(0.15, 0.29, 0.09), fine_n);
    let forest_floor = mix(vec3<f32>(0.12, 0.23, 0.07), vec3<f32>(0.18, 0.13, 0.08), fbm2(xz * 0.42));

    var albedo = mix(sand_col, dune_grass, grass_t);
    albedo = mix(albedo, forest_floor, forest_t);

    let dry_rough = mix(0.96, 0.44, damp_band);
    let sand_rough = mix(dry_rough, 0.055, eff_wet * (1.0 - grass_t));
    let roughness = mix(sand_rough, 0.88, grass_t);
    let soft_sand = (1.0 - grass_t) * (1.0 - sub_t) * dry_factor;

    // 6. Delicate Sunlit Quartz Sand Sparkle Glints (crisp micro-crystals on warm dry powdery sand)
    var sparkle = 0.0;
    let sparkle_zone = (1.0 - grass_t) * (1.0 - sub_t) * (1.0 - smoothstep(1.5, 18.0, dist)) * (1.0 - mirror_wet * 0.72);
    if (sparkle_zone > 0.01) {
        let grid_cell = floor(world_pos * 78.0);
        let rnd = hash33(grid_cell);
        let micro_n = safe_normalize3(n + (rnd - 0.5) * 0.58, n);
        let h_vec = safe_normalize3(sun_dir + view_dir, n);
        let glint = pow(max(dot(micro_n, h_vec), 0.0), 210.0);
        sparkle = glint * smoothstep(0.64, 0.98, rnd.z) * sparkle_zone * 2.4;
    }

    return SurfProps(albedo, n, 0.0, roughness, 0.0, sparkle, soft_sand);
}

// ---------------------------------------------------------------------------
// PBR Procedural Material Evaluator for Props, Trees, Rocks, Guns, Fish, Cabin
// ---------------------------------------------------------------------------
fn procedural_pattern(uv: vec2<f32>, world_pos: vec3<f32>, tex_id: f32, scale: f32) -> f32 {
    if (tex_id < 0.5) {
        return 1.0;
    }
    if (tex_id < 1.5) {
        let c = (i32(floor(uv.x * scale)) + i32(floor(uv.y * scale))) & 1;
        return select(0.76, 1.06, c == 0);
    }
    if (tex_id < 2.5) {
        let s = sin(uv.y * scale * 6.2831853 + world_pos.x * 1.4);
        return 0.88 + 0.14 * s;
    }
    // Wood / organic grain
    let rings = sin(uv.x * scale * 16.0 + fbm2(world_pos.xz * 2.4 + uv * 3.0) * 3.5);
    return 0.84 + 0.16 * rings;
}

// ---------------------------------------------------------------------------
// Pass 2c: Main Opaque Vertex & Fragment Shaders
// ---------------------------------------------------------------------------
struct OpaqueOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) view_z: f32,
};

@vertex
fn opaque_vs(in: MeshIn) -> OpaqueOut {
    let wp0 = (obj.model * vec4<f32>(in.pos, 1.0)).xyz;
    let wp = apply_wind_sway(in.pos, wp0);
    let m3 = mat3x3<f32>(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
    let wn = safe_normalize3(m3 * in.nrm, vec3<f32>(0.0, 1.0, 0.0));
    let clip = frame.view_proj * vec4<f32>(wp, 1.0);
    return OpaqueOut(clip, wp, wn, in.uv, clip.w);
}

fn ggx_distribution(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-5);
}

fn smith_geometry(ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let gv = ndv / (ndv * (1.0 - k) + k);
    let gl = ndl / (ndl * (1.0 - k) + k);
    return gv * gl;
}

// Crafted coastal cedar / aged teak timber evaluator: flowing cathedral rings, wood knots & fiber bump!
// wood_scale < 3.5 => structural vertical posts / beams (vertical grain, no horizontal clapboard cuts!)
// wood_scale >= 3.5 => horizontal deck planks & cabin clapboards (board seams + cathedral rings!)
fn eval_crafted_wood(world_pos: vec3<f32>, n_in: vec3<f32>, dist: f32,
                     base_in: vec3<f32>, rough_in: f32, wood_scale: f32) -> SurfProps {
    let an = abs(n_in);
    let is_post_beam = (wood_scale < 3.5) && (an.y < 0.75);
    var p_along = 0.0;
    var p_across = 0.0;
    var board_coord = 0.0;
    var board_scale = 3.3;

    if (an.y >= an.x && an.y >= an.z) {
        // Horizontal planks (pier deck, cabin porch, tabletop): grain runs along Z, individual boards across X
        p_along = world_pos.z;
        p_across = world_pos.x;
        board_coord = world_pos.x;
        board_scale = 3.32;
    } else if (is_post_beam) {
        // Vertical pilings, bollards & porch timber posts: continuous vertical wood grain along Y!
        p_along = world_pos.y;
        p_across = select(world_pos.x, world_pos.z, an.x >= an.z) + world_pos.x * 0.35;
        board_coord = floor(world_pos.x * 0.5) + floor(world_pos.z * 0.5) * 7.0;
        board_scale = 1.0;
    } else if (an.x >= an.z) {
        // X-facing clapboards: grain runs horizontally along Z, courses stacked along Y
        p_along = world_pos.z;
        p_across = world_pos.y;
        board_coord = world_pos.y;
        board_scale = 3.70;
    } else {
        // Z-facing clapboards: grain runs along X, courses stacked along Y
        p_along = world_pos.x;
        p_across = world_pos.y;
        board_coord = world_pos.y;
        board_scale = 3.70;
    }

    let b_id = floor(board_coord * board_scale);
    let b_frac = fract(board_coord * board_scale);
    let b_rnd1 = hash21(vec2<f32>(b_id, 13.7));
    let b_rnd2 = hash21(vec2<f32>(b_id, 47.3));

    // Soft beveled plank seam shadow groove on clapboards & deck planks (none on solid vertical posts!)
    let seam = select(smoothstep(0.0, 0.055, b_frac) * smoothstep(0.0, 0.055, 1.0 - b_frac), 1.0, is_post_beam);

    // Local plank UV offset per board so adjacent planks NEVER repeat identical grain!
    let gp = vec2<f32>(p_along * 0.52 + b_rnd1 * 17.0, p_across * 6.4 + b_rnd2 * 9.0);
    let swirl = fbm2(vec2<f32>(gp.x * 1.10, gp.y * 0.35));

    // Procedural organic wood knots (localized dark oval knots that gracefully bend wood grain around them!)
    let knot_cell = floor(vec2<f32>(gp.x * 0.85, gp.y * 0.22));
    let knot_f = fract(vec2<f32>(gp.x * 0.85, gp.y * 0.22)) - 0.5;
    let knot_seed = hash21(knot_cell + vec2<f32>(3.1, 7.7));
    let has_knot = smoothstep(0.78, 0.88, knot_seed);
    let knot_d = length(knot_f * vec2<f32>(1.0, 2.3));
    let knot_warp = exp(-knot_d * knot_d * 18.0) * 1.45 * has_knot;
    let knot_core = smoothstep(0.14, 0.04, knot_d) * has_knot;

    // Refined natural cathedral annual growth rings (soft organic contrast, never harsh ink lines!)
    let ring_phase = gp.y * 2.15 + swirl * 4.2 + sin(gp.x * 2.2 + b_rnd1 * 6.28) * 0.90 + knot_warp;
    let ring_f = fract(ring_phase);
    let latewood = smoothstep(0.56, 0.85, ring_f) * (1.0 - smoothstep(0.88, 0.99, ring_f));
    let fine_fiber = value_noise(vec2<f32>(gp.x * 6.5, gp.y * 16.0));
    let grain_fade = 1.0 - smoothstep(6.0, 26.0, dist);

    // Rich warm coastal cedar / aged honey-teak multi-tone palette
    let board_warmth = mix(vec3<f32>(0.90, 0.87, 0.84), vec3<f32>(1.12, 1.04, 0.95), b_rnd1);
    let early_col = base_in * board_warmth * vec3<f32>(1.13, 1.06, 0.96);
    let late_col = base_in * board_warmth * vec3<f32>(0.68, 0.58, 0.48);
    var col = mix(early_col, late_col, latewood * (0.48 + 0.34 * grain_fade));
    col *= mix(0.93, 1.07, fine_fiber * grain_fade + 0.5 * (1.0 - grain_fade));
    col = mix(col, base_in * vec3<f32>(0.32, 0.24, 0.17), knot_core * 0.72);
    col *= mix(0.58, 1.0, seam);

    // Subtle weathered silver-sunbleach on upward-facing dry outdoor deck boards
    let sun_bleach = smoothstep(0.45, 1.2, world_pos.y) * smoothstep(0.65, 0.95, n_in.y) * fbm2(world_pos.xz * 0.85);
    col = mix(col, vec3<f32>(0.36, 0.31, 0.25), sun_bleach * 0.20);

    // Distance-antialiased anisotropic wood grain micro-normal bump!
    var n = n_in;
    if (grain_fade > 0.01) {
        let dg = (latewood - 0.35) * 0.18 + (fine_fiber - 0.5) * 0.12;
        let seam_slope = select((smoothstep(0.0, 0.06, b_frac) - smoothstep(0.94, 1.0, b_frac)) * 0.24, 0.0, is_post_beam);
        if (an.y >= an.x && an.y >= an.z) {
            n = safe_normalize3(n + vec3<f32>((dg + seam_slope) * grain_fade, 0.0, (fine_fiber - 0.5) * 0.05 * grain_fade), n_in);
        } else if (is_post_beam) {
            n = safe_normalize3(n + vec3<f32>(dg * grain_fade, (fine_fiber - 0.5) * 0.05 * grain_fade, dg * grain_fade), n_in);
        } else {
            n = safe_normalize3(n + vec3<f32>(0.0, (dg + seam_slope) * grain_fade, (fine_fiber - 0.5) * 0.06 * grain_fade), n_in);
        }
    }

    // Satin latewood vs matte earlywood + rich dark glossy tide-wet pilings near water!
    var rough = mix(clamp(rough_in + 0.08, 0.38, 0.92), clamp(rough_in - 0.16, 0.30, 0.74), latewood * grain_fade);
    let wet_wood = 1.0 - smoothstep(-0.04, 0.56, world_pos.y - frame.celestial.w);
    col *= mix(1.0, 0.42, wet_wood);
    rough = mix(rough, 0.18, wet_wood);
    return SurfProps(col, n, 0.0, rough, 0.0, 0.0, 0.0);
}

// High-Resolution World-Space Tactile Tropical Tree Bark (Coconut palm, Banyan, Banana)
// Properly scaled /eps normal gradients -> razor-crisp rough woody fissures & ridges up close!
fn eval_tropical_bark(world_pos: vec3<f32>, uv: vec2<f32>, n_in: vec3<f32>, dist: f32,
                      base_in: vec3<f32>, rough_in: f32, bark_style: f32) -> SurfProps {
    let fade_m = 1.0 - smoothstep(6.0, 30.0, dist);
    let fade_f = 1.0 - smoothstep(2.5, 14.0, dist);
    let w = triplanar_weights(n_in);
    var col = base_in;
    var n = n_in;
    var rough = rough_in;

    if (bark_style >= 4.5) {
        // High-Res Coconut Palm Bark: synced to 3D stepped leaf-scar collars + deep crisp fibrous splits!
        // Trunk has 18 geometric collar cycles across uv.y in [0..14] -> exact phase sync (no mismatched painted bars!)
        let ring_warp = (fbm2(vec2<f32>(uv.x * 8.0, uv.y * 1.4)) - 0.5) * 0.16;
        let ring_v = fract(uv.y * 1.285 + ring_warp);
        // Razor-crisp narrow dark scar undercut crease + rough flaking pale collar ridge!
        let scar_crease = smoothstep(0.0, 0.048, ring_v) * smoothstep(0.0, 0.040, 1.0 - ring_v);
        let scar_lip = exp(-pow((ring_v - 0.10) / 0.065, 2.0));

        // High-frequency crisp vertical dry palm wood fibers, splits & rough bark flakes!
        let fib_u = uv.x * 24.0;
        let fib_v = uv.y * 2.2;
        let splits_raw = fbm2(vec2<f32>(fib_u * 1.6, fib_v * 0.9));
        let deep_split = smoothstep(0.24, 0.62, splits_raw);
        let fine_strands = value_noise(vec2<f32>(uv.x * 135.0, uv.y * 14.0));
        let rough_flaking = tri_noise(world_pos, w, 62.0);
        let micro_grit = tri_noise(world_pos, w, 145.0);

        // Authentic sun-weathered silvery-tan & raw-umber dry coconut palm bark palette
        let weathered_tan = base_in * vec3<f32>(1.46, 1.40, 1.32);
        let dry_umber = base_in * vec3<f32>(0.86, 0.74, 0.60);
        let fissure_dark = base_in * vec3<f32>(0.24, 0.18, 0.13);

        col = mix(dry_umber, weathered_tan, scar_lip * 0.58 + deep_split * 0.42);
        col = mix(fissure_dark, col, clamp(scar_crease * (0.28 + 0.72 * deep_split), 0.0, 1.0));
        col *= mix(0.76, 1.18, (fine_strands * 0.55 + rough_flaking * 0.30 + micro_grit * 0.15) * fade_m + 0.5 * (1.0 - fade_m));
        let base_dust = (1.0 - smoothstep(0.5, 2.1, world_pos.y)) * smoothstep(0.35, 0.78, splits_raw);
        col = mix(col, vec3<f32>(0.54, 0.46, 0.33), base_dust * 0.30);

        // Fast crisp fibrous bark normal perturbation (single-octave gradient -> 4x faster on GPU!)
        if (fade_m > 0.01) {
            let du = 0.008;
            let dv = 0.018;
            let f0 = value_noise(vec2<f32>(uv.x * 46.0, uv.y * 3.8)) * 0.60 + fine_strands * 0.40 * fade_f;
            let fu = value_noise(vec2<f32>((uv.x + du) * 46.0, uv.y * 3.8)) * 0.60
                   + value_noise(vec2<f32>((uv.x + du) * 135.0, uv.y * 14.0)) * 0.40 * fade_f;
            let rv_y = fract((uv.y + dv) * 1.285 + ring_warp);
            let lip_d = exp(-pow((rv_y - 0.10) / 0.065, 2.0)) - scar_lip;
            let df_u = (f0 - fu) * 2.2;
            let tang = safe_normalize3(cross(vec3<f32>(0.0, 1.0, 0.0), n_in), vec3<f32>(1.0, 0.0, 0.0));
            let grad = clamp(tang * df_u + vec3<f32>(0.0, -lip_d * 0.75, 0.0), vec3<f32>(-0.85), vec3<f32>(0.85));
            n = safe_normalize3(n + grad * fade_m, n_in);
        }
        rough = mix(0.97, 0.84, scar_lip * 0.5 + deep_split * 0.5);
    } else if (bark_style < 2.5) {
        // High-Res Tropical Banana Pseudostem: overlapping glossy fibrous leaf sheaths + papery dried margins!
        let sh_p = vec2<f32>(uv.x * 16.0 + tri_noise(world_pos, w, 3.2) * 0.45, world_pos.y * 3.4);
        let sh_f = fract(sh_p.y + 0.35 * sin(sh_p.x));
        let dried_edge = exp(-pow((sh_f - 0.08) / 0.050, 2.0));
        let fiber_v = value_noise(vec2<f32>(uv.x * 110.0, world_pos.y * 12.0));
        let sheath_var = 0.82 + 0.24 * sin(sh_p.x * 1.6);
        col = base_in * sheath_var * mix(0.84, 1.14, fiber_v * fade_m + 0.5 * (1.0 - fade_m));
        col = mix(col, vec3<f32>(0.34, 0.24, 0.12), dried_edge * 0.68);
        if (fade_m > 0.01) {
            let fn_x = value_noise(vec2<f32>((uv.x + 0.008) * 110.0, world_pos.y * 12.0)) - fiber_v;
            n = safe_normalize3(n + vec3<f32>(fn_x * 1.4, (dried_edge - 0.25) * 0.48, fn_x * 1.4) * fade_m, n_in);
        }
        rough = mix(0.46, 0.88, dried_edge);
    } else {
        // High-Res Gnarled Banyan Bark: deep vertical fissures + flaking woody bark ridges + moss/lichen!
        let bp = vec3<f32>(world_pos.x * 12.0, world_pos.y * 2.8, world_pos.z * 12.0);
        let ridge_n = tri_fbm(bp, w, 0.85);
        let fissure = smoothstep(0.24, 0.68, ridge_n);
        let fine_g = tri_noise(world_pos, w, 58.0);
        let grit = tri_noise(world_pos, w, 135.0);
        col = mix(base_in * 0.30, base_in * 1.26, fissure);
        col *= mix(0.80, 1.18, (fine_g * 0.65 + grit * 0.35) * fade_m + 0.5 * (1.0 - fade_m));
        let moss = (1.0 - smoothstep(0.5, 2.4, world_pos.y)) * smoothstep(0.40, 0.74, tri_noise(world_pos, w, 1.8));
        let lichen = smoothstep(1.2, 3.2, world_pos.y) * smoothstep(0.62, 0.86, tri_noise(world_pos + vec3<f32>(4.1, 0.0, 2.3), w, 3.4));
        col = mix(col, vec3<f32>(0.08, 0.19, 0.06), moss * 0.52);
        col = mix(col, vec3<f32>(0.32, 0.36, 0.24), lichen * 0.36);
        if (fade_m > 0.01) {
            let eps = 0.012;
            let h0 = tri_noise(bp, w, 1.2) * 0.65 + fine_g * 0.35 * fade_f;
            let hx = tri_noise(bp + vec3<f32>(eps * 12.0, 0.0, 0.0), w, 1.2) * 0.65 + tri_noise(world_pos + vec3<f32>(eps, 0.0, 0.0), w, 58.0) * 0.35 * fade_f;
            let hz = tri_noise(bp + vec3<f32>(0.0, 0.0, eps * 12.0), w, 1.2) * 0.65 + tri_noise(world_pos + vec3<f32>(0.0, 0.0, eps), w, 58.0) * 0.35 * fade_f;
            let grad = clamp(vec3<f32>(h0 - hx, 0.0, h0 - hz) * 2.8, vec3<f32>(-0.85), vec3<f32>(0.85));
            n = safe_normalize3(n + grad * fade_m, n_in);
        }
        rough = mix(0.96, 0.84, fissure);
    }
    return SurfProps(col, n, 0.0, rough, 0.0, 0.0, 0.0);
}

// High-Resolution 3D Triplanar Coastal Granite / Basalt Rock Evaluator
// Crisp chipped stone micro-relief + natural weathered basalt strata (fast & zero marbled swirl artifacts!)
fn eval_hq_rock(world_pos: vec3<f32>, n_in: vec3<f32>, view_dir: vec3<f32>, sun_dir: vec3<f32>,
                dist: f32, base_in: vec3<f32>, rough_in: f32, metal_in: f32) -> SurfProps {
    let w = triplanar_weights(n_in);
    let fade_m = 1.0 - smoothstep(10.0, 46.0, dist);
    let fade_f = 1.0 - smoothstep(3.5, 20.0, dist);

    // 1. Weathered coastal basalt strata + crisp angular rock fractures (no zebra marble swirls!)
    let macro_r = tri_fbm(world_pos, w, 0.95);
    let mid_r = tri_noise(world_pos + vec3<f32>(3.7, -1.9, 5.2), w, 5.2);
    let strata_ph = world_pos.y * 5.8 + world_pos.x * 0.95 - world_pos.z * 0.75 + macro_r * 2.8;
    let strata = smoothstep(-0.35, 0.45, sin(strata_ph) + 0.32 * sin(strata_ph * 2.2));
    let cleft = smoothstep(0.08, 0.44, abs(tri_noise(world_pos * 1.9 + vec3<f32>(macro_r * 0.7), w, 2.4) - 0.5));

    // 2. Crisp high-frequency chipped volcanic stone & natural fine granite grain (16x, 48x, 140x!)
    let chip = tri_noise(world_pos, w, 16.0);
    let rough_stone = tri_noise(world_pos + vec3<f32>(11.2, 4.7, 7.9), w, 48.0);
    let fine_grain = tri_noise(world_pos, w, 140.0);

    // Authentic coastal granite/basalt palette (warm weathered stone shoulders + cool deep slate ledges)
    let mineral_tint = mix(vec3<f32>(0.72, 0.75, 0.79), vec3<f32>(1.10, 1.02, 0.90), strata * 0.48 + macro_r * 0.52);
    var col = base_in * mineral_tint;
    col *= mix(0.56, 1.12, cleft * (0.65 + 0.35 * mid_r));
    let grain_mod = mix(0.76, 1.22, (chip * 0.42 + rough_stone * 0.36 + fine_grain * 0.22) * fade_m + 0.5 * (1.0 - fade_m));
    col *= grain_mod;

    // Wet glossy dark basalt tide zone + sea moss + dry coastal lichen
    let wet_rock = 1.0 - smoothstep(-0.08, 0.78, world_pos.y - frame.celestial.w);
    let moss = smoothstep(0.45, -0.35, world_pos.y) * smoothstep(0.28, 0.82, n_in.y) * smoothstep(0.32, 0.72, mid_r);
    let lichen = smoothstep(0.85, 2.3, world_pos.y) * smoothstep(0.55, 0.90, n_in.y) * smoothstep(0.50, 0.78, macro_r);
    col = mix(col, vec3<f32>(0.055, 0.155, 0.068), moss * 0.68);
    col = mix(col, vec3<f32>(0.29, 0.32, 0.20), lichen * 0.42);
    col *= mix(1.0, 0.38, wet_rock);
    let rough = mix(mix(0.95, 0.74, chip * 0.5 + strata * 0.5), 0.10, wet_rock);

    // 3. Fast Multi-Scale Triplanar Chiseled Rock Normal Mapping (3x faster than 4x tri_fbm!)
    var n = n_in;
    if (fade_m > 0.01) {
        let e1 = 0.012;
        let h0 = mid_r * 0.36 + chip * 0.34 + rough_stone * 0.20 * fade_f + fine_grain * 0.10 * fade_f;
        let hx = tri_noise(world_pos + vec3<f32>(e1 + 3.7, -1.9, 5.2), w, 5.2) * 0.36
               + tri_noise(world_pos + vec3<f32>(e1, 0.0, 0.0), w, 16.0) * 0.34
               + tri_noise(world_pos + vec3<f32>(e1 + 11.2, 4.7, 7.9), w, 48.0) * 0.20 * fade_f
               + tri_noise(world_pos + vec3<f32>(e1, 0.0, 0.0), w, 140.0) * 0.10 * fade_f;
        let hy = tri_noise(world_pos + vec3<f32>(3.7, e1 - 1.9, 5.2), w, 5.2) * 0.36
               + tri_noise(world_pos + vec3<f32>(0.0, e1, 0.0), w, 16.0) * 0.34
               + tri_noise(world_pos + vec3<f32>(11.2, e1 + 4.7, 7.9), w, 48.0) * 0.20 * fade_f
               + tri_noise(world_pos + vec3<f32>(0.0, e1, 0.0), w, 140.0) * 0.10 * fade_f;
        let hz = tri_noise(world_pos + vec3<f32>(3.7, -1.9, e1 + 5.2), w, 5.2) * 0.36
               + tri_noise(world_pos + vec3<f32>(0.0, 0.0, e1), w, 16.0) * 0.34
               + tri_noise(world_pos + vec3<f32>(11.2, 4.7, e1 + 7.9), w, 48.0) * 0.20 * fade_f
               + tri_noise(world_pos + vec3<f32>(0.0, 0.0, e1), w, 140.0) * 0.10 * fade_f;
        let strata_dy = cos(strata_ph) * 0.16;
        let grad = clamp(vec3<f32>(h0 - hx, h0 - hy + strata_dy * 0.04, h0 - hz) * 3.8, vec3<f32>(-1.05), vec3<f32>(1.05));
        n = safe_normalize3(n + grad * fade_m, n_in);
    }

    return SurfProps(col, n, metal_in, rough, 0.0, 0.0, 0.0);
}

// High-Resolution Real 3D Solid Botanical Foliage Evaluator (ZERO alpha-cutout -> silky 4x MSAA!)
fn eval_3d_botanical_leaf(world_pos: vec3<f32>, uv: vec2<f32>, n_in: vec3<f32>, is_front: bool,
                          dist: f32, base_in: vec3<f32>, rough_in: f32, style: f32) -> SurfProps {
    let fade_m = 1.0 - smoothstep(6.0, 26.0, dist);
    let fade_f = 1.0 - smoothstep(2.0, 12.0, dist);
    var n = select(-n_in, n_in, is_front);
    let is_banana = (style > 0.5 && style <= 1.5);
    let is_palm = (style > 1.5);

    // Negative uv.y (< -0.05) marks solid 3D curved frond rachis stalks & succulent banana midribs!
    if (uv.y < -0.05) {
        let stem_fib = value_noise(vec2<f32>(world_pos.x * 38.0 + world_pos.z * 38.0, world_pos.y * 18.0));
        var scol = select(vec3<f32>(0.20, 0.17, 0.070), vec3<f32>(0.28, 0.50, 0.095), is_banana);
        scol *= mix(0.82, 1.16, stem_fib * fade_m + 0.5 * (1.0 - fade_m));
        let srough = select(0.78, 0.36, is_banana);
        return SurfProps(scol, n, 0.0, srough, 0.0, 0.0, 0.0);
    }

    let u = clamp(uv.x, 0.0, 1.0);
    let v = clamp(uv.y, 0.0, 1.0);
    let du = abs(u - 0.5);

    // Per-leaf / per-clump rich organic botanical color variation + tactile cuticle cellular texture
    let macro_v = fbm2(world_pos.xz * 0.52 + vec2<f32>(world_pos.y * 0.38, -world_pos.y * 0.28));
    let leaf_v = value_noise(world_pos.xz * 3.4 + vec2<f32>(world_pos.y * 2.6, 0.0));
    let cuticle = value_noise(vec2<f32>(u * 42.0 + world_pos.x * 6.0, v * 64.0 + world_pos.z * 6.0));
    let cell_micro = value_noise(vec2<f32>(u * 110.0, v * 150.0));

    // Crisp raised central midrib & prominent corrugated parallel/pinnate lateral veins!
    let midrib = exp(-pow(du / select(0.045, 0.055, is_palm), 2.0));
    let vein_freq = select(select(14.0, 44.0, is_banana), 24.0, is_palm);
    let lat_ph = (v * vein_freq - du * select(9.0, 16.0, is_banana)) * 6.2831853;
    let lat_rib = 0.5 + 0.5 * cos(lat_ph);
    let lat_vein = pow(max(lat_rib, 0.0001), select(3.5, 2.2, is_banana)) * (1.0 - midrib) * fade_m;
    let fine_vein = pow(max(0.5 + 0.5 * cos(lat_ph * 3.0), 0.0001), 4.0) * (1.0 - midrib) * fade_f;
    let vein_mask = clamp(midrib * 0.78 + lat_vein * select(0.40, 0.56, is_banana) + fine_vein * 0.18, 0.0, 1.0);

    // Rich botanical chlorophyll palette: deep shaded jungle green -> vibrant sunlit olive-emerald -> warm tips
    let base_deep = base_in * vec3<f32>(0.64, 0.80, 0.62);
    let tip_sun = base_in * vec3<f32>(1.26, 1.32, 0.82);
    var col = mix(base_deep, tip_sun, v * 0.52 + macro_v * 0.32 + leaf_v * 0.16);
    // Luminous chartreuse-gold central spine & corrugated parallel veins!
    col = mix(col, col * vec3<f32>(1.42, 1.48, 0.88), vein_mask * (0.28 + 0.30 * fade_m));
    // Tactile waxy mottling & fine leaf surface cells (kills flat plastic green!)
    col *= mix(0.86, 1.14, (cuticle * 0.65 + cell_micro * 0.35) * fade_f + 0.5 * (1.0 - fade_f));
    // Subtle sun-aged weathered brown leaf margin / tip on mature outer blades
    let edge_wear = smoothstep(0.44, 0.495, du) * smoothstep(0.52, 0.88, macro_v);
    let dry_tip = smoothstep(0.86, 1.0, v) * smoothstep(0.56, 0.88, macro_v);
    col = mix(col, vec3<f32>(0.36, 0.27, 0.10), clamp(dry_tip * 0.50 + edge_wear * 0.36, 0.0, 0.65));
    if (!is_front) {
        col *= vec3<f32>(0.88, 0.96, 0.80);
    }

    // Crisp corrugated vein & waxy cuticle normal relief + gentle canopy normal blend!
    let rib_amp = select(0.24, 0.46, is_banana);
    let vein_slope = sin(lat_ph) * rib_amp * fade_m + (cuticle - 0.5) * 0.24 * fade_f;
    let n_detail = safe_normalize3(n + vec3<f32>(vein_slope, midrib * 0.22 * fade_m + (cell_micro - 0.5) * 0.14 * fade_f, -vein_slope * 0.75), n);
    let n_canopy = safe_normalize3(mix(n_detail, vec3<f32>(0.0, 0.86, 0.08), select(0.38, 0.22, is_banana)), vec3<f32>(0.0, 1.0, 0.0));

    // Glossy waxy upper leaf cuticle (catches crisp tropical sun along banana ribs!) vs matte underside
    let base_r = select(clamp(rough_in + 0.18, 0.54, 0.90), select(clamp(rough_in - 0.14, 0.26, 0.58), 0.24, is_banana), is_front);
    let rough = mix(base_r, 0.72, vein_mask * 0.35 + dry_tip * 0.45);
    return SurfProps(col, n_canopy, 0.0, rough, 0.0, 0.0, 0.0);
}

// Offset each mark from the grid. Keep it inside its cell to avoid cut edges.
fn pigment(uv: vec2<f32>) -> f32 {
    let jitter = hash33(vec3<f32>(floor(uv), 1.0));
    let d = length(fract(uv)-.5+(jitter.xy-.5)*.43);
    return (1.0 - smoothstep(.11, .25, d)) * smoothstep(.21,.58,jitter.z);
}

// Local coordinates survive batching and swimming. The U islands correspond to
// habitat_geometry.Surface. Filter small markings as their pixel footprint grows.
fn eval_habitat(coords: vec2<f32>, world_pos: vec3<f32>, base: vec3<f32>, normal: vec3<f32>, view: vec3<f32>,
                 footprint: vec2<f32>, emission: f32) -> SurfProps {
    let part = i32(floor(coords.x * .5 + .25));
    let uv = vec2<f32>(coords.x - f32(part) * 2.0, coords.y);
    let u = uv.x;
    let v = uv.y;
    let fine = 1.0 - smoothstep(.007, .032, max(footprint.x, footprint.y));
    let grain = value_noise(vec2<f32>(uv.x * 59.0 + uv.y*19.0, uv.y * 43.0 - uv.x*26.0)) - .5;
    let cloud = value_noise(uv * vec2<f32>(9.0, 6.0) + grain * .24 * fine);
    var col = base;
    var rough = .41;
    var metal = .0;
    var n = normal;
    if (part == 1) {
        // Concentric iris and pupil on the outward hemisphere of each eye.
        let iris = smoothstep(.67, .705, u) * (1.0 - smoothstep(.883, .902, u));
        col = mix(vec3<f32>(.004, .008, .014), base * (.85 + .15*sin(167.0*u)), iris);
        col += vec3<f32>(.77, .91, 1.0) * smoothstep(.978, .998, dot(n,
               safe_normalize3(view + vec3<f32>(.18, .34, .06), view)));
        rough = .09;
    } else if (part == 2 || part == 10) {
        // Thin membrane or blade. Light both faces and preserve the folded silhouette.
        n = select(-n, n, dot(n, view) >= 0.0);
        let ribs = pow(.5 + .5*cos(u*69.115), 4.0) * (1.0-smoothstep(.02, .074, footprint.x));
        if (part == 2) {
            col *= (.74 + .42*ribs + .24*v);
            col *= 1.0 - .48*smoothstep(.74, .84, v);
            col = mix(col, vec3<f32>(.94, .785, .52), .65*smoothstep(.937, .998, v));
        } else {
            let vein = 1.0-smoothstep(.009, .047, abs(u-.5));
            col *= (.45 + .79*v) * (.87 + .19*cloud + .21*ribs + .44*vein);
            col += vec3<f32>(.081, .052, .002) * smoothstep(.80, 1.0, v);
        }
    } else if (part == 3 || part == 4 || part == 12) {
        let p = uv * vec2<f32>(49.0, 19.0);
        let q = fract(p + vec2<f32>(.5 * (floor(p.y) % 2.0), 0.0)) - .5;
        let scale = smoothstep(.38, .52, length(q));
        col *= (1.0 + fine*(.20*grain-.17*scale)) * (.8+.41*cloud);
        if (part == 3) {
            col = mix(col, vec3<f32>(.72, .79, .82), .85*(1.0-smoothstep(.16, .58, v)));
            col *= 1.0 - .72*smoothstep(.52, .96, v);
            metal = .28;
        } else if (part == 4) {
            col *= 1.0-.55*smoothstep(.53, .87, v)*smoothstep(.4, .93, sin(39.0*u+cloud*2.0));
            // The grounded mudskipper's blunt face needs marks around the snout too.
            let cells = world_pos * 42.0;
            let offset = (hash33(floor(cells)) - .5)*.44;
            let spots = 1.0-smoothstep(.16, .245, length(fract(cells)-.5+offset));
            col = mix(col, vec3<f32>(.075, .69, .83), spots*fine*smoothstep(.22,.43,v));
        } else {
            col = base * (.81 + .32*cloud + .33*grain*fine);
            col += vec3<f32>(.042, .05, .084)*pow(1.0-clamp(dot(n,view), 0.0, 1.0), 2.0);
        }
        rough = .29;
    } else if (part == 5 || part == 6 || part == 7 || part == 9) {
        col *= .7 + .48*cloud + grain*fine*.46;
        if (part == 5) {
            col *= .53 + .73*smoothstep(.22, .63, cloud+grain*.29);
            let freckle = pigment(uv*vec2<f32>(14, 8));
            col = mix(col, vec3<f32>(.73,.578,.34), smoothstep(.08,.45,freckle)*fine);
            col *= 1.0-.80*smoothstep(.52,.84,freckle)*fine;
        } else if (part == 6) {
            col = mix(col, vec3<f32>(.98,.66,.52), .65*(1.0-smoothstep(.24,.67,v)));
            col *= 1.0-.69*pigment(uv*vec2<f32>(33, 12))*fine;
        } else if (part == 9) {
            col = mix(col, vec3<f32>(1.0,.77,.45), pigment(uv*55.0)*fine);
            rough = .69;
        }
    } else if (part == 8) {
        let rings = sin(138.0 * (u - .28*(v-.5)*(v-.5)));
        col *= (.96 + .27*rings*fine + grain*.25*fine);
        col = mix(col, vec3<f32>(.31,.196,.083), smoothstep(.58,.98,u));
        col += vec3<f32>(.046, .056, .138) * (1.0-abs(dot(n,view)));
        rough = .22;
        metal = .28;
    } else if (part == 11) {
        col *= .41 + .66*sin(3.14159*v) + .21*smoothstep(.82,1.0,v);
    } else if (part == 13) {
        col *= .58 + .7*v;
        col = mix(col, vec3<f32>(1.0,.72,.47), smoothstep(.74,.96,v));
        rough = .30;
    } else if (part == 14) {
        col *= (.72 + .18*cos(u*37.699) + .14*cos(u*113.097)*fine + .21*cloud);
        col *= 1.0 - .8*smoothstep(.67,.96,v);
        rough = .7;
    }
    return SurfProps(col, n, metal, rough, emission, .0, .0);
}

@fragment
fn opaque_fs(in: OpaqueOut, @builtin(front_facing) is_front: bool) -> GBufferOut {
    let sun_dir = safe_normalize3(frame.sun_dir_int.xyz, vec3<f32>(0.42, 0.78, -0.46));
    let sun_int = frame.celestial.rgb * frame.sun_dir_int.w;
    let view_vec = frame.eye_time.xyz - in.world_pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);

    var n = safe_normalize3(in.world_nrm, vec3<f32>(0.0, 1.0, 0.0));
    let mat_kind = i32(round(obj.flags.z));
    let uv_footprint = fwidth(in.uv);
    if (mat_kind == 5 && !is_front) {
        n = -n;
    }

    var surf: SurfProps;
    if (obj.flags.y > 0.5) {
        surf = evaluate_terrain_material(in.world_pos, n, view_dir, sun_dir, dist);
    } else {
        // Convert authored sRGB material color to linear HDR space
        var base = pow(clamp(obj.color_emissive.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
        // Skip generic checker/stripe multiplier on foliage (1), rock (2), wood (3), fish (4), coral (6), & bark (7)!
        if (mat_kind == 0 || mat_kind == 5) {
            let pat = procedural_pattern(in.uv, in.world_pos, obj.pbr_tex.z, max(obj.pbr_tex.w, 1.0));
            base *= pat;
        }
        var rough = clamp(obj.pbr_tex.y, 0.06, 0.98);
        var metal = clamp(obj.pbr_tex.x, 0.0, 1.0);

        if (mat_kind >= 8 && mat_kind <= 10) {
            surf = eval_habitat(in.uv, in.world_pos, base, n, view_dir, uv_footprint, obj.color_emissive.w);
        } else if (mat_kind == 2) {
            surf = eval_hq_rock(in.world_pos, n, view_dir, sun_dir, dist, base, rough, metal);
            surf.emissive = obj.color_emissive.w;
        } else if (mat_kind == 3) {
            surf = eval_crafted_wood(in.world_pos, n, dist, base, rough, obj.pbr_tex.w);
            surf.emissive = obj.color_emissive.w;
        } else if (mat_kind == 7) {
            surf = eval_tropical_bark(in.world_pos, in.uv, n, dist, base, rough, obj.pbr_tex.w);
            surf.emissive = obj.color_emissive.w;
        } else if (mat_kind == 1) {
            surf = eval_3d_botanical_leaf(in.world_pos, in.uv, n, is_front, dist, base, rough, obj.pbr_tex.z);
            surf.emissive = obj.color_emissive.w;
        } else if (mat_kind == 4) {
            // High-Precision Anatomical 5-Species Tropical Reef Fish Shader
            // (Staggered rhombic scales + bump, mouth/gill creases, fluted translucent fin rays & glossy eyes!)
            let sp_id = i32(round(obj.pbr_tex.w));
            let u = in.uv.x;
            let v = in.uv.y;

            if (u > 1.85) {
                // 3D Glossy Fish Eyeball seated inside sculpted orbit socket: pupil + golden/silver iris + rim!
                let er = u - 2.0;
                let iris_col = select(vec3<f32>(0.88, 0.92, 0.96), vec3<f32>(0.98, 0.80, 0.18), sp_id == 1 || sp_id == 4);
                if (er < 0.30) {
                    base = vec3<f32>(0.010, 0.012, 0.018);
                    rough = 0.04;
                    metal = 0.18;
                } else if (er < 0.58) {
                    // Subtle radial iris shimmer
                    let iris_ring = 0.88 + 0.16 * sin((er - 0.30) * 32.0);
                    base = iris_col * iris_ring;
                    rough = 0.11;
                    metal = 0.48;
                } else {
                    base = vec3<f32>(0.05, 0.06, 0.08);
                    rough = 0.24;
                }
            } else if (v > 1.05) {
                // Sculpted Multi-Rib Fin Membrane: delicate radial fin rays + species trim margins!
                let tip_t = clamp((v - 1.14) / 0.32, 0.0, 1.0);
                let rays = 0.78 + 0.28 * pow(max(0.5 + 0.5 * sin(u * 68.0), 0.0001), 1.6);
                if (sp_id == 1) {
                    // Butterflyfish: vivid sunlit canary-orange fins with crisp dark sub-margin & pale rim!
                    var fc = mix(vec3<f32>(0.96, 0.64, 0.04), vec3<f32>(1.00, 0.90, 0.26), tip_t);
                    let sub_band = smoothstep(0.76, 0.83, tip_t) * (1.0 - smoothstep(0.88, 0.94, tip_t));
                    fc = mix(fc, vec3<f32>(0.04, 0.04, 0.05), sub_band * 0.72);
                    fc = mix(fc, vec3<f32>(0.98, 0.98, 0.94), smoothstep(0.90, 0.99, tip_t) * 0.65);
                    base = fc * rays;
                } else if (sp_id == 2) {
                    // Mackerel: metallic steel-indigo fins with pale translucent tips
                    base = mix(vec3<f32>(0.10, 0.22, 0.38), vec3<f32>(0.56, 0.68, 0.78), tip_t) * rays;
                } else if (sp_id == 5) {
                    // Moon jellyfish ruffled oral curtains & trailing tentacles
                    base = mix(vec3<f32>(0.76, 0.38, 0.86), vec3<f32>(0.38, 0.84, 0.98), tip_t) * (0.86 + 0.18 * sin(u * 20.0));
                } else {
                    // Silverside: pearlescent silver-aqua fins with subtle pale amber margin
                    base = mix(vec3<f32>(0.48, 0.68, 0.74), vec3<f32>(0.88, 0.95, 0.96), tip_t) * rays;
                }
                rough = 0.15;
            } else {
                // Staggered Diamond/Rhombic Overlapping Fish Scales (true hexagonal scale shimmer + normal relief!)
                let sc_p = vec2<f32>(u * 38.0, v * 22.0);
                let row_off = 0.5 * (floor(sc_p.y) - 2.0 * floor(floor(sc_p.y) * 0.5));
                let sf = fract(vec2<f32>(sc_p.x + row_off, sc_p.y)) - 0.5;
                let sc_d = length(sf * vec2<f32>(1.15, 1.0));
                let scale_rim = smoothstep(0.46, 0.36, sc_d);
                let scale_hi = smoothstep(0.32, 0.06, sc_d);
                let scale_shimmer = mix(0.86, 1.09, scale_rim * 0.65 + scale_hi * 0.35);
                // Subtle scale micro-normal perturbation (makes sunlit flank shimmer like real wet scales!)
                if (sp_id <= 3 && dist < 14.0) {
                    let s_fade = 1.0 - smoothstep(3.0, 14.0, dist);
                    n = safe_normalize3(n + vec3<f32>(sf.x * 0.14, sf.y * 0.14, 0.0) * s_fade, n);
                }

                let gill_line = exp(-pow((u - 0.255 - (v - 0.5) * 0.07) / 0.011, 2.0)) * smoothstep(0.16, 0.30, v) * smoothstep(0.82, 0.66, v);
                let mouth_line = smoothstep(0.055, 0.012, u) * exp(-pow((v - 0.44) / 0.045, 2.0));
                let lat_line = exp(-pow((v - 0.56 - 0.05 * sin(u * PI)) / 0.014, 2.0)) * smoothstep(0.26, 0.36, u) * smoothstep(0.95, 0.80, u);

                if (sp_id == 1) {
                    // Threadfin / Golden Tropical Butterflyfish:
                    // Pearlescent ivory-gold flank, diagonal chevron ribs, bold black eye-mask bar, black tail bar & white-rimmed ocellus!
                    let dorsal_gold = smoothstep(0.28, 0.82, v);
                    let flank_col = mix(vec3<f32>(0.98, 0.92, 0.54), vec3<f32>(0.98, 0.66, 0.04), dorsal_gold * 0.72 + smoothstep(0.42, 0.85, u) * 0.28);
                    let chevron = 0.90 + 0.13 * sin((u * 16.0 - abs(v - 0.52) * 7.5) * PI);
                    var col = flank_col * chevron;
                    // Bold black vertical eye-mask bar curving across eye
                    let eye_u = 0.18 + (v - 0.58) * 0.09;
                    let eye_bar = smoothstep(0.068, 0.046, abs(u - eye_u));
                    col = mix(col, vec3<f32>(0.022, 0.024, 0.032), eye_bar * 0.94);
                    // Delicate pearl-white border flanking the black eye bar
                    let eye_trim = smoothstep(0.090, 0.072, abs(u - eye_u)) * (1.0 - eye_bar);
                    col = mix(col, vec3<f32>(0.98, 0.98, 0.95), eye_trim * 0.55);
                    // Crisp rear vertical band & iconic white-ringed black dorsal ocellus eyespot!
                    let tail_bar = smoothstep(0.84, 0.87, u) * (1.0 - smoothstep(0.92, 0.95, u));
                    col = mix(col, vec3<f32>(0.035, 0.035, 0.045), tail_bar * 0.86);
                    let d_spot = length(vec2<f32>((u - 0.70) * 1.15, v - 0.68));
                    col = mix(col, vec3<f32>(0.98, 0.98, 0.94), smoothstep(0.118, 0.090, d_spot));
                    col = mix(col, vec3<f32>(0.018, 0.020, 0.028), smoothstep(0.078, 0.056, d_spot));
                    base = col * scale_shimmer * (1.0 - gill_line * 0.38 - mouth_line * 0.45);
                    rough = 0.14;
                } else if (sp_id == 2) {
                    // Iridescent Cobalt-Teal Mackerel: wavy dark indigo tiger bars, shimmering aqua lateral glint & mirror-silver belly!
                    let dorsal = smoothstep(0.45, 0.66, v);
                    let back_col = mix(vec3<f32>(0.04, 0.34, 0.48), vec3<f32>(0.02, 0.13, 0.36), smoothstep(0.60, 0.96, v));
                    let belly_col = vec3<f32>(0.88, 0.92, 0.95);
                    let tiger = smoothstep(0.22, 0.78, sin(u * 46.0 + sin(v * 20.0) * 1.65));
                    let back_striped = mix(back_col, vec3<f32>(0.012, 0.038, 0.10), tiger * smoothstep(0.50, 0.66, v) * 0.82);
                    var col = mix(belly_col, back_striped, dorsal);
                    col = mix(col, vec3<f32>(0.35, 0.88, 0.96), lat_line * 0.45);
                    base = col * scale_shimmer * (1.0 - gill_line * 0.45 - mouth_line * 0.50);
                    metal = mix(0.62, 0.34, dorsal);
                    rough = 0.12;
                } else if (sp_id == 4) {
                    // Blue-Spotted Tropical Reef Stingray: olive-amber marbled dorsal disc + luminous electric-cyan dark-rimmed spots!
                    let is_top = smoothstep(-0.14, 0.24, n.y);
                    let marble = fbm2(vec2<f32>(u, v) * 9.0);
                    let disc_col = mix(vec3<f32>(0.22, 0.25, 0.19), vec3<f32>(0.11, 0.17, 0.22), marble);
                    let sp_p = vec2<f32>(u, v) * 14.0;
                    let sn = floor(sp_p);
                    let sf_r = fract(sp_p);
                    var smd = 8.0;
                    for (var sj = -1; sj <= 1; sj = sj + 1) {
                        for (var si = -1; si <= 1; si = si + 1) {
                            let sg = vec2<f32>(f32(si), f32(sj));
                            let sh = vec2<f32>(hash21(sn + sg), hash21(sn + sg + vec2<f32>(17.1, 41.3)));
                            let sr = sg + sh * 0.72 + 0.14 - sf_r;
                            smd = min(smd, dot(sr, sr));
                        }
                    }
                    let sd = sqrt(smd);
                    let wing_interior = smoothstep(0.06, 0.20, u) * smoothstep(0.94, 0.80, u) * smoothstep(0.08, 0.22, v) * smoothstep(0.94, 0.78, v);
                    let spot_rim = smoothstep(0.32, 0.23, sd) * wing_interior;
                    let spot_core = smoothstep(0.22, 0.14, sd) * wing_interior;
                    var top_c = mix(disc_col, vec3<f32>(0.02, 0.07, 0.16), spot_rim * 0.75);
                    top_c = mix(top_c, vec3<f32>(0.08, 0.72, 1.00), spot_core * 0.96);
                    // Subtle pale rim along outer wing margin
                    let rim_m = 1.0 - wing_interior;
                    top_c = mix(top_c, vec3<f32>(0.42, 0.52, 0.56), rim_m * 0.35);
                    base = mix(vec3<f32>(0.80, 0.78, 0.72), top_c, is_top);
                    rough = 0.20;
                } else if (sp_id == 5) {
                    // Opalescent Scalloped Moon Jellyfish: translucent violet-blue bell + 4 glowing rose-magenta horseshoe rings + radial canals!
                    let radial_canals = 0.88 + 0.16 * pow(max(0.5 + 0.5 * cos(v * 16.0 * 6.2831853), 0.0001), 4.0);
                    let bell_col = mix(vec3<f32>(0.18, 0.38, 0.76), vec3<f32>(0.50, 0.22, 0.72), smoothstep(0.20, 0.92, u)) * radial_canals;
                    let clover_r = abs(u - 0.38 - 0.07 * cos(v * 25.13274));
                    let clover_a = smoothstep(-0.15, 0.55, cos(v * 25.13274));
                    let gonad = smoothstep(0.085, 0.024, clover_r) * clover_a;
                    let rim_glow = smoothstep(0.76, 0.98, u);
                    base = mix(bell_col, vec3<f32>(1.00, 0.22, 0.62), gonad * 0.96);
                    base = mix(base, vec3<f32>(0.36, 0.88, 1.00), rim_glow * 0.45);
                    rough = 0.12;
                } else {
                    // Tropical Reef Silverside: iridescent blue-aqua back + blazing mirror-silver lateral stripe!
                    let back_t = smoothstep(0.54, 0.86, v);
                    let stripe = exp(-pow((v - 0.53) / 0.075, 2.0));
                    var col = mix(vec3<f32>(0.80, 0.88, 0.90), vec3<f32>(0.12, 0.40, 0.48), back_t);
                    col = mix(col, vec3<f32>(0.96, 0.99, 1.00), stripe * 0.88);
                    base = col * scale_shimmer * (1.0 - gill_line * 0.38 - mouth_line * 0.45);
                    metal = mix(0.48, 0.85, stripe);
                    rough = mix(0.15, 0.07, stripe);
                }
            }
            surf = SurfProps(base, n, metal, rough, obj.color_emissive.w, 0.0, 0.0);
        } else if (mat_kind == 6) {
            // High-Precision Porous Calcified Reef Coral PBR Shader (4 Species!)
            // pbr_tex.w: 1=Staghorn, 2=Brain Coral, 3=Table Plate, 4=Hollow Tube Sponge
            let c_var = i32(round(obj.pbr_tex.w));
            let cv = in.uv.y;

            // Dual-scale skeletal corallite polyp pores (gives authentic calcareous bumpy reef micro-detail!)
            let cp1 = in.world_pos.xz * 26.0 + vec2<f32>(in.world_pos.y * 22.0, -in.world_pos.y * 17.0);
            let cn1 = floor(cp1);
            let cf1 = fract(cp1);
            var md_p = 8.0;
            var best_pr = vec2<f32>(0.0);
            for (var pj = -1; pj <= 1; pj = pj + 1) {
                for (var pi = -1; pi <= 1; pi = pi + 1) {
                    let pg = vec2<f32>(f32(pi), f32(pj));
                    let ph = vec2<f32>(hash21(cn1 + pg), hash21(cn1 + pg + vec2<f32>(29.3, 61.7)));
                    let pr = pg + ph * 0.72 + 0.14 - cf1;
                    let d2 = dot(pr, pr);
                    if (d2 < md_p) {
                        md_p = d2;
                        best_pr = pr;
                    }
                }
            }
            let pd = sqrt(md_p);
            let pore_pit = smoothstep(0.14, 0.38, pd);
            let fine_calc = value_noise(in.world_pos.xz * 64.0 + in.world_pos.y * 52.0);
            let pore_fade = 1.0 - smoothstep(4.0, 22.0, dist);
            n = safe_normalize3(n + vec3<f32>(best_pr.x, (fine_calc - 0.5) * 0.45, best_pr.y) * 0.52 * pore_fade, n);

            if (c_var == 2) {
                // Labyrinth Brain Coral: deep dark-velvet recessed valleys vs sunlit calcified septa ridges!
                let septa_rib = 0.86 + 0.22 * sin(in.world_pos.x * 48.0 + in.world_pos.z * 44.0 + in.world_pos.y * 36.0);
                let valley_col = base * vec3<f32>(0.22, 0.26, 0.24);
                let ridge_col = mix(base * 1.18, vec3<f32>(0.96, 0.92, 0.76), 0.30) * septa_rib;
                base = mix(valley_col, ridge_col, smoothstep(0.18, 0.78, cv));
                base *= mix(0.76, 1.08, pore_pit * 0.7 + fine_calc * 0.3);
                rough = mix(0.84, 0.56, cv);
            } else if (c_var == 3) {
                // Tiered Ruffled Table / Plate Coral: concentric growth rings + glowing pale outer growing margin!
                let ring_tex = 0.88 + 0.16 * sin(cv * 28.0 + fbm2(in.world_pos.xz * 8.0) * 2.5);
                let tip_glow = smoothstep(0.72, 0.98, cv);
                let center_col = base * 0.68;
                let margin_col = mix(base * 1.35, vec3<f32>(0.98, 0.94, 0.82), 0.58);
                base = mix(center_col, margin_col, smoothstep(0.18, 0.88, cv)) * ring_tex;
                base = mix(base, vec3<f32>(0.98, 0.96, 0.88), tip_glow * 0.42);
                base *= mix(0.72, 1.08, pore_pit);
                rough = mix(0.76, 0.48, tip_glow);
            } else if (c_var == 4) {
                // Hollow Fluted Reef Tube Sponge: ribbed bumpy exterior + bright rim lip + deep dark interior throat!
                if (cv < 0.0) {
                    // Deep shadowed hollow osculum throat cavity!
                    base = base * vec3<f32>(0.10, 0.08, 0.12);
                    rough = 0.95;
                } else {
                    let rib = 0.85 + 0.20 * sin(in.uv.x * 37.699 + in.world_pos.y * 8.0);
                    let lip_hi = smoothstep(0.74, 0.95, cv);
                    base = mix(base * 0.62, base * 1.32 + vec3<f32>(0.14, 0.10, 0.08), lip_hi) * rib;
                    base *= mix(0.68, 1.10, pore_pit);
                    rough = mix(0.82, 0.52, lip_hi);
                }
            } else {
                // 3-Level Branching Staghorn Coral: rich deep coral trunk -> luminous pale-ivory growing axial tips!
                let tip_t = smoothstep(0.68, 0.99, cv);
                let stem_col = mix(base * 0.52, base * 1.12, smoothstep(0.08, 0.58, cv));
                let axial_tip = mix(base * 1.35, vec3<f32>(0.98, 0.95, 0.84), 0.65);
                base = mix(stem_col, axial_tip, tip_t);
                base *= mix(0.72, 1.12, pore_pit * 0.72 + fine_calc * 0.28);
                rough = mix(0.76, 0.44, tip_t);
            }
            surf = SurfProps(base, n, metal, rough, obj.color_emissive.w, 0.0, 0.0);
        } else {
            surf = SurfProps(base, n, metal, rough, obj.color_emissive.w, 0.0, 0.0);
        }
    }

    let N = safe_normalize3(surf.normal, vec3<f32>(0.0, 1.0, 0.0));
    let ndv = max(dot(N, view_dir), 0.001);
    let ndl = max(dot(N, sun_dir), 0.0);
    let is_foliage = (mat_kind == 1);
    let raw_shadow = sample_csm_shadow(in.world_pos, N, sun_dir, in.view_z, in.clip.xy, is_foliage);
    // Soft shadow floor on translucent sunlit foliage prevents harsh dark self-shadow banding!
    let shadow = select(raw_shadow, mix(0.48, 1.0, raw_shadow), is_foliage);

    // Sun color warms smoothly at lower elevations
    let sunset = clamp(1.0 - clamp(sun_dir.y, 0.0, 1.0) * 1.55, 0.0, 1.0);
    let sun_col = sun_int * 1.55;

    // Underwater Dappled Sun-Pool / Shadow-Pool Interweaving & Silky Refracted Caustics!
    var uw_caust = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (in.world_pos.y < frame.celestial.w + 0.06) {
        uw_caust = fft_caustic_focus(in.world_pos.xz, max(0.0, frame.celestial.w - in.world_pos.y), sun_dir);
    }

    // Cook-Torrance GGX + Powdery Oren-Nayar Dry-Sand Soft Diffuse (kills stone-slab hardness!)
    let H = safe_normalize3(sun_dir + view_dir, N);
    let ndh = max(dot(N, H), 0.0);
    let hdv = max(dot(H, view_dir), 0.0);
    let base_f0 = mix(0.04, 0.012, surf.soft_sand);
    let F0 = mix(vec3<f32>(base_f0), surf.albedo, surf.metallic);
    let F = F0 + (1.0 - F0) * pow(clamp(1.0 - hdv, 0.0001, 1.0), 5.0);
    let alpha = max(surf.roughness * surf.roughness, 0.012);
    let D = ggx_distribution(ndh, alpha);
    let G = smith_geometry(ndv, ndl, surf.roughness);
    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001) * mix(1.0, 0.22, surf.soft_sand);
    let kD = (1.0 - F) * (1.0 - surf.metallic);
    // Soft powdery wrapped diffuse on dry sand (retains crisp soft wind-ripple shading with warm bounce!)
    let sand_ndl = mix(ndl, pow(clamp((dot(N, sun_dir) + 0.14) / 1.14, 0.0, 1.0), 0.94), surf.soft_sand);
    let ndl_eff = select(sand_ndl, clamp((dot(N, sun_dir) + 0.55) / 1.55, 0.26, 1.0), is_foliage);
    // Powdery velvet warm grazing sheen on fine dry coral sand
    let sand_velvet = surf.albedo * vec3<f32>(1.08, 0.98, 0.82) * pow(clamp(1.0 - ndv, 0.0001, 1.0), 2.4) * surf.soft_sand * 0.16 * (0.35 + 0.65 * shadow);
    let direct = (kD * surf.albedo / PI * ndl_eff + spec * ndl) * sun_col * shadow * uw_caust.w + sand_velvet * sun_col;

    // Backlit Subsurface Scattering for Foliage (1), Translucent Fish Fins/Jellyfish (4), & Living Reef Corals (6)!
    var foliage_sss = vec3<f32>(0.0);
    if (mat_kind == 1) {
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0001), 2.6);
        let wrap_ndl = max(0.0, (dot(N, sun_dir) + 0.50) / 1.50);
        foliage_sss = surf.albedo * vec3<f32>(0.62, 0.90, 0.22) * (back_dot * 0.65 + wrap_ndl * 0.20) * sun_col * (0.48 + 0.52 * shadow);
    } else if (mat_kind == 6) {
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0001), 2.5);
        let wrap_ndl = max(0.0, (dot(N, sun_dir) + 0.50) / 1.50);
        foliage_sss = surf.albedo * (back_dot * 0.38 + wrap_ndl * 0.18) * sun_col * 0.65;
    } else if (mat_kind == 4 && (in.uv.y > 1.05 || i32(round(obj.pbr_tex.w)) == 5)) {
        let rim = pow(clamp(1.0 - ndv, 0.0001, 1.0), 2.2);
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0001), 2.2);
        foliage_sss = surf.albedo * (rim * 0.45 + back_dot * 0.35) * sun_col * 0.55;
    }

    // Dynamic point light (camp lantern / grill / user-editable light)
    let lamp_vec = frame.lamp_pos_int.xyz - in.world_pos;
    let lamp_d = length(lamp_vec);
    let lamp_dir = lamp_vec / max(lamp_d, 1e-4);
    let lamp_att = frame.lamp_pos_int.w / (1.0 + 0.055 * lamp_d * lamp_d);
    let lamp_ndl = max(dot(N, lamp_dir), 0.0);
    let lamp_h = safe_normalize3(lamp_dir + view_dir, N);
    let lamp_spec = pow(max(dot(N, lamp_h), 0.0001), mix(12.0, 96.0, 1.0 - surf.roughness)) * 0.35;
    let lamp_col = pow(clamp(frame.lamp_col_amb.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    let point_lit = (surf.albedo * lamp_ndl + vec3<f32>(lamp_spec)) * lamp_col * lamp_att * 1.4;

    // Physical Sky Hemisphere IBL (warm sandy bounce for dry sand; cool turquoise ambient in underwater shadow troughs!)
    let sky_zen = mix(vec3<f32>(0.24, 0.46, 0.78), vec3<f32>(0.26, 0.24, 0.38), sunset);
    let ground_b = mix(vec3<f32>(0.28, 0.23, 0.17), vec3<f32>(0.18, 0.13, 0.11), sunset);
    let hemi_base = mix(ground_b, sky_zen, N.y * 0.5 + 0.5);
    let hemi = mix(hemi_base, vec3<f32>(0.42, 0.38, 0.30), surf.soft_sand * 0.38);
    let refl_dir = reflect(-view_dir, N);
    let env_refl = physical_sky_color(refl_dir);
    let F_env = F0 + (max(vec3<f32>(1.0 - surf.roughness), F0) - F0) * pow(clamp(1.0 - ndv, 0.0001, 1.0), 5.0);
    let amb_scale = max(frame.lamp_col_amb.w, 0.04);
    let env_scale = select(mix(0.52, 0.05, surf.soft_sand), 0.14, is_foliage);
    let ibl = (1.0 - surf.metallic) * surf.albedo * hemi * amb_scale * 1.15
            + env_refl * F_env * (1.0 - surf.roughness * 0.78) * env_scale;

    // Quartz Sand / Granite Mineral Sparkle Glints
    let glint = sun_col * surf.sparkle * shadow;

    var color = direct + foliage_sss + point_lit + ibl + glint + surf.albedo * surf.emissive * 2.2;

    // Silky Dappled Underwater Caustics + Volumetric Sun-Shaft Marine Fog!
    if (in.world_pos.y < frame.celestial.w + 0.06) {
        let up_mask = clamp(N.y * 0.72 + 0.36, 0.0, 1.0);
        // Apply cool-aqua ambient shadow tint in defocused troughs + luminous warm-cyan caustic ribbons!
        let uw_trough_tint = mix(vec3<f32>(0.76, 0.95, 1.06), vec3<f32>(1.04, 1.01, 0.94), clamp((uw_caust.w - 0.46) / 1.02, 0.0, 1.0));
        color = color * uw_trough_tint + surf.albedo * uw_caust.xyz * sun_col * up_mask * (0.30 + 0.70 * shadow) * 1.05;

        let depth = max(0.0, frame.celestial.w - in.world_pos.y);
        let depth_light = exp(-max(depth - 4.0, 0.0) * vec3<f32>(0.105, 0.065, 0.043));
        let emission = surf.albedo * surf.emissive * 2.2;
        color = (color - emission) * depth_light + emission;

        // When the camera itself is underwater, apply Beer-Lambert underwater fog + soft sunlit depth shafts!
        if (frame.cam_fwd.w > 0.5) {
            let beam = smoothstep(0.73, 0.97, dot(-view_dir, frame.cam_fwd.xyz));
            let diver_lamp = smoothstep(6.0, 15.0, frame.celestial.w - frame.eye_time.y) * beam
                           * max(0.18, dot(N, view_dir)) / (1.0 + dist * dist * 0.06);
            color += surf.albedo * vec3<f32>(0.56, 0.83, 0.94) * diver_lamp * 2.1;
            let trans = exp(-vec3<f32>(0.26, 0.088, 0.050) * dist);
            let shaft = pow(max(dot(-view_dir, sun_dir), 0.0), 4.0) * 0.12 * frame.sun_dir_int.w;
            let uw_fog = (vec3<f32>(0.016, 0.135, 0.175) + vec3<f32>(0.06, 0.22, 0.24) * shaft)
                       * (0.52 + 0.48 * clamp(sun_dir.y, 0.1, 1.0));
            let fog_light = mix(0.09, 1.0, frame.ui_fx.y) * exp(-max(frame.celestial.w - frame.eye_time.y - 3.0, 0.0) * 0.062);
            color = mix(uw_fog * fog_light, color, trans);
        }
    }

    // Selected object rim highlight (for course menu editing)
    if (obj.flags.x > 0.5) {
        let rim = pow(clamp(1.0 - ndv, 0.0001, 1.0), 2.6);
        color += vec3<f32>(1.4, 0.95, 0.25) * rim * 0.9;
    }

    // Gentle above-water atmospheric aerial perspective fog (keeps distant cliffs & horizon cohesive)
    if (frame.cam_fwd.w < 0.5) {
        let fog_t = 1.0 - exp(-max(dist - 22.0, 0.0) * 0.0052);
        let fog_col = physical_sky_color(safe_normalize3(vec3<f32>(-view_dir.x, 0.06, -view_dir.z), vec3<f32>(0.0, 0.06, 1.0)));
        color = mix(color, fog_col, clamp(fog_t, 0.0, 0.72));
    }

    let safe_col = select(vec3<f32>(0.0), clamp(color, vec3<f32>(0.0), vec3<f32>(24.0)), all(color == color));
    return GBufferOut(vec4<f32>(safe_col, 1.0), vec4<f32>(N, in.view_z));
}

// ---------------------------------------------------------------------------
// Pass 4a-FX: Translucent Glassy Underwater Micro-Bubbles & Fine Sea-Spray Mist
// Physical thin-film Fresnel optics: crystal-clear center + delicate bright rim + tiny glint!
// ---------------------------------------------------------------------------
@fragment
fn bubble_fs(in: OpaqueOut) -> @location(0) vec4<f32> {
    let sun_dir = safe_normalize3(frame.sun_dir_int.xyz, vec3<f32>(0.42, 0.78, -0.46));
    let sun_int = frame.celestial.rgb * frame.sun_dir_int.w;
    let view_vec = frame.eye_time.xyz - in.world_pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let N = safe_normalize3(in.world_nrm, vec3<f32>(0.0, 1.0, 0.0));
    let ndv = clamp(dot(N, view_dir), 0.0, 1.0);
    let H = safe_normalize3(sun_dir + view_dir, N);
    let ndh = max(dot(N, H), 0.0);
    let is_uw_bubble = obj.pbr_tex.w > 0.5;

    if (is_uw_bubble) {
        // Real underwater air micro-bubble: ~93% clear center, razor-delicate glassy Fresnel rim & pinpoint glint!
        let fresnel = pow(clamp(1.0 - ndv, 0.0001, 1.0), 2.5);
        let glint = pow(max(ndh, 0.0001), 110.0) * 1.45;
        let top_refr = smoothstep(0.15, 0.92, N.y) * 0.22;
        let dist_fade = (1.0 - smoothstep(2.5, 9.0, dist)) * smoothstep(0.18, 0.55, dist);
        let col = vec3<f32>(0.46, 0.86, 0.94) * (0.45 + 0.55 * fresnel + top_refr) * sun_int
                + vec3<f32>(1.15, 1.25, 1.30) * glint * sun_int;
        let alpha = clamp((0.045 + fresnel * 0.34 + glint * 0.45 + top_refr * 0.08) * dist_fade, 0.0, 0.58);
        let safe_c = select(vec3<f32>(0.0), clamp(col, vec3<f32>(0.0), vec3<f32>(8.0)), all(col == col));
        return vec4<f32>(safe_c, alpha);
    } else {
        // Fine translucent sunlit coastal sea-spray mist droplet
        let fresnel = pow(clamp(1.0 - ndv, 0.0001, 1.0), 1.8);
        let glint = pow(max(ndh, 0.0001), 42.0) * 0.85;
        let dist_fade = 1.0 - smoothstep(8.0, 26.0, dist);
        let col = vec3<f32>(0.86, 0.94, 0.98) * (0.75 + 0.25 * max(dot(N, sun_dir), 0.0)) * sun_int
                + vec3<f32>(1.1, 1.08, 1.0) * glint * sun_int;
        let alpha = clamp((0.18 + fresnel * 0.26 + glint * 0.24) * dist_fade, 0.0, 0.56);
        let safe_c = select(vec3<f32>(0.0), clamp(col, vec3<f32>(0.0), vec3<f32>(8.0)), all(col == col));
        return vec4<f32>(safe_c, alpha);
    }
}
