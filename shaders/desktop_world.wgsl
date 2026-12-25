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
    ui_fx: vec4<f32>,             // x = modal backdrop blur (0..1), yzw = reserved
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
    let lift = 0.02 + p1.x * 0.21 + p2.x * 0.17;
    let rush = clamp(p1.y * 0.80 + p2.y * 0.65, 0.0, 1.0);
    let p1_prev = swash_pulse(t * 0.165 - 0.24 + bay_bend).x;
    let p2_prev = swash_pulse(t * 0.102 - 0.18 - bay_bend * 0.65 + 0.37).x;
    let wet_env = max(lift + 0.05, 0.22 + max(p1.x, p1_prev * 0.90) * 0.14 + max(p2.x, p2_prev * 0.94) * 0.14);
    return vec3<f32>(lift, rush, wet_env);
}

// ---------------------------------------------------------------------------
// 100% Tropical Botanical Alpha-Cutout Masks (Banyan Sprig, Split Banana Leaf, Coconut Palm Frond)
// Returns vec3(alpha_mask, leaf_tone_var, vein_or_stem_flag)
// ---------------------------------------------------------------------------
fn eval_foliage_card(uv: vec2<f32>, style: f32) -> vec3<f32> {
    let u = clamp(uv.x, 0.0, 1.0);
    let v = clamp(uv.y, 0.0, 1.0);

    // Style 2: High-precision Coconut Palm / Tropical Sword-Fern pinnate frond (28 pairs of crisp drooping leaflets!)
    if (style > 1.5 && style < 2.5) {
        let du = abs(u - 0.5);
        // Central arching creamy-green fibrous rachis stem
        let stem_w = 0.028 * (1.0 - 0.74 * v);
        if (du < stem_w) {
            return vec3<f32>(1.0, 0.42, 1.0);
        }
        // 28 pairs of slender sword-like leaflets sweeping gracefully outward & slightly backward
        let env = sin(clamp(v * 0.97 + 0.03, 0.0, 1.0) * PI);
        let half_span = 0.495 * pow(max(env, 0.01), 0.54);
        if (du > half_span) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        let radial = du / max(half_span, 0.01);
        let phase = v * 28.0 - du * 8.2;
        let idx = floor(phase);
        let f = fract(phase) - 0.5;
        let side_seed = select(7.3, 19.1, u > 0.5);
        let blade_w = 0.39 * (1.0 - 0.68 * radial * radial) * (0.85 + 0.15 * hash21(vec2<f32>(idx, side_seed)));
        let mask = select(0.0, 1.0, abs(f) < blade_w);
        let tone = 0.76 + 0.38 * hash21(vec2<f32>(idx, side_seed + 3.1)) + 0.20 * radial;
        let vein = smoothstep(0.11, 0.0, abs(f)) * 0.40;
        return vec3<f32>(mask, tone, vein);
    }

    // Style 1: Iconic Glossy Split Tropical Banana / Traveler's Palm Leaf (midrib + parallel veins + wind tears!)
    if (style > 0.5 && style <= 1.5) {
        let du = abs(u - 0.5);
        // Thick bright lime-cream central banana midrib running down the entire leaf
        let rib_w = 0.034 * (1.0 - 0.68 * v);
        if (du < rib_w && v < 0.96) {
            return vec3<f32>(1.0, 1.22, 0.45);
        }
        // Broad paddle-shaped tropical banana blade silhouette (narrow petiole base -> wide lush blade -> rounded tip)
        let blade_env = smoothstep(0.05, 0.24, v) * pow(max(sin(clamp((v - 0.04) / 0.96, 0.0, 1.0) * PI), 0.001), 0.44);
        let half_span = 0.48 * blade_env;
        if (du > half_span || v < 0.04) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        let radial = du / max(half_span, 0.01);
        // Parallel diagonal lateral venation characteristic of tropical banana leaves!
        let diag = v * 24.0 - du * 7.5;
        let vein = pow(max(0.5 + 0.5 * cos(diag * 6.2831853), 0.0001), 6.0) * 0.28;
        // Authentic wind-torn narrow V-splits along the lateral vein direction!
        let tear_idx = floor(diag * 0.28);
        let tear_f = abs(fract(diag * 0.28) - 0.5);
        let tear_hash = hash21(vec2<f32>(tear_idx, select(5.7, 17.3, u > 0.5)));
        let has_tear = tear_hash > 0.58;
        let tear_depth = mix(0.32, 0.72, fract(tear_hash * 13.7));
        let tear_w = 0.055 * smoothstep(tear_depth, 1.0, radial);
        if (has_tear && radial > tear_depth && tear_f < tear_w) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        let strip_tone = 0.88 + 0.24 * hash21(vec2<f32>(tear_idx, select(2.1, 9.4, u > 0.5))) + 0.10 * radial;
        return vec3<f32>(1.0, strip_tone, vein);
    }

    // Style 0: Dense Fine Tropical Banyan / Coastal Almond Leaf Sprig (25 small crisp glossy leaves!)
    let du = abs(u - 0.5);
    let stem_w = 0.017 * (1.0 - 0.72 * v);
    if (du < stem_w && v > 0.02 && v < 0.92) {
        return vec3<f32>(1.0, 0.30, 1.0);
    }
    var hit_leaf = 0.0;
    var best_tone = 1.0;
    var best_vein = 0.0;
    // 25 dense, smaller, crisp pointed tropical oval leaves arranged along main stem + outer spray tiers!
    for (var i = 0; i < 25; i = i + 1) {
        let fi = f32(i);
        let h_a = hash21(vec2<f32>(fi * 2.3 + 1.1, 7.7));
        let h_b = hash21(vec2<f32>(fi * 4.1 + 3.3, 19.3));
        let tier = fi / 24.0;
        let sgn = select(-1.0, 1.0, (i % 2) == 0);
        let is_outer = (i % 3) == 2;
        let is_tip = (i == 24);
        let root_v = select(0.08 + tier * 0.80 + (h_a - 0.5) * 0.05, 0.86, is_tip);
        let root_u = select(0.5 + sgn * select(0.03, 0.16, is_outer) + (h_b - 0.5) * 0.05, 0.5, is_tip);
        let ang = select(sgn * (1.05 - tier * 0.42 + (h_a - 0.5) * 0.45), 0.0, is_tip);
        let l_len = select(0.145 + 0.065 * sin(tier * PI) + 0.025 * h_b, 0.15, is_tip);
        let l_wid = l_len * 0.42;

        let dv = vec2<f32>(u - root_u, v - root_v);
        let ca = cos(ang);
        let sa = sin(ang);
        let lx = dv.x * ca - dv.y * sa;
        let ly = dv.x * sa + dv.y * ca;
        let t_y = ly / l_len;
        if (t_y > 0.0 && t_y < 1.0) {
            let shape = sin(pow(t_y, 0.76) * PI);
            let serr = 1.0 + 0.055 * sin(t_y * 24.0);
            if (abs(lx) < l_wid * shape * serr) {
                hit_leaf = 1.0;
                best_tone = 0.72 + 0.46 * h_a + 0.16 * t_y;
                best_vein = smoothstep(0.011, 0.0, abs(lx)) * 0.34;
            }
        }
    }
    return vec3<f32>(hit_leaf, best_tone, best_vein);
}

fn apply_wind_sway(local_pos: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    // Organic species-aware marine motion for fish, stingrays & moon jellyfish (mat_kind == 4)
    if (i32(round(obj.flags.z)) == 4) {
        let t = frame.eye_time.w;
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
    let h_weight = clamp(local_pos.y * 0.22, 0.0, 1.6);
    let gust = sin(t * 1.9 + world_pos.x * 0.35 + world_pos.z * 0.25)
             + 0.45 * sin(t * 3.7 + world_pos.z * 0.85);
    let amp = obj.flags.w * h_weight * h_weight * (0.045 + 0.045 * frame.bath_meta.w);
    return world_pos + vec3<f32>(gust * amp, -abs(gust) * amp * 0.15, cos(t * 1.4 + world_pos.x * 0.4) * amp * 0.6);
}

// ---------------------------------------------------------------------------
// Pass 1: Dual-Cascade Shadow Map Shaders (with Alpha-Tested Foliage Shadows!)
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
    if (i32(round(obj.flags.z)) == 1) {
        let leaf = eval_foliage_card(in.uv, obj.pbr_tex.z);
        if (leaf.x < 0.5) {
            discard;
        }
    }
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

fn physical_sky_color(rd: vec3<f32>) -> vec3<f32> {
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_elev = clamp(sun.y, 0.0, 1.0);
    let up = clamp(rd.y, 0.0, 1.0);
    let sunset = clamp(1.0 - sun_elev * 1.55, 0.0, 1.0);

    // Rayleigh zenith-to-horizon gradient (linear HDR values)
    let day_zenith = vec3<f32>(0.06, 0.24, 0.68);
    let day_horizon = vec3<f32>(0.42, 0.68, 0.86);
    let set_zenith = vec3<f32>(0.05, 0.09, 0.28);
    let set_horizon = vec3<f32>(0.96, 0.34, 0.10);
    let zenith = mix(day_zenith, set_zenith, sunset);
    let horizon = mix(day_horizon, set_horizon, sunset);
    var col = mix(horizon, zenith, pow(up, 0.50));

    // Mie forward scattering around the sun + crisp realistic solar disc
    let sdot = max(dot(rd, sun), 0.0);
    let mie_col = mix(vec3<f32>(1.0, 0.90, 0.72), vec3<f32>(1.0, 0.38, 0.08), sunset);
    col += mie_col * (pow(sdot, 9.0) * 0.34 + pow(sdot, 96.0) * 0.90);
    let disc = smoothstep(0.9991, 0.9997, sdot);
    col += mix(vec3<f32>(4.8, 4.4, 3.6), vec3<f32>(5.5, 2.2, 0.65), sunset) * disc;

    // Soft sunlit tropical cumulus clouds
    if (rd.y > 0.025) {
        let cu = rd.xz / (rd.y + 0.14) * 1.05 + vec2<f32>(frame.eye_time.w * 0.012, frame.eye_time.w * 0.004);
        let n1 = fbm2(cu * 1.6);
        let n2 = fbm2(cu * 3.2 + vec2<f32>(4.2, 1.9));
        let density = smoothstep(0.48, 0.78, n1 * 0.68 + n2 * 0.32) * smoothstep(0.025, 0.18, rd.y);
        let silver = pow(sdot, 6.0) * 0.45;
        let cloud_lit = mix(vec3<f32>(0.95, 0.97, 1.0), vec3<f32>(1.15, 0.66, 0.38), sunset) * (1.0 + silver);
        let cloud_shad = mix(vec3<f32>(0.42, 0.54, 0.68), vec3<f32>(0.42, 0.25, 0.32), sunset);
        let ccol = mix(cloud_shad, cloud_lit, clamp(0.45 + 0.55 * n2, 0.0, 1.0));
        col = mix(col, ccol, density * 0.78);
    }

    // Subtle below-horizon marine bounce
    if (rd.y < 0.0) {
        let deep_haze = mix(vec3<f32>(0.04, 0.14, 0.22), vec3<f32>(0.18, 0.12, 0.14), sunset);
        col = mix(horizon * 0.75, deep_haze, smoothstep(0.0, -0.35, rd.y));
    }
    return col;
}

@fragment
fn sky_fs(in: SkyOut) -> GBufferOut {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let p_far = frame.inv_view_proj * vec4<f32>(ndc, 0.001, 1.0);
    let rd = normalize(p_far.xyz / p_far.w - frame.eye_time.xyz);

    var col: vec3<f32>;
    if (frame.cam_fwd.w > 0.5) {
        let depth_t = clamp(-frame.eye_time.y / 28.0, 0.0, 1.0);
        let deep = vec3<f32>(0.012, 0.085, 0.135) * (1.0 - depth_t * 0.65);
        let up_glow = vec3<f32>(0.06, 0.34, 0.40) * pow(clamp(rd.y * 0.5 + 0.5, 0.0, 1.0), 1.6);
        let sdot = max(dot(rd, normalize(frame.sun_dir_int.xyz)), 0.0);
        col = deep + up_glow + vec3<f32>(0.18, 0.45, 0.48) * pow(sdot, 10.0) * (1.0 - depth_t * 0.7);
    } else {
        col = physical_sky_color(rd);
    }
    return GBufferOut(vec4<f32>(col, 1.0), vec4<f32>(0.0, 1.0, 0.0, 600.0));
}

// ---------------------------------------------------------------------------
// Pass 2b: Dual-Cascade 9-tap Rotated Poisson PCF Soft Shadows
// ---------------------------------------------------------------------------
const POISSON9 = array<vec2<f32>, 9>(
    vec2<f32>( 0.00000000,  0.00000000),
    vec2<f32>(-0.91588581,  0.45771432), vec2<f32>( 0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870), vec2<f32>( 0.34495938,  0.29387760),
    vec2<f32>(-0.81544232, -0.87912464), vec2<f32>( 0.97484398,  0.75648379),
    vec2<f32>(-0.24188840,  0.99706507), vec2<f32>( 0.53742981, -0.47373420),
);

fn sample_cascade(tex: texture_depth_2d, vp: mat4x4<f32>, world_pos: vec3<f32>, normal: vec3<f32>,
                  bias: f32, radius_texels: f32, pixel_xy: vec2<f32>) -> f32 {
    let lp = vp * vec4<f32>(world_pos + normal * 0.045, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let z = ndc.z;
    let in_bounds = uv.x > 0.004 && uv.x < 0.996 && uv.y > 0.004 && uv.y < 0.996 && z > 0.001 && z < 0.999;

    // Interleaved gradient noise rotation to eliminate PCF banding
    let ang = fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rot = mat2x2<f32>(ca, -sa, sa, ca);
    let texel = radius_texels / 1536.0;

    var sum = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let off = (rot * POISSON9[i]) * texel;
        let suv = clamp(uv + off, vec2<f32>(0.001), vec2<f32>(0.999));
        sum += textureSampleCompare(tex, shadow_samp, suv, clamp(z - bias, 0.0, 1.0));
    }
    return select(1.0, sum / 9.0, in_bounds);
}

fn sample_csm_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>,
                     view_dist: f32, pixel_xy: vec2<f32>) -> f32 {
    let ndl = max(dot(normal, sun_dir), 0.0);
    let slope_bias = clamp(0.00055 + (1.0 - ndl) * 0.0018, 0.0004, 0.0028);
    // Keep uniform control flow for textureSampleCompare while keeping fast 9-tap rotated PCF
    let s_near = sample_cascade(csm_near_tex, frame.csm_near_vp, world_pos, normal, slope_bias, 1.75, pixel_xy);
    let s_far = sample_cascade(csm_far_tex, frame.csm_far_vp, world_pos, normal, slope_bias * 1.4, 2.15, pixel_xy);
    if (frame.screen_flags.z < 0.5) {
        return 1.0;
    }
    let split = frame.clip_center.z;
    let blend = smoothstep(split * 0.72, split * 1.05, view_dist);
    return mix(s_near, s_far, blend);
}

// ---------------------------------------------------------------------------
// M1 Physical GPU-FFT-Driven Underwater Caustics (Chromatic Focusing)
// ---------------------------------------------------------------------------
fn fft_caustic_focus(xz: vec2<f32>, depth: f32, sun_dir: vec3<f32>) -> vec3<f32> {
    if (frame.ocean_flags.y < 0.5 || depth <= 0.02) {
        return vec3<f32>(0.0);
    }
    // Project seabed point along refracted sun ray back up to the wave surface y = 0
    let refr_sun = refract(-sun_dir, vec3<f32>(0.0, 1.0, 0.0), 1.0 / 1.333);
    let surf_xz = xz - refr_sun.xz * (depth / max(-refr_sun.y, 0.18));

    // Evaluate surface slope Jacobian divergence from live GPU FFT bands 1 (32m) and 2 (4m)
    let eps = 0.08;
    let s0 = sample_ocean_band(surf_xz, 2u).slopes.xy * 1.05 + sample_ocean_band(surf_xz, 1u).slopes.xy * 0.75;
    let sx = sample_ocean_band(surf_xz + vec2<f32>(eps, 0.0), 2u).slopes.xy * 1.05
           + sample_ocean_band(surf_xz + vec2<f32>(eps, 0.0), 1u).slopes.xy * 0.75;
    let sz = sample_ocean_band(surf_xz + vec2<f32>(0.0, eps), 2u).slopes.xy * 1.05
           + sample_ocean_band(surf_xz + vec2<f32>(0.0, eps), 1u).slopes.xy * 0.75;

    // Slight RGB chromatic dispersion shift from water refractive index dispersion
    let t = frame.eye_time.w;
    let div_g = (sx.x - s0.x + sz.y - s0.y) / eps;
    let focus_scale = clamp(depth * 0.55, 0.12, 1.45);
    let k_g = 1.0 / max(0.24, 1.0 + div_g * focus_scale * 0.42);
    // Fine capillary caustic shimmer layered on top
    let p_cap = surf_xz * 2.1 + s0 * depth * 0.45;
    let c_r = pow(max(0.0, sin(p_cap.x * 2.2 + t * 1.6 + sin(p_cap.y * 1.9 - t * 1.2)) * 0.5 + 0.5), 4.0);
    let c_g = pow(max(0.0, sin((p_cap.x + 0.05) * 2.2 + t * 1.6 + sin((p_cap.y - 0.04) * 1.9 - t * 1.2)) * 0.5 + 0.5), 4.0);
    let c_b = pow(max(0.0, sin((p_cap.x + 0.10) * 2.2 + t * 1.6 + sin((p_cap.y - 0.08) * 1.9 - t * 1.2)) * 0.5 + 0.5), 4.0);

    let peak_fft = clamp((k_g - 0.85) * 0.95, 0.0, 2.2);
    let raw = vec3<f32>(
        peak_fft * 0.92 + c_r * 0.65,
        peak_fft * 1.05 + c_g * 0.72,
        peak_fft * 1.15 + c_b * 0.78,
    );
    let depth_fade = smoothstep(0.03, 0.35, depth) * exp(-depth * 0.14);
    let sun_vis = smoothstep(0.06, 0.25, sun_dir.y);
    return raw * depth_fade * sun_vis;
}

// ---------------------------------------------------------------------------
// M2 High-Precision Beach Sand & Coastal Terrain Evaluator
// ---------------------------------------------------------------------------
struct SurfProps {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: f32,
    sparkle: f32,
};

// Soft beach-sand Voronoi micro-crater / dimple heightfield (returns vec2(height, cavity_ao))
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
    // Only ~62% of cells form soft depressed hollows (natural uneven footprints/crab/wind dimples!)
    let c_mask = smoothstep(0.35, 0.72, best_seed);
    // Concave bowl center (-depth) surrounded by a subtle displaced sand rim (+berm)!
    let bowl = -smoothstep(0.46, 0.04, d) * 0.75;
    let rim = exp(-pow((d - 0.44) / 0.14, 2.0)) * 0.24;
    let h = (bowl + rim) * c_mask;
    let ao = 1.0 - smoothstep(0.44, 0.05, d) * 0.28 * c_mask;
    return vec2<f32>(h, ao);
}

fn evaluate_terrain_material(world_pos: vec3<f32>, base_n: vec3<f32>, view_dir: vec3<f32>,
                             sun_dir: vec3<f32>, dist: f32) -> SurfProps {
    let xz = world_pos.xz;
    let y = world_pos.y;
    let t = frame.eye_time.w;

    // 1. 5-Tier Coastal Swash Wetness & Multi-Zone Beach Stratification!
    //    Tier 0: Submerged seabed | Tier 1: Mirror-wet receding swash sand (very dark & glossy!)
    //    Tier 2: Damp mid-tide compacted sand + shell strandline | Tier 3: Bright fluffy dry dune sand
    //    Tier 4: Upper dune grass -> Tier 5: Tropical palm/jungle floor
    let foam_s = sample_foam_state(xz);
    let sw = eval_swash(xz, t);
    let macro_n = fbm2(xz * 0.085);
    let shore_jitter = (fbm2(xz * 0.34) - 0.5) * 0.08;
    // Tier 1: Active freshly-washed mirror-wet sand right behind receding swash waves!
    let wet_edge = sw.z + shore_jitter;
    let mirror_wet = clamp(max(1.0 - smoothstep(wet_edge - 0.06, wet_edge + 0.10, y), foam_s.y), 0.0, 1.0);
    // Tier 2: Damp half-dried mid-tide transition band (~3-4m above swash line)
    let damp_band = (1.0 - smoothstep(wet_edge + 0.08, wet_edge + 0.42, y)) * (1.0 - mirror_wet * 0.65);
    let wetness = clamp(max(mirror_wet, damp_band * 0.48), 0.0, 1.0);
    let dry_factor = 1.0 - mirror_wet * 0.90 - damp_band * 0.35;
    let sand_zone = (1.0 - smoothstep(1.65, 2.55, y)) * smoothstep(-0.25, 0.14, y);

    // 2. Soft Pillow-Like Walked-On Beach Micro-Dimples & Hollows (tactile soft sand, zero gravel noise!)
    let dimple_fade = (1.0 - smoothstep(12.0, 42.0, dist)) * sand_zone;
    var crater_grad = vec2<f32>(0.0);
    var cavity_ao = 1.0;
    if (dimple_fade > 0.01) {
        let de = 0.055;
        let c0 = sand_crater_field(xz * 0.92) * 0.72 + sand_crater_field(xz * 2.55 + vec2<f32>(7.3, 2.9)) * 0.28;
        let cx = sand_crater_field((xz + vec2<f32>(de, 0.0)) * 0.92) * 0.72
               + sand_crater_field((xz + vec2<f32>(de, 0.0)) * 2.55 + vec2<f32>(7.3, 2.9)) * 0.28;
        let cz = sand_crater_field((xz + vec2<f32>(0.0, de)) * 0.92) * 0.72
               + sand_crater_field((xz + vec2<f32>(0.0, de)) * 2.55 + vec2<f32>(7.3, 2.9)) * 0.28;
        let soft_k = clamp(0.12 + 0.88 * dry_factor, 0.10, 1.0);
        crater_grad = vec2<f32>(cx.x - c0.x, cz.x - c0.x) / de * 0.22 * dimple_fade * soft_k;
        cavity_ao = mix(1.0, clamp(c0.y, 0.76, 1.0), dimple_fade * soft_k);
    }

    // 3. Real-Time Dynamic Player Footprint Craters carved into soft sand!
    let fp = foam_s.z * sand_zone;
    var fp_grad = vec2<f32>(0.0);
    if (fp > 0.005 || dist < 18.0) {
        let fpe = 0.125;
        let fp_px = sample_foam_state(xz + vec2<f32>(fpe, 0.0)).z;
        let fp_mx = sample_foam_state(xz - vec2<f32>(fpe, 0.0)).z;
        let fp_pz = sample_foam_state(xz + vec2<f32>(0.0, fpe)).z;
        let fp_mz = sample_foam_state(xz - vec2<f32>(0.0, fpe)).z;
        fp_grad = vec2<f32>(fp_mx - fp_px, fp_mz - fp_pz) * 2.4 * sand_zone;
        cavity_ao *= (1.0 - fp * 0.34);
    }

    // 4. Wind-Blown Dry Sand Ripples + Anti-Aliased Fine Close-Up Sand Grains (silky at distance, crisp underfoot!)
    let ripple_fade = 1.0 - smoothstep(10.0, 48.0, dist);
    let warp1 = fbm2(xz * 0.28);
    let warp2 = fbm2(xz * 0.65 + vec2<f32>(5.2, 1.7));
    let ripple_mask = smoothstep(0.20, 0.72, warp1) * smoothstep(wet_edge + 0.12, wet_edge + 0.55, y) * (1.0 - smoothstep(1.55, 2.35, y));
    let r_phase1 = xz.x * 4.4 + xz.y * 1.1 + warp1 * 5.4 + warp2 * 2.2;
    let r_phase2 = xz.x * 8.0 - xz.y * 2.4 + warp2 * 4.5;
    let dr_dx = (cos(r_phase1) * 0.064 + cos(r_phase2) * 0.026) * ripple_fade * ripple_mask;
    let dr_dz = (cos(r_phase1) * 0.022 - cos(r_phase2) * 0.015) * ripple_fade * ripple_mask;

    // Anti-aliased close-range sand grains (sharp within 1..10m, smoothly fading so mid-field never looks like gravel!)
    let grain_fade_m = 1.0 - smoothstep(2.0, 11.5, dist);
    let grain_fade_f = 1.0 - smoothstep(1.0, 5.5, dist);
    let g_eps1 = 0.022;
    let g0 = value_noise(xz * 48.0);
    let gx = value_noise((xz + vec2<f32>(g_eps1, 0.0)) * 48.0);
    let gz = value_noise((xz + vec2<f32>(0.0, g_eps1)) * 48.0);
    let g_fine0 = value_noise(xz * 120.0 + vec2<f32>(11.3, 5.7));
    let g_finex = value_noise((xz + vec2<f32>(0.009, 0.0)) * 120.0 + vec2<f32>(11.3, 5.7));
    let g_finez = value_noise((xz + vec2<f32>(0.0, 0.009)) * 120.0 + vec2<f32>(11.3, 5.7));
    let grain_bump = vec2<f32>(gx - g0, gz - g0) * 1.65 * grain_fade_m
                   + vec2<f32>(g_finex - g_fine0, g_finez - g_fine0) * 1.35 * grain_fade_f;

    let wet_smooth = mix(1.0, 0.14, mirror_wet);
    var n = normalize(base_n + vec3<f32>(
        -(dr_dx + grain_bump.x * wet_smooth + crater_grad.x + fp_grad.x),
        0.0,
        -(dr_dz + grain_bump.y * wet_smooth + crater_grad.y + fp_grad.y),
    ));

    // 5. Layered Multi-Zone Tropical Beach Sand Palette!
    let fine_n = value_noise(xz * 10.0);
    let pebble_n = value_noise(xz * 26.0 + vec2<f32>(3.1, 7.4));
    let grain_speck = hash21(floor(xz * 110.0));

    // Tier 3: Warm creamy-ivory sun-bleached fluffy dry dune sand
    let dry_ivory = vec3<f32>(0.88, 0.77, 0.54);
    let dry_gold = vec3<f32>(0.74, 0.60, 0.39);
    let dry_sand_base = mix(dry_ivory, dry_gold, macro_n * 0.55 + fine_n * 0.45);
    // Tier 2: Richer warm honey-caramel damp mid-tide sand
    let damp_sand_base = mix(vec3<f32>(0.62, 0.47, 0.27), vec3<f32>(0.50, 0.37, 0.21), fine_n);
    var sand_col = mix(dry_sand_base, damp_sand_base, damp_band * 0.80);

    // Subtle fine close-up mineral quartz specks (soft contrast so beach reads as silky warm sand, not gravel!)
    let grain_tint = mix(vec3<f32>(0.92, 0.90, 0.86), vec3<f32>(1.08, 1.06, 1.03), grain_speck);
    sand_col *= mix(vec3<f32>(1.0), grain_tint, grain_fade_m * 0.68 * wet_smooth);

    // Delicate high-tide shell-grit & broken-coral strandline right along the upper edge of the swash zone!
    let strandline = exp(-pow((y - (wet_edge + 0.13)) / 0.085, 2.0));
    let shell_fleck = smoothstep(0.80, 0.95, pebble_n) * (0.25 + 0.75 * strandline) * grain_fade_m;
    sand_col = mix(sand_col, vec3<f32>(0.92, 0.87, 0.78), shell_fleck * 0.45);
    let wrack_line = smoothstep(0.68, 0.92, fbm2(xz * 2.2)) * strandline * 0.30;
    sand_col = mix(sand_col, vec3<f32>(0.24, 0.18, 0.10), wrack_line);

    // Tier 0: Submerged seabed coral sand -> deeper tropical seagrass
    let seabed_sand = mix(vec3<f32>(0.52, 0.45, 0.29), vec3<f32>(0.14, 0.24, 0.18), smoothstep(-0.8, -6.2, y) * (0.45 + 0.55 * macro_n));
    let sub_t = smoothstep(0.03, -0.32, y);
    sand_col = mix(sand_col, seabed_sand, sub_t);

    // Tier 1: UNMISTAKABLY DARKENED, WARM WET-CARAMEL MIRROR-GLOSSY SWASH SAND where waves crash & pull back!
    sand_col *= cavity_ao;
    let eff_wet = clamp(max(mirror_wet, fp * 0.62), 0.0, 1.0);
    let wet_tint = vec3<f32>(0.34, 0.29, 0.24);
    sand_col = mix(sand_col, sand_col * wet_tint, eff_wet * (1.0 - sub_t * 0.42));

    // Tier 4 & 5: Inland coastal dune grass -> lush tropical palm-grove jungle floor (pushed inland behind camp!)
    let grass_t = smoothstep(1.52 + (macro_n - 0.5) * 0.55, 2.55 + (macro_n - 0.5) * 0.45, y);
    let forest_t = smoothstep(2.85 + (macro_n - 0.5) * 0.50, 3.75, y);
    let dune_grass = mix(vec3<f32>(0.24, 0.38, 0.12), vec3<f32>(0.15, 0.29, 0.09), fine_n);
    let forest_floor = mix(vec3<f32>(0.12, 0.23, 0.07), vec3<f32>(0.18, 0.13, 0.08), fbm2(xz * 0.42));

    var albedo = mix(sand_col, dune_grass, grass_t);
    albedo = mix(albedo, forest_floor, forest_t);

    // Mirror-glossy wet sheen (roughness = 0.055!) on Tier 1 swash sand -> crisp sky reflections as waves pull back!
    let dry_rough = mix(0.94, 0.44, damp_band);
    let sand_rough = mix(dry_rough, 0.055, eff_wet * (1.0 - grass_t));
    let roughness = mix(sand_rough, 0.88, grass_t);

    // 6. Quartz Sand Sparkle Glints (sunlit granular dry sand + wet sheen sparkle)
    var sparkle = 0.0;
    let sparkle_zone = (1.0 - grass_t) * (1.0 - sub_t) * (1.0 - smoothstep(1.5, 20.0, dist)) * (1.0 - mirror_wet * 0.72);
    if (sparkle_zone > 0.01) {
        let grid_cell = floor(world_pos * 64.0);
        let rnd = hash33(grid_cell);
        let micro_n = normalize(n + (rnd - 0.5) * 0.65);
        let h_vec = normalize(sun_dir + view_dir);
        let glint = pow(max(dot(micro_n, h_vec), 0.0), 175.0);
        sparkle = glint * smoothstep(0.60, 0.98, rnd.z) * sparkle_zone * 2.8;
    }

    return SurfProps(albedo, n, 0.0, roughness, 0.0, sparkle);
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
    let wn = normalize(m3 * in.nrm);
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

@fragment
fn opaque_fs(in: OpaqueOut, @builtin(front_facing) is_front: bool) -> GBufferOut {
    let sun_dir = normalize(frame.sun_dir_int.xyz);
    let sun_int = frame.sun_dir_int.w;
    let view_vec = frame.eye_time.xyz - in.world_pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);

    var n = normalize(in.world_nrm);
    let mat_kind = i32(round(obj.flags.z));
    if (mat_kind == 5 && !is_front) {
        n = -n;
    }

    var surf: SurfProps;
    var cut_discard = false;
    if (obj.flags.y > 0.5) {
        surf = evaluate_terrain_material(in.world_pos, n, view_dir, sun_dir, dist);
    } else {
        // Convert authored sRGB material color to linear HDR space
        var base = pow(clamp(obj.color_emissive.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
        // Skip generic checker/stripe multiplier on foliage (1), fish (4), & coral (6), which use pbr_tex.zw for botanical/species IDs!
        if (mat_kind != 1 && mat_kind != 4 && mat_kind != 6) {
            let pat = procedural_pattern(in.uv, in.world_pos, obj.pbr_tex.z, max(obj.pbr_tex.w, 1.0));
            base *= pat;
        }
        var rough = clamp(obj.pbr_tex.y, 0.06, 0.98);
        var metal = clamp(obj.pbr_tex.x, 0.0, 1.0);

        // Hard chiseled coastal basalt & granite rocks: sharp angular cracks, cleavage ledges & wet glossy tide band!
        if (mat_kind == 2) {
            let rp = in.world_pos.xz * 1.45 + vec2<f32>(in.world_pos.y * 0.95, -in.world_pos.y * 0.72);
            let rn = fbm2(rp);
            let fine_r = value_noise(in.world_pos.xz * 11.5 + in.world_pos.y * 8.4);
            // Crisp angular stepped horizontal basalt fracture seams!
            let strata_raw = sin(in.world_pos.y * 9.5 + rn * 3.2);
            let strata = smoothstep(-0.35, 0.35, strata_raw);
            // Sharp dark fracture fissure lines cutting across hard rock planes!
            let crack_n = abs(fbm2(in.world_pos.xz * 3.1 - vec2<f32>(in.world_pos.y * 2.2, -in.world_pos.y * 1.8)) - 0.5);
            let crack_mask = smoothstep(0.018, 0.085, crack_n);
            let warm_stone = mix(vec3<f32>(0.74, 0.75, 0.76), vec3<f32>(1.08, 1.00, 0.88), strata * 0.60 + rn * 0.40);
            base *= warm_stone * mix(0.42, 1.14, crack_mask * 0.72 + fine_r * 0.28);
            // Sun-bleached mineral contrast on steep angular facets
            let dry_wear = smoothstep(0.45, 0.92, abs(n.x) + abs(n.z)) * smoothstep(0.55, 1.4, in.world_pos.y);
            base = mix(base, base * 1.18, dry_wear * 0.35);
            // Coastal tide-line wetness + mossy damp ledges + dry lichen
            let wet_rock = 1.0 - smoothstep(-0.10, 0.74, in.world_pos.y);
            let moss = smoothstep(0.45, -0.35, in.world_pos.y) * smoothstep(0.35, 0.85, n.y);
            let lichen = smoothstep(0.75, 2.2, in.world_pos.y) * smoothstep(0.60, 0.92, n.y) * smoothstep(0.46, 0.74, rn);
            base = mix(base, vec3<f32>(0.07, 0.16, 0.08), moss * 0.58);
            base = mix(base, vec3<f32>(0.24, 0.27, 0.16), lichen * 0.32);
            base *= mix(1.0, 0.42, wet_rock);
            rough = mix(rough, 0.12, wet_rock);
            // Crisp high-frequency chiseled stone fracture micro-normal bump!
            let b_eps = 0.055;
            let b0 = abs(fbm2(in.world_pos.xz * 4.6 + in.world_pos.y * 3.2) - 0.5) + fine_r * 0.18;
            let bx = abs(fbm2((in.world_pos.xz + vec2<f32>(b_eps, 0.0)) * 4.6 + in.world_pos.y * 3.2) - 0.5)
                   + value_noise((in.world_pos.xz + vec2<f32>(b_eps, 0.0)) * 11.5 + in.world_pos.y * 8.4) * 0.18;
            let bz = abs(fbm2((in.world_pos.xz + vec2<f32>(0.0, b_eps)) * 4.6 + in.world_pos.y * 3.2) - 0.5)
                   + value_noise((in.world_pos.xz + vec2<f32>(0.0, b_eps)) * 11.5 + in.world_pos.y * 8.4) * 0.18;
            let by = abs(fbm2(in.world_pos.xz * 4.6 + (in.world_pos.y + b_eps) * 3.2) - 0.5)
                   + value_noise(in.world_pos.xz * 11.5 + (in.world_pos.y + b_eps) * 8.4) * 0.18;
            n = normalize(n + vec3<f32>(b0 - bx, (b0 - by) * 0.75, b0 - bz) * 1.65);
        } else if (mat_kind == 3) {
            // Crafted wooden planks / pier / cabin / tree bark: subtle wood grain + wet glossy base near water
            let plank_id = floor(in.world_pos.x * 3.2);
            let plank_seam = smoothstep(0.0, 0.05, fract(in.world_pos.x * 3.2))
                           * smoothstep(0.0, 0.05, 1.0 - fract(in.world_pos.x * 3.2));
            let plank_tone = 0.88 + 0.18 * hash21(vec2<f32>(plank_id, 7.1));
            let fine_grain = 0.91 + 0.11 * sin(in.world_pos.z * 24.0 + value_noise(in.world_pos.xz * 4.5) * 3.8);
            if (abs(n.y) > 0.7) {
                base *= plank_tone * fine_grain * mix(0.62, 1.0, plank_seam);
            } else {
                let slat = smoothstep(0.0, 0.06, fract(in.world_pos.y * 4.0))
                         * smoothstep(0.0, 0.06, 1.0 - fract(in.world_pos.y * 4.0));
                base *= (0.90 + 0.14 * value_noise(in.world_pos.xz * 3.5 + in.world_pos.y * 2.2)) * mix(0.74, 1.0, slat);
            }
            let wet_wood = 1.0 - smoothstep(-0.05, 0.52, in.world_pos.y);
            base *= mix(1.0, 0.46, wet_wood);
            rough = mix(rough, 0.20, wet_wood);
        } else if (mat_kind == 1) {
            // Per-pixel tropical botanical alpha-cutout foliage (deferred discard keeps CSM sampling uniform!)
            let leaf = eval_foliage_card(in.uv, obj.pbr_tex.z);
            if (leaf.x < 0.5) {
                cut_discard = true;
            }
            if (!is_front) {
                n = -n;
            }
            if (leaf.z > 0.75) {
                // Woody inner twig / palm rachis stem color
                base = vec3<f32>(0.12, 0.085, 0.042);
                rough = 0.82;
            } else {
                let vn = fbm2(in.world_pos.xz * 0.85 + in.world_pos.y * 0.65);
                let leaf_grad = clamp(in.uv.y, 0.0, 1.0);
                let tip_tint = mix(vec3<f32>(0.76, 0.88, 0.72), vec3<f32>(1.24, 1.30, 0.84), leaf_grad * 0.55 + vn * 0.45);
                let up_ao = mix(0.70, 1.16, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
                base *= tip_tint * leaf.y * up_ao * (1.0 + leaf.z * 0.42);
            }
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
                    n = normalize(n + vec3<f32>(sf.x * 0.14, sf.y * 0.14, 0.0) * s_fade);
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
            n = normalize(n + vec3<f32>(best_pr.x, (fine_calc - 0.5) * 0.45, best_pr.y) * 0.52 * pore_fade);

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
        }
        surf = SurfProps(base, n, metal, rough, obj.color_emissive.w, 0.0);
    }

    let N = surf.normal;
    let ndv = max(dot(N, view_dir), 0.001);
    let ndl = max(dot(N, sun_dir), 0.0);
    let shadow = sample_csm_shadow(in.world_pos, N, sun_dir, in.view_z, in.clip.xy);
    if (cut_discard) {
        discard;
    }

    // Sun color warms smoothly at lower elevations
    let sunset = clamp(1.0 - clamp(sun_dir.y, 0.0, 1.0) * 1.55, 0.0, 1.0);
    let sun_col = mix(vec3<f32>(1.05, 0.99, 0.90), vec3<f32>(1.25, 0.62, 0.28), sunset) * sun_int * 1.55;

    // Cook-Torrance GGX direct sun lighting
    let H = normalize(sun_dir + view_dir);
    let ndh = max(dot(N, H), 0.0);
    let hdv = max(dot(H, view_dir), 0.0);
    let F0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let F = F0 + (1.0 - F0) * pow(clamp(1.0 - hdv, 0.0001, 1.0), 5.0);
    let alpha = max(surf.roughness * surf.roughness, 0.012);
    let D = ggx_distribution(ndh, alpha);
    let G = smith_geometry(ndv, ndl, surf.roughness);
    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    let kD = (1.0 - F) * (1.0 - surf.metallic);
    let direct = (kD * surf.albedo / PI + spec) * sun_col * ndl * shadow;

    // Backlit Subsurface Scattering for Foliage (1), Translucent Fish Fins/Jellyfish (4), & Living Reef Corals (6)!
    var foliage_sss = vec3<f32>(0.0);
    if (mat_kind == 1) {
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0), 3.0);
        let wrap_ndl = max(0.0, (dot(N, sun_dir) + 0.45) / 1.45);
        foliage_sss = surf.albedo * vec3<f32>(0.55, 0.85, 0.20) * (back_dot * 0.65 + wrap_ndl * 0.22) * sun_col * (0.35 + 0.65 * shadow);
    } else if (mat_kind == 6) {
        let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0), 2.5);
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
    let lamp_h = normalize(lamp_dir + view_dir);
    let lamp_spec = pow(max(dot(N, lamp_h), 0.0), mix(12.0, 96.0, 1.0 - surf.roughness)) * 0.35;
    let lamp_col = pow(clamp(frame.lamp_col_amb.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    let point_lit = (surf.albedo * lamp_ndl + vec3<f32>(lamp_spec)) * lamp_col * lamp_att * 1.4;

    // Physical Sky Hemisphere IBL + Mirror-like Specular Sky Reflection (makes wet sand & gunmetal shine!)
    let sky_zen = mix(vec3<f32>(0.24, 0.46, 0.78), vec3<f32>(0.26, 0.24, 0.38), sunset);
    let ground_b = mix(vec3<f32>(0.26, 0.22, 0.16), vec3<f32>(0.18, 0.13, 0.11), sunset);
    let hemi = mix(ground_b, sky_zen, N.y * 0.5 + 0.5);
    let refl_dir = reflect(-view_dir, N);
    let env_refl = physical_sky_color(refl_dir);
    let F_env = F0 + (max(vec3<f32>(1.0 - surf.roughness), F0) - F0) * pow(1.0 - ndv, 5.0);
    let amb_scale = max(frame.lamp_col_amb.w, 0.18);
    let env_scale = select(0.52, 0.16, mat_kind == 1);
    let ibl = (1.0 - surf.metallic) * surf.albedo * hemi * amb_scale * 1.15
            + env_refl * F_env * (1.0 - surf.roughness * 0.78) * env_scale;

    // Quartz Sand Sparkle Glints
    let glint = sun_col * surf.sparkle * shadow;

    var color = direct + foliage_sss + point_lit + ibl + glint + surf.albedo * surf.emissive * 2.2;

    // Live Physical GPU-FFT Underwater Caustics on shallow seabed, coral, rocks & fish!
    if (in.world_pos.y < 0.04) {
        let depth = -in.world_pos.y;
        let caust = fft_caustic_focus(in.world_pos.xz, depth, sun_dir);
        let up_mask = clamp(N.y * 0.75 + 0.35, 0.0, 1.0);
        color += surf.albedo * caust * sun_col * up_mask * (0.25 + 0.75 * shadow) * 0.95;

        // When the camera itself is underwater, apply Beer-Lambert underwater fog to distant seabed/fish
        if (frame.cam_fwd.w > 0.5) {
            let trans = exp(-vec3<f32>(0.28, 0.095, 0.055) * dist);
            let uw_fog = vec3<f32>(0.018, 0.13, 0.17) * (0.5 + 0.5 * clamp(sun_dir.y, 0.1, 1.0));
            color = mix(uw_fog, color, trans);
        }
    }

    // Selected object rim highlight (for course menu editing)
    if (obj.flags.x > 0.5) {
        let rim = pow(1.0 - ndv, 2.6);
        color += vec3<f32>(1.4, 0.95, 0.25) * rim * 0.9;
    }

    // Gentle above-water atmospheric aerial perspective fog (keeps distant cliffs & horizon cohesive)
    if (frame.cam_fwd.w < 0.5) {
        let fog_t = 1.0 - exp(-max(dist - 22.0, 0.0) * 0.0052);
        let fog_col = physical_sky_color(normalize(vec3<f32>(-view_dir.x, 0.06, -view_dir.z)));
        color = mix(color, fog_col, clamp(fog_t, 0.0, 0.72));
    }

    return GBufferOut(vec4<f32>(max(color, vec3<f32>(0.0)), 1.0), vec4<f32>(N, in.view_z));
}
