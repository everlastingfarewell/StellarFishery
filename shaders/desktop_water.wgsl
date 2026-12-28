// StellarFishery Desktop High-Precision Optical Ocean Shader (M1 Core)
// Features:
//   1. 8-Level Stitched GPU Clipmap (0.125m near player to 512m horizon)
//   2. 3-Cascade 64x64 JONSWAP GPU IFFT + 320m swell + 128x128 2D Wave PDE Contact Field
//   3. Real 2D Bathymetry Shoaling & Shoreline Wave Damping
//   4. Energy-to-Roughness Cascade Roll-Off (anti-aliases distant waves)
//   5. Dual-Layer Scrolling Capillary Micro-Detail Normals (crisp sun glitter)
//   6. True Screen-Space Refraction with Foreground-Occlusion Leak Rejection
//   7. Exact Underwater Optical Path Length + Per-Channel Beer-Lambert Transmission
//   8. 64-Step Screen-Space Reflection (SSR) + Physical Sky/Cloud Reflection + GGX Specular
//   9. Schlick Fresnel + Backlit Wave-Crest Subsurface Scattering (SSS)
//  10. Underwater Snell's Window & Total Internal Reflection (TIR)
//  11. GPU-Advected Jacobian Whitecap + 2D Shore Surf + Porous Cellular Foam

const FFT_SIZE: u32 = 64u;
const FFT_CELLS: u32 = 4096u;
const PI: f32 = 3.14159265359;
const GRAVITY: f32 = 9.81;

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
    sim_grid: vec4<f32>,          // x = origin_x, y = origin_z, z = dx(0.125), w = N(128)
    bath_rect: vec4<f32>,         // x = x0, y = z0, z = 1/span_x, w = 1/span_z
    bath_meta: vec4<f32>,         // x = w, y = h, z = swell_amp, w = wind_factor
    clip_center: vec4<f32>,       // x = cx, y = cz, z = csm_split, w = exposure
    ui_fx: vec4<f32>,             // x = modal backdrop blur (0..1), yzw = reserved
};

struct OceanField {
    disp: vec4<f32>,
    slopes: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> ocean_field: array<OceanField>;
@group(0) @binding(2) var<storage, read> wave_state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> foam_state: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bath_field: array<f32>;
@group(0) @binding(5) var<storage, read> clip_coords: array<vec2<f32>>;
@group(0) @binding(6) var opaque_color: texture_2d<f32>;
@group(0) @binding(7) var opaque_gbuf: texture_2d<f32>;
@group(0) @binding(8) var lin_samp: sampler;
@group(0) @binding(9) var csm_near_tex: texture_depth_2d;
@group(0) @binding(10) var csm_far_tex: texture_depth_2d;
@group(0) @binding(11) var shadow_samp: sampler_comparison;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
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
    for (var i = 0; i < 3; i = i + 1) {
        v += a * value_noise(q);
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q + vec2<f32>(9.1, 4.7);
        a *= 0.5;
    }
    return v;
}

// Cellular Voronoi distance for natural lacy ocean foam webbing
fn cellular_foam(p: vec2<f32>) -> f32 {
    let n = floor(p);
    let f = fract(p);
    var md = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let h = vec2<f32>(hash21(n + g), hash21(n + g + vec2<f32>(19.3, 47.1)));
            let r = g + h - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

// Individual spherical micro-bubble layer: returns vec4(bubble_coverage, dome_nx, dome_nz, sparkle_seed)
fn micro_bubble_layer(p: vec2<f32>) -> vec4<f32> {
    let n = floor(p);
    let f = fract(p);
    var md = 8.0;
    var best_r = vec2<f32>(0.0);
    var best_id = 0.5;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let cell = n + g;
            let h1 = hash21(cell);
            let h2 = hash21(cell + vec2<f32>(19.3, 47.1));
            let r = g + vec2<f32>(0.16 + 0.68 * h1, 0.16 + 0.68 * h2) - f;
            let d2 = dot(r, r);
            if (d2 < md) {
                md = d2;
                best_r = r;
                best_id = hash21(cell + vec2<f32>(71.7, 23.9));
            }
        }
    }
    let d = sqrt(md);
    let rad = mix(0.24, 0.46, best_id);
    let cov = smoothstep(rad + 0.04, rad - 0.09, d);
    let rel = clamp(-best_r / max(rad, 0.05), vec2<f32>(-1.0), vec2<f32>(1.0));
    return vec4<f32>(cov, rel.x * cov, rel.y * cov, best_id * cov);
}

// Shared asymmetric swash bore: fast surging wave rush onto beach, slow glossy retreat!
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

fn sample_bath(xz: vec2<f32>) -> f32 {
    let uv = clamp((xz - frame.bath_rect.xy) * frame.bath_rect.zw, vec2<f32>(0.0), vec2<f32>(0.9999));
    let w = i32(frame.bath_meta.x);
    let h = i32(frame.bath_meta.y);
    let fx = uv.x * f32(w - 1);
    let fz = uv.y * f32(h - 1);
    let x0 = clamp(i32(floor(fx)), 0, w - 2);
    let z0 = clamp(i32(floor(fz)), 0, h - 2);
    let tx = fx - f32(x0);
    let tz = fz - f32(z0);
    let a = bath_field[u32(z0 * w + x0)];
    let b = bath_field[u32(z0 * w + x0 + 1)];
    let c = bath_field[u32((z0 + 1) * w + x0)];
    let d = bath_field[u32((z0 + 1) * w + x0 + 1)];
    return mix(mix(a, b, tx), mix(c, d, tx), tz);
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
    var res = OceanField(
        mix(mix(a.disp, e.disp, f.x), mix(c.disp, d.disp, f.x), f.y),
        mix(mix(a.slopes, e.slopes, f.x), mix(c.slopes, d.slopes, f.x), f.y),
    );
    if (band == 0u && frame.bath_meta.z > 0.001) {
        let dir = vec2<f32>(0.8, 0.6);
        let k = 0.019635;
        let omega = sqrt(GRAVITY * k);
        let phase = k * dot(dir, xz) - omega * frame.eye_time.w;
        let amp = frame.bath_meta.z;
        let hd = -amp * dir * sin(phase);
        res.disp += vec4<f32>(hd.x, amp * cos(phase), hd.y, 0.0);
        res.slopes += vec4<f32>(-amp * k * dir * sin(phase), amp * omega * dir * cos(phase));
    }
    return res;
}

fn ring_addr(c: vec2<i32>) -> u32 {
    let n = i32(frame.sim_grid.w);
    let mask = n - 1;
    let origin = vec2<i32>(i32(frame.sim_grid.x), i32(frame.sim_grid.y));
    let phys = (clamp(c, vec2<i32>(0), vec2<i32>(mask)) + origin) & vec2<i32>(mask);
    return u32(phys.y * n + phys.x);
}

fn physical_sky_color(rd: vec3<f32>) -> vec3<f32> {
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_elev = clamp(sun.y, 0.0, 1.0);
    let up = clamp(rd.y, 0.0, 1.0);
    let sunset = clamp(1.0 - sun_elev * 1.55, 0.0, 1.0);
    let zenith = mix(vec3<f32>(0.06, 0.24, 0.68), vec3<f32>(0.05, 0.09, 0.28), sunset);
    let horizon = mix(vec3<f32>(0.42, 0.68, 0.86), vec3<f32>(0.96, 0.34, 0.10), sunset);
    var col = mix(horizon, zenith, pow(up, 0.50));
    let sdot = max(dot(rd, sun), 0.0);
    let mie_col = mix(vec3<f32>(1.0, 0.90, 0.72), vec3<f32>(1.0, 0.38, 0.08), sunset);
    col += mie_col * (pow(sdot, 9.0) * 0.34 + pow(sdot, 96.0) * 0.90);
    col += mix(vec3<f32>(4.8, 4.4, 3.6), vec3<f32>(5.5, 2.2, 0.65), sunset) * smoothstep(0.9991, 0.9997, sdot);
    if (rd.y > 0.025) {
        let cu = rd.xz / (rd.y + 0.14) * 1.05 + vec2<f32>(frame.eye_time.w * 0.012, frame.eye_time.w * 0.004);
        let n1 = fbm2(cu * 1.6);
        let n2 = fbm2(cu * 3.2 + vec2<f32>(4.2, 1.9));
        let density = smoothstep(0.48, 0.78, n1 * 0.68 + n2 * 0.32) * smoothstep(0.025, 0.18, rd.y);
        let cloud_lit = mix(vec3<f32>(0.95, 0.97, 1.0), vec3<f32>(1.15, 0.66, 0.38), sunset);
        let cloud_shad = mix(vec3<f32>(0.42, 0.54, 0.68), vec3<f32>(0.42, 0.25, 0.32), sunset);
        col = mix(col, mix(cloud_shad, cloud_lit, clamp(0.45 + 0.55 * n2, 0.0, 1.0)), density * 0.78);
    }
    return col;
}

// ---------------------------------------------------------------------------
// Vertex Stage: Stitched 8-Level GPU Clipmap + FFT + Wave PDE + Shoaling
// ---------------------------------------------------------------------------
struct WaterVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) local_slope: vec2<f32>,
    @location(2) foam_cov: f32,
    @location(3) rough: f32,
    @location(4) bed_y: f32,
    @location(5) view_z: f32,
    @location(6) wave_xz: vec2<f32>,
};

fn wave_band_weight(band: u32, radius: f32) -> f32 {
    let cutoffs = array<f32, 3>(440.0, 72.0, 9.0);
    let cut = cutoffs[band];
    return 1.0 - smoothstep(cut, cut * 2.0, radius);
}

@vertex
fn water_vs(@builtin(vertex_index) id: u32) -> WaterVertex {
    let dx = frame.sim_grid.z;
    let n = i32(frame.sim_grid.w);
    let offset = clip_coords[id] * dx;
    let xz = frame.clip_center.xy + offset;
    let radius = max(abs(offset.x), abs(offset.y));

    // Real 2D bathymetry at vertex for shoaling & shore wave damping
    let bed_h = sample_bath(xz);
    let still_depth = max(0.0, -bed_h);
    let shoal_amp = smoothstep(-0.18, 1.45, still_depth);
    let shoal_horiz = smoothstep(0.0, 1.8, still_depth);

    // Local 2D Wave PDE contact field (16m x 16m around player)
    let origin = vec2<i32>(i32(frame.sim_grid.x), i32(frame.sim_grid.y));
    let c = vec2<i32>(round(xz / dx)) - origin;
    let edge = min(min(c.x, c.y), min((n - 1) - c.x, (n - 1) - c.y));
    let local_w = smoothstep(0.0, 6.0, f32(edge)) * smoothstep(-0.10, 0.25, still_depth);

    let h_c = wave_state[ring_addr(c)].x;
    let h_px = wave_state[ring_addr(c + vec2<i32>(1, 0))].x;
    let h_mx = wave_state[ring_addr(c - vec2<i32>(1, 0))].x;
    let h_pz = wave_state[ring_addr(c + vec2<i32>(0, 1))].x;
    let h_mz = wave_state[ring_addr(c - vec2<i32>(0, 1))].x;

    var pos = vec3<f32>(xz.x, h_c * local_w, xz.y);
    var local_slope = local_w * vec2<f32>(h_px - h_mx, h_pz - h_mz) / (2.0 * dx);
    var spectral_slope = vec2<f32>(0.0);
    var rough = 0.032;

    // 3-Cascade 64x64 GPU JONSWAP FFT with distance roll-off -> roughness anti-aliasing
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        let w = wave_band_weight(b, radius);
        let band = sample_ocean_band(xz, b);
        let damp_y = mix(0.28, 1.0, shoal_amp);
        pos.x += w * band.disp.x * shoal_horiz;
        pos.z += w * band.disp.z * shoal_horiz;
        pos.y += w * band.disp.y * damp_y;
        spectral_slope += w * band.slopes.xy * damp_y;
        rough += 0.042 * (1.0 - w) * frame.bath_meta.w;
    }

    // Dramatic asymmetric swash bore: surges rapidly 3.5-5m onto the curved beach, then slowly drains!
    let sw = eval_swash(xz, frame.eye_time.w);
    let swash_zone = 1.0 - smoothstep(0.15, 2.4, still_depth);
    let pre_depth = sw.x - bed_h;
    // Steep frothy curling bore lip on the rushing front edge of incoming waves!
    let bore_band = smoothstep(-0.08, 0.04, pre_depth) * (1.0 - smoothstep(0.05, 0.26, max(pre_depth, 0.0)));
    let bore_lip = sw.y * 0.048 * bore_band;
    pos.y += (sw.x + bore_lip) * swash_zone;
    local_slope.x -= sw.y * 0.34 * bore_band * swash_zone;

    // GPU-advected foam from local interaction patch + surging bore & offshore whitecaps
    let local_foam = foam_state[ring_addr(c)].x * local_w;
    let far_depth = pos.y - bed_h;
    let far_bore = (1.0 - smoothstep(0.015, 0.22, max(far_depth, 0.0)))
                 * smoothstep(0.004, 0.04, far_depth)
                 * (0.48 + 0.52 * sw.y);
    let far_shore = (1.0 - smoothstep(0.14, 0.50, max(far_depth, 0.0)))
                  * smoothstep(0.06, 0.18, far_depth)
                  * (0.28 + 0.42 * sw.y);
    let far_crest = smoothstep(0.36, 0.75, pos.y + length(local_slope + spectral_slope) * 0.35)
                  * frame.bath_meta.w * (1.0 - local_w) * 0.55;
    let foam_cov = clamp(max(local_foam, (far_bore + far_shore) * (1.0 - local_w * 0.45)) + far_crest, 0.0, 0.98);

    let clip = frame.view_proj * vec4<f32>(pos, 1.0);
    return WaterVertex(clip, pos, local_slope, foam_cov, rough, bed_h, clip.w, xz);
}

// ---------------------------------------------------------------------------
// Fragment Stage: Per-Pixel Fine FFT + 4-Octave Capillary Normals, 3D Foam, Glitter
// ---------------------------------------------------------------------------
fn capillary_gradient(p: vec2<f32>) -> vec2<f32> {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (1.0 - f) * (1.0 - f);
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return du * vec2<f32>(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
}

fn capillary_micro_slope(xz: vec2<f32>, dist: f32, footprint: f32) -> vec2<f32> {
    let t = frame.eye_time.w;
    let fade_far = (1.0 - smoothstep(16.0, 110.0, dist)) * (0.55 + 0.55 * frame.bath_meta.w);
    let fade_ultra = (1.0 - smoothstep(4.0, 32.0, dist)) * (0.65 + 0.45 * frame.bath_meta.w);
    if (fade_far <= 0.004) {
        return vec2<f32>(0.0);
    }
    // 2. 4-octave anisotropic cross-drifting capillary ripples (crisp liquid micro-detail!)
    let p1 = xz * 2.8 + vec2<f32>(t * 0.48, t * 0.31);
    let p2 = xz * 6.4 + vec2<f32>(-t * 0.62, t * 0.42);
    let g1 = capillary_gradient(p1) * (1.0 - smoothstep(0.22, 0.65, footprint * 2.8));
    let g2 = capillary_gradient(p2) * (1.0 - smoothstep(0.22, 0.65, footprint * 6.4));

    var fine_g = vec2<f32>(0.0);
    if (fade_ultra > 0.01) {
        let p3 = xz * 14.5 + vec2<f32>(t * 0.85, -t * 0.58);
        let p4 = xz * 27.0 + vec2<f32>(-t * 1.05, -t * 0.72);
        let g3 = capillary_gradient(p3) * (1.0 - smoothstep(0.22, 0.65, footprint * 14.5));
        let g4 = capillary_gradient(p4) * (1.0 - smoothstep(0.22, 0.65, footprint * 27.0));
        fine_g = (g3 * 0.018 + g4 * 0.010) * fade_ultra;
    }

    return (g1 * 0.056 + g2 * 0.034) * fade_far + fine_g;
}

// Multi-scale domain-warped frothy bubble density (returns vec2(lacy_foam, micro_bubbles))
fn evaluate_foam_layers(xz: vec2<f32>, flow: vec2<f32>, t: f32) -> vec2<f32> {
    // Domain-warp by live wave advection + swirling fbm turbulence so foam never looks like a rigid decal!
    let w1 = fbm2(xz * 0.68 + vec2<f32>(t * 0.10, -t * 0.07));
    let w2 = fbm2(xz * 1.45 - vec2<f32>(t * 0.14, t * 0.09) + vec2<f32>(4.7, 2.3));
    let warp = vec2<f32>(w1 - 0.5, w2 - 0.5) * 0.72 - flow * 0.12;
    let p_base = xz + warp;

    // 3 scales of Voronoi bubble cells: large frothy rings, medium lace webs, tiny sparkling spray micro-bubbles
    let c_lg = cellular_foam(p_base * 1.85 + vec2<f32>(t * 0.05, -t * 0.03));
    let c_md = cellular_foam(p_base * 4.40 + vec2<f32>(3.7 - t * 0.08, 1.9 + t * 0.06));
    let c_sm = cellular_foam(p_base * 11.5 + vec2<f32>(-t * 0.14, t * 0.11));

    // Interconnected lacy foam walls (high along cell boundaries, open dark-water pores inside!)
    let rim_lg = smoothstep(0.32, 0.72, c_lg);
    let rim_md = smoothstep(0.28, 0.70, c_md);
    let bubbles = smoothstep(0.45, 0.85, c_sm);
    let lace = clamp(rim_lg * 0.52 + rim_md * 0.48, 0.0, 1.0);
    return vec2<f32>(lace * (0.52 + 0.58 * w2), bubbles * (0.45 + 0.55 * w1));
}

struct TraceHit {
    color: vec3<f32>,
    distance: f32,
    confidence: f32,
};

fn safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn trace_ssr(start: vec3<f32>, dir: vec3<f32>, cam_dist: f32, roughness: f32) -> TraceHit {
    if (frame.ocean_flags.x < 0.5 || cam_dist > 50.0 || dir.y > 0.62) {
        return TraceHit(vec3<f32>(0.0), 0.0, 0.0);
    }
    let dims = vec2<f32>(textureDimensions(opaque_gbuf));
    var prev_t = 0.0;
    for (var i = 1; i <= 24; i = i + 1) {
        let fi = f32(i);
        let t = fi * (0.14 + 0.048 * fi);
        let p = start + dir * t;
        let q = frame.view_proj * vec4<f32>(p, 1.0);
        if (q.w < 0.15) {
            break;
        }
        let uv = q.xy / q.w * vec2<f32>(0.5, -0.5) + 0.5;
        if (any(uv <= vec2<f32>(0.002)) || any(uv >= vec2<f32>(0.998))) {
            break;
        }
        let pix = vec2<i32>(uv * dims);
        let scene_z = textureLoad(opaque_gbuf, pix, 0).w;
        if (scene_z < 550.0 && scene_z <= q.w) {
            let thickness = 0.22 + 1.55 * (t - prev_t);
            if (q.w - scene_z < thickness) {
                var lo = prev_t;
                var hi = t;
                var hit_uv = uv;
                var hit_error = q.w - scene_z;
                for (var j = 0; j < 5; j = j + 1) {
                    let mid = (lo + hi) * 0.5;
                    let m = frame.view_proj * vec4<f32>(start + dir * mid, 1.0);
                    let mu = m.xy / max(m.w, 0.14) * vec2<f32>(0.5, -0.5) + 0.5;
                    let safe_uv = clamp(mu, vec2<f32>(0.002), vec2<f32>(0.998));
                    let mz = textureLoad(opaque_gbuf, vec2<i32>(safe_uv * dims), 0).w;
                    if (m.w >= 0.14 && all(safe_uv == mu) && mz < 550.0 && m.w >= mz) {
                        hi = mid;
                        hit_uv = mu;
                        hit_error = m.w - mz;
                    } else {
                        lo = mid;
                    }
                }
                let edge = min(hit_uv, vec2<f32>(1.0) - hit_uv);
                let conf = smoothstep(0.0, 0.09, min(edge.x, edge.y))
                         * (1.0 - smoothstep(23.0, 31.0, hi))
                         * (1.0 - smoothstep(0.12, 0.65, hit_error));
                let radius = (0.8 + roughness * 10.0) / dims;
                let d1 = vec2<f32>(radius.x, radius.y);
                let d2 = vec2<f32>(radius.x, -radius.y);
                let center = textureSampleLevel(opaque_color, lin_samp, hit_uv, 0.0).rgb;
                let corners = textureSampleLevel(opaque_color, lin_samp, hit_uv + d1, 0.0).rgb
                            + textureSampleLevel(opaque_color, lin_samp, hit_uv - d1, 0.0).rgb
                            + textureSampleLevel(opaque_color, lin_samp, hit_uv + d2, 0.0).rgb
                            + textureSampleLevel(opaque_color, lin_samp, hit_uv - d2, 0.0).rgb;
                return TraceHit(center * 0.44 + corners * 0.14, hi, conf);
            }
            break;
        }
        prev_t = t;
    }
    return TraceHit(vec3<f32>(0.0), 0.0, 0.0);
}

fn trace_air_refraction(start: vec3<f32>, dir: vec3<f32>) -> TraceHit {
    let dims = vec2<f32>(textureDimensions(opaque_gbuf));
    let eye = frame.eye_time.xyz;
    let surface_z = dot(start - eye, frame.cam_fwd.xyz);
    var prev_t = 0.0;
    for (var i = 1; i <= 24; i = i + 1) {
        let fi = f32(i);
        let t = fi * (0.10 + 0.065 * fi);
        let p = start + dir * t;
        let q = frame.view_proj * vec4<f32>(p, 1.0);
        if (q.w < 0.14) {
            break;
        }
        let uv = q.xy / q.w * vec2<f32>(0.5, -0.5) + 0.5;
        if (any(uv <= vec2<f32>(0.002)) || any(uv >= vec2<f32>(0.998))) {
            break;
        }
        let scene_z = textureLoad(opaque_gbuf, vec2<i32>(uv * dims), 0).w;
        // The G-buffer stores camera-forward distance. Reconstruct the sampled
        // height along this screen ray and reject submerged or foreground hits.
        let scene_y = eye.y + (p.y - eye.y) * scene_z / q.w;
        let depth_delta = q.w - scene_z;
        let thickness = 0.08 + (t - prev_t) * abs(dot(dir, frame.cam_fwd.xyz));
        if (scene_z > surface_z + 0.015 && scene_z < 550.0 &&
            scene_y >= max(0.0, start.y - 0.08) && depth_delta >= 0.0 && depth_delta <= thickness) {
            let edge = min(uv, vec2<f32>(1.0) - uv);
            let confidence = smoothstep(0.0, 0.035, min(edge.x, edge.y));
            let color = textureSampleLevel(opaque_color, lin_samp, uv, 0.0).rgb;
            return TraceHit(color, t, confidence);
        }
        prev_t = t;
    }
    return TraceHit(vec3<f32>(0.0), 0.0, 0.0);
}

fn sample_water_shadow(world_pos: vec3<f32>, view_z: f32) -> f32 {
    let lp_n = frame.csm_near_vp * vec4<f32>(world_pos + vec3<f32>(0.0, 0.05, 0.0), 1.0);
    let ndc_n = lp_n.xyz / lp_n.w;
    let uv_n = vec2<f32>(ndc_n.x * 0.5 + 0.5, 0.5 - ndc_n.y * 0.5);
    let in_n = uv_n.x > 0.01 && uv_n.x < 0.99 && uv_n.y > 0.01 && uv_n.y < 0.99 && ndc_n.z > 0.001 && ndc_n.z < 0.999;
    let s_n = select(1.0, textureSampleCompare(csm_near_tex, shadow_samp, clamp(uv_n, vec2<f32>(0.001), vec2<f32>(0.999)), clamp(ndc_n.z - 0.0012, 0.0, 1.0)), in_n);

    let lp_f = frame.csm_far_vp * vec4<f32>(world_pos + vec3<f32>(0.0, 0.08, 0.0), 1.0);
    let ndc_f = lp_f.xyz / lp_f.w;
    let uv_f = vec2<f32>(ndc_f.x * 0.5 + 0.5, 0.5 - ndc_f.y * 0.5);
    let in_f = uv_f.x > 0.01 && uv_f.x < 0.99 && uv_f.y > 0.01 && uv_f.y < 0.99 && ndc_f.z > 0.001 && ndc_f.z < 0.999;
    let s_f = select(1.0, textureSampleCompare(csm_far_tex, shadow_samp, clamp(uv_f, vec2<f32>(0.001), vec2<f32>(0.999)), clamp(ndc_f.z - 0.0018, 0.0, 1.0)), in_f);

    if (frame.screen_flags.z < 0.5) {
        return 1.0;
    }
    let split = frame.clip_center.z;
    return mix(s_n, s_f, smoothstep(split * 0.72, split * 1.05, view_z));
}

@fragment
fn water_fs(v: WaterVertex) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(opaque_gbuf));
    let screen_uv = clamp(v.clip.xy / dims, vec2<f32>(0.001), vec2<f32>(0.999));
    let pixel = vec2<i32>(v.clip.xy);
    let opaque_z = textureLoad(opaque_gbuf, pixel, 0).w;

    // Hardware Reversed-Z already handles primary visibility; soft-clip tiny shoreline overlap
    let view_vec = frame.eye_time.xyz - v.world;
    let dist = length(view_vec);
    let view = view_vec / max(dist, 1e-4);
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_int = frame.sun_dir_int.w;
    let sunset = clamp(1.0 - clamp(sun.y, 0.0, 1.0) * 1.55, 0.0, 1.0);
    let sun_col = mix(vec3<f32>(1.05, 0.99, 0.90), vec3<f32>(1.25, 0.62, 0.28), sunset) * sun_int * 1.65;

    let footprint = max(length(dpdx(v.world.xz)), length(dpdy(v.world.xz)));
    // Evaluate the FFT slopes at the fragment's undisplaced wave coordinates.
    // Highlights follow the same field across triangles and clipmap levels.
    let offset = abs(v.wave_xz - frame.clip_center.xy);
    let radius = max(offset.x, offset.y);
    let still_depth = max(0.0, -sample_bath(v.wave_xz));
    let damping = mix(0.28, 1.0, smoothstep(-0.18, 1.45, still_depth));
    let wavelengths = array<f32, 3>(4.0, 0.5, 0.0625);
    var slope = v.local_slope + capillary_micro_slope(v.world.xz, dist, footprint);
    for (var band = 0u; band < 3u; band += 1u) {
        let scale = wavelengths[band];
        let weight = wave_band_weight(band, radius) * (1.0 - smoothstep(scale, 4.0 * scale, footprint));
        if (weight > 0.0) {
            slope += sample_ocean_band(v.wave_xz, band).slopes.xy * damping * weight;
        }
    }
    var n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));

    // Double-sided check: underwater Snell's Window + Total Internal Reflection!
    let is_underwater = frame.cam_fwd.w > 0.5 && view.y < 0.0;
    if (is_underwater) {
        let nu = -n;
        let cos_i = clamp(dot(view, nu), 0.0, 1.0);
        let refr_air = refract(-view, nu, 1.333);
        let tir = length(refr_air) < 0.001;
        let f_uw = 0.02 + 0.98 * pow(1.0 - cos_i, 4.0);
        let uw_refl = vec3<f32>(0.015, 0.11, 0.15) * (0.6 + 0.4 * max(sun.y, 0.1));
        if (tir) {
            return vec4<f32>(uw_refl + vec3<f32>(0.03, 0.18, 0.20) * (1.0 - cos_i), 1.0);
        }
        let dir_air = normalize(refr_air);
        let sky_through = physical_sky_color(dir_air);
        let hit = trace_air_refraction(v.world, dir_air);
        let through = mix(sky_through, hit.color, hit.confidence) * vec3<f32>(0.78, 0.96, 1.02);
        let col_uw = mix(through, uw_refl, clamp(f_uw, 0.0, 1.0));
        return vec4<f32>(col_uw, 1.0);
    }

    // Above-water optics: clamp grazing normal upward so reflections never dip black
    if (dot(n, view) < 0.02) {
        n = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), 0.35));
    }
    let ndv = clamp(dot(n, view), 0.001, 1.0);
    let shadow = sample_water_shadow(v.world, v.view_z);

    // 1. True Screen-Space Refraction with Foreground-Occlusion Leak Rejection!
    let depth_diff = max(0.0, opaque_z - v.view_z);
    let refr_strength = clamp(depth_diff * 0.22, 0.0, 0.048) / (1.0 + dist * 0.045);
    let refr_uv_raw = clamp(screen_uv + vec2<f32>(n.x, -n.z) * refr_strength, vec2<f32>(0.002), vec2<f32>(0.998));
    let refr_z = textureLoad(opaque_gbuf, vec2<i32>(refr_uv_raw * dims), 0).w;
    // Reject refracted pixel if it hits an object IN FRONT of the water surface!
    let valid_refr = refr_z > v.view_z + 0.02;
    let refr_uv = select(screen_uv, refr_uv_raw, valid_refr);
    let eff_scene_z = select(opaque_z, refr_z, valid_refr);

    let bg_color = textureSampleLevel(opaque_color, lin_samp, refr_uv, 0.0).rgb;

    // 2. Exact Underwater Optical Path Length L + Per-Channel Beer-Lambert Absorption
    let refr_ray = refract(-view, n, 1.0 / 1.333);
    let geom_depth = max(0.0, v.world.y - v.bed_y);
    let analytic_path = clamp(geom_depth / max(-refr_ray.y, 0.16), 0.0, 65.0);
    let screen_path = max(0.0, eff_scene_z - v.view_z);
    let has_opaque_bed = eff_scene_z < 520.0;
    let optical_path = select(analytic_path, min(screen_path, analytic_path * 1.45 + 0.5), has_opaque_bed);

    // Tropical clear turquoise-to-deep-indigo Beer-Lambert extinction coefficients (R absorbs fast, B penetrates far!)
    let sigma_rgb = vec3<f32>(0.46, 0.145, 0.072);
    let transmission = exp(-sigma_rgb * optical_path);
    let shallow_scatter = vec3<f32>(0.028, 0.25, 0.27);
    let deep_scatter = vec3<f32>(0.007, 0.052, 0.105);
    let water_scatter = mix(shallow_scatter, deep_scatter, smoothstep(0.8, 14.0, optical_path))
                      * (0.45 + 0.55 * clamp(sun.y, 0.15, 1.0)) * (0.55 + 0.45 * shadow);
    let refracted_water = bg_color * transmission + water_scatter * (vec3<f32>(1.0) - transmission);

    // 3. Refined Screen-Space Reflection (SSR) + Physical Sky Reflection + GGX Solar Glitter
    let refl_dir = reflect(-view, n);
    let sky_refl = physical_sky_color(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.015), refl_dir.z));
    let ssr = trace_ssr(v.world, refl_dir, dist, v.rough);
    var reflection = mix(sky_refl, ssr.color, ssr.confidence * (1.0 - v.rough * 1.8));

    // GGX Solar Specular Glitter (sharp dancing sparkle on crisp wavelets)
    let h_vec = safe_normalize3(sun + view, vec3<f32>(0.0, 1.0, 0.0));
    let ndh = max(dot(n, h_vec), 0.0);
    let ndl = max(dot(n, sun), 0.0);
    let spec_rough = clamp(v.rough * 0.9 + 0.022, 0.022, 0.45);
    let a2 = spec_rough * spec_rough * spec_rough * spec_rough;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggx_d = a2 / (PI * denom * denom + 1e-5);
    let solar_glint = sun_col * ggx_d * ndl * shadow * 0.28;

    // Crisp micro-facet water-particle glitter (sparkling sunlit spray/wavelet micro-stars!)
    var water_sparkle = vec3<f32>(0.0);
    let sp_fade = (1.0 - smoothstep(4.0, 58.0, dist))
                * (1.0 - smoothstep(0.18, 0.62, footprint * 26.0));
    if (sp_fade > 0.01) {
        let sparkle_uv = v.world.xz * 26.0 + vec2<f32>(frame.eye_time.w * 1.4, -frame.eye_time.w * 0.9);
        let sparkle_slope = capillary_gradient(sparkle_uv) * 0.11;
        let micro_wn = normalize(n + vec3<f32>(sparkle_slope.x, 0.0, sparkle_slope.y));
        let h_a = value_noise(sparkle_uv + vec2<f32>(37.1, 91.7));
        let star = pow(max(dot(micro_wn, h_vec), 0.0), 220.0) * smoothstep(0.62, 0.98, h_a);
        water_sparkle = sun_col * star * shadow * sp_fade * 2.2;
    }

    // 4. Schlick Fresnel (water IOR 1.333 => F0 = 0.0204)
    let fresnel = clamp(0.0204 + 0.9796 * pow(1.0 - ndv, 5.0), 0.02, 0.96);

    // 5. Backlit Wave-Crest Subsurface Scattering (translucent jade-emerald crests!)
    let crest_h = clamp((v.world.y + 0.05) * 2.4, 0.0, 0.85);
    let backlit = pow(max(0.0, dot(-view, sun)), 3.2);
    let wrap_sun = max(0.0, dot(n, sun) * 0.6 + 0.4);
    let sss = vec3<f32>(0.035, 0.58, 0.46) * crest_h * (backlit * 0.95 + 0.16 * wrap_sun) * sun_col * (0.4 + 0.6 * shadow);

    var water_col = mix(refracted_water, reflection, fresnel) + sss + solar_glint + water_sparkle;

    // 6. 4-Scale Granular Micro-Bubble Sea Foam + Surging Bore Fizz + 3D Bubble Specular Glints!
    // Early-out skips 9 Voronoi loops per pixel across open foam-free ocean for a huge GPU speedup!
    if (frame.ocean_flags.z > 0.5) {
        let t = frame.eye_time.w;
        let swash_depth = max(0.0, geom_depth);
        let near_shore = swash_depth < 0.55;
        if (v.foam_cov > 0.05 || near_shore) {
            let sw = eval_swash(v.world.xz, t);
            let breakup = fbm2(v.world.xz * 0.62 + vec2<f32>(t * 0.12, -t * 0.06));
            let bore_lip_mask = (1.0 - smoothstep(0.008, 0.11, swash_depth)) * smoothstep(0.001, 0.022, swash_depth)
                              * (0.62 + 0.55 * sw.y);
            let surf_ripple = smoothstep(0.38, 0.88, 0.5 + 0.5 * sin(swash_depth * 26.0 - t * 3.0 + breakup * 6.5));
            let flow = sample_ocean_band(v.world.xz, 1u).slopes.zw;
            let f_layers = evaluate_foam_layers(v.world.xz, flow, t);
            let lace = f_layers.x;
            let recede_arc = (1.0 - smoothstep(0.06, 0.36, swash_depth)) * smoothstep(0.025, 0.11, swash_depth)
                           * surf_ripple * (0.45 + 0.55 * lace) * 0.72;
            let foam_raw = clamp(max(v.foam_cov * 0.62, bore_lip_mask * 1.12) + recede_arc * 0.55, 0.0, 0.98);
            let thin_edge = smoothstep(0.003, 0.028, max(optical_path, geom_depth));

            if (foam_raw * thin_edge > 0.04) {
                let warp = vec2<f32>(breakup - 0.5, fbm2(v.world.xz * 1.35 - vec2<f32>(t * 0.15, t * 0.09)) - 0.5) * 0.42;
                let p_bub = v.world.xz + warp + vec2<f32>(sw.y * 0.25, 0.0);

                // Layer A: Subtle submerged milky-turquoise aerated plume only right under crashing bore
                let sub_veil = smoothstep(0.24, 0.78, foam_raw * (0.58 + 0.52 * breakup)) * thin_edge;
                let aqua_veil = vec3<f32>(0.20, 0.60, 0.62) * (0.55 + 0.45 * clamp(sun.y, 0.15, 1.0)) * (0.6 + 0.4 * shadow);
                water_col = mix(water_col, mix(water_col, aqua_veil, 0.48), sub_veil * 0.42);

                // Layer B: Open lacy webbing with clear dark-water pores inside!
                let web_density = smoothstep(0.34, 0.80, foam_raw * (0.52 + 0.62 * lace) - (1.0 - lace) * 0.42) * thin_edge;

                // Layer C & D: TRUE GRANULAR INDIVIDUAL 3D MICRO-BUBBLES (2.5cm + 1.1cm) & 4mm Effervescent Fizz!
                let bub_fade_m = 1.0 - smoothstep(8.0, 34.0, dist);
                let bub_fade_s = 1.0 - smoothstep(3.5, 16.0, dist);
                let bub_fade_f = 1.0 - smoothstep(1.8, 10.0, dist);

                var bm = vec4<f32>(0.0);
                if (bub_fade_m > 0.01) {
                    bm = micro_bubble_layer(p_bub * 32.0 + vec2<f32>(t * 0.22, -t * 0.14));
                }
                var bs = vec4<f32>(0.0);
                if (bub_fade_s > 0.01) {
                    bs = micro_bubble_layer(p_bub * 78.0 + vec2<f32>(-t * 0.35, t * 0.25));
                }
                var fizz = 0.0;
                if (bub_fade_f > 0.01) {
                    let fg = hash21(floor(p_bub * 175.0 + vec2<f32>(t * 1.2, -t * 0.8)));
                    fizz = smoothstep(0.56, 0.94, fg) * bub_fade_f;
                }

                let bub_zone = clamp(foam_raw * 1.05 + bore_lip_mask * 0.72, 0.0, 1.0) * thin_edge;
                let round_m = bm.x * smoothstep(0.28, 0.76, bub_zone * (0.48 + 0.72 * lace)) * bub_fade_m;
                let round_s = bs.x * smoothstep(0.22, 0.68, bub_zone * (0.58 + 0.52 * lace)) * bub_fade_s;
                let fizz_dots = fizz * smoothstep(0.26, 0.68, bub_zone + bore_lip_mask * 0.55) * 0.80;

                let foam_mask = clamp(web_density * 0.68 + round_m * 0.56 + round_s * 0.54 + fizz_dots * 0.44, 0.0, 0.96);

                // Per-bubble 3D hemispherical dome normals -> crisp sunlit pinpoint highlights + cool undersides!
                let dome_xy = (bm.yz * 0.95 * bub_fade_m + bs.yz * 1.05 * bub_fade_s);
                let foam_n = safe_normalize3(n + vec3<f32>(dome_xy.x * 1.45, 0.0, dome_xy.y * 1.45), vec3<f32>(0.0, 1.0, 0.0));
                let f_ndl = max(dot(foam_n, sun), 0.0);
                let bub_spec = pow(max(dot(foam_n, h_vec), 0.0001), 88.0) * (0.65 + 1.45 * (bm.w * bub_fade_m + bs.w * bub_fade_s + fizz)) * shadow;
                let foam_shad = vec3<f32>(0.36, 0.56, 0.62);
                let foam_hi = vec3<f32>(0.98, 1.00, 0.99) * mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.76, 0.50), sunset);
                let grain_mod = mix(0.86, 1.08, clamp(round_m * 0.5 + round_s * 0.5 + fizz * 0.4, 0.0, 1.0));
                let foam_lit = mix(foam_shad, foam_hi, 0.30 + 0.70 * f_ndl * shadow) * grain_mod + sun_col * bub_spec * 0.45;
                water_col = mix(water_col, foam_lit, foam_mask * 0.92);
            }
        }
    }

    // Soft shoreline alpha feather (smoothly merges crystal-clear thin swash sheet over dark mirror-wet sand!)
    let edge_alpha = smoothstep(0.0, 0.035, max(optical_path, geom_depth));
    water_col = mix(bg_color, water_col, edge_alpha);

    // Match aerial perspective fog at far horizon (512m) for seamless sea-to-sky blend
    let fog_t = 1.0 - exp(-max(dist - 35.0, 0.0) * 0.0044);
    let fog_col = physical_sky_color(safe_normalize3(vec3<f32>(-view.x, 0.04, -view.z), vec3<f32>(0.0, 0.04, 1.0)));
    water_col = mix(water_col, fog_col, clamp(fog_t, 0.0, 0.82));

    let safe_col = select(vec3<f32>(0.0), clamp(water_col, vec3<f32>(0.0), vec3<f32>(24.0)), all(water_col == water_col));
    return vec4<f32>(safe_col, 1.0);
}
