// StellarFishery Desktop High-Precision Ocean Physics Compute Suite
// Pure WGSL (runs identically on Vulkan and OpenGL 4.6 Core Profile):
//   1. fft_rows / fft_cols : 3-Cascade 64x64 Directional JONSWAP Separable IFFT
//   2. wave_step           : 128x128 Scrolling 2D Damped Wave PDE Contact Solver
//   3. foam_step           : 128x128 Jacobian Whitecap + 2D Shore Surf + Persistent Wet-Sand Swash

const FFT_SIZE: u32 = 64u;
const FFT_CELLS: u32 = 4096u; // 64 * 64
const FFT_SHIFT: u32 = 26u;   // 32 - log2(64) = 26
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;

struct Modes {
    values: array<vec2<f32>, 7>,
};

struct OceanField {
    disp: vec4<f32>,    // xyz = 3D Gerstner displacement (m), w = spare
    slopes: vec4<f32>,  // xy = surface gradient (dh/dx, dh/dz), zw = horizontal orbital velocity (m/s)
};

struct FftClock {
    time_swell: vec4<f32>, // x = sim time (s), y = swell amp (m), z = choppiness (0.8..1.6), w = wind_factor
};

// --- Pass 0a: 3-Cascade 64x64 Separable IFFT ---
@group(0) @binding(0) var<storage, read> fft_seed: array<vec2<f32>>;
@group(0) @binding(1) var<uniform> fft_clock: FftClock;
@group(0) @binding(2) var<storage, read_write> fft_tmp: array<Modes>;
@group(0) @binding(3) var<storage, read> fft_src: array<Modes>;
@group(0) @binding(4) var<storage, read_write> fft_field: array<OceanField>;

var<workgroup> scratch: array<Modes, 64>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cis(t: f32) -> vec2<f32> {
    return vec2<f32>(cos(t), sin(t));
}

fn ifft64(i: u32, m: Modes) -> Modes {
    scratch[reverseBits(i) >> FFT_SHIFT] = m;
    workgroupBarrier();
    for (var stride: u32 = 1u; stride < FFT_SIZE; stride = stride * 2u) {
        let lo = (i / (2u * stride)) * 2u * stride + (i % stride);
        let a = scratch[lo];
        let b = scratch[lo + stride];
        let tw = cis(PI * f32(i % stride) / f32(stride)) * select(-1.0, 1.0, (i & stride) == 0u);
        workgroupBarrier();
        for (var j: u32 = 0u; j < 7u; j = j + 1u) {
            scratch[i].values[j] = a.values[j] + cmul(tw, b.values[j]);
        }
        workgroupBarrier();
    }
    return scratch[i];
}

@compute @workgroup_size(64)
fn fft_rows(@builtin(local_invocation_index) x: u32, @builtin(workgroup_id) g: vec3<u32>) {
    let z = g.x;
    let band = g.y;
    let base = band * FFT_CELLS;
    let lengths = array<f32, 3>(256.0, 32.0, 4.0);
    let length_m = lengths[band];

    let ij = vec2<i32>(i32(x), i32(z));
    let half = i32(FFT_SIZE / 2u);
    let k = vec2<f32>(select(ij, ij - i32(FFT_SIZE), ij >= vec2<i32>(half))) * TAU / length_m;
    let km = max(length(k), 1e-10);
    let omega = sqrt(GRAVITY * km);
    let rot = cis(-omega * fft_clock.time_swell.x);

    let a = cmul(fft_seed[base + FFT_SIZE * z + x], rot);
    let mz = (FFT_SIZE - z) % FFT_SIZE;
    let mx = (FFT_SIZE - x) % FFT_SIZE;
    let b = cmul(fft_seed[base + FFT_SIZE * mz + mx], rot);

    let h = a + b * vec2<f32>(1.0, -1.0);
    let ih = vec2<f32>(-h.y, h.x);
    let diff = a - b * vec2<f32>(1.0, -1.0);
    let chop = max(0.3, fft_clock.time_swell.z);

    var m: Modes;
    m.values = array<vec2<f32>, 7>(
        h,
        ih * (k.x / km) * chop,
        ih * (k.y / km) * chop,
        ih * k.x,
        ih * k.y,
        diff * (k.x / km) * omega,
        diff * (k.y / km) * omega,
    );
    fft_tmp[base + FFT_SIZE * z + x] = ifft64(x, m);
}

@compute @workgroup_size(64)
fn fft_cols(@builtin(local_invocation_index) z: u32, @builtin(workgroup_id) g: vec3<u32>) {
    let i = g.y * FFT_CELLS + z * FFT_SIZE + g.x;
    let m = ifft64(z, fft_src[i]);
    fft_field[i] = OceanField(
        vec4<f32>(m.values[1].x, m.values[0].x, m.values[2].x, 0.0),
        vec4<f32>(m.values[3].x, m.values[4].x, m.values[5].x, m.values[6].x),
    );
}

// --- Shared Bathymetry & Ocean Band Lookup for Wave/Foam Solvers ---
struct SimParams {
    origin_size_count: vec4<i32>,   // xy = grid origin cell, z = N (128), w = contact count
    dx_dt_c2_mass: vec4<f32>,       // x = dx (0.125), y = dt, z = courant^2, w = mass
    bath_origin_inv: vec4<f32>,     // xy = world min (x0, z0), zw = 1/span_x, 1/span_z
    bath_dims_pad: vec4<f32>,       // x = tex_w, y = tex_h, z = time, w = swell_amp
    water: vec4<f32>,              // x = mean water level
};

struct ContactEvent {
    footprint: vec4<f32>,           // x, z, radius, recip_weight_sum
    payload: vec4<f32>,             // impulse xyz or body base/top, w: 0 impulse, -1 footprint, -2 intertidal
};

// Wave state buffer: per cell vec4(h_cur, h_prev, flow_x, flow_z)
// Ping-ponged between sim_in and sim_out.
@group(0) @binding(5) var<uniform> sp: SimParams;
@group(0) @binding(6) var<storage, read> wave_in: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> wave_out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> contacts: array<ContactEvent>;

fn ring_idx(cell: vec2<i32>) -> u32 {
    let n = sp.origin_size_count.z;
    let mask = n - 1;
    let clamped = clamp(cell, vec2<i32>(0), vec2<i32>(mask));
    let phys = (clamped + sp.origin_size_count.xy) & vec2<i32>(mask);
    return u32(phys.y * n + phys.x);
}

@compute @workgroup_size(16, 16)
fn wave_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = sp.origin_size_count.z;
    let cell = vec2<i32>(i32(id.x), i32(id.y));
    if (cell.x >= n || cell.y >= n) {
        return;
    }

    let idx = ring_idx(cell);
    let cur = wave_in[idx];
    let h = cur.x;
    let h_prev = cur.y;

    let lap = wave_in[ring_idx(cell + vec2<i32>(1, 0))].x
            + wave_in[ring_idx(cell - vec2<i32>(1, 0))].x
            + wave_in[ring_idx(cell + vec2<i32>(0, 1))].x
            + wave_in[ring_idx(cell - vec2<i32>(0, 1))].x
            - 4.0 * h;

    let edge = min(cell, vec2<i32>(n - 1) - cell);
    let sponge = 1.0 - smoothstep(0.0, 14.0, f32(min(edge.x, edge.y)));
    let dt = sp.dx_dt_c2_mass.y;
    let retention = exp(-(0.72 + 48.0 * sponge * sponge) * dt);

    var kick = vec3<f32>(0.0);
    let world = vec2<f32>(cell + sp.origin_size_count.xy) * sp.dx_dt_c2_mass.x;
    let count = sp.origin_size_count.w;
    let mass = max(sp.dx_dt_c2_mass.w, 1e-4);

    for (var i: i32 = 0; i < count; i = i + 1) {
        let ev = contacts[i];
        // Non-impulse contacts are processed by foam_step.
        if (ev.payload.w < -0.5) {
            continue;
        }
        let d = (world - ev.footprint.xy) / max(ev.footprint.z, 0.05);
        let w = max(0.0, 1.0 - dot(d, d));
        kick += ev.payload.xyz * (w * w * ev.footprint.w / mass);
    }

    let next_h = clamp(h + retention * (h - h_prev) + sp.dx_dt_c2_mass.z * lap + dt * kick.y, -1.2, 1.2);
    let next_flow = clamp(cur.zw * retention + kick.xz, vec2<f32>(-4.0), vec2<f32>(4.0));
    wave_out[idx] = vec4<f32>(next_h, h, next_flow.x, next_flow.y);
}

// --- Pass 0c: Persistent Advected Foam + Dynamic Swash Wet-Sand Envelope ---
// foam_state per cell: vec4(foam_coverage, wet_envelope, shore_surf_energy, 0.0)
@group(0) @binding(9) var<storage, read> foam_in: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> foam_out: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> ocean_field: array<OceanField>;
@group(0) @binding(12) var<storage, read> bath_field: array<f32>;

fn sample_bath(world_xz: vec2<f32>) -> f32 {
    let uv = clamp((world_xz - sp.bath_origin_inv.xy) * sp.bath_origin_inv.zw, vec2<f32>(0.0), vec2<f32>(0.9999));
    let w = i32(sp.bath_dims_pad.x);
    let h = i32(sp.bath_dims_pad.y);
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
    if (band == 0u && sp.bath_dims_pad.w > 0.001) {
        let dir = vec2<f32>(0.8, 0.6);
        let k = 0.019635;
        let omega = sqrt(GRAVITY * k);
        let phase = k * dot(dir, xz) - omega * sp.bath_dims_pad.z;
        let amp = sp.bath_dims_pad.w;
        let hd = -amp * dir * sin(phase);
        res.disp += vec4<f32>(hd.x, amp * cos(phase), hd.y, 0.0);
        res.slopes += vec4<f32>(-amp * k * dir * sin(phase), amp * omega * dir * cos(phase));
    }
    return res;
}

fn horizontal_disp(cell: vec2<i32>) -> vec2<f32> {
    let dx = sp.dx_dt_c2_mass.x;
    let dt = sp.dx_dt_c2_mass.y;
    let xz = vec2<f32>(cell + sp.origin_size_count.xy) * dx;
    var d = dt * wave_in[ring_idx(cell)].zw;
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        d += sample_ocean_band(xz, b).disp.xz;
    }
    return d;
}

fn old_foam(cell: vec2<i32>) -> vec4<f32> {
    let n = sp.origin_size_count.z;
    if (cell.x < 0 || cell.y < 0 || cell.x >= n || cell.y >= n) {
        return vec4<f32>(0.0);
    }
    return foam_in[ring_idx(cell)];
}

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
    let tide = sp.water.x;
    let lift = tide + 0.02 + p1.x * 0.21 + p2.x * 0.17;
    let rush = clamp(p1.y * 0.80 + p2.y * 0.65, 0.0, 1.0);
    let p1_prev = swash_pulse(t * 0.165 - 0.24 + bay_bend).x;
    let p2_prev = swash_pulse(t * 0.102 - 0.18 - bay_bend * 0.65 + 0.37).x;
    let wet_env = max(lift + 0.05, tide + 0.22 + max(p1.x, p1_prev * 0.90) * 0.14 + max(p2.x, p2_prev * 0.94) * 0.14);
    return vec3<f32>(lift, rush, wet_env);
}

@compute @workgroup_size(16, 16)
fn foam_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = sp.origin_size_count.z;
    let cell = vec2<i32>(i32(id.x), i32(id.y));
    if (cell.x >= n || cell.y >= n) {
        return;
    }
    let dx = sp.dx_dt_c2_mass.x;
    let dt = sp.dx_dt_c2_mass.y;
    let xz = vec2<f32>(cell + sp.origin_size_count.xy) * dx;
    let t = sp.bath_dims_pad.z;

    // 1. Horizontal Jacobian determinant for whitecap wave folding
    let ddx = (horizontal_disp(cell + vec2<i32>(1, 0)) - horizontal_disp(cell - vec2<i32>(1, 0))) / (2.0 * dx);
    let ddz = (horizontal_disp(cell + vec2<i32>(0, 1)) - horizontal_disp(cell - vec2<i32>(0, 1))) / (2.0 * dx);
    let jac = (1.0 + ddx.x) * (1.0 + ddz.y) - ddx.y * ddz.x;

    // 2. Total wave elevation (FFT + 2D PDE + asymmetric surging swash bore!)
    let wcur = wave_in[ring_idx(cell)];
    var vel = wcur.zw;
    var wave_h = wcur.x;
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        let band = sample_ocean_band(xz, b);
        vel += band.slopes.zw;
        wave_h += band.disp.y;
    }
    let bed_h = sample_bath(xz);
    let still_depth = max(0.0, sp.water.x - bed_h);
    let swash_zone = 1.0 - smoothstep(0.15, 2.4, still_depth);
    let sw = eval_swash(xz, t);
    let total_h = wave_h * mix(0.22, 1.0, smoothstep(-0.18, 1.4, still_depth)) + mix(sp.water.x, sw.x, swash_zone);

    // 3. Semi-Lagrangian backtrace of persistent foam (drifts onshore on rush, backwash on retreat!)
    let swash_flow = vec2<f32>(-1.8 * sw.y + 0.45 * (1.0 - sw.y), 0.0) * swash_zone;
    let back = vec2<f32>(cell) - dt * (vel + swash_flow) / dx;
    let b0 = vec2<i32>(floor(back));
    let f = fract(back);
    let drift_foam = mix(
        mix(old_foam(b0).x, old_foam(b0 + vec2<i32>(1, 0)).x, f.x),
        mix(old_foam(b0 + vec2<i32>(0, 1)).x, old_foam(b0 + vec2<i32>(1, 1)).x, f.x),
        f.y,
    );

    // 4. Real 2D seabed depth for surging bore foam & lingering receding bubble ribbons
    let depth = total_h - bed_h;
    let bore_band = (1.0 - smoothstep(0.02, 0.24, max(depth, 0.0))) * smoothstep(0.004, 0.045, depth);
    let breaker_band = (1.0 - smoothstep(0.16, 0.58, max(depth, 0.0))) * smoothstep(0.08, 0.24, depth);
    let contact_splash = smoothstep(0.035, 0.22, abs(wcur.x) + length(wcur.zw) * 0.18);

    let whitecap = (1.0 - smoothstep(0.18, 0.72, jac)) * 7.5;
    let shore_inj = bore_band * (5.5 + 14.0 * sw.y) + breaker_band * (2.5 + 6.5 * sw.y) + contact_splash * 8.0;
    var next_foam = select(
        0.0,
        clamp(drift_foam * exp(-0.92 * dt) + (whitecap + shore_inj) * dt, 0.0, 0.96),
        depth > 0.005,
    );

    // 5. Persistent wet-sand swash envelope (stays visibly dark & glossy long after each wave pulls back!)
    let prev_state = foam_in[ring_idx(cell)];
    let prev_wet = prev_state.y;
    let instant_wet = smoothstep(-0.08, 0.02, depth);
    let next_wet = max(instant_wet, prev_wet * exp(-0.055 * dt));

    // 6. Persistent beach sand footprint craters (erased naturally when ocean waves wash over!)
    var next_fp = prev_state.z * select(exp(-0.008 * dt), exp(-2.4 * dt), depth > 0.025);
    let count = sp.origin_size_count.w;
    for (var i: i32 = 0; i < count; i = i + 1) {
        let ev = contacts[i];
        if (ev.payload.w < -0.5) {
            let d = length(xz - ev.footprint.xy) / max(ev.footprint.z, 0.08);
            if (ev.payload.w < -1.5) {
                // A thin foam collar along the exposed rim, only where the
                // advancing swash intersects part of the animal or shell bed.
                if (d < 1.6 && depth > 0.005 && total_h > ev.payload.x && total_h < ev.payload.y) {
                    let rim = 1.0 - smoothstep(0.0, 0.65, abs(d - 0.90));
                    next_foam = min(0.96, next_foam + rim * sw.y * dt * 24.0);
                }
            } else if (d < 1.2) {
                let stamp = 1.0 - smoothstep(0.15, 1.15, d);
                next_fp = min(1.0, max(next_fp, stamp));
            }
        }
    }

    foam_out[ring_idx(cell)] = vec4<f32>(next_foam, next_wet, next_fp, depth);
}
