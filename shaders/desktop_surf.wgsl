// Shared by the beach material, water mesh and foam simulation.
// Wind is a multiple of 4.2 m/s. It never enters the tide or phase clocks.
fn surf_energy(wind: f32) -> f32 {
    return pow(wind, 0.58);
}

// Fast run-up, slow backwash. Each half has zero integral, even with unequal durations.
fn swash_pulse(ph: f32) -> vec2<f32> {
    let f = fract(ph);
    if (f < 0.28) {
        let u = f / 0.28;
        return vec2<f32>(2.0 * smoothstep(0.0, 1.0, u) - 1.0, 4.0 * u * (1.0 - u));
    }
    return vec2<f32>(1.0 - 2.0 * smoothstep(0.28, 1.0, f), 0.0);
}

// One elevation across each shallow cross-section prevents isolated wet patches.
fn eval_swash(z: f32, t: f32, wind: f32) -> vec2<f32> {
    let bend = z * 0.022 + 0.16 * sin(z * 0.14 + 0.5) + 0.08 * cos(z * 0.31 - 0.4);
    let a = swash_pulse(t * 0.165 + bend);
    let b = swash_pulse(t * 0.102 - bend * 0.65 + 0.37);
    return vec2<f32>(surf_energy(wind) * (0.078 * a.x + 0.043 * b.x),
                     min(1.0, wind) * min(1.0, 0.80 * a.y + 0.65 * b.y));
}

// Height and analytic gradient of a shore-bound wave train. The compact cosine
// envelope has zero value and slope at the edges and balanced crests and troughs.
fn offshore_wave(p: vec2<f32>, t: f32, wind: f32) -> vec3<f32> {
    if (wind <= 2.0) { return vec3<f32>(0.0); }
    var wave = vec3<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let tick = t / 36.0 + f32(i) * 0.25;
        let age = fract(tick);
        let offset = f32(i) * 30.0;
        let strip = floor((p.y + offset) / 120.0 + 0.5);
        let seed = floor(tick) * 7.71 + f32(i) * 43.51 + strip * 13.29;
        let r = fract(sin(vec3<f32>(seed + 3.1, seed + 8.7, seed + 1.9)) * 4375.17);
        let z = p.y + offset - 120.0 * strip - 24.0 * (r.y - 0.5);
        let tilt = 0.32 * (r.z - 0.5);
        let x = p.x - (210.0 + 10.0 * r.x - age * 302.0) + z * tilt;
        if (abs(x) >= 22.0 || abs(z) >= 46.0) { continue; }
        let amp = smoothstep(2.0, 2.45, wind) * (0.7 + 0.3 * r.z)
                * smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(0.91, 1.0, age));
        let q = 1.0 - z*z / 2116.0;
        let k = 3.14159265 / 22.0;
        let ph = k * x;
        let win = 0.5 + 0.5 * cos(ph);
        let h = win * cos(2.0 * ph);
        let dx = -k * (0.5 * sin(ph) * cos(2.0 * ph) + 2.0 * win * sin(2.0 * ph));
        wave += amp * vec3<f32>(h*q*q, dx*q*q, dx*tilt*q*q - h*q*z/529.0);
    }
    return wave;
}

const BREAK_X = -6.0;
fn shore_height(z: f32, t: f32, tide: f32, wind: f32, shallow_limit: f32) -> f32 {
    let packet = offshore_wave(vec2<f32>(BREAK_X, z), t, wind);
    return tide + eval_swash(z, t, wind).x + packet.x * 0.33 * shallow_limit;
}

struct SurfaceSample {
    height: f32,
    rush: f32,
    slope: vec2<f32>,
    spectral_weight: f32,
    contact_weight: f32,
    offshore: f32,
}

fn surface_sample(xz: vec2<f32>, bed: f32, t: f32, tide: f32, wind: f32,
                  shallow_limit: f32, fft: f32, contact: f32) -> SurfaceSample {
    let depth = tide - bed;
    let offshore = smoothstep(0.95, 2.75, depth);
    let sw = eval_swash(xz.y, t, wind);
    // The same crest slows and spreads into a single sheet as it breaks.
    let travel_x = mix(BREAK_X, xz.x, offshore);
    let packet = offshore_wave(vec2<f32>(travel_x, xz.y), t, wind);
    let break_amp = 0.33 * shallow_limit;
    let runup = sw.x + packet.x * break_amp;
    let packet_amp = 1.35 + 0.40 * wind;
    let limit = min(shallow_limit + 3.7 * smoothstep(72.0, 130.0, xz.x), max(0.86, 0.92 * depth));
    let wave = tanh((fft + packet_amp * packet.x) / limit);
    let displacement = mix(runup, limit * wave, offshore);
    // Contacts interfere with the FFT inside the wet region. They cannot lift
    // dry sand into a separate puddle or punch through the bottom of the sheet.
    let wet_depth = max(0.0, depth + displacement);
    let wet = smoothstep(0.0, 0.18, wet_depth);
    let impulse = max(-0.65 * wet_depth, contact * wet);
    let height = tide + clamp(displacement + impulse, -limit, limit);
    let spectral = offshore * (1.0 - wave * wave);
    let slope = packet.yz * vec2<f32>(offshore, 1.0)
              * (spectral * packet_amp + (1.0 - offshore) * break_amp);
    let rush = max(sw.y, smoothstep(0.0, 0.14, packet.y));
    return SurfaceSample(height, rush, slope, spectral, wet, offshore);
}
