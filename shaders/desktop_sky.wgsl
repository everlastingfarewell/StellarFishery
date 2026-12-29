// Shared by sky, aerial perspective, underwater refraction and water reflections.
// Integer lattice values keep adjacent cloud cells identical on both shader paths.
fn cloud_hash(cell: vec2<i32>) -> f32 {
    let p = bitcast<vec2<u32>>(cell);
    var h = p.x * 1597334677u + p.y * 3812015801u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    return f32(h ^ (h >> 13u)) * 2.3283064e-10;
}

fn cloud_noise(uv: vec2<f32>) -> f32 {
    var p = uv;
    var sum = 0.0;
    var weight = 0.5;
    for (var i = 0; i < 4; i++) {
        let cell = vec2<i32>(floor(p));
        let f = fract(p);
        let t = f * f * (3.0 - 2.0 * f);
        let low = mix(cloud_hash(cell), cloud_hash(cell + vec2<i32>(1, 0)), t.x);
        let high = mix(cloud_hash(cell + vec2<i32>(0, 1)), cloud_hash(cell + vec2<i32>(1, 1)), t.x);
        sum += weight * mix(low, high, t.y);
        weight *= 0.5;
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p + vec2<f32>(13.7, 7.3);
    }
    return sum;
}

fn physical_sky_color(rd: vec3<f32>) -> vec3<f32> {
    let light = normalize(frame.sun_dir_int.xyz);
    let day = frame.ui_fx.y;
    let moon = frame.ui_fx.z;
    let tint = frame.celestial.rgb;
    let up = clamp(rd.y, 0.0, 1.0);
    let twilight = 1.0 - smoothstep(0.0, 0.56, light.y);
    // Twilight stays on the solar side when the shadow caster changes.
    let solar = light * (1.0 - 2.0 * moon);
    let facing = max(dot(rd, solar), 0.0);
    let warm = mix(vec3<f32>(0.92, 0.19, 0.07), vec3<f32>(1.0, 0.38, 0.14), solar.x * 0.5 + 0.5);
    let zenith = mix(vec3<f32>(0.002, 0.006, 0.024),
        mix(vec3<f32>(0.06, 0.24, 0.68), vec3<f32>(0.048, 0.07, 0.21), twilight), day);
    let horizon = mix(vec3<f32>(0.027, 0.054, 0.105),
        mix(vec3<f32>(0.42, 0.68, 0.86), mix(vec3<f32>(0.27, 0.19, 0.30), warm, 0.30 + 0.70 * facing), twilight), day);
    var col = mix(horizon, zenith, sqrt(up));

    let sdot = clamp(dot(rd, light), 0.0, 1.0);
    let visibility = smoothstep(0.0, 0.055, light.y);
    let halo = pow(sdot, 9.0) * 0.34 + pow(sdot, 96.0) * 0.90;
    let disc = smoothstep(0.9991, 0.9997, sdot);
    col += tint * visibility * (mix(1.0, 0.14, moon) * halo + mix(5.2, 1.95, moon) * disc);

    if (rd.y > 0.025) {
        let cu = rd.xz / (rd.y + 0.14) * 1.05 + vec2<f32>(frame.eye_time.w * 0.012, frame.eye_time.w * 0.004);
        let n1 = cloud_noise(cu * 1.6);
        let n2 = cloud_noise(cu * 3.2 + vec2<f32>(4.2, 1.9));
        let density = smoothstep(0.48, 0.78, n1 * 0.68 + n2 * 0.32) * smoothstep(0.025, 0.18, rd.y);
        let shade = mix(vec3<f32>(0.009, 0.018, 0.042),
            mix(vec3<f32>(0.42, 0.54, 0.68), vec3<f32>(0.32, 0.18, 0.24), twilight), day);
        let cloud_light = tint * frame.sun_dir_int.w * (0.48 + 0.42 * pow(sdot, 6.0));
        col = mix(col, shade + cloud_light * (0.45 + 0.55 * n2), density * 0.78);
    }
    if (rd.y < 0.0) {
        let haze = mix(vec3<f32>(0.04, 0.14, 0.22), vec3<f32>(0.18, 0.12, 0.14), twilight);
        col = mix(horizon * 0.75, haze * mix(0.08, 1.0, day), smoothstep(0.0, 0.35, -rd.y));
    }
    return col;
}
