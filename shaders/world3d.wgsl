// StellarFishery Unified 3D PBR + Shadow Map + Spectral Ocean + Underwater Caustics Shader

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    eye_time: vec4<f32>,          // xyz = eye, w = time
    sun_dir_int: vec4<f32>,       // xyz = normalized sun dir, w = sun intensity
    lamp_pos_int: vec4<f32>,      // xyz = point light pos, w = point light intensity
    lamp_col_amb: vec4<f32>,      // xyz = point light color, w = ambient
    cam_right: vec4<f32>,         // xyz = camera right, w = aspect
    cam_up: vec4<f32>,            // xyz = camera up, w = shadows_enabled (0 or 1)
    cam_fwd: vec4<f32>,           // xyz = camera forward, w = underwater (0 or 1)
    ripples0: vec4<f32>,          // xy = pos, z = age, w = strength
    ripples1: vec4<f32>,
    ripples2: vec4<f32>,
    ripples3: vec4<f32>,
};

struct ObjectUniforms {
    model: mat4x4<f32>,
    color_emissive: vec4<f32>,    // rgb = base color, w = emissive
    pbr_tex: vec4<f32>,           // x = metallic, y = roughness, z = tex_id, w = tex_scale
    flags: vec4<f32>,             // x = selected_rim, y = is_terrain, z = unused, w = unused
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(0) var<uniform> obj: ObjectUniforms;

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

// ---------------------------------------------------------------------------
// 1. Shadow Map Depth-Only Pass
// ---------------------------------------------------------------------------
@vertex
fn shadow_vs(in: MeshIn) -> @builtin(position) vec4<f32> {
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    return frame.light_vp * wp;
}

// ---------------------------------------------------------------------------
// 2. Sky Dome & Underwater Backdrop Pass
// ---------------------------------------------------------------------------
struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> SkyOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SkyOut;
    out.pos = vec4<f32>(p[vid], 0.9999, 1.0);
    out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_color_for_dir(rd: vec3<f32>) -> vec3<f32> {
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_elev = clamp(sun.y, 0.0, 1.0);
    let up = clamp(rd.y, 0.0, 1.0);

    // Warm sunset tint when sun is low, bright tropical cyan-blue at noon
    let sunset = clamp(1.0 - sun_elev * 1.65, 0.0, 1.0);
    let zenith = mix(vec3<f32>(0.24, 0.52, 0.82), vec3<f32>(0.20, 0.28, 0.50), sunset);
    let horizon = mix(vec3<f32>(0.70, 0.85, 0.92), vec3<f32>(0.96, 0.62, 0.38), sunset);
    var col = mix(horizon, zenith, pow(up, 0.55));

    // Sun halo & crisp solar disk
    let sdot = max(dot(rd, sun), 0.0);
    col += mix(vec3<f32>(1.0, 0.92, 0.78), vec3<f32>(1.0, 0.55, 0.25), sunset) * pow(sdot, 12.0) * 0.38;
    col += vec3<f32>(1.0, 0.98, 0.90) * smoothstep(0.9972, 0.9994, sdot) * 1.6;

    // Soft layered clouds above horizon
    if (rd.y > 0.04) {
        let cu = rd.xz / (rd.y + 0.16) * 1.15 + vec2<f32>(frame.eye_time.w * 0.015, 0.0);
        let n = value_noise(cu * 2.1) * 0.6 + value_noise(cu * 4.5 + 3.1) * 0.4;
        let cloud = smoothstep(0.56, 0.80, n) * smoothstep(0.04, 0.22, rd.y);
        let cloud_col = mix(vec3<f32>(0.96, 0.97, 0.98), vec3<f32>(1.0, 0.80, 0.62), sunset);
        col = mix(col, cloud_col, cloud * 0.72);
    }
    return col;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let aspect = frame.cam_right.w;
    let rr = (in.uv.x - 0.5) * 0.82 * aspect;
    let rd_down = (in.uv.y - 0.26) * 0.82;
    let dir = normalize(frame.cam_fwd.xyz + frame.cam_right.xyz * rr - frame.cam_up.xyz * rd_down);

    if (frame.cam_fwd.w > 0.5) {
        let depth_t = clamp(-frame.eye_time.y / 32.0, 0.0, 1.0);
        let deep = vec3<f32>(0.03, 0.16, 0.22) * (1.0 - depth_t * 0.65);
        let shallow = vec3<f32>(0.10, 0.42, 0.48) * (1.0 - depth_t * 0.5);
        let col = mix(deep, shallow, clamp(dir.y * 0.6 + 0.5, 0.0, 1.0));
        return vec4<f32>(col, 1.0);
    }
    return vec4<f32>(sky_color_for_dir(dir), 1.0);
}

// ---------------------------------------------------------------------------
// 3. PBR 3D Mesh + Terrain + Caustics + Soft Shadow Pass
// ---------------------------------------------------------------------------
struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_pos: vec4<f32>,
};

@vertex
fn mesh_vs(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    out.wpos = wp.xyz;
    out.clip = frame.view_proj * wp;
    // Transform normal using upper 3x3 (sufficient for uniform/mild non-uniform scale; renormalized in fs)
    let m3 = mat3x3<f32>(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
    out.wnrm = normalize(m3 * in.nrm);
    out.uv = in.uv;
    out.shadow_pos = frame.light_vp * wp;
    return out;
}

fn sample_shadow(shadow_pos: vec4<f32>, ndotl: f32) -> f32 {
    if (frame.cam_up.w < 0.5) {
        return 1.0;
    }
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let suv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.0018 * (1.0 - ndotl), 0.0007);
    let texel = 1.0 / 1024.0;
    var sum = 0.0;
    for (var dx = -1; dx <= 1; dx++) {
        for (var dy = -1; dy <= 1; dy++) {
            sum += textureSampleCompare(
                shadow_tex, shadow_samp,
                suv + vec2<f32>(f32(dx), f32(dy)) * texel,
                proj.z - bias
            );
        }
    }
    return sum / 9.0;
}

fn caustic_pattern(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.85 + vec2<f32>(t * 0.32, t * 0.21);
    let p2 = xz * 1.15 - vec2<f32>(t * 0.24, -t * 0.29);
    let w1 = abs(sin(p1.x + sin(p1.y * 1.3)) + cos(p1.y + cos(p1.x * 1.1)));
    let w2 = abs(sin(p2.x * 1.2 - cos(p2.y)) + cos(p2.y * 1.1 + sin(p2.x)));
    let ridge = pow(clamp(1.0 - min(w1, w2) * 0.55, 0.0, 1.0), 3.0);
    return ridge;
}

fn procedural_albedo(base: vec3<f32>, uv: vec2<f32>, tex_id: f32, scale: f32) -> vec3<f32> {
    if (tex_id > 0.5 && tex_id < 1.5) {
        // checker
        let c = (floor(uv.x * scale) + floor(uv.y * scale)) % 2.0;
        let f = select(0.45, 1.20, abs(c) > 0.5);
        return clamp(base * f, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (tex_id >= 1.5 && tex_id < 2.5) {
        // stripes
        let c = floor(uv.x * scale) % 2.0;
        let f = select(0.42, 1.24, abs(c) > 0.5);
        return clamp(base * f, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (tex_id >= 2.5) {
        // wood/organic grain
        let rings = sin((uv.x * scale * 3.0 + 0.35 * sin(uv.y * scale * 2.0)) * 3.14159);
        let fine = sin(uv.x * 41.0 + uv.y * 89.0);
        let f = 0.74 + 0.26 * (0.5 + 0.5 * rings) + 0.06 * fine;
        return clamp(base * f, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return base;
}

@fragment
fn mesh_fs(in: MeshOut) -> @location(0) vec4<f32> {
    var N = normalize(in.wnrm);
    let V = normalize(frame.eye_time.xyz - in.wpos);
    if (obj.flags.z > 0.5 && dot(N, V) < 0.0) {
        N = -N;
    }
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_int = frame.sun_dir_int.w;
    let sun_col = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.68, 0.42),
                      clamp(1.0 - sun.y * 1.6, 0.0, 1.0));

    var albedo = obj.color_emissive.rgb;
    var metallic = obj.pbr_tex.x;
    var roughness = clamp(obj.pbr_tex.y, 0.05, 1.0);

    if (obj.flags.y > 0.5) {
        // Coastal Terrain Biomes: seabed -> wet tide -> golden beach -> coastal grass -> forest floor!
        let n_large = value_noise(in.wpos.xz * 0.16);
        let grain = 0.91 + 0.12 * value_noise(in.wpos.xz * 2.4) + 0.04 * sin(in.wpos.x * 1.9 + in.wpos.z * 0.8);
        let wet = smoothstep(0.0, 0.55, in.wpos.y);
        let grass_t = smoothstep(1.35, 2.55, in.wpos.y + (n_large - 0.5) * 0.85);
        let forest_t = smoothstep(2.95, 3.85, in.wpos.y + (n_large - 0.5) * 0.65);

        let dry_sand = vec3<f32>(0.88, 0.80, 0.62);
        let wet_sand = vec3<f32>(0.64, 0.58, 0.44);
        let coast_grass = vec3<f32>(0.34, 0.58, 0.28);
        let forest_moss = vec3<f32>(0.22, 0.40, 0.20);
        let bed_sand = vec3<f32>(0.48, 0.62, 0.50);

        var land_col = mix(wet_sand, dry_sand, wet);
        land_col = mix(land_col, coast_grass, grass_t);
        land_col = mix(land_col, forest_moss, forest_t);
        albedo = select(bed_sand, land_col, in.wpos.y >= 0.0) * grain;
        roughness = select(0.75, mix(0.32, 0.90, max(wet, grass_t)), in.wpos.y >= 0.0);
        metallic = 0.0;
    } else {
        albedo = procedural_albedo(albedo, in.uv, obj.pbr_tex.z, obj.pbr_tex.w);
    }

    let ndotl_sun = max(dot(N, sun), 0.0);
    let shadow = sample_shadow(in.shadow_pos, ndotl_sun);

    // Point light with realistic smooth inverse-square attenuation
    let to_lamp = frame.lamp_pos_int.xyz - in.wpos;
    let dist2 = dot(to_lamp, to_lamp);
    let l_lamp = to_lamp / max(sqrt(dist2), 1e-4);
    let atten = 1.0 / (1.0 + 0.014 * dist2);
    let ndotl_lamp = max(dot(N, l_lamp), 0.0);

    // Cook-Torrance / Blinn-Phong PBR specular + metallic IBL reflection
    let shininess = 4.0 + pow(1.0 - roughness, 3.0) * 160.0;
    let spec_strength = 0.18 + 1.25 * (1.0 - roughness);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let kd = 1.0 - 0.85 * metallic;

    let h_sun = normalize(sun + V);
    let h_lamp = normalize(l_lamp + V);
    let spec_sun = pow(max(dot(N, h_sun), 0.0), shininess);
    let spec_lamp = pow(max(dot(N, h_lamp), 0.0), shininess);

    let hemi = 0.72 + 0.28 * N.y;
    let diffuse = albedo * kd * (
        frame.lamp_col_amb.w * hemi
        + ndotl_sun * sun_int * sun_col * (0.25 + 0.75 * shadow)
        + ndotl_lamp * frame.lamp_pos_int.w * atten * frame.lamp_col_amb.rgb
    );
    let specular = f0 * spec_strength * (
        spec_sun * sun_int * sun_col * shadow
        + spec_lamp * frame.lamp_pos_int.w * atten * frame.lamp_col_amb.rgb
    );

    // Hemisphere environment reflection for metals / glossy glass
    let refl = reflect(-V, N);
    let env_col = mix(vec3<f32>(0.10, 0.30, 0.36), sky_color_for_dir(max(refl, vec3<f32>(-1.0, 0.02, -1.0))),
                      clamp(refl.y * 0.5 + 0.5, 0.0, 1.0));
    let env_w = (metallic * 0.72 + 0.14 * (1.0 - roughness)) * (1.0 - roughness * 0.65);

    var col = diffuse + specular + f0 * env_w * env_col + albedo * obj.color_emissive.w;

    // Underwater caustics on submerged terrain & objects!
    if (in.wpos.y < 0.0) {
        let sub_depth = -in.wpos.y;
        let c_fade = clamp((15.0 - sub_depth) / 13.0, 0.0, 1.0) * max(N.y, 0.20);
        let caust = caustic_pattern(in.wpos.xz, frame.eye_time.w);
        col += vec3<f32>(0.32, 0.68, 0.64) * caust * c_fade * 0.85 * (0.4 + 0.6 * shadow);
    }

    // Selection rim highlight
    if (obj.flags.x > 0.5) {
        let rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        col = mix(col, vec3<f32>(1.0, 0.85, 0.22), rim * 0.85);
    }

    // Underwater Beer-Lambert fog vs above-water atmospheric haze
    let view_dist = length(frame.eye_time.xyz - in.wpos);
    if (frame.cam_fwd.w > 0.5) {
        let depth_t = clamp(-frame.eye_time.y / 36.0, 0.0, 1.0);
        let fog_col = vec3<f32>(0.04, 0.24, 0.30) * (1.0 - depth_t * 0.7);
        let fog = clamp((view_dist - 1.8) / 28.0, 0.0, 1.0);
        let absorb = vec3<f32>(1.0 - depth_t * 0.75, 1.0 - depth_t * 0.35, 1.0 - depth_t * 0.15);
        col = mix(col * absorb, fog_col, fog);
    } else {
        if (in.wpos.y < 0.0) {
            // Beer-Lambert optical absorption through surface water
            let att = exp(vec3<f32>(-0.42, -0.14, -0.09) * (-in.wpos.y * 1.4));
            col = mix(vec3<f32>(0.05, 0.24, 0.30), col * att, clamp(att.g, 0.2, 1.0));
        }
        let haze = 1.0 - exp(-view_dist / 135.0);
        col = mix(col, sky_color_for_dir(normalize(in.wpos - frame.eye_time.xyz)), haze * 0.75);
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ---------------------------------------------------------------------------
// 4. Spectral Displaced Ocean Surface Pass (Alpha-blended, depth-tested)
// ---------------------------------------------------------------------------
struct WaterOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) depth_foam: vec2<f32>,
    @location(3) shadow_pos: vec4<f32>,
};

fn ripple_height(xz: vec2<f32>, r: vec4<f32>) -> f32 {
    if (r.w <= 0.001 || r.z < 0.0 || r.z > 2.4) {
        return 0.0;
    }
    let rad = 0.25 + r.z * 2.6;
    let d = length(xz - r.xy);
    let band = exp(-pow((d - rad) * 2.8, 2.0));
    let decay = (1.0 - r.z / 2.4) * r.w;
    return sin((d - rad) * 14.0) * band * decay * 0.08;
}

fn eval_wave(xz: vec2<f32>, t: f32) -> vec3<f32> {
    // Returns (height, dh/dx, dh/dz) for 5 directional spectral waves
    var h = 0.0;
    var dx = 0.0;
    var dz = 0.0;

    let dirs = array<vec2<f32>, 5>(
        vec2<f32>(0.82, 0.57),
        vec2<f32>(0.45, -0.89),
        vec2<f32>(-0.72, 0.69),
        vec2<f32>(0.96, -0.28),
        vec2<f32>(-0.32, -0.95)
    );
    let ks = array<f32, 5>(0.26, 0.48, 0.85, 1.65, 2.90);
    let amps = array<f32, 5>(0.095, 0.055, 0.032, 0.016, 0.009);
    let spds = array<f32, 5>(1.60, 2.15, 2.85, 3.85, 5.10);

    for (var i = 0; i < 5; i++) {
        let ph = dot(xz, dirs[i]) * ks[i] - t * spds[i];
        let s = sin(ph);
        let c = cos(ph);
        h += s * amps[i];
        dx += c * amps[i] * ks[i] * dirs[i].x;
        dz += c * amps[i] * ks[i] * dirs[i].y;
    }
    return vec3<f32>(h, dx, dz);
}

@vertex
fn water_vs(in: MeshIn) -> WaterOut {
    var out: WaterOut;
    let wp_base = (obj.model * vec4<f32>(in.pos, 1.0)).xyz;
    let t = frame.eye_time.w;
    let bed_y = in.uv.x;    // seabed height baked into uv.x
    let water_depth = max(-bed_y, 0.0);
    let shore_damp = clamp(water_depth / 1.4, 0.0, 1.0);

    let w = eval_wave(wp_base.xz, t);
    var h = w.x * shore_damp;
    h += ripple_height(wp_base.xz, frame.ripples0);
    h += ripple_height(wp_base.xz, frame.ripples1);
    h += ripple_height(wp_base.xz, frame.ripples2);
    h += ripple_height(wp_base.xz, frame.ripples3);

    let wp = vec3<f32>(wp_base.x, h, wp_base.z);
    out.wpos = wp;
    out.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    out.wnrm = normalize(vec3<f32>(-w.y * shore_damp, 1.0, -w.z * shore_damp));
    out.depth_foam = vec2<f32>(water_depth, length(vec2<f32>(w.y, w.z)));
    out.shadow_pos = frame.light_vp * vec4<f32>(wp, 1.0);
    return out;
}

@fragment
fn water_fs(in: WaterOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let water_depth = in.depth_foam.x;
    if (water_depth <= 0.005) {
        discard;
    }
    let t = frame.eye_time.w;
    let dist = length(frame.eye_time.xyz - in.wpos);
    let detail_fade = exp(-dist / 28.0);
    // Add crisp micro-ripples near camera, smoothly faded at horizon to prevent aliasing
    let micro1 = sin(in.wpos.x * 4.4 + in.wpos.z * 2.7 - t * 3.2);
    let micro2 = cos(in.wpos.x * 3.1 - in.wpos.z * 5.2 + t * 2.7);
    var N = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), in.wnrm, exp(-dist / 55.0))
                      + vec3<f32>(micro1, 0.0, micro2) * (0.042 * detail_fade));
    if (frame.cam_fwd.w > 0.5) {
        N = -N;
    }

    let V = normalize(frame.eye_time.xyz - in.wpos);
    let sun = normalize(frame.sun_dir_int.xyz);
    let sun_col = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.65, 0.38),
                      clamp(1.0 - sun.y * 1.6, 0.0, 1.0));
    let ndotv = max(dot(N, V), 0.0);
    let fresnel = 0.03 + 0.97 * pow(1.0 - ndotv, 4.2);

    // Underwater view: Snell's window brightening + translucent ceiling
    if (frame.cam_fwd.w > 0.5) {
        let snell = smoothstep(0.25, 0.85, ndotv);
        let col = mix(vec3<f32>(0.05, 0.25, 0.32), vec3<f32>(0.38, 0.72, 0.78), snell);
        return vec4<f32>(col, 0.55);
    }

    let shadow = sample_shadow(in.shadow_pos, max(dot(N, sun), 0.0));
    let refl_dir = reflect(-V, N);
    let sky_refl = sky_color_for_dir(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z));

    // Beer-Lambert shallow turquoise -> deep ocean navy
    let shallow_t = exp(-water_depth * 0.55);
    let body_col = mix(vec3<f32>(0.03, 0.17, 0.25), vec3<f32>(0.10, 0.52, 0.54), shallow_t);

    // Backlit crest subsurface scattering
    let sss = pow(max(dot(V, -sun), 0.0), 3.0) * clamp(in.wpos.y * 4.5 + 0.25, 0.0, 1.0);
    let body_lit = body_col * (0.45 + 0.55 * (0.3 + 0.7 * shadow)) + vec3<f32>(0.08, 0.45, 0.42) * sss * 0.45;

    // Sharp sun specular glitter
    let H = normalize(sun + V);
    let spec = pow(max(dot(N, H), 0.0), 180.0) * 1.8 * frame.sun_dir_int.w * shadow;

    // Animated shoreline foam + ripple crest foam
    var rip_foam = 0.0;
    rip_foam += abs(ripple_height(in.wpos.xz, frame.ripples0));
    rip_foam += abs(ripple_height(in.wpos.xz, frame.ripples1));
    rip_foam += abs(ripple_height(in.wpos.xz, frame.ripples2));
    rip_foam += abs(ripple_height(in.wpos.xz, frame.ripples3));
    let shore_wave = 0.5 + 0.5 * sin(water_depth * 11.0 - t * 2.8 + value_noise(in.wpos.xz * 1.4) * 3.0);
    let shore_foam = smoothstep(0.65, 0.04, water_depth) * smoothstep(0.35, 0.85, shore_wave);
    let crest_foam = smoothstep(0.18, 0.34, in.depth_foam.y) * 0.45;
    let foam = clamp(shore_foam * 0.85 + crest_foam + rip_foam * 10.0, 0.0, 1.0);

    var col = mix(body_lit, sky_refl, fresnel * 0.82) + sun_col * spec;
    col = mix(col, vec3<f32>(0.93, 0.97, 0.98), foam * 0.88);

    // Distance haze
    let haze = 1.0 - exp(-dist / 135.0);
    col = mix(col, sky_color_for_dir(normalize(in.wpos - frame.eye_time.xyz)), haze * 0.78);

    // Semi-transparent in shallow water so seabed, fish & submerged objects show through!
    let alpha = clamp(mix(0.42, 0.90, 1.0 - shallow_t) + fresnel * 0.35 + foam * 0.45, 0.38, 0.97);
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
