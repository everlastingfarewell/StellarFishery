"""Articulated low-poly 3D fisherman/diver character and smooth camera rig.

Replaces the placeholder spheres with a stylized 15-part animated character:
- Straw sun hat with brim & red ribbon (switches to diving mask + tank underwater)
- Head, neck, shirt/vest torso, backpack
- Articulated upper/lower arms & legs animating smoothly across:
  * walk  (upright stride with opposite arm/leg swing)
  * swim  (horizontal waterline freestyle stroke + flutter kick)
  * dive  (underwater scuba fin kick + gliding posture)
  * cast / fight (two-handed fishing rod raise and lean-back pull)
"""
from dataclasses import dataclass
import math

import numpy as np

from .game import RenderPart, _cached, _transform_mesh, merge_meshes
from .scene import Material, Transform, cone, cube, cylinder, frustum, prism, sphere


def _compose_mat(parent_mat, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    return (parent_mat @ Transform(pos, rot, scale).matrix()).astype(np.float32)


def _limb_box():
    """Unit limb centered at top joint (y in [-1, 0]) so rotation pivots cleanly at shoulder/hip."""
    return _cached("char_limb_unit", lambda: _transform_mesh(cube(1.0), pos=(0.0, -0.5, 0.0)))


def _hat_mesh():
    def build():
        brim = _transform_mesh(frustum(10, 0.44, 0.34, 0.06), (0, 0.0, 0))
        crown = _transform_mesh(frustum(10, 0.24, 0.19, 0.18), (0, 0.11, 0))
        return merge_meshes([brim, crown])
    return _cached("char_straw_hat", build)


def _hat_band_mesh():
    return _cached("char_hat_band", lambda: _transform_mesh(cylinder(0.245, 0.05, 10), (0, 0.055, 0)))


def _head_mesh():
    return _cached("char_head", lambda: sphere(0.20, rings=7, segments=10))


def _torso_mesh():
    return _cached("char_torso", lambda: frustum(8, 0.23, 0.27, 0.56))


def _backpack_mesh():
    def build():
        pack = _transform_mesh(cube(1.0), (0, 0.0, 0), scale=(0.30, 0.38, 0.18))
        flap = _transform_mesh(cube(1.0), (0, 0.16, -0.02), scale=(0.32, 0.09, 0.21))
        return merge_meshes([pack, flap])
    return _cached("char_backpack", build)


def _scuba_tank_mesh():
    def build():
        t1 = _transform_mesh(cylinder(0.085, 0.46, 8), (-0.09, 0, 0))
        t2 = _transform_mesh(cylinder(0.085, 0.46, 8), (0.09, 0, 0))
        valve = _transform_mesh(cube(1.0), (0, 0.25, 0), scale=(0.22, 0.06, 0.06))
        return merge_meshes([t1, t2, valve])
    return _cached("char_scuba_tank", build)


def _fin_mesh():
    return _cached("char_fin", lambda: _transform_mesh(frustum(4, 0.11, 0.06, 0.34), (0, 0, 0.14), rot=(90, 45, 0)))


@dataclass
class SmoothCameraState:
    """Spring-smoothed first/third person camera transition & locomotion tracker."""
    boom_blend: float = 0.0          # 0 = first-person, 1 = third-person
    boom_distance: float = 3.6       # target 3rd-person orbit distance around character (1.5..8.5m)
    _cur_boom_dist: float = 3.6      # spring-smoothed orbit distance
    target_fov: float = 60.0         # target vertical FOV in degrees (28..60 for 1st-person optical zoom)
    fov_y: float = 60.0              # spring-smoothed vertical FOV
    swim_blend: float = 0.0          # 0 = upright walk, 1 = horizontal swim
    locomotion: str = "walk"         # walk | swim | dive
    walk_phase: float = 0.0
    speed: float = 0.0
    facing_yaw: float = 0.0
    swim_pitch: float = 0.0          # radians: + = head angled UP, - = head angled DOWN
    turn_rate: float = 0.0
    boom_yaw: float = 0.0
    eye_x: float = 0.0
    eye_y: float = 1.6
    eye_z: float = -12.0
    eye_pitch: float = 0.0
    initialized: bool = False

    def update(self, player_cam, third_person, dt, bottom_fn, move_dx, move_dz,
               aim_lock=False, move_dy=0.0, swim_input_pitch=None, sea_level=0.0):
        dt = min(max(dt, 0.0), 0.1)
        move_dist = math.hypot(move_dx, move_dz)
        move_dist_3d = math.sqrt(move_dx * move_dx + move_dy * move_dy + move_dz * move_dz)
        speed = move_dist_3d / max(dt, 1e-4)
        self.speed = self.speed + (speed - self.speed) * min(1.0, dt * 12.0)

        # Determine walk vs auto-swim vs dive based on actual water depth!
        ground = float(bottom_fn(player_cam.x, player_cam.z))
        water_depth = sea_level - ground
        if player_cam.height < sea_level - 0.35:
            self.locomotion = "dive"
        elif water_depth >= 0.55 and player_cam.height <= sea_level + 1.25:
            self.locomotion = "swim"
        else:
            self.locomotion = "walk"

        target_swim = 1.0 if self.locomotion in ("swim", "dive") else 0.0
        self.swim_blend += (target_swim - self.swim_blend) * min(1.0, dt * 7.5)

        if self.speed > 0.15:
            rate = 9.0 if self.locomotion == "walk" else 7.5
            self.walk_phase = (self.walk_phase + dt * rate) % math.tau
        else:
            if self.locomotion in ("swim", "dive"):
                self.walk_phase = (self.walk_phase + dt * 2.8) % math.tau

        # Character body turns smoothly toward actual 3D movement direction (yaw + pitch in water!)
        if third_person and not aim_lock and move_dist > 0.005:
            target_yaw = math.atan2(move_dx, move_dz)
        else:
            target_yaw = player_cam.yaw

        if self.locomotion in ("swim", "dive"):
            if swim_input_pitch is not None:
                target_pitch = float(np.clip(swim_input_pitch, -1.05, 1.05))
            elif move_dist_3d > 0.006:
                target_pitch = float(np.clip(math.atan2(move_dy, max(move_dist, 1e-4)), -1.05, 1.05))
            else:
                target_pitch = 0.16  # gentle relaxed head-up tread when stationary in water
        else:
            target_pitch = 0.0

        if not self.initialized:
            self.facing_yaw = target_yaw
            self.swim_pitch = target_pitch
            self.boom_yaw = player_cam.yaw
            self.turn_rate = 0.0
        else:
            diff = (target_yaw - self.facing_yaw + math.pi) % math.tau - math.pi
            turn_step = diff * min(1.0, dt * 12.0)
            self.facing_yaw = (self.facing_yaw + turn_step + math.pi) % math.tau - math.pi
            self.turn_rate = float(np.clip(diff, -1.5, 1.5))
            self.swim_pitch += (target_pitch - self.swim_pitch) * min(1.0, dt * 10.0)

            b_diff = (player_cam.yaw - self.boom_yaw + math.pi) % math.tau - math.pi
            self.boom_yaw = (self.boom_yaw + b_diff * (1.0 - math.exp(-15.0 * dt)) + math.pi) % math.tau - math.pi

        # Smooth exponential transition between 1st-person and 3rd-person + smooth boom distance & FOV zoom!
        target_boom = 1.0 if third_person else 0.0
        self.boom_blend += (target_boom - self.boom_blend) * (1.0 - math.exp(-9.5 * dt))
        if abs(self.boom_blend - target_boom) < 0.002:
            self.boom_blend = target_boom
        self._cur_boom_dist += (self.boom_distance - self._cur_boom_dist) * (1.0 - math.exp(-13.0 * dt))
        desired_fov = 60.0 if third_person else self.target_fov
        self.fov_y += (desired_fov - self.fov_y) * (1.0 - math.exp(-13.0 * dt))

        # Compute desired eye camera position using true 3D spherical orbit boom so pitching UP/DOWN
        # while swimming keeps the character dead-center in 3rd-person view!
        sy, cy = math.sin(self.boom_yaw), math.cos(self.boom_yaw)
        dist = self._cur_boom_dist * self.boom_blend
        pitch_off = -0.10 * self.boom_blend * (1.0 - self.swim_blend)
        tp = float(np.clip(player_cam.pitch + pitch_off, -1.18, 1.18))
        cp_orb, sp_orb = math.cos(tp), math.sin(tp)
        # Pivot slightly above pelvis when walking, right at swimmer center when swimming
        pivot_lift = (0.35 * (1.0 - self.swim_blend) - 0.15 * self.swim_blend) * self.boom_blend

        bob = math.sin(self.walk_phase * 2.0) * 0.03 * min(1.0, self.speed / 4.0) * (1.0 - self.boom_blend)

        tx = player_cam.x - dist * sy * cp_orb
        tz = player_cam.z - dist * cy * cp_orb
        ty = player_cam.height + pivot_lift - dist * sp_orb + bob
        cam_floor = float(bottom_fn(tx, tz)) + 0.42
        ty = max(ty, cam_floor)

        if not self.initialized:
            self.eye_x, self.eye_y, self.eye_z, self.eye_pitch = tx, ty, tz, tp
            self.initialized = True
        else:
            k = 1.0 - math.exp(-(24.0 - 9.0 * self.boom_blend) * dt)
            self.eye_x += (tx - self.eye_x) * k
            self.eye_y += (ty - self.eye_y) * k
            self.eye_z += (tz - self.eye_z) * k
            self.eye_pitch += (tp - self.eye_pitch) * k

    def eye_camera(self, player_cam):
        from .handheld import Camera
        return Camera(
            x=self.eye_x, z=self.eye_z, yaw=player_cam.yaw, pitch=self.eye_pitch,
            height=self.eye_y, look_offset=player_cam.look_offset,
            max_height=max(player_cam.max_height, self.eye_y),
        )


def build_character_parts(player_cam, cam_state: SmoothCameraState, sim_time: float,
                          fishing_state="idle", fishing_tension=0.0):
    """Build articulated 15-part 3D fisherman/diver RenderParts at player position."""
    if cam_state.boom_blend < 0.12:
        return []

    is_dive = cam_state.locomotion == "dive"
    swim_t = cam_state.swim_blend
    phase = cam_state.walk_phase
    moving = min(1.0, cam_state.speed / 3.5)

    # Materials
    skin = Material(color=(0.88, 0.70, 0.54), roughness=0.65)
    shirt = Material(color=(0.16, 0.26, 0.36) if is_dive else (0.28, 0.56, 0.58), roughness=0.68)
    vest = Material(color=(0.24, 0.34, 0.44) if is_dive else (0.76, 0.62, 0.42), roughness=0.72, texture="grain")
    pants = Material(color=(0.14, 0.22, 0.32) if is_dive else (0.24, 0.34, 0.44), roughness=0.75)
    boots = Material(color=(0.90, 0.74, 0.22) if swim_t > 0.5 else (0.36, 0.24, 0.16), roughness=0.55)
    hat_mat = Material(color=(0.86, 0.70, 0.38), roughness=0.75, texture="stripes", texture_scale=6.0)
    band_mat = Material(color=(0.78, 0.26, 0.22), roughness=0.60)
    pack_mat = Material(color=(0.84, 0.66, 0.24) if is_dive else (0.58, 0.38, 0.22),
                        metallic=0.65 if is_dive else 0.05, roughness=0.35 if is_dive else 0.75)
    goggle_mat = Material(color=(0.40, 0.85, 0.96), metallic=0.65, roughness=0.12)

    # Root pelvis transform (world space)
    # In walk mode: feet sit near player_cam.height - 1.55; pelvis at -0.82
    # In swim mode: body floats horizontally near waterline / dive height
    bob = math.sin(phase * 2.0) * 0.04 * moving * (1.0 - swim_t) + math.sin(sim_time * 3.0) * 0.05 * swim_t
    pelvis_y = player_cam.height - 0.82 + 0.38 * swim_t + bob
    # In water: head pitches UP when swimming upward (swim_pitch > 0) and DOWN when diving (swim_pitch < 0)!
    swim_body_deg = float(np.clip(82.0 - math.degrees(cam_state.swim_pitch), 28.0, 140.0))
    body_pitch = swim_body_deg * swim_t
    if fishing_state == "qte":
        body_pitch -= 12.0 * fishing_tension  # lean back pulling the rod!
    # Subtle banking roll while turning in water
    body_roll = -18.0 * cam_state.turn_rate * swim_t

    root_mat = Transform(
        (player_cam.x, pelvis_y, player_cam.z),
        (body_pitch, math.degrees(cam_state.facing_yaw), body_roll),
    ).matrix()

    parts = []
    limb = _limb_box()

    def add(mesh, mat, local_mat, emissive=0.0):
        # Extract world Transform by passing pre-baked Transform via custom matrix wrapper
        # Actually RenderPart uses Transform; let's attach a tiny MatrixTransform!
        parts.append(RenderPart(mesh, mat, _MatrixTransform(local_mat), emissive=emissive, tag="character"))

    # Torso & Vest
    torso_m = _compose_mat(root_mat, (0.0, 0.30, 0.0))
    add(_torso_mesh(), shirt, torso_m)
    add(_cached("char_vest", lambda: cube(1.0)), vest, _compose_mat(torso_m, (0.0, 0.02, 0.02), scale=(0.44, 0.42, 0.30)))

    # Backpack or Scuba Tank on back (-Z)
    if is_dive:
        add(_scuba_tank_mesh(), pack_mat, _compose_mat(torso_m, (0.0, 0.04, -0.22)))
    else:
        add(_backpack_mesh(), pack_mat, _compose_mat(torso_m, (0.0, 0.02, -0.22)))

    # Neck & Head (pitch aligns head cleanly along 3D swim direction!)
    head_pitch = (-42.0 + math.degrees(cam_state.swim_pitch) * 0.25) * swim_t
    head_m = _compose_mat(torso_m, (0.0, 0.44, 0.0), rot=(head_pitch, 0.0, 0.0))
    add(_cached("char_neck", lambda: cylinder(0.08, 0.14, 8)), skin, _compose_mat(torso_m, (0.0, 0.28, 0.0)))
    add(_head_mesh(), skin, head_m)

    if is_dive:
        # Scuba goggles visor
        add(_cached("char_visor", lambda: cube(1.0)), goggle_mat,
            _compose_mat(head_m, (0.0, 0.02, 0.17), scale=(0.28, 0.11, 0.08)), emissive=0.15)
    else:
        # Stylized straw fisherman hat with red band
        add(_hat_mesh(), hat_mat, _compose_mat(head_m, (0.0, 0.14, -0.01), rot=(-6, 0, 0)))
        add(_hat_band_mesh(), band_mat, _compose_mat(head_m, (0.0, 0.14, -0.01), rot=(-6, 0, 0)))

    # Arms (Left & Right)
    swing = math.sin(phase) * 38.0 * moving
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        if swim_t > 0.5:
            # Freestyle / breaststroke arm motion
            arm_x = -125.0 + math.sin(phase + (0.0 if sgn > 0 else math.pi)) * 55.0
            arm_z = sgn * (22.0 + math.cos(phase) * 14.0)
            fore_x = -25.0
        elif fishing_state in ("casting", "waiting", "qte"):
            # Both hands raised forward gripping the fishing rod!
            pull = -22.0 * fishing_tension if fishing_state == "qte" else 0.0
            arm_x = -68.0 + pull
            arm_z = -sgn * 14.0
            fore_x = -32.0
        else:
            arm_x = -sgn * swing
            arm_z = sgn * 8.0
            fore_x = -14.0 - max(0.0, -arm_x) * 0.4

        sh_m = _compose_mat(torso_m, (sgn * 0.29, 0.22, 0.0), rot=(arm_x, 0.0, arm_z))
        add(limb, shirt, _compose_mat(sh_m, scale=(0.12, 0.30, 0.12)))
        el_m = _compose_mat(sh_m, (0.0, -0.30, 0.0), rot=(fore_x, 0.0, 0.0))
        add(limb, skin, _compose_mat(el_m, scale=(0.10, 0.28, 0.10)))

    # Legs (Left & Right)
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        if swim_t > 0.5:
            # Flutter kick
            hip_x = math.sin(phase * 1.4 + (0.0 if sgn > 0 else math.pi)) * 28.0
            knee_x = max(0.0, -hip_x * 0.6) + 12.0
        else:
            hip_x = sgn * swing * 1.15
            knee_x = max(0.0, -hip_x * 0.85)

        hip_m = _compose_mat(root_mat, (sgn * 0.13, 0.0, 0.0), rot=(hip_x, 0.0, 0.0))
        add(limb, pants, _compose_mat(hip_m, scale=(0.15, 0.38, 0.16)))
        knee_m = _compose_mat(hip_m, (0.0, -0.38, 0.0), rot=(knee_x, 0.0, 0.0))
        add(limb, pants, _compose_mat(knee_m, scale=(0.13, 0.36, 0.14)))
        if swim_t > 0.5:
            add(_fin_mesh(), boots, _compose_mat(knee_m, (0.0, -0.36, 0.02), rot=(25, 0, 0)))
        else:
            add(_cached("char_boot", lambda: cube(1.0)), boots,
                _compose_mat(knee_m, (0.0, -0.38, 0.05), scale=(0.14, 0.10, 0.22)))

    return parts


class _MatrixTransform:
    """Thin Transform-compatible wrapper holding a precomposed 4x4 matrix."""

    def __init__(self, mat: np.ndarray):
        self._mat = mat

    def matrix(self):
        return self._mat
