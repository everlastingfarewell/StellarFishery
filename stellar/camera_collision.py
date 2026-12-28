"""Conservative collision for the desktop camera and its near plane."""

import math

import numpy as np


def component_bounds(mesh):
    """Return bounds and triangle group IDs for disconnected scenery pieces."""
    if not len(mesh.faces):
        return np.empty((0, 2, 3)), np.empty(0, dtype=np.intp)
    points, indices = np.unique(mesh.positions, axis=0, return_inverse=True)
    parents = list(range(len(points)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for a, b, c in indices.reshape(-1)[mesh.faces]:
        group = root(int(a))
        parents[root(int(b))] = group
        parents[root(int(c))] = group
    groups = np.fromiter((root(i) for i in range(len(points))), dtype=np.intp)
    _, group_ids = np.unique(groups, return_inverse=True)
    count = group_ids.max() + 1
    lower = np.full((count, 3), np.inf)
    upper = np.full((count, 3), -np.inf)
    np.minimum.at(lower, group_ids, points)
    np.maximum.at(upper, group_ids, points)
    return np.stack((lower, upper), axis=1), group_ids[indices.reshape(-1)[mesh.faces[:, 0]]]


def mesh_bounds(mesh, matrix):
    positions = mesh.positions @ matrix[:3, :3].T + matrix[:3, 3]
    return np.stack((positions.min(axis=0), positions.max(axis=0)))


def _box_intersections(start, delta, lower, upper):
    moving = np.abs(delta) > 1e-10
    inv = np.divide(1.0, delta, out=np.zeros(3), where=moving)
    a = (lower - start) * inv
    b = (upper - start) * inv
    enter_axis = np.where(moving, np.minimum(a, b), -np.inf)
    entry = enter_axis.max(axis=1)
    exit_ = np.where(moving, np.maximum(a, b), np.inf).min(axis=1)
    other_axes = np.all(moving | ((start >= lower) & (start <= upper)), axis=1)
    hits = other_axes & (entry <= exit_) & (exit_ >= 0) & (entry <= 1)
    return hits, entry, enter_axis


class MeshVolume:
    """Closed triangle shells, built lazily when an eye enters the bounds."""

    def __init__(self, mesh, faces=None, sway=0.0):
        self.mesh = mesh
        self.faces = mesh.faces if faces is None else faces
        self.shells = None
        self.sway = sway

    def contains(self, eye, time=0.0, wind=0.0):
        if self.shells is None:
            self.shells = []
            if not len(self.faces):
                return False
            # Weld seam vertices for the topology check. Keep original positions
            # for the actual intersection test.
            indices = self.faces.ravel()
            positions = self.mesh.positions[indices]
            points, ids = np.unique(np.round(positions, 5), axis=0, return_inverse=True)
            faces = ids.reshape(-1, 3)
            topology = type(self.mesh)(points, points, points[:, :2], faces)
            _, groups = component_bounds(topology)
            for group in np.unique(groups):
                selected = groups == group
                shell_faces = faces[selected]
                edges = np.stack((shell_faces, np.roll(shell_faces, -1, axis=1)), axis=-1).reshape(-1, 2)
                _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                if np.all(counts == 2):
                    self.shells.append(positions.reshape(-1, 3, 3)[selected].astype(float))

        # Two-sided parity works for either winding and for concave scenery.
        direction = np.array((1.0, 0.37139, 0.61327))
        eps = 1e-7
        for triangles in self.shells:
            if self.sway:
                # Match apply_wind_sway in desktop_world.wgsl for static foliage.
                x, y, z = triangles.transpose(2, 0, 1)
                amp = self.sway * np.clip((y - 1.2) * 0.14, 0.18, 1.15) * (0.028 + 0.024 * wind)
                gust = np.sin(time * 1.15 + x * 0.22 + z * 0.18)
                triangles = triangles + np.stack((gust * amp, -np.abs(gust) * amp * 0.08,
                                                   np.cos(time * 0.92 + x * 0.25) * amp * 0.55), axis=-1)
            a, b, c = triangles.transpose(1, 0, 2)
            ab, ac = b - a, c - a
            p = np.cross(direction, ac)
            det = np.einsum("ij,ij->i", ab, p)
            valid = np.abs(det) > eps
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
            offset = eye - a
            u = np.einsum("ij,ij->i", offset, p) * inv
            q = np.cross(offset, ab)
            v = (q @ direction) * inv
            t = np.einsum("ij,ij->i", ac, q) * inv
            intersects = valid & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps)
            if np.any(intersects & (np.abs(t) <= eps)):
                continue
            distances = np.sort(t[intersects & (t > eps)])
            if len(distances) and (1 + np.count_nonzero(np.diff(distances) > eps)) % 2:
                return True
        return False


def occluding_scenery(eye, bounds, volumes, time=0.0, wind=0.0):
    """Mark only closed volumes that contain the current third-person eye."""
    boxes = np.asarray(bounds, dtype=float).reshape(-1, 2, 3)
    eye = np.asarray(eye, dtype=float)
    candidates = np.flatnonzero(np.all((eye > boxes[:, 0]) & (eye < boxes[:, 1]), axis=1))
    inside = np.zeros(len(boxes), dtype=bool)
    for index in candidates:
        for volume, inverse in volumes[index]:
            point = eye if inverse is None else inverse[:3, :3] @ eye + inverse[:3, 3]
            if volume.contains(point, time, wind):
                inside[index] = True
                break
    return inside


def visible_index_ranges(total, groups, occluded):
    """Return contiguous triangle index ranges after omitting hidden pieces."""
    hidden = groups[occluded[groups[:, 2]]]
    starts = np.concatenate(([0], hidden[:, 1]))
    ends = np.concatenate((hidden[:, 0], [total]))
    return [(int(start), int(end - start)) for start, end in zip(starts, ends) if end > start]


def constrain_eye(anchor, desired, bounds, terrain_height, clearance, previous=None, max_step=None):
    """Keep the eye and its near plane outside the solid bounds and above terrain."""
    anchor = np.array(anchor, dtype=float, copy=True)
    desired = np.asarray(desired, dtype=float)
    boxes = np.asarray(bounds, dtype=float).reshape(-1, 2, 3)
    lower, upper = boxes[:, 0] - clearance, boxes[:, 1] + clearance
    terrain_pad = clearance + 0.10
    contact_gap = 0.003

    def free(p):
        return (p[1] >= terrain_height(p[0], p[2]) + terrain_pad
                and not np.any(np.all((p >= lower) & (p <= upper), axis=1)))

    def sweep(start, end):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            return start, None
        hits, entry, enter_axis = _box_intersections(start, delta, lower, upper)
        stop = 1.0
        normal = None
        if np.any(hits):
            first = int(np.argmin(np.where(hits, entry, np.inf)))
            axis = int(np.argmax(enter_axis[first]))
            normal = np.zeros(3)
            normal[axis] = -np.sign(delta[axis])
            # Keep a small wall-normal gap even at glancing angles.
            stop = max(0.0, entry[first] - contact_gap / abs(delta[axis]))

        # Terrain is a heightfield, so test the entire arm instead of only its tip.
        steps = max(1, math.ceil(length * stop / 0.08))
        ts = np.linspace(0.0, stop, steps + 1)
        points = start + ts[:, None] * delta
        blocked = points[:, 1] < terrain_height(points[:, 0], points[:, 2]) + terrain_pad
        if np.any(blocked):
            first = int(np.argmax(blocked))
            lo, hi = ts[max(0, first - 1)], ts[first]
            for _ in range(8):
                mid = (lo + hi) * 0.5
                x, y, z = start + mid * delta
                if y >= terrain_height(x, z) + terrain_pad:
                    lo = mid
                else:
                    hi = mid
            stop = max(0.0, lo - contact_gap / length)
            x, _, z = start + stop * delta
            eps = 0.04
            dx = (terrain_height(x + eps, z) - terrain_height(x - eps, z)) / (2 * eps)
            dz = (terrain_height(x, z + eps) - terrain_height(x, z - eps)) / (2 * eps)
            gradient = np.array((dx, dz))
            direction = delta[[0, 2]]
            horizontal = np.linalg.norm(direction)
            if horizontal > 1e-9:
                direction /= horizontal
                ahead = terrain_height(x + eps * direction[0], z + eps * direction[1])
                forward_slope = (ahead - terrain_height(x, z)) / eps
                # At a terrain kink the central gradient straddles both slopes.
                # Use the slope in the direction the camera is actually moving.
                gradient += (forward_slope - gradient @ direction) * direction
            normal = np.array((-gradient[0], 1.0, -gradient[1]))
            normal /= np.linalg.norm(normal)
        return start + stop * delta, normal

    def slide(start, end):
        remaining = end - start
        distance = np.linalg.norm(remaining)
        if max_step is not None and distance > max_step:
            remaining *= max_step / distance
        for _ in range(4):
            goal = start + remaining
            start, normal = sweep(start, goal)
            if normal is None:
                break
            remaining = goal - start
            into_surface = min(0.0, float(remaining @ normal))
            remaining -= into_surface * normal
            if np.linalg.norm(remaining) < 1e-6:
                break
        return start

    if previous is not None:
        previous = np.asarray(previous, dtype=float)
    previous_free = previous is not None and free(previous)

    anchor[1] = max(anchor[1], terrain_height(anchor[0], anchor[2]) + terrain_pad + 0.003)
    if not free(anchor):
        # An edited mesh or moving door may overlap the character this frame.
        # Pick the closest open position along the six axis directions.
        candidates = []
        for axis in range(3):
            other = np.arange(3) != axis
            nearby = np.all((anchor[other] >= lower[:, other]) & (anchor[other] <= upper[:, other]), axis=1)
            for side, faces in ((-1, lower), (1, upper)):
                limits = faces[nearby, axis] + side * contact_gap
                limits = limits[(limits - anchor[axis]) * side > 0]
                for limit in np.sort(limits * side) * side:
                    candidate = anchor.copy()
                    candidate[axis] = limit
                    if free(candidate):
                        candidates.append(candidate)
                        break
        if previous_free:
            # Keep the previous side of the surface when the pivot is too close.
            # Sliding toward the desired pose preserves its tangential movement.
            return slide(previous, desired)
        reference = previous if previous is not None else desired
        anchor = min(candidates, key=lambda p: np.linalg.norm(p - reference))

    target, _ = sweep(anchor, desired)
    if previous_free:
        reached = slide(previous, target)
        if np.linalg.norm(reached - previous) < 0.01 and np.linalg.norm(target - previous) > 0.04:
            # At a corner, approach the pivot and swing out from its clear side.
            pivot_path = slide(previous, anchor)
            if np.linalg.norm(pivot_path - anchor) < np.linalg.norm(previous - anchor):
                return pivot_path
        return reached
    return target
