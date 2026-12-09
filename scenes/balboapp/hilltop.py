# balboa++ showcase: a banner tied between two wooden posts falls and
# drapes over a low-poly rock on a grassy hilltop at golden hour.
# A rope tied to the other post swings down and hangs next to it.
# uv run python main.py pp_6 scenes/balboapp/hilltop.py
# uv run python main.py pp_6 scenes/balboapp/hilltop.py -output videos/balboapp_hilltop.mp4 -duration 9

import numpy as np
from scenes.hw4.geometry import make_cloth_grid, make_cloth_constraints
from scenes.hw4.cloth_low_poly_rock import make_rock


def make_box(center, size):
    # Axis aligned box with flat shading (4 vertices per face)
    c = np.asarray(center, dtype=np.float32)
    h = np.asarray(size, dtype=np.float32) / 2
    vertices, normals, triangles = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3, dtype=np.float32)
            n[axis] = sign
            u = np.zeros(3, dtype=np.float32)
            v = np.zeros(3, dtype=np.float32)
            u[(axis + 1) % 3] = 1.0
            v[(axis + 2) % 3] = 1.0
            if sign < 0:
                u, v = v, u
            base = len(vertices)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vertices.append(c + h * (n + a * u + b * v))
                normals.append(n)
            triangles += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return (np.array(vertices, dtype=np.float32),
            np.array(normals, dtype=np.float32),
            np.array(triangles, dtype=np.uint32))


def merge_meshes(parts):
    vertices, normals, triangles, materials = [], [], [], []
    offset = 0
    for (v, n, t), m in parts:
        vertices.append(v)
        normals.append(n)
        triangles.append(t + offset)
        materials.append(np.full(len(t), m, dtype=np.int64))
        offset += len(v)
    return {
        'vertices': np.concatenate(vertices),
        'vertex_normals': np.concatenate(normals),
        'triangles': np.concatenate(triangles).astype(np.uint32),
        'triangle_materials': np.concatenate(materials),
    }


def make_scene():
    # ---------------- Static colliders ----------------
    rock = make_rock()
    post_x, post_z, post_h = 1.55, 1.38, 1.95
    post_size = (0.14, post_h, 0.14)
    collision_mesh = merge_meshes([
        ((rock['vertices'], rock['vertex_normals'], rock['triangles']), 0),
        (make_box((-post_x, post_h / 2, post_z), post_size), 1),
        (make_box((post_x, post_h / 2, post_z), post_size), 1),
    ])

    # ---------------- Banner (cloth) ----------------
    nx, ny = 41, 37
    sx, sy = 3.0, 2.6
    positions, triangles, dx, dy = make_cloth_grid(nx, ny, sx, sy)
    # Row 0 sits at z = +sy/2, right in front of the posts
    positions[:, 1] = post_h + 0.05
    positions[:, 2] += post_z - 0.1 - sy / 2
    cloth_edges, cloth_rest = make_cloth_constraints(nx, ny, dx, dy)
    inv_masses = np.ones(len(positions), dtype=np.float32)
    # Tie the two back corners to the posts
    inv_masses[0] = 0.0
    inv_masses[nx - 1] = 0.0
    # A gust of wind at the start (initial velocity only, the physics is HW4's)
    velocities = np.zeros_like(positions)
    velocities[:, 0] = 0.6
    velocities[:, 2] = -0.4
    velocities[0] = velocities[nx - 1] = 0.0

    # ---------------- Rope tied to the +x post ----------------
    segments = 22
    anchor = np.array([post_x + 0.1, post_h - 0.2, post_z], dtype=np.float32)
    rope_end = anchor + np.array([1.5, 0.1, -0.9], dtype=np.float32)
    t = np.linspace(0.0, 1.0, segments + 1, dtype=np.float32)[:, None]
    rope_positions = (1 - t) * anchor + t * rope_end
    start = len(positions)
    rope_ids = np.arange(start, start + segments + 1, dtype=np.uint32)
    rope_edges = np.stack([rope_ids[:-1], rope_ids[1:]], axis=1)
    rope_rest = np.full(segments, np.linalg.norm(rope_end - anchor) / segments,
                        dtype=np.float32)
    rope_inv_masses = np.ones(segments + 1, dtype=np.float32)
    rope_inv_masses[0] = 0.0

    positions = np.concatenate([positions, rope_positions]).astype(np.float32)
    velocities = np.concatenate([velocities, np.zeros_like(rope_positions)])
    inv_masses = np.concatenate([inv_masses, rope_inv_masses])

    return {
        'positions': positions,
        'velocities': velocities.astype(np.float32),
        'inv_masses': inv_masses,

        'constraint_edges': np.concatenate([cloth_edges, rope_edges]).astype(np.uint32),
        'rest_lengths': np.concatenate([cloth_rest, rope_rest]).astype(np.float32),

        'triangles': triangles,
        'cloth_grid_size': (nx, ny),
        'spacing': (dx, dy),
        # Rope segments to render as tubes
        'edges': rope_edges,
        'rope_radius': 0.018,

        'collision_mesh': collision_mesh,
        'planes': np.array([[0, 1, 0, 0]], dtype=np.float32),
        'spheres': np.array([
            [-2.3, 0.55, -0.5, 0.55],   # polished orb (mirror)
            [2.35, 0.42, -0.9, 0.42],   # mossy boulder
        ], dtype=np.float32),

        'collision_distance': 0.025,
        'contact_margin': 0.035,
        'static_friction': 0.5,
        'kinetic_friction': 0.3,
        'substeps': 8,
        'iterations': 12,

        # ---------------- balboa++ look ----------------
        'materials': {
            'cloth': {'albedo': (0.62, 0.07, 0.05), 'specular': 0.2, 'shininess': 0.995},
            'rope': {'albedo': (0.50, 0.33, 0.12)},
            'planes': [{'albedo': (0.15, 0.36, 0.07), 'specular': 0.0, 'rim': 0.0}],
            'spheres': [
                {'albedo': (0.55, 0.65, 0.75), 'mirror': 0.65, 'specular': 0.6},
                {'albedo': (0.22, 0.32, 0.12), 'specular': 0.1},
            ],
            'mesh': [
                {'albedo': (0.40, 0.38, 0.33), 'specular': 0.1},   # rock
                {'albedo': (0.30, 0.15, 0.05), 'specular': 0.0},   # wooden posts
            ],
        },
        'sun': {'direction': (-0.75, 0.42, -0.5), 'color': (1.0, 0.82, 0.58)},
        'sky': {
            'zenith': (0.16, 0.40, 0.82),
            'mid': (0.55, 0.70, 0.85),
            'horizon': (0.98, 0.80, 0.55),
            'ground': (0.30, 0.36, 0.22),
            'haze_density': 0.025,
        },
        'style': {
            'shadow_tint': (0.30, 0.36, 0.68),
            'rim_color': (1.0, 0.72, 0.42),
            'rim_strength': 0.45,
            'max_depth': 3,
        },

        'cam_pos': (3.4, 2.3, -4.6),
        'cam_target': (-0.1, 0.95, 0.1),
        'cam_up': (0.0, 1.0, 0.0),
    }
