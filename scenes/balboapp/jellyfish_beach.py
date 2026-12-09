# A soft jellyfish (a mass-spring dome bell + rope tentacles) washes up on a
# sunny beach, lands next to a rock and flops onto the sand.
# The bell, eyes and tentacle colors follow the HW1 2D design.
# uv run python main.py pp_6 scenes/balboapp/jellyfish_beach.py
# uv run python main.py pp_6 scenes/balboapp/jellyfish_beach.py -output videos/balboapp_jellyfish_beach.mp4 -duration 7

import numpy as np
from scenes.hw4.cloth_low_poly_rock import make_rock


# ---------------------------------------------------------------------------
# Jellyfish
# ---------------------------------------------------------------------------
def make_bell(center, radius, height, rings, segments):
    # A dome: apex + `rings` rings of `segments` vertices.
    # The ratio height / radius matches the HW1 ellipse (70 / 95).
    positions = [center + np.array([0.0, height, 0.0])]
    for r in range(1, rings + 1):
        theta = (np.pi / 2) * 0.92 * r / rings  # stop a bit above the equator
        for s in range(segments):
            phi = 2.0 * np.pi * s / segments
            positions.append(
                center
                + np.array(
                    [
                        radius * np.sin(theta) * np.cos(phi),
                        height * np.cos(theta),
                        radius * np.sin(theta) * np.sin(phi),
                    ]
                )
            )
    positions = np.array(positions, dtype=np.float32)

    def vid(r, s):
        return 0 if r == 0 else 1 + (r - 1) * segments + (s % segments)

    triangles = []
    for s in range(segments):
        triangles.append((0, vid(1, s + 1), vid(1, s)))
    for r in range(1, rings):
        for s in range(segments):
            a, b = vid(r, s), vid(r, s + 1)
            c, d = vid(r + 1, s), vid(r + 1, s + 1)
            triangles += [(a, b, d), (a, d, c)]
    triangles = np.array(triangles, dtype=np.uint32)

    # Distance constraints: mesh edges + bending (skip one vertex) +
    # long "struts" (apex to rim, rim diameters) so the bell keeps some
    # of its shape but still squashes when it lands.
    edges = set()

    def add(i, j):
        if i != j:
            edges.add((min(i, j), max(i, j)))

    for a, b, c in triangles:
        add(a, b), add(b, c), add(c, a)
    for r in range(1, rings + 1):
        for s in range(segments):
            add(vid(r, s), vid(r, s + 2))
            if r + 2 <= rings:
                add(vid(r, s), vid(r + 2, s))
            if r == rings or r == rings // 2:
                add(vid(r, s), vid(r, s + segments // 2))
    for s in range(segments):
        add(0, vid(rings, s))
    edges = np.array(sorted(edges), dtype=np.uint32)
    rim = [vid(rings, s) for s in range(segments)]
    return positions, triangles, edges, rim, vid


def make_tentacle(attach_pos, attach_id, start_id, length, segments, sway):
    # A rope hanging down from a rim vertex, with a slight S-curve
    # (like the quadratic Bezier tentacles in HW1).
    t = np.arange(1, segments + 1, dtype=np.float32) / segments
    positions = np.stack(
        [
            attach_pos[0] + sway[0] * np.sin(np.pi * t),
            attach_pos[1] - length * t,
            attach_pos[2] + sway[1] * np.sin(np.pi * t),
        ],
        axis=1,
    ).astype(np.float32)
    ids = [attach_id] + list(range(start_id, start_id + segments))
    edges = np.array(list(zip(ids[:-1], ids[1:])), dtype=np.uint32)
    return positions, edges


# ---------------------------------------------------------------------------
# Beach (static collision mesh): sea, foam and rocks
# ---------------------------------------------------------------------------
def shoreline(x):
    # Wavy water line, z as a function of x
    return 2.6 + 0.22 * np.sin(1.3 * x) + 0.1 * np.sin(3.1 * x + 1.0)


def make_strip(z_near, z_far, y, xs):
    # Triangle strip between two curves z_near(x), z_far(x) at height y
    vertices, triangles = [], []
    for x in xs:
        vertices.append((x, y, z_near(x)))
        vertices.append((x, y, z_far(x)))
    for i in range(len(xs) - 1):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        triangles += [(a, b, d), (a, d, c)]
    vertices = np.array(vertices, dtype=np.float32)
    normals = np.tile(np.array([0, 1, 0], dtype=np.float32), (len(vertices), 1))
    return vertices, normals, np.array(triangles, dtype=np.uint32)


def transform_rock(rock, scale, offset, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    v = rock["vertices"] * np.asarray(scale, dtype=np.float32)
    v = v @ R.T + np.asarray(offset, dtype=np.float32)
    # Non-uniform scale: transform normals by the inverse transpose
    n = (rock["vertex_normals"] / np.asarray(scale, dtype=np.float32)) @ R.T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return v.astype(np.float32), n.astype(np.float32), rock["triangles"]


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
        "vertices": np.concatenate(vertices),
        "vertex_normals": np.concatenate(normals),
        "triangles": np.concatenate(triangles).astype(np.uint32),
        "triangle_materials": np.concatenate(materials),
    }


def make_scene():
    # ---------------- Jellyfish ----------------
    rings, segments = 8, 24
    bell_center = np.array([0.0, 1.35, 0.3])
    bell_pos, bell_tris, bell_edges, rim, vid = make_bell(
        bell_center, radius=0.62, height=0.46, rings=rings, segments=segments
    )

    # Eyes: two bell vertices facing the camera (drawn as dark spheres)
    eyes = [vid(rings // 2 + 1, 19), vid(rings // 2 + 1, 21)]

    positions = [bell_pos]
    edges = [bell_edges]
    tentacle_edges = []
    next_id = len(bell_pos)
    tentacle_segments = 14
    for k, s in enumerate(range(0, segments, 4)):
        attach = rim[s]
        sway = 0.12 * np.array([np.cos(2.1 * k), np.sin(2.1 * k)])
        p, e = make_tentacle(
            bell_pos[attach],
            attach,
            next_id,
            length=1.0 + 0.12 * (k % 3),
            segments=tentacle_segments,
            sway=sway,
        )
        positions.append(p)
        tentacle_edges.append(e)
        next_id += len(p)
    positions = np.concatenate(positions).astype(np.float32)
    tentacle_edges = np.concatenate(tentacle_edges)
    constraint_edges = np.concatenate([bell_edges, tentacle_edges]).astype(np.uint32)
    rest_lengths = np.linalg.norm(
        positions[constraint_edges[:, 0]] - positions[constraint_edges[:, 1]], axis=1
    ).astype(np.float32)

    # Washed in by a wave: drifting towards the camera and to the side, slightly tumbling
    velocities = np.zeros_like(positions)
    velocities[:, 0] = -0.15
    velocities[:, 2] = -0.7
    velocities[:, 1] = 0.25 * (positions[:, 2] - bell_center[2])

    # ---------------- Beach ----------------
    rock = make_rock()
    xs = np.linspace(-150.0, 150.0, 1501)
    sea = make_strip(shoreline, lambda x: 100.0 + 0 * x, 0.012, xs)
    foam = make_strip(lambda x: shoreline(x) - 0.16, shoreline, 0.014, xs)
    wet_sand = make_strip(
        lambda x: shoreline(x) - 0.55, lambda x: shoreline(x) - 0.16, 0.004, xs
    )
    collision_mesh = merge_meshes(
        [
            (sea, 0),
            (foam, 1),
            (wet_sand, 2),
            (transform_rock(rock, (0.75, 0.55, 0.7), (-1.15, 0.0, -0.35), 0.4), 3),
            (transform_rock(rock, (0.35, 0.3, 0.4), (1.7, 0.0, 1.2), 1.3), 3),
        ]
    )

    return {
        "positions": positions,
        "velocities": velocities.astype(np.float32),
        "inv_masses": np.ones(len(positions), dtype=np.float32),
        "constraint_edges": constraint_edges,
        "rest_lengths": rest_lengths,
        # The bell is a (non-grid) triangle mesh: rendered with CSR normals
        "triangles": bell_tris,
        # Tentacles are rendered as tubes, eyes as two small spheres
        "edges": tentacle_edges,
        "rope_radius": 0.045,
        "show_particles": eyes,
        "particle_radius": 0.055,
        "collision_mesh": collision_mesh,
        "planes": np.array([[0, 1, 0, 0]], dtype=np.float32),  # sand
        "spheres": np.array(
            [
                [1.95, 0.32, 0.35, 0.32],  # beach ball
            ],
            dtype=np.float32,
        ),
        "collision_distance": 0.03,
        "contact_margin": 0.04,
        "static_friction": 0.6,
        "kinetic_friction": 0.4,
        "substeps": 8,
        "iterations": 20,
        # ---------------- balboa++ look ----------------
        "materials": {
            # Colors from the HW1 jellyfish (fill / eyes / tentacles)
            "cloth": {
                "albedo": (0.30, 0.68, 0.98),
                "specular": 0.7,
                "shininess": 0.975,
            },
            "particles": {
                "albedo": (0.02, 0.02, 0.06),
                "specular": 0.9,
                "shininess": 0.96,
            },
            "rope": {"albedo": (0.52, 0.88, 0.98), "specular": 0.3},
            "planes": [{"albedo": (0.80, 0.62, 0.36), "specular": 0.0, "rim": 0.0}],
            "spheres": [
                {"albedo": (0.95, 0.22, 0.12), "specular": 0.6, "shininess": 0.97}
            ],
            "mesh": [
                {
                    "albedo": (0.02, 0.32, 0.45),
                    "mirror": 0.35,
                    "specular": 0.8,
                    "shininess": 0.995,
                    "rim": 0.0,
                },  # sea
                {"albedo": (0.95, 0.97, 0.97), "specular": 0.0, "rim": 0.0},  # foam
                {"albedo": (0.52, 0.38, 0.22), "specular": 0.3, "rim": 0.0},  # wet sand
                {"albedo": (0.36, 0.33, 0.30), "specular": 0.1},  # rocks
            ],
        },
        "sun": {"direction": (0.45, 0.8, -0.4), "color": (1.0, 0.97, 0.9)},
        "sky": {
            "zenith": (0.05, 0.32, 0.85),
            "mid": (0.35, 0.68, 0.95),
            "horizon": (0.82, 0.92, 0.95),
            "ground": (0.10, 0.35, 0.50),
            "haze_density": 0.01,
        },
        "style": {
            "shadow_tint": (0.38, 0.48, 0.78),
            "rim_color": (1.0, 0.95, 0.80),
            "rim_strength": 0.5,
            "max_depth": 3,
            # Thick tentacles bend fast; don't outline their curvature
            "normal_threshold": 1.8,
        },
        "cam_pos": (1.9, 1.15, -3.0),
        "cam_target": (-0.15, 0.35, 0.3),
        "cam_up": (0.0, 1.0, 0.0),
    }
