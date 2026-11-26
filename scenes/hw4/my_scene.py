# uv run python main.py 4_5 scenes/hw4/my_scene.py
# uv run python main.py 4_5 scenes/hw4/my_scene.py --output outputs/hw_4_7.mp4 --duration 5 --fps 30

import numpy as np


def make_scene():
    center = np.array([0.0, 1.1, 0.0], dtype=np.float32)
    radius = 0.3
    stacks, slices = 6, 8
    tentacle_len = 14
    seg = 0.06

    positions = []
    edges = []

    # Head: a spherical shell of rings and a heavy core particle
    core = len(positions)
    positions.append(center)

    top = len(positions)
    positions.append(center + np.array([0.0, radius, 0.0]))
    rings = []
    for k in range(1, stacks):
        theta = np.pi * k / stacks
        ring = []
        for s in range(slices):
            phi = 2.0 * np.pi * s / slices
            ring.append(len(positions))
            positions.append(
                center
                + radius
                * np.array(
                    [
                        np.sin(theta) * np.cos(phi),
                        np.cos(theta),
                        np.sin(theta) * np.sin(phi),
                    ]
                )
            )
        rings.append(ring)
    bottom = len(positions)
    positions.append(center + np.array([0.0, -radius, 0.0]))

    for s in range(slices):
        edges.append((top, rings[0][s]))
        edges.append((bottom, rings[-1][s]))
    for k, ring in enumerate(rings):
        for s in range(slices):
            edges.append((ring[s], ring[(s + 1) % slices]))  # around
            edges.append((ring[s], ring[(s + 2) % slices]))  # bracing
            if k + 1 < len(rings):
                nxt = rings[k + 1]
                edges.append((ring[s], nxt[s]))  # down
                edges.append((ring[s], nxt[(s + 1) % slices]))  # shear
    # Core springs keep the head inflated
    for i in range(1, len(positions)):
        edges.append((core, i))

    # Tentacles: one rope hanging from each vertex of the lowest ring
    tentacles = []
    for s in range(slices):
        root = rings[-1][s]
        out = positions[root] - center
        out[1] = 0.0
        out /= np.linalg.norm(out)
        chain = [root]
        for j in range(tentacle_len):
            p = (
                positions[root]
                + np.array([0.0, -seg * (j + 1), 0.0])
                + out * 0.02 * (j + 1)
            )
            chain.append(len(positions))
            positions.append(p)
        for j in range(tentacle_len):
            edges.append((chain[j], chain[j + 1]))  # rope
        for j in range(tentacle_len - 1):
            edges.append((chain[j], chain[j + 2]))  # bending
        edges.append((bottom, chain[1]))  # anchor
        tentacles.append(chain)

    # a webbed "skirt" linking neighboring tentacles
    for s in range(slices):
        a, b = tentacles[s], tentacles[(s + 1) % slices]
        for j in (3, 6, 9):
            edges.append((a[j], b[j]))

    positions = np.array(positions, dtype=np.float32)
    edges = np.array(edges, dtype=np.uint32)
    rest_lengths = np.linalg.norm(
        positions[edges[:, 0]] - positions[edges[:, 1]], axis=1
    ).astype(np.float32)

    inv_masses = np.ones(len(positions), dtype=np.float32)
    inv_masses[core] = 0.2

    # Spin around the vertical axis and drift sideways
    omega = np.array([0.0, 4.0, 0.0], dtype=np.float32)
    velocities = np.cross(omega, positions - center) + np.array([0.6, 0.0, 0.2])
    velocities = velocities.astype(np.float32)

    return {
        "positions": positions,
        "velocities": velocities,
        "inv_masses": inv_masses,
        "edges": edges,  # for drawing
        "constraint_edges": edges,  # for simulation
        "rest_lengths": rest_lengths,
        "show_particles": True,
        "planes": np.array(
            [
                [0.0, 1.0, 0.0, -1.0],
            ],
            dtype=np.float32,
        ),
        "spheres": np.array(
            [
                [0.35, -0.6, 0.1, 0.4],
            ],
            dtype=np.float32,
        ),
        "collision_distance": 0.03,
        "contact_margin": 0.04,
        "static_friction": 0.5,
        "kinetic_friction": 0.3,
        "substeps": 6,
        "iterations": 30,
        "cam_pos": (1.8, 0.6, -2.4),
        "cam_target": (0.2, -0.2, 0.0),
        "cam_up": (0.0, 1.0, 0.0),
    }
