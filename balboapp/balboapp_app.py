import numpy as np
import slangpy as spy
import buffer
import window
import device
from . import bvh

width = 800
height = 600

# ---------------------------------------------------------------------------
# Default look (BotW-inspired toon palette, linear RGB)
# ---------------------------------------------------------------------------
DEFAULT_SUN = {
    # Same direction as the light in hw4_viewer.slang
    "direction": (0.4, 0.8, -0.6),
    "color": (1.0, 0.96, 0.88),
}
DEFAULT_STYLE = {
    "shadow_tint": (0.36, 0.42, 0.70),  # bluish shadows
    "rim_color": (1.0, 0.82, 0.55),  # warm rim light
    "terminator": 0.05,
    "softness": 0.03,
    "rim_strength": 0.35,
    "outline_darkness": 0.25,
    "depth_threshold": 0.08,
    "normal_threshold": 1.2,
    "max_depth": 2,
}
DEFAULT_SKY = {
    "zenith": (0.18, 0.45, 0.85),
    "mid": (0.50, 0.72, 0.92),
    "horizon": (0.85, 0.86, 0.78),
    "ground": (0.35, 0.40, 0.30),
    "haze_density": 0.012,
}
DEFAULT_MATERIALS = {
    "cloth": {"albedo": (0.08, 0.50, 0.55), "specular": 0.25, "shininess": 0.993},
    "rope": {"albedo": (0.40, 0.22, 0.08), "specular": 0.0},
    "particles": {"albedo": (0.85, 0.06, 0.05)},
    # Flat planes would show the hard specular as a huge ellipse
    "planes": {"albedo": (0.16, 0.36, 0.08), "specular": 0.0, "rim": 0.0},
    "spheres": {"albedo": (0.50, 0.30, 0.26)},
    "mesh": {"albedo": (0.42, 0.34, 0.27)},
}


def make_material(desc):
    mirror = desc.get("mirror", 0.0)
    if np.isscalar(mirror):
        mirror = (mirror, mirror, mirror)
    return {
        "albedo": np.asarray(desc.get("albedo", (0.7, 0.7, 0.7)), dtype=np.float32),
        "Kr": np.asarray(mirror, dtype=np.float32),
        "specular": float(desc.get("specular", 0.3)),
        "shininess": float(desc.get("shininess", 0.985)),
        "rim": float(desc.get("rim", 1.0)),
    }


def get_material_desc(scene_materials, key, index=None):
    desc = dict(DEFAULT_MATERIALS[key])
    m = scene_materials.get(key, None)
    if m is None:
        return desc
    if isinstance(m, (list, tuple)):
        # Per collider list (for planes & spheres)
        if index is not None and index < len(m):
            desc.update(m[index])
    else:
        desc.update(m)
    return desc


def icosphere():
    # Subdivided icosahedron (42 vertices, 80 triangles)
    t = (1.0 + 5.0**0.5) / 2.0
    verts = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    cache = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = verts[a] + verts[b]
            verts.append(m / np.linalg.norm(m))
            cache[key] = len(verts) - 1
        return cache[key]

    new_faces = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return (np.array(verts, dtype=np.float32), np.array(new_faces, dtype=np.uint32))


def make_static_geometry(
    planes,
    spheres,
    collision_mesh,
    scene_materials,
    plane_size=100.0,
    sphere_stacks=24,
    sphere_slices=48,
):
    """
    Triangulate all colliders (like make_collider_mesh in hw4_app.py),
    but with an index buffer, per-triangle material & object ids.
    Returns vertices, normals, triangles, tri_info, materials.
    """
    vertices, normals, triangles, tri_info, materials = [], [], [], [], []
    object_id = 1  # 0 is the sky

    def add(vs, ns, tris, material):
        base = sum(len(v) for v in vertices)
        vertices.append(np.asarray(vs, dtype=np.float32).reshape(-1, 3))
        normals.append(np.asarray(ns, dtype=np.float32).reshape(-1, 3))
        tris = np.asarray(tris, dtype=np.uint32).reshape(-1, 3) + base
        triangles.append(tris)
        tri_info.append(
            np.tile(np.array([material, object_id], dtype=np.uint32), (len(tris), 1))
        )

    if planes is not None:
        for i, plane in enumerate(planes):
            n = np.asarray(plane[:3], dtype=np.float32)
            d = float(plane[3])
            length = np.linalg.norm(n)
            center = n * (d / (length * length))
            n = n / length
            tmp = (
                np.array([1.0, 0.0, 0.0], dtype=np.float32)
                if abs(n[1]) > 0.9
                else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            )
            u = np.cross(tmp, n)
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            quad = [
                center - plane_size * u - plane_size * v,
                center + plane_size * u - plane_size * v,
                center + plane_size * u + plane_size * v,
                center - plane_size * u + plane_size * v,
            ]
            materials.append(
                make_material(get_material_desc(scene_materials, "planes", i))
            )
            add(quad, [n] * 4, [(0, 1, 2), (0, 2, 3)], len(materials) - 1)
            object_id += 1

    if spheres is not None:
        for i, sphere in enumerate(spheres):
            center = np.asarray(sphere[:3], dtype=np.float32)
            radius = float(sphere[3])
            vs, ns, tris = [], [], []
            for y in range(sphere_stacks + 1):
                theta = np.pi * y / sphere_stacks
                for x in range(sphere_slices + 1):
                    phi = 2.0 * np.pi * x / sphere_slices
                    nn = np.array(
                        [
                            np.sin(theta) * np.cos(phi),
                            np.cos(theta),
                            np.sin(theta) * np.sin(phi),
                        ]
                    )
                    vs.append(center + radius * nn)
                    ns.append(nn)
            row = sphere_slices + 1
            for y in range(sphere_stacks):
                for x in range(sphere_slices):
                    i0 = y * row + x
                    tris.append((i0, i0 + 1, i0 + row + 1))
                    tris.append((i0, i0 + row + 1, i0 + row))
            materials.append(
                make_material(get_material_desc(scene_materials, "spheres", i))
            )
            add(vs, ns, tris, len(materials) - 1)
            object_id += 1

    if collision_mesh is not None:
        mesh_tris = np.asarray(collision_mesh["triangles"])
        # Optional: collision_mesh['triangle_materials'] indexes into the
        # list materials['mesh'], so one collision mesh can have several parts
        groups = np.asarray(
            collision_mesh.get(
                "triangle_materials", np.zeros(len(mesh_tris), dtype=np.int64)
            )
        )
        for g in np.unique(groups):
            materials.append(
                make_material(get_material_desc(scene_materials, "mesh", int(g)))
            )
            add(
                collision_mesh["vertices"],
                collision_mesh["vertex_normals"],
                mesh_tris[groups == g],
                len(materials) - 1,
            )
            object_id += 1

    if len(vertices) == 0:
        return None, materials, object_id
    return (
        (
            np.concatenate(vertices),
            np.concatenate(normals),
            np.concatenate(triangles),
            np.concatenate(tri_info),
        ),
        materials,
        object_id,
    )


def build_csr_vertex_triangles(num_vertices, triangles):
    # For every vertex, list the triangles that touch it
    counts = np.zeros(num_vertices + 1, dtype=np.uint32)
    for tri in triangles:
        for v in tri:
            counts[v + 1] += 1
    row_ptr = np.cumsum(counts).astype(np.uint32)
    fill = row_ptr[:-1].copy()
    tris = np.zeros(int(row_ptr[-1]), dtype=np.uint32)
    for t, tri in enumerate(triangles):
        for v in tri:
            tris[fill[v]] = t
            fill[v] += 1
    return row_ptr, tris


class BalboaApp:
    def __init__(self, scene):
        """
        Same scene dictionary as HW4App (see hw4/hw4_app.py), plus optional:
        sun -- {'direction': (x, y, z) towards the sun, 'color': (r, g, b)}
        lights -- list of {'position': (x, y, z), 'intensity': (r, g, b)} (HW3 style)
        materials -- {'cloth': {...}, 'rope': {...}, 'particles': {...},
                      'planes': [{...}, ...], 'spheres': [{...}, ...], 'mesh': {...}}
                     each material is {'albedo': (r, g, b), 'mirror': Kr,
                                       'specular': s, 'shininess': cos, 'rim': r}
        sky -- {'zenith', 'mid', 'horizon', 'ground', 'haze_density'}
        style -- overrides of DEFAULT_STYLE (bands, rim, outlines, max_depth)
        particle_radius, rope_radius -- world space radii (default 0.02, 0.012)
        fov_x -- horizontal field of view in degrees (default matches HW4)
        """
        self.device = spy.create_device()
        self.scene = scene

        # ---------------- Simulation state (same as HW4App) ----------------
        host_positions = np.ascontiguousarray(scene["positions"], dtype=np.float32)
        self.num_particles = len(host_positions)
        self.positions = buffer.structured_typed_buffer_from_numpy(
            self.device, host_positions, "float3"
        )
        host_velocities = np.ascontiguousarray(
            scene.get("velocities", np.zeros_like(host_positions)), dtype=np.float32
        )
        self.velocities = buffer.structured_typed_buffer_from_numpy(
            self.device, host_velocities, "float3"
        )
        host_inv_masses = np.ascontiguousarray(
            scene.get("inv_masses", np.ones(self.num_particles)), dtype=np.float32
        )
        self.inv_masses = buffer.structured_typed_buffer_from_numpy(
            self.device, host_inv_masses, "float"
        )

        host_planes = None
        self.num_planes = 0
        self.planes = buffer.structured_typed_buffer_from_numpy(
            self.device, np.zeros((0, 4), dtype=np.float32), "float4"
        )
        if "planes" in scene:
            host_planes = np.ascontiguousarray(scene["planes"], dtype=np.float32)
            self.num_planes = len(host_planes)
            self.planes = buffer.structured_typed_buffer_from_numpy(
                self.device, host_planes, "float4"
            )
        host_spheres = None
        self.num_spheres = 0
        self.spheres = buffer.structured_typed_buffer_from_numpy(
            self.device, np.zeros((0, 4), dtype=np.float32), "float4"
        )
        if "spheres" in scene:
            host_spheres = np.ascontiguousarray(scene["spheres"], dtype=np.float32)
            self.num_spheres = len(host_spheres)
            self.spheres = buffer.structured_typed_buffer_from_numpy(
                self.device, host_spheres, "float4"
            )

        # ---------------- Shaders ----------------
        geo = "balboapp/balboapp_geometry.slang"
        self.update_cloth_shader = device.load_compute_shader(
            self.device, geo, "update_cloth"
        )
        self.update_spheres_shader = device.load_compute_shader(
            self.device, geo, "update_spheres"
        )
        self.update_tubes_shader = device.load_compute_shader(
            self.device, geo, "update_tubes"
        )
        self.refit_shader = device.load_compute_shader(self.device, geo, "refit_bvh")
        self.raytrace_shader = device.load_compute_shader(
            self.device, "balboapp/balboapp_raytrace.slang"
        )
        self.outline_shader = device.load_compute_shader(
            self.device, "balboapp/balboapp_outline.slang"
        )
        module = self.raytrace_shader.module

        scene_materials = scene.get("materials", {})

        # ---------------- Static colliders -> triangles + BVH ----------------
        static, materials, next_object_id = make_static_geometry(
            host_planes,
            host_spheres,
            scene.get("collision_mesh", None),
            scene_materials,
        )
        if static is not None:
            s_vertices, s_normals, s_triangles, s_info = static
            s_nodes = []
            s_triangles, order = bvh.build_bvh(s_vertices, s_triangles, s_nodes)
            s_info = s_info[order]
            self.num_static_nodes = len(s_nodes)
        else:
            s_vertices = np.zeros((1, 3), dtype=np.float32)
            s_normals = np.zeros((1, 3), dtype=np.float32)
            s_triangles = np.zeros((1, 3), dtype=np.uint32)
            s_info = np.zeros((1, 2), dtype=np.uint32)
            s_nodes = []
            self.num_static_nodes = 0
        self.static_vertices = buffer.structured_typed_buffer_from_numpy(
            self.device, s_vertices, "float3"
        )
        self.static_normals = buffer.structured_typed_buffer_from_numpy(
            self.device, s_normals, "float3"
        )
        self.static_triangles = buffer.structured_typed_buffer_from_numpy(
            self.device, s_triangles, "uint3"
        )
        self.static_tri_info = buffer.structured_typed_buffer_from_numpy(
            self.device, s_info, "uint2"
        )
        self.static_bvh = buffer.create_structured_buffer(
            self.device, module.BVHNode, s_nodes
        )

        # ---------------- Dynamic geometry layout ----------------
        # [cloth vertices (= particles)] [sphere instances] [rope tubes]
        d_triangles, d_info = [], []
        num_dyn_vertices = 0

        def add_dyn_triangles(tris, material, object_ids):
            d_triangles.append(np.asarray(tris, dtype=np.uint32).reshape(-1, 3))
            d_info.append(
                np.stack(
                    [
                        np.full(len(object_ids), material, dtype=np.uint32),
                        np.asarray(object_ids, dtype=np.uint32),
                    ],
                    axis=1,
                )
            )

        # Cloth
        self.num_cloth_triangles = 0
        self.has_cloth = "triangles" in scene
        if self.has_cloth:
            cloth_tris = np.ascontiguousarray(scene["triangles"], dtype=np.uint32)
            self.num_cloth_triangles = len(cloth_tris)
            self.cloth_triangles = buffer.structured_typed_buffer_from_numpy(
                self.device, cloth_tris, "uint3"
            )
            grid = scene.get("cloth_grid_size", None)
            self.cloth_grid = (0, 0) if grid is None else (int(grid[0]), int(grid[1]))
            row_ptr, vtx_tris = build_csr_vertex_triangles(
                self.num_particles, cloth_tris
            )
            self.vtx_row_ptr = buffer.structured_typed_buffer_from_numpy(
                self.device, row_ptr, "uint"
            )
            self.vtx_tris = buffer.structured_typed_buffer_from_numpy(
                self.device, vtx_tris, "uint"
            )
            materials.append(make_material(get_material_desc(scene_materials, "cloth")))
            add_dyn_triangles(
                cloth_tris, len(materials) - 1, np.full(len(cloth_tris), next_object_id)
            )
            next_object_id += 1
            num_dyn_vertices = self.num_particles

        # Spheres: one per particle (show_particles) + rope joints
        ico_v, ico_t = icosphere()
        self.verts_per_sphere = len(ico_v)
        sphere_particle, sphere_radius = [], []
        particle_radius = float(scene.get("particle_radius", 0.02))
        rope_radius = float(scene.get("rope_radius", 0.012))
        self.sphere_vertex_offset = num_dyn_vertices
        # show_particles: True for every particle (as in HW4), or a list of
        # particle indices to draw only some of them (e.g. a jellyfish's eyes)
        show = scene.get("show_particles", False)
        if isinstance(show, (bool, np.bool_)):
            shown = range(self.num_particles) if show else []
        else:
            shown = [int(i) for i in show]
        if len(shown) > 0:
            materials.append(
                make_material(get_material_desc(scene_materials, "particles"))
            )
            mat = len(materials) - 1
            for i in shown:
                base = num_dyn_vertices + len(sphere_particle) * len(ico_v)
                add_dyn_triangles(
                    ico_t + base, mat, np.full(len(ico_t), next_object_id)
                )
                next_object_id += 1
                sphere_particle.append(i)
                sphere_radius.append(particle_radius)

        self.num_edges = 0
        host_edges = None
        if "edges" in scene and len(scene["edges"]) > 0:
            host_edges = np.ascontiguousarray(scene["edges"], dtype=np.uint32)
            self.num_edges = len(host_edges)
            materials.append(make_material(get_material_desc(scene_materials, "rope")))
            rope_material = len(materials) - 1
            rope_object = next_object_id
            next_object_id += 1
            # Joint spheres hide the gaps between tube segments
            for i in np.unique(host_edges):
                base = num_dyn_vertices + len(sphere_particle) * len(ico_v)
                add_dyn_triangles(
                    ico_t + base, rope_material, np.full(len(ico_t), rope_object)
                )
                sphere_particle.append(int(i))
                sphere_radius.append(rope_radius)

        self.num_sphere_instances = len(sphere_particle)
        num_dyn_vertices += self.num_sphere_instances * len(ico_v)
        self.sphere_template = buffer.structured_typed_buffer_from_numpy(
            self.device, ico_v, "float3"
        )
        self.sphere_particle = buffer.structured_typed_buffer_from_numpy(
            self.device, np.asarray(sphere_particle, dtype=np.uint32), "uint"
        )
        self.sphere_radius = buffer.structured_typed_buffer_from_numpy(
            self.device, np.asarray(sphere_radius, dtype=np.float32), "float"
        )

        # Rope tubes
        self.tube_sides = 6
        self.rope_radius = rope_radius
        self.tube_vertex_offset = num_dyn_vertices
        if self.num_edges > 0:
            s = self.tube_sides
            self.edges = buffer.structured_typed_buffer_from_numpy(
                self.device, host_edges, "uint2"
            )
            tube_tris = []
            for j in range(s):
                j1 = (j + 1) % s
                tube_tris += [(j, j1, s + j1), (j, s + j1, s + j)]
            tube_tris = np.array(tube_tris, dtype=np.uint32)
            all_tris = (
                tube_tris[None, :, :]
                + (
                    num_dyn_vertices
                    + 2 * s * np.arange(self.num_edges, dtype=np.uint32)
                )[:, None, None]
            )
            add_dyn_triangles(
                all_tris.reshape(-1, 3),
                rope_material,
                np.full(len(tube_tris) * self.num_edges, rope_object),
            )
            num_dyn_vertices += 2 * s * self.num_edges
        else:
            self.edges = buffer.structured_typed_buffer_from_numpy(
                self.device, np.zeros((0, 2), dtype=np.uint32), "uint2"
            )

        self.num_dyn_vertices = num_dyn_vertices
        self.dyn_vertices = buffer.structured_typed_buffer_from_numpy(
            self.device,
            np.zeros((max(num_dyn_vertices, 1), 3), dtype=np.float32),
            "float3",
        )
        self.dyn_normals = buffer.structured_typed_buffer_from_numpy(
            self.device,
            np.zeros((max(num_dyn_vertices, 1), 3), dtype=np.float32),
            "float3",
        )
        if not self.has_cloth:
            # Dummy bindings
            self.cloth_triangles = self.dyn_dummy_uint3 = (
                buffer.structured_typed_buffer_from_numpy(
                    self.device, np.zeros((1, 3), dtype=np.uint32), "uint3"
                )
            )
            self.vtx_row_ptr = self.vtx_tris = (
                buffer.structured_typed_buffer_from_numpy(
                    self.device, np.zeros(1, dtype=np.uint32), "uint"
                )
            )
            self.cloth_grid = (0, 0)

        # Materials
        self.materials = buffer.create_structured_buffer(
            self.device, module.Material, materials
        )

        # Build the dynamic BVH topology once from the initial geometry
        self.num_dyn_nodes = 0
        if len(d_triangles) > 0:
            d_triangles = np.concatenate(d_triangles)
            d_info = np.concatenate(d_info)
            command_encoder = self.device.create_command_encoder()
            self.update_geometry(command_encoder)
            self.device.wait_for_submit(
                self.device.submit_command_buffer(command_encoder.finish())
            )
            # float3 structured buffers may be padded (e.g. 16 byte stride on Metal)
            raw = self.dyn_vertices.to_numpy().view(np.float32)
            stride = len(raw) // max(num_dyn_vertices, 1)
            init_vertices = raw.reshape(-1, stride)[:, :3]
            d_nodes, depths = [], []
            d_triangles, order = bvh.build_bvh(
                init_vertices[:num_dyn_vertices], d_triangles, d_nodes, depths
            )
            d_info = d_info[order]
            self.num_dyn_nodes = len(d_nodes)
            # Group nodes by level, deepest first, for the bottom-up refit
            depths = np.asarray(depths)
            self.levels = []
            level_nodes = []
            for level in range(depths.max(), -1, -1):
                ids = np.nonzero(depths == level)[0].astype(np.uint32)
                self.levels.append((len(level_nodes), len(ids)))
                level_nodes.extend(ids.tolist())
            self.level_nodes = buffer.structured_typed_buffer_from_numpy(
                self.device, np.asarray(level_nodes, dtype=np.uint32), "uint"
            )
        else:
            d_triangles = np.zeros((1, 3), dtype=np.uint32)
            d_info = np.zeros((1, 2), dtype=np.uint32)
            d_nodes = []
            self.levels = []
        self.dyn_triangles = buffer.structured_typed_buffer_from_numpy(
            self.device, d_triangles, "uint3"
        )
        self.dyn_tri_info = buffer.structured_typed_buffer_from_numpy(
            self.device, d_info, "uint2"
        )
        self.dyn_bvh = buffer.create_structured_buffer(
            self.device, module.BVHNode, d_nodes
        )

        # ---------------- Lights, sky, style ----------------
        sun = dict(DEFAULT_SUN)
        sun.update(scene.get("sun", {}))
        sky = dict(DEFAULT_SKY)
        sky.update(scene.get("sky", {}))
        self.style = dict(DEFAULT_STYLE)
        self.style.update(scene.get("style", {}))
        sun_dir = np.asarray(sun["direction"], dtype=np.float32)
        sun_dir /= np.linalg.norm(sun_dir)
        lights = scene.get("lights", [])
        self.lights = buffer.create_structured_buffer(
            self.device,
            module.PointLight,
            [
                {
                    "position": np.asarray(l["position"], dtype=np.float32),
                    "intensity": np.asarray(l["intensity"], dtype=np.float32),
                }
                for l in lights
            ],
        )
        f3 = lambda x: spy.float3(*[float(v) for v in x])
        self.haze_density = float(sky["haze_density"])
        self.params = {
            "sun_dir": f3(sun_dir),
            "sun_color": f3(sun["color"]),
            "shadow_tint": f3(self.style["shadow_tint"]),
            "rim_color": f3(self.style["rim_color"]),
            "sky_zenith": f3(sky["zenith"]),
            "sky_mid": f3(sky["mid"]),
            "sky_horizon": f3(sky["horizon"]),
            "ground_color": f3(sky["ground"]),
            "terminator": float(self.style["terminator"]),
            "softness": float(self.style["softness"]),
            "rim_strength": float(self.style["rim_strength"]),
            "haze_density": self.haze_density,
            "max_depth": int(self.style["max_depth"]),
            "num_lights": len(lights),
        }

        # ---------------- Camera (HW3 model, HW4 keys) ----------------
        cam_pos = np.array(scene.get("cam_pos", (0, 0, 0)), dtype=np.float32)
        cam_target = np.array(scene.get("cam_target", (0, 0, -1)), dtype=np.float32)
        cam_up = np.array(scene.get("cam_up", (0, 1, 0)), dtype=np.float32)
        z = cam_pos - cam_target
        z /= np.linalg.norm(z)
        x = np.cross(cam_up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        cam_to_world = np.eye(4, dtype=np.float32)
        cam_to_world[:3, 0] = x
        cam_to_world[:3, 1] = y
        cam_to_world[:3, 2] = z
        cam_to_world[:3, 3] = cam_pos
        # HW4 uses a projection with tan(fov_y / 2) = 0.6
        default_fov_x = np.degrees(2.0 * np.arctan(0.6 * width / height))
        self.camera = {
            "cam_to_world": cam_to_world,
            "fov_x": float(scene.get("fov_x", default_fov_x)),
        }

        # ---------------- Images ----------------
        self.hdr_image = buffer.create_texture_2d(self.device, width, height)
        self.normal_depth_image = buffer.create_texture_2d(self.device, width, height)
        self.albedo_id_image = buffer.create_texture_2d(self.device, width, height)
        self.color_image = buffer.create_texture_2d(self.device, width, height)

    def update_geometry(self, command_encoder):
        # Particles -> triangles
        if self.has_cloth:
            self.update_cloth_shader.kernel.dispatch(
                thread_count=[self.num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=self.positions,
                cloth_triangles=self.cloth_triangles,
                vtx_row_ptr=self.vtx_row_ptr,
                vtx_tris=self.vtx_tris,
                dyn_vertices=self.dyn_vertices,
                dyn_normals=self.dyn_normals,
                num_particles=self.num_particles,
                cloth_grid_width=self.cloth_grid[0],
                cloth_grid_height=self.cloth_grid[1],
            )
        if self.num_sphere_instances > 0:
            self.update_spheres_shader.kernel.dispatch(
                thread_count=[self.num_sphere_instances * self.verts_per_sphere, 1, 1],
                command_encoder=command_encoder,
                positions=self.positions,
                sphere_particle=self.sphere_particle,
                sphere_radius=self.sphere_radius,
                sphere_template=self.sphere_template,
                dyn_vertices=self.dyn_vertices,
                dyn_normals=self.dyn_normals,
                num_spheres=self.num_sphere_instances,
                verts_per_sphere=self.verts_per_sphere,
                vertex_offset=self.sphere_vertex_offset,
            )
        if self.num_edges > 0:
            self.update_tubes_shader.kernel.dispatch(
                thread_count=[self.num_edges * 2 * self.tube_sides, 1, 1],
                command_encoder=command_encoder,
                positions=self.positions,
                edges=self.edges,
                dyn_vertices=self.dyn_vertices,
                dyn_normals=self.dyn_normals,
                num_edges=self.num_edges,
                sides=self.tube_sides,
                radius=self.rope_radius,
                vertex_offset=self.tube_vertex_offset,
            )
        command_encoder.global_barrier()

    def refit(self, command_encoder):
        for offset, count in self.levels:
            self.refit_shader.kernel.dispatch(
                thread_count=[count, 1, 1],
                command_encoder=command_encoder,
                bvh_nodes=self.dyn_bvh,
                level_nodes=self.level_nodes,
                dyn_vertices=self.dyn_vertices,
                dyn_triangles=self.dyn_triangles,
                level_offset=offset,
                level_count=count,
            )
            command_encoder.global_barrier()

    def draw(self, command_encoder):
        if self.num_dyn_nodes > 0:
            self.update_geometry(command_encoder)
            self.refit(command_encoder)

        self.raytrace_shader.kernel.dispatch(
            thread_count=[width, height, 1],
            command_encoder=command_encoder,
            camera=self.camera,
            params=self.params,
            static_vertices=self.static_vertices,
            static_normals=self.static_normals,
            static_triangles=self.static_triangles,
            static_tri_info=self.static_tri_info,
            static_bvh=self.static_bvh,
            num_static_nodes=self.num_static_nodes,
            dyn_vertices=self.dyn_vertices,
            dyn_normals=self.dyn_normals,
            dyn_triangles=self.dyn_triangles,
            dyn_tri_info=self.dyn_tri_info,
            dyn_bvh=self.dyn_bvh,
            num_dyn_nodes=self.num_dyn_nodes,
            materials=self.materials,
            lights=self.lights,
            color_image=self.hdr_image,
            normal_depth_image=self.normal_depth_image,
            albedo_id_image=self.albedo_id_image,
        )
        command_encoder.global_barrier()

        self.outline_shader.kernel.dispatch(
            thread_count=[width, height, 1],
            command_encoder=command_encoder,
            color_image=self.hdr_image,
            normal_depth_image=self.normal_depth_image,
            albedo_id_image=self.albedo_id_image,
            output=self.color_image,
            depth_threshold=float(self.style["depth_threshold"]),
            normal_threshold=float(self.style["normal_threshold"]),
            outline_darkness=float(self.style["outline_darkness"]),
            haze_density=self.haze_density,
        )

    def run(self, step=None):
        # Same controls as HW4: press space to start/pause the simulation
        running = False
        viewer = window.App(self.device, self.color_image)

        def on_keyboard_event(event):
            nonlocal running
            if event.key == spy.KeyCode.space and event.is_key_press():
                running = not running

        viewer.window.on_keyboard_event = on_keyboard_event

        def render(command_encoder, vars, img):
            if running and step is not None:
                step(command_encoder)
                command_encoder.global_barrier()
            self.draw(command_encoder)

        viewer.run({}, render)
