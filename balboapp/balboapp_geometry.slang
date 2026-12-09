// turn the simulated particles into triangles every frame,
// and refit the dynamic BVH.
import balboapp_common;

// Cloth
[shader("compute")]
[numthreads(64, 1, 1)]
void update_cloth(uint tid : SV_DispatchThreadID,
                  StructuredBuffer<float3> positions,
                  StructuredBuffer<uint3> cloth_triangles,
                  StructuredBuffer<uint> vtx_row_ptr,
                  StructuredBuffer<uint> vtx_tris,
                  RWStructuredBuffer<float3> dyn_vertices,
                  RWStructuredBuffer<float3> dyn_normals,
                  uniform uint num_particles,
                  uniform int cloth_grid_width,
                  uniform int cloth_grid_height) {
    if (tid >= num_particles) {
        return;
    }
    float3 p = positions[tid];
    float3 n = float3(0.0);
    if (int(tid) < cloth_grid_width * cloth_grid_height) {
        // Same as cloth_vertex_main in hw4_viewer.slang
        int w = cloth_grid_width;
        int x = int(tid) % w;
        int y = int(tid) / w;
        int x0 = max(x - 1, 0);
        int x1 = min(x + 1, w - 1);
        int y0 = max(y - 1, 0);
        int y1 = min(y + 1, cloth_grid_height - 1);
        float3 dx = positions[y * w + x1] - positions[y * w + x0];
        float3 dy = positions[y1 * w + x] - positions[y0 * w + x];
        n = cross(dx, dy);
    } else {
        for (uint k = vtx_row_ptr[tid]; k < vtx_row_ptr[tid + 1]; k++) {
            uint3 tri = cloth_triangles[vtx_tris[k]];
            float3 p0 = positions[tri.x];
            float3 p1 = positions[tri.y];
            float3 p2 = positions[tri.z];
            // Area weighted
            n += cross(p1 - p0, p2 - p0);
        }
    }
    if (length(n) > 1e-12) {
        n = normalize(n);
    } else {
        n = float3(0.0, 1.0, 0.0);
    }
    dyn_vertices[tid] = p;
    dyn_normals[tid] = n;
}

// Spheres
[shader("compute")]
[numthreads(64, 1, 1)]
void update_spheres(uint tid : SV_DispatchThreadID,
                    StructuredBuffer<float3> positions,
                    StructuredBuffer<uint> sphere_particle,
                    StructuredBuffer<float> sphere_radius,
                    StructuredBuffer<float3> sphere_template,
                    RWStructuredBuffer<float3> dyn_vertices,
                    RWStructuredBuffer<float3> dyn_normals,
                    uniform uint num_spheres,
                    uniform uint verts_per_sphere,
                    uniform uint vertex_offset) {
    if (tid >= num_spheres * verts_per_sphere) {
        return;
    }
    uint inst = tid / verts_per_sphere;
    uint k = tid % verts_per_sphere;
    float3 n = sphere_template[k];
    dyn_vertices[vertex_offset + tid] =
        positions[sphere_particle[inst]] + sphere_radius[inst] * n;
    dyn_normals[vertex_offset + tid] = n;
}

// Rope
[shader("compute")]
[numthreads(64, 1, 1)]
void update_tubes(uint tid : SV_DispatchThreadID,
                  StructuredBuffer<float3> positions,
                  StructuredBuffer<uint2> edges,
                  RWStructuredBuffer<float3> dyn_vertices,
                  RWStructuredBuffer<float3> dyn_normals,
                  uniform uint num_edges,
                  uniform uint sides,
                  uniform float radius,
                  uniform uint vertex_offset) {
    uint verts_per_tube = 2 * sides;
    if (tid >= num_edges * verts_per_tube) {
        return;
    }
    uint e = tid / verts_per_tube;
    uint local = tid % verts_per_tube;
    uint end = local / sides;
    uint j = local % sides;

    uint2 edge = edges[e];
    float3 a = positions[edge.x];
    float3 b = positions[edge.y];
    float3 d = b - a;
    float len = length(d);
    d = len > 1e-8 ? d / len : float3(0.0, 1.0, 0.0);
    // Build an orthogonal frame around the segment
    float3 helper = abs(d.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 u = normalize(cross(helper, d));
    float3 w = cross(d, u);

    float angle = 2.0 * 3.14159265 * float(j) / float(sides);
    float3 n = cos(angle) * u + sin(angle) * w;
    float3 c = end == 0 ? a : b;
    dyn_vertices[vertex_offset + tid] = c + radius * n;
    dyn_normals[vertex_offset + tid] = n;
}

// Bottom-up BVH refit. 
// was built once on the CPU; here we only recompute the bounding boxes.
// We launch this once per tree level, deepest level first, so that
// the children are always ready before their parent.
[shader("compute")]
[numthreads(64, 1, 1)]
void refit_bvh(uint tid : SV_DispatchThreadID,
               RWStructuredBuffer<BVHNode> bvh_nodes,
               StructuredBuffer<uint> level_nodes,
               StructuredBuffer<float3> dyn_vertices,
               StructuredBuffer<uint3> dyn_triangles,
               uniform uint level_offset,
               uniform uint level_count) {
    if (tid >= level_count) {
        return;
    }
    uint node_id = level_nodes[level_offset + tid];
    BVHNode node = bvh_nodes[node_id];
    float3 bmin = float3(1e30);
    float3 bmax = float3(-1e30);
    if (node.is_leaf) {
        for (uint i = node.triangle_begin; i < node.triangle_end; i++) {
            uint3 tri = dyn_triangles[i];
            float3 p0 = dyn_vertices[tri.x];
            float3 p1 = dyn_vertices[tri.y];
            float3 p2 = dyn_vertices[tri.z];
            bmin = min(bmin, min(p0, min(p1, p2)));
            bmax = max(bmax, max(p0, max(p1, p2)));
        }
    } else {
        // Preorder: left child is node_id + 1,
        // right child is where the left subtree ends
        uint left = node_id + 1;
        uint right = uint(bvh_nodes[left].next_index);
        bmin = min(bvh_nodes[left].bbox_min, bvh_nodes[right].bbox_min);
        bmax = max(bvh_nodes[left].bbox_max, bvh_nodes[right].bbox_max);
    }
    bvh_nodes[node_id].bbox_min = bmin;
    bvh_nodes[node_id].bbox_max = bmax;
}
