struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    // which BVH node we should skip
    // to if this node is totally not
    // intersecting the ray
    // if next_index < 0, then we don't
    // have the next node to skip to
    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

float point_aabb_distance(float3 x, float3 bmin, float3 bmax) {
    return length(x - clamp(x, bmin, bmax));
}

struct ClosestPoint {
    float3 position;
    float3 bary;
};

// From https://iquilezles.org/articles/distfunctions/
ClosestPoint closest_point_triangle(
        float3 p, float3 a, float3 b, float3 c) {
    float3 ba = b - a, pa = p - a;
    float3 cb = c - b, pb = p - b;
    float3 ac = a - c, pc = p - c;
    float3 nor = cross(ba, ac);

    float t0 = clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0);
    float t1 = clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0);
    float t2 = clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0);

    float3 q0 = a + ba * t0;
    float3 q1 = b + cb * t1;
    float3 q2 = c + ac * t2;

    if (sign(dot(cross(ba, nor), pa)) +
        sign(dot(cross(cb, nor), pb)) +
        sign(dot(cross(ac, nor), pc)) < 2.0) {

        float d0 = dot(p - q0, p - q0);
        float d1 = dot(p - q1, p - q1);
        float d2 = dot(p - q2, p - q2);

        if (d0 < d1 && d0 < d2)
            return {q0, float3(1.0 - t0, t0, 0.0)};
        if (d1 < d2)
            return {q1, float3(0.0, 1.0 - t1, t1)};
        return {q2, float3(t2, 0.0, 1.0 - t2)};
    }

    float inv_nor2 = 1.0 / dot(nor, nor);
    float3 q = p - nor * (dot(nor, pa) * inv_nor2);

    float wb = dot(cross(pa, ac), nor) * inv_nor2;
    float wc = dot(cross(pa, ba), nor) * inv_nor2;
    return {q, float3(1.0 - wb - wc, wb, wc)};
}


[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      StructuredBuffer<float4> planes,
                      StructuredBuffer<float4> spheres,
                      StructuredBuffer<float3> mesh_vertices,
                      StructuredBuffer<float3> mesh_vertex_normals,
                      StructuredBuffer<uint3> mesh_triangles,
                      StructuredBuffer<BVHNode> bvh_nodes,
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      uniform uint num_bvh_nodes,
                      uniform float collision_distance,
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.6. Your code below.
    if (inv_masses[tid] == 0.0) {
        contact_planes[tid] = float4(0.0);
        return;
    }
    float3 x = positions[tid];
    float threshold = contact_margin + collision_distance;

    float min_sdf = 1e30;
    float4 best_plane = float4(0.0);

    // Planes
    for (uint i = 0; i < num_planes; i++) {
        float4 pl = planes[i];
        float sdf = dot(pl.xyz, x) - pl.w;
        if (sdf < min_sdf) {
            min_sdf = sdf;
            best_plane = pl;
        }
    }

    // Spheres
    for (uint i = 0; i < num_spheres; i++) {
        float4 s = spheres[i];
        float3 diff = x - s.xyz;
        float len = length(diff);
        float sdf = len - s.w;
        if (sdf < min_sdf) {
            float3 n = len > 1e-8 ? diff / len : float3(0.0, 1.0, 0.0);
            min_sdf = sdf;
            best_plane = float4(n, dot(n, s.xyz) + s.w);
        }
    }

    // Mesh
    float min_dist = threshold;
    int best_tri = -1;
    float3 best_q = float3(0.0);
    float3 best_bary = float3(0.0);

    int node_id = 0;
    while (node_id >= 0 && node_id < int(num_bvh_nodes)) {
        BVHNode node = bvh_nodes[node_id];
        if (point_aabb_distance(x, node.bbox_min, node.bbox_max) > min_dist) {
            // next_index is next subtree
            node_id = node.next_index;
            continue;
        }
        if (node.is_leaf) {
            for (uint t = node.triangle_begin; t < node.triangle_end; t++) {
                uint3 tri = mesh_triangles[t];
                ClosestPoint cp = closest_point_triangle(
                    x, mesh_vertices[tri.x], mesh_vertices[tri.y], mesh_vertices[tri.z]);
                float dist = length(x - cp.position);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_tri = int(t);
                    best_q = cp.position;
                    best_bary = cp.bary;
                }
            }
            node_id = node.next_index;
        } else {
            // Preorder: the left child comes right after this node
            node_id = node_id + 1;
        }
    }

    if (best_tri >= 0) {
        uint3 tri = mesh_triangles[best_tri];
        float3 p0 = mesh_vertices[tri.x];
        float3 p1 = mesh_vertices[tri.y];
        float3 p2 = mesh_vertices[tri.z];
        // Face normal
        float3 ng = normalize(cross(p1 - p0, p2 - p0));
        // Interpolated vertex normal at the closest point
        float3 ns = normalize(best_bary.x * mesh_vertex_normals[tri.x] +
                              best_bary.y * mesh_vertex_normals[tri.y] +
                              best_bary.z * mesh_vertex_normals[tri.z]);
        if (dot(ng, ns) < 0.0) {
            ng = -ng;
        }
        // Treat the triangle as an infinite plane through the closest point
        float plane_d = dot(ng, best_q);
        float sdf = dot(ng, x) - plane_d;
        if (sdf < min_sdf) {
            min_sdf = sdf;
            best_plane = float4(ng, plane_d);
        }
    }

    if (min_sdf < threshold) {
        best_plane.w += collision_distance;
        contact_planes[tid] = best_plane;
    } else {
        contact_planes[tid] = float4(0.0);
    }
}
