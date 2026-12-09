// balboa++ common definitions.
// The ray tracing pieces are adapted from HW3 (hw3_common.slang / hw3_6.slang),
// the BVH layout is the same stackless "preorder + skip pointer" layout
// used in HW3 3.6 and HW4 4.6.

struct Camera {
    float4x4 cam_to_world;
    float fov_x;
};

struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

// Toon material. Kr is the mirror reflectance (as in HW3).
struct Material {
    float3 albedo;
    float3 Kr;
    // Strength of the hard specular highlight
    float specular;
    // Cosine threshold of the specular highlight (closer to 1 = smaller)
    float shininess;
    // Rim light strength multiplier (0 for flat ground, which would
    // otherwise light up at grazing angles)
    float rim;
};

struct PointLight {
    float3 position;
    float3 intensity;
};

static const float EPSILON = 1e-4;
static const float T_INF = 1e30;

// From HW3
bool intersect_tri(float3 p0, float3 p1, float3 p2,
                   float3 ray_org,
                   float3 ray_dir,
                   float t_min,
                   float t_max,
                   out float3 b,
                   out float t) {
    b = float3(0.0, 0.0, 0.0);
    t = t_max;

    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 s1 = cross(ray_dir, e2);
    float divisor = dot(s1, e1);
    if (divisor == 0) {
        return false;
    }

    float inv_divisor = 1 / divisor;
    float3 s = ray_org - p0;
    float u = dot(s, s1) * inv_divisor;
    float3 s2 = cross(s, e1);
    float v = dot(ray_dir, s2) * inv_divisor;
    t = dot(e2, s2) * inv_divisor;

    float tol = 1e-5;
    if (t > t_min && t < t_max && u >= -tol && v >= -tol && u + v <= 1 + tol) {
        b.x = 1 - u - v;
        b.y = u;
        b.z = v;
        return true;
    }

    t = t_max;
    return false;
}

// From HW3 but with a precomputed inverse direction.
bool intersect_aabb(float3 p_min,
                    float3 p_max,
                    float3 ray_org,
                    float3 inv_dir,
                    float t_min,
                    float t_max) {
    float3 t0 = (p_min - ray_org) * inv_dir;
    float3 t1 = (p_max - ray_org) * inv_dir;
    float3 tn = min(t0, t1);
    float3 tf = max(t0, t1);
    t_min = max(t_min, max(tn.x, max(tn.y, tn.z)));
    t_max = min(t_max, min(tf.x, min(tf.y, tf.z)));
    return t_min <= t_max;
}

// We have two of those: a static one (colliders) and a dynamic one
// (cloth, ropes, particles), whose BVH is refitted every frame.
struct TriangleSoup {
    StructuredBuffer<float3> vertices;
    StructuredBuffer<float3> normals;
    StructuredBuffer<uint3> triangles;
    // (material id, object id)
    StructuredBuffer<uint2> tri_info;
    StructuredBuffer<BVHNode> bvh_nodes;
    uint num_nodes;
};

struct Hit {
    float t;
    float3 bary;
    int tri;
    // 0 = static soup, 1 = dynamic soup
    int soup;
};

// Closest hit traversal of a stackless BVH (same loop as HW4 4.6)
void intersect_soup(TriangleSoup soup, int soup_id,
                    float3 org, float3 dir, float3 inv_dir,
                    inout Hit hit) {
    int node_id = 0;
    while (node_id < int(soup.num_nodes)) {
        BVHNode node = soup.bvh_nodes[node_id];
        if (!intersect_aabb(node.bbox_min, node.bbox_max,
                            org, inv_dir, EPSILON, hit.t)) {
            node_id = node.next_index;
            continue;
        }
        if (node.is_leaf) {
            for (uint j = node.triangle_begin; j < node.triangle_end; j++) {
                uint3 tri = soup.triangles[j];
                float3 b;
                float t;
                if (intersect_tri(soup.vertices[tri.x],
                                  soup.vertices[tri.y],
                                  soup.vertices[tri.z],
                                  org, dir, EPSILON, hit.t, b, t)) {
                    hit.t = t;
                    hit.bary = b;
                    hit.tri = int(j);
                    hit.soup = soup_id;
                }
            }
            node_id = node.next_index;
        } else {
            // Preorder: the left child comes right after this node
            node_id = node_id + 1;
        }
    }
}

// Any hit traversal for shadow rays
bool occluded_soup(TriangleSoup soup,
                   float3 org, float3 dir, float3 inv_dir, float t_max) {
    int node_id = 0;
    while (node_id < int(soup.num_nodes)) {
        BVHNode node = soup.bvh_nodes[node_id];
        if (!intersect_aabb(node.bbox_min, node.bbox_max,
                            org, inv_dir, EPSILON, t_max)) {
            node_id = node.next_index;
            continue;
        }
        if (node.is_leaf) {
            for (uint j = node.triangle_begin; j < node.triangle_end; j++) {
                uint3 tri = soup.triangles[j];
                float3 b;
                float t;
                if (intersect_tri(soup.vertices[tri.x],
                                  soup.vertices[tri.y],
                                  soup.vertices[tri.z],
                                  org, dir, EPSILON, t_max, b, t)) {
                    return true;
                }
            }
            node_id = node.next_index;
        } else {
            node_id = node_id + 1;
        }
    }
    return false;
}
