// Ray-traced cel-shading
// toon rendering: two-tone lighting with a crisp terminator, blue tinted
// shadows, warm rim light, hard specular, sky gradient and haze).
// The ray/mirror loop is adapted from HW3 3.6.
import balboapp_common;

struct SceneParams {
    float3 sun_dir;        // unit vector pointing *towards* the sun
    float3 sun_color;
    float3 shadow_tint;    // multiplies the albedo in the shadow tone
    float3 rim_color;
    float3 sky_zenith;
    float3 sky_mid;
    float3 sky_horizon;
    float3 ground_color;   // color of the sky below the horizon
    float terminator;      // cosine where light turns into shadow
    float softness;        // half width of the light/shadow transition
    float rim_strength;
    float haze_density;
    int max_depth;
    int num_lights;
};

float3 sky(SceneParams params, float3 dir) {
    float h = dir.y;
    float3 c;
    if (h >= 0.0) {
        // Three-stop gradient: horizon -> mid -> zenith.
        // (Blending a warm horizon directly into blue goes grey.)
        float a = smoothstep(0.0, 0.12, h);
        float b = smoothstep(0.08, 0.6, h);
        c = lerp(lerp(params.sky_horizon, params.sky_mid, a), params.sky_zenith, b);
    } else {
        c = lerp(params.sky_horizon, params.ground_color, saturate(-h * 4.0));
    }
    // A soft sun disk + glow
    float s = saturate(dot(dir, params.sun_dir));
    c += params.sun_color * (smoothstep(0.9995, 0.9998, s) * 2.0 + pow(s, 64.0) * 0.25);
    return c;
}

float3 interpolate_normal(StructuredBuffer<float3> normals, uint3 tri, float3 b) {
    return b.x * normals[tri.x] + b.y * normals[tri.y] + b.z * normals[tri.z];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform Camera camera,
                  uniform SceneParams params,
                  // Static colliders
                  StructuredBuffer<float3> static_vertices,
                  StructuredBuffer<float3> static_normals,
                  StructuredBuffer<uint3> static_triangles,
                  StructuredBuffer<uint2> static_tri_info,
                  StructuredBuffer<BVHNode> static_bvh,
                  uniform uint num_static_nodes,
                  // Simulated geometry
                  StructuredBuffer<float3> dyn_vertices,
                  StructuredBuffer<float3> dyn_normals,
                  StructuredBuffer<uint3> dyn_triangles,
                  StructuredBuffer<uint2> dyn_tri_info,
                  StructuredBuffer<BVHNode> dyn_bvh,
                  uniform uint num_dyn_nodes,
                  StructuredBuffer<Material> materials,
                  StructuredBuffer<PointLight> lights,
                  // Outputs: shaded color + G-buffer for the outline pass
                  RWTexture2D<float4> color_image,
                  RWTexture2D<float4> normal_depth_image,
                  RWTexture2D<float4> albedo_id_image) {
    uint width, height;
    color_image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    TriangleSoup soups[2];
    soups[0].vertices = static_vertices;
    soups[0].normals = static_normals;
    soups[0].triangles = static_triangles;
    soups[0].tri_info = static_tri_info;
    soups[0].bvh_nodes = static_bvh;
    soups[0].num_nodes = num_static_nodes;
    soups[1].vertices = dyn_vertices;
    soups[1].normals = dyn_normals;
    soups[1].triangles = dyn_triangles;
    soups[1].tri_info = dyn_tri_info;
    soups[1].bvh_nodes = dyn_bvh;
    soups[1].num_nodes = num_dyn_nodes;

    // Camera ray, same as HW3
    float aspect = float(width) / float(height);
    float plane_w = 2.0 * tan(radians(camera.fov_x) / 2.0);
    float plane_h = plane_w / aspect;
    float u = (float(tid.x) + 0.5) / float(width);
    float v = (float(tid.y) + 0.5) / float(height);
    float3 dir_cam = float3((u - 0.5) * plane_w, (0.5 - v) * plane_h, -1.0);
    float3 origin = mul(camera.cam_to_world, float4(0.0, 0.0, 0.0, 1.0)).xyz;
    float3 dir = normalize(mul(camera.cam_to_world, float4(dir_cam, 0.0)).xyz);

    float3 color = float3(0.0);
    float3 throughput = float3(1.0);

    // G-buffer defaults (sky)
    float4 normal_depth = float4(0.0, 0.0, 0.0, T_INF);
    float4 albedo_id = float4(sky(params, dir), 0.0);

    for (int depth = 0; depth < params.max_depth; depth++) {
        float3 inv_dir = 1.0 / dir;
        Hit hit;
        hit.t = T_INF;
        hit.tri = -1;
        hit.soup = -1;
        hit.bary = float3(0.0);
        intersect_soup(soups[0], 0, origin, dir, inv_dir, hit);
        intersect_soup(soups[1], 1, origin, dir, inv_dir, hit);

        if (hit.tri < 0) {
            color += throughput * sky(params, dir);
            break;
        }

        uint3 tri;
        uint2 info;
        float3 ns;
        float3 p0, p1, p2;
        if (hit.soup == 0) {
            tri = static_triangles[hit.tri];
            info = static_tri_info[hit.tri];
            ns = interpolate_normal(static_normals, tri, hit.bary);
            p0 = static_vertices[tri.x]; p1 = static_vertices[tri.y]; p2 = static_vertices[tri.z];
        } else {
            tri = dyn_triangles[hit.tri];
            info = dyn_tri_info[hit.tri];
            ns = interpolate_normal(dyn_normals, tri, hit.bary);
            p0 = dyn_vertices[tri.x]; p1 = dyn_vertices[tri.y]; p2 = dyn_vertices[tri.z];
        }
        Material mat = materials[info.x];
        float3 p = origin + hit.t * dir;
        float3 ng = normalize(cross(p1 - p0, p2 - p0));
        float3 n = length(ns) > 1e-8 ? normalize(ns) : ng;
        // Two-sided: always face the viewer (the cloth has no back side)
        if (dot(ng, dir) > 0) {
            ng = -ng;
        }
        if (dot(n, dir) > 0) {
            n = -n;
        }
        float3 view = -dir;
        // Offset the shadow ray origin to avoid self intersection
        float3 p_off = p + ng * 1e-3;

        if (depth == 0) {
            normal_depth = float4(n, hit.t);
            albedo_id = float4(mat.albedo, float(info.y));
        }

        // Sun: two-tone lighting with a crisp terminator
        float ndl = dot(n, params.sun_dir);
        float lit = smoothstep(params.terminator - params.softness,
                               params.terminator + params.softness, ndl);
        if (lit > 0.0) {
            float3 sd = params.sun_dir;
            if (occluded_soup(soups[0], p_off, sd, 1.0 / sd, T_INF) ||
                occluded_soup(soups[1], p_off, sd, 1.0 / sd, T_INF)) {
                lit = 0.0;
            }
        }
        float3 shadow_tone = mat.albedo * params.shadow_tint;
        float3 light_tone = mat.albedo * params.sun_color;
        float3 c = lerp(shadow_tone, light_tone, lit);

        // Hard specular highlight (Blinn-Phong, then thresholded)
        float3 h = normalize(params.sun_dir + view);
        float spec = smoothstep(mat.shininess - 0.005, mat.shininess + 0.005, dot(n, h));
        c += mat.specular * spec * lit * params.sun_color;

        // Warm rim light on the sun-facing side of the silhouette
        float fresnel = 1.0 - saturate(dot(n, view));
        float rim = smoothstep(0.62, 0.72, fresnel) *
                    smoothstep(-0.3, 0.2, ndl) * (0.35 + 0.65 * lit);
        c += params.rim_strength * mat.rim * rim * params.rim_color;

        // Point lights (HW3 style), quantized into 3 steps
        for (int l = 0; l < params.num_lights; l++) {
            PointLight light = lights[l];
            float3 to_light = light.position - p;
            float d2 = dot(to_light, to_light);
            float d = sqrt(d2);
            float3 ldir = to_light / d;
            float nl = dot(n, ldir);
            if (nl <= 0.0) {
                continue;
            }
            float3 ild = 1.0 / ldir;
            if (occluded_soup(soups[0], p_off, ldir, ild, d - 1e-3) ||
                occluded_soup(soups[1], p_off, ldir, ild, d - 1e-3)) {
                continue;
            }
            float3 e = light.intensity * nl / (3.14159265 * d2);
            float lum = max(e.x, max(e.y, e.z));
            float band = floor(saturate(lum) * 3.0 + 0.35) / 3.0;
            if (lum > 0.0) {
                c += mat.albedo * (e / lum) * band;
            }
        }

        // Distance haze, towards the horizon color
        float haze = 1.0 - exp(-params.haze_density * hit.t);
        c = lerp(c, params.sky_horizon, haze);

        color += throughput * c * (1.0 - mat.Kr);

        // Mirror reflection
        throughput *= mat.Kr;
        if (all(throughput <= 0.0)) {
            break;
        }
        origin = p_off;
        dir = reflect(dir, n);
    }

    color_image[tid] = float4(color, 1.0);
    normal_depth_image[tid] = normal_depth;
    albedo_id_image[tid] = albedo_id;
}
