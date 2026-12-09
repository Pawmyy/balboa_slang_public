// detect three kinds of edges in a 3x3 neighborhood:
//  1. object id changes (silhouettes between different objects),
//  2. depth discontinuities: Laplacian of *inverse* depth. 1/t is linear
//     in screen space for a plane, so flat surfaces (even the ground at
//     grazing angles) produce zero response while creases and
//     silhouettes produce a large one,
//  3. normal discontinuities (creases, cloth folds) with a Sobel filter.
// The outline is drawn in a darkened version of the object's albedo.

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  Texture2D<float4> color_image,
                  Texture2D<float4> normal_depth_image,
                  Texture2D<float4> albedo_id_image,
                  RWTexture2D<float4> output,
                  uniform float depth_threshold,
                  uniform float normal_threshold,
                  uniform float outline_darkness,
                  uniform float haze_density) {
    uint width, height;
    output.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float4 nd_c = normal_depth_image[tid];
    float4 ai_c = albedo_id_image[tid];
    float inv_c = nd_c.w < 1e29 ? 1.0 / nd_c.w : 0.0;

    // Sobel weights
    float kx[9] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
    float ky[9] = { -1, -2, -1, 0, 0, 0, 1, 2, 1 };

    bool id_edge = false;
    float lap = -8.0 * inv_c;
    float3 gx = float3(0.0), gy = float3(0.0);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = clamp(int2(tid) + int2(dx, dy), int2(0), int2(width - 1, height - 1));
            float4 nd = normal_depth_image[q];
            float4 ai = albedo_id_image[q];
            int k = (dy + 1) * 3 + (dx + 1);
            if (dx != 0 || dy != 0) {
                lap += nd.w < 1e29 ? 1.0 / nd.w : 0.0;
                // Only mark the nearer side, so silhouettes stay thin
                if (ai.w != ai_c.w && nd.w > nd_c.w) {
                    id_edge = true;
                }
            }
            gx += kx[k] * nd.xyz;
            gy += ky[k] * nd.xyz;
        }
    }

    // Negative Laplacian = the center is nearer than its neighbors (near side only)
    float depth_edge = inv_c > 0.0 ? max(-lap, 0.0) / inv_c : 0.0;
    float normal_edge = sqrt(dot(gx, gx) + dot(gy, gy));

    float edge = 0.0;
    if (id_edge) {
        edge = 1.0;
    }
    edge = max(edge, smoothstep(depth_threshold, 2.0 * depth_threshold, depth_edge));
    edge = max(edge, smoothstep(normal_threshold, 1.5 * normal_threshold, normal_edge));
    // Far away outlines fade into the haze
    // (sky pixels never get outlines, the object side draws them)
    edge = inv_c > 0.0 ? edge * exp(-haze_density * nd_c.w) : 0.0;

    float3 c = color_image[tid].rgb;
    float3 line_color = ai_c.rgb * outline_darkness;
    c = lerp(c, line_color, edge);
    output[tid] = float4(c, 1.0);
}
