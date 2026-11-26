[shader("compute")]
[numthreads(64, 1, 1)]
void compute_main(uint tid : SV_DispatchThreadID,
                  RWStructuredBuffer<float3> positions,
                  RWStructuredBuffer<float3> velocities,
                  uniform uint num_particles,
                  // time step size
                  uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.1. Your code below.
    float3 v = velocities[tid] + float3(0.0, -9.8, 0.0) * dt;
    float3 x = positions[tid] + v * dt;

    if (x.y < -0.97) {
        x.y = -0.97;
        v.y = -v.y;
    }

    positions[tid] = x;
    velocities[tid] = v;
}
