[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             StructuredBuffer<float> inv_masses,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    float3 x = positions[tid];
    old_positions[tid] = x;
    if (inv_masses[tid] == 0.0) {
        // Infinite mass: never moves
        velocities[tid] = float3(0.0);
        return;
    }
    float3 v = velocities[tid] + float3(0.0, -9.8, 0.0) * dt;
    velocities[tid] = v;
    positions[tid] = x + v * dt;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<float> rest_lengths,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    float3 xi = positions_in[tid];
    float wi = inv_masses[tid];
    if (wi == 0.0) {
        positions_out[tid] = xi;
        return;
    }

    float3 correction = float3(0.0);
    int count = 0;

    if (tid > 0) {
        uint j = tid - 1;
        float wj = inv_masses[j];
        float3 d = positions_in[j] - xi;
        float len = length(d);
        if (len > 1e-8) {
            correction += (wi / (wi + wj)) * (len - rest_lengths[j]) * (d / len);
        }
        count++;
    }
    if (tid + 1 < num_particles) {
        uint j = tid + 1;
        float wj = inv_masses[j];
        float3 d = positions_in[j] - xi;
        float len = length(d);
        if (len > 1e-8) {
            correction += (wi / (wi + wj)) * (len - rest_lengths[tid]) * (d / len);
        }
        count++;
    }

    if (count > 0) {
        xi += correction / float(count);
    }
    positions_out[tid] = xi;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    float3 old_x = old_positions[tid];
    if (inv_masses[tid] == 0.0) {
        positions[tid] = old_x;
        velocities[tid] = float3(0.0);
        return;
    }
    float3 x = positions[tid];
    if (x.y < -0.97) {
        x.y = -0.97;
    }
    positions[tid] = x;
    velocities[tid] = (x - old_x) / dt;
}
