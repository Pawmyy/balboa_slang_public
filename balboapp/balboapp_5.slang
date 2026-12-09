[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      // Plane stores (a, b, c, d) where ax+by+cz=d
                      // a, b, c are normalized to a unit 3D vector
                      StructuredBuffer<float4> planes,
                      // Sphere stores center (xyz) + radius (w)
                      StructuredBuffer<float4> spheres,
                      // Contact plane: dot(n, x) = d, with unit normal n
                      // Set to (0, 0, 0, 0) if there is no contact
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      // How much should we shift the generated 
                      // contact plane in the normal direction
                      // (similar to how we shifted the floor by 0.03
                      //  earlier)
                      uniform float collision_distance,
                      // When the signed distance function
                      // evaluates to a value below 
                      // contact_margin + collision_distance
                      // (even when it's positive), we count the
                      // particle to be inside the collider and
                      // a collision event has happened.
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    if (inv_masses[tid] == 0.0) {
        contact_planes[tid] = float4(0.0);
        return;
    }
    float3 x = positions[tid];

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

    if (min_sdf < contact_margin + collision_distance) {
        best_plane.w += collision_distance;
        contact_planes[tid] = best_plane;
    } else {
        contact_planes[tid] = float4(0.0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         StructuredBuffer<float3> old_positions,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         StructuredBuffer<float> neighbor_rest,
                         // Contact plane: dot(n, x) = d, with unit normal n
                         StructuredBuffer<float4> contact_planes,
                         uniform uint num_particles,
                         uniform float static_friction,
                         uniform float kinetic_friction) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    float3 xi = positions_in[tid];
    float wi = inv_masses[tid];
    if (wi == 0.0) {
        positions_out[tid] = xi;
        return;
    }

    // Distance constraints (same as 4.4)
    uint begin = row_ptr[tid];
    uint end = row_ptr[tid + 1];
    float3 correction = float3(0.0);
    for (uint k = begin; k < end; k++) {
        uint j = neighbors[k];
        float wj = inv_masses[j];
        float3 d = positions_in[j] - xi;
        float len = length(d);
        if (len > 1e-8) {
            correction += (wi / (wi + wj)) * (len - neighbor_rest[k]) * (d / len);
        }
    }
    if (end > begin) {
        xi += correction / float(end - begin);
    }

    // Contact: normal then friction
    float4 cp = contact_planes[tid];
    float3 n = cp.xyz;
    if (dot(n, n) > 0.0) {
        float sdf = dot(n, xi) - cp.w;
        if (sdf < 0.0) {
            float penetration = -sdf;
            // Normal correction
            xi += penetration * n;

            // Tangential displacement relative to start of the timestep
            float3 dx = xi - old_positions[tid];
            float3 tangent = dx - dot(dx, n) * n;
            float tangent_len = length(tangent);
            if (tangent_len <= static_friction * penetration) {
                // Static friction
                xi -= tangent;
            } else {
                // Kinetic friction
                float amount = min(kinetic_friction * penetration / tangent_len, 1.0);
                xi -= tangent * amount;
            }
        }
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
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    if (inv_masses[tid] == 0.0) {
        positions[tid] = old_positions[tid];
        velocities[tid] = float3(0.0);
        return;
    }
    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}
