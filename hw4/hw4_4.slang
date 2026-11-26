[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         // The CSR matrix data structure
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         // Rest lengthes of the neighbor edges
                         StructuredBuffer<float> neighbor_rest,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.4. Your code below.
    float3 xi = positions_in[tid];
    float wi = inv_masses[tid];
    if (wi == 0.0) {
        positions_out[tid] = xi;
        return;
    }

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
    positions_out[tid] = xi;
}
