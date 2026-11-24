#include "../common/platform.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_predicted;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_collision_ground(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float4 p = particle_predicted[i];
    if (p.w <= 0.0) return;
    if ((cloth_hair_params.flags & 4u) != 0u && p.z < cloth_hair_params.ground_z + cloth_hair_params.thickness) {
        p.z = cloth_hair_params.ground_z + cloth_hair_params.thickness;
    }
    particle_predicted[i] = p;
}
