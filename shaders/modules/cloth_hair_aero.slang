#include "../common/platform.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> triangle_indices;
[[vk::binding(1, 0)]] StructuredBuffer<float4> particle_positions;
[[vk::binding(2, 0)]] StructuredBuffer<float4> particle_velocities;
[[vk::binding(3, 0)]] RWStructuredBuffer<XpbdAtomicScalar> particle_external_force;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_aerodynamics(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_triangle = dispatch_id.x;
    if (local_triangle >= cloth_hair_params.triangle_count) return;
    uint t = cloth_hair_params.triangle_offset + local_triangle;
    uint4 ids = triangle_indices[t];
    uint i0 = ids.x;
    uint i1 = ids.y;
    uint i2 = ids.z;
    float3 p0 = particle_positions[i0].xyz;
    float3 p1 = particle_positions[i1].xyz;
    float3 p2 = particle_positions[i2].xyz;
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 cross_e = cross(e1, e2);
    float double_area = length(cross_e);
    if (double_area < 1e-10) return;
    float3 n = cross_e / double_area;
    float3 v = (particle_velocities[i0].xyz + particle_velocities[i1].xyz + particle_velocities[i2].xyz) / 3.0;
    float3 rel = -v;
    float speed = length(rel);
    float vn = dot(rel, n);
    float3 tangent = rel - n * vn;
    float area = 0.5 * double_area;
    float3 total = n * (cloth_hair_params.air_drag * area * speed * vn) + tangent * (cloth_hair_params.air_lift * area * speed * abs(vn));
    if (cloth_hair_params.pressure != 0.0) total += cross_e * (0.5 * cloth_hair_params.pressure);
    total = clamp(total / 3.0, float3(-1023.0, -1023.0, -1023.0), float3(1023.0, 1023.0, 1023.0));
    atomic_add_float(particle_external_force, i0 * 4u + 0u, total.x);
    atomic_add_float(particle_external_force, i0 * 4u + 1u, total.y);
    atomic_add_float(particle_external_force, i0 * 4u + 2u, total.z);
    atomic_add_float(particle_external_force, i1 * 4u + 0u, total.x);
    atomic_add_float(particle_external_force, i1 * 4u + 1u, total.y);
    atomic_add_float(particle_external_force, i1 * 4u + 2u, total.z);
    atomic_add_float(particle_external_force, i2 * 4u + 0u, total.x);
    atomic_add_float(particle_external_force, i2 * 4u + 1u, total.y);
    atomic_add_float(particle_external_force, i2 * 4u + 2u, total.z);
}
