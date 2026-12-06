struct XpbdRigidBodyState {
    float4 com_inv_mass;
    float4 rot_xyzw;
    float4 vel_flags;
    float4 omega_shape;
    float4 pred_com_sdf_off;
    float4 pred_rot_xyzw;
    float4 shape_params;
    float4 sdf_origin;
    float inertia_body[9];
    float inv_inertia_body[9];
    uint entity_id;
    uint sdf_count;
    uint hull_offset;
    uint hull_count;
    uint sdf_nx;
    uint sdf_ny;
    uint sdf_nz;
    uint shape_type;
    // Explicit 8-byte tail pad so Slang's MSL natural layout (packed_float4, 4-byte align)
    // matches the 240-byte C++/SPIR-V/CUDA RigidBodyGpuState stride.
    uint pad0;
    uint pad1;
};

float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float sdf_sample(XpbdRigidBodyState body, float3 local, StructuredBuffer<float> sdf_pool) {
    if (body.sdf_count == 0u || body.sdf_nx < 2u || body.sdf_ny < 2u || body.sdf_nz < 2u) return 1e6;
    float3 g = (local - body.sdf_origin.xyz) * body.shape_params.y;
    if (any(g < 0.0) || g.x >= float(body.sdf_nx - 1u) || g.y >= float(body.sdf_ny - 1u) || g.z >= float(body.sdf_nz - 1u)) return 1e6;
    uint3 i = uint3(floor(g));
    float3 f = frac(g);
    uint nx = body.sdf_nx, ny = body.sdf_ny;
    uint base = asuint(body.pred_com_sdf_off.w);
    uint i000 = base + i.x + nx * (i.y + ny * i.z);
    uint i100 = i000 + 1u;
    uint i010 = i000 + nx;
    uint i110 = i010 + 1u;
    uint i001 = i000 + nx * ny;
    uint i101 = i001 + 1u;
    uint i011 = i001 + nx;
    uint i111 = i011 + 1u;
    float x00 = lerp(sdf_pool[i000], sdf_pool[i100], f.x);
    float x10 = lerp(sdf_pool[i010], sdf_pool[i110], f.x);
    float x01 = lerp(sdf_pool[i001], sdf_pool[i101], f.x);
    float x11 = lerp(sdf_pool[i011], sdf_pool[i111], f.x);
    return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
}

float fluid_rigid_signed_distance(XpbdRigidBodyState body, float3 com, float4 rotation,
                                  float3 p, StructuredBuffer<float> sdf_pool) {
    float3 local = quat_rotate(float4(-rotation.xyz, rotation.w), p - com);
    return body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local, sdf_pool);
}
