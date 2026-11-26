// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"
#include "../common/force_fields.slang"
[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] StructuredBuffer<float4> pos;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> prev;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> vel;
[[vk::binding(4,0)]] RWStructuredBuffer<XpbdAtomicScalar> external_force;
[[vk::binding(5,0)]] StructuredBuffer<uint4> meta;
[[vk::binding(6,0)]] StructuredBuffer<float4> pin;
[[vk::binding(7,0)]] StructuredBuffer<float4> field_data;
[[vk::binding(8,0)]] StructuredBuffer<uint4> field_meta;

[shader("compute")] [numthreads(256,1,1)]
void soft_body_predict(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= sb.particle_count) return;
    uint i=sb.particle_offset+tid.x;
    if ((meta[i].z & sb.phase_mask)==0 || (meta[i].w & 256u)==0) return;
    float4 p=pos[i], v=vel[i]; prev[i]=p;
    float4 target=pin[i];
    float weight=(sb.flags & 4u)!=0 ? target.w : 0;
    float3 x=p.xyz;
    if (p.w>0 && weight<1) {
        float3 force=float3(decode_atomic_float(external_force,4*i),decode_atomic_float(external_force,4*i+1),
                            decode_atomic_float(external_force,4*i+2));
        for (uint f=0;f<sb.reserved0;++f) { // actual field count, not allocated buffer size
            XpbdForceFieldGpu field={field_data[4*f],field_data[4*f+1],field_data[4*f+2],field_meta[f]};
            force+=xpbd_eval_force(field,x,v.xyz,sb.phase_mask,sb.time);
        }
        v.xyz+=sb.dt*(float3(sb.gravity_x,sb.gravity_y,sb.gravity_z)+p.w*force);
        x+=sb.dt*v.xyz;
    } else v.xyz=0;
    float3 next=lerp(x,target.xyz,weight);
    // Only pred.w is reduced; pos.w retains the original mass for unpinning.
    pred[i]=float4(next,p.w*(1-weight)); vel[i]=v;
}
