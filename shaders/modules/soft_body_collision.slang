// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"
#include "../common/bvh.slang"
[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(1,0)]] StructuredBuffer<float4> pos;
[[vk::binding(2,0)]] StructuredBuffer<uint4> meta;
[[vk::binding(3,0)]] StructuredBuffer<float4> vel;
[[vk::binding(4,0)]] StructuredBuffer<float4> bounds;
[[vk::binding(5,0)]] StructuredBuffer<uint4> topology;
[[vk::binding(6,0)]] StructuredBuffer<uint4> triangles;
[[vk::binding(7,0)]] StructuredBuffer<float4> vertices;
[[vk::binding(8,0)]] StructuredBuffer<float4> previous_vertices;
[[vk::binding(9,0)]] StructuredBuffer<float4> surface_velocity;
[[vk::binding(10,0)]] StructuredBuffer<float4> props;
[[vk::binding(11,0)]] StructuredBuffer<uint> open_masks;
[[vk::binding(12,0)]] StructuredBuffer<float4> normals;
[[vk::binding(13,0)]] StructuredBuffer<uint> component_masks;

float3 sb_contact(float3 x,float3 relative,float3 n,float penetration,float friction) {
    if (penetration<=0) return x;
    float3 tangent=relative-n*dot(relative,n);
    return x+n*penetration-tangent*min(1.0,friction*penetration/max(length(tangent),1e-20));
}
[shader("compute")] [numthreads(256,1,1)]
void soft_body_collision(uint3 tid:SV_DispatchThreadID) {
    if (tid.x>=sb.particle_count) return;
    uint i=sb.particle_offset+tid.x;
    float4 p=pred[i]; if (p.w<=0 || (meta[i].w & 256u)==0) return;
    float3 old=pos[i].xyz;
    if ((sb.flags & 1u)!=0 && sb.bvh_node_count!=0) {
        XpbdBvhHit hit;
        float reach=sb.thickness+sb.reserved3+max(length(p.xyz-old),length(vel[i].xyz)*sb.dt)+1e-6;
        if (xpbd_bvh_closest(p.xyz,reach,bounds,topology,triangles,vertices,previous_vertices,surface_velocity,
                             props,open_masks,normals,component_masks,sb.bvh_node_count,hit)) {
            float3 n=hit.normal, r=p.xyz-hit.point;
            float3 displacement=p.xyz-old-hit.surface_velocity*sb.dt;
            // Keep the previous side on a face crossing. Don't project onto the
            // infinite supporting plane when the closest feature was an edge.
            float axial=dot(r,n);
            bool faceContact=length(r-axial*n)<=1e-5*max(1.0,hit.distance);
            if (faceContact && dot(r-displacement,n)<0) n=-n;
            if (!faceContact && hit.distance>1e-8) n=r/hit.distance;
            p.xyz=sb_contact(p.xyz,displacement,n,sb.thickness+hit.margin-dot(r,n),
                             max(sb.friction,hit.friction));
        }
    }
    if ((sb.flags & 2u)!=0) p.xyz=sb_contact(p.xyz,p.xyz-old,float3(0,0,1),sb.ground_z+sb.thickness-p.z,sb.friction);
    pred[i]=p;
}
