// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"
[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
// The three entries bind different buffers to the same slots. Lane loads in
// slot 3 preserve both the Uint4/Float4 ABI and the scalar render-index ABI.
[[vk::binding(0,0)]] RWStructuredBuffer<float4> slot0;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> slot1;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> slot2;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> slot3;
#ifndef XPBD_SOFT_POST_SHORT
[[vk::binding(4,0)]] RWStructuredBuffer<float4> inv2;
[[vk::binding(5,0)]] StructuredBuffer<float4> material;
[[vk::binding(6,0)]] StructuredBuffer<float4> params;
[[vk::binding(7,0)]] RWStructuredBuffer<float4> lambdas;
[[vk::binding(8,0)]] StructuredBuffer<uint4> tet_meta;

[shader("compute")] [numthreads(256,1,1)]
void soft_body_plastic_update(uint3 tid:SV_DispatchThreadID) {
    if (tid.x>=sb.tet_count) return;
    uint t=sb.tet_offset+tid.x;
    if ((tet_meta[t].y & 1u)==0) return;
    uint4 ids=slot1[t]; float3 x=slot0[ids.x].xyz;
    float3 a=slot0[ids.y].xyz-x,b=slot0[ids.z].xyz-x,c=slot0[ids.w].xyz-x;
    float4 u=slot2[t],v=asfloat(uint4(slot3[4*t],slot3[4*t+1],slot3[4*t+2],slot3[4*t+3])),w=inv2[t];
    float3 f=xpbd_p3_mat3_mul(a,b,c,u.xyz),g=xpbd_p3_mat3_mul(a,b,c,v.xyz),h=xpbd_p3_mat3_mul(a,b,c,w.xyz);
    float J=xpbd_p3_mat3_det(f,g,h), I1=dot(f,f)+dot(g,g)+dot(h,h);
    // Optional isochoric plastic flow: radial return along dev(F^T F),
    // bounded to keep the update SPD; determinant normalization preserves V0.
    if (sb.reserved2>0 && params[t].y>0 && material[t].x>0 && J>1e-8) {
        float m=I1/3;
        float3 e0=float3(dot(f,f)-m,dot(f,g),dot(f,h));
        float3 e1=float3(e0.y,dot(g,g)-m,dot(g,h));
        float3 e2=float3(e0.z,e1.z,dot(h,h)-m);
        float strain=sqrt((dot(e0,e0)+dot(e1,e1)+dot(e2,e2))/6);
        if (strain>sb.reserved1) {
            float k=(1-exp(-sb.reserved2*sb.dt))*(1-sb.reserved1/strain)/(2*max(1.0,I1));
            float3 p0=float3(1,0,0)-k*e0,p1=float3(0,1,0)-k*e1,p2=float3(0,0,1)-k*e2;
            float norm=pow(xpbd_p3_mat3_det(p0,p1,p2),-1.0/3.0);
            float3 nu=xpbd_p3_mat3_mul(u.xyz,v.xyz,w.xyz,norm*p0),nv=xpbd_p3_mat3_mul(u.xyz,v.xyz,w.xyz,norm*p1);
            w.xyz=xpbd_p3_mat3_mul(u.xyz,v.xyz,w.xyz,norm*p2); u.xyz=nu; v.xyz=nv;
            f=xpbd_p3_mat3_mul(a,b,c,u.xyz); g=xpbd_p3_mat3_mul(a,b,c,v.xyz); h=xpbd_p3_mat3_mul(a,b,c,w.xyz);
            I1=dot(f,f)+dot(g,g)+dot(h,h);
        }
    }
    if (isfinite(J) && isfinite(I1)) {
        u.w=J; v.w=sqrt(I1);
        slot2[t]=u; inv2[t]=w;
        slot3[4*t]=asuint(v.x); slot3[4*t+1]=asuint(v.y); slot3[4*t+2]=asuint(v.z); slot3[4*t+3]=asuint(v.w);
    }
    float4 state=lambdas[t]; state.xy=0; lambdas[t]=state;
}
#endif
[shader("compute")] [numthreads(256,1,1)]
void soft_body_commit(uint3 tid:SV_DispatchThreadID) {
    if (tid.x>=sb.particle_count) return;
    uint i=sb.particle_offset+tid.x;
    if ((slot3[4*i+3] & 256u)==0) return;
    float4 old=slot0[i]; float3 next=asfloat(slot1[i]).xyz;
    float3 v=(next-old.xyz)*sb.inv_dt;
    if (!all(isfinite(next)) || !all(isfinite(v))) { next=old.xyz; v=0; slot1[i]=asuint(old); }
    slot0[i]=float4(next,old.w); slot2[i]=float4(v,0);
}
[shader("compute")] [numthreads(256,1,1)]
void soft_body_surface_scatter(uint3 tid:SV_DispatchThreadID) {
    if (tid.x>=sb.surface_count) return;
    uint4 tri=slot1[sb.surface_offset+tid.x];
    // An entity-local triangle soup: distinct render corners have one writer
    // even when their particle is shared. No float writes race.
    for (uint j=0;j<3;++j) {
        uint r=3*(sb.tet_color_begin+tid.x)+j,i=tri[j]; slot2[r]=slot0[i]; slot3[r]=i-sb.particle_offset;
    }
}
