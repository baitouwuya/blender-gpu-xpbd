// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"
[[vk::push_constant]] ConstantBuffer<XpbdCosseratParams> rod;
[[vk::binding(0,0)]] StructuredBuffer<float4> pos;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(2,0)]] StructuredBuffer<float4> vel;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> orientation;
[[vk::binding(4,0)]] RWStructuredBuffer<float4> frame;
[[vk::binding(5,0)]] RWStructuredBuffer<float4> previous;
[[vk::binding(6,0)]] RWStructuredBuffer<float4> omega;
[[vk::binding(7,0)]] StructuredBuffer<float4> darboux;
[[vk::binding(8,0)]] StructuredBuffer<float4> material;
[[vk::binding(9,0)]] RWStructuredBuffer<float4> lambda;
[[vk::binding(10,0)]] StructuredBuffer<uint4> segment;

[shader("compute")][numthreads(256,1,1)]
void cosserat_predict(uint3 tid : SV_DispatchThreadID) {
    if (tid.x>=rod.segment_count) return;
    uint i=rod.segment_offset+tid.x;
    float4 q=orientation[i], w=omega[i];
    previous[i]=q; frame[i]=w.w>0 ? xpbd_p3_quat_integrate(q,w.xyz,rod.dt) : q;
    lambda[i]=float4(0);
}

// Project the norm of the vector shear strain (one accumulated scalar row).
// Its quadratic penalty is exactly ||C||^2; the two endpoint gradients are
// +/- n/l, the spatial rotation gradient is n cross d3.
[shader("compute")][numthreads(256,1,1)]
void cosserat_solve_stretch_shear(uint3 tid : SV_DispatchThreadID) {
    if (tid.x>=rod.segment_count) return;
    uint i=rod.segment_offset+tid.x; uint4 s=segment[i];
    if ((s.w&1u)!=rod.flags) return;
    float4 a=pred[s.x], b=pred[s.y], q=frame[i]; float il=1.0/darboux[i].w;
    float3 d=xpbd_p3_quat_rotate(q,float3(0,0,1)), C=(b.xyz-a.xyz)*il-d;
    float norm=length(C); if (norm<1e-8) return;
    float3 n=C/norm, g=cross(n,d);
    float inertia=omega[i].w, alpha=material[i].x*rod.inv_dt*rod.inv_dt;
    float denom=(a.w+b.w)*il*il+inertia*dot(g,g)+alpha;
    if (denom<=1e-16) return;
    float dl=(-norm-alpha*lambda[i].x)/denom;
    lambda[i].x+=dl;
    pred[s.x]=float4(a.xyz-n*(il*a.w*dl),a.w);
    pred[s.y]=float4(b.xyz+n*(il*b.w*dl),b.w);
    frame[i]=xpbd_p3_quat_integrate(q,g*inertia*dl,1);
}

[shader("compute")][numthreads(256,1,1)]
void cosserat_solve_bend_twist(uint3 tid : SV_DispatchThreadID) {
    if (tid.x>=rod.segment_count) return;
    uint i=rod.segment_offset+tid.x; uint4 s=segment[i]; uint j=s.z;
    if ((s.w&1u)!=rod.flags || j==0xffffffffu) return;
    float il=2.0/(darboux[i].w+darboux[j].w);
    float4 a=frame[i], b=frame[j], l=lambda[i];
    float wa=omega[i].w, wb=omega[j].w;
    for (uint k=1;k<=2;++k) {
        float4 r=xpbd_p3_quat_shortest(xpbd_p3_quat_mul(xpbd_p3_quat_conjugate(a),b));
        float3 diff=2.0*il*r.xyz-darboux[i].xyz;
        float C=k==1 ? length(diff.xy) : diff.z;
        if (abs(C)<1e-8) continue;
        float3 n=k==1 ? float3(diff.xy/C,0) : float3(0,0,1);
        // The sine-half-angle Jacobian loses its axial derivative exactly at pi.
        float3 g=il*xpbd_p3_quat_rotate(a,max(r.w,1e-4)*n+cross(r.xyz,n));
        float alpha=material[i][k]*rod.inv_dt*rod.inv_dt;
        float den=(wa+wb)*dot(g,g)+alpha;
        if (den<=1e-16) continue;
        float dl=(-C-alpha*l[k])/den;
        float bound=0.5/max(1e-12,max(wa,wb)*length(g));
        dl=clamp(dl,-bound,bound); l[k]+=dl;
        a=xpbd_p3_quat_integrate(a,-wa*dl*g,1);
        b=xpbd_p3_quat_integrate(b, wb*dl*g,1);
    }
    frame[i]=a; frame[j]=b; lambda[i]=l;
}

[shader("compute")][numthreads(256,1,1)]
void cosserat_commit(uint3 tid : SV_DispatchThreadID) {
    if (tid.x>=rod.segment_count) return;
    uint i=rod.segment_offset+tid.x; float4 q=frame[i], p=previous[i];
    if (dot(q,p)<0) q=-q;
    float3 v=2.0*rod.inv_dt*xpbd_p3_quat_mul(q,xpbd_p3_quat_conjugate(p)).xyz;
    omega[i]=float4(v*exp(-material[i].w*rod.dt),omega[i].w);
    orientation[i]=q;
}
