// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"
[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(1,0)]] StructuredBuffer<uint4> indices;
[[vk::binding(2,0)]] StructuredBuffer<float4> inv0;
[[vk::binding(3,0)]] StructuredBuffer<float4> inv1;
[[vk::binding(4,0)]] StructuredBuffer<float4> inv2;
[[vk::binding(5,0)]] StructuredBuffer<float4> material;
[[vk::binding(6,0)]] StructuredBuffer<float4> params;
[[vk::binding(7,0)]] RWStructuredBuffer<float4> lambdas;
[[vk::binding(8,0)]] StructuredBuffer<uint4> tet_meta;

void project_row(uint thread, bool hydro) {
    if (thread>=sb.tet_color_count) return;
    uint t=sb.tet_offset+sb.tet_color_begin+thread;
    if ((tet_meta[t].y & 1u)==0 || material[t].x<=0) return;
    uint4 ids=indices[t]; float4 row=params[t];
    float compliance=hydro ? row.x : row.y;
    if (compliance==0) return; // absent shear energy for mu=0
    float4 x0=pred[ids.x], x1=pred[ids.y], x2=pred[ids.z], x3=pred[ids.w];
    float3 a=x1.xyz-x0.xyz,b=x2.xyz-x0.xyz,c=x3.xyz-x0.xyz;
    float4 u=inv0[t],v=inv1[t],w=inv2[t];
    float3 f=xpbd_p3_mat3_mul(a,b,c,u.xyz), g=xpbd_p3_mat3_mul(a,b,c,v.xyz), h=xpbd_p3_mat3_mul(a,b,c,w.xyz);
    float value, previous;
    float3 df,dg,dh;
    if (hydro) {
        df=cross(g,h); dg=cross(h,f); dh=cross(f,g);
        value=dot(f,df)-row.z; previous=u.w-row.z;
    } else {
        float norm=sqrt(dot(f,f)+dot(g,g)+dot(h,h));
        if (norm<1e-8) return;
        value=norm; previous=v.w; df=f/norm; dg=g/norm; dh=h/norm;
    }
    // Each position gradient is a column of dC/dF * transpose(Dm^-1).
    float3 g1=df*u.x+dg*v.x+dh*w.x, g2=df*u.y+dg*v.y+dh*w.y, g3=df*u.z+dg*v.z+dh*w.z;
    float3 g0=-(g1+g2+g3);
    float mass=x0.w*dot(g0,g0)+x1.w*dot(g1,g1)+x2.w*dot(g2,g2)+x3.w*dot(g3,g3);
    if (mass==0) return;
    float4 state=lambdas[t]; float L=hydro ? state.x : state.y;
    float alpha=compliance*sb.inv_dt*sb.inv_dt, rate=row.w*sb.inv_dt;
    float delta=-(value+alpha*L+rate*(value-previous))/(alpha+(1+rate)*mass);
    pred[ids.x]=float4(x0.xyz+x0.w*delta*g0,x0.w); pred[ids.y]=float4(x1.xyz+x1.w*delta*g1,x1.w);
    pred[ids.z]=float4(x2.xyz+x2.w*delta*g2,x2.w); pred[ids.w]=float4(x3.xyz+x3.w*delta*g3,x3.w);
    if (hydro) state.x+=delta; else state.y+=delta;
    lambdas[t]=state;
}
[shader("compute")] [numthreads(256,1,1)]
void soft_body_solve_tet_hydro(uint3 tid:SV_DispatchThreadID) { project_row(tid.x,true); }
[shader("compute")] [numthreads(256,1,1)]
void soft_body_solve_tet_deviatoric(uint3 tid:SV_DispatchThreadID) { project_row(tid.x,false); }
