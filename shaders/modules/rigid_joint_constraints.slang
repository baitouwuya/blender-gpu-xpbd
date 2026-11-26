// SPDX-License-Identifier: GPL-2.0-or-later
// The post TU includes these declarations/helpers, not these entry points.
#include "../common/phase3_contract.slang"
[[vk::push_constant]] ConstantBuffer<XpbdRigidJointParams> jp;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> poses; // 15 float4 per RigidBodyGpuState
[[vk::binding(1,0)]] StructuredBuffer<uint4> endpoints;
[[vk::binding(2,0)]] StructuredBuffer<float4> frames;
[[vk::binding(3,0)]] StructuredBuffer<uint4> modes;
[[vk::binding(4,0)]] RWStructuredBuffer<float4> bounds;
[[vk::binding(5,0)]] RWStructuredBuffer<float4> material;
[[vk::binding(6,0)]] StructuredBuffer<float4> targets;
[[vk::binding(7,0)]] StructuredBuffer<float4> speeds;
[[vk::binding(8,0)]] StructuredBuffer<float4> springs;
[[vk::binding(9,0)]] StructuredBuffer<float4> thresholds;
[[vk::binding(10,0)]] RWStructuredBuffer<float4> lambdas;
[[vk::binding(11,0)]] RWStructuredBuffer<uint> jointFlags;
[[vk::binding(12,0)]] RWStructuredBuffer<uint> breakWords;

static const uint BROKEN = 0x80000000u, IMPACT = 0x40000000u;
static const float PI = 3.141592653589793;
float wrapped(float a) { return a - (2*PI)*floor((a+PI)/(2*PI)); }
float3 basis(uint k) { return float3(k==0 ? 1:0,k==1 ? 1:0,k==2 ? 1:0); }
struct Body { float3 x, oldX; float4 q, oldQ; float im; float3 i0,i1,i2; };
Body loadBody(uint index) {
    Body b = (Body)0;
    if (index == 0xffffffffu) { b.oldQ.w = b.q.w = 1; return b; }
    uint t = 15*index;
    float4 com = poses[t];
    b.oldX = com.xyz; b.oldQ = poses[t+1];
    b.x = poses[t+4].xyz; b.q = poses[t+5];
    b.im = ((asuint(poses[t+2].w)&1u)==0) ? max(com.w,0.0) : 0;
    float4 v = poses[t+11];
    b.i0 = poses[t+10].yzw; b.i1 = v.xyz; b.i2 = float3(v.w,poses[t+12].xy);
    return b;
}
float3 ii(Body b, float3 v) {
    if (b.im<=0) return 0;
    float3 l = xpbd_p3_quat_rotate(xpbd_p3_quat_conjugate(b.q),v);
    return xpbd_p3_quat_rotate(b.q,float3(dot(b.i0,l),dot(b.i1,l),dot(b.i2,l)));
}
struct Geometry { float3 ra,rb,dx; float4 qa,rel; };
Geometry geometry(uint j, Body a, Body b, bool previous) {
    float4 u = previous ? a.oldQ : a.q, v = previous ? b.oldQ : b.q;
    Geometry g;
    g.ra=xpbd_p3_quat_rotate(u,frames[4*j].xyz); g.rb=xpbd_p3_quat_rotate(v,frames[4*j+1].xyz);
    g.dx=(previous ? a.oldX-b.oldX : a.x-b.x)+g.ra-g.rb;
    g.qa=xpbd_p3_quat_mul(u,frames[4*j+2]);
    g.rel=xpbd_p3_quat_shortest(xpbd_p3_quat_normalize(xpbd_p3_quat_mul(xpbd_p3_quat_conjugate(g.qa),xpbd_p3_quat_mul(v,frames[4*j+3]))));
    if (g.rel.w==0) {
        // q and -q must take the same meridian even at exactly pi.
        float3 vabs=abs(g.rel.xyz);
        uint k=vabs.x>=max(vabs.y,vabs.z) ? 0u : (vabs.y>=vabs.z ? 1u : 2u);
        if (g.rel[k]<0) g.rel=-g.rel;
    }
    return g;
}

// Gradient of a component of log(R) under a left perturbation, J_l^-T e.
float3 logGrad(float3 phi, float3 e) {
    float s=length(phi), h=s*0.5;
    float k=s<0.01 ? (1.0/12.0+s*s/720.0) : (1.0-h*cos(h)/sin(h))/(s*s);
    return e+0.5*cross(phi,e)+k*cross(phi,cross(phi,e));
}
struct Row { float x; float3 n,ja,jb; };
Row rowAt(Geometry g, uint kind, uint r) {
    Row z=(Row)0;
    if (r<3) {
        z.n=xpbd_p3_quat_rotate(g.qa,basis(r));
        if (kind==4) {
            z.x=length(g.dx);
            if (z.x>1e-12) z.n=g.dx/z.x; // coincident endpoints: deterministic positive radial escape
            z.ja=cross(g.ra,z.n);
        } else {
            z.x=dot(z.n,g.dx);
            z.ja=cross(g.ra,z.n)+cross(z.n,g.dx); // frame A's axis also rotates
        }
        z.jb=-cross(g.rb,z.n);
        return z;
    }
    float3 grad;
    if (kind==1 || kind==2) {
        // R = swing * twist about local X. Twist is undefined exactly at reverse alignment;
        // leave it inactive there and use the relative quaternion's actual swing meridian.
        float4 q=g.rel;
        float t2=q.w*q.w+q.x*q.x;
        float4 t=t2>1e-10 ? float4(q.x,0,0,q.w)*rsqrt(t2) : float4(0,0,0,1);
        float3 u=xpbd_p3_quat_rotate(q,float3(1,0,0));
        float3 gt=t2>1e-10 ? float3(1,(q.w*q.z+q.x*q.y)/t2,(q.x*q.z-q.w*q.y)/t2) : float3(0);
        if (r==3) { z.x=2*atan2(t.x,t.w); grad=gt; }
        else {
            float3 swing=xpbd_p3_quat_log(xpbd_p3_quat_mul(q,xpbd_p3_quat_conjugate(t)));
            float angle=length(swing.yz);
            float3 e=r==6 ? (angle>1e-8 ? float3(0,swing.yz/angle) : float3(0,1,0)) : basis(r-3);
            z.x=dot(e,swing);
            float3 gs=logGrad(swing,e);
            grad=r==6 ? e : gs-gt*dot(gs,u); // radial swing angle has unit gradient
        }
    } else {
        float3 phi=xpbd_p3_quat_log(g.rel), e=basis(r-3);
        z.x=dot(e,phi); grad=logGrad(phi,e);
    }
    z.jb=xpbd_p3_quat_rotate(g.qa,grad); z.ja=-z.jb;
    return z;
}

// Eliminate the parallel implicit spring and dashpot in one multiplier per row.
// Trial (no stop) selects the unilateral active set, including release of old lambda.
float deltaRow(float x,float travel,float w,float old,uint mode,float lo,float hi,
               float comp,float damp,float target,float speed,float k,bool twist) {
    float h=jp.dt;
    float motorError=twist ? wrapped(x-target) : x-target;
    float sk=k*h*h, sd=damp*h;
    float rhs=old+sk*motorError+sd*(travel-speed*h), slope=sk+sd;
    float trial=-rhs/(1+w*slope), y=x+w*trial;
    if (mode==0 || (mode==1 && y>=lo && y<=hi)) return trial;
    float bound=mode==2 ? 0 : clamp(y,lo,hi);
    float alpha=comp*jp.inv_dt*jp.inv_dt;
    return (bound-x-alpha*rhs)/(w+alpha*(1+w*slope));
}

#ifndef XPBD_JOINT_POST
[shader("compute")] [numthreads(256,1,1)]
void rigid_joint_solve(uint3 tid: SV_DispatchThreadID) {
    if (tid.x>=jp.joint_color_count) return;
    uint j=jp.joint_color_begin+tid.x, f=jointFlags[j];
    if ((f&BROKEN)!=0) return;
    uint4 ep=endpoints[j]; Body a=loadBody(ep.x), b=loadBody(ep.y);
    Geometry prev=geometry(j,a,b,true);
    float4 l0=lambdas[2*j], l1=lambdas[2*j+1];
    bool cone=modes[2*j+1].w!=0;
    for (uint r=0;r<(ep.z==4 ? 1u : (cone ? 7u : 6u));++r) {
        uint group=r<3 ? 0u : 1u, axis=r==6 ? 1u : r%3;
        uint m=modes[2*j+group][axis];
        if (cone && (r==4 || r==5)) m=0;
        float lo=bounds[4*j+2*group][axis], hi=bounds[4*j+2*group+1][axis];
        if (r==6) { m=1; lo=0; }
        float k=(f&1u)!=0 && m!=2 && r!=6 ? springs[2*j+group][axis] : 0;
        float damp=material[4*j+2+group][axis];
        if (cone && (r==4 || r==5) && k==0) damp=0;
        if (m==0 && k==0 && damp==0) continue;
        Row z=rowAt(geometry(j,a,b,false),ep.z,r);
        float3 ia=ii(a,z.ja), ib=ii(b,z.jb);
        float w=(a.im+b.im)*dot(z.n,z.n)+dot(ia,z.ja)+dot(ib,z.jb);
        if (w<=0) continue;
        float speed=(f&1u)!=0 && m!=2 && r!=6 ? speeds[2*j+group][axis] : 0;
        float target=targets[2*j+group][axis]+(jp.time-thresholds[j].z)*speed;
        bool twist=(ep.z==1 || ep.z==2) && r==3;
        if (m==1) { if (target<lo || target>hi) speed=0; target=clamp(target,lo,hi); }
        float travel=z.x-rowAt(prev,ep.z,r).x;
        if (twist) travel=wrapped(travel);
        float old=r<4 ? l0[r&3] : l1[r&3];
        float dl=deltaRow(z.x,travel,w,old,m,lo,hi,material[4*j+group][axis],damp,target,speed,k,twist && m==0);
        if (r<4) l0[r]+=dl; else l1[r-4]+=dl;
        if (a.im>0) { a.x+=a.im*dl*z.n; a.q=xpbd_p3_quat_integrate(a.q,ia*dl,1.0); }
        if (b.im>0) { b.x-=b.im*dl*z.n; b.q=xpbd_p3_quat_integrate(b.q,ib*dl,1.0); }
    }
    if (a.im>0) { poses[15*ep.x+4].xyz=a.x; poses[15*ep.x+5]=a.q; }
    if (b.im>0) { poses[15*ep.y+4].xyz=b.x; poses[15*ep.y+5]=b.q; }
    lambdas[2*j]=l0; lambdas[2*j+1]=l1;
}

// One writer per 32-bit word; no float or integer atomics even on simultaneous breaks.
[shader("compute")] [numthreads(64,1,1)]
void rigid_joint_break(uint3 tid: SV_DispatchThreadID) {
    if (tid.x>=jp.joint_color_count) return;
    uint word=jp.joint_offset+tid.x, first=32*word;
    if (first>=jp.joint_count) return;
    uint bits=breakWords[word];
    for (uint j=first;j<min(first+32,jp.joint_count);++j) {
        uint f=jointFlags[j];
        if ((f&(2u|BROKEN))!=2u) continue;
        float4 a=lambdas[2*j], b=lambdas[2*j+1];
        uint4 ep=endpoints[j]; Geometry g=geometry(j,loadBody(ep.x),loadBody(ep.y),false);
        float3 torque=0;
        if (ep.z!=4) {
            for (uint r=3;r<(modes[2*j+1].w!=0 ? 7u : 6u);++r)
                torque+=rowAt(g,ep.z,r).jb*(r==3 ? a.w : b[r&3]);
        }
        float2 cap=thresholds[j].xy*jp.dt*jp.dt;
        if ((cap.x>0 && length(a.xyz)>cap.x) || (cap.y>0 && length(torque)>cap.y)) {
            bits|=1u<<(j-first); jointFlags[j]=f|BROKEN|IMPACT;
        }
    }
    breakWords[word]=bits;
}
#endif
