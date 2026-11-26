// SPDX-License-Identifier: GPL-2.0-or-later
#define XPBD_JOINT_POST 1
#include "rigid_joint_constraints.slang"

[shader("compute")] [numthreads(256,1,1)]
void rigid_joint_clear(uint3 tid: SV_DispatchThreadID) {
    if (tid.x>=jp.joint_color_count) return;
    uint j=jp.joint_offset+tid.x;
    if ((jointFlags[j]&BROKEN)!=0) return;
    lambdas[2*j]=0; lambdas[2*j+1]=float4(0,0,0,jp.inv_dt);
}

// FluidRigid owns pose -> velocity (and subsequent drag impulses). Observe the
// committed pose here; applying lambda/h again would inject spurious momentum.
// Store coordinates in padding: bounds[0..3].w and material[0..1].w. Preserve
// impact-substep multipliers/diagnostics until the user explicitly rearms by update.
[shader("compute")] [numthreads(256,1,1)]
void rigid_joint_velocity(uint3 tid: SV_DispatchThreadID) {
    if (tid.x>=jp.joint_color_count) return;
    uint j=jp.joint_offset+tid.x;
    uint f=jointFlags[j];
    if ((f&BROKEN)!=0 && (f&IMPACT)==0) return;
    uint4 ep=endpoints[j]; Geometry g=geometry(j,loadBody(ep.x),loadBody(ep.y),true);
    for (uint r=0;r<6;++r) {
        float x=ep.z==4 && r!=0 ? 0 : rowAt(g,ep.z,r).x;
        if (r<4) bounds[4*j+r].w=x; else material[4*j+r-4].w=x;
    }
    if ((f&IMPACT)!=0) jointFlags[j]=f&~IMPACT;
}
