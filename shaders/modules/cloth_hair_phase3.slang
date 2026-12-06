// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/cloth_hair_contract.slang"
[[vk::binding(0,0)]] StructuredBuffer<float4> predicted;
[[vk::binding(1,0)]] StructuredBuffer<uint4> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> rest;
[[vk::binding(3,0)]] StructuredBuffer<float4> props;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> flags;
[[vk::binding(5,0)]] RWStructuredBuffer<float> lambdas;
[[vk::binding(6,0)]] StructuredBuffer<float4> pin_targets;

// Transient flags shared with phase3_hot.cu. Pending rows keep solving
// until the host can publish the matching face and constraint updates.
static const uint tear_candidate = 32u;
static const uint tear_pending = 64u;

float wrapped(float a) { return atan2(sin(a),cos(a)); }
// Shared sign convention with the dihedral projector. Rest.y is hinge height,
// not a rest angle. Signed distance rest lengths encode unilateral diagonals.
bool strain(uint c, out float delta) {
    uint4 v = indices[c];
    float3 e = predicted[v.y].xyz - predicted[v.x].xyz;
    float l = length(e);
    delta = 0;
    if ((cloth_hair_params.flags & 1u) == 0u) {
        delta = l - abs(rest[c].x);
        return true;
    }
    if (v.z == v.w || l < 1e-7) return false;
    float3 a = cross(e, predicted[v.z].xyz - predicted[v.x].xyz);
    float3 b = cross(predicted[v.w].xyz - predicted[v.x].xyz, e);
    if (min(length(a),length(b)) < max(1e-12,0.05*l*abs(rest[c].y))) return false;
    a = normalize(a); b = normalize(b);
    delta = wrapped(atan2(dot(cross(a,b),e/l),dot(a,b))-rest[c].x);
    return true;
}

[shader("compute")][numthreads(256,1,1)]
void cloth_hair_plastic_update(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= cloth_hair_params.constraint_count) return;
    uint c = cloth_hair_params.constraint_offset + tid.x;
    float4 r = rest[c], p = props[c];
    float delta;
    if ((flags[c] & (13u | tear_pending)) != 9u || p.z<=0 || !strain(c,delta)) return;
    bool bend = cloth_hair_params.flags != 0;
    if (abs(delta) <= p.z * (bend ? 1.0 : max(1e-6,abs(r.x)))) return;
    float creep = delta * (1-exp(-p.w*cloth_hair_params.dt));
    float limit = cloth_hair_params.compliance;
    if (bend) r.x = wrapped(r.z + clamp(wrapped(r.x-r.z)+creep,-limit,limit));
    else {
        float orig = abs(r.z);
        r.x = (r.z < 0 ? -1 : 1) * clamp(abs(r.x)+creep, orig*max(0.0,1-limit),orig*(1+limit));
    }
    rest[c] = r; lambdas[c] = 0;
}

// Flag-bank scratch: frame count, old count, accepted IDs, block totals.
// Only the (short) block-prefix pass is serial. Scheduling order never
// determines which rows fit in the budget.
groupshared uint block_total;
groupshared uint ranks[256];
[shader("compute")][numthreads(256,1,1)]
void cloth_hair_tear_mark(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint base = cloth_hair_params.render_offset, cap = cloth_hair_params.render_count;
    uint begin = cloth_hair_params.constraint_offset, n = cloth_hair_params.constraint_count;
    uint blocks=base+2+cap;
    uint stage = cloth_hair_params.flags >> 1;
    if (stage==1u) {
        if (tid.x != 0) return;
        uint count = flags[base];
        flags[base+1]=count;
        if(count==cap)return;
        for (uint g=0;g<1+(n-1)/256;++g) {
            uint v=flags[blocks+g];
            uint take=min(v,cap-count);
            flags[blocks+g]=count;
            count+=take;
        }
        flags[base]=count; return;
    }
    uint c=begin+tid.x;
    if(stage==0u){
        if(flags[base]==cap)return;
        if(lane==0)block_total=0;
        GroupMemoryBarrierWithGroupSync();
        if(tid.x<n){
            float d;
            if ((flags[c] & (5u | tear_pending)) == 1u && strain(c, d)) {
                bool bend = (cloth_hair_params.flags & 1u) != 0u;
                float rest_length = abs(rest[c].x);
                float threshold = cloth_hair_params.thickness;
                // Measure tensile fracture against the original material length.
                float material_length = abs(rest[c].z);
                bool exceeded = bend ? abs(d) > threshold :
                    material_length > 0.0 && d + (rest_length - material_length) > threshold * material_length;
                if (exceeded) {
                    flags[c] |= tear_candidate;
                    InterlockedAdd(block_total, 1u);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0)flags[blocks+group.x]=block_total;
        return;
    }
    if(flags[base]==flags[base+1])return;
    uint selected=0;
    if(tid.x<n)selected=(flags[c] & tear_candidate) != 0u ? 1u:0u;
    ranks[lane]=selected;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=1;stride<256;stride*=2){
        uint add=lane>=stride ? ranks[lane-stride]:0;
        GroupMemoryBarrierWithGroupSync();
        ranks[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    if(selected==0)return;
    uint start=flags[blocks+group.x], rank=ranks[lane]-1, f=flags[c] & ~tear_candidate;
    if(rank<cap-start){flags[base+2+start+rank]=c;f|=tear_pending;}
    flags[c]=f;
}
