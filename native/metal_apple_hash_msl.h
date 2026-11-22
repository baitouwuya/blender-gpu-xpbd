// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "metal_apple_kernels.h"

#if defined(__APPLE__) && defined(__OBJC__)

static constexpr char apple_msl_sh_hash_push[] = R"MSL(
struct HashPC { uint tri_count_flags; int table_size; float inv_base_cell, inter_edge_cap; };
)MSL";

static constexpr char apple_msl_sh_count[] = R"MSL(
// Four header words: active levels, count/flags, base inverse and inter edge cap.
// Then bucket counts, garment masks, and one aligned int4 placement per primitive.
kernel void xpbd_sh_count(
    const device packed_int3* sim_tris    [[buffer(0)]],
    const device int* garment_id         [[buffer(1)]],
    const device packed_float3* pos      [[buffer(2)]],
    device int* words                    [[buffer(3)]],
    const device float2* garment_padding [[buffer(4)]],
    constant HashPC& pc                  [[buffer(30)]],
    uint t                                [[thread_position_in_grid]],
    uint local_id                         [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint active_levels;
    if (local_id == 0) atomic_store_explicit(&active_levels, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool any_inter = (pc.tri_count_flags & 0x80000000u) != 0u;
    bool inter_only = (pc.tri_count_flags & 0x40000000u) != 0u;
    if (t == 0) {
        words[1] = as_type<int>(pc.tri_count_flags);
        words[2] = as_type<int>(pc.inv_base_cell);
        words[3] = as_type<int>(pc.inter_edge_cap);
    }
    if (t < (pc.tri_count_flags & 0x3fffffffu)) {
        device int4* placements = reinterpret_cast<device int4*>(words + sc_meta_base(pc.table_size));
        int3 ids = int3(sim_tris[t]);
        int gid = garment_id[ids.x];
        float2 pads = garment_padding[gid];
        float pad = 1.000001f * max(inter_only ? 0.0f : pads.x, any_inter ? pads.y : 0.0f);
        if (pad > 0.0f) {
            float3 a = float3(pos[ids.x]), b = float3(pos[ids.y]), c = float3(pos[ids.z]);
            float3 lo = min(a, min(b, c)) - pad, hi = max(a, max(b, c)) + pad;
            float3 span = hi - lo;
            float scaled = max(span.x, max(span.y, span.z)) * pc.inv_base_cell;
            int level = scaled > 1.0f ? min(31, int((as_type<uint>(scaled) + 0x007fffffu) >> 23) - 127) : 0;
            int3 first, extent;
            for (;;) {
                float inv = sc_grid_inv_cell(pc.inv_base_cell, level);
                first = sc_grid_cell(lo, inv);
                extent = sc_grid_cell(hi, inv) - first;
                if (all(extent <= int3(1))) break;
                ++level;
            }
            placements[t] = int4(first, (level << 3) | extent.x | (extent.y << 1) | (extent.z << 2));
            atomic_fetch_or_explicit(&active_levels, 1u << uint(level), memory_order_relaxed);

            device atomic_uint* counts = reinterpret_cast<device atomic_uint*>(words + 4);
            device atomic_uint* masks = counts + pc.table_size;
            uint garment_bit = 1u << uint(min(gid, 31)); // ID 31 and above share a conservative bit.
            for (int z = 0; z <= extent.z; ++z) {
                for (int y = 0; y <= extent.y; ++y) {
                    for (int x = 0; x <= extent.x; ++x) {
                        int h = sc_hash_coord(first + int3(x, y, z), level, pc.table_size - 1);
                        atomic_fetch_add_explicit(counts + h, 1u, memory_order_relaxed);
                        if (any_inter) atomic_fetch_or_explicit(masks + h, garment_bit, memory_order_relaxed);
                    }
                }
            }
        } else {
            placements[t].w = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_id == 0) {
        uint bits = atomic_load_explicit(&active_levels, memory_order_relaxed);
        atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(words), bits, memory_order_relaxed);
    }
}
)MSL";

static constexpr char apple_msl_sh_scatter[] = R"MSL(
// Slot 0 remains reserved in the host binding table; scatter needs only placement and scan output.
kernel void xpbd_sh_scatter(
    const device int4* words                 [[buffer(1)]],
    device atomic_uint* cell_write_heads    [[buffer(2)]],
    device uint4* sorted_refs                [[buffer(3)]],
    constant HashPC& pc                      [[buffer(30)]],
    uint t                                    [[thread_position_in_grid]]) {
    if (t >= (pc.tri_count_flags & 0x3fffffffu)) return;
    // Header and both bucket planes leave the placements aligned to 16 bytes.
    int4 placement = words[sc_meta_base(pc.table_size) / 4 + t];
    int code = placement.w;
    if (code < 0) return;
    int level = code >> 3;
    for (int z = 0; z <= ((code >> 2) & 1); ++z) {
        for (int y = 0; y <= ((code >> 1) & 1); ++y) {
            for (int x = 0; x <= (code & 1); ++x) {
                int3 cell = placement.xyz + int3(x, y, z);
                int h = sc_hash_coord(cell, level, pc.table_size - 1);
                uint dst = atomic_fetch_add_explicit(cell_write_heads + h, 1u, memory_order_relaxed);
                sorted_refs[dst] = uint4(sc_ref_x(cell.x, level) | uint(x | (y << 1) | (z << 2)),
                                         uint(cell.y), uint(cell.z), t);
            }
        }
    }
}
)MSL";

static constexpr char apple_msl_sh_apply_sc[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ApplySelfCollisionPC { int num_verts, pad; };

kernel void xpbd_sh_apply_sc(
    const device packed_int3* sc_accum_xyz   [[buffer(0)]],
    const device int* sc_accum_cnt           [[buffer(1)]],
    device packed_float3* pos                [[buffer(2)]],
    device packed_float3* sc_normal          [[buffer(3)]],
    device float* sc_pushed                  [[buffer(4)]],
    constant ApplySelfCollisionPC& pc        [[buffer(30)]],
    uint i                                     [[thread_position_in_grid]]) {
    if (i >= uint(pc.num_verts)) return;
    int cnt = sc_accum_cnt[i];
    if (cnt <= 0) return;
    float inv_c = (1.0f / 1048576.0f) / float(cnt);
    float3 delta = float3(int3(sc_accum_xyz[i])) * inv_c;
    float dlen = length(delta);
    if (dlen > 1e-7f) {
        pos[i] = packed_float3(float3(pos[i]) + delta);
        sc_normal[i] = packed_float3(delta / dlen);
        sc_pushed[i] += dlen;
    }
}
)MSL";

inline constexpr auto g_apple_msl_sh_count = apple_msl_source(apple_msl_sc_grid, apple_msl_sh_hash_push, apple_msl_sh_count);
inline constexpr auto g_apple_msl_sh_scatter = apple_msl_source(apple_msl_sc_grid, apple_msl_sh_hash_push, apple_msl_sh_scatter);

#endif
