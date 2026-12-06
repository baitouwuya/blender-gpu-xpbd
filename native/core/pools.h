// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Dynamic 2x-Growable GPU State Pools
//
// Eliminates all v0.2.6 hard limits (300k particles, 16 rigid bodies, 16 outflows):
//   - ParticlePool   : Unified SoA GPU buffers with on-demand fluid/pin allocations
//   - RigidBodyPool  : Unbounded 6-DOF rigid bodies + separate SDF/hull pools + 6x6 Schur accumulators
//   - ConstraintBank : Graph-colored constraints with writable rest_state & ACTIVE|BROKEN mask
#pragma once

#include "../include/xpbd_world_capi.h"
#include "../rhi/rhi.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace xpbd::core {

struct alignas(16) Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    float& operator[](size_t index) {
        return (&x)[index];
    }
    const float& operator[](size_t index) const {
        return (&x)[index];
    }
};
static_assert(sizeof(Float4) == 16);

struct alignas(16) Uint4 {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
    uint32_t w = 0;
};
static_assert(sizeof(Uint4) == 16);

// Unified 6-DOF Rigid Body GPU State (cleanly decoupled from SDF/hull pools)
struct alignas(16) RigidBodyGpuState {
    Float4 com_inv_mass{};         // xyz = COM, w = inv_mass
    Float4 rot_xyzw{0, 0, 0, 1};   // unit quaternion xyzw
    Float4 vel_flags{};            // xyz = linear vel, w = bitcast flags
    Float4 omega_shape{};          // xyz = angular vel, w = bitcast shape kind
    Float4 pred_com_sdf_off{};     // xyz = predicted COM, w = bitcast sdf_pool offset
    Float4 pred_rot_xyzw{0, 0, 0, 1};
    Float4 shape_params{};          // x = radius, y = sdf inverse cell, z = bound radius, w = bitcast shape type
    Float4 sdf_origin{};            // local SDF origin
    float inertia_body[9] = {};
    float inv_inertia_body[9] = {};
    uint32_t entity_id = 0;
    uint32_t sdf_count = 0;
    uint32_t hull_offset = 0;
    uint32_t hull_count = 0;
    uint32_t sdf_nx = 0;
    uint32_t sdf_ny = 0;
    uint32_t sdf_nz = 0;
    uint32_t shape_type = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(RigidBodyGpuState) == 240);

// Constraint flags (Phase 3+ tearing / plasticity ready without graph recoloring)
enum ConstraintFlags : uint32_t {
    XPBD_CONSTRAINT_ACTIVE = 1u << 0,
    XPBD_CONSTRAINT_TENSION_ONLY = 1u << 1,
    XPBD_CONSTRAINT_BROKEN = 1u << 2,
    XPBD_CONSTRAINT_PLASTIC = 1u << 3,
    XPBD_CONSTRAINT_HAIR_COHESION = 1u << 4,
};

inline uint32_t next_grown_capacity(uint32_t current, uint32_t required, uint32_t floor_cap) {
    if (required <= current) return current;
    uint64_t cap = std::max<uint64_t>(current, floor_cap);
    if (cap == 0) cap = floor_cap;
    while (cap < required) {
        cap *= 2ULL;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(cap, 0x7FFFFFFFULL));
}

inline bool grow_gpu_buffer(
    rhi::RhiDevice& dev,
    rhi::RhiBuffer& buf,
    size_t old_valid_bytes,
    size_t new_byte_size,
    const char* label,
    std::string& err
) {
    rhi::RhiBuffer fresh = dev.create_buffer(new_byte_size, rhi::RHI_BUFFER_DEFAULT, label, err);
    if (!fresh.valid()) return false;
    if (buf.valid() && old_valid_bytes > 0) {
        const size_t copy_bytes = std::min(old_valid_bytes, new_byte_size);
        if (!dev.copy_buffer_sync(buf, 0, fresh, 0, copy_bytes, err)) {
            dev.destroy_buffer(fresh);
            return false;
        }
    }
    dev.destroy_buffer(buf);
    buf = fresh;
    return true;
}

// All pool growth, topology repacks and descriptor replacement must happen
// outside mapped-view lifetimes.  Keep this check centralized so new Phase 3
// pools cannot accidentally invent a weaker lifetime rule than v1 pools.
inline bool assert_no_active_mappings(
    rhi::RhiDevice& dev,
    const char* operation,
    std::string& err
) {
    if (dev.active_mapping_count() > 0) {
        err = std::string(operation ? operation : "Pool mutation") +
            " is forbidden while a buffer mapping is active";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Unified Dynamic ParticlePool (SoA on GPU, 2x growth, on-demand optional arrays)
// ---------------------------------------------------------------------------
class ParticlePool {
public:
    uint32_t count = 0;
    uint32_t capacity = 0;
    bool has_fluid_storage = false;
    bool has_pin_storage = false;
    bool has_wetness_storage = false;

    // Core SoA buffers (always allocated when capacity > 0)
    rhi::RhiBuffer pos{};
    rhi::RhiBuffer prev_pos{};
    rhi::RhiBuffer pred_pos{};
    rhi::RhiBuffer vel{};
    rhi::RhiBuffer ext_force{};
    rhi::RhiBuffer meta{};

    // On-demand optional SoA buffers (RFC memory-on-demand principle)
    rhi::RhiBuffer lambda_density{}; // Fluid / Granular only
    rhi::RhiBuffer pos_delta{};       // Fluid sorted XPBD correction scratch
    rhi::RhiBuffer free_slots{};     // Fluid inflow/outflow slot reuse
    rhi::RhiBuffer free_top{};       // atomic_int top-of-stack counter
    rhi::RhiBuffer active{};         // uint32_t active mask for fluid slot recycling
    rhi::RhiBuffer pin_target{};     // Cloth / Hair / SoftBody pins only
    rhi::RhiBuffer wetness{};        // Cloth / Hair wetness in [0, 1], Phase 2A only

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(pos);
        dev->destroy_buffer(prev_pos);
        dev->destroy_buffer(pred_pos);
        dev->destroy_buffer(vel);
        dev->destroy_buffer(ext_force);
        dev->destroy_buffer(meta);
        dev->destroy_buffer(lambda_density);
        dev->destroy_buffer(pos_delta);
        dev->destroy_buffer(free_slots);
        dev->destroy_buffer(free_top);
        dev->destroy_buffer(active);
        dev->destroy_buffer(pin_target);
        dev->destroy_buffer(wetness);
        count = 0;
        capacity = 0;
        has_fluid_storage = false;
        has_pin_storage = false;
        has_wetness_storage = false;
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "ParticlePool growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 256u);
        const size_t valid_f4 = static_cast<size_t>(count) * sizeof(Float4);
        const size_t valid_u4 = static_cast<size_t>(count) * sizeof(Uint4);
        const size_t valid_f1 = static_cast<size_t>(count) * sizeof(float);
        const size_t new_f4 = static_cast<size_t>(new_cap) * sizeof(Float4);
        const size_t new_u4 = static_cast<size_t>(new_cap) * sizeof(Uint4);
        const size_t new_f1 = static_cast<size_t>(new_cap) * sizeof(float);

        if (!grow_gpu_buffer(dev, pos, valid_f4, new_f4, "ParticlePool.pos", err) ||
            !grow_gpu_buffer(dev, prev_pos, valid_f4, new_f4, "ParticlePool.prev_pos", err) ||
            !grow_gpu_buffer(dev, pred_pos, valid_f4, new_f4, "ParticlePool.pred_pos", err) ||
            !grow_gpu_buffer(dev, vel, valid_f4, new_f4, "ParticlePool.vel", err) ||
            !grow_gpu_buffer(dev, ext_force, valid_f4, new_f4, "ParticlePool.ext_force", err) ||
            !grow_gpu_buffer(dev, meta, valid_u4, new_u4, "ParticlePool.meta", err)) {
            return false;
        }
        if (has_fluid_storage) {
            if (!grow_gpu_buffer(dev, lambda_density, valid_f1, new_f1, "ParticlePool.lambda_density", err) ||
                !grow_gpu_buffer(dev, pos_delta, valid_f4, new_f4, "ParticlePool.pos_delta", err) ||
                !grow_gpu_buffer(dev, free_slots, static_cast<size_t>(count) * sizeof(uint32_t),
                                 static_cast<size_t>(new_cap) * sizeof(uint32_t), "ParticlePool.free_slots", err) ||
                !grow_gpu_buffer(dev, active, static_cast<size_t>(count) * sizeof(uint32_t),
                                 static_cast<size_t>(new_cap) * sizeof(uint32_t), "ParticlePool.active", err)) {
                return false;
            }
        }
        if (has_pin_storage) {
            if (!grow_gpu_buffer(dev, pin_target, valid_f4, new_f4, "ParticlePool.pin_target", err)) {
                return false;
            }
        }
        if (has_wetness_storage) {
            if (!grow_gpu_buffer(dev, wetness, valid_f1, new_f1, "ParticlePool.wetness", err)) {
                return false;
            }
        }
        if (!dev.zero_buffer(pos, valid_f4, new_f4 - valid_f4, err) ||
            !dev.zero_buffer(prev_pos, valid_f4, new_f4 - valid_f4, err) ||
            !dev.zero_buffer(pred_pos, valid_f4, new_f4 - valid_f4, err) ||
            !dev.zero_buffer(vel, valid_f4, new_f4 - valid_f4, err) ||
            !dev.zero_buffer(ext_force, valid_f4, new_f4 - valid_f4, err) ||
            !dev.zero_buffer(meta, valid_u4, new_u4 - valid_u4, err)) return false;
        if (has_fluid_storage &&
            (!dev.zero_buffer(lambda_density, valid_f1, new_f1 - valid_f1, err) ||
             !dev.zero_buffer(pos_delta, valid_f4, new_f4 - valid_f4, err) ||
             !dev.zero_buffer(free_slots, static_cast<size_t>(count) * sizeof(uint32_t),
                              static_cast<size_t>(new_cap - count) * sizeof(uint32_t), err) ||
             !dev.zero_buffer(active, static_cast<size_t>(count) * sizeof(uint32_t),
                              static_cast<size_t>(new_cap - count) * sizeof(uint32_t), err))) return false;
        if (has_pin_storage && !dev.zero_buffer(pin_target, valid_f4, new_f4 - valid_f4, err)) return false;
        if (has_wetness_storage && !dev.zero_buffer(wetness, valid_f1, new_f1 - valid_f1, err)) return false;
        capacity = new_cap;
        return true;
    }

    bool enable_fluid_storage(rhi::RhiDevice& dev, std::string& err) {
        if (has_fluid_storage) return true;
        if (!assert_no_active_mappings(dev, "ParticlePool fluid-storage allocation", err)) return false;
        const uint32_t cap = std::max(capacity, 256u);
        if (capacity == 0 && !ensure_capacity(dev, cap, err)) return false;
        const size_t bytes_f1 = static_cast<size_t>(capacity) * sizeof(float);
        if (!grow_gpu_buffer(dev, lambda_density, 0, bytes_f1, "ParticlePool.lambda_density", err) ||
            !grow_gpu_buffer(dev, pos_delta, 0, static_cast<size_t>(capacity) * sizeof(Float4), "ParticlePool.pos_delta", err) ||
            !grow_gpu_buffer(dev, free_slots, 0, static_cast<size_t>(capacity) * sizeof(uint32_t), "ParticlePool.free_slots", err) ||
            !grow_gpu_buffer(dev, active, 0, static_cast<size_t>(capacity) * sizeof(uint32_t), "ParticlePool.active", err) ||
            !grow_gpu_buffer(dev, free_top, 0, sizeof(int32_t), "ParticlePool.free_top", err)) {
            return false;
        }
        if (!dev.zero_buffer(lambda_density, 0, bytes_f1, err) ||
            !dev.zero_buffer(pos_delta, 0, static_cast<size_t>(capacity) * sizeof(Float4), err) ||
            !dev.zero_buffer(free_slots, 0, static_cast<size_t>(capacity) * sizeof(uint32_t), err) ||
            !dev.zero_buffer(active, 0, static_cast<size_t>(capacity) * sizeof(uint32_t), err) ||
            !dev.zero_buffer(free_top, 0, sizeof(int32_t), err)) {
            return false;
        }
        has_fluid_storage = true;
        return true;
    }

    bool enable_pin_storage(rhi::RhiDevice& dev, std::string& err) {
        if (has_pin_storage) return true;
        if (!assert_no_active_mappings(dev, "ParticlePool pin-storage allocation", err)) return false;
        const uint32_t cap = std::max(capacity, 256u);
        if (capacity == 0 && !ensure_capacity(dev, cap, err)) return false;
        const size_t bytes_f4 = static_cast<size_t>(capacity) * sizeof(Float4);
        if (!grow_gpu_buffer(dev, pin_target, 0, bytes_f4, "ParticlePool.pin_target", err)) {
            return false;
        }
        if (!dev.zero_buffer(pin_target, 0, bytes_f4, err)) {
            return false;
        }
        has_pin_storage = true;
        return true;
    }

    bool enable_wetness_storage(rhi::RhiDevice& dev, std::string& err) {
        if (has_wetness_storage) return true;
        if (!assert_no_active_mappings(dev, "ParticlePool wetness-storage allocation", err)) return false;
        const uint32_t cap = std::max(capacity, 256u);
        if (capacity == 0 && !ensure_capacity(dev, cap, err)) return false;
        if (!grow_gpu_buffer(dev, wetness, 0, static_cast<size_t>(capacity) * sizeof(float), "ParticlePool.wetness", err)) {
            return false;
        }
        if (!dev.zero_buffer(wetness, 0, static_cast<size_t>(capacity) * sizeof(float), err)) return false;
        has_wetness_storage = true;
        return true;
    }

    rhi::RhiBuffer buffer_for_semantic(XpbdBufferSemantic sem, uint32_t& out_stride) const {
        switch (sem) {
            case XPBD_BUFFER_POS: out_stride = sizeof(Float4); return pos;
            case XPBD_BUFFER_PREV_POS: out_stride = sizeof(Float4); return prev_pos;
            case XPBD_BUFFER_PRED_POS: out_stride = sizeof(Float4); return pred_pos;
            case XPBD_BUFFER_VEL: out_stride = sizeof(Float4); return vel;
            case XPBD_BUFFER_EXT_FORCE: out_stride = sizeof(Float4); return ext_force;
            case XPBD_BUFFER_META: out_stride = sizeof(Uint4); return meta;
            case XPBD_BUFFER_LAMBDA_DENSITY: out_stride = sizeof(float); return lambda_density;
            case XPBD_BUFFER_PIN_TARGET: out_stride = sizeof(Float4); return pin_target;
            case XPBD_BUFFER_ACTIVE: out_stride = sizeof(uint32_t); return active;
            case XPBD_BUFFER_WETNESS: out_stride = sizeof(float); return wetness;
            default: out_stride = 0; return {};
        }
    }
};

// Shared force-field storage. Modules receive the same GPU buffers through the
// module context instead of maintaining independent copies of scene fields.
class ForceFieldPool {
public:
    uint32_t count = 0;
    rhi::RhiBuffer data{}; // Float4[4 * count]: position, direction, params, reserved
    rhi::RhiBuffer meta{}; // Uint4[count]: kind, phase mask, flags, reserved

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(data);
        dev->destroy_buffer(meta);
        count = 0;
    }

    bool upload(rhi::RhiDevice& dev, const std::vector<XpbdForceField>& fields, std::string& err) {
        if (!assert_no_active_mappings(dev, "ForceFieldPool upload", err)) return false;
        const uint32_t next_count = static_cast<uint32_t>(fields.size());
        const size_t data_bytes = std::max<size_t>(1u, static_cast<size_t>(next_count) * 4u) * sizeof(Float4);
        const size_t meta_bytes = std::max<size_t>(1u, static_cast<size_t>(next_count)) * sizeof(Uint4);
        if (!data.valid() || data.byte_size < data_bytes) {
            dev.destroy_buffer(data);
            data = dev.create_buffer(data_bytes, rhi::RHI_BUFFER_DEFAULT, "ForceFieldPool.data", err);
            if (!data.valid()) return false;
        }
        if (!meta.valid() || meta.byte_size < meta_bytes) {
            dev.destroy_buffer(meta);
            meta = dev.create_buffer(meta_bytes, rhi::RHI_BUFFER_DEFAULT, "ForceFieldPool.meta", err);
            if (!meta.valid()) return false;
        }
        if (next_count > 0) {
            std::vector<Float4> packed;
            std::vector<Uint4> packed_meta;
            packed.reserve(static_cast<size_t>(next_count) * 4u);
            packed_meta.reserve(next_count);
            for (const XpbdForceField& field : fields) {
                packed.push_back(Float4{field.position[0], field.position[1], field.position[2], 0.0f});
                packed.push_back(Float4{field.direction[0], field.direction[1], field.direction[2], 0.0f});
                packed.push_back(Float4{field.strength, field.radius, field.frequency, field.phase});
                packed.push_back(Float4{});
                const uint32_t mask = field.flags == 0u ? XPBD_FORCE_MASK_ALL : field.flags;
                uint32_t kind = 0u;
                switch (field.type) {
                    case XPBD_FORCE_DIRECTIONAL: kind = 1u; break;
                    case XPBD_FORCE_POINT: kind = 2u; break;
                    case XPBD_FORCE_VORTEX: kind = 3u; break;
                    case XPBD_FORCE_TURBULENCE: kind = 4u; break;
                    case XPBD_FORCE_HARMONIC: kind = 5u; break;
                    case XPBD_FORCE_GRAVITY: kind = 2u; break;
                    default: kind = 0u; break;
                }
                packed_meta.push_back(Uint4{kind, mask, 0u, 0u});
            }
            if (!dev.upload_buffer(data, 0, packed.data(), packed.size() * sizeof(Float4), err) ||
                !dev.upload_buffer(meta, 0, packed_meta.data(), packed_meta.size() * sizeof(Uint4), err)) return false;
        }
        count = next_count;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Unbounded Dynamic RigidBodyPool (6-DOF state + separate SDF/hull + 6x6 Schur)
// ---------------------------------------------------------------------------
class RigidBodyPool {
public:
    static constexpr uint32_t SCHUR_A_STRIDE = 21u; // Symmetric 6x6 upper triangle
    static constexpr uint32_t SCHUR_G_STRIDE = 6u;  // 6-DOF RHS

    uint32_t count = 0;
    uint32_t capacity = 0;
    uint32_t sdf_count = 0;
    uint32_t sdf_capacity = 0;
    uint32_t hull_count = 0;
    uint32_t hull_capacity = 0;

    rhi::RhiBuffer states{};        // RigidBodyGpuState[capacity]
    rhi::RhiBuffer schur_A{};       // uint32/float[capacity * 21]
    rhi::RhiBuffer schur_g{};       // uint32/float[capacity * 6]
    rhi::RhiBuffer drag_impulse{};  // uint32/float[capacity * 6]
    rhi::RhiBuffer sdf_pool{};      // float[sdf_capacity] (decoupled 3D SDF data)
    rhi::RhiBuffer hull_vertices{}; // Float4[hull_capacity] (decoupled convex hull pool)

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(states);
        dev->destroy_buffer(schur_A);
        dev->destroy_buffer(schur_g);
        dev->destroy_buffer(drag_impulse);
        dev->destroy_buffer(sdf_pool);
        dev->destroy_buffer(hull_vertices);
        count = capacity = 0;
        sdf_count = sdf_capacity = 0;
        hull_count = hull_capacity = 0;
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "RigidBodyPool growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 16u);
        if (!grow_gpu_buffer(dev, states,
                             static_cast<size_t>(count) * sizeof(RigidBodyGpuState),
                             static_cast<size_t>(new_cap) * sizeof(RigidBodyGpuState),
                             "RigidBodyPool.states", err) ||
            !grow_gpu_buffer(dev, schur_A,
                             static_cast<size_t>(count) * SCHUR_A_STRIDE * sizeof(uint32_t),
                             static_cast<size_t>(new_cap) * SCHUR_A_STRIDE * sizeof(uint32_t),
                             "RigidBodyPool.schur_A", err) ||
            !grow_gpu_buffer(dev, schur_g,
                             static_cast<size_t>(count) * SCHUR_G_STRIDE * sizeof(uint32_t),
                             static_cast<size_t>(new_cap) * SCHUR_G_STRIDE * sizeof(uint32_t),
                             "RigidBodyPool.schur_g", err) ||
            !grow_gpu_buffer(dev, drag_impulse,
                             static_cast<size_t>(count) * SCHUR_G_STRIDE * sizeof(uint32_t),
                             static_cast<size_t>(new_cap) * SCHUR_G_STRIDE * sizeof(uint32_t),
                             "RigidBodyPool.drag_impulse", err)) {
            return false;
        }
        capacity = new_cap;
        return true;
    }

    bool ensure_sdf_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= sdf_capacity) return true;
        if (!assert_no_active_mappings(dev, "RigidBodyPool SDF growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(sdf_capacity, required, 1024u);
        if (!grow_gpu_buffer(dev, sdf_pool,
                             static_cast<size_t>(sdf_count) * sizeof(float),
                             static_cast<size_t>(new_cap) * sizeof(float),
                             "RigidBodyPool.sdf_pool", err)) {
            return false;
        }
        sdf_capacity = new_cap;
        return true;
    }

    bool ensure_hull_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= hull_capacity) return true;
        if (!assert_no_active_mappings(dev, "RigidBodyPool hull growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(hull_capacity, required, 256u);
        if (!grow_gpu_buffer(dev, hull_vertices,
                             static_cast<size_t>(hull_count) * sizeof(Float4),
                             static_cast<size_t>(new_cap) * sizeof(Float4),
                             "RigidBodyPool.hull_vertices", err)) {
            return false;
        }
        hull_capacity = new_cap;
        return true;
    }
};

// ---------------------------------------------------------------------------
// ConstraintBank (Graph-colored + Writable rest_state + ACTIVE|BROKEN mask)
// ---------------------------------------------------------------------------
class ConstraintBank {
public:
    uint32_t count = 0;
    uint32_t capacity = 0;

    rhi::RhiBuffer indices{};                 // Uint4[capacity] (up to 4 particle/body indices)
    rhi::RhiBuffer rest_state{};              // Float4[capacity] (writable rest len/angle/vol for plasticity)
    rhi::RhiBuffer compliance_damping_limit{};// Float4[capacity] (compliance, damping, yield_limit, break_limit)
    rhi::RhiBuffer flags{};                   // uint32_t[capacity] (ACTIVE | TENSION_ONLY | BROKEN | PLASTIC)
    rhi::RhiBuffer lambdas{};                 // float[capacity]
    std::vector<uint32_t> color_offsets;      // Welsh-Powell graph color segment boundaries

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(indices);
        dev->destroy_buffer(rest_state);
        dev->destroy_buffer(compliance_damping_limit);
        dev->destroy_buffer(flags);
        dev->destroy_buffer(lambdas);
        color_offsets.clear();
        count = 0;
        capacity = 0;
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "ConstraintBank growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 256u);
        if (!grow_gpu_buffer(dev, indices,
                             static_cast<size_t>(count) * sizeof(Uint4),
                             static_cast<size_t>(new_cap) * sizeof(Uint4),
                             "ConstraintBank.indices", err) ||
            !grow_gpu_buffer(dev, rest_state,
                             static_cast<size_t>(count) * sizeof(Float4),
                             static_cast<size_t>(new_cap) * sizeof(Float4),
                             "ConstraintBank.rest_state", err) ||
            !grow_gpu_buffer(dev, compliance_damping_limit,
                             static_cast<size_t>(count) * sizeof(Float4),
                             static_cast<size_t>(new_cap) * sizeof(Float4),
                             "ConstraintBank.compliance_damping_limit", err) ||
            !grow_gpu_buffer(dev, flags,
                             static_cast<size_t>(count) * sizeof(uint32_t),
                             static_cast<size_t>(new_cap) * sizeof(uint32_t),
                             "ConstraintBank.flags", err) ||
            !grow_gpu_buffer(dev, lambdas,
                             static_cast<size_t>(count) * sizeof(float),
                             static_cast<size_t>(new_cap) * sizeof(float),
                             "ConstraintBank.lambdas", err)) {
            return false;
        }
        capacity = new_cap;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Phase 3 TetPool (stable Neo-Hookean tetrahedra, color-scheduled)
// ---------------------------------------------------------------------------
class TetPool {
public:
    uint32_t count = 0;
    uint32_t capacity = 0;
    uint32_t surface_count = 0;
    uint32_t surface_capacity = 0;

    rhi::RhiBuffer tet_indices{};       // Uint4[capacity]
    rhi::RhiBuffer dm_inv_col0{};       // Float4[capacity], xyz = Dm^-1 column 0
    rhi::RhiBuffer dm_inv_col1{};       // Float4[capacity], xyz = Dm^-1 column 1
    rhi::RhiBuffer dm_inv_col2{};       // Float4[capacity], xyz = Dm^-1 column 2
    rhi::RhiBuffer rest_material{};     // Float4: rest_volume, lame_lambda, lame_mu, reserved
    rhi::RhiBuffer tet_params{};        // Float4: hydro_c, deviatoric_c, gamma, damping
    rhi::RhiBuffer tet_lambdas{};       // Float4: lambda_h, lambda_d, flags_bits, entity_id_bits
    rhi::RhiBuffer tet_meta{};          // Uint4: entity_id, flags, color, reserved
    rhi::RhiBuffer surface_triangles{}; // Uint4: p0, p1, p2, entity_id
    std::vector<uint32_t> color_offsets;

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(tet_indices);
        dev->destroy_buffer(dm_inv_col0);
        dev->destroy_buffer(dm_inv_col1);
        dev->destroy_buffer(dm_inv_col2);
        dev->destroy_buffer(rest_material);
        dev->destroy_buffer(tet_params);
        dev->destroy_buffer(tet_lambdas);
        dev->destroy_buffer(tet_meta);
        dev->destroy_buffer(surface_triangles);
        count = capacity = 0;
        surface_count = surface_capacity = 0;
        color_offsets.clear();
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "TetPool growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 256u);
        const size_t old_f4 = static_cast<size_t>(count) * sizeof(Float4);
        const size_t new_f4 = static_cast<size_t>(new_cap) * sizeof(Float4);
        const size_t old_u4 = static_cast<size_t>(count) * sizeof(Uint4);
        const size_t new_u4 = static_cast<size_t>(new_cap) * sizeof(Uint4);
        if (!grow_gpu_buffer(dev, tet_indices, old_u4, new_u4, "TetPool.tet_indices", err) ||
            !grow_gpu_buffer(dev, dm_inv_col0, old_f4, new_f4, "TetPool.dm_inv_col0", err) ||
            !grow_gpu_buffer(dev, dm_inv_col1, old_f4, new_f4, "TetPool.dm_inv_col1", err) ||
            !grow_gpu_buffer(dev, dm_inv_col2, old_f4, new_f4, "TetPool.dm_inv_col2", err) ||
            !grow_gpu_buffer(dev, rest_material, old_f4, new_f4, "TetPool.rest_material", err) ||
            !grow_gpu_buffer(dev, tet_params, old_f4, new_f4, "TetPool.tet_params", err) ||
            !grow_gpu_buffer(dev, tet_lambdas, old_f4, new_f4, "TetPool.tet_lambdas", err) ||
            !grow_gpu_buffer(dev, tet_meta, old_u4, new_u4, "TetPool.tet_meta", err)) {
            return false;
        }
        capacity = new_cap;
        return true;
    }

    bool ensure_surface_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= surface_capacity) return true;
        if (!assert_no_active_mappings(dev, "TetPool surface growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(surface_capacity, required, 256u);
        if (!grow_gpu_buffer(
                dev, surface_triangles,
                static_cast<size_t>(surface_count) * sizeof(Uint4),
                static_cast<size_t>(new_cap) * sizeof(Uint4),
                "TetPool.surface_triangles", err)) return false;
        surface_capacity = new_cap;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Phase 3 RigidJointPool (stable body-indexed 6-DOF rows)
// ---------------------------------------------------------------------------
class RigidJointPool {
public:
    uint32_t count = 0;
    uint32_t capacity = 0;

    // Packed fixed-stride records keep every joint kernel below the 20-slot
    // storage-buffer limit.  Each indexed record is laid out as follows:
    //   joint_frames       : Float4[4] = anchor A, anchor B, frame A, frame B
    //   limit_modes        : Uint4[2]  = linear xyz, angular xyz
    //   limit_bounds       : Float4[4] = linear lower/upper, angular lower/upper
    //   compliance_damping : Float4[4] = linear/angular compliance, then damping
    //   drive_targets      : Float4[2] = linear, angular
    //   drive_velocities   : Float4[2] = linear, angular
    //   drive_stiffness    : Float4[2] = linear, angular
    //   row_lambdas        : Float4[2] = XPBD rows 0..3, then rows 4..5 + padding
    rhi::RhiBuffer joint_bodies{};          // Uint4: body_a, body_b, type, reserved
    rhi::RhiBuffer joint_frames{};          // Float4[4 * capacity]
    rhi::RhiBuffer limit_modes{};           // Uint4[2 * capacity]
    rhi::RhiBuffer limit_bounds{};          // Float4[4 * capacity]
    rhi::RhiBuffer compliance_damping{};   // Float4[4 * capacity]
    rhi::RhiBuffer drive_targets{};         // Float4[2 * capacity]
    rhi::RhiBuffer drive_velocities{};      // Float4[2 * capacity]
    rhi::RhiBuffer drive_stiffness{};       // Float4[2 * capacity]
    rhi::RhiBuffer break_thresholds{};      // Float4: force, torque, reserved, reserved
    rhi::RhiBuffer row_lambdas{};           // Float4[2 * capacity]
    rhi::RhiBuffer flags{};                 // uint32_t[capacity]
    rhi::RhiBuffer break_bitset{};          // uint32_t[ceil(capacity / 32)]
    std::vector<uint32_t> color_offsets;

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(joint_bodies);
        dev->destroy_buffer(joint_frames);
        dev->destroy_buffer(limit_modes);
        dev->destroy_buffer(limit_bounds);
        dev->destroy_buffer(compliance_damping);
        dev->destroy_buffer(drive_targets);
        dev->destroy_buffer(drive_velocities);
        dev->destroy_buffer(drive_stiffness);
        dev->destroy_buffer(break_thresholds);
        dev->destroy_buffer(row_lambdas);
        dev->destroy_buffer(flags);
        dev->destroy_buffer(break_bitset);
        count = capacity = 0;
        color_offsets.clear();
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "RigidJointPool growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 64u);
        const size_t old_u4 = static_cast<size_t>(count) * sizeof(Uint4);
        const size_t new_u4 = static_cast<size_t>(new_cap) * sizeof(Uint4);
        const size_t old_rows = static_cast<size_t>(count) * 2u * sizeof(Float4);
        const size_t new_rows = static_cast<size_t>(new_cap) * 2u * sizeof(Float4);
        const auto grow_f4 = [&](rhi::RhiBuffer& b, uint32_t old_stride, uint32_t new_stride, const char* label) {
            return grow_gpu_buffer(
                dev, b,
                static_cast<size_t>(count) * old_stride * sizeof(Float4),
                static_cast<size_t>(new_cap) * new_stride * sizeof(Float4),
                label, err);
        };
        if (!grow_gpu_buffer(dev, joint_bodies, old_u4, new_u4, "RigidJointPool.joint_bodies", err) ||
            !grow_f4(joint_frames, 4u, 4u, "RigidJointPool.joint_frames") ||
            !grow_gpu_buffer(dev, limit_modes,
                             static_cast<size_t>(count) * 2u * sizeof(Uint4),
                             static_cast<size_t>(new_cap) * 2u * sizeof(Uint4),
                             "RigidJointPool.limit_modes", err) ||
            !grow_f4(limit_bounds, 4u, 4u, "RigidJointPool.limit_bounds") ||
            !grow_f4(compliance_damping, 4u, 4u, "RigidJointPool.compliance_damping") ||
            !grow_f4(drive_targets, 2u, 2u, "RigidJointPool.drive_targets") ||
            !grow_f4(drive_velocities, 2u, 2u, "RigidJointPool.drive_velocities") ||
            !grow_f4(drive_stiffness, 2u, 2u, "RigidJointPool.drive_stiffness") ||
            !grow_f4(break_thresholds, 1u, 1u, "RigidJointPool.break_thresholds") ||
            !grow_gpu_buffer(dev, row_lambdas, old_rows, new_rows, "RigidJointPool.row_lambdas", err) ||
            !grow_gpu_buffer(dev, flags, static_cast<size_t>(count) * sizeof(uint32_t), static_cast<size_t>(new_cap) * sizeof(uint32_t), "RigidJointPool.flags", err)) {
            return false;
        }
        const uint32_t old_words = (capacity + 31u) / 32u;
        const uint32_t new_words = (new_cap + 31u) / 32u;
        if (!grow_gpu_buffer(
                dev, break_bitset,
                static_cast<size_t>(old_words) * sizeof(uint32_t),
                static_cast<size_t>(new_words) * sizeof(uint32_t),
                "RigidJointPool.break_bitset", err)) return false;
        capacity = new_cap;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Phase 3 CosseratRodPool (one record per simulated hair segment)
// ---------------------------------------------------------------------------
class CosseratRodPool {
public:
    uint32_t count = 0;
    uint32_t capacity = 0;

    rhi::RhiBuffer orientations{};       // Float4 xyzw
    rhi::RhiBuffer pred_orientations{};  // Float4 xyzw
    rhi::RhiBuffer prev_orientations{};  // Float4 xyzw
    rhi::RhiBuffer angular_velocities{};// Float4 xyz=omega, w=inv inertia
    rhi::RhiBuffer rest_darboux{};       // Float4 xyz=Omega0, w=rest length
    rhi::RhiBuffer rod_params{};         // Float4: stretch/shear c, bend c, twist c, damping
    rhi::RhiBuffer rod_lambdas{};        // Float4: stretch/shear row, bend row, twist row, reserved
    rhi::RhiBuffer rod_meta{};           // Uint4: p0, p1, next segment, flags
    std::vector<uint32_t> color_offsets;

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(orientations);
        dev->destroy_buffer(pred_orientations);
        dev->destroy_buffer(prev_orientations);
        dev->destroy_buffer(angular_velocities);
        dev->destroy_buffer(rest_darboux);
        dev->destroy_buffer(rod_params);
        dev->destroy_buffer(rod_lambdas);
        dev->destroy_buffer(rod_meta);
        count = capacity = 0;
        color_offsets.clear();
    }

    bool ensure_capacity(rhi::RhiDevice& dev, uint32_t required, std::string& err) {
        if (required <= capacity) return true;
        if (!assert_no_active_mappings(dev, "CosseratRodPool growth", err)) return false;
        const uint32_t new_cap = next_grown_capacity(capacity, required, 256u);
        const size_t old_f4 = static_cast<size_t>(count) * sizeof(Float4);
        const size_t new_f4 = static_cast<size_t>(new_cap) * sizeof(Float4);
        if (!grow_gpu_buffer(dev, orientations, old_f4, new_f4, "CosseratRodPool.orientations", err) ||
            !grow_gpu_buffer(dev, pred_orientations, old_f4, new_f4, "CosseratRodPool.pred_orientations", err) ||
            !grow_gpu_buffer(dev, prev_orientations, old_f4, new_f4, "CosseratRodPool.prev_orientations", err) ||
            !grow_gpu_buffer(dev, angular_velocities, old_f4, new_f4, "CosseratRodPool.angular_velocities", err) ||
            !grow_gpu_buffer(dev, rest_darboux, old_f4, new_f4, "CosseratRodPool.rest_darboux", err) ||
            !grow_gpu_buffer(dev, rod_params, old_f4, new_f4, "CosseratRodPool.rod_params", err) ||
            !grow_gpu_buffer(dev, rod_lambdas, old_f4, new_f4, "CosseratRodPool.rod_lambdas", err) ||
            !grow_gpu_buffer(dev, rod_meta,
                             static_cast<size_t>(count) * sizeof(Uint4),
                             static_cast<size_t>(new_cap) * sizeof(Uint4),
                             "CosseratRodPool.rod_meta", err)) return false;
        capacity = new_cap;
        return true;
    }
};

} // namespace xpbd::core
