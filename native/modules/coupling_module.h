// SPDX-License-Identifier: GPL-2.0-or-later
// Phase 2A substep two-way multi-physics coupling module.
#pragma once

#include "module_interface.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd::modules {

struct PreparedClothHair;
class FluidRigidModule;

// Explicit-scalar push-constant contract shared by every coupling entry point.
// The payload is intentionally 128 bytes so Metal, SPIR-V, and CUDA expose the
// same offsets without relying on float3 padding rules.
struct CouplingParamsHost {
    uint32_t particle_count = 0;
    uint32_t particle_capacity = 0;
    uint32_t surface_count = 0;
    uint32_t surface_table_size = 0;
    uint32_t rigid_count = 0;
    uint32_t attachment_count = 0;
    uint32_t flags = 0;
    uint32_t stage = 0;
    float dt = 0.0f;
    float inv_dt = 0.0f;
    float surface_cell_size = 0.05f;
    float surface_thickness = 0.0035f;
    float compliance = 0.0f;
    float fluid_drag = 0.0f;
    float buoyancy = 0.0f;
    float wetness_rate = 0.0f;
    float wetness_mass_multiplier = 0.0f;
    float max_effective_mass_ratio = 1.0f;
    float rigid_compliance = 0.0f;
    float rigid_friction = 0.0f;
    float max_rigid_mass_ratio = 1.0f;
    float max_position_correction = 0.05f;
    float gravity_x = 0.0f;
    float gravity_y = 0.0f;
    float gravity_z = -9.81f;
    float domain_min_x = -1.0e6f;
    float domain_min_y = -1.0e6f;
    float domain_min_z = -1.0e6f;
    float domain_max_x = 1.0e6f;
    float domain_max_y = 1.0e6f;
    float domain_max_z = 1.0e6f;
    float fluid_inv_mass = 1.0f;
};
static_assert(sizeof(CouplingParamsHost) == 128);

struct CouplingSurfaceEntityState {
    XpbdEntityId id = 0;
    XpbdEntityKind kind = XPBD_ENTITY_CLOTH;
    uint32_t particle_offset = 0;
    uint32_t particle_count = 0;
    uint32_t phase_mask = 0;
    float max_primitive_radius = 0.02f;
    std::vector<core::Uint4> primitives;
};

class CouplingModule final : public IXpbdModule {
public:
    ~CouplingModule() override;

    const char* name() const override { return "coupling"; }

    bool on_register(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_prep(XpbdModuleContext& ctx, std::string& err) override;
    bool on_predict(XpbdModuleContext& ctx, std::string& err) override;
    bool on_broadphase(XpbdModuleContext& ctx, std::string& err) override;
    bool on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) override;
    bool on_post_vel(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_finish(XpbdModuleContext& ctx, std::string& err) override;

    void set_fluid_module(FluidRigidModule* module) { fluid_module_ = module; }

    bool add_entity(
        XpbdEntityId id,
        XpbdEntityKind kind,
        uint32_t particle_offset,
        const PreparedClothHair& prepared,
        std::string& err
    );
    bool refresh_entity_surface(
        XpbdEntityId id,
        uint32_t particle_offset,
        uint32_t particle_count,
        const core::Uint4* triangles,
        uint32_t triangle_count,
        std::string& err
    );
    bool remove_entity(XpbdEntityId id);
    bool attach_particles_to_rigid(
        XpbdEntityId owner_entity,
        uint32_t particle_offset,
        uint32_t particle_count,
        uint32_t owner_phase_mask,
        uint32_t rigid_index,
        const uint32_t* particle_indices,
        const float* local_offsets_xyz,
        uint32_t count,
        float compliance,
        std::string& err
    );

    bool active_for_context(const XpbdCouplingConfig& cfg) const;
    bool rigid_active_for_context(const XpbdCouplingConfig& cfg) const;
    bool map_buffer(
        XpbdEntityId id,
        XpbdBufferSemantic semantic,
        rhi::RhiBuffer& out_buffer,
        size_t& out_offset,
        size_t& out_bytes,
        uint32_t& out_stride,
        std::string& err
    );

private:
    rhi::RhiDevice* device_ = nullptr;
    rhi::RhiCommandBatch* batch_ = nullptr;
    core::ParticlePool* particles_ = nullptr;
    core::RigidBodyPool* rigids_ = nullptr;
    core::DynamicSAHBVH* shared_bvh_ = nullptr;
    FluidRigidModule* fluid_module_ = nullptr;

    std::unordered_map<XpbdEntityId, CouplingSurfaceEntityState> surface_entities_;
    std::vector<XpbdEntityId> surface_order_;
    std::vector<core::Uint4> host_primitives_;
    std::vector<core::Uint4> host_attachment_meta_;
    std::vector<core::Float4> host_attachment_offsets_;

    rhi::RhiBuffer surface_primitives_{};
    rhi::RhiBuffer surface_hash_heads_{};
    rhi::RhiBuffer surface_hash_next_{};
    rhi::RhiBuffer accum_{};
    rhi::RhiBuffer attachment_meta_{};
    rhi::RhiBuffer attachment_offsets_{};

    uint32_t primitive_capacity_ = 0;
    uint32_t surface_hash_capacity_ = 0;
    uint32_t accum_capacity_ = 0;
    uint32_t attachment_capacity_ = 0;
    bool primitives_dirty_ = true;
    bool attachments_dirty_ = true;

    bool ensure_buffers(const XpbdCouplingConfig& cfg, std::string& err);
    bool rebuild_host_primitives(std::string& err);
    bool upload_attachments(std::string& err);
    CouplingParamsHost make_params(const XpbdModuleContext& ctx, uint32_t stage = 0) const;
    bool dispatch(
        uint32_t kernel_id,
        uint32_t thread_count,
        const rhi::RhiBuffer* buffers,
        uint32_t buffer_count,
        const CouplingParamsHost& params,
        std::string& err
    );
    void make_common_buffers(rhi::RhiBuffer (&buffers)[18]) const;
    bool has_surface_phase(uint32_t phase_mask) const;
    bool fluid_cloth_active(const XpbdCouplingConfig& cfg) const;
    bool cloth_rigid_active(const XpbdCouplingConfig& cfg) const;
};

} // namespace xpbd::modules
