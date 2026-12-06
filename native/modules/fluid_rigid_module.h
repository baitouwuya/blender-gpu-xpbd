// SPDX-License-Identifier: GPL-2.0-or-later
// Unified PBF-XPBD fluid and 6-DOF rigid-body module.
#pragma once

#include "module_interface.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd::modules {

// Private 128-byte shader payload, mirrored by Slang and the hot overrides.
struct FluidParamsHost {
    float obstacle_margin = 0.0f;
    float obstacle_friction = 0.0f;
    uint32_t active_capacity = 0;
    uint32_t table_size = 0;
    uint32_t frame_index = 0;
    uint32_t rigid_count = 0;
    uint32_t bvh_node_count = 0;
    uint32_t field_count = 0;
    float dt = 0.0f;
    uint32_t stage = 0;
    float rest_density = 1.0f;
    float particle_radius = 0.02f;
    float inv_frame_dt = 0.0f;
    float density_alpha = 0.0f;
    float pair_separation = 0.0f;
    float surface_separation = 0.0f;
    float xsph_blend = 0.0f;
    float vorticity = 0.0f;
    float gravity_x = 0.0f;
    float gravity_y = 0.0f;
    float gravity_z = -9.81f;
    float domain_min_x = -1.0e6f;
    float domain_min_y = -1.0e6f;
    float domain_min_z = -1.0e6f;
    float domain_max_x = 1.0e6f;
    float domain_max_y = 1.0e6f;
    float domain_max_z = 1.0e6f;
    float collider_pose = 1.0f;
    uint32_t emitter_count = 0;
    uint32_t outflow_count = 0;
    uint32_t grid_ny = 1;
    uint32_t grid_nz = 1;
};
static_assert(sizeof(FluidParamsHost) == 128);

struct FluidRigidEntityState {
    uint32_t particle_offset = 0;
    uint32_t slot_count = 0;
    bool owns_slot_range = false;
    uint32_t material_id = 0;
    float particle_radius = 0.02f;
    float rest_density = 1.0f;
    float compliance = 0.0f;
    float viscosity = 0.0f;
    float vorticity = 0.0f;
    float pair_separation = 0.0f;
    float xsph_blend = 0.0f;
    float surface_tension = 0.0f;
    float obstacle_margin = 0.0f;
    float obstacle_friction = 0.0f;
    float domain_lower[3] = {-1.0e6f, -1.0e6f, -1.0e6f};
    float domain_upper[3] = {1.0e6f, 1.0e6f, 1.0e6f};
    std::vector<XpbdFluidEmitterSample> emitters;
    std::vector<XpbdFluidOutflow> outflows;
};

class FluidRigidModule final : public IXpbdModule {
public:
    const char* name() const override { return "fluid_rigid"; }

    bool on_register(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_prep(XpbdModuleContext& ctx, std::string& err) override;
    bool on_predict(XpbdModuleContext& ctx, std::string& err) override;
    bool on_broadphase(XpbdModuleContext& ctx, std::string& err) override;
    bool on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) override;
    bool on_post_vel(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_finish(XpbdModuleContext& ctx, std::string& err) override;

    bool add_entity(XpbdEntityId id, uint32_t particle_offset, const XpbdFluidDesc& desc, std::string& err);
    bool remove_entity(XpbdEntityId id);
    bool has_fluid_entity() const;
    float active_particle_radius() const;
    float active_rest_density() const;
    void active_domain_bounds(float out_min[3], float out_max[3]) const;
    uint32_t active_particle_span() const;
    bool map_buffer(
        XpbdEntityId id,
        XpbdBufferSemantic semantic,
        rhi::RhiBuffer& out_buffer,
        size_t& out_offset,
        size_t& out_bytes,
        uint32_t& out_stride,
        std::string& err
    ) const;

private:
    rhi::RhiDevice* device_ = nullptr;
    rhi::RhiCommandBatch* batch_ = nullptr;
    core::ParticlePool* particles_ = nullptr;
    core::RigidBodyPool* rigids_ = nullptr;
    core::ForceFieldPool* force_fields_ = nullptr;
    core::DynamicSAHBVH* shared_bvh_ = nullptr;

    std::unordered_map<XpbdEntityId, FluidRigidEntityState> entities_;
    std::vector<XpbdEntityId> entity_order_;
    bool free_list_initialized_ = false;
    bool emitters_dirty_ = true;
    bool collider_motion_ = false;

    rhi::RhiBuffer grid_keys_{};
    rhi::RhiBuffer grid_counts_{};
    rhi::RhiBuffer grid_offsets_{};
    rhi::RhiBuffer grid_write_offsets_{};
    rhi::RhiBuffer grid_block_sums_{};
    rhi::RhiBuffer grid_block_offsets_{};
    // Sorted positions [0, capacity), followed by three contact float4s per particle slot.
    rhi::RhiBuffer grid_positions_and_contacts_{};
    rhi::RhiBuffer sorted_velocities_{};
    rhi::RhiBuffer sorted_slots_{};
    rhi::RhiBuffer source_data_{};
    rhi::RhiBuffer vorticity_{};
    rhi::RhiBuffer rigid_drag_accumulator_{};
    rhi::RhiBuffer rigid_drag_history_{};

    uint32_t grid_capacity_ = 0;
    uint32_t table_size_ = 0;
    uint32_t emitter_capacity_ = 0;
    uint32_t outflow_capacity_ = 0;

    bool ensure_buffers(std::string& err);
    bool upload_sources(std::string& err);
    bool initialize_free_list(std::string& err);
    bool dispatch_correction(const FluidParamsHost& params, std::string& err);
    bool rebuild_grid(const FluidParamsHost& params, const rhi::RhiBuffer& positions, std::string& err);
    FluidParamsHost make_params(const XpbdModuleContext& ctx) const;
    uint32_t particle_span(const FluidParamsHost& params) const;
    bool dispatch(uint32_t kernel_id, uint32_t thread_count, const rhi::RhiBuffer* buffers, uint32_t buffer_count, const FluidParamsHost& params, std::string& err);
    bool dispatch_empty_safe(uint32_t kernel_id, uint32_t thread_count, const rhi::RhiBuffer* buffers, uint32_t buffer_count, const FluidParamsHost& params, std::string& err);
};

} // namespace xpbd::modules
