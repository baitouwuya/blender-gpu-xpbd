// SPDX-License-Identifier: GPL-2.0-or-later
// Unified Cloth/Hair module for XpbdWorld.
#pragma once

#include "../core/counting_sort_grid.h"
#include "../core/shared_bvh.h"
#include "../core/topology_prep.h"
#include "module_interface.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd::modules {

struct ClothHairParamsHost {
    uint32_t particle_count = 0;
    uint32_t particle_offset = 0;
    uint32_t field_count = 0;
    uint32_t triangle_count = 0;
    uint32_t triangle_offset = 0;
    uint32_t constraint_offset = 0;
    uint32_t constraint_count = 0;
    uint32_t render_count = 0;
    uint32_t render_offset = 0;
    uint32_t flags = 0;
    uint32_t phase_mask = 0;
    uint32_t reserved0 = 0;
    float dt = 0.0f;
    float inv_dt = 0.0f;
    float time = 0.0f;
    float compliance = 0.0f;
    float damping = 0.0f;
    float friction = 0.0f;
    float thickness = 0.0035f;
    float ground_z = 0.0f;
    float ground_friction = 0.0f;
    float tether_max_scale = 1.0f;
    float tether_stiffness = 0.0f;
    float volume_compliance = -1.0f;
    float volume_scale = 1.0f;
    float pressure = 0.0f;
    float air_drag = 0.0f;
    float air_lift = 0.0f;
    float gravity_x = 0.0f;
    float gravity_y = 0.0f;
    float gravity_z = -9.81f;
    uint32_t bvh_node_count = 0;
};
static_assert(sizeof(ClothHairParamsHost) == 128);

struct PreparedClothHair {
    PreparedClothTopology topology;
    std::vector<float> sim_velocities;
    std::vector<float> render_positions;
    std::vector<core::Float4> vertex_maps;
    std::vector<uint32_t> sim_triangles;
    uint32_t render_vertex_count = 0;
    bool has_topology = false;
};

struct ConstraintRange {
    uint32_t offset = 0;
    uint32_t count = 0;
    std::vector<uint32_t> color_offsets;
};

struct ClothHairEntityState {
    XpbdEntityId id = 0;
    XpbdEntityKind kind = XPBD_ENTITY_CLOTH;
    uint32_t particle_offset = 0;
    uint32_t particle_count = 0;
    uint32_t render_offset = 0;
    uint32_t render_count = 0;
    uint32_t triangle_offset = 0;
    uint32_t triangle_count = 0;
    uint32_t flags = 0;
    uint32_t phase_mask = 0;
    float compliance = 1e-6f;
    float bend_compliance = 1e-4f;
    float sew_compliance = 1e-5f;
    float pin_compliance = 1e-5f;
    float damping = 0.0f;
    float friction = 0.0f;
    float thickness = 0.0035f;
    float ground_z = 0.0f;
    float ground_friction = 0.0f;
    float tether_max_scale = 1.0f;
    float tether_stiffness = 0.0f;
    float volume_compliance = -1.0f;
    float volume_scale = 1.0f;
    float pressure = 0.0f;
    float air_drag = 0.0f;
    float air_lift = 0.0f;
    ConstraintRange stretch;
    ConstraintRange sewing;
    ConstraintRange bend;
    ConstraintRange lra;
    ConstraintRange volume;
};

class ClothHairModule final : public IXpbdModule {
public:
    ~ClothHairModule() override;
    const char* name() const override { return "cloth_hair"; }

    bool on_register(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_prep(XpbdModuleContext& ctx, std::string& err) override;
    bool on_predict(XpbdModuleContext& ctx, std::string& err) override;
    bool on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) override;
    bool on_post_vel(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_finish(XpbdModuleContext& ctx, std::string& err) override;

    bool prepare_cloth(const XpbdClothDesc& desc, PreparedClothHair& out, std::string& err) const;
    bool prepare_hair(const XpbdHairDesc& desc, PreparedClothHair& out, std::string& err) const;
    bool add_entity(
        XpbdEntityId id,
        XpbdEntityKind kind,
        uint32_t particle_offset,
        const PreparedClothHair& prepared,
        const XpbdClothDesc* cloth_desc,
        const XpbdHairDesc* hair_desc,
        std::string& err
    );

    bool has_entity(XpbdEntityId id) const;
    bool map_buffer(
        XpbdEntityId id,
        XpbdBufferSemantic semantic,
        rhi::RhiBuffer& out_buffer,
        size_t& out_offset,
        size_t& out_bytes,
        uint32_t& out_stride,
        std::string& err
    ) const;
    bool remove_entity(XpbdEntityId id);

private:
    rhi::RhiDevice* device_ = nullptr;
    rhi::RhiCommandBatch* batch_ = nullptr;
    core::ParticlePool* particles_ = nullptr;
    core::ConstraintBank* constraints_ = nullptr;
    core::ForceFieldPool* force_field_pool_ = nullptr;
    core::DynamicSAHBVH* shared_bvh_ = nullptr;

    std::unordered_map<XpbdEntityId, ClothHairEntityState> entities_;
    std::vector<XpbdEntityId> entity_order_;

    rhi::RhiBuffer triangle_indices_{};
    rhi::RhiBuffer vertex_maps_{};
    rhi::RhiBuffer render_to_sim_{};
    rhi::RhiBuffer render_positions_{};
    rhi::RhiBuffer residual_error_{};
    rhi::RhiBuffer residual_sim_{};
    rhi::RhiBuffer force_field_data_{};
    rhi::RhiBuffer force_field_meta_{};
    rhi::RhiBuffer volume_accum_{};
    rhi::RhiBuffer volume_gradient_{};
    rhi::RhiBuffer volume_lambda_snapshot_{};
    rhi::RhiBuffer predicted_snapshot_{};
    rhi::RhiBuffer self_hash_keys_{};
    rhi::RhiBuffer self_hash_counts_{};
    rhi::RhiBuffer self_hash_offsets_{};
    rhi::RhiBuffer self_hash_heads_{};
    rhi::RhiBuffer self_hash_indices_{};
    rhi::RhiBuffer self_hash_block_sums_{};
    rhi::RhiBuffer self_1ring_offsets_{}, self_1ring_ids_{};
    std::vector<uint32_t> host_1ring_offsets_{0u}, host_1ring_ids_;
    size_t synced_1ring_offsets_ = 0, synced_1ring_ids_ = 0;
    struct RetiredRange { uint32_t offset, count; };
    std::vector<RetiredRange> retired_particles_;

    std::vector<core::Uint4> host_triangles_;
    std::vector<core::Float4> host_vertex_maps_;
    std::vector<uint32_t> host_render_to_sim_;
    std::vector<XpbdForceField> host_force_fields_;
    uint32_t render_capacity_ = 0;
    uint32_t triangle_capacity_ = 0;
    uint32_t map_capacity_ = 0;
    uint32_t residual_sim_capacity_ = 0;
    uint32_t volume_gradient_capacity_ = 0;
    uint32_t field_capacity_ = 0;
    uint32_t field_data_capacity_ = 0;
    uint32_t field_meta_capacity_ = 0;
    uint32_t self_hash_particle_capacity_ = 0;
    uint32_t self_hash_table_size_ = 0;
    uint32_t self_hash_block_capacity_ = 0;
    float self_hash_inv_cell_size_ = 0.0f;

    bool ensure_module_buffers(std::string& err);
    bool upload_force_fields(const std::vector<XpbdForceField>* fields, std::string& err);
    bool upload_broadphase(const XpbdModuleContext& ctx, std::string& err);
    bool build_self_hash(const XpbdModuleContext& ctx, std::string& err);
    bool ensure_self_hash_buffers(std::string& err);
    bool validate_1ring_capacity(size_t added_ids, std::string& err) const;
    bool upload_self_1ring(std::string& err);
    bool append_constraints(
        const std::vector<core::Uint4>& indices,
        const std::vector<core::Float4>& rest,
        const std::vector<core::Float4>& props,
        const std::vector<uint32_t>& flags,
        ConstraintRange& out,
        std::string& err
    );
    bool dispatch_entity(
        const ClothHairEntityState& entity,
        const rhi::RhiPipeline* pipeline,
        const ClothHairParamsHost& params,
        const rhi::RhiBuffer* buffers,
        uint32_t buffer_count,
        uint32_t thread_count,
        std::string& err
    );
    ClothHairParamsHost make_params(const ClothHairEntityState& entity, const XpbdModuleContext& ctx) const;
    bool solve_range(
        const ClothHairEntityState& entity,
        const ConstraintRange& range,
        uint32_t iter,
        bool bend,
        float dt,
        std::string& err
    );
};

} // namespace xpbd::modules
