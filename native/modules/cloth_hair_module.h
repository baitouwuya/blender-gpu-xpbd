// SPDX-License-Identifier: GPL-2.0-or-later
// Unified Cloth/Hair module for XpbdWorld.
#pragma once

#include "../core/counting_sort_grid.h"
#include "../core/shared_bvh.h"
#include "../core/topology_prep.h"
#include "../core/phase3_cloth_hair_prep.h"
#include "module_interface.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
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
    float velocity_damping = 0.0f;
    float dt = 0.0f;
    float inv_dt = 0.0f;
    float time = 0.0f;
    float compliance = 0.0f;
    float constraint_damping = 0.0f;
    float pin_target_inv_frame_dt = 0.0f;
    float thickness = 0.0035f;
    float ground_z = 0.0f;
    float pin_target_fraction = 1.0f;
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
static_assert(offsetof(ClothHairParamsHost, velocity_damping) == 44);
static_assert(offsetof(ClothHairParamsHost, constraint_damping) == 64);

struct PreparedClothHair {
    ColoredEdgeSet hair_rest_chords;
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
    uint32_t capacity = 0;
};

struct ClothTearState {
    enum Set : size_t { Stretch, Sewing, Bend, SetCount };
    std::array<uint32_t, SetCount + 1> row_offsets{};
    uint32_t bank_offset = 0;
    std::vector<core::Uint4> indices; // entity-local particle IDs
    std::vector<uint32_t> flags;
    std::vector<core::cloth3::ConstraintSupport> support;
    std::vector<std::vector<uint32_t>> face_rows;
    std::vector<std::vector<uint32_t>> unsupported_rows;
    std::vector<std::vector<size_t>> render_corners;
    std::vector<uint32_t> pending_split_vertices;
    std::vector<uint32_t> lip_sources; // broken physical distance rows, in bank order
    core::cloth3::TearTopology mesh;

    bool structural(uint32_t row) const { return row < row_offsets[Sewing] || row >= row_offsets[Bend]; }
    unsigned arity(uint32_t row) const { return row >= row_offsets[Bend] ? 4u : 2u; }
};

struct ClothHairEntityState {
    XpbdEntityId id = 0;
    XpbdEntityKind kind = XPBD_ENTITY_CLOTH;
    uint32_t particle_offset = 0;
    uint32_t particle_count = 0;
    uint32_t particle_capacity = 0; // reserved pool span, independent of the live count
    uint32_t render_offset = 0;
    uint32_t render_count = 0;
    uint32_t render_slot_capacity = 0;
    uint32_t triangle_offset = 0;
    uint32_t triangle_count = 0;
    uint32_t flags = 0;
    uint32_t phase_mask = 0;
    float compliance = 1e-6f;
    float bend_compliance = 1e-4f;
    float sew_compliance = 1e-5f;
    float pin_compliance = 1e-5f;
    float constraint_damping = 0.0f;
    float velocity_damping = 0.0f;
    float friction = 0.0f;
    float thickness = 0.0035f;
    float ground_z = 0.0f;
    float tether_max_scale = 1.0f;
    float tether_stiffness = 0.0f;
    float volume_compliance = -1.0f;
    float volume_scale = 1.0f;
    float pressure = 0.0f;
    float air_drag = 0.0f;
    float air_lift = 0.0f;
    ConstraintRange stretch;
    ConstraintRange tear_lips;
    ConstraintRange sewing;
    ConstraintRange bend;
    ConstraintRange lra;
    ConstraintRange volume;
    XpbdClothPhase3Config plastic{};
    uint32_t scratch = 0, scratch_capacity = 0, tear_budget = 0;
    uint32_t rod_offset = 0, rod_count = 0;
    bool rods_enabled = false;
    std::vector<core::cloth3::Edge> segments;
    std::vector<core::Float4> rest_points;
    std::vector<float> tether_pin_weights;
    std::vector<uint32_t> rigid_pin_samples;
    std::array<float, 3> rest_pin_centroid{0.0f, 0.0f, 0.0f};
    std::array<double, 4> prev_pin_quat{0.0, 0.0, 0.0, 1.0}; // xyzw unit quaternion
    std::array<double, 4> curr_pin_quat{0.0, 0.0, 0.0, 1.0};
    std::vector<core::cloth3::RootFrame> root_frames;
    std::vector<core::cloth3::Face> render_faces;
    std::unique_ptr<ClothTearState> tear;
    uint32_t broken_count = 0;
    std::vector<XpbdTopologyEvent> events;
    uint64_t epoch = 0;
    uint32_t split_count = 0;
};

class ClothHairModule final : public IXpbdModule {
public:
    ~ClothHairModule() override;
    const char* name() const override { return "cloth_hair"; }

    bool on_register(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_prep(XpbdModuleContext& ctx, std::string& err) override;
    bool on_predict(XpbdModuleContext& ctx, std::string& err) override;
    bool on_broadphase(XpbdModuleContext& ctx, std::string& err) override;
    bool on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) override;
    bool on_post_vel(XpbdModuleContext& ctx, std::string& err) override;
    bool on_frame_finish(XpbdModuleContext& ctx, std::string& err) override;
    bool on_substep_finish(WorldContext&, rhi::RhiCommandList&) override;
    bool on_frame_post_submit(WorldContext&) override;
    XpbdStatus configure_cloth_phase3(XpbdEntityId, const XpbdClothPhase3Config&, std::string&);
    XpbdStatus configure_hair_cosserat(XpbdEntityId, const XpbdHairCosseratConfig&, std::string&);
    bool on_hair_pin_targets(XpbdEntityId, const float* targets_xyzw, uint32_t count, std::string&);
    XpbdStatus get_entity_topology_info(XpbdEntityId, XpbdTopologyInfo&, std::string&) const;
    XpbdStatus copy_entity_topology(XpbdEntityId, uint32_t*, uint32_t, uint32_t*, uint32_t, std::string&) const;
    XpbdStatus copy_entity_topology_events(XpbdEntityId, XpbdTopologyEvent*, uint32_t, uint32_t*,
                                           std::string&) const;
    const ClothHairEntityState& entity_state(XpbdEntityId id) const { return entities_.at(id); }
    // Absolute particle IDs, valid until the next topology or entity mutation.
    std::span<const core::Uint4> surface_triangles(XpbdEntityId id) const {
        const auto& e = entity_state(id);
        return std::span<const core::Uint4>(host_triangles_).subspan(e.triangle_offset, e.triangle_count);
    }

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
    core::CosseratRodPool* rods_ = nullptr;
    core::ConstraintBank* constraints_ = nullptr;
    core::ForceFieldPool* force_field_pool_ = nullptr;
    core::DynamicSAHBVH* shared_bvh_ = nullptr;

    std::unordered_map<XpbdEntityId, ClothHairEntityState> entities_;
    std::vector<XpbdEntityId> entity_order_;

    rhi::RhiBuffer tear_upload_{};
    rhi::RhiBuffer triangle_indices_{};
    rhi::RhiBuffer vertex_maps_{};
    rhi::RhiBuffer previous_hair_pins_{}, substep_hair_pins_{};
    rhi::RhiBuffer render_to_sim_{};
    rhi::RhiBuffer render_positions_{};
    rhi::RhiBuffer residual_error_{};
    rhi::RhiBuffer residual_sim_{};
    rhi::RhiBuffer force_field_data_{};
    rhi::RhiBuffer force_field_meta_{};
    rhi::RhiBuffer volume_accum_{};
    rhi::RhiBuffer volume_gradient_{};
    rhi::RhiBuffer volume_lambda_snapshot_{};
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
    uint32_t previous_hair_pin_capacity_ = 0, substep_hair_pin_capacity_ = 0;
    uint32_t residual_sim_capacity_ = 0;
    uint32_t volume_gradient_capacity_ = 0;
    uint32_t field_data_capacity_ = 0;
    uint32_t field_meta_capacity_ = 0;
    uint32_t self_hash_particle_capacity_ = 0;
    uint32_t self_hash_table_size_ = 0;
    uint32_t self_hash_block_capacity_ = 0;
    float self_hash_inv_cell_size_ = 0.0f;

    bool dispatch_render(const ClothHairEntityState&, ClothHairParamsHost, std::string&);
    bool ensure_hair_pin_buffers(std::string& err);
    bool ensure_module_buffers(std::string& err, uint32_t render_slots = 0);
    bool dispatch_rods(const ClothHairEntityState&, uint32_t kernel, uint32_t color, float dt, std::string&);
    bool initialize_tearing(ClothHairEntityState&, std::string&);
    bool reserve_tear_particles(uint32_t base, uint32_t required, uint32_t& capacity, std::string&);
    bool apply_tears(ClothHairEntityState&, const std::vector<uint32_t>&, uint64_t, std::string&);
    bool plan_tear_self_1ring(const ClothHairEntityState&, const core::cloth3::TearTopology&,
                              uint32_t base, uint32_t count, std::span<const uint32_t> broken_rows,
                              std::vector<uint32_t>& offsets, std::vector<uint32_t>& ids, std::string&) const;
    void replace_self_1ring(uint32_t base, uint32_t count, std::span<const uint32_t> offsets,
                            std::span<const uint32_t> ids);
    bool upload_force_fields(const std::vector<XpbdForceField>* fields, std::string& err);
    bool upload_broadphase(const XpbdModuleContext& ctx, std::string& err);
    bool build_self_hash(const XpbdModuleContext& ctx, std::string& err);
    bool ensure_self_hash_buffers(uint32_t particle_count, std::string& err);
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
