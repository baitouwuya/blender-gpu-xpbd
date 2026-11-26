// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Unified World Orchestrator
#pragma once

#include "../include/xpbd_world_capi.h"
#include "../modules/module_interface.h"
#include "../rhi/rhi.h"
#include "pools.h"
#include "shared_bvh.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpbd::modules {
class ClothHairModule;
class FluidRigidModule;
class CouplingModule;
class SoftBodyModule;
class RigidJointModule;
}

namespace xpbd::core {

// Exact 32-byte push-constant contract matching shaders/common/platform.slang
struct Phase0ParamsHost {
    uint32_t particle_count = 0;
    float dt = 0.0f;
    uint32_t override_mode = 0;
    uint32_t reserved0 = 0;
    float gravity_x = 0.0f;
    float gravity_y = 0.0f;
    float gravity_z = 0.0f;
    float accum_scale = 1.0f;
};
static_assert(sizeof(Phase0ParamsHost) == 32);

struct EntityRecord {
    XpbdEntityId id = 0;
    XpbdEntityKind kind = XPBD_ENTITY_CLOTH;
    bool alive = true;
    uint32_t material_id = 0;
    uint32_t particle_offset = 0;
    uint32_t particle_count = 0;
    uint32_t rigid_index = 0;
    uint64_t topology_epoch = 0;
    XpbdColliderType collider_type = XPBD_COLLIDER_MESH;
    std::vector<float> collider_verts_xyz;
    float collider_position[3] = {};
    float collider_radius = 0.0f;
    uint32_t collider_flags = XPBD_COLLIDER_FLAG_STATIC;
    float collider_margin = 0.0f;
    float collider_friction = 0.0f;
    std::vector<uint32_t> collider_triangles;
};

class XpbdWorld {
public:
    XpbdWorld() = default;
    ~XpbdWorld();

    bool init(const XpbdWorldDesc& desc, std::string& err);
    bool register_module(std::unique_ptr<modules::IXpbdModule> mod, std::string& err);

    XpbdEntityId add_cloth(const XpbdClothDesc& desc, std::string& err);
    XpbdEntityId add_hair(const XpbdHairDesc& desc, std::string& err);
    XpbdEntityId add_fluid_domain(const XpbdFluidDesc& desc, std::string& err);
    XpbdEntityId add_rigid_body(const XpbdRigidBodyDesc& desc, std::string& err);
    XpbdEntityId add_collider(const XpbdColliderDesc& desc, std::string& err);
    XpbdEntityId add_soft_body(const XpbdSoftBodyDesc& desc, std::string& err);
    XpbdEntityId add_rigid_joint(const XpbdRigidJointDesc& desc, std::string& err);
    XpbdStatus remove_entity(XpbdEntityId id, std::string& err);

    XpbdStatus update_collider_mesh(XpbdEntityId id, const float* verts, uint32_t count, std::string& err);
    XpbdStatus update_pins(XpbdEntityId id, const float* targets, uint32_t count, std::string& err);
    XpbdStatus set_force_fields(const XpbdForceField* fields, uint32_t count, std::string& err);
    XpbdStatus set_coupling_matrix(const XpbdCouplingConfig& cfg, std::string& err);
    XpbdStatus update_rigid_joint(XpbdEntityId joint_id, const XpbdRigidJointDesc& desc, std::string& err);
    XpbdStatus get_rigid_joint_state(XpbdEntityId joint_id, XpbdRigidJointState& out_state, std::string& err) const;
    XpbdStatus configure_cloth_phase3(XpbdEntityId entity_id, const XpbdClothPhase3Config& cfg, std::string& err);
    XpbdStatus configure_hair_cosserat(XpbdEntityId entity_id, const XpbdHairCosseratConfig& cfg, std::string& err);
    XpbdStatus get_entity_topology_info(XpbdEntityId entity_id, XpbdTopologyInfo& out_info, std::string& err) const;
    XpbdStatus copy_entity_topology(
        XpbdEntityId entity_id,
        uint32_t* out_triangles,
        uint32_t max_triangles,
        uint32_t* out_render_to_sim_map,
        uint32_t max_render_verts,
        std::string& err
    ) const;
    XpbdStatus copy_entity_topology_events(
        XpbdEntityId entity_id,
        XpbdTopologyEvent* out_events,
        uint32_t max_events,
        uint32_t* out_event_count,
        std::string& err
    ) const;
    XpbdStatus attach_particles_to_rigid(
        XpbdEntityId cloth_or_hair_entity,
        XpbdEntityId rigid_entity,
        const uint32_t* particle_indices,
        const float* local_offsets_xyz,
        uint32_t count,
        float compliance,
        std::string& err
    );

    XpbdStatus step(const XpbdStepParams& params, XpbdStepStats* out_stats, std::string& err);
    XpbdStatus get_info(XpbdWorldInfo& out_info, std::string& err) const;
    uint32_t phase3_capabilities() const;
    uint64_t topology_epoch() const { return topology_epoch_; }

    XpbdStatus map_entity_buffer(XpbdEntityId id, XpbdBufferSemantic sem, XpbdMappedView& out_view, std::string& err);
    void unmap_entity_buffer(XpbdMappedView& view);

private:
    XpbdEntityId add_particle_entity(
        XpbdEntityKind kind,
        uint32_t phase_bit,
        uint32_t count,
        uint32_t material_id,
        const float* positions_xyz,
        const float* velocities_xyz,
        const float* inverse_masses,
        float uniform_w,
        std::string& err
    );
    bool rebuild_shared_bvh(std::string& err);

    std::unique_ptr<rhi::RhiDevice> device_;
    std::unique_ptr<rhi::RhiCommandBatch> batch_;

    ParticlePool particles_;
    RigidBodyPool rigids_;
    ConstraintBank constraints_;
    TetPool tet_pool_;
    RigidJointPool rigid_joint_pool_;
    CosseratRodPool cosserat_rod_pool_;
    ForceFieldPool force_field_pool_;
    DynamicSAHBVH shared_bvh_;
    rhi::RhiBuffer smoke_accumulator_{};

    std::vector<std::unique_ptr<modules::IXpbdModule>> modules_;
    std::unordered_map<XpbdEntityId, EntityRecord> entities_;
    std::unordered_map<XpbdMappingToken, rhi::RhiMappedView> active_views_;
    XpbdEntityId next_entity_id_ = 1;
    uint64_t topology_epoch_ = 0;

    float gravity_[3] = {0.0f, 0.0f, -9.81f};
    float fixed_dt_ = 1.0f / 60.0f;
    uint32_t frame_index_ = 0;

    XpbdCouplingConfig coupling_{};
    std::vector<XpbdForceField> force_fields_;
    modules::ClothHairModule* cloth_hair_module_ = nullptr;
    modules::FluidRigidModule* fluid_rigid_module_ = nullptr;
    modules::CouplingModule* coupling_module_ = nullptr;
    modules::SoftBodyModule* soft_body_module_ = nullptr;
    modules::RigidJointModule* rigid_joint_module_ = nullptr;
};

} // namespace xpbd::core
