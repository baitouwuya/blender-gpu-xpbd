// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Pluggable Physics Module Interface
//
// Phase 1+ modules (Cloth, Hair, PBF-Fluid, Rigid, Coupling, SoftBody Tet FEM,
// RigidJoint, Granular) plug into the Unified Substep Orchestrator via IXpbdModule
// without modifying the Compute RHI or World core.
#pragma once

#include "../core/pools.h"
#include "../core/shared_bvh.h"
#include "../include/xpbd_world_capi.h"
#include "../rhi/rhi.h"

#include <cstdint>
#include <string>
#include <vector>

namespace xpbd::rhi {
using RhiCommandList = RhiCommandBatch;
}

namespace xpbd::modules {

struct XpbdModuleContext {
    rhi::RhiDevice* device = nullptr;
    rhi::RhiCommandBatch* batch = nullptr;
    core::ParticlePool* particles = nullptr;
    core::RigidBodyPool* rigids = nullptr;
    core::ConstraintBank* constraints = nullptr;
    core::TetPool* tet_pool = nullptr;
    core::RigidJointPool* rigid_joint_pool = nullptr;
    core::CosseratRodPool* cosserat_rods = nullptr;
    core::ForceFieldPool* force_field_pool = nullptr;
    core::DynamicSAHBVH* shared_bvh = nullptr;
    rhi::RhiBuffer smoke_accumulator{};

    const XpbdStepParams* step_params = nullptr;
    const XpbdCouplingConfig* coupling = nullptr;
    const std::vector<XpbdForceField>* force_fields = nullptr;
    bool coupling_active = false;
    bool coupling_rigid_active = false;

    float gravity[3] = {0.0f, 0.0f, -9.81f};
    float substep_dt = 1.0f / 240.0f;
    uint32_t substep_index = 0;
    uint32_t substep_count = 1;
    uint32_t self_collision_interval = 1;
    uint32_t frame_index = 0;
    uint64_t topology_epoch = 0;
    std::string* error = nullptr;
};

using WorldContext = XpbdModuleContext;

class IXpbdModule {
public:
    virtual ~IXpbdModule() = default;

    virtual const char* name() const = 0;
    virtual bool on_register(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_frame_prep(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_predict(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_broadphase(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_solve_iter(XpbdModuleContext& /*ctx*/, uint32_t /*iter*/, std::string& /*err*/) { return true; }
    virtual bool on_substep_finish(WorldContext& /*ctx*/, rhi::RhiCommandList& /*command_list*/) { return true; }
    virtual bool on_post_vel(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_frame_finish(XpbdModuleContext& /*ctx*/, std::string& /*err*/) { return true; }
    virtual bool on_frame_post_submit(WorldContext& /*ctx*/) { return true; }
};

} // namespace xpbd::modules
