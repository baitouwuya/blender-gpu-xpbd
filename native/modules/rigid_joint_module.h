// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "module_interface.h"
#include "../core/joint_prep.h"

namespace xpbd::modules {
class RigidJointModule final : public IXpbdModule {
public:
    using Endpoints = core::joint_prep::Endpoints;
    const char* name() const override { return "RigidJoint"; }
    bool on_register(WorldContext&, std::string&) override;
    // World validates live entity kinds and resolves IDs to pool indices. ABI body_b=0
    // maps to Endpoints::b=UINT32_MAX. Anchors are COM-local (B world: absolute).
    // stretch[] = A-B in frame A, then B relative to A in radians; distance uses
    // only row 0. Hinge/ball use twist X and swing YZ; other angular rows use log(R).
    // Equal symmetric limited Y/Z ball angles select a circular cone. Drive targets
    // advance by drive_velocity * simulated seconds since add/update. An update
    // explicitly rearms the joint. Applied impulses are lambda/h, not lambda/h^2.
    XpbdStatus add_rigid_joint(XpbdEntityId, const XpbdRigidJointDesc&, Endpoints, std::string&);
    XpbdStatus update_rigid_joint(XpbdEntityId, const XpbdRigidJointDesc&, Endpoints, std::string&);
    XpbdStatus get_rigid_joint_state(XpbdEntityId, XpbdRigidJointState&, std::string&) const;
    XpbdStatus remove_entity(XpbdEntityId, std::vector<XpbdEntityId>& retired, std::string&);
    bool prepare_frame(std::string&); // before batch.begin; dirty-only pool repack/upload
    bool on_frame_prep(WorldContext&, std::string&) override;
    bool on_predict(WorldContext&, std::string&) override;
    bool on_solve_iter(WorldContext&, uint32_t, std::string&) override;
    bool on_substep_finish(WorldContext&, rhi::RhiCommandList&) override;
    bool on_post_vel(WorldContext&, std::string&) override;
    bool on_frame_finish(WorldContext&, std::string&) override;
    bool on_frame_post_submit(WorldContext&) override;
    // New breaks for the last submitted frame, once per descriptor lifetime. World stamps its epoch.
    const std::vector<XpbdTopologyEvent>& break_events() const { return events_; }

private:
    bool dispatch(WorldContext&, rhi::RhiCommandList&, uint32_t kernel, uint32_t begin, uint32_t count,
                  std::string&);
    bool snapshot(const core::joint_prep::Record&, XpbdRigidJointState&, std::string&) const;
    rhi::RhiDevice* device_{};
    core::RigidBodyPool* rigids_{};
    core::RigidJointPool* pool_{};
    core::joint_prep::Records joints_;
    std::vector<XpbdTopologyEvent> events_;
    bool dirty_ = false;
    uint32_t breakable_ = 0;
    double time_ = 0;
    double pack_time_ = 0;
};
} // namespace xpbd::modules
