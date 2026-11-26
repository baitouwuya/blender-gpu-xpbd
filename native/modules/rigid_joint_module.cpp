// SPDX-License-Identifier: GPL-2.0-or-later
#include "rigid_joint_module.h"
#include <cstddef>

namespace xpbd::modules {
namespace prep = core::joint_prep;
using core::Float4;
using core::Uint4;
namespace {
enum : uint32_t { clear_rows = 70, solve_rows = 71, check_break = 72, publish = 73 };
struct Push {
    uint32_t count, offset, bodies, begin, span, flags, reserved0, reserved1;
    float dt, inv_dt, time, tail[21];
};
static_assert(sizeof(Push) == 128 && offsetof(Push, dt) == 32 && offsetof(Push, time) == 40);
using Gpu = core::RigidBodyGpuState;
static_assert(sizeof(Gpu) == 240 && offsetof(Gpu, com_inv_mass) == 0 && offsetof(Gpu, rot_xyzw) == 16 &&
              offsetof(Gpu, vel_flags) == 32 && offsetof(Gpu, pred_com_sdf_off) == 64 &&
              offsetof(Gpu, pred_rot_xyzw) == 80 && offsetof(Gpu, inv_inertia_body) == 164);
Float4 xyz(const float* v) { return {v[0], v[1], v[2], 0}; }
prep::Record record(const XpbdRigidJointDesc& d, prep::Endpoints endpoints, double time) {
    prep::Record j{d, endpoints, time};
    j.state.struct_size = sizeof(j.state);
    j.state.type = d.type;
    j.state.flags = d.flags;
    j.state.body_a = d.body_a;
    j.state.body_b = d.body_b;
    return j;
}
bool fill_snapshot(const prep::Record& j, XpbdRigidJointState& s, const Float4* lambdas,
                   const Float4* bounds, const Float4* material) {
    s = j.state;
    if (s.broken || j.slot == prep::world)
        return true;
    const auto& d = j.desc;
    for (uint32_t i = 0; i < 6; ++i) {
        const Float4& bound = i < 4 ? bounds[i] : material[i - 4];
        const float x = s.stretch[i] = bound.w;
        const Uint4 mode = prep::modes(d, i >= 3);
        const uint32_t m = i % 3 == 0 ? mode.x : (i % 3 == 1 ? mode.y : mode.z);
        const float lo = (i < 3 ? d.linear_lower : d.angular_lower)[i % 3];
        const float hi = (i < 3 ? d.linear_upper : d.angular_upper)[i % 3];
        (i < 3 ? s.linear_error : s.angular_error)[i % 3] =
            m == 2 ? x : (m == 1 ? x - std::clamp(x, lo, hi) : 0);
        const Float4& v = lambdas[i / 4];
        const float row_lambda = i % 4 == 0 ? v.x : i % 4 == 1 ? v.y : i % 4 == 2 ? v.z : v.w;
        s.applied_impulse[i] = row_lambda * lambdas[1].w;
    }
    if (prep::circular_cone(d)) {
        const float angle = std::hypot(s.stretch[4], s.stretch[5]);
        for (int k = 4; k < 6; ++k) {
            const float n = angle > 0 ? s.stretch[k] / angle : 0;
            s.angular_error[k - 3] = n * std::max(0.f, angle - d.angular_upper[1]);
            s.applied_impulse[k] += n * lambdas[1].z * lambdas[1].w;
        }
    }
    return true;
}
} // namespace

bool RigidJointModule::on_register(WorldContext& ctx, std::string& err) {
    if (!ctx.device || !ctx.rigids || !ctx.rigid_joint_pool) {
        err = "RigidJointModule requires device, rigid bodies and joint pool";
        return false;
    }
    device_ = ctx.device;
    rigids_ = ctx.rigids;
    pool_ = ctx.rigid_joint_pool;
    return true;
}
XpbdStatus RigidJointModule::add_rigid_joint(XpbdEntityId id, const XpbdRigidJointDesc& d, Endpoints p,
                                             std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Add rigid joint", err))
        return XPBD_STATUS_BUFFER_MAPPED;
    if (!prep::validate(d, p, rigids_->count, err))
        return XPBD_STATUS_INVALID_ARGUMENT;
    if (!id || !joints_.emplace(id, record(d, p, time_)).second) {
        err = "Invalid or duplicate joint ID";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    dirty_ = true;
    return XPBD_STATUS_OK;
}
XpbdStatus RigidJointModule::update_rigid_joint(XpbdEntityId id, const XpbdRigidJointDesc& d, Endpoints p,
                                                std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Update rigid joint", err))
        return XPBD_STATUS_BUFFER_MAPPED;
    auto it = joints_.find(id);
    if (it == joints_.end()) {
        err = "Unknown joint ID";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (!prep::validate(d, p, rigids_->count, err))
        return XPBD_STATUS_INVALID_ARGUMENT;
    it->second = record(d, p, time_);
    dirty_ = true;
    return XPBD_STATUS_OK;
}
XpbdStatus RigidJointModule::remove_entity(XpbdEntityId id, std::vector<XpbdEntityId>& retired,
                                           std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Retire rigid joints", err))
        return XPBD_STATUS_BUFFER_MAPPED;
    if (!id) {
        err = "Entity 0 is the world anchor, not a removable entity";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    for (auto it = joints_.begin(); it != joints_.end();) {
        const auto& d = it->second.desc;
        if (it->first == id || d.body_a == id || d.body_b == id) {
            retired.push_back(it->first);
            it = joints_.erase(it);
            dirty_ = true;
        } else
            ++it;
    }
    return XPBD_STATUS_OK;
}

bool RigidJointModule::prepare_frame(std::string& err) {
    if (!dirty_)
        return true;
    if (!core::assert_no_active_mappings(*device_, "Repack rigid joints", err))
        return false;
    std::vector<uint32_t> colors;
    auto order = prep::color(joints_, colors);
    if (order.size() > UINT32_MAX / 4) {
        err = "Joint buffer indexing exceeds 32 bits";
        return false;
    }
    auto n = static_cast<uint32_t>(order.size());
    auto& p = *pool_;
    if (!p.ensure_capacity(*device_, n, err))
        return false;
    std::vector<Uint4> ep(n), modes(2 * n);
    std::vector<Float4> frames(4 * n), bounds(4 * n), material(4 * n), targets(2 * n), speeds(2 * n),
        stiffness(2 * n), thresholds(n);
    std::vector<uint32_t> flags(n), bits((n + 31) / 32);
    uint32_t breakable = 0;
    for (uint32_t i = 0; i < n; ++i) {
        auto& j = joints_.at(order[i]);
        const auto& d = j.desc;
        ep[i] = {j.bodies.a, j.bodies.b, d.type, 0};
        frames[4 * i] = xyz(d.local_anchor_a);
        frames[4 * i + 1] = xyz(d.local_anchor_b);
        frames[4 * i + 2] = prep::frame(d.local_frame_a_xyzw);
        frames[4 * i + 3] = prep::frame(d.local_frame_b_xyzw);
        modes[2 * i] = prep::modes(d, false);
        modes[2 * i + 1] = prep::modes(d, true);
        modes[2 * i + 1].w = prep::circular_cone(d);
        bounds[4 * i] = xyz(d.linear_lower);
        bounds[4 * i + 1] = xyz(d.linear_upper);
        bounds[4 * i + 2] = xyz(d.angular_lower);
        bounds[4 * i + 3] = xyz(d.angular_upper);
        for (uint32_t g = 0; g < 2; ++g) {
            material[4 * i + g] = xyz(d.compliance + 3 * g);
            material[4 * i + 2 + g] = xyz(d.damping + 3 * g);
            targets[2 * i + g] = xyz(d.drive_target + 3 * g);
            speeds[2 * i + g] = xyz(d.drive_velocity + 3 * g);
            stiffness[2 * i + g] = xyz(d.drive_stiffness + 3 * g);
        }
        thresholds[i] = {d.break_force, d.break_torque, float(j.start_time - time_), 0};
        flags[i] = d.flags;
        if (j.state.broken) {
            flags[i] |= prep::broken;
            bits[i / 32] |= 1u << (i % 32);
        } else if (d.flags & XPBD_RIGID_JOINT_FLAG_BREAKABLE)
            ++breakable;
    }
    auto put = [&](rhi::RhiBuffer b, const auto& v) {
        return v.empty() || device_->upload_buffer(b, 0, v.data(), v.size() * sizeof(v[0]), err);
    };
    if (!put(p.joint_bodies, ep) || !put(p.joint_frames, frames) || !put(p.limit_modes, modes) ||
        !put(p.limit_bounds, bounds) || !put(p.compliance_damping, material) ||
        !put(p.drive_targets, targets) || !put(p.drive_velocities, speeds) ||
        !put(p.drive_stiffness, stiffness) || !put(p.break_thresholds, thresholds) || !put(p.flags, flags) ||
        !put(p.break_bitset, bits))
        return false;
    for (uint32_t i = 0; i < n; ++i)
        joints_.at(order[i]).slot = i;
    p.color_offsets = std::move(colors);
    p.count = n;
    breakable_ = breakable;
    pack_time_ = time_;
    dirty_ = false;
    return true;
}
bool RigidJointModule::on_frame_prep(WorldContext&, std::string& err) {
    if (dirty_) {
        err = "Call RigidJointModule::prepare_frame before command recording";
        return false;
    }
    return true;
}

bool RigidJointModule::dispatch(WorldContext& ctx, rhi::RhiCommandList& batch, uint32_t kernel, uint32_t begin,
                                uint32_t count, std::string& err) {
    if (!count)
        return true;
    const auto* pipeline = device_->get_pipeline(kernel);
    if (!pipeline || pipeline->num_storage_buffers != 13 || pipeline->push_constant_bytes != sizeof(Push)) {
        err = "Missing or incompatible rigid joint kernel " + std::to_string(kernel);
        return false;
    }
    const auto& p = *pool_;
    const rhi::RhiBuffer buffers[] = {
        rigids_->states,      p.joint_bodies,  p.joint_frames,     p.limit_modes,     p.limit_bounds,
        p.compliance_damping, p.drive_targets, p.drive_velocities, p.drive_stiffness, p.break_thresholds,
        p.row_lambdas,        p.flags,         p.break_bitset};
    Push pc{};
    pc.count = p.count;
    pc.bodies = rigids_->count;
    pc.dt = ctx.substep_dt;
    pc.inv_dt = 1.0f / pc.dt;
    pc.time = float(time_ - pack_time_ + (ctx.substep_index + 1) * double(pc.dt));
    // Vulkan guarantees 65535 workgroups along X. Chunk within a disjoint color.
    while (count) {
        pc.offset = pc.begin = begin;
        pc.span = std::min(count, 65535u * pipeline->threadgroup_size);
        if (!batch.dispatch(*pipeline, pc.span, buffers, 13, &pc, sizeof(pc), err))
            return false;
        begin += pc.span;
        count -= pc.span;
    }
    batch.barrier();
    return true;
}
bool RigidJointModule::on_predict(WorldContext& c, std::string& e) {
    return dispatch(c, *c.batch, clear_rows, 0, pool_->count, e);
}
bool RigidJointModule::on_solve_iter(WorldContext& c, uint32_t, std::string& e) {
    const auto& offsets = pool_->color_offsets;
    for (size_t i = 1; i < offsets.size(); ++i)
        if (!dispatch(c, *c.batch, solve_rows, offsets[i - 1], offsets[i] - offsets[i - 1], e))
            return false;
    return true;
}
bool RigidJointModule::on_substep_finish(WorldContext& c, rhi::RhiCommandList& batch) {
    return !breakable_ || dispatch(c, batch, check_break, 0, (pool_->count + 31) / 32, *c.error);
}
bool RigidJointModule::on_post_vel(WorldContext& c, std::string& e) {
    // A break may happen in any substep. Without breakables, only the last
    // committed pose is observable by the caller.
    return !breakable_ || c.substep_index + 1 == c.substep_count ||
           dispatch(c, *c.batch, publish, 0, pool_->count, e);
}
bool RigidJointModule::on_frame_finish(WorldContext& c, std::string& e) {
    return dispatch(c, *c.batch, publish, 0, pool_->count, e);
}

bool RigidJointModule::snapshot(const prep::Record& j, XpbdRigidJointState& s, std::string& err) const {
    if (j.state.broken || j.slot == prep::world) {
        s = j.state;
        return true;
    }
    std::array<Float4, 2> lambdas;
    std::array<Float4, 4> bounds;
    std::array<Float4, 4> material;
    const size_t slot = size_t(j.slot);
    if (!device_->download_buffer(pool_->row_lambdas, slot * 2 * sizeof(Float4), lambdas.data(), sizeof(lambdas), err) ||
        !device_->download_buffer(pool_->limit_bounds, slot * 4 * sizeof(Float4), bounds.data(), sizeof(bounds), err) ||
        !device_->download_buffer(pool_->compliance_damping, slot * 4 * sizeof(Float4), material.data(), sizeof(material), err))
        return false;
    return fill_snapshot(j, s, lambdas.data(), bounds.data(), material.data());
}
XpbdStatus RigidJointModule::get_rigid_joint_state(XpbdEntityId id, XpbdRigidJointState& out,
                                                   std::string& e) const {
    auto it = joints_.find(id);
    if (it == joints_.end() || out.struct_size != sizeof(out)) {
        e = "Invalid joint ID/state size";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    return snapshot(it->second, out, e) ? XPBD_STATUS_OK : XPBD_STATUS_BACKEND_FAILURE;
}
bool RigidJointModule::on_frame_post_submit(WorldContext& c) {
    std::vector<std::pair<XpbdEntityId, XpbdRigidJointState>> impacts;
    if (breakable_) {
        std::vector<uint32_t> bits((pool_->count + 31) / 32);
        if (!device_->download_buffer(pool_->break_bitset, 0, bits.data(), bits.size() * sizeof(bits[0]), *c.error))
            return false;
        bool has_impacts = false;
        for (const auto& [id, j] : joints_) {
            if (!j.state.broken && (bits[j.slot / 32] & (1u << (j.slot % 32)))) {
                has_impacts = true;
                break;
            }
        }
        if (has_impacts) {
            std::vector<Float4> lambdas(2ull * pool_->count);
            std::vector<Float4> bounds(4ull * pool_->count);
            std::vector<Float4> material(4ull * pool_->count);
            if (!device_->download_buffer(pool_->row_lambdas, 0, lambdas.data(), lambdas.size() * sizeof(lambdas[0]), *c.error) ||
                !device_->download_buffer(pool_->limit_bounds, 0, bounds.data(), bounds.size() * sizeof(bounds[0]), *c.error) ||
                !device_->download_buffer(pool_->compliance_damping, 0, material.data(), material.size() * sizeof(material[0]), *c.error))
                return false;
            for (auto& [id, j] : joints_) {
                if (j.state.broken || !(bits[j.slot / 32] & (1u << (j.slot % 32))))
                    continue;
                XpbdRigidJointState impact{};
                fill_snapshot(j, impact, lambdas.data() + 2ull * j.slot, bounds.data() + 4ull * j.slot,
                              material.data() + 4ull * j.slot);
                impact.broken = 1;
                impacts.emplace_back(id, impact);
            }
        }
    }
    // Publish only after all readbacks succeed; a failed transfer cannot lose half a break batch.
    events_.clear();
    events_.reserve(impacts.size());
    for (const auto& [id, impact] : impacts) {
        joints_.at(id).state = impact;
        --breakable_;
        XpbdTopologyEvent ev{};
        ev.struct_size = sizeof(ev);
        ev.type = XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN;
        ev.entity_id = id;
        ev.constraint_index = 0;
        ev.vertex_a = ev.vertex_b = UINT32_MAX;
        events_.push_back(ev);
    }
    time_ += double(c.substep_dt) * c.substep_count;
    return true;
}
} // namespace xpbd::modules
