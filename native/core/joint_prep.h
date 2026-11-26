// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "pools.h"
#include <array>
#include <cmath>
#include <map>
#include <unordered_set>

namespace xpbd::core::joint_prep {
constexpr uint32_t world = UINT32_MAX, broken = 1u << 31;
struct Endpoints {
    uint32_t a, b;
};
struct Record {
    XpbdRigidJointDesc desc{};
    Endpoints bodies{};
    double start_time{};
    uint32_t slot = world;
    XpbdRigidJointState state{}; // initial state or immutable impact snapshot
};
using Records = std::map<XpbdEntityId, Record>; // stable tie-break for colors/events

inline bool validate(const XpbdRigidJointDesc& d, Endpoints p, uint32_t body_count, std::string& err) {
    auto reject = [&](const char* reason) {
        err = reason;
        return false;
    };
    if (d.struct_size != sizeof(d) || d.type > XPBD_RIGID_JOINT_GENERIC_6DOF ||
        (d.flags & ~(XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR | XPBD_RIGID_JOINT_FLAG_BREAKABLE)))
        return reject("Invalid rigid joint descriptor size, type or flags");
    if (!d.body_a || d.body_a == d.body_b || p.a >= body_count || p.a == p.b ||
        (d.body_b == 0) != (p.b == world) || (p.b != world && p.b >= body_count))
        return reject("Expected distinct live rigid endpoints (only B may be world)");
    if (p.a > (UINT32_MAX - 14) / 15 || (p.b != world && p.b > (UINT32_MAX - 14) / 15))
        return reject("Rigid endpoint exceeds 32-bit shader word indexing");
    for (auto q : {d.local_frame_a_xyzw, d.local_frame_b_xyzw}) {
        double norm2 = 0;
        for (int k = 0; k < 4; ++k)
            norm2 += double(q[k]) * q[k];
        if (!std::isfinite(norm2) || norm2 < 1e-16)
            return reject("Invalid joint frame quaternion");
    }
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(d.local_anchor_a[k]) || !std::isfinite(d.local_anchor_b[k]))
            return reject("Invalid joint anchor");
        for (int a = 0; a < 2; ++a) {
            auto mode = (a ? d.angular_limit_mode : d.linear_limit_mode)[k];
            float lo = (a ? d.angular_lower : d.linear_lower)[k],
                  hi = (a ? d.angular_upper : d.linear_upper)[k];
            if (mode > XPBD_JOINT_LIMIT_LOCKED || !std::isfinite(lo) || !std::isfinite(hi) ||
                (mode == XPBD_JOINT_LIMIT_LIMITED && lo > hi))
                return reject("Invalid joint limit interval/mode");
            if (a && mode == XPBD_JOINT_LIMIT_LIMITED && (lo < -3.14159274f || hi > 3.14159274f))
                return reject("Angular limits use the principal interval [-pi, pi]");
        }
    }
    if (d.type == XPBD_RIGID_JOINT_DISTANCE && (d.linear_lower[0] < 0 || d.linear_upper[0] < d.linear_lower[0]))
        return reject("Distance requires 0 <= linear_lower[0] <= linear_upper[0]");
    for (int i = 0; i < 6; ++i) {
        for (float v : {d.compliance[i], d.damping[i], d.drive_stiffness[i]})
            if (!std::isfinite(v) || v < 0)
                return reject("Negative or non-finite joint material/drive");
        if (!std::isfinite(d.drive_target[i]) || !std::isfinite(d.drive_velocity[i]))
            return reject("Invalid motor target");
    }
    if (!std::isfinite(d.break_force) || !std::isfinite(d.break_torque) || d.break_force < 0 ||
        d.break_torque < 0 ||
        ((d.flags & XPBD_RIGID_JOINT_FLAG_BREAKABLE) && !(d.break_force > 0 || d.break_torque > 0)))
        return reject(
            "Breakable joints need a positive force or torque threshold (zero disables that channel)");
    return true;
}

inline std::vector<XpbdEntityId> color(const Records& joints, std::vector<uint32_t>& offsets) {
    std::vector<std::vector<XpbdEntityId>> groups;
    std::map<uint32_t, std::unordered_set<uint32_t>> used;
    for (const auto& [id, j] : joints) {
        auto [a, b] = j.bodies;
        uint32_t c = 0;
        while (used[a].contains(c) || (b != world && used[b].contains(c)))
            ++c;
        used[a].insert(c);
        if (b != world)
            used[b].insert(c);
        if (c == groups.size())
            groups.emplace_back();
        groups[c].push_back(id);
    }
    offsets.assign(1, 0);
    std::vector<XpbdEntityId> order;
    for (auto& group : groups) {
        order.insert(order.end(), group.begin(), group.end());
        offsets.push_back(static_cast<uint32_t>(order.size()));
    }
    return order;
}

// Frame X is the hinge/slide axis; LOCKED always means frame-space zero.
inline Uint4 modes(const XpbdRigidJointDesc& d, bool angular) {
    const auto* m = angular ? d.angular_limit_mode : d.linear_limit_mode;
    constexpr uint32_t lock = XPBD_JOINT_LIMIT_LOCKED;
    switch (d.type) {
    case XPBD_RIGID_JOINT_FIXED:
        return {lock, lock, lock, 0};
    case XPBD_RIGID_JOINT_BALL:
        if (!angular)
            return {lock, lock, lock, 0};
        break;
    case XPBD_RIGID_JOINT_HINGE:
        return {angular ? m[0] : lock, lock, lock, 0};
    case XPBD_RIGID_JOINT_SLIDER:
        return {angular ? lock : m[0], lock, lock, 0};
    case XPBD_RIGID_JOINT_DISTANCE:
        return {angular ? 0u : uint32_t(XPBD_JOINT_LIMIT_LIMITED), 0, 0, 0};
    }
    return {m[0], m[1], m[2], 0};
}
inline bool circular_cone(const XpbdRigidJointDesc& d) {
    return d.type == XPBD_RIGID_JOINT_BALL && d.angular_limit_mode[1] == XPBD_JOINT_LIMIT_LIMITED &&
           d.angular_limit_mode[2] == XPBD_JOINT_LIMIT_LIMITED && d.angular_upper[1] > 0 &&
           d.angular_lower[1] == -d.angular_upper[1] && d.angular_upper[1] == d.angular_upper[2] &&
           d.angular_lower[1] == d.angular_lower[2];
}
inline Float4 frame(const float* q) {
    double s = 0;
    for (int k = 0; k < 4; ++k)
        s += double(q[k]) * q[k];
    s = 1 / std::sqrt(s);
    return {float(q[0] * s), float(q[1] * s), float(q[2] * s), float(q[3] * s)};
}
} // namespace xpbd::core::joint_prep
