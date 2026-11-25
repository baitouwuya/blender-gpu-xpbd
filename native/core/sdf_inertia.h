// SPDX-License-Identifier: GPL-2.0-or-later
// Exact closed-mesh mass properties and local SDF preparation for RigidBodyPool.
#pragma once

#include "pools.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xpbd::core {
namespace sdf_inertia {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct PreparedRigidShape {
    RigidBodyGpuState state{};
    Vec3 center_of_mass{};
    std::vector<Float4> hull_vertices;
    std::vector<float> sdf_values;
};

inline Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 mul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length_sq(Vec3 a) { return dot(a, a); }

inline bool descriptor_has(uint32_t struct_size, size_t offset, size_t bytes) {
    return struct_size >= offset + bytes;
}

template <typename T>
inline T descriptor_value(const XpbdRigidBodyDesc& desc, size_t offset, T fallback = T{}) {
    if (!descriptor_has(desc.struct_size, offset, sizeof(T))) return fallback;
    T value{};
    std::memcpy(&value, reinterpret_cast<const uint8_t*>(&desc) + offset, sizeof(T));
    return value;
}

inline Float4 quat_normalize(const float q[4]) {
    const float n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (n2 <= 1e-20f) return Float4{0.0f, 0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / std::sqrt(n2);
    return Float4{q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

inline Vec3 rotate(const Float4& q, Vec3 v) {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = mul(cross(u, v), 2.0);
    return add(v, add(mul(t, q.w), cross(u, t)));
}

inline double tetra_volume6(Vec3 a, Vec3 b, Vec3 c) {
    return dot(a, cross(b, c));
}

inline double point_triangle_distance_sq(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return length_sq(ap);
    const Vec3 bp = sub(p, b);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return length_sq(bp);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double t = d1 / std::max(1e-30, d1 - d3);
        return length_sq(sub(p, add(a, mul(ab, t))));
    }
    const Vec3 cp = sub(p, c);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return length_sq(cp);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double t = d2 / std::max(1e-30, d2 - d6);
        return length_sq(sub(p, add(a, mul(ac, t))));
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const Vec3 bc = sub(c, b);
        const double t = (d4 - d3) / std::max(1e-30, (d4 - d3) + (d5 - d6));
        return length_sq(sub(p, add(b, mul(bc, t))));
    }
    const double inv = 1.0 / std::max(1e-30, va + vb + vc);
    return length_sq(sub(p, add(a, add(mul(ab, vb * inv), mul(ac, vc * inv)))));
}

inline bool ray_hits_triangle(Vec3 p, Vec3 direction, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 e1 = sub(b, a), e2 = sub(c, a);
    const Vec3 h = cross(direction, e2);
    const double det = dot(e1, h);
    if (std::abs(det) < 1e-12) return false;
    const double inv_det = 1.0 / det;
    const Vec3 s = sub(p, a);
    const double u = inv_det * dot(s, h);
    if (u < 0.0 || u > 1.0) return false;
    const Vec3 q = cross(s, e1);
    const double v = inv_det * dot(direction, q);
    if (v < 0.0 || u + v > 1.0) return false;
    return inv_det * dot(e2, q) > 1e-9;
}

inline bool invert_sym3(const double m[3][3], float out[9]) {
    const double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
    const double a11 = m[1][1], a12 = m[1][2], a22 = m[2][2];
    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double c11 = a00 * a22 - a02 * a02;
    const double c12 = a01 * a02 - a00 * a12;
    const double c22 = a00 * a11 - a01 * a01;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(std::isfinite(det) && std::abs(det) > 1e-18)) return false;
    const double inv = 1.0 / det;
    out[0] = float(c00 * inv); out[1] = float(c01 * inv); out[2] = float(c02 * inv);
    out[3] = float(c01 * inv); out[4] = float(c11 * inv); out[5] = float(c12 * inv);
    out[6] = float(c02 * inv); out[7] = float(c12 * inv); out[8] = float(c22 * inv);
    return true;
}

inline bool prepare_mesh(const XpbdRigidBodyDesc& desc, PreparedRigidShape& out, std::string& err) {
    const uint32_t vertex_count = descriptor_value<uint32_t>(desc, offsetof(XpbdRigidBodyDesc, vertex_count), 0u);
    const uint32_t triangle_count = descriptor_value<uint32_t>(desc, offsetof(XpbdRigidBodyDesc, triangle_count), 0u);
    const float* vertices_xyz = descriptor_value<const float*>(desc, offsetof(XpbdRigidBodyDesc, vertices_xyz), nullptr);
    const uint32_t* triangle_indices = descriptor_value<const uint32_t*>(desc, offsetof(XpbdRigidBodyDesc, triangle_indices), nullptr);
    if (vertex_count < 4u || triangle_count < 4u || !vertices_xyz || !triangle_indices) {
        err = "Rigid body mesh requires at least four vertices/faces and valid geometry pointers";
        return false;
    }

    std::vector<Vec3> vertices(vertex_count);
    Vec3 amin{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
    Vec3 amax{-amin.x, -amin.y, -amin.z};
    for (uint32_t i = 0; i < vertex_count; ++i) {
        const float* p = vertices_xyz + static_cast<size_t>(i) * 3u;
        vertices[i] = Vec3{p[0], p[1], p[2]};
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
            err = "Rigid body mesh contains non-finite coordinates";
            return false;
        }
        amin.x = std::min(amin.x, double(p[0])); amin.y = std::min(amin.y, double(p[1])); amin.z = std::min(amin.z, double(p[2]));
        amax.x = std::max(amax.x, double(p[0])); amax.y = std::max(amax.y, double(p[1])); amax.z = std::max(amax.z, double(p[2]));
    }

    std::vector<std::array<uint32_t, 3>> tris(triangle_count);
    std::unordered_map<uint64_t, uint32_t> edge_use;
    edge_use.reserve(static_cast<size_t>(triangle_count) * 3u);
    auto edge_key = [](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32u) | b;
    };
    double volume6 = 0.0;
    for (uint32_t t = 0; t < triangle_count; ++t) {
        auto& tri = tris[t];
        tri = {triangle_indices[t * 3u], triangle_indices[t * 3u + 1u], triangle_indices[t * 3u + 2u]};
        if (tri[0] >= vertex_count || tri[1] >= vertex_count || tri[2] >= vertex_count ||
            tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) {
            err = "Rigid body mesh contains an invalid triangle";
            return false;
        }
        edge_use[edge_key(tri[0], tri[1])]++;
        edge_use[edge_key(tri[1], tri[2])]++;
        edge_use[edge_key(tri[2], tri[0])]++;
        volume6 += tetra_volume6(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]);
    }
    for (const auto& [edge, uses] : edge_use) {
        (void)edge;
        if (uses != 2u) {
            err = "Rigid body mesh must be a closed manifold mesh";
            return false;
        }
    }
    if (volume6 < 0.0) {
        volume6 = 0.0;
        for (auto& tri : tris) std::swap(tri[1], tri[2]);
        for (const auto& tri : tris) volume6 += tetra_volume6(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]);
    }
    const Vec3 mid = mul(add(amin, amax), 0.5);
    double centered_volume6 = 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (const auto& tri : tris) {
        const Vec3 a = sub(vertices[tri[0]], mid), b = sub(vertices[tri[1]], mid), c = sub(vertices[tri[2]], mid);
        const double d6 = tetra_volume6(a, b, c);
        centered_volume6 += d6;
        cx += d6 * (a.x + b.x + c.x);
        cy += d6 * (a.y + b.y + c.y);
        cz += d6 * (a.z + b.z + c.z);
    }
    const double volume = centered_volume6 / 6.0;
    if (!(std::isfinite(volume) && volume > 1e-9)) {
        err = "Rigid body mesh has zero or invalid volume";
        return false;
    }
    const Vec3 com_local{mid.x + cx / (4.0 * centered_volume6), mid.y + cy / (4.0 * centered_volume6), mid.z + cz / (4.0 * centered_volume6)};
    out.center_of_mass = com_local;

    double cov[3][3] = {};
    for (const auto& tri : tris) {
        const Vec3 a = sub(vertices[tri[0]], com_local), b = sub(vertices[tri[1]], com_local), c = sub(vertices[tri[2]], com_local);
        const double av[3] = {a.x, a.y, a.z}, bv[3] = {b.x, b.y, b.z}, cv[3] = {c.x, c.y, c.z};
        const double d6 = tetra_volume6(a, b, c);
        for (int r = 0; r < 3; ++r) {
            for (int col = r; col < 3; ++col) {
                const double s1 = (av[r] + bv[r] + cv[r]) * (av[col] + bv[col] + cv[col]);
                const double s2 = av[r] * av[col] + bv[r] * bv[col] + cv[r] * cv[col];
                cov[r][col] += (d6 / 120.0) * (s1 + s2);
            }
        }
    }
    cov[1][0] = cov[0][1]; cov[2][0] = cov[0][2]; cov[2][1] = cov[1][2];
    const float density = descriptor_value<float>(desc, offsetof(XpbdRigidBodyDesc, density), 1.0f) > 0.0f
        ? descriptor_value<float>(desc, offsetof(XpbdRigidBodyDesc, density), 1.0f) : 1.0f;
    const double mass = volume * density;
    const double trace = cov[0][0] + cov[1][1] + cov[2][2];
    const double reg = std::max(1e-9, 1e-8 * trace) * density;
    double inertia[3][3] = {};
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            inertia[r][col] = density * ((r == col ? trace : 0.0) - cov[r][col]) + (r == col ? reg : 0.0);
            out.state.inertia_body[r * 3 + col] = float(inertia[r][col]);
        }
    }
    if (!invert_sym3(inertia, out.state.inv_inertia_body)) {
        err = "Rigid body mesh has a degenerate inertia tensor";
        return false;
    }

    out.state.shape_type = XPBD_RIGID_SHAPE_MESH;
    out.state.com_inv_mass.w = float(1.0 / mass);
    out.state.shape_params.w = 1.0f;
    out.state.shape_params.z = 0.0f;
    out.state.sdf_origin = Float4{};
    std::vector<Vec3> local_vertices(vertex_count);
    double max_r2 = 0.0;
    Vec3 lmin{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
    Vec3 lmax{-lmin.x, -lmin.y, -lmin.z};
    for (uint32_t i = 0; i < vertex_count; ++i) {
        local_vertices[i] = sub(vertices[i], com_local);
        lmin.x = std::min(lmin.x, local_vertices[i].x); lmin.y = std::min(lmin.y, local_vertices[i].y); lmin.z = std::min(lmin.z, local_vertices[i].z);
        lmax.x = std::max(lmax.x, local_vertices[i].x); lmax.y = std::max(lmax.y, local_vertices[i].y); lmax.z = std::max(lmax.z, local_vertices[i].z);
        max_r2 = std::max(max_r2, length_sq(local_vertices[i]));
    }
    out.state.shape_params.z = float(std::sqrt(max_r2));

    std::vector<uint8_t> chosen(vertex_count, 0u);
    std::vector<uint32_t> hull_indices;
    hull_indices.reserve(std::min<uint32_t>(64u, vertex_count));
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
        if (dx == 0 && dy == 0 && dz == 0) continue;
        const Vec3 dir{double(dx), double(dy), double(dz)};
        uint32_t best = 0; double best_proj = -std::numeric_limits<double>::max();
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const double proj = dot(local_vertices[i], dir);
            if (proj > best_proj) { best_proj = proj; best = i; }
        }
        if (!chosen[best] && hull_indices.size() < 64u) { chosen[best] = 1u; hull_indices.push_back(best); }
    }
    while (hull_indices.size() < std::min<size_t>(64u, vertex_count)) {
        uint32_t best = vertex_count; double best_distance = -1.0;
        for (uint32_t i = 0; i < vertex_count; ++i) {
            if (chosen[i]) continue;
            double nearest = std::numeric_limits<double>::max();
            for (uint32_t h : hull_indices) nearest = std::min(nearest, length_sq(sub(local_vertices[i], local_vertices[h])));
            if (nearest > best_distance) { best_distance = nearest; best = i; }
        }
        if (best == vertex_count) break;
        chosen[best] = 1u;
        hull_indices.push_back(best);
    }
    for (uint32_t i : hull_indices) out.hull_vertices.push_back(Float4{float(local_vertices[i].x), float(local_vertices[i].y), float(local_vertices[i].z), 0.0f});

    const Vec3 ext = sub(lmax, lmin);
    float h = std::clamp(float(std::min({ext.x, ext.y, ext.z}) / 14.0), 0.05f, 0.45f);
    const float pad = 1.6f;
    auto dimensions = [&](float step, uint32_t& nx, uint32_t& ny, uint32_t& nz) {
        nx = std::max(4u, static_cast<uint32_t>(std::ceil((ext.x + 2.0 * pad) / step)) + 1u);
        ny = std::max(4u, static_cast<uint32_t>(std::ceil((ext.y + 2.0 * pad) / step)) + 1u);
        nz = std::max(4u, static_cast<uint32_t>(std::ceil((ext.z + 2.0 * pad) / step)) + 1u);
    };
    uint32_t nx = 0, ny = 0, nz = 0;
    dimensions(h, nx, ny, nz);
    while (static_cast<uint64_t>(nx) * ny * nz > 262144u) {
        h *= 1.2f;
        dimensions(h, nx, ny, nz);
    }
    out.state.sdf_nx = nx; out.state.sdf_ny = ny; out.state.sdf_nz = nz;
    out.state.shape_params.y = 1.0f / h;
    out.state.sdf_origin = Float4{float(lmin.x - pad), float(lmin.y - pad), float(lmin.z - pad), 0.0f};
    out.sdf_values.resize(static_cast<size_t>(nx) * ny * nz);
    const std::array<Vec3, 3> rays = {Vec3{1.0, 0.00031, 0.00047}, Vec3{0.00043, 1.0, 0.00029}, Vec3{0.00023, 0.00053, 1.0}};
    for (uint32_t z = 0; z < nz; ++z) for (uint32_t y = 0; y < ny; ++y) for (uint32_t x = 0; x < nx; ++x) {
        const Vec3 p{out.state.sdf_origin.x + x * h, out.state.sdf_origin.y + y * h, out.state.sdf_origin.z + z * h};
        double best_sq = std::numeric_limits<double>::max();
        uint32_t inside_votes = 0;
        for (const auto& tri : tris) {
            const Vec3 a = local_vertices[tri[0]], b = local_vertices[tri[1]], c = local_vertices[tri[2]];
            best_sq = std::min(best_sq, point_triangle_distance_sq(p, a, b, c));
        }
        if (p.x >= lmin.x && p.x <= lmax.x && p.y >= lmin.y && p.y <= lmax.y && p.z >= lmin.z && p.z <= lmax.z) {
            for (const Vec3& ray : rays) {
                uint32_t crossings = 0;
                for (const auto& tri : tris) crossings += ray_hits_triangle(p, ray, local_vertices[tri[0]], local_vertices[tri[1]], local_vertices[tri[2]]) ? 1u : 0u;
                inside_votes += crossings & 1u;
            }
        }
        const float sign = inside_votes >= 2u ? -1.0f : 1.0f;
        out.sdf_values[static_cast<size_t>(x) + static_cast<size_t>(nx) * (y + static_cast<size_t>(ny) * z)] = sign * float(std::sqrt(best_sq));
    }
    return true;
}

inline void prepare_sphere(const XpbdRigidBodyDesc& desc, PreparedRigidShape& out) {
    const float radius = std::max(1e-4f, descriptor_value<float>(desc, offsetof(XpbdRigidBodyDesc, radius), 0.05f));
    const float density = std::max(1e-4f, descriptor_value<float>(desc, offsetof(XpbdRigidBodyDesc, density), 1.0f));
    const float mass = 4.188790204786f * radius * radius * radius * density;
    const float inertia = 0.4f * mass * radius * radius;
    out.state.shape_type = XPBD_RIGID_SHAPE_SPHERE;
    out.state.shape_params = Float4{radius, 0.0f, radius, 0.0f};
    out.state.com_inv_mass.w = 1.0f / mass;
    for (int i = 0; i < 9; ++i) out.state.inertia_body[i] = (i % 4 == 0) ? inertia : 0.0f;
    for (int i = 0; i < 9; ++i) out.state.inv_inertia_body[i] = (i % 4 == 0) ? 1.0f / inertia : 0.0f;
}

inline bool append_to_pool(
    rhi::RhiDevice& dev,
    RigidBodyPool& pool,
    uint32_t index,
    XpbdEntityId entity_id,
    const XpbdRigidBodyDesc& desc,
    std::string& err
) {
    PreparedRigidShape prepared{};
    const XpbdRigidShapeType shape = descriptor_value<XpbdRigidShapeType>(desc, offsetof(XpbdRigidBodyDesc, shape_type), XPBD_RIGID_SHAPE_SPHERE);
    if (shape == XPBD_RIGID_SHAPE_MESH) {
        if (!prepare_mesh(desc, prepared, err)) return false;
    } else {
        prepare_sphere(desc, prepared);
        if (!descriptor_has(desc.struct_size, offsetof(XpbdRigidBodyDesc, shape_type), sizeof(XpbdRigidShapeType))) {
            prepared.state.com_inv_mass.w = desc.inverse_mass;
            std::memcpy(prepared.state.inv_inertia_body, desc.inverse_inertia_body, sizeof(prepared.state.inv_inertia_body));
        }
    }
    const Float4 q = quat_normalize(desc.orientation_xyzw);
    const Vec3 world_com = rotate(q, prepared.center_of_mass);
    prepared.state.com_inv_mass.x = desc.position[0] + float(world_com.x);
    prepared.state.com_inv_mass.y = desc.position[1] + float(world_com.y);
    prepared.state.com_inv_mass.z = desc.position[2] + float(world_com.z);
    prepared.state.rot_xyzw = q;
    prepared.state.pred_com_sdf_off = Float4{prepared.state.com_inv_mass.x, prepared.state.com_inv_mass.y, prepared.state.com_inv_mass.z, 0.0f};
    prepared.state.pred_rot_xyzw = q;
    prepared.state.vel_flags = Float4{desc.linear_velocity[0], desc.linear_velocity[1], desc.linear_velocity[2], 0.0f};
    prepared.state.omega_shape = Float4{desc.angular_velocity[0], desc.angular_velocity[1], desc.angular_velocity[2], 0.0f};
    std::memcpy(&prepared.state.vel_flags.w, &desc.flags, sizeof(uint32_t));
    prepared.state.entity_id = entity_id;
    prepared.state.sdf_count = static_cast<uint32_t>(prepared.sdf_values.size());
    prepared.state.hull_count = static_cast<uint32_t>(prepared.hull_vertices.size());

    if (!pool.ensure_capacity(dev, index + 1u, err)) return false;
    if (!prepared.sdf_values.empty()) {
        if (!pool.ensure_sdf_capacity(dev, pool.sdf_count + prepared.state.sdf_count, err)) return false;
        prepared.state.pred_com_sdf_off.w = 0.0f;
        std::memcpy(&prepared.state.pred_com_sdf_off.w, &pool.sdf_count, sizeof(uint32_t));
        if (!dev.upload_buffer(pool.sdf_pool, static_cast<size_t>(pool.sdf_count) * sizeof(float), prepared.sdf_values.data(), prepared.sdf_values.size() * sizeof(float), err)) return false;
        pool.sdf_count += prepared.state.sdf_count;
    }
    if (!prepared.hull_vertices.empty()) {
        if (!pool.ensure_hull_capacity(dev, pool.hull_count + prepared.state.hull_count, err)) return false;
        prepared.state.hull_offset = pool.hull_count;
        if (!dev.upload_buffer(pool.hull_vertices, static_cast<size_t>(pool.hull_count) * sizeof(Float4), prepared.hull_vertices.data(), prepared.hull_vertices.size() * sizeof(Float4), err)) return false;
        pool.hull_count += prepared.state.hull_count;
    }
    if (!dev.upload_buffer(pool.states, static_cast<size_t>(index) * sizeof(RigidBodyGpuState), &prepared.state, sizeof(prepared.state), err)) return false;
    const size_t a_off = static_cast<size_t>(index) * RigidBodyPool::SCHUR_A_STRIDE * sizeof(uint32_t);
    const size_t g_off = static_cast<size_t>(index) * RigidBodyPool::SCHUR_G_STRIDE * sizeof(uint32_t);
    return dev.zero_buffer(pool.schur_A, a_off, RigidBodyPool::SCHUR_A_STRIDE * sizeof(uint32_t), err) &&
           dev.zero_buffer(pool.schur_g, g_off, RigidBodyPool::SCHUR_G_STRIDE * sizeof(uint32_t), err) &&
           dev.zero_buffer(pool.drag_impulse, g_off, RigidBodyPool::SCHUR_G_STRIDE * sizeof(uint32_t), err);
}

} // namespace sdf_inertia
} // namespace xpbd::core
