// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "pools.h"
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace xpbd::core::tet {
using Face = std::array<uint32_t, 3>;
using Indices = std::array<uint32_t, 4>;
using V = std::array<double, 3>;
inline V cross(V a, V b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V sub(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline bool positive_f32(double x) {
    return x >= std::numeric_limits<float>::min() && x <= std::numeric_limits<float>::max();
}
struct Element {
    Indices ids;
    Float4 inv[3], material, params;
};
struct Prepared {
    std::vector<Element> elements; // physically ordered by color
    std::vector<uint32_t> offsets; // half-open local color runs; includes end
    std::vector<Face> surface;     // outward-wound, local particle IDs
};
inline bool prepare(const XpbdSoftBodyDesc& d, Prepared& out, std::string& err) {
    auto fail = [&](const char* reason) {
        err = reason;
        return false;
    };
    constexpr uint32_t known = XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION | XPBD_SOFT_BODY_FLAG_ENABLE_GROUND |
                               XPBD_SOFT_BODY_FLAG_ENABLE_PINS | XPBD_SOFT_BODY_FLAG_ENABLE_FLUID_COUPLING |
                               XPBD_SOFT_BODY_FLAG_ENABLE_RIGID_COUPLING | XPBD_SOFT_BODY_FLAG_USE_LAME;
    if (d.struct_size != sizeof(d) || (d.flags & ~known) || d.reserved0 || d.reserved1[0] || d.reserved1[1] ||
        !d.positions_xyz || !d.tet_indices || !d.tet_count || d.vertex_count < 4 || d.vertex_count > 0x7fffffffu ||
        d.tet_count > 0x7fffffffu || bool(d.surface_triangle_count) != bool(d.surface_triangles))
        return fail("Invalid soft-body descriptor/counts");
    for (float x : {d.young_modulus, d.lame_lambda, d.lame_mu, d.deviatoric_compliance, d.hydrostatic_compliance,
                    d.volume_scale, d.damping, d.friction, d.thickness})
        if (!std::isfinite(x))
            return fail("Non-finite soft-body material");
    if (!(d.volume_scale > 0) || d.damping < 0 || d.thickness < 0 || d.friction < 0 ||
        d.deviatoric_compliance < 0 || d.hydrostatic_compliance < 0)
        return fail("Invalid soft-body material range");
    double lambda = d.lame_lambda, mu = d.lame_mu;
    if (!(d.flags & XPBD_SOFT_BODY_FLAG_USE_LAME)) {
        const double nu = d.poisson_ratio, E = d.young_modulus;
        if (!(nu > -1 && nu < 0.5) || E < 0)
            return fail("Require -1 < Poisson ratio < 0.5 and nonnegative Young modulus");
        mu = E / (2 * (1 + nu));
        // Stable NH's determinant coefficient is classical first Lame + mu:
        // the second-order expansion otherwise gives the wrong Poisson ratio.
        lambda = E / ((1 + nu) * (1 - 2 * nu)) * 0.5;
    } else {
        // USE_LAME supplies the coefficients of the two requested energy terms
        // directly: alpha_H=1/(lambda*V0), alpha_D=1/(mu*V0).
        if (mu < 0 || lambda < 0)
            return fail("Negative direct Neo-Hookean coefficient");
    }
    if ((!lambda && !d.hydrostatic_compliance) || (lambda && !positive_f32(lambda)) || (mu && !positive_f32(mu)))
        return fail("Specify a finite volumetric stiffness or compliance");
    for (size_t i = 0; i < d.vertex_count; ++i) {
        for (unsigned c = 0; c < 3; ++c)
            if (!std::isfinite(d.positions_xyz[3 * i + c]) ||
                (d.velocities_xyz && !std::isfinite(d.velocities_xyz[3 * i + c])))
                return fail("Non-finite soft-body particle");
        if (d.inverse_masses && !(std::isfinite(d.inverse_masses[i]) && d.inverse_masses[i] >= 0))
            return fail("Invalid inverse mass");
        if (d.pin_weights && !(d.pin_weights[i] >= 0 && d.pin_weights[i] <= 1))
            return fail("Invalid soft-body pin weight");
    }
    Prepared mesh;
    mesh.elements.resize(d.tet_count);
    struct Boundary {
        Face face;
        uint32_t uses;
    };
    std::map<Face, Boundary> faces;
    std::vector<std::vector<uint32_t>> incident(d.vertex_count);
    auto point = [&](uint32_t i) -> V {
        auto p = d.positions_xyz + size_t(i) * 3;
        return {p[0], p[1], p[2]};
    };
    for (uint32_t t = 0; t < d.tet_count; ++t) {
        auto& e = mesh.elements[t];
        std::copy_n(d.tet_indices + size_t(t) * 4, 4, e.ids.begin());
        auto& i = e.ids;
        for (auto v : i)
            if (v >= d.vertex_count)
                return fail("Tet vertex out of range");
        V a = sub(point(i[1]), point(i[0])), b = sub(point(i[2]), point(i[0])), c = sub(point(i[3]), point(i[0]));
        double det = dot(a, cross(b, c));
        if (det < 0) {
            std::swap(i[2], i[3]);
            std::swap(b, c);
            det = -det;
        }
        const double scale = std::sqrt(std::max({dot(a, a), dot(b, b), dot(c, c)})), volume = det / 6;
        if (!(det > 8 * std::numeric_limits<float>::epsilon() * scale * scale * scale) || !positive_f32(volume))
            return fail("Degenerate or ill-conditioned rest tet");
        const V r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
        for (size_t j = 0; j < 3; ++j)
            e.inv[j] = {float(r0[j] / det), float(r1[j] / det), float(r2[j] / det), 0};
        e.inv[0].w = 1;
        e.inv[1].w = std::sqrt(3.f); // last committed J and Frobenius norm for rate damping
        const double ah = d.hydrostatic_compliance ? d.hydrostatic_compliance : 1 / (lambda * volume);
        const double ad = d.deviatoric_compliance ? d.deviatoric_compliance : mu ? 1 / (mu * volume) : 0;
        // Recompute the equilibrium shift from the actual compliances (overrides included).
        const double gamma = d.volume_scale + (ad ? ah / ad / std::cbrt(double(d.volume_scale)) : 0);
        if (!positive_f32(ah) || (ad && !positive_f32(ad)) || !positive_f32(gamma))
            return fail("Tet coefficients outside float range");
        e.material = {float(volume), float(lambda), float(mu), 0};
        e.params = {float(ah), float(ad), float(gamma), d.damping};
        for (auto v : i)
            incident[v].push_back(t);
        for (Face f :
             {Face{i[1], i[2], i[3]}, Face{i[0], i[3], i[2]}, Face{i[0], i[1], i[3]}, Face{i[0], i[2], i[1]}}) {
            auto key = f;
            std::sort(key.begin(), key.end());
            auto [it, added] = faces.try_emplace(key, Boundary{f, 1});
            if (!added) {
                const Face& a0 = it->second.face;
                auto j = std::find(f.begin(), f.end(), a0[0]) - f.begin();
                if (++it->second.uses != 2 || f[(j + 1) % 3] != a0[2])
                    return fail("Overlapping or nonmanifold tet faces");
            }
        }
    }
    if (std::any_of(incident.begin(), incident.end(), [](const auto& v) { return v.empty(); }))
        return fail("Unreferenced tet vertex");
    if (d.surface_triangles) {
        for (size_t n = 0; n < d.surface_triangle_count; ++n) {
            Face key;
            std::copy_n(d.surface_triangles + 3 * n, 3, key.begin());
            std::sort(key.begin(), key.end());
            auto it = faces.find(key);
            if (it == faces.end() || it->second.uses != 1)
                return fail("Invalid or duplicate specified surface triangle");
            mesh.surface.push_back(it->second.face);
            it->second.uses = 0;
        }
    }
    for (const auto& [key, b] : faces)
        if (b.uses == 1) {
            if (d.surface_triangles)
                return fail("Specified surface omits a boundary face");
            mesh.surface.push_back(b.face);
        }
    if (mesh.surface.empty() || mesh.surface.size() > 0x7fffffffu / 3)
        return fail("Invalid tet surface size");
    // Welsh-Powell: exact distinct neighbor degree, descending, tie by input ID.
    // Walk incidence twice rather than materializing the conflict graph.
    const uint32_t n = d.tet_count, none = UINT32_MAX;
    std::vector<uint32_t> order(n), degree(n), seen(n, none), colors(n, none), used(n, none);
    std::iota(order.begin(), order.end(), 0u);
    for (uint32_t t : order)
        for (auto v : mesh.elements[t].ids)
            for (auto j : incident[v])
                if (j != t && seen[j] != t) {
                    seen[j] = t;
                    ++degree[t];
                }
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return degree[a] > degree[b]; });
    uint32_t nc = 0;
    for (uint32_t t : order) {
        for (auto v : mesh.elements[t].ids)
            for (auto j : incident[v])
                if (colors[j] != none)
                    used[colors[j]] = t;
        uint32_t c = 0;
        while (used[c] == t)
            ++c;
        colors[t] = c;
        nc = std::max(nc, c + 1);
    }
    mesh.offsets.assign(nc + 1, 0);
    for (auto c : colors)
        ++mesh.offsets[c + 1];
    std::partial_sum(mesh.offsets.begin(), mesh.offsets.end(), mesh.offsets.begin());
    auto cursor = mesh.offsets;
    auto unsorted = std::move(mesh.elements);
    mesh.elements.resize(n);
    for (uint32_t t = 0; t < n; ++t)
        mesh.elements[cursor[colors[t]]++] = unsorted[t];
    out = std::move(mesh);
    return true;
}
} // namespace xpbd::core::tet
