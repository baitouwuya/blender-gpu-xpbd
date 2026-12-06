// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "pools.h"
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <span>

namespace xpbd::core::cloth3 {
using Edge = std::pair<uint32_t, uint32_t>;
using Face = std::array<uint32_t, 3>;
inline Edge edge(uint32_t a, uint32_t b) {
    return std::minmax(a, b);
}

template<class T>
inline void sort_unique(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

inline bool contains(const Face& face, uint32_t vertex) {
    return std::find(face.begin(), face.end(), vertex) != face.end();
}

inline uint32_t find_root(std::vector<uint32_t>& parents, uint32_t i) {
    while (parents[i] != i) {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    return i;
}

struct FanSplit {
    std::vector<size_t> corners; // only changed corners, sorted by face/corner
    std::vector<uint32_t> parents; // new sim ID = old count + index
    std::vector<uint32_t> sources; // unique parents
};

struct FaceSide {
    uint32_t face;
    unsigned corner;
};

// Constraint support is attached to material corners, which survive vertex
// splitting. Re-discovering support by particle pair can bind a virtual row
// to a different hinge after a tear, or miss the far side of a quad rung.
struct ConstraintSupport {
    std::array<size_t, 4> corners{SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
    std::vector<FaceSide> axis;
    std::vector<FaceSide> extensions;
    bool physical = false;
};

struct TearTopology {
    std::vector<Face> faces;
    std::vector<std::vector<uint32_t>> incident_faces;
    std::vector<uint8_t> cut_sides; // a cut follows its face sides through later splits
    std::vector<Face> corner_images;

    void initialize(uint32_t count) {
        cut_sides.resize(faces.size());
        corner_images.resize(faces.size(), {UINT32_MAX, UINT32_MAX, UINT32_MAX});
        incident_faces.resize(count);
        for (uint32_t f = 0; f < faces.size(); ++f) {
            for (auto v : faces[f]) incident_faces[v].push_back(f);
        }
    }

    template<class Visitor>
    uint32_t visit_edge(Edge e, Visitor&& visit) const {
        if (e.first == e.second) return 0;
        const auto& a = incident_faces[e.first];
        const auto& b = incident_faces[e.second];
        uint32_t count = 0;
        for (auto f : a.size() <= b.size() ? a : b) {
            const auto& t = faces[f];
            for (unsigned k = 0; k < 3; ++k) {
                if (edge(t[k], t[(k + 1) % 3]) == e) {
                    visit(f, k);
                    ++count;
                    break;
                }
            }
        }
        return count;
    }

    bool opposites(Edge e, Edge& dual) const {
        uint32_t vertices[2]{};
        uint32_t n = 0;
        if (visit_edge(e, [&](uint32_t f, unsigned k) {
                if (n < 2) vertices[n++] = faces[f][(k + 2) % 3];
            }) != 2) return false;
        dual = edge(vertices[0], vertices[1]);
        return true;
    }

    Edge support(Edge axis) const {
        if (visit_edge(axis, [](uint32_t, unsigned) {})) return axis;
        // A virtual quad diagonal uses the shared edge of its two support
        // faces. On ambiguous meshes retain the lowest physical edge, as in
        // the original sorted edge table.
        const auto& a = incident_faces[axis.first];
        const auto& b = incident_faces[axis.second];
        const auto v = a.size() <= b.size() ? axis.first : axis.second;
        Edge best{UINT32_MAX, UINT32_MAX};
        for (const auto f : incident_faces[v]) {
            const auto& t = faces[f];
            const auto k = static_cast<unsigned>(std::find(t.begin(), t.end(), v) - t.begin());
            const auto e = edge(t[(k + 1) % 3], t[(k + 2) % 3]);
            Edge dual;
            if (e < best && opposites(e, dual) && dual == axis) best = e;
        }
        return best.first == UINT32_MAX ? axis : best;
    }

    bool is_cut(FaceSide side) const {
        return (cut_sides[side.face] & (1u << side.corner)) != 0;
    }

    void cut(FaceSide side, std::vector<FaceSide>& added) {
        if (is_cut(side)) return;
        cut_sides[side.face] |= uint8_t(1u << side.corner);
        added.push_back(side);
    }

    size_t corner_of(uint32_t face, uint32_t vertex) const {
        const auto& t = faces[face];
        const auto it = std::find(t.begin(), t.end(), vertex);
        return it == t.end() ? SIZE_MAX : 3ull * face + (it - t.begin());
    }

    ConstraintSupport constraint_support(const std::array<uint32_t, 4>& v, unsigned arity) const {
        ConstraintSupport result;
        const auto row_axis = edge(v[0], v[1]);
        const auto physical_axis = support(row_axis);
        result.physical = physical_axis == row_axis;
        visit_edge(physical_axis, [&](uint32_t f, unsigned k) { result.axis.push_back({f, k}); });
        if (result.axis.empty()) return result;

        for (unsigned k = 0; k < arity; ++k) {
            for (auto side : result.axis) {
                result.corners[k] = corner_of(side.face, v[k]);
                if (result.corners[k] != SIZE_MAX) break;
            }
        }
        if (arity == 2 || !result.physical) return result;

        // A physical hinge's two opposite points must come from different
        // sides. A quad rung may use the other triangle across a quad diagonal.
        struct Opposite {
            size_t corner;
            FaceSide extension;
        };
        auto opposite = [&](FaceSide side, uint32_t vertex) -> Opposite {
            const auto direct = corner_of(side.face, vertex);
            if (direct != SIZE_MAX) return {direct, {UINT32_MAX, 0}};
            Opposite found{SIZE_MAX, {UINT32_MAX, 0}};
            for (unsigned i = 1; i < 3 && found.corner == SIZE_MAX; ++i) {
                const auto k = (side.corner + i) % 3;
                const auto& t = faces[side.face];
                Opposite candidate = found;
                const auto count = visit_edge(edge(t[k], t[(k + 1) % 3]), [&](uint32_t f, unsigned) {
                    if (f == side.face) return;
                    const auto corner = corner_of(f, vertex);
                    if (corner != SIZE_MAX) candidate = {corner, {side.face, k}};
                });
                if (count == 2) found = candidate;
            }
            return found;
        };
        for (unsigned extensions = 0; extensions <= 2; ++extensions) {
            for (auto a : result.axis) {
                const auto z = opposite(a, v[2]);
                if (z.corner == SIZE_MAX) continue;
                for (auto b : result.axis) {
                    if (a.face == b.face) continue;
                    const auto w = opposite(b, v[3]);
                    if (w.corner == SIZE_MAX ||
                        unsigned(z.extension.face != UINT32_MAX) + unsigned(w.extension.face != UINT32_MAX) != extensions) continue;
                    result.corners[2] = z.corner;
                    result.corners[3] = w.corner;
                    if (z.extension.face != UINT32_MAX) result.extensions.push_back(z.extension);
                    if (w.extension.face != UINT32_MAX) result.extensions.push_back(w.extension);
                    return result;
                }
            }
        }
        result.corners[2] = result.corners[3] = SIZE_MAX;
        return result;
    }

    uint32_t image(uint32_t f, unsigned k) const {
        const uint32_t image = corner_images[f][k];
        return image == UINT32_MAX ? faces[f][k] : image;
    }

    bool split(std::span<const uint32_t> touched, uint32_t count, FanSplit& plan) {
        // Only the corner fans at cut endpoints can change. A single cut in
        // a closed fan leaves a path around the tip. All faces of an uncut
        // edge, including non-manifold ones, remain joined at its endpoints.
        std::vector<uint32_t> roots;
        std::vector<size_t> corners;
        std::vector<std::pair<uint32_t, uint32_t>> links;
        std::vector<std::pair<size_t, size_t>> copies;
        for (auto v : touched) {
            const auto& incident = incident_faces[v];
            if (incident.size() < 2) continue;
            roots.resize(incident.size());
            std::iota(roots.begin(), roots.end(), 0u);
            corners.clear();
            links.clear();
            for (uint32_t i = 0; i < incident.size(); ++i) {
                const auto f = incident[i];
                const auto& t = faces[f];
                const auto k = static_cast<unsigned>(std::find(t.begin(), t.end(), v) - t.begin());
                const auto prev = (k + 2) % 3;
                corners.push_back(3ull * f + k);
                if (!(cut_sides[f] & (1u << k))) links.emplace_back(t[(k + 1) % 3], i);
                if (!(cut_sides[f] & (1u << prev))) links.emplace_back(t[prev], i);
            }
            std::sort(links.begin(), links.end());
            for (size_t i = 1; i < links.size(); ++i) {
                if (links[i - 1].first != links[i].first) continue;
                auto a = find_root(roots, links[i - 1].second);
                auto b = find_root(roots, links[i].second);
                if (corners[a] > corners[b]) std::swap(a, b);
                roots[b] = a;
            }
            const auto keep = *std::min_element(corners.begin(), corners.end());
            bool copied = false;
            for (uint32_t i = 0; i < corners.size(); ++i) {
                const auto first = corners[find_root(roots, i)];
                if (first != keep) {
                    copies.emplace_back(corners[i], first);
                    copied = true;
                }
            }
            if (copied) plan.sources.push_back(v);
        }
        // The lowest corner retains the vertex; other components receive IDs
        // in global first-corner order, independent of adjacency iteration.
        std::sort(copies.begin(), copies.end());
        plan.corners.reserve(copies.size());
        for (const auto& [corner, first] : copies) {
            auto& destination = corner_images[corner / 3][corner % 3];
            if (corner == first) {
                if (plan.parents.size() == UINT32_MAX - count) return false;
                destination = count + static_cast<uint32_t>(plan.parents.size());
                plan.parents.push_back(faces[corner / 3][corner % 3]);
            } else {
                destination = corner_images[first / 3][first % 3];
            }
            plan.corners.push_back(corner);
        }
        return true;
    }

    void apply(const FanSplit& plan) {
        const size_t count = incident_faces.size();
        incident_faces.resize(count + plan.parents.size());
        for (auto corner : plan.corners) {
            const auto f = static_cast<uint32_t>(corner / 3);
            const auto k = corner % 3;
            const auto v = image(f, static_cast<unsigned>(k));
            faces[f][k] = v;
            corner_images[f][k] = UINT32_MAX;
            incident_faces[v].push_back(f);
        }
        for (auto v : plan.sources) {
            std::erase_if(incident_faces[v], [&](uint32_t f) { return !contains(faces[f], v); });
        }
    }

    template<class Visitor>
    void visit_neighbors(uint32_t v, Visitor&& visit) const {
        for (auto f : incident_faces[v]) {
            for (auto u : faces[f]) {
                if (u != v) visit(u);
            }
        }
    }

};

// Recompute the material-path bound on the split mesh. A tether to the old
// nearest pin can jump straight across a crack even if both ends still belong
// to one connected component. An unpinned fragment has no reachable anchor.
inline void rebuild_tethers(const TearTopology& mesh, const std::vector<Float4>& rest,
                            const std::vector<float>& pins, std::vector<int>& anchors,
                            std::vector<float>& distances) {
    anchors.assign(rest.size(), -1);
    distances.assign(rest.size(), 1e30f);
    using Item = std::pair<float, uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    for (uint32_t i = 0; i < rest.size(); ++i) {
        if (pins[i] < 0.5f) continue;
        anchors[i] = static_cast<int>(i);
        distances[i] = 0.0f;
        queue.emplace(0.0f, i);
    }
    while (!queue.empty()) {
        const auto [distance, v] = queue.top();
        queue.pop();
        if (distance != distances[v]) continue;
        mesh.visit_neighbors(v, [&](uint32_t u) {
            const float dx = rest[v].x - rest[u].x;
            const float dy = rest[v].y - rest[u].y;
            const float dz = rest[v].z - rest[u].z;
            const float next = distance + std::sqrt(dx * dx + dy * dy + dz * dz);
            if (next >= distances[u]) return;
            distances[u] = next;
            anchors[u] = anchors[v];
            queue.emplace(next, u);
        });
    }
}

using V = std::array<double, 3>;
inline V cross(V a, V b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double dot(V a, V b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Float4 mul(Float4 a, Float4 b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
            a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline bool unit(Float4& q) {
    double n = std::hypot(std::hypot(double(q.x), double(q.y)), std::hypot(double(q.z), double(q.w)));
    if (!(n > 1e-10 && std::isfinite(n))) {
        return false;
    }
    q = {float(q.x / n), float(q.y / n), float(q.z / n), float(q.w / n)};
    return true;
}
inline Float4 transport(V a, V b) {
    V axis = cross(a, b);
    double w = 1 + std::clamp(dot(a, b), -1., 1.);
    if (w < 1e-12) {
        axis = cross(a, std::abs(a[0]) < 0.8 ? V{1, 0, 0} : V{0, 1, 0});
        w = 0;
    }
    Float4 q{float(axis[0]), float(axis[1]), float(axis[2]), float(w)};
    unit(q);
    return q;
}
struct RootFrame {
    uint32_t point, segment;
    float free_inverse_inertia;
    bool pinned;
};
struct RodData {
    std::vector<Float4> q, omega, rest;
    std::vector<Uint4> meta;
    std::vector<RootFrame> roots;
};
inline bool prepare_rods(const std::vector<Edge>& segments, const std::vector<Float4>& x,
                         const std::vector<float>& pins, uint32_t base, uint32_t offset,
                         const XpbdHairCosseratConfig& cfg, RodData& d, std::string& err) {
    auto fail = [&](const char* msg) {
        err = msg;
        return false;
    };
    const size_t n = segments.size();
    d.q.resize(n);
    d.omega.resize(n);
    d.rest.resize(n);
    d.meta.resize(n);
    std::vector<uint32_t> in(x.size(), UINT32_MAX), out(x.size(), UINT32_MAX);
    for (uint32_t i = 0; i < n; ++i) {
        auto [a, b] = segments[i];
        if (a == b || out[a] != UINT32_MAX || in[b] != UINT32_MAX) {
            return fail("Cosserat requires directed disjoint open strands");
        }
        out[a] = in[b] = i;
    }
    size_t visited = 0;
    for (uint32_t start = 0; start < n; ++start) {
        if (in[segments[start].first] == UINT32_MAX) {
            V prev{0, 0, 1};
            Float4 bishop{0, 0, 0, 1};
            uint32_t color = 0;
            for (uint32_t i = start; i != UINT32_MAX;) {
                auto [a, b] = segments[i];
                V t{double(x[b].x) - x[a].x, double(x[b].y) - x[a].y, double(x[b].z) - x[a].z};
                double len = std::sqrt(dot(t, t));
                if (!(std::isfinite(len) && len > 1e-7)) {
                    return fail("Invalid Cosserat rest segment");
                }
                for (auto& k : t) {
                    k /= len;
                }
                bishop = mul(transport(prev, t), bishop);
                unit(bishop);
                prev = t;
                Float4 q = bishop;
                if (cfg.initial_orientations_xyzw) {
                    const float* p = cfg.initial_orientations_xyzw + 4ull * i;
                    q = {p[0], p[1], p[2], p[3]};
                    if (!unit(q)) {
                        return fail("Invalid initial rod quaternion");
                    }
                }
                uint32_t j = out[b];
                d.q[i] = q;
                d.rest[i].w = float(len);
                double wi = (double(x[a].w) + x[b].w) * 6 / (cfg.frame_inertia_scale * len * len);
                if (!std::isfinite(float(wi)) || wi < 0) {
                    return fail("Invalid segment inverse inertia");
                }
                if (i == start) {
                    bool pinned = pins[a] >= 0.999f || x[a].w == 0;
                    d.roots.push_back({a, i, float(wi), pinned});
                    if (pinned) {
                        wi = 0;
                    }
                }
                d.omega[i].w = float(wi);
                d.meta[i] = {base + a, base + b, j == UINT32_MAX ? j : offset + j, color};
                i = j;
                color ^= 1;
                ++visited;
            }
        }
    }
    if (visited != n) {
        return fail("Cosserat strands must not contain cycles");
    }
    for (uint32_t i = 0; i < n; ++i) {
        auto j = out[segments[i].second];
        if (j == UINT32_MAX) {
            continue;
        }
        auto a = d.q[i];
        auto r = mul({-a.x, -a.y, -a.z, a.w}, d.q[j]);
        float k = (r.w < 0 ? -4.f : 4.f) / (d.rest[i].w + d.rest[j].w);
        auto& v = d.rest[i];
        v.x = r.x * k;
        v.y = r.y * k;
        v.z = r.z * k + cfg.rest_twist_rate;
        if (cfg.rest_darboux_xyz) {
            const float* p = cfg.rest_darboux_xyz + 3ull * i;
            v.x = p[0];
            v.y = p[1];
            v.z = p[2];
        }
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            return fail("Invalid rest Darboux vector");
        }
    }
    return true;
}
} // namespace xpbd::core::cloth3
