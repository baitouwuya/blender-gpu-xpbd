// SPDX-License-Identifier: GPL-2.0-or-later
// Host Cloth Topology Preprocessor:
//   - Per-Garment Spatial UV-Seam Welding
//   - Degree-Ordered Graph Coloring (2-Vertex Distance & 4-Vertex Dihedral Hinges)
//   - True Out-of-Plane Dihedral Angle Bending Hinge Extraction
//   - 2-Hop CSR Self-Collision Exclusion & Multi-Source Geodesic Dijkstra LRA

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct ColoredEdgeSet {
    std::vector<int> pairs;          // 2 * C: (u, v)
    std::vector<float> rest_lengths; // C (released from CPU after GPU upload)
    std::vector<int> color_offsets;  // num_colors + 1
    int total_constraints = 0;
    int overflow_offset = 0;
    int overflow_count = 0;

    int total_count() const { return total_constraints; }
    int num_gs_colors() const {
        return color_offsets.empty() ? 0 : static_cast<int>(color_offsets.size()) - 1;
    }
};

struct ColoredHingeSet {
    std::vector<int> quads;          // 4 * C: (i0, i1, i2, i3)
    std::vector<float> rest_info;    // 2 * C: (theta0, h_hinge) (released from CPU after GPU upload)
    std::vector<int> color_offsets;  // num_colors + 1
    int total_constraints = 0;
    int overflow_offset = 0;
    int overflow_count = 0;

    int total_count() const { return total_constraints; }
    int num_gs_colors() const {
        return color_offsets.empty() ? 0 : static_cast<int>(color_offsets.size()) - 1;
    }
};

inline void build_colored_edges(
    int num_verts,
    const std::vector<std::pair<int, int>>& raw_edges,
    const std::vector<float>& raw_lengths,
    ColoredEdgeSet& out
) {
    constexpr int MAX_GS_COLORS = 28;
    int C = static_cast<int>(raw_edges.size());
    out = ColoredEdgeSet{};
    out.total_constraints = C;
    if (C == 0) return;

    // Welsh-Powell degree ordering minimizes GS color batches and Jacobi overflow
    std::vector<int> deg(num_verts, 0);
    for (const auto& [u, v] : raw_edges) {
        deg[u] += 1;
        deg[v] += 1;
    }
    std::vector<int> order(C);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        int da = deg[raw_edges[a].first] + deg[raw_edges[a].second];
        int db = deg[raw_edges[b].first] + deg[raw_edges[b].second];
        return da > db;
    });

    std::vector<uint32_t> vert_color_mask(num_verts, 0u);
    std::vector<std::vector<int>> buckets(MAX_GS_COLORS + 1);
    int max_color_used = -1;

    for (int cid : order) {
        int u = raw_edges[cid].first;
        int v = raw_edges[cid].second;
        uint32_t combined = vert_color_mask[u] | vert_color_mask[v];
        int color = std::countr_one(combined);
        if (color < MAX_GS_COLORS) {
            uint32_t bit = (1u << color);
            vert_color_mask[u] |= bit;
            vert_color_mask[v] |= bit;
            buckets[color].push_back(cid);
            if (color > max_color_used) max_color_used = color;
        } else {
            buckets[MAX_GS_COLORS].push_back(cid);
        }
    }

    out.pairs.reserve(static_cast<size_t>(C) * 2);
    out.rest_lengths.reserve(static_cast<size_t>(C));
    out.color_offsets.push_back(0);

    for (int c = 0; c <= max_color_used; ++c) {
        if (buckets[c].empty()) continue;
        for (int cid : buckets[c]) {
            out.pairs.push_back(raw_edges[cid].first);
            out.pairs.push_back(raw_edges[cid].second);
            out.rest_lengths.push_back(raw_lengths[cid]);
        }
        out.color_offsets.push_back(static_cast<int>(out.rest_lengths.size()));
    }

    out.overflow_offset = static_cast<int>(out.rest_lengths.size());
    out.overflow_count = static_cast<int>(buckets[MAX_GS_COLORS].size());
    for (int cid : buckets[MAX_GS_COLORS]) {
        out.pairs.push_back(raw_edges[cid].first);
        out.pairs.push_back(raw_edges[cid].second);
        out.rest_lengths.push_back(raw_lengths[cid]);
    }
}

struct RawDihedralHinge {
    int i0, i1, i2, i3;
    float theta0;
    float h_hinge;
};

inline void build_colored_hinges(
    int num_verts,
    const std::vector<RawDihedralHinge>& raw_hinges,
    ColoredHingeSet& out
) {
    constexpr int MAX_GS_COLORS = 28;
    int C = static_cast<int>(raw_hinges.size());
    out = ColoredHingeSet{};
    out.total_constraints = C;
    if (C == 0) return;

    std::vector<int> deg(num_verts, 0);
    for (const auto& h : raw_hinges) {
        deg[h.i0] += 1;
        deg[h.i1] += 1;
        deg[h.i2] += 1;
        deg[h.i3] += 1;
    }
    std::vector<int> order(C);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const auto& ha = raw_hinges[a];
        const auto& hb = raw_hinges[b];
        int da = deg[ha.i0] + deg[ha.i1] + deg[ha.i2] + deg[ha.i3];
        int db = deg[hb.i0] + deg[hb.i1] + deg[hb.i2] + deg[hb.i3];
        return da > db;
    });

    std::vector<uint32_t> vert_color_mask(num_verts, 0u);
    std::vector<std::vector<int>> buckets(MAX_GS_COLORS + 1);
    int max_color_used = -1;

    for (int cid : order) {
        const auto& h = raw_hinges[cid];
        uint32_t combined = vert_color_mask[h.i0] | vert_color_mask[h.i1] |
                            vert_color_mask[h.i2] | vert_color_mask[h.i3];
        int color = std::countr_one(combined);
        if (color < MAX_GS_COLORS) {
            uint32_t bit = (1u << color);
            vert_color_mask[h.i0] |= bit;
            vert_color_mask[h.i1] |= bit;
            vert_color_mask[h.i2] |= bit;
            vert_color_mask[h.i3] |= bit;
            buckets[color].push_back(cid);
            if (color > max_color_used) max_color_used = color;
        } else {
            buckets[MAX_GS_COLORS].push_back(cid);
        }
    }

    out.quads.reserve(static_cast<size_t>(C) * 4);
    out.rest_info.reserve(static_cast<size_t>(C) * 2);
    out.color_offsets.push_back(0);

    auto append_hinge = [&](int cid) {
        const auto& h = raw_hinges[cid];
        out.quads.push_back(h.i0);
        out.quads.push_back(h.i1);
        out.quads.push_back(h.i2);
        out.quads.push_back(h.i3);
        out.rest_info.push_back(h.theta0);
        out.rest_info.push_back(h.h_hinge);
    };

    for (int c = 0; c <= max_color_used; ++c) {
        if (buckets[c].empty()) continue;
        for (int cid : buckets[c]) {
            append_hinge(cid);
        }
        out.color_offsets.push_back(static_cast<int>(out.quads.size() / 4));
    }

    out.overflow_offset = static_cast<int>(out.quads.size() / 4);
    out.overflow_count = static_cast<int>(buckets[MAX_GS_COLORS].size());
    for (int cid : buckets[MAX_GS_COLORS]) {
        append_hinge(cid);
    }
}

struct PreparedClothTopology {
    int num_sim_verts = 0;
    int num_sim_tris = 0;
    int num_garments = 1;
    int num_components = 1;
    float cloth_avg_edge = 0.015f;
    float cloth_max_tri_radius = 0.015f;

    std::vector<int> render_to_sim;
    std::vector<int> sim_to_render_rep;
    std::vector<int> sim_garment_id;
    std::vector<int> comp_id;
    std::vector<float> garment_avg_edge;

    std::vector<float> sim_pos;
    std::vector<float> sim_pin;
    std::vector<float> inv_mass;
    std::vector<int> sim_tris;

    ColoredEdgeSet stretch_set;
    ColoredHingeSet bend_set;
    ColoredEdgeSet sew_set;

    std::vector<int> sc_nbr_offsets;
    std::vector<int> sc_nbr_ids;
    std::vector<int> tether_anchor;
    std::vector<float> tether_dist;
};

inline bool prepare_cloth_topology(
    int num_render_verts,
    const float* rest_positions,
    int num_tris,
    const int* tri_indices,
    int num_sew_edges,
    const int* sew_edge_indices,
    const float* pin_weights,
    int num_garments_in,
    const int* render_garment_ids,
    const float* garment_densities,
    const float* garment_weld_tols,
    PreparedClothTopology& out,
    std::string& out_err
) {
    out = PreparedClothTopology{};
    if (num_render_verts <= 0 || !rest_positions || num_tris <= 0 || !tri_indices) {
        out_err = "Invalid garment mesh topology (verts or triangles empty)";
        return false;
    }
    const size_t total_tri_idx = static_cast<size_t>(num_tris) * 3;
    for (size_t k = 0; k < total_tri_idx; ++k) {
        int v = tri_indices[k];
        if (v < 0 || v >= num_render_verts) {
            out_err = "Garment triangle vertex index out of bounds [0, num_render_verts)";
            return false;
        }
    }
    if (num_sew_edges > 0 && sew_edge_indices) {
        const size_t total_sew_idx = static_cast<size_t>(num_sew_edges) * 2;
        for (size_t k = 0; k < total_sew_idx; ++k) {
            int v = sew_edge_indices[k];
            if (v < 0 || v >= num_render_verts) {
                out_err = "Sewing edge vertex index out of bounds [0, num_render_verts)";
                return false;
            }
        }
    }

    int num_garments = std::max(1, num_garments_in);
    out.num_garments = num_garments;
    out.render_to_sim.assign(num_render_verts, -1);

    // 1. Per-garment spatial UV-seam welding (never merges vertices across distinct garments)
    struct WeldCellKey {
        int gid, x, y, z;
        bool operator==(const WeldCellKey& o) const {
            return gid == o.gid && x == o.x && y == o.y && z == o.z;
        }
    };
    struct WeldCellHash {
        size_t operator()(const WeldCellKey& k) const {
            return (static_cast<size_t>(k.gid) * 2654435761u) ^
                   (static_cast<size_t>(k.x) * 73856093u) ^
                   (static_cast<size_t>(k.y) * 19349663u) ^
                   (static_cast<size_t>(k.z) * 83492791u);
        }
    };
    std::unordered_map<WeldCellKey, std::vector<int>, WeldCellHash> grid;
    grid.reserve(static_cast<size_t>(num_render_verts));

    out.sim_to_render_rep.reserve(num_render_verts);
    out.sim_garment_id.reserve(num_render_verts);
    out.sim_pos.reserve(static_cast<size_t>(num_render_verts) * 3);
    out.sim_pin.reserve(num_render_verts);

    for (int r = 0; r < num_render_verts; ++r) {
        int gid = render_garment_ids ? std::clamp(render_garment_ids[r], 0, num_garments - 1) : 0;
        float tol = garment_weld_tols ? garment_weld_tols[gid] : 0.0f;
        float px = rest_positions[r * 3 + 0];
        float py = rest_positions[r * 3 + 1];
        float pz = rest_positions[r * 3 + 2];
        float pw = pin_weights ? std::clamp(pin_weights[r], 0.0f, 1.0f) : 0.0f;

        int matched = -1;
        if (tol > 1e-7f) {
            float inv_cell = 1.0f / (tol * 2.0f);
            float tol_sq = tol * tol;
            int cx = static_cast<int>(std::floor(px * inv_cell));
            int cy = static_cast<int>(std::floor(py * inv_cell));
            int cz = static_cast<int>(std::floor(pz * inv_cell));

            for (int dz = -1; dz <= 1 && matched < 0; ++dz) {
                for (int dy = -1; dy <= 1 && matched < 0; ++dy) {
                    for (int dx = -1; dx <= 1 && matched < 0; ++dx) {
                        auto it = grid.find(WeldCellKey{gid, cx + dx, cy + dy, cz + dz});
                        if (it == grid.end()) continue;
                        for (int cand : it->second) {
                            float dxv = px - out.sim_pos[cand * 3 + 0];
                            float dyv = py - out.sim_pos[cand * 3 + 1];
                            float dzv = pz - out.sim_pos[cand * 3 + 2];
                            if (dxv * dxv + dyv * dyv + dzv * dzv <= tol_sq) {
                                matched = cand;
                                break;
                            }
                        }
                    }
                }
            }

            if (matched < 0) {
                int sid = static_cast<int>(out.sim_to_render_rep.size());
                out.render_to_sim[r] = sid;
                out.sim_to_render_rep.push_back(r);
                out.sim_garment_id.push_back(gid);
                out.sim_pos.push_back(px);
                out.sim_pos.push_back(py);
                out.sim_pos.push_back(pz);
                out.sim_pin.push_back(pw);
                grid[WeldCellKey{gid, cx, cy, cz}].push_back(sid);
                continue;
            }
        }

        if (matched >= 0) {
            out.render_to_sim[r] = matched;
            if (pw > out.sim_pin[matched]) out.sim_pin[matched] = pw;
        } else {
            int sid = static_cast<int>(out.sim_to_render_rep.size());
            out.render_to_sim[r] = sid;
            out.sim_to_render_rep.push_back(r);
            out.sim_garment_id.push_back(gid);
            out.sim_pos.push_back(px);
            out.sim_pos.push_back(py);
            out.sim_pos.push_back(pz);
            out.sim_pin.push_back(pw);
        }
    }

    int V = static_cast<int>(out.sim_to_render_rep.size());
    out.num_sim_verts = V;

    // 2. Welded triangles, per-garment area-weighted masses, stretch edges & dihedral hinges
    out.sim_tris.reserve(static_cast<size_t>(num_tris) * 3);
    std::vector<float> mass(V, 0.0f);
    for (int i = 0; i < V; ++i) {
        int gid = out.sim_garment_id[i];
        float d = garment_densities ? std::max(0.01f, garment_densities[gid]) : 0.18f;
        mass[i] = 1e-5f * d;
    }

    auto pack_edge = [](int a, int b) -> uint64_t {
        uint32_t lo = static_cast<uint32_t>(std::min(a, b));
        uint32_t hi = static_cast<uint32_t>(std::max(a, b));
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };

    struct EdgeOpp {
        int opp0 = -1;
        int opp1 = -1;
    };
    std::unordered_map<uint64_t, EdgeOpp> edge_map;
    edge_map.reserve(static_cast<size_t>(num_tris) * 2);

    auto dist3 = [&](int a, int b) -> float {
        float dx = out.sim_pos[a * 3 + 0] - out.sim_pos[b * 3 + 0];
        float dy = out.sim_pos[a * 3 + 1] - out.sim_pos[b * 3 + 1];
        float dz = out.sim_pos[a * 3 + 2] - out.sim_pos[b * 3 + 2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    std::vector<float> tri_radii;
    tri_radii.reserve(static_cast<size_t>(num_tris));

    for (int t = 0; t < num_tris; ++t) {
        int a = out.render_to_sim[tri_indices[t * 3 + 0]];
        int b = out.render_to_sim[tri_indices[t * 3 + 1]];
        int c = out.render_to_sim[tri_indices[t * 3 + 2]];
        if (a == b || b == c || c == a) continue;

        out.sim_tris.push_back(a);
        out.sim_tris.push_back(b);
        out.sim_tris.push_back(c);

        float mx = (out.sim_pos[a * 3 + 0] + out.sim_pos[b * 3 + 0] + out.sim_pos[c * 3 + 0]) * (1.0f / 3.0f);
        float my = (out.sim_pos[a * 3 + 1] + out.sim_pos[b * 3 + 1] + out.sim_pos[c * 3 + 1]) * (1.0f / 3.0f);
        float mz = (out.sim_pos[a * 3 + 2] + out.sim_pos[b * 3 + 2] + out.sim_pos[c * 3 + 2]) * (1.0f / 3.0f);
        int tv[3] = {a, b, c};
        float tri_r = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float rx = out.sim_pos[tv[k] * 3 + 0] - mx;
            float ry = out.sim_pos[tv[k] * 3 + 1] - my;
            float rz = out.sim_pos[tv[k] * 3 + 2] - mz;
            tri_r = std::max(tri_r, std::sqrt(rx * rx + ry * ry + rz * rz));
        }
        tri_radii.push_back(tri_r);

        float abx = out.sim_pos[b * 3 + 0] - out.sim_pos[a * 3 + 0];
        float aby = out.sim_pos[b * 3 + 1] - out.sim_pos[a * 3 + 1];
        float abz = out.sim_pos[b * 3 + 2] - out.sim_pos[a * 3 + 2];
        float acx = out.sim_pos[c * 3 + 0] - out.sim_pos[a * 3 + 0];
        float acy = out.sim_pos[c * 3 + 1] - out.sim_pos[a * 3 + 1];
        float acz = out.sim_pos[c * 3 + 2] - out.sim_pos[a * 3 + 2];
        float cx = aby * acz - abz * acy;
        float cy = abz * acx - abx * acz;
        float cz = abx * acy - aby * acx;
        float area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
        int gid = out.sim_garment_id[a];
        float density = garment_densities ? std::max(0.01f, garment_densities[gid]) : 0.18f;
        float m_third = (area * density) / 3.0f;
        mass[a] += m_third;
        mass[b] += m_third;
        mass[c] += m_third;

        for (int e = 0; e < 3; ++e) {
            int u = tv[e];
            int v = tv[(e + 1) % 3];
            int opp = tv[(e + 2) % 3];
            auto& eo = edge_map[pack_edge(u, v)];
            if (eo.opp0 < 0) eo.opp0 = opp;
            else if (eo.opp1 < 0 && eo.opp0 != opp) eo.opp1 = opp;
        }
    }
    out.num_sim_tris = static_cast<int>(out.sim_tris.size() / 3);

    // Use p99 triangle radius so a single outlier polygon does not bloat global spatial hash cells
    if (!tri_radii.empty()) {
        size_t p99_idx = std::min(tri_radii.size() - 1, (tri_radii.size() * 99) / 100);
        std::nth_element(tri_radii.begin(), tri_radii.begin() + p99_idx, tri_radii.end());
        out.cloth_max_tri_radius = std::max(1e-5f, tri_radii[p99_idx]);
    }

    out.inv_mass.resize(V, 0.0f);
    for (int i = 0; i < V; ++i) {
        out.inv_mass[i] = 1.0f / std::max(mass[i], 1e-7f);
    }

    // Sort edge keys deterministically so constraint ordering is independent of unordered_map hash layout
    std::vector<uint64_t> sorted_edge_keys;
    sorted_edge_keys.reserve(edge_map.size());
    for (const auto& kv : edge_map) {
        sorted_edge_keys.push_back(kv.first);
    }
    std::sort(sorted_edge_keys.begin(), sorted_edge_keys.end());

    std::vector<std::pair<int, int>> stretch_edges;
    std::vector<float> stretch_lengths;
    stretch_edges.reserve(sorted_edge_keys.size());
    stretch_lengths.reserve(sorted_edge_keys.size());

    std::vector<RawDihedralHinge> dihedral_hinges;
    dihedral_hinges.reserve(sorted_edge_keys.size());
    std::unordered_map<uint64_t, bool> shear_seen;

    std::vector<std::vector<std::pair<int, float>>> adj(V);
    double stretch_len_sum = 0.0;
    std::vector<double> g_edge_sum(num_garments, 0.0);
    std::vector<int> g_edge_cnt(num_garments, 0);

    for (uint64_t key : sorted_edge_keys) {
        int u = static_cast<int>(key >> 32);
        int v = static_cast<int>(key & 0xFFFFFFFFull);
        float len = dist3(u, v);
        stretch_edges.emplace_back(u, v);
        stretch_lengths.push_back(len);
        stretch_len_sum += static_cast<double>(len);
        int gid = out.sim_garment_id[u];
        g_edge_sum[gid] += static_cast<double>(len);
        g_edge_cnt[gid] += 1;

        adj[u].emplace_back(v, len);
        adj[v].emplace_back(u, len);

        const auto& eo = edge_map.find(key)->second;
        if (eo.opp0 >= 0 && eo.opp1 >= 0 && len > 1e-6f) {
            int i0 = u, i1 = v, i2 = eo.opp0, i3 = eo.opp1;
            float cross_len = dist3(i2, i3);

            float ex = out.sim_pos[i1 * 3 + 0] - out.sim_pos[i0 * 3 + 0];
            float ey = out.sim_pos[i1 * 3 + 1] - out.sim_pos[i0 * 3 + 1];
            float ez = out.sim_pos[i1 * 3 + 2] - out.sim_pos[i0 * 3 + 2];

            float d2x = out.sim_pos[i2 * 3 + 0] - out.sim_pos[i0 * 3 + 0];
            float d2y = out.sim_pos[i2 * 3 + 1] - out.sim_pos[i0 * 3 + 1];
            float d2z = out.sim_pos[i2 * 3 + 2] - out.sim_pos[i0 * 3 + 2];

            float d3x = out.sim_pos[i3 * 3 + 0] - out.sim_pos[i0 * 3 + 0];
            float d3y = out.sim_pos[i3 * 3 + 1] - out.sim_pos[i0 * 3 + 1];
            float d3z = out.sim_pos[i3 * 3 + 2] - out.sim_pos[i0 * 3 + 2];

            // n1 = e x (p2 - p0), n2 = (p3 - p0) x e -> identical normal direction on flat unfolded quads
            float n1x = ey * d2z - ez * d2y;
            float n1y = ez * d2x - ex * d2z;
            float n1z = ex * d2y - ey * d2x;
            float a1 = std::sqrt(n1x * n1x + n1y * n1y + n1z * n1z);

            float n2x = d3y * ez - d3z * ey;
            float n2y = d3z * ex - d3x * ez;
            float n2z = d3x * ey - d3y * ex;
            float a2 = std::sqrt(n2x * n2x + n2y * n2y + n2z * n2z);

            if (a1 > 1e-10f && a2 > 1e-10f) {
                float h_hinge = 0.5f * ((a1 + a2) / len);
                if (h_hinge > 1e-6f) {
                    n1x /= a1; n1y /= a1; n1z /= a1;
                    n2x /= a2; n2y /= a2; n2z /= a2;
                    float inv_e = 1.0f / len;
                    float ehx = ex * inv_e, ehy = ey * inv_e, ehz = ez * inv_e;

                    float cx = n1y * n2z - n1z * n2y;
                    float cy = n1z * n2x - n1x * n2z;
                    float cz = n1x * n2y - n1y * n2x;
                    float sin_t = cx * ehx + cy * ehy + cz * ehz;
                    float cos_t = std::clamp(n1x * n2x + n1y * n2y + n1z * n2z, -1.0f, 1.0f);
                    float theta0 = std::atan2(sin_t, cos_t);
                    dihedral_hinges.push_back(RawDihedralHinge{i0, i1, i2, i3, theta0, h_hinge});

                    // Detect split-quad internal diagonal: add symmetric opposite quad diagonal to stretch_set
                    // so quad shear is symmetric AND controlled by stretch_compliance (not bend_compliance!)
                    if (cross_len > 1e-6f && cross_len <= 1.22f * len && cos_t > 0.85f) {
                        uint64_t skey = pack_edge(i2, i3);
                        if (edge_map.find(skey) == edge_map.end() && !shear_seen[skey]) {
                            shear_seen[skey] = true;
                            stretch_edges.emplace_back(std::min(i2, i3), std::max(i2, i3));
                            stretch_lengths.push_back(cross_len);
                        }
                    }
                }
            }
        }
    }

    out.cloth_avg_edge = stretch_lengths.empty()
        ? 0.015f
        : static_cast<float>(stretch_len_sum / static_cast<double>(stretch_lengths.size()));
    out.garment_avg_edge.resize(num_garments, out.cloth_avg_edge);
    for (int g = 0; g < num_garments; ++g) {
        if (g_edge_cnt[g] > 0) {
            out.garment_avg_edge[g] = static_cast<float>(g_edge_sum[g] / static_cast<double>(g_edge_cnt[g]));
        }
    }

    // 3. Loose pattern sewing edges
    std::vector<std::pair<int, int>> sew_edges;
    std::vector<float> sew_lengths;
    if (num_sew_edges > 0 && sew_edge_indices) {
        std::unordered_map<uint64_t, bool> sew_seen;
        for (int e = 0; e < num_sew_edges; ++e) {
            int u = out.render_to_sim[sew_edge_indices[e * 2 + 0]];
            int v = out.render_to_sim[sew_edge_indices[e * 2 + 1]];
            if (u == v) continue;
            uint64_t sk = pack_edge(u, v);
            if (!sew_seen[sk] && edge_map.find(sk) == edge_map.end()) {
                sew_seen[sk] = true;
                sew_edges.emplace_back(std::min(u, v), std::max(u, v));
                sew_lengths.push_back(dist3(u, v));
            }
        }
    }

    build_colored_edges(V, stretch_edges, stretch_lengths, out.stretch_set);
    build_colored_hinges(V, dihedral_hinges, out.bend_set);
    build_colored_edges(V, sew_edges, sew_lengths, out.sew_set);

    // 4. Sorted 2-hop topological neighborhood CSR & connected components (using true mesh edges only)
    std::vector<std::vector<int>> ring1(V);
    for (uint64_t key : sorted_edge_keys) {
        int u = static_cast<int>(key >> 32);
        int v = static_cast<int>(key & 0xFFFFFFFFull);
        ring1[u].push_back(v);
        ring1[v].push_back(u);
    }
    for (const auto& [u, v] : sew_edges) {
        ring1[u].push_back(v);
        ring1[v].push_back(u);
    }

    out.comp_id.assign(V, -1);
    int num_comps = 0;
    {
        std::vector<int> bfs_q;
        bfs_q.reserve(V);
        for (int start = 0; start < V; ++start) {
            if (out.comp_id[start] >= 0) continue;
            out.comp_id[start] = num_comps;
            bfs_q.clear();
            bfs_q.push_back(start);
            size_t head = 0;
            while (head < bfs_q.size()) {
                int u = bfs_q[head++];
                for (int nb : ring1[u]) {
                    if (out.comp_id[nb] < 0) {
                        out.comp_id[nb] = num_comps;
                        bfs_q.push_back(nb);
                    }
                }
            }
            num_comps += 1;
        }
    }
    out.num_components = std::max(1, num_comps);

    out.sc_nbr_offsets.assign(V + 1, 0);
    out.sc_nbr_ids.reserve(static_cast<size_t>(V) * 24);
    std::vector<int> tmp_nbrs;
    for (int i = 0; i < V; ++i) {
        tmp_nbrs.clear();
        for (int n1 : ring1[i]) {
            if (n1 != i) tmp_nbrs.push_back(n1);
            for (int n2 : ring1[n1]) {
                if (n2 != i) tmp_nbrs.push_back(n2);
            }
        }
        std::sort(tmp_nbrs.begin(), tmp_nbrs.end());
        tmp_nbrs.erase(std::unique(tmp_nbrs.begin(), tmp_nbrs.end()), tmp_nbrs.end());
        out.sc_nbr_offsets[i] = static_cast<int>(out.sc_nbr_ids.size());
        out.sc_nbr_ids.insert(out.sc_nbr_ids.end(), tmp_nbrs.begin(), tmp_nbrs.end());
    }
    out.sc_nbr_offsets[V] = static_cast<int>(out.sc_nbr_ids.size());
    if (out.sc_nbr_ids.empty()) {
        out.sc_nbr_ids.push_back(-1);
    }

    // 5. Multi-source geodesic Dijkstra for LRA tethers (isolated per garment)
    out.tether_anchor.assign(V, -1);
    out.tether_dist.assign(V, 1e30f);
    using QItem = std::pair<float, int>;
    std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

    for (int i = 0; i < V; ++i) {
        if (out.sim_pin[i] >= 0.5f) {
            out.tether_anchor[i] = i;
            out.tether_dist[i] = 0.0f;
            pq.emplace(0.0f, i);
        }
    }
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > out.tether_dist[u] + 1e-6f) continue;
        for (auto [nb, wlen] : adj[u]) {
            if (out.sim_garment_id[nb] != out.sim_garment_id[u]) continue;
            float nd = d + wlen;
            if (nd < out.tether_dist[nb]) {
                out.tether_dist[nb] = nd;
                out.tether_anchor[nb] = out.tether_anchor[u];
                pq.emplace(nd, nb);
            }
        }
    }
    return true;
}
