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

    // O(C) stable descending counting sort by endpoint degree sum (replaces O(C log C) stable_sort)
    std::vector<int> deg(num_verts, 0);
    for (const auto& [u, v] : raw_edges) {
        deg[u] += 1;
        deg[v] += 1;
    }
    int max_deg_sum = 0;
    for (int cid = 0; cid < C; ++cid) {
        int d = deg[raw_edges[cid].first] + deg[raw_edges[cid].second];
        if (d > max_deg_sum) max_deg_sum = d;
    }
    std::vector<int> deg_hist(static_cast<size_t>(max_deg_sum) + 2, 0);
    for (int cid = 0; cid < C; ++cid) {
        int d = deg[raw_edges[cid].first] + deg[raw_edges[cid].second];
        deg_hist[max_deg_sum - d + 1] += 1;
    }
    for (size_t k = 1; k < deg_hist.size(); ++k) {
        deg_hist[k] += deg_hist[k - 1];
    }
    std::vector<int> order(C);
    for (int cid = 0; cid < C; ++cid) {
        int d = deg[raw_edges[cid].first] + deg[raw_edges[cid].second];
        order[deg_hist[max_deg_sum - d]++] = cid;
    }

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
    int max_deg_sum = 0;
    for (int cid = 0; cid < C; ++cid) {
        const auto& h = raw_hinges[cid];
        int d = deg[h.i0] + deg[h.i1] + deg[h.i2] + deg[h.i3];
        if (d > max_deg_sum) max_deg_sum = d;
    }
    std::vector<int> deg_hist(static_cast<size_t>(max_deg_sum) + 2, 0);
    for (int cid = 0; cid < C; ++cid) {
        const auto& h = raw_hinges[cid];
        int d = deg[h.i0] + deg[h.i1] + deg[h.i2] + deg[h.i3];
        deg_hist[max_deg_sum - d + 1] += 1;
    }
    for (size_t k = 1; k < deg_hist.size(); ++k) {
        deg_hist[k] += deg_hist[k - 1];
    }
    std::vector<int> order(C);
    for (int cid = 0; cid < C; ++cid) {
        const auto& h = raw_hinges[cid];
        int d = deg[h.i0] + deg[h.i1] + deg[h.i2] + deg[h.i3];
        order[deg_hist[max_deg_sum - d]++] = cid;
    }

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
    bool any_weld = false;
    if (garment_weld_tols) {
        for (int g = 0; g < num_garments; ++g) {
            if (garment_weld_tols[g] > 1e-7f) {
                any_weld = true;
                break;
            }
        }
    }
    std::unordered_map<WeldCellKey, std::vector<int>, WeldCellHash> grid;
    if (any_weld) {
        grid.reserve(static_cast<size_t>(num_render_verts));
    }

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

    struct HalfEdgeEntry {
        int lo;
        int hi;
        int opp;
    };
    std::vector<HalfEdgeEntry> raw_half_edges;
    raw_half_edges.reserve(static_cast<size_t>(num_tris) * 3);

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
            raw_half_edges.push_back(HalfEdgeEntry{std::min(u, v), std::max(u, v), opp});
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

    // Build flat deterministic sorted unique edges via O(V + T) CSR bucket sort (zero per-node mallocs)
    struct HalfEdgeTarget {
        int hi;
        int opp;
    };
    struct UniqueMeshEdge {
        int u;
        int v;
        int opp0;
        int opp1;
    };
    std::vector<int> he_offsets(static_cast<size_t>(V) + 1, 0);
    for (const auto& he : raw_half_edges) {
        he_offsets[he.lo + 1] += 1;
    }
    for (int i = 0; i < V; ++i) {
        he_offsets[i + 1] += he_offsets[i];
    }
    std::vector<int> he_write = he_offsets;
    std::vector<HalfEdgeTarget> he_csr(raw_half_edges.size());
    for (const auto& he : raw_half_edges) {
        he_csr[he_write[he.lo]++] = HalfEdgeTarget{he.hi, he.opp};
    }
    {
        std::vector<HalfEdgeEntry>().swap(raw_half_edges);
        std::vector<int>().swap(he_write);
    }

    std::vector<UniqueMeshEdge> unique_edges;
    unique_edges.reserve(he_csr.size() / 2 + 16);
    std::vector<int> edge_u_offsets(static_cast<size_t>(V) + 1, 0);
    for (int u = 0; u < V; ++u) {
        edge_u_offsets[u] = static_cast<int>(unique_edges.size());
        int beg = he_offsets[u];
        int end = he_offsets[u + 1];
        int len_slice = end - beg;
        if (len_slice <= 0) continue;
        if (len_slice <= 32) {
            for (int a = beg + 1; a < end; ++a) {
                HalfEdgeTarget cur = he_csr[a];
                int b = a - 1;
                while (b >= beg && he_csr[b].hi > cur.hi) {
                    he_csr[b + 1] = he_csr[b];
                    --b;
                }
                he_csr[b + 1] = cur;
            }
        } else {
            std::stable_sort(
                he_csr.begin() + beg,
                he_csr.begin() + end,
                [](const HalfEdgeTarget& a, const HalfEdgeTarget& b) { return a.hi < b.hi; }
            );
        }
        int idx = beg;
        while (idx < end) {
            int v = he_csr[idx].hi;
            int opp0 = he_csr[idx].opp;
            int opp1 = -1;
            ++idx;
            while (idx < end && he_csr[idx].hi == v) {
                if (opp1 < 0 && he_csr[idx].opp != opp0) {
                    opp1 = he_csr[idx].opp;
                }
                ++idx;
            }
            unique_edges.push_back(UniqueMeshEdge{u, v, opp0, opp1});
        }
    }
    edge_u_offsets[V] = static_cast<int>(unique_edges.size());
    {
        std::vector<HalfEdgeTarget>().swap(he_csr);
        std::vector<int>().swap(he_offsets);
    }

    auto has_mesh_edge = [&](int a, int b) -> bool {
        int lo = std::min(a, b);
        int hi = std::max(a, b);
        int beg = edge_u_offsets[lo];
        int end = edge_u_offsets[lo + 1];
        for (int idx = beg; idx < end; ++idx) {
            int ev = unique_edges[idx].v;
            if (ev == hi) return true;
            if (ev > hi) return false;
        }
        return false;
    };

    const size_t num_mesh_edges = unique_edges.size();
    std::vector<std::pair<int, int>> stretch_edges;
    std::vector<float> stretch_lengths;
    stretch_edges.reserve(num_mesh_edges + num_mesh_edges / 3);
    stretch_lengths.reserve(num_mesh_edges + num_mesh_edges / 3);

    std::vector<RawDihedralHinge> dihedral_hinges;
    dihedral_hinges.reserve(num_mesh_edges);

    // Flat O(1) per-vertex linked list for shear-diagonal deduplication (replaces unordered_map)
    std::vector<int> shear_head(V, -1);
    std::vector<int> shear_next;
    std::vector<int> shear_hi;
    shear_next.reserve(num_mesh_edges / 3 + 16);
    shear_hi.reserve(num_mesh_edges / 3 + 16);

    double stretch_len_sum = 0.0;
    std::vector<double> g_edge_sum(num_garments, 0.0);
    std::vector<int> g_edge_cnt(num_garments, 0);

    for (const auto& ue : unique_edges) {
        int u = ue.u;
        int v = ue.v;
        float len = dist3(u, v);
        stretch_edges.emplace_back(u, v);
        stretch_lengths.push_back(len);
        stretch_len_sum += static_cast<double>(len);
        int gid = out.sim_garment_id[u];
        g_edge_sum[gid] += static_cast<double>(len);
        g_edge_cnt[gid] += 1;

        if (ue.opp0 >= 0 && ue.opp1 >= 0 && len > 1e-6f) {
            int i0 = u, i1 = v, i2 = ue.opp0, i3 = ue.opp1;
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
                        int s_lo = std::min(i2, i3);
                        int s_hi = std::max(i2, i3);
                        if (!has_mesh_edge(s_lo, s_hi)) {
                            bool seen = false;
                            for (int cur = shear_head[s_lo]; cur != -1; cur = shear_next[cur]) {
                                if (shear_hi[cur] == s_hi) {
                                    seen = true;
                                    break;
                                }
                            }
                            if (!seen) {
                                int new_id = static_cast<int>(shear_hi.size());
                                shear_hi.push_back(s_hi);
                                shear_next.push_back(shear_head[s_lo]);
                                shear_head[s_lo] = new_id;
                                stretch_edges.emplace_back(s_lo, s_hi);
                                stretch_lengths.push_back(cross_len);
                            }
                        }
                    }
                }
            }
        }
    }
    {
        std::vector<int>().swap(shear_head);
        std::vector<int>().swap(shear_next);
        std::vector<int>().swap(shear_hi);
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
        std::vector<int> sew_head(V, -1);
        std::vector<int> sew_next;
        std::vector<int> sew_hi;
        sew_next.reserve(static_cast<size_t>(num_sew_edges));
        sew_hi.reserve(static_cast<size_t>(num_sew_edges));
        for (int e = 0; e < num_sew_edges; ++e) {
            int u = out.render_to_sim[sew_edge_indices[e * 2 + 0]];
            int v = out.render_to_sim[sew_edge_indices[e * 2 + 1]];
            if (u == v) continue;
            int s_lo = std::min(u, v);
            int s_hi = std::max(u, v);
            if (!has_mesh_edge(s_lo, s_hi)) {
                bool seen = false;
                for (int cur = sew_head[s_lo]; cur != -1; cur = sew_next[cur]) {
                    if (sew_hi[cur] == s_hi) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    int new_id = static_cast<int>(sew_hi.size());
                    sew_hi.push_back(s_hi);
                    sew_next.push_back(sew_head[s_lo]);
                    sew_head[s_lo] = new_id;
                    sew_edges.emplace_back(s_lo, s_hi);
                    sew_lengths.push_back(dist3(s_lo, s_hi));
                }
            }
        }
    }
    {
        std::vector<int>().swap(edge_u_offsets);
    }

    build_colored_edges(V, stretch_edges, stretch_lengths, out.stretch_set);
    build_colored_hinges(V, dihedral_hinges, out.bend_set);
    build_colored_edges(V, sew_edges, sew_lengths, out.sew_set);

    // 4. Sorted 2-hop topological neighborhood CSR & connected components (flat CSR ring1, zero per-vert mallocs)
    std::vector<int> ring1_off(static_cast<size_t>(V) + 1, 0);
    for (const auto& ue : unique_edges) {
        ring1_off[ue.u + 1] += 1;
        ring1_off[ue.v + 1] += 1;
    }
    for (const auto& [u, v] : sew_edges) {
        ring1_off[u + 1] += 1;
        ring1_off[v + 1] += 1;
    }
    for (int i = 0; i < V; ++i) {
        ring1_off[i + 1] += ring1_off[i];
    }
    std::vector<int> ring1_write = ring1_off;
    std::vector<int> ring1_nbrs(static_cast<size_t>(ring1_off[V]));
    for (const auto& ue : unique_edges) {
        ring1_nbrs[ring1_write[ue.u]++] = ue.v;
        ring1_nbrs[ring1_write[ue.v]++] = ue.u;
    }
    for (const auto& [u, v] : sew_edges) {
        ring1_nbrs[ring1_write[u]++] = v;
        ring1_nbrs[ring1_write[v]++] = u;
    }
    {
        std::vector<int>().swap(ring1_write);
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
                for (int p = ring1_off[u]; p < ring1_off[u + 1]; ++p) {
                    int nb = ring1_nbrs[p];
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
    out.sc_nbr_ids.reserve(static_cast<size_t>(V) * 20);
    {
        std::vector<int> nbr_stamp(V, 0);
        std::vector<int> tmp_nbrs;
        tmp_nbrs.reserve(64);
        for (int i = 0; i < V; ++i) {
            tmp_nbrs.clear();
            int stamp = i + 1;
            nbr_stamp[i] = stamp;
            for (int p = ring1_off[i]; p < ring1_off[i + 1]; ++p) {
                int n1 = ring1_nbrs[p];
                if (nbr_stamp[n1] != stamp) {
                    nbr_stamp[n1] = stamp;
                    tmp_nbrs.push_back(n1);
                }
                for (int q = ring1_off[n1]; q < ring1_off[n1 + 1]; ++q) {
                    int n2 = ring1_nbrs[q];
                    if (nbr_stamp[n2] != stamp) {
                        nbr_stamp[n2] = stamp;
                        tmp_nbrs.push_back(n2);
                    }
                }
            }
            int klen = static_cast<int>(tmp_nbrs.size());
            if (klen <= 32) {
                for (int a = 1; a < klen; ++a) {
                    int cur = tmp_nbrs[a];
                    int b = a - 1;
                    while (b >= 0 && tmp_nbrs[b] > cur) {
                        tmp_nbrs[b + 1] = tmp_nbrs[b];
                        --b;
                    }
                    tmp_nbrs[b + 1] = cur;
                }
            } else {
                std::sort(tmp_nbrs.begin(), tmp_nbrs.end());
            }
            out.sc_nbr_offsets[i] = static_cast<int>(out.sc_nbr_ids.size());
            out.sc_nbr_ids.insert(out.sc_nbr_ids.end(), tmp_nbrs.begin(), tmp_nbrs.end());
        }
    }
    out.sc_nbr_offsets[V] = static_cast<int>(out.sc_nbr_ids.size());
    if (out.sc_nbr_ids.empty()) {
        out.sc_nbr_ids.push_back(-1);
    }
    {
        std::vector<int>().swap(ring1_off);
        std::vector<int>().swap(ring1_nbrs);
    }

    // 5. Multi-source geodesic Dijkstra for LRA tethers (isolated per garment, flat CSR adjacency)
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
    if (!pq.empty()) {
        std::vector<int> adj_off(static_cast<size_t>(V) + 1, 0);
        for (const auto& ue : unique_edges) {
            adj_off[ue.u + 1] += 1;
            adj_off[ue.v + 1] += 1;
        }
        for (int i = 0; i < V; ++i) {
            adj_off[i + 1] += adj_off[i];
        }
        std::vector<int> adj_write = adj_off;
        std::vector<int> adj_nbrs(static_cast<size_t>(adj_off[V]));
        std::vector<float> adj_lens(static_cast<size_t>(adj_off[V]));
        for (const auto& ue : unique_edges) {
            float wlen = dist3(ue.u, ue.v);
            int pu = adj_write[ue.u]++;
            int pv = adj_write[ue.v]++;
            adj_nbrs[pu] = ue.v;
            adj_lens[pu] = wlen;
            adj_nbrs[pv] = ue.u;
            adj_lens[pv] = wlen;
        }
        {
            std::vector<int>().swap(adj_write);
        }
        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            if (d > out.tether_dist[u] + 1e-6f) continue;
            for (int p = adj_off[u]; p < adj_off[u + 1]; ++p) {
                int nb = adj_nbrs[p];
                if (out.sim_garment_id[nb] != out.sim_garment_id[u]) continue;
                float nd = d + adj_lens[p];
                if (nd < out.tether_dist[nb]) {
                    out.tether_dist[nb] = nd;
                    out.tether_anchor[nb] = out.tether_anchor[u];
                    pq.emplace(nd, nb);
                }
            }
        }
    }
    return true;
}
