// SPDX-License-Identifier: GPL-2.0-or-later
// Host Cloth and Strand Topology Preprocessor:
//   - Per-Garment Spatial UV-Seam Welding
//   - Degree-Ordered Graph Coloring (2-Vertex Distance & 4-Vertex Dihedral Hinges)
//   - True Out-of-Plane Dihedral Angle Bending Hinge Extraction
//   - 2-Hop CSR Self-Collision Exclusion & Multi-Source Geodesic Dijkstra LRA

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

template <typename Fn>
inline void gpuxpbd_parallel_for_range(size_t total, size_t min_grain, const Fn& fn) {
#if defined(__APPLE__)
    if (total >= min_grain * 2) {
        size_t chunks = std::min<size_t>(16, (total + min_grain - 1) / min_grain);
        size_t step = (total + chunks - 1) / chunks;
        const Fn* fn_ptr = &fn;
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            size_t beg = c * step;
            if (beg < total) {
                size_t end = std::min(total, beg + step);
                (*fn_ptr)(beg, end);
            }
        });
        return;
    }
#else
    (void)min_grain;
#endif
    if (total > 0) {
        fn(0, total);
    }
}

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
    std::vector<int> quads;              // 4 * C: (i0, i1, i2, i3)
    // i2 != i3: (signed theta0, lever in meters). i2 == i3: (rest chord fraction, rest deflection in meters), apex i2.
    std::vector<float> rest_info;        // 2 * C (released from CPU after GPU upload)
    std::vector<float> base_comp_mult;   // C: 1.0f normally, 2.0f for paired cloth hinges
    std::vector<int> color_offsets;      // num_colors + 1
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
    float r0, r1;
    float base_comp_mult = 1.0f;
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
        if (h.i3 != h.i2) deg[h.i3] += 1;
    }
    auto degree_sum = [&](const RawDihedralHinge& h) {
        return deg[h.i0] + deg[h.i1] + deg[h.i2] + (h.i3 != h.i2 ? deg[h.i3] : 0);
    };
    int max_deg_sum = 0;
    for (int cid = 0; cid < C; ++cid) {
        int d = degree_sum(raw_hinges[cid]);
        if (d > max_deg_sum) max_deg_sum = d;
    }
    std::vector<int> deg_hist(static_cast<size_t>(max_deg_sum) + 2, 0);
    for (int cid = 0; cid < C; ++cid) {
        int d = degree_sum(raw_hinges[cid]);
        deg_hist[max_deg_sum - d + 1] += 1;
    }
    for (size_t k = 1; k < deg_hist.size(); ++k) {
        deg_hist[k] += deg_hist[k - 1];
    }
    std::vector<int> order(C);
    for (int cid = 0; cid < C; ++cid) {
        int d = degree_sum(raw_hinges[cid]);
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
    out.base_comp_mult.reserve(static_cast<size_t>(C));
    out.color_offsets.push_back(0);

    auto append_hinge = [&](int cid) {
        const auto& h = raw_hinges[cid];
        out.quads.push_back(h.i0);
        out.quads.push_back(h.i1);
        out.quads.push_back(h.i2);
        out.quads.push_back(h.i3);
        out.rest_info.push_back(h.r0);
        out.rest_info.push_back(h.r1);
        out.base_comp_mult.push_back(h.base_comp_mult);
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
    int num_components = 1; // nonnegative cloth component IDs own body-side vote rows
    float cloth_avg_edge = 0.015f;
    float cloth_max_tri_radius = 0.015f;

    std::vector<int> render_to_sim;
    std::vector<int> sim_to_render_rep;
    std::vector<int> sim_garment_id;
    std::vector<int> comp_id;
    std::vector<uint8_t> garment_is_strand;
    std::vector<float> garment_avg_edge;
    std::vector<int> garment_ref_vert;
    std::vector<float> garment_rest_vol;
    std::vector<float> garment_vol_denom_ref;

    std::vector<float> sim_pos;
    std::vector<float> sim_pin;
    std::vector<float> inv_mass;
    std::vector<int> sim_tris;
    std::vector<int> sc_edge_pairs;

    ColoredEdgeSet stretch_set;
    ColoredHingeSet bend_set;
    ColoredEdgeSet sew_set;

    std::vector<int> sc_nbr_offsets;
    std::vector<int> sc_nbr_ids; // Sorted 2-ring rows; a leading -1 marks a cloth point without an incident face.
    std::vector<uint32_t> sc_1ring_offsets, sc_1ring_ids;
    std::vector<int> tether_anchor;
    std::vector<float> tether_dist;
};

inline void append_strand_collision_queries(PreparedClothTopology& topo, size_t capsule_start) {
    const auto& tris = topo.sim_tris;
    if (capsule_start == tris.size()) return;
    auto center = [&](size_t i, size_t axis) {
        return 0.5 * (static_cast<double>(topo.sim_pos[3 * static_cast<size_t>(tris[i]) + axis]) +
                      topo.sim_pos[3 * static_cast<size_t>(tris[i + 1]) + axis]);
    };
    std::array<double, 3> lo, hi;
    for (size_t k = 0; k < 3; ++k) lo[k] = hi[k] = center(capsule_start, k);
    for (size_t i = capsule_start + 3; i < tris.size(); i += 3) {
        for (size_t k = 0; k < 3; ++k) {
            const double c = center(i, k);
            lo[k] = std::min(lo[k], c);
            hi[k] = std::max(hi[k], c);
        }
    }
    const double extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    const double scale = extent > 0.0 ? 1023.0 / extent : 0.0;
    auto spread = [](uint32_t x) {
        x = (x | (x << 16)) & 0x030000ffu;
        x = (x | (x << 8)) & 0x0300f00fu;
        x = (x | (x << 4)) & 0x030c30c3u;
        return (x | (x << 2)) & 0x09249249u;
    };
    struct Query { uint32_t morton; int u, v; };
    std::vector<Query> queries;
    queries.reserve((tris.size() - capsule_start) / 3);
    for (size_t i = capsule_start; i < tris.size(); i += 3) {
        uint32_t morton = 0;
        for (size_t k = 0; k < 3; ++k) {
            morton |= spread(static_cast<uint32_t>((center(i, k) - lo[k]) * scale)) << k;
        }
        queries.push_back({morton, tris[i], tris[i + 1]});
    }
    // Nearby queries tend to read the same hash buckets in one wave. Only the worklist
    // changes: the endpoint IDs still own each pair and responses accumulate as integers.
    std::sort(queries.begin(), queries.end(), [](const auto& a, const auto& b) {
        if (a.morton != b.morton) return a.morton < b.morton;
        return a.u != b.u ? a.u < b.u : a.v < b.v;
    });
    for (const auto& q : queries) {
        topo.sc_edge_pairs.push_back(q.u);
        topo.sc_edge_pairs.push_back(q.v);
    }
}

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
        out_err = "Invalid garment topology (vertices or primitives empty)";
        return false;
    }
    const int num_garments = std::max(1, num_garments_in);
    out.num_garments = num_garments;
    out.garment_is_strand.assign(num_garments, 0);
    auto render_garment = [&](int r) {
        return render_garment_ids ? std::clamp(render_garment_ids[r], 0, num_garments - 1) : 0;
    };

    // Classify raw primitives before welding. The repeated last index is reserved
    // for strands; the face producer must submit distinct indices for a valid face.
    std::vector<uint8_t> garment_has_faces(num_garments, 0);
    size_t num_strand_records = 0;
    for (int t = 0; t < num_tris; ++t) {
        const int* raw = tri_indices + static_cast<size_t>(t) * 3;
        for (int k = 0; k < 3; ++k) {
            if (raw[k] < 0 || raw[k] >= num_render_verts) {
                out_err = "Garment primitive vertex index out of bounds [0, num_render_verts)";
                return false;
            }
        }
        if (raw[0] == raw[1] || raw[2] == raw[0]) continue;
        const int gid = render_garment(raw[0]);
        if (raw[1] == raw[2]) {
            if (render_garment(raw[1]) != gid) {
                out_err = "Strand segment endpoints must belong to the same garment";
                return false;
            }
            out.garment_is_strand[gid] = 1;
            ++num_strand_records;
        } else {
            garment_has_faces[gid] = 1;
        }
        if (out.garment_is_strand[gid] && garment_has_faces[gid]) {
            out_err = "Cloth faces and strand segments must use distinct garment IDs";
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
            if (!out.garment_is_strand[g] && garment_weld_tols[g] > 1e-7f) {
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
        int gid = render_garment(r);
        // Separate curves can have coincident roots without sharing a particle.
        float tol = garment_weld_tols && !out.garment_is_strand[gid] ? garment_weld_tols[gid] : 0.0f;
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

    // 2. Welded faces and strand segments, lumped masses, stretch edges and hinges.
    out.sim_tris.reserve(static_cast<size_t>(num_tris) * 3);
    constexpr float reference_density = 0.18f;
    std::vector<float> area_density(num_garments, reference_density);
    if (garment_densities) {
        for (int g = 0; g < num_garments; ++g) {
            const float d = garment_densities[g];
            if (out.garment_is_strand[g] && (!(d >= 0.01f) || !std::isfinite(d))) {
                out_err = "Strand area density must be finite and at least 0.01 kg/m^2";
                return false;
            }
            area_density[g] = std::max(0.01f, d);
        }
    }
    std::vector<float> mass(V, 0.0f);
    for (int i = 0; i < V; ++i) {
        int gid = out.sim_garment_id[i];
        if (out.garment_is_strand[gid]) continue;
        mass[i] = 1e-5f * area_density[gid];
    }

    struct HalfEdgeEntry {
        int lo;
        int hi;
        int opp;
        int dir;
    };
    std::vector<HalfEdgeEntry> raw_half_edges;
    raw_half_edges.reserve(static_cast<size_t>(num_tris) * 3 - 2 * num_strand_records);

    auto dist3 = [&](int a, int b) -> float {
        float dx = out.sim_pos[a * 3 + 0] - out.sim_pos[b * 3 + 0];
        float dy = out.sim_pos[a * 3 + 1] - out.sim_pos[b * 3 + 1];
        float dz = out.sim_pos[a * 3 + 2] - out.sim_pos[b * 3 + 2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    std::vector<float> tri_radii;
    tri_radii.reserve(static_cast<size_t>(num_tris));
    std::vector<uint8_t> sc_has_face(num_strand_records > 0 ? V : 0, 0);

    for (int t = 0; t < num_tris; ++t) {
        const int* raw = tri_indices + static_cast<size_t>(t) * 3;
        int a = out.render_to_sim[raw[0]];
        int b = out.render_to_sim[raw[1]];
        int c = out.render_to_sim[raw[2]];
        if (raw[0] != raw[1] && raw[1] == raw[2]) {
            // No opposite face. The same CSR deduplicates reversed or repeated segment records.
            raw_half_edges.push_back(HalfEdgeEntry{std::min(a, b), std::max(a, b), -1, 0});
            continue;
        }
        if (a == b || b == c || c == a) continue;
        int gid = out.sim_garment_id[a];
        if (out.sim_garment_id[b] != gid || out.sim_garment_id[c] != gid) {
            out_err = "Triangle vertices must belong to the same garment";
            return false;
        }

        out.sim_tris.push_back(a);
        out.sim_tris.push_back(b);
        out.sim_tris.push_back(c);
        if (!sc_has_face.empty()) sc_has_face[a] = sc_has_face[b] = sc_has_face[c] = 1;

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
        float m_third = (area * area_density[gid]) / 3.0f;
        mass[a] += m_third;
        mass[b] += m_third;
        mass[c] += m_third;

        for (int e = 0; e < 3; ++e) {
            int u = tv[e];
            int v = tv[(e + 1) % 3];
            int opp = tv[(e + 2) % 3];
            raw_half_edges.push_back(HalfEdgeEntry{std::min(u, v), std::max(u, v), opp, (u < v) ? 1 : -1});
        }
    }
    // Build flat deterministic sorted unique edges via O(V + T) CSR bucket sort (zero per-node mallocs)
    struct HalfEdgeTarget {
        int hi;
        int opp;
        int dir;
    };
    struct UniqueStructuralEdge {
        int u;
        int v;
        int opp0;
        int opp1;
        uint8_t is_manifold_interior;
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
        he_csr[he_write[he.lo]++] = HalfEdgeTarget{he.hi, he.opp, he.dir};
    }
    {
        std::vector<HalfEdgeEntry>().swap(raw_half_edges);
        std::vector<int>().swap(he_write);
    }

    std::vector<UniqueStructuralEdge> unique_edges;
    unique_edges.reserve((he_csr.size() + num_strand_records) / 2 + 16);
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
            int inc_cnt = 1;
            int dir_sum = he_csr[idx].dir;
            ++idx;
            while (idx < end && he_csr[idx].hi == v) {
                ++inc_cnt;
                dir_sum += he_csr[idx].dir;
                if (opp1 < 0 && he_csr[idx].opp != opp0) {
                    opp1 = he_csr[idx].opp;
                }
                ++idx;
            }
            uint8_t manifold_int = (inc_cnt == 2 && opp1 >= 0 && dir_sum == 0) ? 1 : 0;
            unique_edges.push_back(UniqueStructuralEdge{u, v, opp0, opp1, manifold_int});
        }
    }
    edge_u_offsets[V] = static_cast<int>(unique_edges.size());
    {
        std::vector<HalfEdgeTarget>().swap(he_csr);
        std::vector<int>().swap(he_offsets);
    }

    auto find_structural_edge_idx = [&](int a, int b) -> int {
        int lo = std::min(a, b);
        int hi = std::max(a, b);
        int beg = edge_u_offsets[lo];
        int end = edge_u_offsets[lo + 1];
        for (int idx = beg; idx < end; ++idx) {
            int ev = unique_edges[idx].v;
            if (ev == hi) return idx;
            if (ev > hi) return -1;
        }
        return -1;
    };
    auto has_structural_edge = [&](int a, int b) -> bool {
        return find_structural_edge_idx(a, b) >= 0;
    };

    auto tri_area3 = [&](int a, int b, int c) -> float {
        float abx = out.sim_pos[b * 3 + 0] - out.sim_pos[a * 3 + 0];
        float aby = out.sim_pos[b * 3 + 1] - out.sim_pos[a * 3 + 1];
        float abz = out.sim_pos[b * 3 + 2] - out.sim_pos[a * 3 + 2];
        float acx = out.sim_pos[c * 3 + 0] - out.sim_pos[a * 3 + 0];
        float acy = out.sim_pos[c * 3 + 1] - out.sim_pos[a * 3 + 1];
        float acz = out.sim_pos[c * 3 + 2] - out.sim_pos[a * 3 + 2];
        float cx = aby * acz - abz * acy;
        float cy = abz * acx - abx * acz;
        float cz = abx * acy - aby * acx;
        return 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
    };

    const size_t num_edges = unique_edges.size();
    std::vector<std::pair<int, int>> stretch_edges;
    std::vector<float> stretch_lengths;
    stretch_edges.reserve(num_edges + num_edges / 3);
    stretch_lengths.reserve(num_edges + num_edges / 3);

    std::vector<RawDihedralHinge> dihedral_hinges;
    dihedral_hinges.reserve(num_edges * 2);

    // Flat O(1) per-vertex linked list for shear-diagonal deduplication (replaces unordered_map)
    std::vector<int> shear_head(V, -1);
    std::vector<int> shear_next;
    std::vector<int> shear_hi;
    shear_next.reserve(num_edges / 3 + 16);
    shear_hi.reserve(num_edges / 3 + 16);

    auto eval_rest_hinge = [&](int a, int b, int o0, int o1, float elen, float& out_cos, float& out_theta0, float& out_h) -> bool {
        float ex = out.sim_pos[b * 3 + 0] - out.sim_pos[a * 3 + 0];
        float ey = out.sim_pos[b * 3 + 1] - out.sim_pos[a * 3 + 1];
        float ez = out.sim_pos[b * 3 + 2] - out.sim_pos[a * 3 + 2];

        float d2x = out.sim_pos[o0 * 3 + 0] - out.sim_pos[a * 3 + 0];
        float d2y = out.sim_pos[o0 * 3 + 1] - out.sim_pos[a * 3 + 1];
        float d2z = out.sim_pos[o0 * 3 + 2] - out.sim_pos[a * 3 + 2];

        float d3x = out.sim_pos[o1 * 3 + 0] - out.sim_pos[a * 3 + 0];
        float d3y = out.sim_pos[o1 * 3 + 1] - out.sim_pos[a * 3 + 1];
        float d3z = out.sim_pos[o1 * 3 + 2] - out.sim_pos[a * 3 + 2];

        // n1 = e x (p2 - p0), n2 = (p3 - p0) x e -> identical normal direction on flat unfolded quads
        float n1x = ey * d2z - ez * d2y;
        float n1y = ez * d2x - ex * d2z;
        float n1z = ex * d2y - ey * d2x;
        float a1 = std::sqrt(n1x * n1x + n1y * n1y + n1z * n1z);

        float n2x = d3y * ez - d3z * ey;
        float n2y = d3z * ex - d3x * ez;
        float n2z = d3x * ey - d3y * ex;
        float a2 = std::sqrt(n2x * n2x + n2y * n2y + n2z * n2z);

        const bool strand = out.garment_is_strand[out.sim_garment_id[a]] != 0;
        // For osculating planes, use the smaller altitude (bounded by the shared
        // edge) so a long outer segment cannot dominate the shorter plane's gradient.
        float h;
        if (strand) {
            const float area = std::min(a1, a2);
            if (area < 1e-18f) return false; // Same absolute floor as the device; its square stays normal.
            h = std::min(elen, area / elen);
        } else {
            if (a1 <= 1e-10f || a2 <= 1e-10f) return false;
            h = 0.5f * ((a1 + a2) / elen);
            if (h <= 1e-6f) return false;
        }

        n1x /= a1; n1y /= a1; n1z /= a1;
        n2x /= a2; n2y /= a2; n2z /= a2;
        float inv_e = 1.0f / elen;
        float ehx = ex * inv_e, ehy = ey * inv_e, ehz = ez * inv_e;

        float cx = n1y * n2z - n1z * n2y;
        float cy = n1z * n2x - n1x * n2z;
        float cz = n1x * n2y - n1y * n2x;
        float sin_t = cx * ehx + cy * ehy + cz * ehz;
        float cos_t = std::clamp(n1x * n2x + n1y * n2y + n1z * n2z, -1.0f, 1.0f);

        out_cos = cos_t;
        out_theta0 = std::atan2(sin_t, cos_t);
        out_h = h;
        return true;
    };

    auto make_canonical_hinge = [&](int a, int b, int o0, int o1, float mult, RawDihedralHinge& out_h) -> bool {
        if (a == b || o0 == o1 || o0 == a || o0 == b || o1 == a || o1 == b) return false;
        int i0 = std::min(a, b);
        int i1 = std::max(a, b);
        int i2 = std::min(o0, o1);
        int i3 = std::max(o0, o1);
        float elen = dist3(i0, i1);
        if (elen <= 1e-6f && !out.garment_is_strand[out.sim_garment_id[i0]]) return false;
        float cos_h = 0.0f, th0 = 0.0f, hh = 0.0f;
        if (!eval_rest_hinge(i0, i1, i2, i3, elen, cos_h, th0, hh)) return false;
        out_h = RawDihedralHinge{i0, i1, i2, i3, th0, hh, mult};
        return true;
    };

    // Pass 2a: Detect split-quad internal diagonals first so both quad mass lumping
    // and perimeter rung hinges are 100% invariant to '/' vs '\' triangulation.
    std::vector<uint8_t> is_diag_edge(num_edges, 0);
    gpuxpbd_parallel_for_range(num_edges, 16384, [&](size_t e_beg, size_t e_end) {
        for (size_t e_idx = e_beg; e_idx < e_end; ++e_idx) {
            const auto& ue = unique_edges[e_idx];
            if (!ue.is_manifold_interior || ue.opp0 < 0 || ue.opp1 < 0) continue;
            float len = dist3(ue.u, ue.v);
            if (len <= 1e-6f) continue;
            int s_lo = std::min(ue.opp0, ue.opp1);
            int s_hi = std::max(ue.opp0, ue.opp1);
            float cross_len = dist3(s_lo, s_hi);
            if (cross_len <= 1e-6f || cross_len < 0.78f * len || cross_len > 1.22f * len) continue;
            if (has_structural_edge(s_lo, s_hi)) continue;
            float cos_t = 0.0f, th0 = 0.0f, hh = 0.0f;
            if (eval_rest_hinge(ue.u, ue.v, s_lo, s_hi, len, cos_t, th0, hh) && cos_t > 0.80f) {
                is_diag_edge[e_idx] = 1;
            }
        }
    });
    // One simulated curve represents a guide lock, not an individual fiber.
    constexpr float strand_effective_width = 0.0025f;
    constexpr float strand_min_length = 1e-8f;
    std::vector<std::array<int, 2>> strand_neighbors(num_strand_records > 0 ? V : 0, std::array<int, 2>{-1, -1});
    std::vector<int> coincident_parent;
    auto coincident_root = [&](int v) {
        while (coincident_parent[v] >= 0) {
            const int p = coincident_parent[v];
            if (coincident_parent[p] >= 0) coincident_parent[v] = coincident_parent[p];
            v = p;
        }
        return v;
    };
    auto add_strand_neighbor = [&](int u, int v) {
        auto& nbr = strand_neighbors[u];
        if (nbr[0] < 0) nbr[0] = v;
        else if (nbr[1] < 0) nbr[1] = v;
        else return false;
        return true;
    };

    // A recognized split quad contributes its perimeter; a strand contributes its capsule once.
    out.sc_edge_pairs.reserve(num_edges * 2);
    const size_t capsule_start = out.sim_tris.size();
    for (size_t e_idx = 0; e_idx < num_edges; ++e_idx) {
        if (is_diag_edge[e_idx]) continue;
        const auto& ue = unique_edges[e_idx];
        const int u = ue.u, v = ue.v;
        const int gid = out.sim_garment_id[u];
        if (!out.garment_is_strand[gid]) {
            out.sc_edge_pairs.push_back(u);
            out.sc_edge_pairs.push_back(v);
            continue;
        }
        const float len = dist3(u, v);
        if (!std::isfinite(len)) {
            out_err = "Strand segment rest length must be finite";
            return false;
        }
        if (!add_strand_neighbor(u, v) || !add_strand_neighbor(v, u)) {
            out_err = "Strand vertices may have at most two structural neighbours";
            return false;
        }
        if (len < strand_min_length) {
            // Keep the link as a hard zero-rest stretch constraint, but it has no capsule or mass.
            if (coincident_parent.empty()) coincident_parent.assign(V, -1);
            int a = coincident_root(u), b = coincident_root(v);
            if (a != b) {
                if (coincident_parent[a] > coincident_parent[b]) std::swap(a, b);
                coincident_parent[a] += coincident_parent[b];
                coincident_parent[b] = a;
            }
            continue;
        }
        out.sim_tris.push_back(u);
        out.sim_tris.push_back(v);
        out.sim_tris.push_back(v);
        tri_radii.push_back(0.5f * len);
        const float half_mass = (0.5f * len) * (strand_effective_width * area_density[gid]);
        mass[u] += half_mass;
        mass[v] += half_mass;
    }
    append_strand_collision_queries(out, capsule_start);
    out.num_sim_tris = static_cast<int>(out.sim_tris.size() / 3);

    // Rest geometry statistic; the collision hash measures its reach on live positions.
    if (!tri_radii.empty()) {
        size_t p99_idx = std::min(tri_radii.size() - 1, (tri_radii.size() * 99) / 100);
        std::nth_element(tri_radii.begin(), tri_radii.begin() + p99_idx, tri_radii.end());
        out.cloth_max_tri_radius = std::max(1e-5f, tri_radii[p99_idx]);
    }

    for (size_t e_idx = 0; e_idx < num_edges; ++e_idx) {
        if (!is_diag_edge[e_idx]) continue;
        const auto& ue = unique_edges[e_idx];
        // Symmetrize lumped vertex mass across both triangulations of the quad (1/4 area per corner on rectangles)
        int i0 = ue.u, i1 = ue.v, i2 = ue.opp0, i3 = ue.opp1;
        int gid = out.sim_garment_id[i0];
        float a_cur0 = tri_area3(i0, i1, i2);
        float a_cur1 = tri_area3(i0, i1, i3);
        float a_alt0 = tri_area3(i2, i3, i0);
        float a_alt1 = tri_area3(i2, i3, i1);
        float half_d3 = (0.5f * area_density[gid]) * (1.0f / 3.0f);
        mass[i0] += half_d3 * (a_alt0 - (a_cur0 + a_cur1));
        mass[i1] += half_d3 * (a_alt1 - (a_cur0 + a_cur1));
        mass[i2] += half_d3 * ((a_alt0 + a_alt1) - a_cur0);
        mass[i3] += half_d3 * ((a_alt0 + a_alt1) - a_cur1);
    }

    if (!coincident_parent.empty()) {
        // Split a coincident knot's incident mass among its copies without changing the lock's total mass.
        std::vector<double> knot_mass(V, 0.0);
        for (int i = 0; i < V; ++i) {
            if (coincident_parent[i] != -1) knot_mass[coincident_root(i)] += mass[i];
        }
        for (int i = 0; i < V; ++i) {
            if (coincident_parent[i] == -1) continue;
            const int root = coincident_root(i);
            mass[i] = static_cast<float>(knot_mass[root] / -coincident_parent[root]);
        }
        std::vector<int>().swap(coincident_parent);
    }

    out.inv_mass.resize(V, 0.0f);
    for (int i = 0; i < V; ++i) {
        if (out.garment_is_strand[out.sim_garment_id[i]]) {
            if (!std::isfinite(mass[i])) {
                out_err = "Strand vertex mass is not finite";
                return false;
            }
            // A sample without incident arclength follows its input target; it is not a loose particle.
            if (mass[i] > 0.0f) out.inv_mass[i] = 1.0f / mass[i];
        } else {
            out.inv_mass[i] = 1.0f / std::max(mass[i], 1e-7f);
        }
    }

    std::vector<uint8_t> strand_has_rest_plane(strand_neighbors.size(), 0);
    for (int v = 0; v < static_cast<int>(strand_neighbors.size()); ++v) {
        const auto [u, w] = strand_neighbors[v];
        if (w < 0 || has_structural_edge(u, w)) continue; // A three-edge loop is already rigid in stretch.
        const int lo = std::min(u, w), hi = std::max(u, w);
        const float len0 = dist3(lo, v), len1 = dist3(v, hi);
        if (std::min(len0, len1) < strand_min_length) continue; // A coincident link defines no tangent.
        const float t = len0 / (len0 + len1);
        if (!(t > 0.0f && t < 1.0f)) {
            out_err = "Strand bend rest edge length ratio is outside float precision";
            return false;
        }
        float a[3], b[3];
        float bend2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            a[k] = (out.sim_pos[v * 3 + k] - out.sim_pos[lo * 3 + k]) / len0;
            b[k] = (out.sim_pos[hi * 3 + k] - out.sim_pos[v * 3 + k]) / len1;
            const float d = a[k] - b[k];
            bend2 += d * d;
        }
        const float d0 = bend2 > 1e-12f ? (t * len1) * std::sqrt(bend2) : 0.0f;
        dihedral_hinges.push_back(RawDihedralHinge{lo, hi, v, v, t, d0});

        const float nx = a[1] * b[2] - a[2] * b[1];
        const float ny = a[2] * b[0] - a[0] * b[2];
        const float nz = a[0] * b[1] - a[1] * b[0];
        strand_has_rest_plane[v] = nx * nx + ny * ny + nz * nz > 1e-4f; // |sin(turn)| > 0.01
    }

    auto resolve_quad_rung = [&](int u, int v, int opp, int& out_qu, int& out_qv) -> bool {
        int d_u = find_structural_edge_idx(u, opp);
        if (d_u >= 0 && is_diag_edge[static_cast<size_t>(d_u)]) {
            const auto& de = unique_edges[static_cast<size_t>(d_u)];
            if (de.opp0 == v || de.opp1 == v) {
                out_qu = (de.opp0 == v) ? de.opp1 : de.opp0;
                out_qv = opp;
                return true;
            }
        }
        int d_v = find_structural_edge_idx(v, opp);
        if (d_v >= 0 && is_diag_edge[static_cast<size_t>(d_v)]) {
            const auto& de = unique_edges[static_cast<size_t>(d_v)];
            if (de.opp0 == u || de.opp1 == u) {
                out_qu = opp;
                out_qv = (de.opp0 == u) ? de.opp1 : de.opp0;
                return true;
            }
        }
        out_qu = opp;
        out_qv = opp;
        return false;
    };

    // Pass 2b: Emit stretch edges (unilateral dual diagonals on split quads, bilateral perimeter edges)
    // and triangulation-invariant dihedral hinges (paired dual-diagonal + paired perimeter rung hinges).
    for (size_t e_idx = 0; e_idx < num_edges; ++e_idx) {
        const auto& ue = unique_edges[e_idx];
        int u = ue.u;
        int v = ue.v;
        float len = dist3(u, v);
        const bool strand = out.garment_is_strand[out.sim_garment_id[u]] != 0;
        size_t mesh_stretch_idx = stretch_lengths.size();
        stretch_edges.emplace_back(u, v);
        stretch_lengths.push_back(strand && len < strand_min_length ? 0.0f : len);

        if (strand) {
            if (strand_has_rest_plane[u] && strand_has_rest_plane[v]) {
                const auto [u0, u1] = strand_neighbors[u];
                const auto [v0, v1] = strand_neighbors[v];
                RawDihedralHinge torsion{};
                if (make_canonical_hinge(u, v, u0 == v ? u1 : u0, v0 == u ? v1 : v0, 1.0f, torsion)) {
                    dihedral_hinges.push_back(torsion);
                }
            }
            continue;
        }

        if (ue.opp0 >= 0 && ue.opp1 >= 0 && len > 1e-6f) {
            if (is_diag_edge[e_idx]) {
                int i0 = u, i1 = v;
                int s_lo = std::min(ue.opp0, ue.opp1);
                int s_hi = std::max(ue.opp0, ue.opp1);
                float cross_len = dist3(s_lo, s_hi);

                stretch_lengths[mesh_stretch_idx] = -len;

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
                    stretch_lengths.push_back(-cross_len);
                }

                RawDihedralHinge h_pri{}, h_dual{}, h_fallback{};
                if (!seen &&
                    make_canonical_hinge(i0, i1, s_lo, s_hi, 2.0f, h_pri) &&
                    make_canonical_hinge(s_lo, s_hi, i0, i1, 2.0f, h_dual)) {
                    dihedral_hinges.push_back(h_pri);
                    dihedral_hinges.push_back(h_dual);
                } else if (make_canonical_hinge(i0, i1, s_lo, s_hi, 1.0f, h_fallback)) {
                    dihedral_hinges.push_back(h_fallback);
                }
            } else {
                int q0_u = ue.opp0, q0_v = ue.opp0;
                int q1_u = ue.opp1, q1_v = ue.opp1;
                bool q0_split = resolve_quad_rung(u, v, ue.opp0, q0_u, q0_v);
                bool q1_split = resolve_quad_rung(u, v, ue.opp1, q1_u, q1_v);
                RawDihedralHinge h_rung_u{}, h_rung_v{}, h_single{};
                if ((q0_split || q1_split) &&
                    make_canonical_hinge(u, v, q0_u, q1_u, 2.0f, h_rung_u) &&
                    make_canonical_hinge(u, v, q0_v, q1_v, 2.0f, h_rung_v)) {
                    dihedral_hinges.push_back(h_rung_u);
                    dihedral_hinges.push_back(h_rung_v);
                } else if (make_canonical_hinge(u, v, ue.opp0, ue.opp1, 1.0f, h_single)) {
                    dihedral_hinges.push_back(h_single);
                }
            }
        }
    }
    {
        std::vector<int>().swap(shear_head);
        std::vector<int>().swap(shear_next);
        std::vector<int>().swap(shear_hi);
        std::vector<uint8_t>().swap(is_diag_edge);
        std::vector<std::array<int, 2>>().swap(strand_neighbors);
        std::vector<uint8_t>().swap(strand_has_rest_plane);
    }

    // Canonical O(V + C) bucket sort of stretch_edges and dihedral_hinges so constraint coloring
    // is deterministic and invariant to input triangle/diagonal ordering.
    {
        const int n_se = static_cast<int>(stretch_edges.size());
        std::vector<int> se_off(static_cast<size_t>(V) + 1, 0);
        for (const auto& [u, v] : stretch_edges) {
            se_off[u + 1] += 1;
        }
        for (int i = 0; i < V; ++i) {
            se_off[i + 1] += se_off[i];
        }
        std::vector<int> se_wr = se_off;
        std::vector<std::pair<int, int>> sorted_edges(static_cast<size_t>(n_se));
        std::vector<float> sorted_lens(static_cast<size_t>(n_se));
        for (int k = 0; k < n_se; ++k) {
            int dst = se_wr[stretch_edges[k].first]++;
            sorted_edges[dst] = stretch_edges[k];
            sorted_lens[dst] = stretch_lengths[k];
        }
        gpuxpbd_parallel_for_range(static_cast<size_t>(V), 16384, [&](size_t u_beg, size_t u_end) {
            for (size_t u_sz = u_beg; u_sz < u_end; ++u_sz) {
                int u = static_cast<int>(u_sz);
                int beg = se_off[u], end = se_off[u + 1];
                if (end - beg <= 32) {
                    for (int a = beg + 1; a < end; ++a) {
                        auto ce = sorted_edges[a];
                        float cl = sorted_lens[a];
                        int b = a - 1;
                        while (b >= beg && sorted_edges[b].second > ce.second) {
                            sorted_edges[b + 1] = sorted_edges[b];
                            sorted_lens[b + 1] = sorted_lens[b];
                            --b;
                        }
                        sorted_edges[b + 1] = ce;
                        sorted_lens[b + 1] = cl;
                    }
                } else {
                    std::vector<int> perm(static_cast<size_t>(end - beg));
                    std::iota(perm.begin(), perm.end(), beg);
                    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
                        return sorted_edges[a].second < sorted_edges[b].second;
                    });
                    std::vector<std::pair<int, int>> tmp_e(perm.size());
                    std::vector<float> tmp_l(perm.size());
                    for (size_t q = 0; q < perm.size(); ++q) {
                        tmp_e[q] = sorted_edges[perm[q]];
                        tmp_l[q] = sorted_lens[perm[q]];
                    }
                    for (size_t q = 0; q < perm.size(); ++q) {
                        sorted_edges[beg + static_cast<int>(q)] = tmp_e[q];
                        sorted_lens[beg + static_cast<int>(q)] = tmp_l[q];
                    }
                }
            }
        });
        stretch_edges.swap(sorted_edges);
        stretch_lengths.swap(sorted_lens);
    }
    {
        auto hinge_less = [](const RawDihedralHinge& a, const RawDihedralHinge& b) {
            if (a.i1 != b.i1) return a.i1 < b.i1;
            if (a.i2 != b.i2) return a.i2 < b.i2;
            return a.i3 < b.i3;
        };
        const int n_dh = static_cast<int>(dihedral_hinges.size());
        std::vector<int> dh_off(static_cast<size_t>(V) + 1, 0);
        for (const auto& h : dihedral_hinges) {
            dh_off[h.i0 + 1] += 1;
        }
        for (int i = 0; i < V; ++i) {
            dh_off[i + 1] += dh_off[i];
        }
        std::vector<int> dh_wr = dh_off;
        std::vector<RawDihedralHinge> sorted_dh(static_cast<size_t>(n_dh));
        for (int k = 0; k < n_dh; ++k) {
            sorted_dh[dh_wr[dihedral_hinges[k].i0]++] = dihedral_hinges[k];
        }
        gpuxpbd_parallel_for_range(static_cast<size_t>(V), 16384, [&](size_t u_beg, size_t u_end) {
            for (size_t u_sz = u_beg; u_sz < u_end; ++u_sz) {
                int u = static_cast<int>(u_sz);
                int beg = dh_off[u], end = dh_off[u + 1];
                if (end - beg <= 32) {
                    for (int a = beg + 1; a < end; ++a) {
                        RawDihedralHinge cur = sorted_dh[a];
                        int b = a - 1;
                        while (b >= beg && hinge_less(cur, sorted_dh[b])) {
                            sorted_dh[b + 1] = sorted_dh[b];
                            --b;
                        }
                        sorted_dh[b + 1] = cur;
                    }
                } else {
                    std::sort(sorted_dh.begin() + beg, sorted_dh.begin() + end, hinge_less);
                }
            }
        });
        dihedral_hinges.swap(sorted_dh);
    }

    double stretch_len_sum = 0.0;
    std::vector<double> g_edge_sum(num_garments, 0.0);
    std::vector<int> g_edge_cnt(num_garments, 0);
    for (size_t k = 0; k < stretch_edges.size(); ++k) {
        double alen = static_cast<double>(std::abs(stretch_lengths[k]));
        int gid = out.sim_garment_id[stretch_edges[k].first];
        if (alen == 0.0 && out.garment_is_strand[gid]) continue;
        stretch_len_sum += alen;
        g_edge_sum[gid] += alen;
        g_edge_cnt[gid] += 1;
    }

    const int num_measured_edges = std::accumulate(g_edge_cnt.begin(), g_edge_cnt.end(), 0);
    out.cloth_avg_edge = num_measured_edges == 0
        ? 0.015f
        : static_cast<float>(stretch_len_sum / static_cast<double>(num_measured_edges));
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
            if (!has_structural_edge(s_lo, s_hi)) {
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
    out.garment_ref_vert.assign(num_garments, 0);
    {
        std::vector<uint8_t> g_has_ref(num_garments, 0);
        for (int i = 0; i < V; ++i) {
            int gid = out.sim_garment_id[i];
            if (!g_has_ref[gid]) {
                out.garment_ref_vert[gid] = i;
                g_has_ref[gid] = 1;
            }
        }
    }
    out.garment_rest_vol.assign(num_garments, 0.0f);
    out.garment_vol_denom_ref.assign(num_garments, 1.0f);
    {
        // Only enable enclosed-volume XPBD constraints on genuinely watertight, oriented 2-manifold garments
        // (zero boundary edges, zero non-manifold edges, and consistent half-edge winding across every edge).
        std::vector<int> g_bad_edge_cnt(num_garments, 0);
        std::vector<int> g_edge_total(num_garments, 0);
        for (const auto& ue : unique_edges) {
            int gid = out.sim_garment_id[ue.u];
            if (out.garment_is_strand[gid]) continue;
            g_edge_total[gid] += 1;
            if (!ue.is_manifold_interior) {
                g_bad_edge_cnt[gid] += 1;
            }
        }
        bool any_closed_cand = false;
        std::vector<uint8_t> g_closed(num_garments, 0);
        for (int g = 0; g < num_garments; ++g) {
            if (g_edge_total[g] >= 6 && g_bad_edge_cnt[g] == 0) {
                g_closed[g] = 1;
                any_closed_cand = true;
            }
        }
        if (any_closed_cand) {
            std::vector<double> g_vol6(num_garments, 0.0);
            std::vector<float> v_grad(static_cast<size_t>(V) * 3, 0.0f);
            for (int t = 0; t < out.num_sim_tris; ++t) {
                int a = out.sim_tris[t * 3 + 0];
                int gid = out.sim_garment_id[a];
                if (!g_closed[gid]) continue;
                int b = out.sim_tris[t * 3 + 1];
                int c = out.sim_tris[t * 3 + 2];
                int rv = out.garment_ref_vert[gid];
                float rx = out.sim_pos[rv * 3 + 0], ry = out.sim_pos[rv * 3 + 1], rz = out.sim_pos[rv * 3 + 2];
                float ax = out.sim_pos[a * 3 + 0] - rx, ay = out.sim_pos[a * 3 + 1] - ry, az = out.sim_pos[a * 3 + 2] - rz;
                float bx = out.sim_pos[b * 3 + 0] - rx, by = out.sim_pos[b * 3 + 1] - ry, bz = out.sim_pos[b * 3 + 2] - rz;
                float cx = out.sim_pos[c * 3 + 0] - rx, cy = out.sim_pos[c * 3 + 1] - ry, cz = out.sim_pos[c * 3 + 2] - rz;

                float bcx = by * cz - bz * cy, bcy = bz * cx - bx * cz, bcz = bx * cy - by * cx;
                float cax = cy * az - cz * ay, cay = cz * ax - cx * az, caz = cx * ay - cy * ax;
                float abx = ay * bz - az * by, aby = az * bx - ax * bz, abz = ax * by - ay * bx;

                g_vol6[gid] += static_cast<double>(ax) * bcx + static_cast<double>(ay) * bcy + static_cast<double>(az) * bcz;
                constexpr float kInv6 = 1.0f / 6.0f;
                v_grad[a * 3 + 0] += bcx * kInv6; v_grad[a * 3 + 1] += bcy * kInv6; v_grad[a * 3 + 2] += bcz * kInv6;
                v_grad[b * 3 + 0] += cax * kInv6; v_grad[b * 3 + 1] += cay * kInv6; v_grad[b * 3 + 2] += caz * kInv6;
                v_grad[c * 3 + 0] += abx * kInv6; v_grad[c * 3 + 1] += aby * kInv6; v_grad[c * 3 + 2] += abz * kInv6;
            }
            std::vector<double> g_denom(num_garments, 0.0);
            for (int i = 0; i < V; ++i) {
                int gid = out.sim_garment_id[i];
                if (!g_closed[gid]) continue;
                double gx = v_grad[i * 3 + 0], gy = v_grad[i * 3 + 1], gz = v_grad[i * 3 + 2];
                g_denom[gid] += static_cast<double>(out.inv_mass[i]) * (gx * gx + gy * gy + gz * gz);
            }
            for (int g = 0; g < num_garments; ++g) {
                double vol = g_vol6[g] / 6.0;
                if (g_closed[g] && std::abs(vol) > 1e-7 && g_denom[g] > 1e-14) {
                    out.garment_rest_vol[g] = static_cast<float>(vol);
                    out.garment_vol_denom_ref[g] = static_cast<float>(g_denom[g]);
                }
            }
        }
    }
    {
        // unique_edges includes welded triangle sides and strand segments, but not
        // synthetic stretch diagonals. sew_edges is unique and disjoint from it.
        if (unique_edges.size() + sew_edges.size() > std::numeric_limits<uint32_t>::max() / 2u) {
            out_err = "Self-collision adjacency exceeds 32-bit CSR offsets";
            return false;
        }
        auto visit_edges = [&](auto visit) {
            for (const auto& e : unique_edges) visit(e.u, e.v);
            for (const auto& [u, v] : sew_edges) visit(u, v);
        };
        auto& offsets = out.sc_1ring_offsets;
        auto& ids = out.sc_1ring_ids;
        offsets.assign(static_cast<size_t>(V) + 1, 0u);
        visit_edges([&](int u, int v) { ++offsets[u + 1]; ++offsets[v + 1]; });
        for (int i = 0; i < V; ++i) offsets[i + 1] += offsets[i];
        ids.resize(offsets.back());
        auto cursor = offsets;
        visit_edges([&](int u, int v) { ids[cursor[u]++] = v; ids[cursor[v]++] = u; });
        for (int i = 0; i < V; ++i) {
            std::sort(ids.begin() + offsets[i], ids.begin() + offsets[i + 1]);
        }
        std::vector<int>().swap(edge_u_offsets);
        std::vector<UniqueStructuralEdge>().swap(unique_edges);
    }

#if defined(__APPLE__)
    if (V >= 8192) {
        const auto* se_ptr = &stretch_edges;
        const auto* sl_ptr = &stretch_lengths;
        const auto* dh_ptr = &dihedral_hinges;
        auto* out_ptr = &out;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t task_id) {
            if (task_id == 0) {
                build_colored_edges(V, *se_ptr, *sl_ptr, out_ptr->stretch_set);
            } else {
                build_colored_hinges(V, *dh_ptr, out_ptr->bend_set);
            }
        });
    } else {
        build_colored_edges(V, stretch_edges, stretch_lengths, out.stretch_set);
        build_colored_hinges(V, dihedral_hinges, out.bend_set);
    }
#else
    build_colored_edges(V, stretch_edges, stretch_lengths, out.stretch_set);
    build_colored_hinges(V, dihedral_hinges, out.bend_set);
#endif
    build_colored_edges(V, sew_edges, sew_lengths, out.sew_set);

    // 4. Sorted 2-hop topological neighborhood CSR & connected components (flat CSR ring1, zero per-vert mallocs)
    std::vector<int> ring1_off(static_cast<size_t>(V) + 1, 0);
    for (const auto& [u, v] : stretch_edges) {
        ring1_off[u + 1] += 1;
        ring1_off[v + 1] += 1;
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
    for (const auto& [u, v] : stretch_edges) {
        ring1_nbrs[ring1_write[u]++] = v;
        ring1_nbrs[ring1_write[v]++] = u;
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
        // Strand-only components still have distinct IDs for 2-ring exclusion, but need no BVH votes.
        int strand_comp = -2;
        std::vector<int> bfs_q;
        bfs_q.reserve(V);
        for (int start = 0; start < V; ++start) {
            if (out.comp_id[start] != -1) continue;
            out.comp_id[start] = 0;
            bfs_q.clear();
            bfs_q.push_back(start);
            size_t head = 0;
            bool has_cloth = false;
            while (head < bfs_q.size()) {
                int u = bfs_q[head++];
                has_cloth |= !out.garment_is_strand[out.sim_garment_id[u]];
                for (int p = ring1_off[u]; p < ring1_off[u + 1]; ++p) {
                    int nb = ring1_nbrs[p];
                    if (out.comp_id[nb] == -1) {
                        out.comp_id[nb] = 0;
                        bfs_q.push_back(nb);
                    }
                }
            }
            const int comp = has_cloth ? num_comps++ : strand_comp--;
            for (int v : bfs_q) {
                out.comp_id[v] = out.garment_is_strand[out.sim_garment_id[v]] && out.inv_mass[v] == 0.0f
                    ? std::numeric_limits<int>::min() : comp;
            }
        }
    }
    out.num_components = std::max(1, num_comps);

    out.sc_nbr_offsets.assign(static_cast<size_t>(V) + 1, 0);
    {
#if defined(__APPLE__)
        const size_t n_sc_chunks = (V >= 8192)
            ? std::min<size_t>(16, (static_cast<size_t>(V) + 8191) / 8192)
            : 1;
#else
        const size_t n_sc_chunks = 1;
#endif
        const size_t sc_step = (static_cast<size_t>(V) + n_sc_chunks - 1) / n_sc_chunks;
        std::vector<std::vector<int>> chunk_nbrs(n_sc_chunks);

        auto build_sc_chunk = [&](size_t cid) {
            size_t v_beg = cid * sc_step;
            if (v_beg >= static_cast<size_t>(V)) return;
            size_t v_end = std::min(static_cast<size_t>(V), v_beg + sc_step);
            auto& dst_vec = chunk_nbrs[cid];
            dst_vec.reserve((v_end - v_beg) * 20);

            int inline_buf[64];
            std::vector<int> overflow_buf;

            for (size_t iv = v_beg; iv < v_end; ++iv) {
                int i = static_cast<int>(iv);
                int klen = 0;
                if (!sc_has_face.empty() && !sc_has_face[iv] && !out.garment_is_strand[out.sim_garment_id[i]]) {
                    inline_buf[klen++] = -1;
                }
                bool use_overflow = false;

                auto push_unique = [&](int cand) {
                    if (cand == i) return;
                    if (!use_overflow) {
                        for (int m = 0; m < klen; ++m) {
                            if (inline_buf[m] == cand) return;
                        }
                        if (klen < 64) {
                            inline_buf[klen++] = cand;
                        } else {
                            use_overflow = true;
                            overflow_buf.assign(inline_buf, inline_buf + 64);
                            overflow_buf.push_back(cand);
                        }
                    } else {
                        for (int existing : overflow_buf) {
                            if (existing == cand) return;
                        }
                        overflow_buf.push_back(cand);
                    }
                };

                for (int p = ring1_off[i]; p < ring1_off[i + 1]; ++p) {
                    int n1 = ring1_nbrs[p];
                    push_unique(n1);
                    for (int q = ring1_off[n1]; q < ring1_off[n1 + 1]; ++q) {
                        push_unique(ring1_nbrs[q]);
                    }
                }

                if (!use_overflow) {
                    for (int a = 1; a < klen; ++a) {
                        int cur = inline_buf[a];
                        int b = a - 1;
                        while (b >= 0 && inline_buf[b] > cur) {
                            inline_buf[b + 1] = inline_buf[b];
                            --b;
                        }
                        inline_buf[b + 1] = cur;
                    }
                    out.sc_nbr_offsets[iv + 1] = klen;
                    dst_vec.insert(dst_vec.end(), inline_buf, inline_buf + klen);
                } else {
                    std::sort(overflow_buf.begin(), overflow_buf.end());
                    out.sc_nbr_offsets[iv + 1] = static_cast<int>(overflow_buf.size());
                    dst_vec.insert(dst_vec.end(), overflow_buf.begin(), overflow_buf.end());
                }
            }
        };

#if defined(__APPLE__)
        if (n_sc_chunks > 1) {
            const auto* fn_ptr = &build_sc_chunk;
            dispatch_apply(n_sc_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
                (*fn_ptr)(cid);
            });
        } else {
            build_sc_chunk(0);
        }
#else
        build_sc_chunk(0);
#endif

        for (int i = 0; i < V; ++i) {
            out.sc_nbr_offsets[i + 1] += out.sc_nbr_offsets[i];
        }
        const size_t total_sc_ids = static_cast<size_t>(out.sc_nbr_offsets[V]);
        out.sc_nbr_ids.resize(total_sc_ids);
        if (total_sc_ids > 0) {
#if defined(__APPLE__)
            if (n_sc_chunks > 1) {
                int* dst_base = out.sc_nbr_ids.data();
                const int* off_base = out.sc_nbr_offsets.data();
                const auto* chunks_ptr = &chunk_nbrs;
                dispatch_apply(n_sc_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
                    size_t v_beg = cid * sc_step;
                    if (v_beg < static_cast<size_t>(V) && !(*chunks_ptr)[cid].empty()) {
                        std::memcpy(
                            dst_base + off_base[v_beg],
                            (*chunks_ptr)[cid].data(),
                            (*chunks_ptr)[cid].size() * sizeof(int)
                        );
                    }
                });
            } else if (!chunk_nbrs[0].empty()) {
                std::memcpy(out.sc_nbr_ids.data(), chunk_nbrs[0].data(), chunk_nbrs[0].size() * sizeof(int));
            }
#else
            if (!chunk_nbrs[0].empty()) {
                std::memcpy(out.sc_nbr_ids.data(), chunk_nbrs[0].data(), chunk_nbrs[0].size() * sizeof(int));
            }
#endif
        }
    }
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
        for (const auto& [u, v] : stretch_edges) {
            adj_off[u + 1] += 1;
            adj_off[v + 1] += 1;
        }
        for (int i = 0; i < V; ++i) {
            adj_off[i + 1] += adj_off[i];
        }
        std::vector<int> adj_write = adj_off;
        std::vector<int> adj_nbrs(static_cast<size_t>(adj_off[V]));
        std::vector<float> adj_lens(static_cast<size_t>(adj_off[V]));
        for (size_t e = 0; e < stretch_edges.size(); ++e) {
            int u = stretch_edges[e].first;
            int v = stretch_edges[e].second;
            float wlen = std::abs(stretch_lengths[e]);
            int pu = adj_write[u]++;
            int pv = adj_write[v]++;
            adj_nbrs[pu] = v;
            adj_lens[pu] = wlen;
            adj_nbrs[pv] = u;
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
