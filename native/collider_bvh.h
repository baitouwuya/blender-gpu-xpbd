// SPDX-License-Identifier: GPL-2.0-or-later
// Scale-Invariant Collider Preprocessing & 3-Axis 8-Bin SAH BVH Builder:
//   - Relative UV-Seam Welding
//   - Manifold / Open-Rim / Non-Manifold Edge Diagnostics
//   - Isoperimetric Single-Sided Shell Detection (bit 128)
//   - Scale-Relative Rest-Pose Crevice Self-Occlusion Raycast (bit 64)

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct HostBvh {
    std::vector<int> left;
    std::vector<int> right;
    std::vector<int> parent;
    std::vector<int> tri_idx; // Collider internals store complemented subtree metadata; leaves are nonnegative.
    std::vector<int> tri_to_leaf;
    // Deadlock-free bottom-up level schedule for Vulkan / Metal compute shaders
    std::vector<int> internal_nodes_by_depth;
    std::vector<int> level_offsets;

    static float half_surface_area(const float mn[3], const float mx[3]) {
        float dx = std::max(0.0f, mx[0] - mn[0]);
        float dy = std::max(0.0f, mx[1] - mn[1]);
        float dz = std::max(0.0f, mx[2] - mn[2]);
        return dx * dy + dy * dz + dz * dx;
    }

    int build_recursive(
        std::vector<int>& prims,
        int begin,
        int end,
        int parent_node,
        const std::vector<float>& centroids,
        const std::vector<float>& tri_bmin,
        const std::vector<float>& tri_bmax
    ) {
        int node_id = static_cast<int>(left.size());
        left.push_back(-1);
        right.push_back(-1);
        parent.push_back(parent_node);
        tri_idx.push_back(-1);

        int count = end - begin;
        if (count == 1) {
            int t = prims[begin];
            tri_idx[node_id] = t;
            tri_to_leaf[t] = node_id;
            return node_id;
        }

        float cmin[3] = {1e30f, 1e30f, 1e30f};
        float cmax[3] = {-1e30f, -1e30f, -1e30f};
        for (int i = begin; i < end; ++i) {
            int t = prims[i];
            for (int a = 0; a < 3; ++a) {
                float v = centroids[t * 3 + a];
                cmin[a] = std::min(cmin[a], v);
                cmax[a] = std::max(cmax[a], v);
            }
        }

        // 3-axis 8-bin Surface Area Heuristic (SAH) split search
        constexpr int NUM_BINS = 8;
        int best_axis = -1;
        int best_bin = -1;
        float best_cost = 1e30f;

        if (count >= 4) {
            for (int axis = 0; axis < 3; ++axis) {
                float extent = cmax[axis] - cmin[axis];
                if (extent <= 1e-8f) continue;

                int b_cnt[NUM_BINS] = {};
                float b_mn[NUM_BINS][3];
                float b_mx[NUM_BINS][3];
                for (int b = 0; b < NUM_BINS; ++b) {
                    for (int a = 0; a < 3; ++a) {
                        b_mn[b][a] = 1e30f;
                        b_mx[b][a] = -1e30f;
                    }
                }

                float scale = static_cast<float>(NUM_BINS) / extent;
                for (int i = begin; i < end; ++i) {
                    int t = prims[i];
                    int b = std::clamp(
                        static_cast<int>((centroids[t * 3 + axis] - cmin[axis]) * scale),
                        0,
                        NUM_BINS - 1
                    );
                    b_cnt[b] += 1;
                    for (int a = 0; a < 3; ++a) {
                        b_mn[b][a] = std::min(b_mn[b][a], tri_bmin[t * 3 + a]);
                        b_mx[b][a] = std::max(b_mx[b][a], tri_bmax[t * 3 + a]);
                    }
                }

                float l_area[NUM_BINS - 1], r_area[NUM_BINS - 1];
                int l_cnt[NUM_BINS - 1], r_cnt[NUM_BINS - 1];
                float cur_mn[3] = {1e30f, 1e30f, 1e30f};
                float cur_mx[3] = {-1e30f, -1e30f, -1e30f};
                int acc = 0;
                for (int s = 0; s < NUM_BINS - 1; ++s) {
                    if (b_cnt[s] > 0) {
                        acc += b_cnt[s];
                        for (int a = 0; a < 3; ++a) {
                            cur_mn[a] = std::min(cur_mn[a], b_mn[s][a]);
                            cur_mx[a] = std::max(cur_mx[a], b_mx[s][a]);
                        }
                    }
                    l_cnt[s] = acc;
                    l_area[s] = (acc > 0) ? half_surface_area(cur_mn, cur_mx) : 0.0f;
                }

                cur_mn[0] = cur_mn[1] = cur_mn[2] = 1e30f;
                cur_mx[0] = cur_mx[1] = cur_mx[2] = -1e30f;
                acc = 0;
                for (int s = NUM_BINS - 1; s >= 1; --s) {
                    if (b_cnt[s] > 0) {
                        acc += b_cnt[s];
                        for (int a = 0; a < 3; ++a) {
                            cur_mn[a] = std::min(cur_mn[a], b_mn[s][a]);
                            cur_mx[a] = std::max(cur_mx[a], b_mx[s][a]);
                        }
                    }
                    r_cnt[s - 1] = acc;
                    r_area[s - 1] = (acc > 0) ? half_surface_area(cur_mn, cur_mx) : 0.0f;
                }

                for (int s = 0; s < NUM_BINS - 1; ++s) {
                    if (l_cnt[s] == 0 || r_cnt[s] == 0) continue;
                    float cost = l_area[s] * static_cast<float>(l_cnt[s]) +
                                 r_area[s] * static_cast<float>(r_cnt[s]);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_axis = axis;
                        best_bin = s;
                    }
                }
            }
        }

        int mid = begin + count / 2;
        if (best_axis >= 0) {
            float split_pos = cmin[best_axis] +
                              (cmax[best_axis] - cmin[best_axis]) * (static_cast<float>(best_bin + 1) / static_cast<float>(NUM_BINS));
            auto it = std::partition(
                prims.begin() + begin,
                prims.begin() + end,
                [&](int t) { return centroids[t * 3 + best_axis] < split_pos; }
            );
            int m = static_cast<int>(it - prims.begin());
            if (m > begin && m < end) {
                mid = m;
            } else {
                best_axis = -1;
            }
        }

        if (best_axis < 0) {
            int axis = 0;
            float ext0 = cmax[0] - cmin[0];
            float ext1 = cmax[1] - cmin[1];
            float ext2 = cmax[2] - cmin[2];
            if (ext1 > ext0 && ext1 >= ext2) axis = 1;
            else if (ext2 > ext0 && ext2 > ext1) axis = 2;
            std::nth_element(
                prims.begin() + begin,
                prims.begin() + mid,
                prims.begin() + end,
                [&](int a, int b) { return centroids[a * 3 + axis] < centroids[b * 3 + axis]; }
            );
        }

        int lc = build_recursive(prims, begin, mid, node_id, centroids, tri_bmin, tri_bmax);
        int rc = build_recursive(prims, mid, end, node_id, centroids, tri_bmin, tri_bmax);
        left[node_id] = lc;
        right[node_id] = rc;
        return node_id;
    }

    void build(int num_tris, const int* tris, const float* verts) {
        left.clear();
        right.clear();
        parent.clear();
        tri_idx.clear();
        tri_to_leaf.assign(num_tris, 0);
        internal_nodes_by_depth.clear();
        level_offsets.clear();
        if (num_tris <= 0) return;

        int total_nodes = 2 * num_tris - 1;
        left.reserve(total_nodes);
        right.reserve(total_nodes);
        parent.reserve(total_nodes);
        tri_idx.reserve(total_nodes);

        std::vector<float> centroids(static_cast<size_t>(num_tris) * 3);
        std::vector<float> tri_bmin(static_cast<size_t>(num_tris) * 3);
        std::vector<float> tri_bmax(static_cast<size_t>(num_tris) * 3);
        std::vector<int> prims(num_tris);

        for (int t = 0; t < num_tris; ++t) {
            prims[t] = t;
            int i0 = tris[t * 3 + 0];
            int i1 = tris[t * 3 + 1];
            int i2 = tris[t * 3 + 2];
            for (int a = 0; a < 3; ++a) {
                float v0 = verts[i0 * 3 + a];
                float v1 = verts[i1 * 3 + a];
                float v2 = verts[i2 * 3 + a];
                centroids[t * 3 + a] = (v0 + v1 + v2) * (1.0f / 3.0f);
                tri_bmin[t * 3 + a] = std::min(v0, std::min(v1, v2));
                tri_bmax[t * 3 + a] = std::max(v0, std::max(v1, v2));
            }
        }
        build_recursive(prims, 0, num_tris, -1, centroids, tri_bmin, tri_bmax);

        int nn = static_cast<int>(left.size());
        std::vector<int> depth(nn, 0);
        int max_internal_depth = -1;
        for (int n = 0; n < nn; ++n) {
            if (parent[n] >= 0) {
                depth[n] = depth[parent[n]] + 1;
            }
            if (tri_idx[n] < 0) {
                max_internal_depth = std::max(max_internal_depth, depth[n]);
            }
        }
        if (max_internal_depth >= 0) {
            std::vector<std::vector<int>> buckets(static_cast<size_t>(max_internal_depth + 1));
            for (int n = 0; n < nn; ++n) {
                if (tri_idx[n] < 0) {
                    buckets[depth[n]].push_back(n);
                }
            }
            level_offsets.push_back(0);
            for (int d = max_internal_depth; d >= 0; --d) {
                if (!buckets[d].empty()) {
                    internal_nodes_by_depth.insert(
                        internal_nodes_by_depth.end(), buckets[d].begin(), buckets[d].end()
                    );
                    level_offsets.push_back(static_cast<int>(internal_nodes_by_depth.size()));
                }
            }
        }
    }
};

struct PreparedColliderTopology {
    int num_weld_verts = 0;
    int num_bvh_nodes = 0;
    int num_comps = 0;
    int num_solid_comps = 0; // Prefix of closed solids and open components eligible for signed recovery.
    int open_edges = 0;
    int nonmanifold_edges = 0;
    float max_edge = 0.0f;
    float avg_edge = 0.02f;

    std::vector<int> raw_to_weld;
    std::vector<int> tri_adj;
    std::vector<int> tri_open_mask;
    std::vector<int> component_source_ids; // New CID -> original CID; complement for open topology.
    HostBvh bvh;
};

inline bool prepare_collider_topology(
    int num_coll_verts,
    const float* coll_verts,
    int num_coll_tris,
    const int* coll_tris,
    PreparedColliderTopology& out,
    std::string& out_err
) {
    out = PreparedColliderTopology{};
    if (num_coll_verts <= 0 || num_coll_tris <= 0 || !coll_verts || !coll_tris) {
        return true;
    }
    const size_t total_ct_idx = static_cast<size_t>(num_coll_tris) * 3;
    for (size_t k = 0; k < total_ct_idx; ++k) {
        int v = coll_tris[k];
        if (v < 0 || v >= num_coll_verts) {
            out_err = "Collider triangle vertex index out of bounds [0, num_coll_verts)";
            return false;
        }
    }

    auto raw_dist = [&](int a, int b) -> float {
        float dx = coll_verts[a * 3 + 0] - coll_verts[b * 3 + 0];
        float dy = coll_verts[a * 3 + 1] - coll_verts[b * 3 + 1];
        float dz = coll_verts[a * 3 + 2] - coll_verts[b * 3 + 2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    double edge_sum = 0.0;
    float max_e = 0.0f;
    for (int t = 0; t < num_coll_tris; ++t) {
        int r0 = coll_tris[t * 3 + 0];
        int r1 = coll_tris[t * 3 + 1];
        int r2 = coll_tris[t * 3 + 2];
        float e0 = raw_dist(r0, r1);
        float e1 = raw_dist(r1, r2);
        float e2 = raw_dist(r2, r0);
        edge_sum += static_cast<double>(e0 + e1 + e2);
        max_e = std::max(max_e, std::max(e0, std::max(e1, e2)));
    }
    out.max_edge = max_e;
    out.avg_edge = std::max(1e-5f, static_cast<float>(edge_sum / static_cast<double>(num_coll_tris * 3)));

    // 1. Scale-invariant UV-seam collider welding (~0.4% of average collider edge length)
    float weld_tol = std::max(1e-7f, out.avg_edge * 0.004f);
    float inv_cell = 1.0f / (weld_tol * 2.0f);
    float tol_sq = weld_tol * weld_tol;

    struct CellKey {
        int x, y, z;
        bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            return (static_cast<size_t>(k.x) * 73856093u) ^
                   (static_cast<size_t>(k.y) * 19349663u) ^
                   (static_cast<size_t>(k.z) * 83492791u);
        }
    };
    std::unordered_map<CellKey, std::vector<int>, CellHash> weld_grid;
    weld_grid.reserve(static_cast<size_t>(num_coll_verts));

    out.raw_to_weld.assign(num_coll_verts, 0);
    std::vector<float> weld_pos;
    weld_pos.reserve(static_cast<size_t>(num_coll_verts) * 3);

    for (int i = 0; i < num_coll_verts; ++i) {
        float px = coll_verts[i * 3 + 0];
        float py = coll_verts[i * 3 + 1];
        float pz = coll_verts[i * 3 + 2];
        int cx = static_cast<int>(std::floor(px * inv_cell));
        int cy = static_cast<int>(std::floor(py * inv_cell));
        int cz = static_cast<int>(std::floor(pz * inv_cell));

        int matched = -1;
        for (int dz = -1; dz <= 1 && matched < 0; ++dz) {
            for (int dy = -1; dy <= 1 && matched < 0; ++dy) {
                for (int dx = -1; dx <= 1 && matched < 0; ++dx) {
                    auto it = weld_grid.find(CellKey{cx + dx, cy + dy, cz + dz});
                    if (it == weld_grid.end()) continue;
                    for (int cand : it->second) {
                        float dxv = px - weld_pos[cand * 3 + 0];
                        float dyv = py - weld_pos[cand * 3 + 1];
                        float dzv = pz - weld_pos[cand * 3 + 2];
                        if (dxv * dxv + dyv * dyv + dzv * dzv <= tol_sq) {
                            matched = cand;
                            break;
                        }
                    }
                }
            }
        }

        if (matched >= 0) {
            out.raw_to_weld[i] = matched;
        } else {
            int wid = static_cast<int>(weld_pos.size() / 3);
            out.raw_to_weld[i] = wid;
            weld_pos.push_back(px);
            weld_pos.push_back(py);
            weld_pos.push_back(pz);
            weld_grid[CellKey{cx, cy, cz}].push_back(wid);
        }
    }
    int W_coll = static_cast<int>(weld_pos.size() / 3);
    out.num_weld_verts = W_coll;

    // 2. Build welded collider topology: edge adjacency, open rims & non-manifold edges
    auto pack_edge = [](int a, int b) -> uint64_t {
        uint32_t lo = static_cast<uint32_t>(std::min(a, b));
        uint32_t hi = static_cast<uint32_t>(std::max(a, b));
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };

    struct CollEdgeInfo {
        int t0 = -1;
        int t1 = -1;
        int dir0 = 0;
        int dir1 = 0;
        int count = 0;
    };
    std::unordered_map<uint64_t, CollEdgeInfo> c_edges;
    c_edges.reserve(static_cast<size_t>(num_coll_tris) * 2);

    for (int t = 0; t < num_coll_tris; ++t) {
        int w0 = out.raw_to_weld[coll_tris[t * 3 + 0]];
        int w1 = out.raw_to_weld[coll_tris[t * 3 + 1]];
        int w2 = out.raw_to_weld[coll_tris[t * 3 + 2]];
        if (w0 == w1 || w1 == w2 || w2 == w0) continue;

        int wv[3] = {w0, w1, w2};
        for (int e = 0; e < 3; ++e) {
            int ua = wv[e];
            int ub = wv[(e + 1) % 3];
            int dir = (ua < ub) ? 1 : -1;
            auto& info = c_edges[pack_edge(ua, ub)];
            if (info.count == 0) {
                info.t0 = t;
                info.dir0 = dir;
            } else if (info.count == 1) {
                info.t1 = t;
                info.dir1 = dir;
            }
            info.count += 1;
        }
    }

    std::vector<uint8_t> weld_vert_open(W_coll, 0);
    int open_cnt = 0;
    int nonmanifold_cnt = 0;
    for (const auto& kv : c_edges) {
        int u = static_cast<int>(kv.first >> 32);
        int v = static_cast<int>(kv.first & 0xFFFFFFFFull);
        const auto& info = kv.second;
        bool bad_winding = (info.count == 2 && info.dir0 == info.dir1);
        if (info.count == 1) {
            open_cnt += 1;
            weld_vert_open[u] = 1;
            weld_vert_open[v] = 1;
        } else if (info.count != 2 || bad_winding) {
            nonmanifold_cnt += 1;
            weld_vert_open[u] = 1;
            weld_vert_open[v] = 1;
        }
    }
    out.open_edges = open_cnt;
    out.nonmanifold_edges = nonmanifold_cnt;

    out.tri_adj.assign(static_cast<size_t>(num_coll_tris) * 3, -1);
    out.tri_open_mask.assign(static_cast<size_t>(num_coll_tris), 0);

    for (int t = 0; t < num_coll_tris; ++t) {
        int w0 = out.raw_to_weld[coll_tris[t * 3 + 0]];
        int w1 = out.raw_to_weld[coll_tris[t * 3 + 1]];
        int w2 = out.raw_to_weld[coll_tris[t * 3 + 2]];
        if (w0 == w1 || w1 == w2 || w2 == w0) {
            out.tri_open_mask[t] = 63;
            continue;
        }

        int mask = 0;
        if (weld_vert_open[w0]) mask |= 8;
        if (weld_vert_open[w1]) mask |= 16;
        if (weld_vert_open[w2]) mask |= 32;

        int wv[3] = {w0, w1, w2};
        for (int e = 0; e < 3; ++e) {
            int ua = wv[e];
            int ub = wv[(e + 1) % 3];
            auto it = c_edges.find(pack_edge(ua, ub));
            if (it == c_edges.end()) {
                mask |= (1 << e);
                continue;
            }
            const auto& info = it->second;
            bool manifold_consistent = (info.count == 2 && info.dir0 != info.dir1);
            if (!manifold_consistent) {
                mask |= (1 << e);
                out.tri_adj[t * 3 + e] = -1;
            } else {
                out.tri_adj[t * 3 + e] = (info.t0 == t) ? info.t1 : info.t0;
            }
        }
        out.tri_open_mask[t] = mask;
    }

    // 3. Scale-invariant Isoperimetric Ratio P / sqrt(A) > 3.3 for single-sided open garment shells (bit 128)
    {
        std::vector<uint8_t> visited(num_coll_tris, 0);
        std::vector<int> comp_tris;
        std::vector<int> bfs_q;
        comp_tris.reserve(num_coll_tris);
        bfs_q.reserve(num_coll_tris);

        int next_comp_id = 0;
        for (int start = 0; start < num_coll_tris; ++start) {
            if (visited[start]) continue;
            if (next_comp_id > 0x007FFFFF) {
                out_err = "Collider component count exceeds the triangle-mask index capacity";
                return false;
            }
            int cur_comp_id = next_comp_id++;
            comp_tris.clear();
            bfs_q.clear();
            visited[start] = 1;
            bfs_q.push_back(start);

            double comp_area = 0.0;
            double comp_open_perim = 0.0;

            size_t head = 0;
            while (head < bfs_q.size()) {
                int u = bfs_q[head++];
                comp_tris.push_back(u);

                int i0 = coll_tris[u * 3 + 0];
                int i1 = coll_tris[u * 3 + 1];
                int i2 = coll_tris[u * 3 + 2];
                float ax = coll_verts[i0 * 3 + 0], ay = coll_verts[i0 * 3 + 1], az = coll_verts[i0 * 3 + 2];
                float bx = coll_verts[i1 * 3 + 0], by = coll_verts[i1 * 3 + 1], bz = coll_verts[i1 * 3 + 2];
                float cx = coll_verts[i2 * 3 + 0], cy = coll_verts[i2 * 3 + 1], cz = coll_verts[i2 * 3 + 2];

                float abx = bx - ax, aby = by - ay, abz = bz - az;
                float acx = cx - ax, acy = cy - ay, acz = cz - az;
                float nx = aby * acz - abz * acy;
                float ny = abz * acx - abx * acz;
                float nz = abx * acy - aby * acx;
                comp_area += 0.5 * std::sqrt(static_cast<double>(nx * nx + ny * ny + nz * nz));

                int rv[3] = {i0, i1, i2};
                for (int e = 0; e < 3; ++e) {
                    int nb = out.tri_adj[u * 3 + e];
                    if (nb < 0) {
                        comp_open_perim += static_cast<double>(raw_dist(rv[e], rv[(e + 1) % 3]));
                    } else if (!visited[nb]) {
                        visited[nb] = 1;
                        bfs_q.push_back(nb);
                    }
                }
            }

            bool is_thin = (comp_area > 1e-12 && (comp_open_perim / std::sqrt(comp_area)) > 3.3);
            int comp_bits = (cur_comp_id << 8) | (is_thin ? 128 : 0);
            for (int t_idx : comp_tris) {
                out.tri_open_mask[t_idx] |= comp_bits;
            }
        }
        out.num_comps = next_comp_id;
    }

    // 4. Build 3-axis 8-bin SAH BVH
    out.bvh.build(num_coll_tris, coll_tris, coll_verts);
    out.num_bvh_nodes = static_cast<int>(out.bvh.left.size());

    // 5. Scale-relative rest-pose crevice self-occlusion raycast (bit 64)
    if (out.num_bvh_nodes > 0) {
        std::vector<float> h_bmin(static_cast<size_t>(out.num_bvh_nodes) * 3, 0.0f);
        std::vector<float> h_bmax(static_cast<size_t>(out.num_bvh_nodes) * 3, 0.0f);
        auto compute_bounds = [&](auto& self_fn, int node) -> void {
            int tri = out.bvh.tri_idx[node];
            if (tri >= 0) {
                int i0 = coll_tris[tri * 3 + 0];
                int i1 = coll_tris[tri * 3 + 1];
                int i2 = coll_tris[tri * 3 + 2];
                for (int a = 0; a < 3; ++a) {
                    float v0 = coll_verts[i0 * 3 + a];
                    float v1 = coll_verts[i1 * 3 + a];
                    float v2 = coll_verts[i2 * 3 + a];
                    h_bmin[node * 3 + a] = std::min(v0, std::min(v1, v2));
                    h_bmax[node * 3 + a] = std::max(v0, std::max(v1, v2));
                }
            } else {
                int lc = out.bvh.left[node];
                int rc = out.bvh.right[node];
                self_fn(self_fn, lc);
                self_fn(self_fn, rc);
                for (int a = 0; a < 3; ++a) {
                    h_bmin[node * 3 + a] = std::min(h_bmin[lc * 3 + a], h_bmin[rc * 3 + a]);
                    h_bmax[node * 3 + a] = std::max(h_bmax[lc * 3 + a], h_bmax[rc * 3 + a]);
                }
            }
        };
        compute_bounds(compute_bounds, 0);

        float occl_max_t = out.avg_edge * 0.75f;
        float ray_eps = out.avg_edge * 0.008f;
        float hit_min_t = out.avg_edge * 0.004f;
        int stack[64];

        for (int t = 0; t < num_coll_tris; ++t) {
            int i0 = coll_tris[t * 3 + 0];
            int i1 = coll_tris[t * 3 + 1];
            int i2 = coll_tris[t * 3 + 2];
            float ax = coll_verts[i0 * 3 + 0], ay = coll_verts[i0 * 3 + 1], az = coll_verts[i0 * 3 + 2];
            float bx = coll_verts[i1 * 3 + 0], by = coll_verts[i1 * 3 + 1], bz = coll_verts[i1 * 3 + 2];
            float cx = coll_verts[i2 * 3 + 0], cy = coll_verts[i2 * 3 + 1], cz = coll_verts[i2 * 3 + 2];

            float abx = bx - ax, aby = by - ay, abz = bz - az;
            float acx = cx - ax, acy = cy - ay, acz = cz - az;
            float nx = aby * acz - abz * acy;
            float ny = abz * acx - abx * acz;
            float nz = abx * acy - aby * acx;
            float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nlen < 1e-12f) {
                out.tri_open_mask[t] |= 64;
                continue;
            }
            nx /= nlen; ny /= nlen; nz /= nlen;

            float ox = (ax + bx + cx) * (1.0f / 3.0f) + ray_eps * nx;
            float oy = (ay + by + cy) * (1.0f / 3.0f) + ray_eps * ny;
            float oz = (az + bz + cz) * (1.0f / 3.0f) + ray_eps * nz;
            float ex = ox + occl_max_t * nx;
            float ey = oy + occl_max_t * ny;
            float ez = oz + occl_max_t * nz;
            float sminx = std::min(ox, ex), smaxx = std::max(ox, ex);
            float sminy = std::min(oy, ey), smaxy = std::max(oy, ey);
            float sminz = std::min(oz, ez), smaxz = std::max(oz, ez);

            bool occluded = false;
            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                int node = stack[--sp];
                if (smaxx < h_bmin[node * 3 + 0] || sminx > h_bmax[node * 3 + 0] ||
                    smaxy < h_bmin[node * 3 + 1] || sminy > h_bmax[node * 3 + 1] ||
                    smaxz < h_bmin[node * 3 + 2] || sminz > h_bmax[node * 3 + 2]) {
                    continue;
                }
                int cand = out.bvh.tri_idx[node];
                if (cand >= 0) {
                    if (cand == t || (out.tri_open_mask[cand] >> 8) != (out.tri_open_mask[t] >> 8)) continue;
                    int k0 = coll_tris[cand * 3 + 0];
                    int k1 = coll_tris[cand * 3 + 1];
                    int k2 = coll_tris[cand * 3 + 2];
                    float v0x = coll_verts[k0 * 3 + 0], v0y = coll_verts[k0 * 3 + 1], v0z = coll_verts[k0 * 3 + 2];
                    float e1x = coll_verts[k1 * 3 + 0] - v0x, e1y = coll_verts[k1 * 3 + 1] - v0y, e1z = coll_verts[k1 * 3 + 2] - v0z;
                    float e2x = coll_verts[k2 * 3 + 0] - v0x, e2y = coll_verts[k2 * 3 + 1] - v0y, e2z = coll_verts[k2 * 3 + 2] - v0z;
                    float hx = ny * e2z - nz * e2y;
                    float hy = nz * e2x - nx * e2z;
                    float hz = nx * e2y - ny * e2x;
                    float det = e1x * hx + e1y * hy + e1z * hz;
                    if (std::fabs(det) < 1e-10f) continue;
                    float inv_det = 1.0f / det;
                    float sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
                    float u_hit = inv_det * (sx * hx + sy * hy + sz * hz);
                    if (u_hit < 0.0f || u_hit > 1.0f) continue;
                    float qx = sy * e1z - sz * e1y;
                    float qy = sz * e1x - sx * e1z;
                    float qz = sx * e1y - sy * e1x;
                    float v_hit = inv_det * (nx * qx + ny * qy + nz * qz);
                    if (v_hit < 0.0f || u_hit + v_hit > 1.0f) continue;
                    float t_hit = inv_det * (e2x * qx + e2y * qy + e2z * qz);
                    if (t_hit > hit_min_t && t_hit < occl_max_t) {
                        occluded = true;
                        break;
                    }
                } else {
                    if (sp < 62) {
                        stack[sp++] = out.bvh.left[node];
                        stack[sp++] = out.bvh.right[node];
                    }
                }
            }
            if (occluded) {
                out.tri_open_mask[t] |= 64;
            }
        }
    }
    // Bit 64 is per face, not per component. Keep closed components eligible
    // for strand embedding even at creases, and keep signed recovery on open
    // non-thin components that still have an eligible face.
    std::vector<uint8_t> flags(out.num_comps, 0);
    for (int mask : out.tri_open_mask) {
        auto& f = flags[mask >> 8];
        if (mask & 7) f |= 1;
        if ((mask & 192) == 0) f |= 2;
    }
    std::vector<int> remap(out.num_comps);
    out.component_source_ids.reserve(out.num_comps);
    auto append_component = [&](int cid) {
        remap[cid] = static_cast<int>(out.component_source_ids.size());
        out.component_source_ids.push_back((flags[cid] & 1) ? ~cid : cid);
    };
    for (int cid = 0; cid < out.num_comps; ++cid) {
        if ((flags[cid] & 1) == 0) append_component(cid);
    }
    for (int cid = 0; cid < out.num_comps; ++cid) {
        if (flags[cid] == 3) append_component(cid);
    }
    out.num_solid_comps = static_cast<int>(out.component_source_ids.size());
    for (int cid = 0; cid < out.num_comps; ++cid) {
        if (flags[cid] == 1) append_component(cid);
    }
    for (int& mask : out.tri_open_mask) mask = (mask & 255) | (remap[mask >> 8] << 8);

    // Bit 30 tags an exact component ID (bits 0..26) and three subtree flags.
    // Untagged payloads use bits 0..29 as a no-false-negative query filter.
    // Keep this encoding in sync with the CUDA and GLSL traversals.
    static_assert(sizeof(int) == sizeof(uint32_t));
    constexpr uint32_t homogeneous = 1u << 30;
    constexpr uint32_t query_eligible = 1u << 29;
    constexpr uint32_t any_non_solid = 1u << 28;
    constexpr uint32_t any_solid = 1u << 27;
    constexpr uint32_t cid_mask = (1u << 27) - 1u;
    auto child_payload = [&](int node) -> uint32_t {
        const int tri = out.bvh.tri_idx[node];
        if (tri < 0) return static_cast<uint32_t>(~tri);
        const int mask = out.tri_open_mask[tri], cid = mask >> 8;
        const bool solid = (mask & 192) == 0;
        // Only closed strand hosts can query non-solid faces in the recovery prefix.
        const bool eligible = cid < out.num_solid_comps && (solid || out.component_source_ids[cid] >= 0);
        return homogeneous | static_cast<uint32_t>(cid) | (solid ? any_solid : any_non_solid) |
               (eligible ? query_eligible : 0u);
    };
    auto query_bits = [](uint32_t payload) {
        if ((payload & homogeneous) == 0u) return payload;
        return (payload & query_eligible) != 0u ? 1u << ((payload & cid_mask) % 30u) : 0u;
    };
    // Preorder puts both children after their parent.
    for (int node = out.num_bvh_nodes - 1; node >= 0; --node) {
        if (out.bvh.tri_idx[node] < 0) {
            const uint32_t l = child_payload(out.bvh.left[node]);
            const uint32_t r = child_payload(out.bvh.right[node]);
            const uint32_t payload = ((l & r & homogeneous) != 0u && ((l ^ r) & cid_mask) == 0u)
                ? (l | r) : (query_bits(l) | query_bits(r));
            out.bvh.tri_idx[node] = ~static_cast<int>(payload);
        }
    }
    return true;
}
