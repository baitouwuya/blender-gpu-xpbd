// SPDX-License-Identifier: GPL-2.0-or-later
// Shared multi-collider Dynamic SAH BVH used by Cloth, Hair, Fluid and Rigid.
#pragma once

#include "pools.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xpbd::core {

struct SharedBvhColliderInput {
    XpbdEntityId entity_id = 0;
    uint32_t flags = XPBD_COLLIDER_FLAG_STATIC;
    float margin = 0.0f;
    float friction = 0.0f;
    std::vector<float> vertices_xyz;
    std::vector<uint32_t> triangle_indices;
};

struct SharedBvhColliderMeta {
    XpbdEntityId entity_id = 0;
    uint32_t flags = XPBD_COLLIDER_FLAG_STATIC;
    uint32_t vertex_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t triangle_offset = 0;
    uint32_t triangle_count = 0;
    float margin = 0.0f;
    float friction = 0.0f;
};

// GPU-facing storage is deliberately split into Float4/Uint4 arrays. This
// keeps Metal packed loads, SPIR-V std430 and CUDA vector loads identical.
struct SharedBvhGpuBuffers {
    rhi::RhiBuffer bounds{};             // Float4 min/max per node
    rhi::RhiBuffer topology{};           // Uint4(left, right, tri, collider)
    rhi::RhiBuffer triangles{};          // Uint4(v0, v1, v2, collider)
    rhi::RhiBuffer vertices{};           // Float4 xyz + 1
    rhi::RhiBuffer previous_vertices{};  // Float4 xyz + 1
    rhi::RhiBuffer surface_velocity{};   // Float4 xyz + 0
    rhi::RhiBuffer collider_props{};     // Float4(margin, friction, flags, 0)
    rhi::RhiBuffer triangle_open_masks{};// uint32_t per triangle
    rhi::RhiBuffer pseudo_normals{};      // Float4 per welded collider vertex
    rhi::RhiBuffer previous_normals{};    // Float4 at the last completed frame
    rhi::RhiBuffer component_host_masks{};// uint32_t per triangle
    rhi::RhiBuffer level_nodes{};        // uint32_t internal nodes, bottom-up
};

class DynamicSAHBVH {
public:
    static constexpr uint32_t BIN_COUNT = 8u;

    std::vector<SharedBvhColliderMeta> colliders;
    std::vector<Float4> vertices;
    std::vector<Float4> previous_vertices;
    std::vector<Float4> surface_velocity;
    std::vector<Uint4> triangles;
    std::vector<Float4> node_bounds;
    std::vector<Uint4> node_topology;
    std::vector<uint32_t> internal_nodes_by_depth;
    std::vector<uint32_t> level_offsets;
    std::vector<uint32_t> triangle_open_masks;
    std::vector<Float4> pseudo_normals;
    std::vector<Float4> previous_normals;
    std::vector<uint32_t> component_host_masks;
    SharedBvhGpuBuffers gpu{};

    void release(rhi::RhiDevice* dev) {
        if (!dev) return;
        dev->destroy_buffer(gpu.bounds);
        dev->destroy_buffer(gpu.topology);
        dev->destroy_buffer(gpu.triangles);
        dev->destroy_buffer(gpu.vertices);
        dev->destroy_buffer(gpu.previous_vertices);
        dev->destroy_buffer(gpu.surface_velocity);
        dev->destroy_buffer(gpu.collider_props);
        dev->destroy_buffer(gpu.triangle_open_masks);
        dev->destroy_buffer(gpu.pseudo_normals);
        dev->destroy_buffer(gpu.previous_normals);
        dev->destroy_buffer(gpu.component_host_masks);
        dev->destroy_buffer(gpu.level_nodes);
        *this = DynamicSAHBVH{};
    }

    bool empty() const { return triangles.empty() || node_topology.empty(); }
    uint32_t node_count() const { return static_cast<uint32_t>(node_topology.size()); }
    uint32_t triangle_count() const { return static_cast<uint32_t>(triangles.size()); }

    static float half_surface_area(const Float4& mn, const Float4& mx) {
        const float dx = std::max(0.0f, mx.x - mn.x);
        const float dy = std::max(0.0f, mx.y - mn.y);
        const float dz = std::max(0.0f, mx.z - mn.z);
        return dx * dy + dy * dz + dz * dx;
    }

    bool build(const std::vector<SharedBvhColliderInput>& inputs, std::string& err) {
        clear_host();
        for (const SharedBvhColliderInput& input : inputs) {
            if (input.entity_id == 0) {
                err = "DynamicSAHBVH collider entity id must be non-zero";
                return false;
            }
            if (input.vertices_xyz.size() % 3u != 0u) {
                err = "DynamicSAHBVH vertices must be xyz packed";
                return false;
            }
            const uint32_t vertex_offset = static_cast<uint32_t>(vertices.size());
            const uint32_t vertex_count = static_cast<uint32_t>(input.vertices_xyz.size() / 3u);
            std::vector<uint32_t> local_tris = input.triangle_indices;
            if (local_tris.empty()) {
                if (vertex_count % 3u != 0u) {
                    err = "Legacy mesh collider requires a triangle-list vertex count";
                    return false;
                }
                local_tris.resize(vertex_count);
                std::iota(local_tris.begin(), local_tris.end(), 0u);
            }
            if (local_tris.size() % 3u != 0u) {
                err = "DynamicSAHBVH triangle indices must be triplets";
                return false;
            }
            for (uint32_t index : local_tris) {
                if (index >= vertex_count) {
                    err = "DynamicSAHBVH triangle index out of bounds";
                    return false;
                }
            }

            SharedBvhColliderMeta meta{};
            meta.entity_id = input.entity_id;
            meta.flags = input.flags;
            meta.vertex_offset = vertex_offset;
            meta.vertex_count = vertex_count;
            meta.triangle_offset = static_cast<uint32_t>(triangles.size());
            meta.triangle_count = static_cast<uint32_t>(local_tris.size() / 3u);
            meta.margin = std::max(0.0f, input.margin);
            meta.friction = std::max(0.0f, input.friction);
            colliders.push_back(meta);

            for (uint32_t v = 0; v < vertex_count; ++v) {
                const float* p = input.vertices_xyz.data() + static_cast<size_t>(v) * 3u;
                vertices.push_back(Float4{p[0], p[1], p[2], 1.0f});
                previous_vertices.push_back(Float4{p[0], p[1], p[2], 1.0f});
                surface_velocity.push_back(Float4{});
            }
            const uint32_t collider_index = static_cast<uint32_t>(colliders.size() - 1u);
            for (size_t t = 0; t < local_tris.size(); t += 3u) {
                triangles.push_back(Uint4{
                    vertex_offset + local_tris[t + 0u],
                    vertex_offset + local_tris[t + 1u],
                    vertex_offset + local_tris[t + 2u],
                    collider_index,
                });
            }
        }
        if (triangles.empty()) return true;
        build_triangle_metadata();
        update_pseudo_normals();
        previous_normals = pseudo_normals;
        build_sah_tree();
        return true;
    }

    bool update_collider_vertices(XpbdEntityId entity_id, const float* xyz, uint32_t vertex_count, float dt, std::string& err) {
        auto it = std::find_if(colliders.begin(), colliders.end(), [&](const SharedBvhColliderMeta& m) {
            return m.entity_id == entity_id;
        });
        if (it == colliders.end()) {
            err = "DynamicSAHBVH collider not found";
            return false;
        }
        if (vertex_count != it->vertex_count || (vertex_count > 0 && !xyz)) {
            err = "DynamicSAHBVH collider vertex count mismatch";
            return false;
        }
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const size_t global = static_cast<size_t>(it->vertex_offset) + i;
            const float* p = xyz + static_cast<size_t>(i) * 3u;
            vertices[global] = Float4{p[0], p[1], p[2], 1.0f};
            const float inv_dt = dt > 0.0f ? 1.0f / dt : 0.0f;
            surface_velocity[global] = Float4{
                (vertices[global].x - previous_vertices[global].x) * inv_dt,
                (vertices[global].y - previous_vertices[global].y) * inv_dt,
                (vertices[global].z - previous_vertices[global].z) * inv_dt,
                0.0f,
            };
        }
        pose_updated_ = true;
        host_geometry_dirty_ = true;
        return true;
    }

    void finish_frame() {
        if (!pose_updated_) return;
        // A later frame without an animation update uses a stationary collider.
        // The swept tree is still conservative until the next pose update.
        previous_vertices = vertices;
        previous_normals = pseudo_normals;
        std::fill(surface_velocity.begin(), surface_velocity.end(), Float4{});
        pose_updated_ = false;
        host_geometry_dirty_ = true;
    }

    bool upload(rhi::RhiDevice& dev, std::string& err) {
        if (empty()) return true;
        if (!host_geometry_dirty_ && gpu.bounds.valid()) return true;
        if (pose_updated_) {
            update_pseudo_normals();
            refit_host_bounds();
            host_refit_pending_ = true;
        }
        const size_t bounds_bytes = node_bounds.size() * sizeof(Float4);
        const size_t topology_bytes = node_topology.size() * sizeof(Uint4);
        const size_t tri_bytes = triangles.size() * sizeof(Uint4);
        const size_t vert_bytes = vertices.size() * sizeof(Float4);
        const size_t prop_bytes = colliders.size() * sizeof(Float4);
        const size_t open_bytes = triangle_open_masks.size() * sizeof(uint32_t);
        const size_t normal_bytes = pseudo_normals.size() * sizeof(Float4);
        const size_t component_bytes = component_host_masks.size() * sizeof(uint32_t);
        const size_t level_bytes = internal_nodes_by_depth.size() * sizeof(uint32_t);
        if (!replace_buffer(dev, gpu.bounds, bounds_bytes, "SharedSAHBVH.bounds", err) ||
            !replace_buffer(dev, gpu.topology, topology_bytes, "SharedSAHBVH.topology", err) ||
            !replace_buffer(dev, gpu.triangles, tri_bytes, "SharedSAHBVH.triangles", err) ||
            !replace_buffer(dev, gpu.vertices, vert_bytes, "SharedSAHBVH.vertices", err) ||
            !replace_buffer(dev, gpu.previous_vertices, vert_bytes, "SharedSAHBVH.previous_vertices", err) ||
            !replace_buffer(dev, gpu.surface_velocity, vert_bytes, "SharedSAHBVH.surface_velocity", err) ||
            !replace_buffer(dev, gpu.collider_props, prop_bytes, "SharedSAHBVH.collider_props", err) ||
            !replace_buffer(dev, gpu.triangle_open_masks, open_bytes, "SharedSAHBVH.triangle_open_masks", err) ||
            !replace_buffer(dev, gpu.pseudo_normals, normal_bytes, "SharedSAHBVH.pseudo_normals", err) ||
            !replace_buffer(dev, gpu.previous_normals, normal_bytes, "SharedSAHBVH.previous_normals", err) ||
            !replace_buffer(dev, gpu.component_host_masks, component_bytes, "SharedSAHBVH.component_host_masks", err) ||
            !replace_buffer(dev, gpu.level_nodes, level_bytes, "SharedSAHBVH.level_nodes", err)) {
            return false;
        }
        std::vector<Float4> props;
        props.reserve(colliders.size());
        for (const auto& c : colliders) {
            float flags_as_float = 0.0f;
            std::memcpy(&flags_as_float, &c.flags, sizeof(flags_as_float));
            props.push_back(Float4{c.margin, c.friction, flags_as_float, 0.0f});
        }
        const bool uploaded = dev.upload_buffer(gpu.bounds, 0, node_bounds.data(), bounds_bytes, err) &&
               dev.upload_buffer(gpu.topology, 0, node_topology.data(), topology_bytes, err) &&
               dev.upload_buffer(gpu.triangles, 0, triangles.data(), tri_bytes, err) &&
               dev.upload_buffer(gpu.vertices, 0, vertices.data(), vert_bytes, err) &&
               dev.upload_buffer(gpu.previous_vertices, 0, previous_vertices.data(), vert_bytes, err) &&
               dev.upload_buffer(gpu.surface_velocity, 0, surface_velocity.data(), vert_bytes, err) &&
               dev.upload_buffer(gpu.collider_props, 0, props.data(), prop_bytes, err) &&
               dev.upload_buffer(gpu.triangle_open_masks, 0, triangle_open_masks.data(), open_bytes, err) &&
               dev.upload_buffer(gpu.pseudo_normals, 0, pseudo_normals.data(), normal_bytes, err) &&
               dev.upload_buffer(gpu.previous_normals, 0, previous_normals.data(), normal_bytes, err) &&
               dev.upload_buffer(gpu.component_host_masks, 0, component_host_masks.data(), component_bytes, err) &&
               dev.upload_buffer(gpu.level_nodes, 0, internal_nodes_by_depth.data(), level_bytes, err);
        if (uploaded) host_geometry_dirty_ = false;
        return uploaded;
    }

    bool refit_gpu(rhi::RhiCommandBatch& batch, const rhi::RhiPipeline& pipeline, std::string& err) {
        if (!host_refit_pending_ || level_offsets.size() < 2u) return true;
        struct Params {
            uint32_t level_offset;
            uint32_t level_count;
            uint32_t vertex_count;
            uint32_t reserved;
        };
        static_assert(sizeof(Params) == 16);
        const rhi::RhiBuffer buffers[3] = {gpu.level_nodes, gpu.topology, gpu.bounds};
        for (size_t level = 0; level + 1u < level_offsets.size(); ++level) {
            const uint32_t begin = level_offsets[level];
            const uint32_t count = level_offsets[level + 1u] - begin;
            if (count == 0u) continue;
            Params params{begin, count, static_cast<uint32_t>(vertices.size()), 0u};
            if (!batch.dispatch(pipeline, count, buffers, 3u, &params, sizeof(params), err)) return false;
            batch.barrier();
        }
        host_refit_pending_ = false;
        return true;
    }

    void refit_host_bounds() {
        if (node_topology.empty()) return;
        for (size_t node = 0; node < node_topology.size(); ++node) {
            const Uint4 top = node_topology[node];
            if (top.z != 0xFFFFFFFFu) {
                const Uint4 tri = triangles[top.z];
                const Float4& a = vertices[tri.x];
                const Float4& b = vertices[tri.y];
                const Float4& c = vertices[tri.z];
                const Float4& pa = previous_vertices[tri.x];
                const Float4& pb = previous_vertices[tri.y];
                const Float4& pc = previous_vertices[tri.z];
                const float margin = tri.w < colliders.size() ? colliders[tri.w].margin : 0.0f;
                node_bounds[node * 2u + 0u] = Float4{
                    std::min({a.x, b.x, c.x, pa.x, pb.x, pc.x}) - margin,
                    std::min({a.y, b.y, c.y, pa.y, pb.y, pc.y}) - margin,
                    std::min({a.z, b.z, c.z, pa.z, pb.z, pc.z}) - margin, 0.0f,
                };
                node_bounds[node * 2u + 1u] = Float4{
                    std::max({a.x, b.x, c.x, pa.x, pb.x, pc.x}) + margin,
                    std::max({a.y, b.y, c.y, pa.y, pb.y, pc.y}) + margin,
                    std::max({a.z, b.z, c.z, pa.z, pb.z, pc.z}) + margin, 0.0f,
                };
            }
        }
        for (uint32_t node : internal_nodes_by_depth) {
            const Uint4 top = node_topology[node];
            const Float4& lmn = node_bounds[top.x * 2u + 0u];
            const Float4& rmn = node_bounds[top.y * 2u + 0u];
            const Float4& lmx = node_bounds[top.x * 2u + 1u];
            const Float4& rmx = node_bounds[top.y * 2u + 1u];
            node_bounds[node * 2u + 0u] = Float4{
                std::min(lmn.x, rmn.x), std::min(lmn.y, rmn.y), std::min(lmn.z, rmn.z), 0.0f,
            };
            node_bounds[node * 2u + 1u] = Float4{
                std::max(lmx.x, rmx.x), std::max(lmx.y, rmx.y), std::max(lmx.z, rmx.z), 0.0f,
            };
        }
    }

private:
    std::vector<int32_t> parents_;
    bool host_geometry_dirty_ = true;
    bool host_refit_pending_ = false;
    bool pose_updated_ = false;

    void clear_host() {
        colliders.clear();
        vertices.clear();
        previous_vertices.clear();
        surface_velocity.clear();
        triangles.clear();
        node_bounds.clear();
        node_topology.clear();
        internal_nodes_by_depth.clear();
        level_offsets.clear();
        triangle_open_masks.clear();
        pseudo_normals.clear();
        previous_normals.clear();
        pose_updated_ = false;
        component_host_masks.clear();
        parents_.clear();
        host_geometry_dirty_ = true;
        host_refit_pending_ = false;
    }

    static Float4 normalize3(const Float4& a) {
        const float l2 = a.x * a.x + a.y * a.y + a.z * a.z;
        if (l2 <= 1e-20f) return Float4{0.0f, 0.0f, 1.0f, 0.0f};
        const float inv = 1.0f / std::sqrt(l2);
        return Float4{a.x * inv, a.y * inv, a.z * inv, 0.0f};
    }

    static Float4 sub3(const Float4& a, const Float4& b) {
        return Float4{a.x - b.x, a.y - b.y, a.z - b.z, 0.0f};
    }

    static Float4 cross3(const Float4& a, const Float4& b) {
        return Float4{
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
            0.0f,
        };
    }

    static float dot3(const Float4& a, const Float4& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    static float angle_between(const Float4& a, const Float4& b) {
        const Float4 na = normalize3(a);
        const Float4 nb = normalize3(b);
        return std::acos(std::clamp(dot3(na, nb), -1.0f, 1.0f));
    }

    void update_pseudo_normals() {
        pseudo_normals.assign(vertices.size(), Float4{});
        for (const Uint4& tri : triangles) {
            const Float4 a = vertices[tri.x];
            const Float4 b = vertices[tri.y];
            const Float4 c = vertices[tri.z];
            const Float4 ab = sub3(b, a);
            const Float4 ac = sub3(c, a);
            const Float4 bc = sub3(c, b);
            const Float4 normal = normalize3(cross3(ab, ac));
            const float aa = angle_between(ab, ac);
            const float ab_angle = angle_between(Float4{-ab.x, -ab.y, -ab.z, 0.0f}, bc);
            const float ac_angle = std::max(0.0f, 3.14159265358979323846f - aa - ab_angle);
            for (auto [v, weight] : std::array<std::pair<uint32_t, float>, 3>{
                     std::pair<uint32_t, float>{tri.x, aa},
                     std::pair<uint32_t, float>{tri.y, ab_angle},
                     std::pair<uint32_t, float>{tri.z, ac_angle}}) {
                pseudo_normals[v].x += normal.x * weight;
                pseudo_normals[v].y += normal.y * weight;
                pseudo_normals[v].z += normal.z * weight;
            }
        }
        for (Float4& normal : pseudo_normals) normal = normalize3(normal);
    }

    void build_triangle_metadata() {
        triangle_open_masks.assign(triangles.size(), 0u);
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> edges;
        edges.reserve(triangles.size() * 3u);
        auto edge_key = [](uint32_t a, uint32_t b) {
            if (a > b) std::swap(a, b);
            return (static_cast<uint64_t>(a) << 32u) | b;
        };
        for (uint32_t t = 0; t < triangles.size(); ++t) {
            const Uint4 tri = triangles[t];
            edges[edge_key(tri.x, tri.y)].push_back({t, 1u});
            edges[edge_key(tri.y, tri.z)].push_back({t, 2u});
            edges[edge_key(tri.z, tri.x)].push_back({t, 4u});
        }
        std::vector<std::vector<uint32_t>> adjacency(triangles.size());
        for (const auto& [key, uses] : edges) {
            (void)key;
            if (uses.size() == 1u) {
                triangle_open_masks[uses[0].first] |= uses[0].second;
            } else if (uses.size() == 2u) {
                adjacency[uses[0].first].push_back(uses[1].first);
                adjacency[uses[1].first].push_back(uses[0].first);
            } else if (uses.size() > 2u) {
                for (const auto& use : uses) triangle_open_masks[use.first] |= 8u;
            }
        }

        // A component with an open or non-manifold edge cannot certify an
        // interior. Store one conservative closed-component bit per triangle;
        // the shader uses it to orient signed contact normals consistently.
        component_host_masks.assign(triangles.size(), 0u);
        std::vector<uint8_t> visited(triangles.size(), 0u);
        std::vector<uint32_t> stack;
        for (uint32_t seed = 0; seed < triangles.size(); ++seed) {
            if (visited[seed]) continue;
            stack.clear();
            stack.push_back(seed);
            visited[seed] = 1u;
            std::vector<uint32_t> component;
            bool closed = true;
            double signed_volume6 = 0.0;
            const Float4 origin = vertices[triangles[seed].x];
            while (!stack.empty()) {
                const uint32_t t = stack.back();
                stack.pop_back();
                component.push_back(t);
                const Uint4 tri = triangles[t];
                signed_volume6 += dot3(sub3(vertices[tri.x], origin),
                                      cross3(sub3(vertices[tri.y], origin), sub3(vertices[tri.z], origin)));
                if ((triangle_open_masks[t] & 15u) != 0u) closed = false;
                for (uint32_t next : adjacency[t]) {
                    if (!visited[next]) {
                        visited[next] = 1u;
                        stack.push_back(next);
                    }
                }
            }
            for (uint32_t t : component) {
                component_host_masks[t] = closed ? (signed_volume6 < 0.0 ? 3u : 1u) : 0u;
                if (triangles[t].w < colliders.size() && (colliders[triangles[t].w].flags & XPBD_COLLIDER_FLAG_THIN_SHELL) != 0u) {
                    triangle_open_masks[t] |= 128u;
                }
            }
        }
    }

    int build_node(std::vector<uint32_t>& primitive_ids, int begin, int end, int parent) {
        const int node = static_cast<int>(node_topology.size());
        node_topology.push_back(Uint4{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u});
        node_bounds.push_back(Float4{1e30f, 1e30f, 1e30f, 0.0f});
        node_bounds.push_back(Float4{-1e30f, -1e30f, -1e30f, 0.0f});
        parents_.push_back(parent);
        const int count = end - begin;
        if (count == 1) {
            const uint32_t tri_id = primitive_ids[begin];
            const Uint4 tri = triangles[tri_id];
            node_topology[node] = Uint4{0xFFFFFFFFu, 0xFFFFFFFFu, tri_id, tri.w};
            const float margin = tri.w < colliders.size() ? colliders[tri.w].margin : 0.0f;
            const Float4& a = vertices[tri.x];
            const Float4& b = vertices[tri.y];
            const Float4& c = vertices[tri.z];
            node_bounds[node * 2u + 0u] = Float4{
                std::min({a.x, b.x, c.x}) - margin, std::min({a.y, b.y, c.y}) - margin, std::min({a.z, b.z, c.z}) - margin, 0.0f,
            };
            node_bounds[node * 2u + 1u] = Float4{
                std::max({a.x, b.x, c.x}) + margin, std::max({a.y, b.y, c.y}) + margin, std::max({a.z, b.z, c.z}) + margin, 0.0f,
            };
            return node;
        }

        Float4 cmin{1e30f, 1e30f, 1e30f, 0.0f};
        Float4 cmax{-1e30f, -1e30f, -1e30f, 0.0f};
        std::vector<Float4> centroids(triangles.size());
        for (int i = begin; i < end; ++i) {
            const Uint4 tri = triangles[primitive_ids[i]];
            const Float4& a = vertices[tri.x];
            const Float4& b = vertices[tri.y];
            const Float4& c = vertices[tri.z];
            centroids[primitive_ids[i]] = Float4{
                (a.x + b.x + c.x) / 3.0f,
                (a.y + b.y + c.y) / 3.0f,
                (a.z + b.z + c.z) / 3.0f,
                0.0f,
            };
            cmin.x = std::min(cmin.x, centroids[primitive_ids[i]].x);
            cmin.y = std::min(cmin.y, centroids[primitive_ids[i]].y);
            cmin.z = std::min(cmin.z, centroids[primitive_ids[i]].z);
            cmax.x = std::max(cmax.x, centroids[primitive_ids[i]].x);
            cmax.y = std::max(cmax.y, centroids[primitive_ids[i]].y);
            cmax.z = std::max(cmax.z, centroids[primitive_ids[i]].z);
        }
        int best_axis = -1;
        int best_bin = -1;
        float best_cost = std::numeric_limits<float>::max();
        for (int axis = 0; axis < 3; ++axis) {
            const float extent = cmax[axis] - cmin[axis];
            if (extent <= 1e-8f) continue;
            std::array<int, BIN_COUNT> counts{};
            std::array<Float4, BIN_COUNT> bmin;
            std::array<Float4, BIN_COUNT> bmax;
            for (uint32_t b = 0; b < BIN_COUNT; ++b) {
                bmin[b] = Float4{1e30f, 1e30f, 1e30f, 0.0f};
                bmax[b] = Float4{-1e30f, -1e30f, -1e30f, 0.0f};
            }
            for (int i = begin; i < end; ++i) {
                const uint32_t tri_id = primitive_ids[i];
                const Uint4 tri = triangles[tri_id];
                const int bin = std::clamp(static_cast<int>((centroids[tri_id][axis] - cmin[axis]) * (static_cast<float>(BIN_COUNT) / extent)), 0, static_cast<int>(BIN_COUNT - 1u));
                counts[bin] += 1;
                const Float4& a = vertices[tri.x];
                const Float4& b = vertices[tri.y];
                const Float4& c = vertices[tri.z];
                for (const Float4& p : std::array<Float4, 3>{a, b, c}) {
                    bmin[bin].x = std::min(bmin[bin].x, p.x); bmin[bin].y = std::min(bmin[bin].y, p.y); bmin[bin].z = std::min(bmin[bin].z, p.z);
                    bmax[bin].x = std::max(bmax[bin].x, p.x); bmax[bin].y = std::max(bmax[bin].y, p.y); bmax[bin].z = std::max(bmax[bin].z, p.z);
                }
            }
            int left_count[BIN_COUNT - 1u]{};
            int right_count[BIN_COUNT - 1u]{};
            float left_area[BIN_COUNT - 1u]{};
            float right_area[BIN_COUNT - 1u]{};
            Float4 mn{1e30f, 1e30f, 1e30f, 0.0f};
            Float4 mx{-1e30f, -1e30f, -1e30f, 0.0f};
            int acc = 0;
            for (uint32_t b = 0; b + 1u < BIN_COUNT; ++b) {
                if (counts[b] > 0) {
                    acc += counts[b];
                    mn.x = std::min(mn.x, bmin[b].x); mn.y = std::min(mn.y, bmin[b].y); mn.z = std::min(mn.z, bmin[b].z);
                    mx.x = std::max(mx.x, bmax[b].x); mx.y = std::max(mx.y, bmax[b].y); mx.z = std::max(mx.z, bmax[b].z);
                }
                left_count[b] = acc;
                left_area[b] = acc ? half_surface_area(mn, mx) : 0.0f;
            }
            mn = Float4{1e30f, 1e30f, 1e30f, 0.0f};
            mx = Float4{-1e30f, -1e30f, -1e30f, 0.0f};
            acc = 0;
            for (int b = static_cast<int>(BIN_COUNT) - 1; b >= 1; --b) {
                if (counts[b] > 0) {
                    acc += counts[b];
                    mn.x = std::min(mn.x, bmin[b].x); mn.y = std::min(mn.y, bmin[b].y); mn.z = std::min(mn.z, bmin[b].z);
                    mx.x = std::max(mx.x, bmax[b].x); mx.y = std::max(mx.y, bmax[b].y); mx.z = std::max(mx.z, bmax[b].z);
                }
                right_count[b - 1] = acc;
                right_area[b - 1] = acc ? half_surface_area(mn, mx) : 0.0f;
            }
            for (uint32_t b = 0; b + 1u < BIN_COUNT; ++b) {
                if (left_count[b] == 0 || right_count[b] == 0) continue;
                const float cost = left_area[b] * left_count[b] + right_area[b] * right_count[b];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_bin = static_cast<int>(b);
                }
            }
        }
        int mid = begin + count / 2;
        if (best_axis >= 0) {
            const float split = cmin[best_axis] + (cmax[best_axis] - cmin[best_axis]) * (static_cast<float>(best_bin + 1) / static_cast<float>(BIN_COUNT));
            auto first = primitive_ids.begin() + begin;
            auto last = primitive_ids.begin() + end;
            auto it = std::partition(first, last, [&](uint32_t tri_id) { return centroids[tri_id][best_axis] < split; });
            const int candidate = static_cast<int>(it - primitive_ids.begin());
            if (candidate > begin && candidate < end) mid = candidate;
        }
        if (mid == begin || mid == end) {
            const int axis = (cmax.y - cmin.y > cmax.x - cmin.x && cmax.y - cmin.y >= cmax.z - cmin.z) ? 1 : ((cmax.z - cmin.z > cmax.x - cmin.x) ? 2 : 0);
            std::nth_element(primitive_ids.begin() + begin, primitive_ids.begin() + mid, primitive_ids.begin() + end,
                             [&](uint32_t a, uint32_t b) { return centroids[a][axis] < centroids[b][axis]; });
        }
        const int left = build_node(primitive_ids, begin, mid, node);
        const int right = build_node(primitive_ids, mid, end, node);
        node_topology[node] = Uint4{static_cast<uint32_t>(left), static_cast<uint32_t>(right), 0xFFFFFFFFu, 0u};
        const Float4& lmn = node_bounds[left * 2u + 0u];
        const Float4& rmn = node_bounds[right * 2u + 0u];
        const Float4& lmx = node_bounds[left * 2u + 1u];
        const Float4& rmx = node_bounds[right * 2u + 1u];
        node_bounds[node * 2u + 0u] = Float4{std::min(lmn.x, rmn.x), std::min(lmn.y, rmn.y), std::min(lmn.z, rmn.z), 0.0f};
        node_bounds[node * 2u + 1u] = Float4{std::max(lmx.x, rmx.x), std::max(lmx.y, rmx.y), std::max(lmx.z, rmx.z), 0.0f};
        return node;
    }

    void build_sah_tree() {
        std::vector<uint32_t> primitive_ids(triangles.size());
        std::iota(primitive_ids.begin(), primitive_ids.end(), 0u);
        build_node(primitive_ids, 0, static_cast<int>(primitive_ids.size()), -1);
        std::vector<uint32_t> depth(node_topology.size(), 0u);
        for (uint32_t node = 0; node < node_topology.size(); ++node) {
            if (parents_[node] >= 0) depth[node] = depth[parents_[node]] + 1u;
        }
        std::vector<std::vector<uint32_t>> levels;
        uint32_t max_depth = 0;
        for (uint32_t node = 0; node < node_topology.size(); ++node) {
            if (node_topology[node].z == 0xFFFFFFFFu && node_topology[node].x != 0xFFFFFFFFu) {
                if (levels.size() <= depth[node]) levels.resize(depth[node] + 1u);
                levels[depth[node]].push_back(node);
                max_depth = std::max(max_depth, depth[node]);
            }
        }
        internal_nodes_by_depth.clear();
        level_offsets.assign(max_depth + 2u, 0u);
        for (uint32_t level = 0; level <= max_depth; ++level) {
            const uint32_t source_depth = max_depth - level;
            if (source_depth < levels.size()) {
                internal_nodes_by_depth.insert(internal_nodes_by_depth.end(), levels[source_depth].begin(), levels[source_depth].end());
            }
            level_offsets[level + 1u] = static_cast<uint32_t>(internal_nodes_by_depth.size());
        }
    }

    static bool replace_buffer(rhi::RhiDevice& dev, rhi::RhiBuffer& buffer, size_t bytes, const char* name, std::string& err) {
        if (bytes == 0) bytes = 4;
        dev.destroy_buffer(buffer);
        buffer = dev.create_buffer(bytes, rhi::RHI_BUFFER_DEFAULT, name, err);
        return buffer.valid();
    }
};

} // namespace xpbd::core
