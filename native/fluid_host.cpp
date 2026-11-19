// SPDX-License-Identifier: GPL-2.0-or-later
#include "collider_bvh.h"
#include "cuda_driver.h"
#include "embedded_fluid_kernels.h"
#include "fluid_types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {

std::mutex driver_init_mutex;

bool fail(const char* message) {
    g_last_error = message;
    return false;
}

bool fail_str(const std::string& message) {
    g_last_error = message;
    return false;
}

bool check_cuda(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return true;
    g_last_error = std::string(operation) + " failed (CUDA error " + std::to_string(result) + ")";
    return false;
}

bool finite(FluidVec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

FluidVec3 v3_add(FluidVec3 a, FluidVec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FluidVec3 v3_sub(FluidVec3 a, FluidVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FluidVec3 v3_scale(FluidVec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float v3_dot(FluidVec3 a, FluidVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FluidVec3 v3_cross(FluidVec3 a, FluidVec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float v3_len2(FluidVec3 a) { return v3_dot(a, a); }
float v3_len(FluidVec3 a) { return std::sqrt(v3_len2(a)); }

FluidVec3 in_spacings(FluidVec3 p, FluidVec3 origin, float spacing) {
    return {
        float((double(p.x) - origin.x) / spacing),
        float((double(p.y) - origin.y) / spacing),
        float((double(p.z) - origin.z) / spacing)
    };
}

bool select_fluid_device(CUdevice& device, int& major, int& minor) {
    std::lock_guard<std::mutex> guard(driver_init_mutex);
    if (!g_cuda.load(g_last_error) || !g_cuda.select_best_device(device, g_last_error)) return false;
    if (!check_cuda(g_cuda.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
                    "Read CUDA compute capability") ||
        !check_cuda(g_cuda.cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
                    "Read CUDA compute capability")) return false;
    const bool ok = (major > 7) || (major == 7 && minor >= 5);
    return ok || fail("CUDA liquid requires an NVIDIA GPU with compute capability 7.5 or newer");
}

FluidVec3 host_closest_point_tri(FluidVec3 p, FluidVec3 a, FluidVec3 b, FluidVec3 c) {
    const FluidVec3 ab = v3_sub(b, a);
    const FluidVec3 ac = v3_sub(c, a);
    const FluidVec3 ap = v3_sub(p, a);
    const float d1 = v3_dot(ab, ap);
    const float d2 = v3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const FluidVec3 bp = v3_sub(p, b);
    const float d3 = v3_dot(ab, bp);
    const float d4 = v3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        return denom > 1e-20f ? v3_add(a, v3_scale(ab, d1 / denom)) : a;
    }

    const FluidVec3 cp = v3_sub(p, c);
    const float d5 = v3_dot(ab, cp);
    const float d6 = v3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        return denom > 1e-20f ? v3_add(a, v3_scale(ac, d2 / denom)) : a;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        return denom > 1e-20f ? v3_add(b, v3_scale(v3_sub(c, b), (d4 - d3) / denom)) : b;
    }

    const float sum = va + vb + vc;
    if (sum <= 1e-20f) return a;
    const float inv = 1.0f / sum;
    return v3_add(a, v3_add(v3_scale(ab, vb * inv), v3_scale(ac, vc * inv)));
}

float aabb_point_dist2(FluidVec3 p, FluidVec3 bmin, FluidVec3 bmax) {
    const float dx = std::max(0.0f, std::max(bmin.x - p.x, p.x - bmax.x));
    const float dy = std::max(0.0f, std::max(bmin.y - p.y, p.y - bmax.y));
    const float dz = std::max(0.0f, std::max(bmin.z - p.z, p.z - bmax.z));
    return dx * dx + dy * dy + dz * dz;
}

void pack_bvh_nodes(
    const HostBvh& bvh, const int* tris, const float* verts, std::vector<FluidBvhNode>& out_nodes
) {
    const int nn = static_cast<int>(bvh.left.size());
    out_nodes.assign(static_cast<size_t>(nn), FluidBvhNode{});
    if (nn <= 0) return;

    auto fill_bounds = [&](auto& self_fn, int node) -> void {
        const int tri = bvh.tri_idx[node];
        if (tri >= 0) {
            const int i0 = tris[tri * 3 + 0], i1 = tris[tri * 3 + 1], i2 = tris[tri * 3 + 2];
            FluidVec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
            for (int idx : {i0, i1, i2}) {
                mn.x = std::min(mn.x, verts[idx * 3 + 0]);
                mn.y = std::min(mn.y, verts[idx * 3 + 1]);
                mn.z = std::min(mn.z, verts[idx * 3 + 2]);
                mx.x = std::max(mx.x, verts[idx * 3 + 0]);
                mx.y = std::max(mx.y, verts[idx * 3 + 1]);
                mx.z = std::max(mx.z, verts[idx * 3 + 2]);
            }
            out_nodes[node] = {mn, ~tri, mx, -1};
        } else {
            const int lc = bvh.left[node];
            const int rc = bvh.right[node];
            self_fn(self_fn, lc);
            self_fn(self_fn, rc);
            const FluidVec3 mn{
                std::min(out_nodes[lc].bmin.x, out_nodes[rc].bmin.x),
                std::min(out_nodes[lc].bmin.y, out_nodes[rc].bmin.y),
                std::min(out_nodes[lc].bmin.z, out_nodes[rc].bmin.z)
            };
            const FluidVec3 mx{
                std::max(out_nodes[lc].bmax.x, out_nodes[rc].bmax.x),
                std::max(out_nodes[lc].bmax.y, out_nodes[rc].bmax.y),
                std::max(out_nodes[lc].bmax.z, out_nodes[rc].bmax.z)
            };
            out_nodes[node] = {mn, lc, mx, rc};
        }
    };
    fill_bounds(fill_bounds, 0);
}

float host_bvh_unsigned_distance(
    FluidVec3 p, const std::vector<FluidBvhNode>& nodes, const std::vector<FluidTri>& tris
) {
    if (nodes.empty()) return 1e30f;
    float best_d2 = 1e30f;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int idx = stack[--sp];
        const FluidBvhNode& n = nodes[idx];
        if (aabb_point_dist2(p, n.bmin, n.bmax) >= best_d2) continue;
        if (n.left_or_tri < 0) {
            const FluidTri& t = tris[~n.left_or_tri];
            const FluidVec3 cp = host_closest_point_tri(p, t.a, t.b, t.c);
            const float d2 = v3_len2(v3_sub(p, cp));
            if (d2 < best_d2) best_d2 = d2;
        } else if (sp <= 62) {
            const int lc = n.left_or_tri, rc = n.right;
            const float dl = aabb_point_dist2(p, nodes[lc].bmin, nodes[lc].bmax);
            const float dr = aabb_point_dist2(p, nodes[rc].bmin, nodes[rc].bmax);
            if (dl < dr) {
                if (dr < best_d2) stack[sp++] = rc;
                if (dl < best_d2) stack[sp++] = lc;
            } else {
                if (dl < best_d2) stack[sp++] = lc;
                if (dr < best_d2) stack[sp++] = rc;
            }
        }
    }
    return std::sqrt(best_d2);
}

bool host_ray_aabb(FluidVec3 orig, FluidVec3 inv_dir, FluidVec3 bmin, FluidVec3 bmax) {
    const float tx1 = (bmin.x - orig.x) * inv_dir.x, tx2 = (bmax.x - orig.x) * inv_dir.x;
    float tmin = std::min(tx1, tx2), tmax = std::max(tx1, tx2);
    const float ty1 = (bmin.y - orig.y) * inv_dir.y, ty2 = (bmax.y - orig.y) * inv_dir.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    tmax = std::min(tmax, std::max(ty1, ty2));
    const float tz1 = (bmin.z - orig.z) * inv_dir.z, tz2 = (bmax.z - orig.z) * inv_dir.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    tmax = std::min(tmax, std::max(tz1, tz2));
    return tmax >= std::max(0.0f, tmin);
}

int host_bvh_ray_crossings(
    FluidVec3 orig, FluidVec3 dir, const std::vector<FluidBvhNode>& nodes, const std::vector<FluidTri>& tris
) {
    if (nodes.empty()) return 0;
    const FluidVec3 inv_dir{1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z};
    int hits = 0;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int idx = stack[--sp];
        const FluidBvhNode& n = nodes[idx];
        if (!host_ray_aabb(orig, inv_dir, n.bmin, n.bmax)) continue;
        if (n.left_or_tri < 0) {
            const FluidTri& t = tris[~n.left_or_tri];
            const FluidVec3 e1 = v3_sub(t.b, t.a);
            const FluidVec3 e2 = v3_sub(t.c, t.a);
            const FluidVec3 h = v3_cross(dir, e2);
            const float det = v3_dot(e1, h);
            if (std::fabs(det) < 1e-10f) continue;
            const float inv_det = 1.0f / det;
            const FluidVec3 s = v3_sub(orig, t.a);
            const float u = inv_det * v3_dot(s, h);
            if (u < 0.0f || u > 1.0f) continue;
            const FluidVec3 q = v3_cross(s, e1);
            const float v = inv_det * v3_dot(dir, q);
            if (v < 0.0f || u + v > 1.0f) continue;
            const float t_hit = inv_det * v3_dot(e2, q);
            if (t_hit > 1e-6f) ++hits;
        } else if (sp <= 62) {
            stack[sp++] = n.left_or_tri;
            stack[sp++] = n.right;
        }
    }
    return hits;
}

bool invert_sym_mat3(const double A[3][3], FluidMat3& out_inv) {
    const double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
    const double c01 = -(A[0][1] * A[2][2] - A[0][2] * A[2][1]);
    const double c02 = A[0][1] * A[1][2] - A[0][2] * A[1][1];
    const double c11 = A[0][0] * A[2][2] - A[0][2] * A[2][0];
    const double c12 = -(A[0][0] * A[1][2] - A[0][2] * A[1][0]);
    const double c22 = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    const double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
    if (!(std::isfinite(det) && std::fabs(det) > 1e-18)) return false;
    const double inv_det = 1.0 / det;
    out_inv.m[0] = float(c00 * inv_det);
    out_inv.m[1] = float(c01 * inv_det);
    out_inv.m[2] = float(c02 * inv_det);
    out_inv.m[3] = float(c01 * inv_det);
    out_inv.m[4] = float(c11 * inv_det);
    out_inv.m[5] = float(c12 * inv_det);
    out_inv.m[6] = float(c02 * inv_det);
    out_inv.m[7] = float(c12 * inv_det);
    out_inv.m[8] = float(c22 * inv_det);
    return true;
}

// Classify connected components of triangle soup into closed oriented solids vs open shells.
bool build_triangle_bvh(
    int num_verts, const float* verts_sp, int num_tris, const int* tris_in,
    bool require_closed_manifold,
    std::vector<FluidBvhNode>& out_nodes, std::vector<FluidTri>& out_tris,
    std::string& out_err
) {
    out_nodes.clear();
    out_tris.clear();
    if (num_verts <= 0 || num_tris <= 0 || !verts_sp || !tris_in) return true;

    PreparedColliderTopology prep;
    if (!prepare_collider_topology(num_verts, verts_sp, num_tris, tris_in, prep, out_err)) {
        return false;
    }
    if (require_closed_manifold && (prep.open_edges > 0 || prep.nonmanifold_edges > 0)) {
        out_err = "Rigid body mesh must be a closed manifold mesh";
        return false;
    }

    // Group triangles by connected component and orient closed components outward.
    std::vector<std::vector<int>> comp_tris(static_cast<size_t>(std::max(1, prep.num_comps)));
    std::vector<bool> comp_open(static_cast<size_t>(std::max(1, prep.num_comps)), false);
    for (int t = 0; t < num_tris; ++t) {
        const int mask = prep.tri_open_mask[t];
        const int cid = std::clamp(mask >> 8, 0, std::max(0, prep.num_comps - 1));
        comp_tris[cid].push_back(t);
        if ((mask & 63) != 0) comp_open[cid] = true;
    }

    std::vector<int> clean_tris;
    clean_tris.reserve(static_cast<size_t>(num_tris) * 3);
    out_tris.reserve(static_cast<size_t>(num_tris));

    for (size_t cid = 0; cid < comp_tris.size(); ++cid) {
        const auto& c_list = comp_tris[cid];
        if (c_list.empty()) continue;
        const bool is_closed = !comp_open[cid];
        bool flip = false;
        if (is_closed) {
            FluidVec3 ref{
                verts_sp[tris_in[c_list[0] * 3] * 3 + 0],
                verts_sp[tris_in[c_list[0] * 3] * 3 + 1],
                verts_sp[tris_in[c_list[0] * 3] * 3 + 2]
            };
            double vol6 = 0.0;
            for (int t : c_list) {
                const int i0 = tris_in[t * 3 + 0], i1 = tris_in[t * 3 + 1], i2 = tris_in[t * 3 + 2];
                const double ax = verts_sp[i0 * 3 + 0] - ref.x, ay = verts_sp[i0 * 3 + 1] - ref.y, az = verts_sp[i0 * 3 + 2] - ref.z;
                const double bx = verts_sp[i1 * 3 + 0] - ref.x, by = verts_sp[i1 * 3 + 1] - ref.y, bz = verts_sp[i1 * 3 + 2] - ref.z;
                const double cx = verts_sp[i2 * 3 + 0] - ref.x, cy = verts_sp[i2 * 3 + 1] - ref.y, cz = verts_sp[i2 * 3 + 2] - ref.z;
                vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
            }
            if (vol6 < 0.0) flip = true;
        }

        for (int t : c_list) {
            int i0 = tris_in[t * 3 + 0];
            int i1 = tris_in[t * 3 + 1];
            int i2 = tris_in[t * 3 + 2];
            if (flip) std::swap(i1, i2);
            const FluidVec3 a{verts_sp[i0 * 3 + 0], verts_sp[i0 * 3 + 1], verts_sp[i0 * 3 + 2]};
            const FluidVec3 b{verts_sp[i1 * 3 + 0], verts_sp[i1 * 3 + 1], verts_sp[i1 * 3 + 2]};
            const FluidVec3 c{verts_sp[i2 * 3 + 0], verts_sp[i2 * 3 + 1], verts_sp[i2 * 3 + 2]};
            const FluidVec3 n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a));
            const float n_len = v3_len(n_raw);
            if (n_len <= 1e-10f) continue;
            clean_tris.push_back(i0);
            clean_tris.push_back(i1);
            clean_tris.push_back(i2);
            out_tris.push_back(FluidTri{
                a, b, c,
                v3_scale(n_raw, 1.0f / n_len),
                is_closed ? FLUID_TRI_CLOSED_SOLID : FLUID_TRI_OPEN_SHELL
            });
        }
    }

    const int valid_tris = static_cast<int>(out_tris.size());
    if (valid_tris == 0) return true;
    HostBvh bvh;
    bvh.build(valid_tris, clean_tris.data(), verts_sp);
    pack_bvh_nodes(bvh, clean_tris.data(), verts_sp, out_nodes);
    return true;
}

struct FluidSolver {
    int capacity = 0;
    int initial_count = 0;
    int num_bodies = 0;
    int num_bvh_nodes = 0;
    int num_emitters = 0;
    int num_outflows = 0;
    float obs_clearance = FLUID_OBSTACLE_CLEARANCE;
    GpuXpbdFluidParams params{};
    FluidGrid grid{};
    size_t cells = 1;

    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUmodule module = nullptr;

    CUfunction fn_outflow = nullptr, fn_bin = nullptr, fn_inflow = nullptr;
    CUfunction fn_predict = nullptr, fn_density = nullptr, fn_correct = nullptr;
    CUfunction fn_body_predict = nullptr, fn_body_solve = nullptr, fn_body_project = nullptr;
    CUfunction fn_commit = nullptr, fn_body_commit = nullptr;
    CUfunction fn_body_drag_gather = nullptr, fn_body_drag_bodies = nullptr, fn_body_drag_particles = nullptr;
    CUfunction fn_vorticity = nullptr, fn_velocity_post = nullptr;

    DevBuffer pos, vel, vel_tmp, pred_a, pred_b, omega_buf;
    DevBuffer active, free_slots, free_top;
    DevBuffer heads, links, lambda, delta, status;
    DevBuffer bvh_nodes_buf, obs_tris_buf;
    DevBuffer bodies_buf, sdf_pool_buf;
    DevBuffer emitters_buf, outflows_buf;
    PinnedBuffer staging;
    bool failed = false;
    bool any_body_friction = false;

    FluidSolver(int cap, int init_n, const GpuXpbdFluidParams& p)
        : capacity(cap), initial_count(init_n), params(p) {}
    FluidSolver(const FluidSolver&) = delete;
    FluidSolver& operator=(const FluidSolver&) = delete;

    ~FluidSolver() {
        if (!context) return;
        {
            ContextGuard guard(context);
            if (guard.active) {
                if (stream) g_cuda.cuStreamSynchronize(stream);
                for (auto* buffer : {
                    &pos, &vel, &vel_tmp, &pred_a, &pred_b, &omega_buf,
                    &active, &free_slots, &free_top,
                    &heads, &links, &lambda, &delta, &status,
                    &bvh_nodes_buf, &obs_tris_buf, &bodies_buf, &sdf_pool_buf,
                    &emitters_buf, &outflows_buf
                }) {
                    buffer->free();
                }
                if (module) g_cuda.cuModuleUnload(module);
                if (stream) g_cuda.cuStreamDestroy_v2(stream);
            }
            staging.free();
        }
        g_cuda.cuDevicePrimaryCtxRelease_v2(device);
    }

    size_t particle_vec_bytes() const { return size_t(capacity) * sizeof(FluidVec3); }
    size_t particle_int_bytes() const { return size_t(capacity) * sizeof(int); }

    int* staging_active() const {
        return reinterpret_cast<int*>(static_cast<char*>(staging.ptr) + particle_vec_bytes());
    }

    unsigned int* staging_status() const {
        return reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(staging_active()) + particle_int_bytes());
    }

    FluidBodyState* staging_bodies() const {
        return reinterpret_cast<FluidBodyState*>(staging_status() + 1);
    }

    void to_world(FluidVec3 p, float* output) const {
        output[0] = std::fma(p.x, params.spacing, params.lower.x);
        output[1] = std::fma(p.y, params.spacing, params.lower.y);
        output[2] = std::fma(p.z, params.spacing, params.lower.z);
    }

    bool prepare_mesh_body(
        const GpuXpbdFluidBodyDesc& desc,
        const float* all_verts, int total_verts,
        const int* all_tris, int total_tris,
        std::vector<float>& sdf_pool,
        FluidBodyState& state,
        GpuXpbdFluidBodyPose& out_pose
    ) {
        if (desc.vert_count < 4 || desc.tri_count < 4 ||
            desc.vert_offset < 0 || desc.vert_offset + desc.vert_count > total_verts ||
            desc.tri_offset < 0 || desc.tri_offset + desc.tri_count > total_tris) {
            return fail("Invalid rigid body mesh vertex or triangle slice");
        }
        std::vector<float> verts_sp(static_cast<size_t>(desc.vert_count) * 3);
        FluidVec3 amin{1e30f, 1e30f, 1e30f}, amax{-1e30f, -1e30f, -1e30f};
        for (int i = 0; i < desc.vert_count; ++i) {
            const float* src = all_verts + (desc.vert_offset + i) * 3;
            const FluidVec3 p = in_spacings({src[0], src[1], src[2]}, params.lower, params.spacing);
            if (!finite(p)) return fail("Rigid body mesh contains non-finite coordinates");
            verts_sp[i * 3 + 0] = p.x;
            verts_sp[i * 3 + 1] = p.y;
            verts_sp[i * 3 + 2] = p.z;
            amin.x = std::min(amin.x, p.x); amax.x = std::max(amax.x, p.x);
            amin.y = std::min(amin.y, p.y); amax.y = std::max(amax.y, p.y);
            amin.z = std::min(amin.z, p.z); amax.z = std::max(amax.z, p.z);
        }

        const int* raw_tris = all_tris + desc.tri_offset * 3;
        for (int k = 0; k < desc.tri_count * 3; ++k) {
            if (raw_tris[k] < 0 || raw_tris[k] >= desc.vert_count) {
                return fail("Rigid body triangle index out of bounds");
            }
        }

        std::vector<FluidBvhNode> world_bvh;
        std::vector<FluidTri> oriented_tris;
        std::string err;
        if (!build_triangle_bvh(desc.vert_count, verts_sp.data(), desc.tri_count, raw_tris,
                                true, world_bvh, oriented_tris, err)) {
            return fail_str(err);
        }
        if (oriented_tris.empty()) return fail("Rigid body mesh has zero non-degenerate faces");

        // Pass 1: Exact tetrahedral volume and Center of Mass around AABB midpoint.
        const FluidVec3 mid = v3_scale(v3_add(amin, amax), 0.5f);
        double vol6_sum = 0.0;
        double cx_sum = 0.0, cy_sum = 0.0, cz_sum = 0.0;
        for (const FluidTri& t : oriented_tris) {
            const double ax = t.a.x - mid.x, ay = t.a.y - mid.y, az = t.a.z - mid.z;
            const double bx = t.b.x - mid.x, by = t.b.y - mid.y, bz = t.b.z - mid.z;
            const double cx = t.c.x - mid.x, cy = t.c.y - mid.y, cz = t.c.z - mid.z;
            const double d6 = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
            vol6_sum += d6;
            cx_sum += d6 * (ax + bx + cx);
            cy_sum += d6 * (ay + by + cy);
            cz_sum += d6 * (az + bz + cz);
        }
        const double volume = vol6_sum / 6.0;
        if (!(std::isfinite(volume) && volume >= 4.0)) {
            return fail("Rigid body mesh volume must span at least four cubic particle spacings");
        }
        const FluidVec3 com{
            float(mid.x + cx_sum / (4.0 * vol6_sum)),
            float(mid.y + cy_sum / (4.0 * vol6_sum)),
            float(mid.z + cz_sum / (4.0 * vol6_sum))
        };

        // Pass 2: Exact 3x3 covariance & inertia tensor in CoM-local frame.
        double cov[3][3] = {};
        for (FluidTri& t : oriented_tris) {
            t.a = v3_sub(t.a, com);
            t.b = v3_sub(t.b, com);
            t.c = v3_sub(t.c, com);
            const double a[3] = {t.a.x, t.a.y, t.a.z};
            const double b[3] = {t.b.x, t.b.y, t.b.z};
            const double c[3] = {t.c.x, t.c.y, t.c.z};
            const double d6 = a[0] * (b[1] * c[2] - b[2] * c[1]) +
                              a[1] * (b[2] * c[0] - b[0] * c[2]) +
                              a[2] * (b[0] * c[1] - b[1] * c[0]);
            for (int r = 0; r < 3; ++r) {
                for (int col = r; col < 3; ++col) {
                    const double s1 = (a[r] + b[r] + c[r]) * (a[col] + b[col] + c[col]);
                    const double s2 = a[r] * a[col] + b[r] * b[col] + c[r] * c[col];
                    cov[r][col] += (d6 / 120.0) * (s1 + s2);
                }
            }
        }
        cov[1][0] = cov[0][1];
        cov[2][0] = cov[0][2];
        cov[2][1] = cov[1][2];

        const double rho = double(desc.density_ratio);
        const double mass = volume * rho;
        const double tr = cov[0][0] + cov[1][1] + cov[2][2];
        const double reg = std::max(1e-6, 1e-5 * tr) * rho;
        double inertia[3][3] = {};
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                inertia[r][col] = rho * ((r == col ? tr : 0.0) - cov[r][col]) + (r == col ? reg : 0.0);
                state.inertia_body.m[r * 3 + col] = float(inertia[r][col]);
            }
        }
        if (!invert_sym_mat3(inertia, state.inv_inertia_body)) {
            return fail("Rigid body mesh has degenerate inertia tensor");
        }

        // Shift vertices to CoM-local frame, check domain fit, extract hull points & build local BVH + SDF.
        FluidVec3 lmin{1e30f, 1e30f, 1e30f}, lmax{-1e30f, -1e30f, -1e30f};
        float max_r2 = 0.0f;
        for (int i = 0; i < desc.vert_count; ++i) {
            const FluidVec3 world_v{verts_sp[i * 3 + 0], verts_sp[i * 3 + 1], verts_sp[i * 3 + 2]};
            if (world_v.x < -1e-3f || world_v.x > grid.size.x + 1e-3f ||
                world_v.y < -1e-3f || world_v.y > grid.size.y + 1e-3f ||
                world_v.z < -1e-3f || world_v.z > grid.size.z + 1e-3f) {
                return fail("The liquid rigid body must fit inside the domain at the first bake frame");
            }
            const FluidVec3 lv = v3_sub(world_v, com);
            verts_sp[i * 3 + 0] = lv.x;
            verts_sp[i * 3 + 1] = lv.y;
            verts_sp[i * 3 + 2] = lv.z;
            lmin.x = std::min(lmin.x, lv.x); lmax.x = std::max(lmax.x, lv.x);
            lmin.y = std::min(lmin.y, lv.y); lmax.y = std::max(lmax.y, lv.y);
            lmin.z = std::min(lmin.z, lv.z); lmax.z = std::max(lmax.z, lv.z);
            max_r2 = std::max(max_r2, v3_len2(lv));
        }

        // Select up to 64 extremal + farthest-point local hull vertices for 6-DOF environment/body contacts.
        std::vector<int> hull_indices;
        hull_indices.reserve(FLUID_MAX_BODY_HULL_VERTS);
        std::vector<uint8_t> chosen(static_cast<size_t>(desc.vert_count), 0);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const FluidVec3 dir{float(dx), float(dy), float(dz)};
                    int best_i = -1;
                    float best_proj = -1e30f;
                    for (int i = 0; i < desc.vert_count; ++i) {
                        const FluidVec3 lv{verts_sp[i * 3 + 0], verts_sp[i * 3 + 1], verts_sp[i * 3 + 2]};
                        const float proj = v3_dot(lv, dir);
                        if (proj > best_proj) { best_proj = proj; best_i = i; }
                    }
                    if (best_i >= 0 && !chosen[best_i]) {
                        chosen[best_i] = 1;
                        hull_indices.push_back(best_i);
                    }
                }
            }
        }
        while (static_cast<int>(hull_indices.size()) < std::min(desc.vert_count, FLUID_MAX_BODY_HULL_VERTS)) {
            int best_i = -1;
            float best_min_d2 = -1.0f;
            const int step = std::max(1, desc.vert_count / 512);
            for (int i = 0; i < desc.vert_count; i += step) {
                if (chosen[i]) continue;
                const FluidVec3 cand{verts_sp[i * 3 + 0], verts_sp[i * 3 + 1], verts_sp[i * 3 + 2]};
                float min_d2 = 1e30f;
                for (int hi : hull_indices) {
                    const FluidVec3 hv{verts_sp[hi * 3 + 0], verts_sp[hi * 3 + 1], verts_sp[hi * 3 + 2]};
                    min_d2 = std::min(min_d2, v3_len2(v3_sub(cand, hv)));
                }
                if (min_d2 > best_min_d2) { best_min_d2 = min_d2; best_i = i; }
            }
            if (best_i < 0) break;
            chosen[best_i] = 1;
            hull_indices.push_back(best_i);
        }

        state.hull_count = static_cast<int>(hull_indices.size());
        for (int k = 0; k < state.hull_count; ++k) {
            const int vi = hull_indices[k];
            state.hull_local[k] = {verts_sp[vi * 3 + 0], verts_sp[vi * 3 + 1], verts_sp[vi * 3 + 2]};
        }

        // Build local BVH over CoM-shifted triangles and rasterize 3D SDF brick.
        std::vector<int> seq_tris(oriented_tris.size() * 3);
        std::vector<float> flat_tri_verts(oriented_tris.size() * 9);
        for (size_t t = 0; t < oriented_tris.size(); ++t) {
            const FluidTri& ft = oriented_tris[t];
            const FluidVec3 tv[3] = {ft.a, ft.b, ft.c};
            for (int v = 0; v < 3; ++v) {
                seq_tris[t * 3 + v] = static_cast<int>(t * 3 + v);
                flat_tri_verts[(t * 3 + v) * 3 + 0] = tv[v].x;
                flat_tri_verts[(t * 3 + v) * 3 + 1] = tv[v].y;
                flat_tri_verts[(t * 3 + v) * 3 + 2] = tv[v].z;
            }
        }
        HostBvh local_bvh;
        local_bvh.build(static_cast<int>(oriented_tris.size()), seq_tris.data(), flat_tri_verts.data());
        std::vector<FluidBvhNode> local_nodes;
        pack_bvh_nodes(local_bvh, seq_tris.data(), flat_tri_verts.data(), local_nodes);

        constexpr float pad = 1.6f;
        const FluidVec3 ext = v3_sub(lmax, lmin);
        const float min_ext = std::max(1.0f, std::min({ext.x, ext.y, ext.z}));
        float h_sdf = std::clamp(min_ext / 14.0f, 0.24f, 0.45f);
        auto calc_dims = [&](float h, int& nx, int& ny, int& nz) -> size_t {
            nx = std::max(4, int(std::ceil((ext.x + 2.0f * pad) / h)) + 1);
            ny = std::max(4, int(std::ceil((ext.y + 2.0f * pad) / h)) + 1);
            nz = std::max(4, int(std::ceil((ext.z + 2.0f * pad) / h)) + 1);
            return size_t(nx) * size_t(ny) * size_t(nz);
        };
        int nx = 0, ny = 0, nz = 0;
        while (calc_dims(h_sdf, nx, ny, nz) > 524288u) {
            h_sdf *= 1.2f;
        }
        const size_t vox_count = size_t(nx) * size_t(ny) * size_t(nz);
        if (sdf_pool.size() + vox_count > 8u * 1024u * 1024u) {
            return fail("Combined rigid body SDF grids exceed 32 MiB limit");
        }

        state.shape_type = FLUID_BODY_MESH;
        state.sdf_nx = nx;
        state.sdf_ny = ny;
        state.sdf_nz = nz;
        state.sdf_offset = static_cast<int>(sdf_pool.size());
        state.sdf_inv_h = 1.0f / h_sdf;
        state.sdf_origin = {lmin.x - pad, lmin.y - pad, lmin.z - pad};
        state.radius = 0.0f;
        state.bound_radius = std::sqrt(max_r2);
        state.inv_mass = float(1.0 / mass);
        state.com = com;
        state.rot = {0.0f, 0.0f, 0.0f, 1.0f};

        sdf_pool.resize(sdf_pool.size() + vox_count, 0.0f);
        float* dst_sdf = sdf_pool.data() + state.sdf_offset;

        // Perturbed ray directions avoid exact axis-aligned edge/vertex degeneracies.
        const FluidVec3 ray_dirs[3] = {
            {1.0f, 0.00031f, 0.00047f},
            {0.00043f, 1.0f, 0.00029f},
            {0.00023f, 0.00053f, 1.0f}
        };
        for (int iz = 0; iz < nz; ++iz) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    const FluidVec3 p{
                        state.sdf_origin.x + float(ix) * h_sdf,
                        state.sdf_origin.y + float(iy) * h_sdf,
                        state.sdf_origin.z + float(iz) * h_sdf
                    };
                    float sign = 1.0f;
                    if (p.x >= lmin.x && p.x <= lmax.x &&
                        p.y >= lmin.y && p.y <= lmax.y &&
                        p.z >= lmin.z && p.z <= lmax.z) {
                        int inside_votes = 0;
                        for (int r = 0; r < 3; ++r) {
                            if ((host_bvh_ray_crossings(p, ray_dirs[r], local_nodes, oriented_tris) & 1) != 0) {
                                ++inside_votes;
                            }
                        }
                        if (inside_votes >= 2) sign = -1.0f;
                    }
                    const float dist = host_bvh_unsigned_distance(p, local_nodes, oriented_tris);
                    dst_sdf[ix + nx * (iy + ny * iz)] = sign * dist;
                }
            }
        }

        to_world(com, &out_pose.pos.x);
        out_pose.rot = {0.0f, 0.0f, 0.0f, 1.0f};
        return true;
    }

    bool init(
        const float* rest,
        int n_obs_verts, const float* obs_verts, int n_obs_tris, const int* obs_tris,
        int n_bodies, const GpuXpbdFluidBodyDesc* body_descs,
        const float* body_verts, int total_body_verts,
        const int* body_tris, int total_body_tris,
        int n_emit_samples, const GpuXpbdFluidEmitterSample* emit_samples,
        int n_outflows, const GpuXpbdFluidOutflow* outflows,
        GpuXpbdFluidBodyPose* out_initial_poses
    ) {
        if (!(params.spacing > 0.0f) || !std::isfinite(params.spacing) ||
            !(params.frame_dt >= 1e-5f && params.frame_dt <= 1.0f) ||
            !(params.compliance >= 0.0f && params.compliance <= 1.0f) ||
            !(params.viscosity >= 0.0f && params.viscosity <= 1.0f) ||
            !(params.vorticity >= 0.0f && params.vorticity <= 10.0f) ||
            !(params.surface_tension >= 0.0f && params.surface_tension <= 1.0f) ||
            !(params.obstacle_friction >= 0.0f && params.obstacle_friction <= 1.0f) ||
            !(params.obstacle_margin >= 0.0f && params.obstacle_margin <= 4.0f) ||
            params.substeps < 1 || params.substeps > 32 || params.iterations < 1 || params.iterations > 16 ||
            !finite(params.lower) || !finite(params.upper)) {
            return fail("Invalid CUDA liquid parameters");
        }
        if (n_bodies < 0 || n_bodies > GPUXPBD_FLUID_MAX_BODIES) {
            return fail("Too many CUDA liquid rigid bodies (max 16)");
        }
        if (n_outflows < 0 || n_outflows > GPUXPBD_FLUID_MAX_OUTFLOWS) {
            return fail("Too many CUDA liquid outflows (max 16)");
        }
        if (n_emit_samples < 0 || n_emit_samples > GPUXPBD_FLUID_MAX_PARTICLES) {
            return fail("Invalid CUDA liquid emitter sample count");
        }

        obs_clearance = FLUID_OBSTACLE_CLEARANCE + params.obstacle_margin;
        grid.size = in_spacings(params.upper, params.lower, params.spacing);
        const float dims[] = {grid.size.x, grid.size.y, grid.size.z};
        int* counts[] = {&grid.nx, &grid.ny, &grid.nz};
        for (int axis = 0; axis < 3; ++axis) {
            if (!(dims[axis] >= 2.0f && dims[axis] <= GPUXPBD_FLUID_MAX_CELLS * FLUID_SUPPORT_RADIUS)) {
                return fail("Each liquid domain dimension must span at least two particle spacings and fit the grid limit");
            }
            *counts[axis] = int(std::ceil(dims[axis] / FLUID_SUPPORT_RADIUS));
            if (cells > GPUXPBD_FLUID_MAX_CELLS / size_t(*counts[axis])) {
                return fail("Liquid neighbor grid exceeds 4194304 cells; increase particle spacing or shrink the domain");
            }
            cells *= *counts[axis];
        }
        params.gravity = in_spacings(params.gravity, {}, params.spacing);
        params.initial_velocity = in_spacings(params.initial_velocity, {}, params.spacing);
        if (!finite(params.gravity) || !finite(params.initial_velocity)) {
            return fail("Non-finite liquid acceleration or velocity");
        }

        // 1. Static triangle mesh obstacles -> SAH BVH
        std::vector<FluidBvhNode> host_bvh_nodes;
        std::vector<FluidTri> host_obs_tris;
        if (n_obs_verts > 0 && n_obs_tris > 0) {
            if (!obs_verts || !obs_tris) return fail("Invalid static obstacle buffers");
            std::vector<float> obs_verts_sp(static_cast<size_t>(n_obs_verts) * 3);
            for (int i = 0; i < n_obs_verts; ++i) {
                const FluidVec3 p = in_spacings({obs_verts[3 * i], obs_verts[3 * i + 1], obs_verts[3 * i + 2]},
                                                params.lower, params.spacing);
                if (!finite(p)) return fail("Static obstacle mesh contains non-finite coordinates");
                obs_verts_sp[3 * i + 0] = p.x;
                obs_verts_sp[3 * i + 1] = p.y;
                obs_verts_sp[3 * i + 2] = p.z;
            }
            std::string bvh_err;
            if (!build_triangle_bvh(n_obs_verts, obs_verts_sp.data(), n_obs_tris, obs_tris,
                                    false, host_bvh_nodes, host_obs_tris, bvh_err)) {
                return fail_str(bvh_err);
            }
            num_bvh_nodes = static_cast<int>(host_bvh_nodes.size());
        }

        // 2. Dynamic 6-DOF rigid bodies (analytical spheres and/or closed meshes)
        constexpr float tolerance = 1e-4f;
        num_bodies = n_bodies;
        std::vector<FluidBodyState> host_bodies(static_cast<size_t>(num_bodies), FluidBodyState{});
        std::vector<float> host_sdf_pool;
        for (int b = 0; b < num_bodies; ++b) {
            if (!body_descs) return fail("Missing rigid body descriptors");
            const GpuXpbdFluidBodyDesc& desc = body_descs[b];
            if (!(desc.density_ratio >= FLUID_MIN_DENSITY_RATIO && desc.density_ratio <= FLUID_MAX_DENSITY_RATIO)) {
                return fail("Liquid sphere density ratio must be between 0.05 and 20");
            }
            if (!(desc.friction >= 0.0f && desc.friction <= 1.0f) || !std::isfinite(desc.friction)) {
                return fail("Invalid rigid body friction");
            }
            FluidBodyState& st = host_bodies[b];
            st.friction = desc.friction;
            if (st.friction > 0.0f) any_body_friction = true;
            st.vel = in_spacings(desc.initial_vel, {}, params.spacing);
            st.omega = desc.initial_omega;
            if (!finite(st.vel) || !finite(st.omega)) {
                return fail("Non-finite rigid body velocity");
            }

            GpuXpbdFluidBodyPose pose{};
            if (desc.shape_type == FLUID_BODY_SPHERE) {
                st.shape_type = FLUID_BODY_SPHERE;
                st.com = in_spacings(desc.initial_pos, params.lower, params.spacing);
                st.rot = {0.0f, 0.0f, 0.0f, 1.0f};
                st.radius = desc.radius / params.spacing;
                st.bound_radius = st.radius;
                if (!finite(st.com) || !std::isfinite(st.radius) || st.radius < FLUID_MIN_SPHERE_RADIUS) {
                    return fail("Liquid sphere radius must span at least two particle spacings");
                }
                float* axes[] = {&st.com.x, &st.com.y, &st.com.z};
                for (int axis = 0; axis < 3; ++axis) {
                    if (st.radius > dims[axis] * 0.5f || *axes[axis] < st.radius - tolerance ||
                        *axes[axis] > dims[axis] - st.radius + tolerance) {
                        return fail("The liquid sphere must fit inside the domain at the first bake frame");
                    }
                    *axes[axis] = std::clamp(*axes[axis], st.radius, dims[axis] - st.radius);
                }
                const float mass = 4.1887902f * st.radius * st.radius * st.radius * desc.density_ratio;
                st.inv_mass = 1.0f / mass;
                const float I_sphere = 0.4f * mass * st.radius * st.radius;
                const float inv_I = 1.0f / I_sphere;
                st.inertia_body = {{I_sphere, 0.0f, 0.0f, 0.0f, I_sphere, 0.0f, 0.0f, 0.0f, I_sphere}};
                st.inv_inertia_body = {{inv_I, 0.0f, 0.0f, 0.0f, inv_I, 0.0f, 0.0f, 0.0f, inv_I}};
                to_world(st.com, &pose.pos.x);
                pose.rot = st.rot;
            } else if (desc.shape_type == FLUID_BODY_MESH) {
                if (!body_verts || !body_tris) return fail("Missing rigid body mesh geometry");
                if (!prepare_mesh_body(desc, body_verts, total_body_verts, body_tris, total_body_tris,
                                       host_sdf_pool, st, pose)) {
                    return false;
                }
            } else {
                return fail("Unsupported rigid body shape type");
            }
            st.pred_com = st.com;
            st.pred_rot = st.rot;
            st.contact_com = st.com;
            st.contact_rot = st.rot;
            if (out_initial_poses) out_initial_poses[b] = pose;
        }

        // 3. Emitters & Outflows in spacing coordinates (filtering inter-candidate overlaps < 0.92 spacings)
        std::vector<GpuXpbdFluidEmitterSample> host_emitters;
        host_emitters.reserve(static_cast<size_t>(n_emit_samples));
        for (int s = 0; s < n_emit_samples; ++s) {
            if (!emit_samples) return fail("Missing emitter sample buffer");
            GpuXpbdFluidEmitterSample sp = emit_samples[s];
            sp.pos = in_spacings(sp.pos, params.lower, params.spacing);
            sp.vel = in_spacings(sp.vel, {}, params.spacing);
            if (!finite(sp.pos) || !finite(sp.vel)) return fail("Non-finite emitter sample");
            bool too_close = false;
            for (const auto& prev : host_emitters) {
                const bool frames_overlap = !(sp.frame_end < prev.frame_start || sp.frame_start > prev.frame_end);
                if (frames_overlap && v3_len2(v3_sub(sp.pos, prev.pos)) < 0.92f * 0.92f) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) host_emitters.push_back(sp);
        }
        num_emitters = static_cast<int>(host_emitters.size());

        num_outflows = n_outflows;
        std::vector<GpuXpbdFluidOutflow> host_outflows(static_cast<size_t>(num_outflows));
        for (int o = 0; o < num_outflows; ++o) {
            if (!outflows) return fail("Missing outflow buffer");
            GpuXpbdFluidOutflow ob = outflows[o];
            ob.center = in_spacings(ob.center, params.lower, params.spacing);
            if (!finite(ob.center)) return fail("Non-finite outflow center");
            for (float& m_val : ob.inv_basis.m) {
                m_val *= params.spacing;
                if (!std::isfinite(m_val)) return fail("Non-finite outflow basis");
            }
            host_outflows[o] = ob;
        }

        // 4. Initialize CUDA context, module, functions, and device buffers
        int major = 0, minor = 0;
        if (!select_fluid_device(device, major, minor)) return false;
        if (!check_cuda(g_cuda.cuDevicePrimaryCtxRetain(&context, device), "Retain CUDA liquid context")) return false;
        ContextGuard guard(context);
        if (!guard.active) return fail("Could not activate CUDA liquid context");
        CUresult loaded = -1;
        if (major == 8 && minor == 9) loaded = g_cuda.cuModuleLoadData(&module, g_fluid_cubin);
        if (loaded != CUDA_SUCCESS) loaded = g_cuda.cuModuleLoadData(&module, g_fluid_ptx);
        if (!check_cuda(loaded, "Load CUDA liquid kernels")) return false;

        const auto kernel = [&](CUfunction& out, const char* name) {
            return check_cuda(g_cuda.cuModuleGetFunction(&out, module, name), name);
        };
        if (!kernel(fn_outflow, "fluid_outflow") ||
            !kernel(fn_bin, "fluid_bin") ||
            !kernel(fn_inflow, "fluid_inflow") ||
            !kernel(fn_predict, "fluid_predict") ||
            !kernel(fn_density, "fluid_density") ||
            !kernel(fn_correct, "fluid_correct") ||
            !kernel(fn_body_predict, "fluid_body_predict") ||
            !kernel(fn_body_solve, "fluid_body_solve") ||
            !kernel(fn_body_project, "fluid_body_project") ||
            !kernel(fn_commit, "fluid_commit") ||
            !kernel(fn_body_commit, "fluid_body_commit") ||
            !kernel(fn_body_drag_gather, "fluid_body_drag_gather") ||
            !kernel(fn_body_drag_bodies, "fluid_body_drag_apply_bodies") ||
            !kernel(fn_body_drag_particles, "fluid_body_drag_apply_particles") ||
            !kernel(fn_vorticity, "fluid_vorticity") ||
            !kernel(fn_velocity_post, "fluid_velocity_post")) {
            return false;
        }
        if (!check_cuda(g_cuda.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "Create CUDA liquid stream")) return false;

        const size_t vec_bytes = particle_vec_bytes();
        const size_t int_bytes = particle_int_bytes();
        for (auto* buffer : {&pos, &vel, &pred_a, &pred_b}) {
            if (!buffer->alloc(vec_bytes)) return fail("Could not allocate CUDA liquid particle buffer");
        }
        const bool need_post_vel = (params.viscosity > 0.0f || params.vorticity > 0.0f);
        if ((need_post_vel && !vel_tmp.alloc(vec_bytes)) ||
            (params.vorticity > 0.0f && !omega_buf.alloc(vec_bytes)) ||
            !active.alloc(int_bytes) ||
            !free_slots.alloc(int_bytes) ||
            !free_top.alloc(sizeof(int)) ||
            !heads.alloc(cells * sizeof(int)) ||
            !links.alloc(int_bytes) ||
            !lambda.alloc(size_t(capacity) * sizeof(float)) ||
            !delta.alloc(size_t(capacity) * sizeof(float)) ||
            !status.alloc(sizeof(unsigned int))) {
            return fail("Could not allocate CUDA liquid grid or state buffers");
        }

        if (num_bvh_nodes > 0 &&
            (!bvh_nodes_buf.upload(host_bvh_nodes.data(), host_bvh_nodes.size() * sizeof(FluidBvhNode), stream) ||
             !obs_tris_buf.upload(host_obs_tris.data(), host_obs_tris.size() * sizeof(FluidTri), stream))) {
            return fail("Could not upload static obstacle BVH");
        }
        if (num_bodies > 0 &&
            !bodies_buf.upload(host_bodies.data(), host_bodies.size() * sizeof(FluidBodyState), stream)) {
            return fail("Could not upload CUDA liquid rigid bodies");
        }
        if (!host_sdf_pool.empty() &&
            !sdf_pool_buf.upload(host_sdf_pool.data(), host_sdf_pool.size() * sizeof(float), stream)) {
            return fail("Could not upload rigid body SDF grids");
        }
        if (num_emitters > 0 &&
            !emitters_buf.upload(host_emitters.data(), host_emitters.size() * sizeof(GpuXpbdFluidEmitterSample), stream)) {
            return fail("Could not upload CUDA liquid emitters");
        }
        if (num_outflows > 0 &&
            !outflows_buf.upload(host_outflows.data(), host_outflows.size() * sizeof(GpuXpbdFluidOutflow), stream)) {
            return fail("Could not upload CUDA liquid outflows");
        }

        const size_t staging_bytes = std::max(
            2 * vec_bytes,
            vec_bytes + int_bytes + sizeof(unsigned int) + size_t(num_bodies) * sizeof(FluidBodyState)
        );
        if (!staging.alloc(staging_bytes)) {
            return fail("Could not allocate CUDA liquid pinned staging buffer");
        }

        // 5. Validate and stage initial particle positions, velocities, active flags, and free-list
        std::vector<FluidVec3> host_pos(static_cast<size_t>(capacity), FluidVec3{0.0f, 0.0f, FLUID_INACTIVE_Z});
        std::vector<FluidVec3> host_vel(static_cast<size_t>(capacity), FluidVec3{0.0f, 0.0f, 0.0f});
        std::vector<int> host_active(static_cast<size_t>(capacity), 0);
        std::vector<int> host_free(static_cast<size_t>(capacity), 0);

        constexpr float edge = FLUID_WALL_CLEARANCE;
        for (int i = 0; i < initial_count; ++i) {
            const FluidVec3 p = in_spacings({rest[3 * i], rest[3 * i + 1], rest[3 * i + 2]}, params.lower, params.spacing);
            if (!finite(p) || p.x < edge - tolerance || p.x > grid.size.x - edge + tolerance ||
                p.y < edge - tolerance || p.y > grid.size.y - edge + tolerance ||
                p.z < edge - tolerance || p.z > grid.size.z - edge + tolerance) {
                return fail("Initial liquid particles must be finite and at least half a spacing inside the box");
            }
            const FluidVec3 clamped{
                std::clamp(p.x, edge, grid.size.x - edge),
                std::clamp(p.y, edge, grid.size.y - edge),
                std::clamp(p.z, edge, grid.size.z - edge)
            };
            for (int b = 0; b < num_bodies; ++b) {
                const FluidBodyState& st = host_bodies[b];
                if (st.shape_type == FLUID_BODY_SPHERE) {
                    const float sphere_edge = st.radius + FLUID_SPHERE_CLEARANCE - tolerance;
                    if (v3_len2(v3_sub(clamped, st.com)) < sphere_edge * sphere_edge) {
                        return fail("Initial liquid particles must not intersect the liquid sphere");
                    }
                } else {
                    const FluidVec3 pl = v3_sub(clamped, st.com);
                    const FluidVec3 g = v3_scale(v3_sub(pl, st.sdf_origin), st.sdf_inv_h);
                    if (g.x >= 0.0f && g.y >= 0.0f && g.z >= 0.0f &&
                        g.x < float(st.sdf_nx - 1) && g.y < float(st.sdf_ny - 1) && g.z < float(st.sdf_nz - 1)) {
                        const int ix = int(std::floor(g.x)), iy = int(std::floor(g.y)), iz = int(std::floor(g.z));
                        const float phi = host_sdf_pool[st.sdf_offset + ix + st.sdf_nx * (iy + st.sdf_ny * iz)];
                        if (phi < FLUID_SPHERE_CLEARANCE - 0.35f) {
                            return fail("Initial liquid particles must not intersect a liquid rigid body");
                        }
                    }
                }
            }
            host_pos[i] = clamped;
            host_vel[i] = params.initial_velocity;
            host_active[i] = 1;
        }

        const int init_free = capacity - initial_count;
        for (int k = 0; k < init_free; ++k) {
            host_free[k] = capacity - 1 - k;  // Pop lowest unused index first
        }

        return pos.upload(host_pos.data(), vec_bytes, stream) &&
               vel.upload(host_vel.data(), vec_bytes, stream) &&
               active.upload(host_active.data(), int_bytes, stream) &&
               free_slots.upload(host_free.data(), int_bytes, stream) &&
               free_top.upload(&init_free, sizeof(int), stream) &&
               check_cuda(g_cuda.cuStreamSynchronize(stream), "Initialize CUDA liquid particles");
    }

    template<typename... Args>
    bool launch_grid(CUfunction f, unsigned int blocks, unsigned int threads, Args... args) const {
        if (blocks == 0) return true;
        void* inputs[] = {&args...};
        return check_cuda(g_cuda.cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1,
                                               0, stream, inputs, nullptr), "Launch CUDA liquid pass");
    }

    template<typename... Args>
    bool launch_particles(CUfunction f, Args... args) const {
        constexpr unsigned int threads = 128;
        return launch_grid(f, (capacity + threads - 1) / threads, threads, args...);
    }

    bool rebuild_grid(CUdeviceptr positions) const {
        return check_cuda(g_cuda.cuMemsetD32Async(heads.ptr, 0xffffffffu, cells, stream), "Clear liquid neighbor grid") &&
               launch_particles(fn_bin, capacity, active.ptr, positions, grid, heads.ptr, links.ptr);
    }

    bool step(int frame_index, float* output, GpuXpbdFluidBodyPose* out_poses, int* out_active_count) {
        if (failed) return fail("CUDA liquid session failed; create a new session to restart");
        failed = true;
        ContextGuard guard(context);
        if (!guard.active) return fail("Could not activate CUDA liquid context");

        const float dt = params.frame_dt / params.substeps;
        const float inv_dt = 1.0f / dt;
        const float alpha = params.compliance / (dt * dt);
        const float xsph_blend = params.viscosity >= 1.0f ? 1.0f :
            (params.viscosity <= 0.0f ? 0.0f : -std::expm1(std::log1p(-params.viscosity) / params.substeps));
        const float vort_eps_dt = params.vorticity * dt;
        const float pair_sep = params.surface_tension / float(params.iterations);

        if (!check_cuda(g_cuda.cuMemsetD32Async(status.ptr, 0, 1, stream), "Clear liquid simulation status")) {
            return false;
        }

        for (int sub = 0; sub < params.substeps; ++sub) {
            if (num_outflows > 0) {
                if (!launch_particles(fn_outflow, capacity, frame_index, active.ptr, pos.ptr, vel.ptr,
                                      free_slots.ptr, free_top.ptr, outflows_buf.ptr, num_outflows)) {
                    return false;
                }
            }
            if (num_emitters > 0) {
                constexpr unsigned int emit_threads = 128;
                const unsigned int emit_blocks = (num_emitters + emit_threads - 1) / emit_threads;
                if (!rebuild_grid(pos.ptr) ||
                    !launch_grid(fn_inflow, emit_blocks, emit_threads, num_emitters, frame_index, emitters_buf.ptr,
                                 grid, heads.ptr, links.ptr, pos.ptr, active.ptr, pos.ptr, vel.ptr,
                                 free_slots.ptr, free_top.ptr, obs_clearance,
                                 bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr,
                                 bodies_buf.ptr, num_bodies, sdf_pool_buf.ptr)) {
                    return false;
                }
            }

            CUdeviceptr src = pred_a.ptr, dst = pred_b.ptr;
            if (!launch_particles(fn_predict, capacity, active.ptr, pos.ptr, vel.ptr, src, lambda.ptr,
                                  params.gravity, dt, grid, obs_clearance,
                                  bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr, status.ptr)) {
                return false;
            }
            if (num_bodies > 0 &&
                !launch_grid(fn_body_predict, 1, 1, bodies_buf.ptr, num_bodies, params.gravity, dt, grid,
                             bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr, sdf_pool_buf.ptr, status.ptr)) {
                return false;
            }

            for (int it = 0; it < params.iterations; ++it) {
                if (!rebuild_grid(src) ||
                    !launch_particles(fn_density, capacity, active.ptr, src, grid, heads.ptr, links.ptr,
                                      alpha, lambda.ptr, delta.ptr) ||
                    !launch_particles(fn_correct, capacity, active.ptr, src, dst, grid, heads.ptr, links.ptr,
                                      delta.ptr, pair_sep, obs_clearance,
                                      bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr,
                                      bodies_buf.ptr, num_bodies, sdf_pool_buf.ptr, status.ptr)) {
                    return false;
                }
                if (num_bodies > 0) {
                    if (!launch_grid(fn_body_solve, 1, 1, bodies_buf.ptr, num_bodies, grid,
                                     bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr,
                                     sdf_pool_buf.ptr, status.ptr) ||
                        !launch_particles(fn_body_project, capacity, active.ptr, dst,
                                          bodies_buf.ptr, num_bodies, sdf_pool_buf.ptr, grid, obs_clearance,
                                          bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr, status.ptr)) {
                        return false;
                    }
                }
                std::swap(src, dst);
            }

            if (!launch_particles(fn_commit, capacity, active.ptr, src, pos.ptr, vel.ptr, grid,
                                  inv_dt, obs_clearance, params.obstacle_friction,
                                  bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr)) {
                return false;
            }
            if (num_bodies > 0) {
                if (!launch_grid(fn_body_commit, 1, 1, bodies_buf.ptr, num_bodies, grid, inv_dt)) {
                    return false;
                }
                if (any_body_friction) {
                    if (!launch_particles(fn_body_drag_gather, capacity, active.ptr, pos.ptr, vel.ptr,
                                          bodies_buf.ptr, num_bodies, sdf_pool_buf.ptr) ||
                        !launch_grid(fn_body_drag_bodies, 1, 1, bodies_buf.ptr, num_bodies) ||
                        !launch_particles(fn_body_drag_particles, capacity, active.ptr, pos.ptr, vel.ptr,
                                          bodies_buf.ptr, num_bodies, sdf_pool_buf.ptr, grid)) {
                        return false;
                    }
                }
            }

            if (xsph_blend > 0.0f || vort_eps_dt > 0.0f) {
                if (!rebuild_grid(pos.ptr)) return false;
                if (vort_eps_dt > 0.0f &&
                    !launch_particles(fn_vorticity, capacity, active.ptr, pos.ptr, vel.ptr, omega_buf.ptr,
                                      grid, heads.ptr, links.ptr)) {
                    return false;
                }
                if (!launch_particles(fn_velocity_post, capacity, active.ptr, pos.ptr, vel.ptr,
                                      vort_eps_dt > 0.0f ? omega_buf.ptr : CUdeviceptr(0),
                                      vel_tmp.ptr, grid, heads.ptr, links.ptr,
                                      xsph_blend, vort_eps_dt, obs_clearance,
                                      bvh_nodes_buf.ptr, num_bvh_nodes, obs_tris_buf.ptr)) {
                    return false;
                }
                std::swap(vel, vel_tmp);
            }
        }

        const size_t vec_bytes = particle_vec_bytes();
        const size_t int_bytes = particle_int_bytes();
        auto* active_host = staging_active();
        auto* status_host = staging_status();
        auto* bodies_host = staging_bodies();

        if (!check_cuda(g_cuda.cuMemcpyDtoHAsync_v2(staging.ptr, pos.ptr, vec_bytes, stream), "Read liquid positions") ||
            !check_cuda(g_cuda.cuMemcpyDtoHAsync_v2(active_host, active.ptr, int_bytes, stream), "Read liquid active flags") ||
            !check_cuda(g_cuda.cuMemcpyDtoHAsync_v2(status_host, status.ptr, sizeof(*status_host), stream), "Read liquid status") ||
            (num_bodies > 0 && !check_cuda(g_cuda.cuMemcpyDtoHAsync_v2(bodies_host, bodies_buf.ptr,
                size_t(num_bodies) * sizeof(FluidBodyState), stream), "Read liquid rigid bodies")) ||
            !check_cuda(g_cuda.cuStreamSynchronize(stream), "CUDA liquid frame")) {
            return false;
        }
        if ((*status_host & 2u) != 0) {
            return fail("Liquid produced non-finite positions; check scene scale and velocities");
        }

        const auto* local_pos = static_cast<const FluidVec3*>(staging.ptr);
        const FluidVec3 inactive_world{
            params.lower.x,
            params.lower.y,
            std::fma(FLUID_INACTIVE_Z, params.spacing, params.lower.z)
        };
        int active_total = 0;
        for (int i = 0; i < capacity; ++i) {
            if (active_host[i]) {
                to_world(local_pos[i], output + 3 * i);
                ++active_total;
            } else {
                output[3 * i + 0] = inactive_world.x;
                output[3 * i + 1] = inactive_world.y;
                output[3 * i + 2] = inactive_world.z;
            }
        }
        if (out_active_count) *out_active_count = active_total;
        if (num_bodies > 0 && out_poses) {
            for (int b = 0; b < num_bodies; ++b) {
                to_world(bodies_host[b].com, &out_poses[b].pos.x);
                out_poses[b].rot = bodies_host[b].rot;
            }
        }
        failed = false;
        return true;
    }
};

}  // namespace

GPUXPBD_API int gpuxpbd_fluid_abi_version() { return GPUXPBD_FLUID_ABI_VERSION; }
GPUXPBD_API int gpuxpbd_fluid_sizeof_params() { return sizeof(GpuXpbdFluidParams); }
GPUXPBD_API int gpuxpbd_fluid_sizeof_body_desc() { return sizeof(GpuXpbdFluidBodyDesc); }
GPUXPBD_API int gpuxpbd_fluid_sizeof_body_pose() { return sizeof(GpuXpbdFluidBodyPose); }
GPUXPBD_API int gpuxpbd_fluid_sizeof_emitter_sample() { return sizeof(GpuXpbdFluidEmitterSample); }
GPUXPBD_API int gpuxpbd_fluid_sizeof_outflow() { return sizeof(GpuXpbdFluidOutflow); }
GPUXPBD_API int gpuxpbd_fluid_max_particles() { return GPUXPBD_FLUID_MAX_PARTICLES; }
GPUXPBD_API const char* gpuxpbd_fluid_last_error() { return g_last_error.c_str(); }

GPUXPBD_API int gpuxpbd_fluid_available() {
    try {
        CUdevice device = 0;
        int major = 0, minor = 0;
        return select_fluid_device(device, major, minor) ? 1 : 0;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return 0;
    }
}

GPUXPBD_API void* gpuxpbd_fluid_create(
    int capacity,
    int initial_count,
    const float* rest,
    const GpuXpbdFluidParams* p,
    int num_obs_verts,
    const float* obs_verts,
    int num_obs_tris,
    const int* obs_tris,
    int num_bodies,
    const GpuXpbdFluidBodyDesc* body_descs,
    const float* body_verts,
    int total_body_verts,
    const int* body_tris,
    int total_body_tris,
    int num_emit_samples,
    const GpuXpbdFluidEmitterSample* emit_samples,
    int num_outflows,
    const GpuXpbdFluidOutflow* outflows,
    GpuXpbdFluidBodyPose* out_initial_poses
) {
    try {
        if (capacity < 1 || capacity > GPUXPBD_FLUID_MAX_PARTICLES ||
            initial_count < 0 || initial_count > capacity ||
            (initial_count > 0 && !rest) || !p ||
            (initial_count == 0 && num_emit_samples <= 0)) {
            fail("Invalid CUDA liquid particle count or input buffers");
            return nullptr;
        }
        auto solver = std::make_unique<FluidSolver>(capacity, initial_count, *p);
        return solver->init(
            rest,
            num_obs_verts, obs_verts, num_obs_tris, obs_tris,
            num_bodies, body_descs, body_verts, total_body_verts, body_tris, total_body_tris,
            num_emit_samples, emit_samples, num_outflows, outflows, out_initial_poses
        ) ? solver.release() : nullptr;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return nullptr;
    }
}

GPUXPBD_API int gpuxpbd_fluid_step(
    void* handle,
    int frame_index,
    int capacity_check,
    float* output,
    GpuXpbdFluidBodyPose* out_poses,
    int* out_active_count
) {
    try {
        auto* s = static_cast<FluidSolver*>(handle);
        if (!s || !output || capacity_check < s->capacity || (s->num_bodies > 0 && !out_poses)) {
            fail("Invalid CUDA liquid output buffer");
            return 0;
        }
        return s->step(frame_index, output, out_poses, out_active_count) ? 1 : 0;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return 0;
    }
}

GPUXPBD_API void gpuxpbd_fluid_destroy(void* handle) {
    delete static_cast<FluidSolver*>(handle);
}
