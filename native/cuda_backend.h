// SPDX-License-Identifier: GPL-2.0-or-later
// NVIDIA CUDA Driver API Fast-Path Backend (sm_89 SASS CUBIN / PTX + CUgraphExec + Pinned DMA)

#pragma once

#include "cuda_driver.h"
#if defined(__APPLE__)
constexpr int EMBEDDED_CUBIN_MAJOR = 0;
constexpr int EMBEDDED_CUBIN_MINOR = 0;
alignas(16) static const unsigned char g_embedded_cubin[1] = {0};
alignas(16) static const unsigned char g_embedded_ptx[1] = {0};
#else
#include "embedded_kernels.h"
#endif
#include "solver_interface.h"

#include <bit>
#include <chrono>
#include <cstring>

struct CudaClothStateBuffers {
    DevBuffer render_to_sim, sim_to_render_rep, garment_id, garment_configs;
    DevBuffer render_pin_in, render_pos_out, render_stretch_out;
    DevBuffer pos, prev_pos, rest_pos, vel, vel_pred, ext_force;
    DevBuffer inv_mass, inv_mass_eff, pin_weight, pin_prev, pin_curr, pin_lambdas;
    DevBuffer sim_tris, tether_anchor, tether_dist;
    DevBuffer stretch_vert_mult, thick_mult, fric_mult, garment_max_stretch_bits, sim_vert_stretch_bits;
    DevBuffer force_effectors, garment_eff_mask, garment_ref_vert, garment_denom_ref, vol_accum_fp;

    void free_all() {
        render_to_sim.free(); sim_to_render_rep.free(); garment_id.free(); garment_configs.free();
        render_pin_in.free(); render_pos_out.free(); render_stretch_out.free();
        pos.free(); prev_pos.free(); rest_pos.free(); vel.free(); vel_pred.free(); ext_force.free();
        inv_mass.free(); inv_mass_eff.free(); pin_weight.free(); pin_prev.free(); pin_curr.free(); pin_lambdas.free();
        sim_tris.free(); tether_anchor.free(); tether_dist.free();
        stretch_vert_mult.free(); thick_mult.free(); fric_mult.free(); garment_max_stretch_bits.free(); sim_vert_stretch_bits.free();
        force_effectors.free(); garment_eff_mask.free(); garment_ref_vert.free(); garment_denom_ref.free(); vol_accum_fp.free();
    }
};

struct CudaConstraintBuffers {
    DevBuffer stretch_pairs, stretch_lengths, stretch_comp_mult, stretch_lambdas;
    DevBuffer bend_quads, bend_rest_info, bend_comp_mult, bend_lambdas;
    DevBuffer sew_pairs, sew_lengths, sew_comp_mult, sew_lambdas;
    DevBuffer jacobi_delta, jacobi_counts;
    DevBuffer bend_accum_xyz, bend_accum_cnt;

    void free_all() {
        stretch_pairs.free(); stretch_lengths.free(); stretch_comp_mult.free(); stretch_lambdas.free();
        bend_quads.free(); bend_rest_info.free(); bend_comp_mult.free(); bend_lambdas.free();
        sew_pairs.free(); sew_lengths.free(); sew_comp_mult.free(); sew_lambdas.free();
        jacobi_delta.free(); jacobi_counts.free();
        bend_accum_xyz.free(); bend_accum_cnt.free();
    }
};

struct CudaSelfCollisionBuffers {
    DevBuffer sh_counts, sh_starts, sh_write_heads, sh_garment_padding, sh_block_sums, sh_sorted_refs;
    DevBuffer comp_id, sc_edge_pairs, sc_nbr_offsets, sc_nbr_ids;
    DevBuffer sc_accum_xyz, sc_accum_cnt, sc_normal, sc_pushed;
    int sh_table_size = GPUXPBD_SH_TABLE_SIZE;
    int num_edges = 0;

    void free_all() {
        sh_counts.free(); sh_starts.free(); sh_write_heads.free(); sh_garment_padding.free(); sh_block_sums.free(); sh_sorted_refs.free();
        comp_id.free(); sc_edge_pairs.free(); sc_nbr_offsets.free(); sc_nbr_ids.free();
        sc_accum_xyz.free(); sc_accum_cnt.free(); sc_normal.free(); sc_pushed.free();
        sh_table_size = GPUXPBD_SH_TABLE_SIZE;
    }
};

struct CudaColliderBvhBuffers {
    DevBuffer coll_prev, coll_curr, coll_pos_prev_sub, coll_pos, coll_vel;
    DevBuffer coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask, coll_tri_normals, coll_weld_normals, coll_tris;
    DevBuffer bvh_left, bvh_right, bvh_parent, bvh_tri, tri_to_leaf, bvh_min, bvh_max, bvh_visit;
    DevBuffer rest_clearance, contact_active, contact_point, contact_normal, contact_vel, contact_pushed;
    DevBuffer coll_tri_mat;

    void free_all() {
        coll_prev.free(); coll_curr.free(); coll_pos_prev_sub.free(); coll_pos.free(); coll_vel.free();
        coll_raw_to_weld.free(); coll_tri_adj.free(); coll_tri_open_mask.free(); coll_tri_normals.free(); coll_weld_normals.free(); coll_tris.free();
        bvh_left.free(); bvh_right.free(); bvh_parent.free(); bvh_tri.free(); tri_to_leaf.free(); bvh_min.free(); bvh_max.free(); bvh_visit.free();
        rest_clearance.free(); contact_active.free(); contact_point.free(); contact_normal.free(); contact_vel.free(); contact_pushed.free();
        coll_tri_mat.free();
    }
};

class CudaSolverBackend final : public IGpuSolverBackend {
public:
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    bool using_native_cubin = false;

    CUfunction fn_gather_pins = nullptr, fn_copy_vec3 = nullptr;
    CUfunction fn_interp_coll = nullptr, fn_build_coll_leaves = nullptr, fn_norm_coll = nullptr, fn_refit_bvh = nullptr;
    CUfunction fn_aerodynamics = nullptr, fn_predict = nullptr;
    CUfunction fn_solve_gs = nullptr, fn_solve_jacobi = nullptr, fn_apply_jacobi = nullptr;
    CUfunction fn_solve_bend_gs = nullptr, fn_solve_bend_jacobi = nullptr, fn_apply_bend = nullptr;
    CUfunction fn_pins_tethers = nullptr;
    CUfunction fn_sh_count = nullptr, fn_sh_scan_blocks = nullptr, fn_sh_scan_top = nullptr, fn_sh_scan_add = nullptr;
    CUfunction fn_sh_scatter = nullptr, fn_sh_solve_sc = nullptr, fn_sh_solve_ee = nullptr, fn_sh_apply_sc = nullptr;
    CUfunction fn_init_cloth_side = nullptr, fn_detect_contacts = nullptr, fn_solve_contacts = nullptr;
    CUfunction fn_vol_accum = nullptr, fn_vol_denom = nullptr, fn_vol_apply = nullptr;
    CUfunction fn_update_vel = nullptr, fn_reduce_stretch = nullptr, fn_scatter_render = nullptr;

    CudaClothStateBuffers state;
    CudaConstraintBuffers cons;
    CudaSelfCollisionBuffers sc;
    CudaColliderBvhBuffers coll;

    PinnedBuffer h_pin_pinned, h_coll_pinned, h_out_pinned, h_stretch_pinned, h_vert_stretch_pinned;
    CUgraphExec graph_exec = nullptr;
    bool graph_dirty = true;
    bool cloth_side_dirty = false;
    bool has_stepped = false;
    bool recorded_pin_moved = false;
    bool recorded_coll_moved = false;
    bool recorded_has_any_pins = false;
    int recorded_num_effectors = 0;
    int stable_param_steps = 0;

    ~CudaSolverBackend() override {
        free_all();
    }

    int backend_kind() const override { return GPUXPBD_BACKEND_CUDA; }
    int shader_code_tag() const override { return using_native_cubin ? 1 : 0; }

    void invalidate_schedule() override {
        graph_dirty = true;
        stable_param_steps = 0;
    }

    void destroy_graph() {
        if (graph_exec && g_cuda.cuGraphExecDestroy) {
            g_cuda.cuGraphExecDestroy(graph_exec);
        }
        graph_exec = nullptr;
        graph_dirty = true;
        stable_param_steps = 0;
    }

    void launch_1d(CUfunction fn, int total_threads, void** args, int block_size = 256) {
        if (total_threads <= 0) return;
        unsigned int grid = static_cast<unsigned int>((total_threads + block_size - 1) / block_size);
        g_cuda.cuLaunchKernel(
            fn, grid, 1, 1,
            static_cast<unsigned int>(block_size), 1, 1,
            0, stream, args, nullptr
        );
    }

    template <typename ArgsStruct>
    void launch_typed_1d(CUfunction fn, int total_threads, const ArgsStruct& args, int block_size = 256) {
        if (total_threads <= 0) return;
        ArgsStruct local_copy = args;
        void* kargs[] = { &local_copy };
        launch_1d(fn, total_threads, kargs, block_size);
    }

    void refresh_collider_bvh_and_cloth_side(const SolverCommon& c) {
        coll.contact_active.zero_d32(stream);
        coll.contact_pushed.zero_d32(stream);
        sc.sc_pushed.zero_d32(stream);
        int nv = c.num_sim_verts;
        int ncv = c.num_coll_verts;
        int nct = c.num_coll_tris;
        int nwv = c.num_weld_coll_verts;

        if (ncv > 0 && nct > 0 && nwv > 0) {
            int n_interp = std::max(ncv, nwv);
            float alpha_prev = 0.0f, alpha = 1.0f, inv_fdt = 0.0f;
            void* ic_args[] = {
                &ncv, &nwv, &alpha_prev, &alpha, &inv_fdt,
                &coll.coll_prev.ptr, &coll.coll_curr.ptr,
                &coll.coll_pos_prev_sub.ptr, &coll.coll_pos.ptr, &coll.coll_vel.ptr, &coll.coll_weld_normals.ptr
            };
            launch_1d(fn_interp_coll, n_interp, ic_args);

            coll.bvh_visit.zero_d32(stream);
            float pad = std::max(1e-6f, c.collider_avg_edge * 0.04f);
            void* bl_args[] = {
                &nct, &pad,
                &coll.coll_tris.ptr, &coll.coll_raw_to_weld.ptr, &coll.coll_tri_open_mask.ptr,
                &coll.coll_pos.ptr, &coll.tri_to_leaf.ptr,
                &coll.coll_tri_normals.ptr, &coll.coll_weld_normals.ptr,
                &coll.bvh_min.ptr, &coll.bvh_max.ptr
            };
            launch_1d(fn_build_coll_leaves, nct, bl_args);

            void* nc_args[] = {&nwv, &coll.coll_weld_normals.ptr};
            launch_1d(fn_norm_coll, nwv, nc_args);

            void* rf_args[] = {
                &nct, &coll.tri_to_leaf.ptr,
                &coll.bvh_parent.ptr, &coll.bvh_left.ptr, &coll.bvh_right.ptr,
                &coll.bvh_visit.ptr, &coll.bvh_min.ptr, &coll.bvh_max.ptr
            };
            launch_1d(fn_refit_bvh, nct, rf_args);

            refresh_cloth_side_only(c);
        } else if (nv > 0) {
            const size_t n = static_cast<size_t>(nv);
            g_cuda.cuMemsetD32Async(sc.comp_id.ptr + n * sizeof(int), 1u, n, stream);
            g_cuda.cuMemsetD32Async(sc.comp_id.ptr + 2 * n * sizeof(int), 0u, n, stream);
            g_cuda.cuMemsetD32Async(coll.rest_clearance.ptr, std::bit_cast<unsigned int>(1e6f), n * c.collider_rc_slots(), stream);
            cloth_side_dirty = false;
        }
    }

    void refresh_cloth_side_only(const SolverCommon& c) {
        int nv = c.num_sim_verts;
        int ncv = c.num_coll_verts;
        int nct = c.num_coll_tris;
        int nwv = c.num_weld_coll_verts;
        if (nv > 0 && ncv > 0 && nct > 0 && nwv > 0) {
            ClothSidePush pc{nv, c.num_cloth_components, pack_cloth_side_pass(c.collider_component_count(), 0), c.max_coll_tri_margin};
            void* side_args[] = {
                &pc.num_verts, &pc.rc_slots, &pc.pass, &pc.max_coll_margin, &state.pos.ptr,
                &coll.coll_tris.ptr, &coll.coll_raw_to_weld.ptr, &coll.coll_tri_adj.ptr, &coll.coll_tri_open_mask.ptr,
                &coll.coll_pos.ptr, &coll.coll_tri_normals.ptr, &coll.coll_weld_normals.ptr,
                &coll.bvh_min.ptr, &coll.bvh_max.ptr, &coll.bvh_left.ptr, &coll.bvh_right.ptr, &coll.bvh_tri.ptr,
                &sc.comp_id.ptr, &coll.rest_clearance.ptr,
                &state.garment_id.ptr, &state.garment_configs.ptr, &state.thick_mult.ptr, &coll.coll_tri_mat.ptr
            };
            launch_1d(fn_init_cloth_side, c.num_cloth_components, side_args);
            pc.rc_slots = c.collider_rc_slots();
            for (int pass_op = 1; pass_op <= 2; ++pass_op) {
                pc.pass = pack_cloth_side_pass(c.collider_component_count(), pass_op);
                launch_1d(fn_init_cloth_side, nv, side_args);
            }
        }
        cloth_side_dirty = false;
    }

    bool init(
        const SolverCommon& c,
        const PreparedClothTopology& topo,
        const PreparedColliderTopology* coll_prep,
        const float* coll_verts_init,
        const int* coll_tris_init
    ) override {
        if (c.num_sim_tris > self_collision_max_tris) {
            g_last_error = "Cloth triangle count exceeds the self-collision scan index capacity";
            return false;
        }
        if (c.collider_component_count() > max_cloth_side_packed_coll_components) {
            g_last_error = "Collider component count exceeds the cloth-side push-constant packing limit";
            return false;
        }
        if (!g_cuda.load(g_last_error)) return false;
        if (!g_cuda.select_best_device(device, g_last_error) ||
            g_cuda.cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS) {
            if (g_last_error.empty()) g_last_error = "Failed to retain primary CUDA context";
            return false;
        }

        ContextGuard guard(context);
        if (!guard.active) {
            g_last_error = "Failed to push CUDA context";
            return false;
        }

        int maj = 0, min = 0;
        g_cuda.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
        g_cuda.cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);

        CUresult mod_rc = -1;
        if (maj == EMBEDDED_CUBIN_MAJOR && min == EMBEDDED_CUBIN_MINOR && sizeof(g_embedded_cubin) > 16) {
            mod_rc = g_cuda.cuModuleLoadData(&module, g_embedded_cubin);
            if (mod_rc == CUDA_SUCCESS) using_native_cubin = true;
        }
        if (mod_rc != CUDA_SUCCESS && sizeof(g_embedded_ptx) > 16) {
            mod_rc = g_cuda.cuModuleLoadData(&module, g_embedded_ptx);
            using_native_cubin = false;
        }
        if (mod_rc != CUDA_SUCCESS) {
            g_last_error = "cuModuleLoadData failed with code " + std::to_string(mod_rc);
            return false;
        }

        if (g_cuda.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            g_last_error = "cuStreamCreate failed";
            return false;
        }

        auto load_fn = [&](CUfunction& fn, const char* name) -> bool {
            if (g_cuda.cuModuleGetFunction(&fn, module, name) != CUDA_SUCCESS) {
                g_last_error = std::string("Missing CUDA kernel function: ") + name;
                return false;
            }
            return true;
        };

        if (!load_fn(fn_gather_pins, "gather_skinned_pins_kernel") ||
            !load_fn(fn_copy_vec3, "copy_vec3_array_kernel") ||
            !load_fn(fn_interp_coll, "interp_collider_verts_kernel") ||
            !load_fn(fn_build_coll_leaves, "build_collider_leaves_and_normals_kernel") ||
            !load_fn(fn_norm_coll, "normalize_collider_normals_kernel") ||
            !load_fn(fn_refit_bvh, "refit_bvh_bottom_up_kernel") ||
            !load_fn(fn_aerodynamics, "compute_aerodynamics_kernel") ||
            !load_fn(fn_predict, "predict_positions_kernel") ||
            !load_fn(fn_solve_gs, "solve_distance_color_gs_kernel") ||
            !load_fn(fn_solve_jacobi, "solve_distance_overflow_jacobi_kernel") ||
            !load_fn(fn_solve_bend_gs, "solve_dihedral_bend_gs_kernel") ||
            !load_fn(fn_solve_bend_jacobi, "solve_dihedral_bend_jacobi_kernel") ||
            !load_fn(fn_apply_bend, "apply_dihedral_bend_deltas_kernel") ||
            !load_fn(fn_apply_jacobi, "apply_jacobi_deltas_kernel") ||
            !load_fn(fn_pins_tethers, "solve_pins_and_tethers_kernel") ||
            !load_fn(fn_sh_count, "sh_count_cells_kernel") ||
            !load_fn(fn_sh_scan_blocks, "sh_scan_blocks_kernel") ||
            !load_fn(fn_sh_scan_top, "sh_scan_top_kernel") ||
            !load_fn(fn_sh_scan_add, "sh_scan_add_kernel") ||
            !load_fn(fn_sh_scatter, "sh_scatter_particles_kernel") ||
            !load_fn(fn_sh_solve_sc, "sh_solve_self_collision_kernel") ||
            !load_fn(fn_sh_solve_ee, "sh_solve_edge_edge_self_collision_kernel") ||
            !load_fn(fn_sh_apply_sc, "sh_apply_self_collision_kernel") ||
            !load_fn(fn_init_cloth_side, "init_cloth_collider_side_kernel") ||
            !load_fn(fn_detect_contacts, "detect_body_contacts_kernel") ||
            !load_fn(fn_solve_contacts, "solve_body_contact_planes_kernel") ||
            !load_fn(fn_vol_accum, "vol_accum_tris_kernel") ||
            !load_fn(fn_vol_denom, "vol_sum_denom_kernel") ||
            !load_fn(fn_vol_apply, "vol_apply_kernel") ||
            !load_fn(fn_update_vel, "update_velocities_kernel") ||
            !load_fn(fn_reduce_stretch, "reduce_garment_stretch_kernel") ||
            !load_fn(fn_scatter_render, "scatter_render_positions_kernel")) {
            return false;
        }

        int V = c.num_sim_verts;
        size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
        size_t rf1 = static_cast<size_t>(c.num_render_verts) * sizeof(float);
        size_t sv3 = static_cast<size_t>(V) * 3 * sizeof(float);
        size_t sf1 = static_cast<size_t>(V) * sizeof(float);
        size_t si1 = static_cast<size_t>(V) * sizeof(int);
        size_t gi_bytes = static_cast<size_t>(c.num_garments) * sizeof(int);

        bool ok = true;
        ok &= state.render_to_sim.upload(c.host_render_to_sim.data(), static_cast<size_t>(c.num_render_verts) * sizeof(int), stream);
        ok &= state.sim_to_render_rep.upload(topo.sim_to_render_rep.data(), si1, stream);
        ok &= state.garment_id.upload(topo.sim_garment_id.data(), si1, stream);
        ok &= state.garment_configs.upload(c.host_garments.data(), c.host_garments.size() * sizeof(GpuXpbdGarmentConfig), stream);
        ok &= state.render_pin_in.alloc(rv3);
        ok &= state.render_pos_out.alloc(rv3);
        ok &= state.render_stretch_out.alloc(rf1);

        ok &= state.pos.upload(topo.sim_pos.data(), sv3, stream);
        ok &= state.prev_pos.upload(topo.sim_pos.data(), sv3, stream);
        ok &= state.rest_pos.upload(topo.sim_pos.data(), sv3, stream);
        ok &= state.vel.alloc(sv3); state.vel.zero_d32(stream);
        ok &= state.vel_pred.alloc(sv3); state.vel_pred.zero_d32(stream);
        ok &= state.ext_force.alloc(sv3); state.ext_force.zero_d32(stream);
        ok &= state.inv_mass.upload(topo.inv_mass.data(), sf1, stream);
        ok &= state.inv_mass_eff.upload(topo.inv_mass.data(), sf1, stream);
        ok &= state.pin_weight.upload(topo.sim_pin.data(), sf1, stream);
        ok &= state.pin_prev.upload(topo.sim_pos.data(), sv3, stream);
        ok &= state.pin_curr.upload(topo.sim_pos.data(), sv3, stream);
        ok &= state.pin_lambdas.alloc(sf1); state.pin_lambdas.zero_d32(stream);

        ok &= coll.rest_clearance.alloc(sf1 * static_cast<size_t>(c.collider_rc_slots()));
        ok &= coll.contact_active.alloc(si1 * 2); coll.contact_active.zero_d32(stream);
        ok &= coll.contact_point.alloc(sv3 * 2); coll.contact_point.zero_d32(stream);
        ok &= coll.contact_normal.alloc(sv3 * 2); coll.contact_normal.zero_d32(stream);
        ok &= coll.contact_vel.alloc(sv3 * 2); coll.contact_vel.zero_d32(stream);
        ok &= coll.contact_pushed.alloc(sf1); coll.contact_pushed.zero_d32(stream);

        if (!topo.sim_tris.empty()) {
            ok &= state.sim_tris.upload(topo.sim_tris.data(), topo.sim_tris.size() * sizeof(int), stream);
        }

        ok &= state.tether_anchor.upload(topo.tether_anchor.data(), si1, stream);
        ok &= state.tether_dist.upload(topo.tether_dist.data(), sf1, stream);
        {
            std::vector<float> ones_v(V, 1.0f);
            ok &= state.stretch_vert_mult.upload(ones_v.data(), sf1, stream);
            ok &= state.thick_mult.upload(ones_v.data(), sf1, stream);
            ok &= state.fric_mult.upload(ones_v.data(), sf1, stream);
        }
        ok &= state.garment_max_stretch_bits.alloc(gi_bytes);
        state.garment_max_stretch_bits.zero_d32(stream);
        ok &= state.sim_vert_stretch_bits.alloc(si1);
        state.sim_vert_stretch_bits.zero_d32(stream);
        ok &= state.force_effectors.alloc(static_cast<size_t>(GPUXPBD_MAX_EFFECTORS) * sizeof(GpuXpbdForceEffector));
        state.force_effectors.zero_d32(stream);
        ok &= state.garment_eff_mask.alloc(static_cast<size_t>(std::max(1, c.num_garments)) * sizeof(uint32_t));
        state.garment_eff_mask.zero_d32(stream);
        ok &= state.garment_ref_vert.upload(c.garment_ref_vert.data(), gi_bytes, stream);
        ok &= state.garment_denom_ref.upload(c.garment_vol_denom_ref.data(), static_cast<size_t>(c.num_garments) * sizeof(float), stream);
        ok &= state.vol_accum_fp.alloc(static_cast<size_t>(c.num_garments) * 2 * sizeof(int));
        state.vol_accum_fp.zero_d32(stream);
        {
            size_t ctm_count = static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2;
            std::vector<float> def_ctm(ctm_count, -1.0f);
            ok &= coll.coll_tri_mat.upload(def_ctm.data(), ctm_count * sizeof(float), stream);
        }
        {
            unsigned int one_bits = std::bit_cast<unsigned int>(1.0f);
            if (state.render_stretch_out.ptr && c.num_render_verts > 0) {
                g_cuda.cuMemsetD32Async(state.render_stretch_out.ptr, one_bits, static_cast<size_t>(c.num_render_verts), stream);
            }
        }

        auto upload_edges = [&](const ColoredEdgeSet& cs, DevBuffer& dp, DevBuffer& dl, DevBuffer& dcm, DevBuffer& dlam) {
            if (cs.total_count() == 0) return true;
            bool c_ok = true;
            std::vector<float> ones_c(cs.rest_lengths.size(), 1.0f);
            c_ok &= dp.upload(cs.pairs.data(), cs.pairs.size() * sizeof(int), stream);
            c_ok &= dl.upload(cs.rest_lengths.data(), cs.rest_lengths.size() * sizeof(float), stream);
            c_ok &= dcm.upload(ones_c.data(), ones_c.size() * sizeof(float), stream);
            c_ok &= dlam.alloc(cs.rest_lengths.size() * sizeof(float));
            dlam.zero_d32(stream);
            return c_ok;
        };

        ok &= upload_edges(c.stretch_set, cons.stretch_pairs, cons.stretch_lengths, cons.stretch_comp_mult, cons.stretch_lambdas);
        ok &= upload_edges(c.sew_set, cons.sew_pairs, cons.sew_lengths, cons.sew_comp_mult, cons.sew_lambdas);

        if (c.bend_set.total_count() > 0) {
            size_t nb = static_cast<size_t>(c.bend_set.total_count());
            ok &= cons.bend_quads.upload(c.bend_set.quads.data(), c.bend_set.quads.size() * sizeof(int), stream);
            ok &= cons.bend_rest_info.upload(c.bend_set.rest_info.data(), c.bend_set.rest_info.size() * sizeof(float), stream);
            ok &= cons.bend_comp_mult.upload(c.bend_set.base_comp_mult.data(), nb * sizeof(float), stream);
            ok &= cons.bend_lambdas.alloc(nb * sizeof(float));
            cons.bend_lambdas.zero_d32(stream);
        }

        ok &= cons.jacobi_delta.alloc(sv3); cons.jacobi_delta.zero_d32(stream);
        ok &= cons.jacobi_counts.alloc(si1); cons.jacobi_counts.zero_d32(stream);
        ok &= cons.bend_accum_xyz.alloc(static_cast<size_t>(V) * 3 * sizeof(int)); cons.bend_accum_xyz.zero_d32(stream);
        ok &= cons.bend_accum_cnt.alloc(si1); cons.bend_accum_cnt.zero_d32(stream);

        sc.sh_table_size = self_collision_table_size(c.num_sim_tris);
        size_t sh_tbl_bytes = static_cast<size_t>(sc.sh_table_size) * sizeof(int);
        ok &= sc.sh_counts.alloc(self_collision_hash_bytes(sc.sh_table_size, c.num_sim_tris));
        ok &= sc.sh_starts.alloc(sh_tbl_bytes);
        ok &= sc.sh_write_heads.alloc(sh_tbl_bytes);
        const auto sh_padding = c.self_collision_padding(true);
        ok &= sc.sh_garment_padding.upload(sh_padding.data(), sh_padding.size() * sizeof(float), stream);
        ok &= sc.sh_block_sums.alloc(2048 * sizeof(int));
        ok &= sc.sh_sorted_refs.alloc(std::max(sizeof(uint32_t) * 4, self_collision_reference_bytes(c.num_sim_tris)));
        const size_t comp_bytes = cloth_component_bytes(V, c.num_cloth_components, c.collider_component_count());
        std::vector<int> components(comp_bytes / sizeof(int));
        std::copy(topo.comp_id.begin(), topo.comp_id.end(), components.begin());
        ok &= sc.comp_id.upload(components.data(), comp_bytes, stream);
        sc.num_edges = static_cast<int>(topo.sc_edge_pairs.size() / 2);
        if (sc.num_edges > 0) ok &= sc.sc_edge_pairs.upload(topo.sc_edge_pairs.data(), topo.sc_edge_pairs.size() * sizeof(int), stream);
        ok &= sc.sc_nbr_offsets.upload(topo.sc_nbr_offsets.data(), static_cast<size_t>(V + 1) * sizeof(int), stream);
        ok &= sc.sc_nbr_ids.upload(topo.sc_nbr_ids.data(), topo.sc_nbr_ids.size() * sizeof(int), stream);
        ok &= sc.sc_accum_xyz.alloc(static_cast<size_t>(V) * 3 * sizeof(int)); sc.sc_accum_xyz.zero_d32(stream);
        ok &= sc.sc_accum_cnt.alloc(si1); sc.sc_accum_cnt.zero_d32(stream);
        ok &= sc.sc_normal.alloc(sv3); sc.sc_normal.zero_d32(stream);
        ok &= sc.sc_pushed.alloc(sf1); sc.sc_pushed.zero_d32(stream);

        if (coll_prep && c.num_coll_verts > 0 && c.num_coll_tris > 0 && coll_verts_init && coll_tris_init) {
            size_t cv_bytes = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
            size_t wv_bytes = static_cast<size_t>(coll_prep->num_weld_verts) * 3 * sizeof(float);
            size_t ct_bytes = static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(int);
            size_t tf_bytes = static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(float);
            size_t n_int_bytes = static_cast<size_t>(coll_prep->num_bvh_nodes) * sizeof(int);
            size_t n_v3_bytes = static_cast<size_t>(coll_prep->num_bvh_nodes) * 3 * sizeof(float);

            ok &= coll.coll_prev.upload(coll_verts_init, cv_bytes, stream);
            ok &= coll.coll_curr.upload(coll_verts_init, cv_bytes, stream);
            ok &= coll.coll_pos_prev_sub.upload(coll_verts_init, cv_bytes, stream);
            ok &= coll.coll_pos.alloc(cv_bytes);
            ok &= coll.coll_vel.alloc(cv_bytes);
            ok &= coll.coll_raw_to_weld.upload(coll_prep->raw_to_weld.data(), static_cast<size_t>(c.num_coll_verts) * sizeof(int), stream);
            ok &= coll.coll_tri_adj.upload(coll_prep->tri_adj.data(), ct_bytes, stream);
            ok &= coll.coll_tri_open_mask.upload(coll_prep->tri_open_mask.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int), stream);
            ok &= coll.coll_tri_normals.alloc(tf_bytes);
            ok &= coll.coll_weld_normals.alloc(wv_bytes);
            ok &= coll.coll_tris.upload(coll_tris_init, ct_bytes, stream);

            ok &= coll.bvh_left.upload(coll_prep->bvh.left.data(), n_int_bytes, stream);
            ok &= coll.bvh_right.upload(coll_prep->bvh.right.data(), n_int_bytes, stream);
            ok &= coll.bvh_parent.upload(coll_prep->bvh.parent.data(), n_int_bytes, stream);
            ok &= coll.bvh_tri.upload(coll_prep->bvh.tri_idx.data(), n_int_bytes, stream);
            ok &= coll.tri_to_leaf.upload(coll_prep->bvh.tri_to_leaf.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int), stream);
            ok &= coll.bvh_min.alloc(n_v3_bytes);
            ok &= coll.bvh_max.alloc(n_v3_bytes);
            ok &= coll.bvh_visit.alloc(n_int_bytes);
        }

        if (ok) {
            refresh_collider_bvh_and_cloth_side(c);
        }

        h_pin_pinned.alloc(rv3);
        h_out_pinned.alloc(rv3);
        h_stretch_pinned.alloc(gi_bytes);
        h_vert_stretch_pinned.alloc(rf1);
        if (c.num_coll_verts > 0) {
            h_coll_pinned.alloc(static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float));
        }

        graph_dirty = true;
        g_cuda.cuStreamSynchronize(stream);
        if (!ok) {
            g_last_error = "CUDA GPU memory allocation failed during solver creation";
        }
        return ok;
    }

    bool upload_garment_configs(const SolverCommon& c, bool clear_contacts) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        if (!state.garment_configs.upload(
                c.host_garments.data(),
                c.host_garments.size() * sizeof(GpuXpbdGarmentConfig),
                stream
            )) {
            return false;
        }
        const auto sh_padding = c.self_collision_padding();
        const bool uploaded = sc.sh_garment_padding.upload(sh_padding.data(), sh_padding.size() * sizeof(float), stream);
        invalidate_schedule();
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        if (clear_contacts) {
            coll.contact_active.zero_d32(stream);
            coll.contact_pushed.zero_d32(stream);
            sc.sc_pushed.zero_d32(stream);
        }
        return g_cuda.cuStreamSynchronize(stream) == CUDA_SUCCESS && uploaded;
    }

    bool upload_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_edge_mult,
        const std::vector<float>& bend_hinge_mult,
        const std::vector<float>& sim_stretch,
        const std::vector<float>& sim_thick,
        const std::vector<float>& sim_fric
    ) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        bool ok = true;
        if (!stretch_edge_mult.empty()) {
            ok &= cons.stretch_comp_mult.upload(stretch_edge_mult.data(), stretch_edge_mult.size() * sizeof(float), stream);
        }
        if (!bend_hinge_mult.empty()) {
            ok &= cons.bend_comp_mult.upload(bend_hinge_mult.data(), bend_hinge_mult.size() * sizeof(float), stream);
        }
        size_t vf_bytes = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
        ok &= state.stretch_vert_mult.upload(sim_stretch.data(), vf_bytes, stream);
        ok &= state.thick_mult.upload(sim_thick.data(), vf_bytes, stream);
        ok &= state.fric_mult.upload(sim_fric.data(), vf_bytes, stream);
        const auto sh_padding = c.self_collision_padding();
        ok &= sc.sh_garment_padding.upload(sh_padding.data(), sh_padding.size() * sizeof(float), stream);
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        invalidate_schedule();
        g_cuda.cuStreamSynchronize(stream);
        return ok;
    }

    bool upload_extra_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_rest_lens,
        const std::vector<float>& tether_dists,
        const std::vector<float>& sim_inv_mass
    ) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        bool ok = true;
        if (!stretch_rest_lens.empty()) {
            ok &= cons.stretch_lengths.upload(stretch_rest_lens.data(), stretch_rest_lens.size() * sizeof(float), stream);
        }
        if (!tether_dists.empty()) {
            ok &= state.tether_dist.upload(tether_dists.data(), tether_dists.size() * sizeof(float), stream);
        }
        if (!sim_inv_mass.empty()) {
            size_t vf = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
            ok &= state.inv_mass.upload(sim_inv_mass.data(), vf, stream);
            ok &= state.inv_mass_eff.upload(sim_inv_mass.data(), vf, stream);
        }
        invalidate_schedule();
        g_cuda.cuStreamSynchronize(stream);
        return ok;
    }

    bool upload_collider_tri_props(
        const SolverCommon& c,
        const std::vector<float>& tri_margin_fric
    ) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        size_t ctm_count = static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2;
        bool ok = true;
        if (tri_margin_fric.size() >= ctm_count) {
            ok &= coll.coll_tri_mat.upload(tri_margin_fric.data(), ctm_count * sizeof(float), stream);
        } else {
            std::vector<float> def_ctm(ctm_count, -1.0f);
            ok &= coll.coll_tri_mat.upload(def_ctm.data(), ctm_count * sizeof(float), stream);
        }
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        invalidate_schedule();
        g_cuda.cuStreamSynchronize(stream);
        return ok;
    }

    bool upload_force_effectors(const SolverCommon& c) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        int n_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));
        if (n_eff > 0) {
            if (!state.force_effectors.upload(c.host_effectors.data(), static_cast<size_t>(n_eff) * sizeof(GpuXpbdForceEffector), stream)) {
                return false;
            }
        }
        if (n_eff != recorded_num_effectors) {
            invalidate_schedule();
        }
        return true;
    }

    bool upload_garment_effector_masks(const SolverCommon& c) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        size_t n = std::max<size_t>(1, c.host_garment_eff_masks.size());
        if (c.host_garment_eff_masks.empty()) {
            state.garment_eff_mask.zero_d32(stream);
            return true;
        }
        return state.garment_eff_mask.upload(c.host_garment_eff_masks.data(), n * sizeof(uint32_t), stream);
    }

    bool upload_pin_weights(const SolverCommon& c, const std::vector<float>& sim_pin) override {
        ContextGuard guard(context);
        if (!guard.active) return false;
        int nv = c.num_sim_verts;
        size_t sf1 = static_cast<size_t>(nv) * sizeof(float);
        if (!state.pin_weight.upload(sim_pin.data(), sf1, stream)) return false;
        if (nv > 0) {
            void* c_prev[] = {&nv, &state.pos.ptr, &state.pin_prev.ptr};
            launch_1d(fn_copy_vec3, nv, c_prev);
            void* c_curr[] = {&nv, &state.pos.ptr, &state.pin_curr.ptr};
            launch_1d(fn_copy_vec3, nv, c_curr);
        }
        state.pin_lambdas.zero_d32(stream);
        if (c.has_any_pins != recorded_has_any_pins) {
            invalidate_schedule();
        }
        g_cuda.cuStreamSynchronize(stream);
        return true;
    }

    bool read_vertex_stretch_ratios(const SolverCommon& c, float* out_render_ratios) override {
        if (!out_render_ratios || c.num_render_verts <= 0) return false;
        ContextGuard guard(context);
        if (!guard.active) return false;
        size_t rf1 = static_cast<size_t>(c.num_render_verts) * sizeof(float);
        if (h_vert_stretch_pinned.ptr && h_vert_stretch_pinned.bytes == rf1) {
            g_cuda.cuMemcpyDtoHAsync_v2(h_vert_stretch_pinned.ptr, state.render_stretch_out.ptr, rf1, stream);
            g_cuda.cuStreamSynchronize(stream);
            std::memcpy(out_render_ratios, h_vert_stretch_pinned.ptr, rf1);
        } else {
            g_cuda.cuMemcpyDtoHAsync_v2(out_render_ratios, state.render_stretch_out.ptr, rf1, stream);
            g_cuda.cuStreamSynchronize(stream);
        }
        return true;
    }

    bool reset_state(
        const SolverCommon& c,
        const float* initial_render_positions,
        const float* initial_collider_positions
    ) override {
        ContextGuard guard(context);
        if (!guard.active) return false;

        int nv = c.num_sim_verts;
        if (initial_render_positions) {
            size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
            if (!state.render_pin_in.upload(initial_render_positions, rv3, stream)) return false;
            void* gargs[] = {&nv, &state.sim_to_render_rep.ptr, &state.render_pin_in.ptr, &state.pos.ptr};
            launch_1d(fn_gather_pins, nv, gargs);
        } else {
            // Pure device-to-device restore from resident rest_pos (zero CPU copy & zero PCIe transfer)
            void* cr[] = {&nv, &state.rest_pos.ptr, &state.pos.ptr};
            launch_1d(fn_copy_vec3, nv, cr);
        }

        void* c1[] = {&nv, &state.pos.ptr, &state.prev_pos.ptr};
        launch_1d(fn_copy_vec3, nv, c1);
        void* c2[] = {&nv, &state.pos.ptr, &state.pin_prev.ptr};
        launch_1d(fn_copy_vec3, nv, c2);
        void* c3[] = {&nv, &state.pos.ptr, &state.pin_curr.ptr};
        launch_1d(fn_copy_vec3, nv, c3);

        state.vel.zero_d32(stream);
        state.vel_pred.zero_d32(stream);
        state.ext_force.zero_d32(stream);

        if (initial_collider_positions && c.num_coll_verts > 0) {
            size_t cv3 = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
            coll.coll_prev.upload(initial_collider_positions, cv3, stream);
            coll.coll_curr.upload(initial_collider_positions, cv3, stream);
            coll.coll_pos_prev_sub.upload(initial_collider_positions, cv3, stream);
        }

        refresh_collider_bvh_and_cloth_side(c);
        g_cuda.cuStreamSynchronize(stream);
        return true;
    }

    void solve_distance_group(
        const SolverCommon& c,
        const ColoredEdgeSet& cset,
        DevBuffer& d_pairs,
        DevBuffer& d_lengths,
        DevBuffer& d_comp_mult,
        DevBuffer& d_lambdas,
        int is_first_iter,
        int constraint_kind,
        float inv_dt2
    ) {
        if (cset.total_count() == 0) return;

        DistanceSolveArgs dargs{};
        dargs.pairs = d_pairs.ptr;
        dargs.rest_lengths = d_lengths.ptr;
        dargs.comp_mult = d_comp_mult.ptr;
        dargs.garment_id = state.garment_id.ptr;
        dargs.garments = state.garment_configs.ptr;
        dargs.inv_mass_eff = state.inv_mass_eff.ptr;
        dargs.prev_pos = state.prev_pos.ptr;
        dargs.lambdas = d_lambdas.ptr;
        dargs.pos = state.pos.ptr;
        dargs.jacobi_delta = cons.jacobi_delta.ptr;
        dargs.jacobi_counts = cons.jacobi_counts.ptr;
        dargs.is_first_iter = is_first_iter;
        dargs.constraint_kind = constraint_kind;
        dargs.inv_dt2 = inv_dt2;
        dargs.sew_scale_override = -1.0f;

        int num_colors = cset.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int offset = cset.color_offsets[col];
            int count = cset.color_offsets[col + 1] - offset;
            if (count <= 0) continue;
            dargs.offset = offset;
            dargs.count = count;
            launch_typed_1d(fn_solve_gs, count, dargs);
        }

        if (cset.overflow_count > 0) {
            dargs.offset = cset.overflow_offset;
            dargs.count = cset.overflow_count;
            launch_typed_1d(fn_solve_jacobi, cset.overflow_count, dargs);

            int nv = c.num_sim_verts;
            float j_omega = 1.0f;
            void* aargs[] = {&nv, &j_omega, &cons.jacobi_delta.ptr, &cons.jacobi_counts.ptr, &state.pos.ptr};
            launch_1d(fn_apply_jacobi, nv, aargs);
        }
    }

    void solve_dihedral_bend_group(const SolverCommon& c, int is_first_iter, float inv_dt2) {
        if (c.bend_set.total_count() == 0) return;

        DihedralBendArgs bargs{};
        bargs.quads = cons.bend_quads.ptr;
        bargs.rest_info = cons.bend_rest_info.ptr;
        bargs.comp_mult = cons.bend_comp_mult.ptr;
        bargs.garment_id = state.garment_id.ptr;
        bargs.garments = state.garment_configs.ptr;
        bargs.inv_mass_eff = state.inv_mass_eff.ptr;
        bargs.prev_pos = state.prev_pos.ptr;
        bargs.pos = state.pos.ptr;
        bargs.lambdas = cons.bend_lambdas.ptr;
        bargs.bend_accum_xyz = cons.bend_accum_xyz.ptr;
        bargs.bend_accum_cnt = cons.bend_accum_cnt.ptr;
        bargs.is_first_iter = is_first_iter;
        bargs.inv_dt2 = inv_dt2;

        int num_colors = c.bend_set.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int offset = c.bend_set.color_offsets[col];
            int count = c.bend_set.color_offsets[col + 1] - offset;
            if (count <= 0) continue;
            bargs.offset = offset;
            bargs.count = count;
            launch_typed_1d(fn_solve_bend_gs, count, bargs);
        }

        if (c.bend_set.overflow_count > 0) {
            bargs.offset = c.bend_set.overflow_offset;
            bargs.count = c.bend_set.overflow_count;
            launch_typed_1d(fn_solve_bend_jacobi, c.bend_set.overflow_count, bargs);

            int nv = c.num_sim_verts;
            float bend_omega = 1.0f;
            void* aargs[] = {&nv, &bend_omega, &cons.bend_accum_xyz.ptr, &cons.bend_accum_cnt.ptr, &state.pos.ptr};
            launch_1d(fn_apply_bend, nv, aargs);
        }
    }

    void enqueue_simulation_kernels(const SolverCommon& c, bool pin_moved, bool coll_moved) {
        const GpuXpbdParams& p = c.params;
        int nv = c.num_sim_verts;
        int nt = c.num_sim_tris;
        int nrv = c.num_render_verts;
        int ncv = c.num_coll_verts;
        int nct = c.num_coll_tris;
        int nwv = c.num_weld_coll_verts;

        int substeps = std::max(1, p.substeps);
        int iters = std::max(1, p.constraint_iters);
        float frame_dt = std::max(1e-5f, p.frame_dt);
        float sub_dt = frame_dt / static_cast<float>(substeps);
        float inv_sub_dt = 1.0f / sub_dt;
        float inv_dt2 = 1.0f / (sub_dt * sub_dt + 1e-16f);
        float inv_frame_dt = 1.0f / frame_dt;

        bool any_aero = false, any_vol_constraint = false, any_body_cfg = false, any_ground = false;
        float max_margin_ref = 1e-4f;

        for (const auto& gc : c.host_garments) {
            if (gc.enable_wind || (gc.enable_pressure && std::abs(gc.pressure) > 1e-6f)) any_aero = true;
            if (gc.enable_pressure && std::abs(gc.rest_volume) > 1e-7f && gc.volume_compliance >= 0.0f) any_vol_constraint = true;
            if (gc.enable_body_collision) any_body_cfg = true;
            if (gc.enable_ground) any_ground = true;
            float mref = std::max(std::max(0.0f, gc.collision_margin), c.max_coll_tri_margin) +
                         std::max(0.0f, gc.cloth_thickness) * std::max(1.0f, c.max_thick_mult);
            max_margin_ref = std::max(max_margin_ref, mref);
        }
        int num_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));

        const SelfCollisionBounds bounds = c.self_collision_bounds();
        bool has_coll = (any_body_cfg && ncv > 0 && nct > 0 && nwv > 0);
        int hc = has_coll ? ((c.num_coll_comps > 1 || c.has_varied_coll_tri_margin) ? 2 : 1) : 0;

        float avg_e = std::max(1e-5f, c.cloth_avg_edge);
        float max_push_iter = std::min(avg_e * 0.95f, std::max(avg_e * 0.26f, std::max(avg_e * 0.60f, max_margin_ref * 0.80f)));

        int sc_interval = std::max(1, p.self_collision_interval);
        int sh_table_mask = sc.sh_table_size - 1;
        int sh_num_blocks = sc.sh_table_size / 1024;
        int num_stretch_edges = c.stretch_set.total_count();

        auto run_cloth_sc_pass = [&](int inter_only, bool include_ee) {
            {
                g_cuda.cuMemsetD32Async(sc.sh_counts.ptr, 0u, self_collision_hash_clear_words(sc.sh_table_size, bounds.any_inter), stream);
                SelfCollisionHashPush pc_sh = self_collision_hash_push(nt, sc.sh_table_size, bounds, inter_only != 0);
                void* cnt_args[] = {
                    &pc_sh.tri_count_flags, &pc_sh.table_size, &pc_sh.inv_base_cell, &pc_sh.inter_edge_cap,
                    &state.sim_tris.ptr, &state.garment_id.ptr, &state.pos.ptr,
                    &sc.sh_counts.ptr, &sc.sh_garment_padding.ptr
                };
                launch_1d(fn_sh_count, nt, cnt_args);

                void* sb_args[] = {&sc.sh_counts.ptr, &sc.sh_starts.ptr, &sc.sh_block_sums.ptr};
                g_cuda.cuLaunchKernel(
                    fn_sh_scan_blocks, static_cast<unsigned int>(sh_num_blocks), 1, 1,
                    512, 1, 1, 0, stream, sb_args, nullptr
                );

                void* st_args[] = {&sc.sh_block_sums.ptr, &sh_num_blocks};
                g_cuda.cuLaunchKernel(fn_sh_scan_top, 1, 1, 1, 512, 1, 1, 0, stream, st_args, nullptr);

                void* sa_args[] = {&sc.sh_block_sums.ptr, &sc.sh_starts.ptr, &sc.sh_write_heads.ptr};
                g_cuda.cuLaunchKernel(
                    fn_sh_scan_add, static_cast<unsigned int>(sh_num_blocks), 1, 1,
                    512, 1, 1, 0, stream, sa_args, nullptr
                );

                void* scat_args[] = {
                    &pc_sh.tri_count_flags, &pc_sh.table_size, &pc_sh.inter_edge_cap, &sc.sh_counts.ptr,
                    &sc.sh_write_heads.ptr, &sc.sh_sorted_refs.ptr
                };
                launch_1d(fn_sh_scatter, nt, scat_args);
            }

            sc.sc_accum_xyz.zero_d32(stream);
            sc.sc_accum_cnt.zero_d32(stream);

            SelfCollisionArgs sc_args{};
            sc_args.garment_id = state.garment_id.ptr;
            sc_args.comp_id = sc.comp_id.ptr;
            sc_args.garments = state.garment_configs.ptr;
            sc_args.edge_pairs = sc.sc_edge_pairs.ptr;
            sc_args.sim_tris = state.sim_tris.ptr;
            sc_args.pos = state.pos.ptr;
            sc_args.prev_pos = state.prev_pos.ptr;
            sc_args.sc_nbr_offsets = sc.sc_nbr_offsets.ptr;
            sc_args.sc_nbr_ids = sc.sc_nbr_ids.ptr;
            sc_args.inv_mass_eff = state.inv_mass_eff.ptr;
            sc_args.thick_mult = state.thick_mult.ptr;
            sc_args.fric_mult = state.fric_mult.ptr;
            sc_args.cell_starts = sc.sh_starts.ptr;
            sc_args.cell_counts = sc.sh_counts.ptr;
            sc_args.cell_garment_mask = sc.sh_counts.ptr;
            sc_args.sorted_tri_ids = sc.sh_sorted_refs.ptr;
            sc_args.sc_accum_xyz = sc.sc_accum_xyz.ptr;
            sc_args.sc_accum_cnt = sc.sc_accum_cnt.ptr;
            sc_args.num_items = nv;
            sc_args.inter_only = inter_only;
            sc_args.sh_table_mask = sh_table_mask;
            // The legacy private CUDA scalar slots carry the same material policy as the shader PC.
            sc_args.inter_min_diameter = SelfCollisionBounds::intra_floor;
            sc_args.max_eff_diam = bounds.max_diameter;
            sc_args.inv_cell_size = SelfCollisionBounds::inter_floor;
            sc_args.query_reach = SelfCollisionBounds::intra_cap;
            launch_typed_1d(fn_sh_solve_sc, nv, sc_args);

            if (include_ee && (inter_only ? bounds.any_inter : bounds.any_intra || bounds.any_inter) && sc.num_edges > 0) {
                sc_args.num_items = sc.num_edges;
                launch_typed_1d(fn_sh_solve_ee, sc.num_edges, sc_args);
            }

            void* app_args[] = {&nv, &sc.sc_accum_xyz.ptr, &sc.sc_accum_cnt.ptr, &state.pos.ptr, &sc.sc_normal.ptr, &sc.sc_pushed.ptr};
            launch_1d(fn_sh_apply_sc, nv, app_args);
        };

        for (int step = 0; step < substeps; ++step) {
            float alpha_prev = static_cast<float>(step) / static_cast<float>(substeps);
            float alpha = static_cast<float>(step + 1) / static_cast<float>(substeps);

            if (has_coll && coll_moved) {
                int n_interp = std::max(ncv, nwv);
                void* ic_args[] = {
                    &ncv, &nwv, &alpha_prev, &alpha, &inv_frame_dt,
                    &coll.coll_prev.ptr, &coll.coll_curr.ptr,
                    &coll.coll_pos_prev_sub.ptr, &coll.coll_pos.ptr, &coll.coll_vel.ptr, &coll.coll_weld_normals.ptr
                };
                launch_1d(fn_interp_coll, n_interp, ic_args);

                coll.bvh_visit.zero_d32(stream);
                float pad = std::max(1e-6f, c.collider_avg_edge * 0.04f);
                void* bl_args[] = {
                    &nct, &pad,
                    &coll.coll_tris.ptr, &coll.coll_raw_to_weld.ptr, &coll.coll_tri_open_mask.ptr,
                    &coll.coll_pos.ptr, &coll.tri_to_leaf.ptr,
                    &coll.coll_tri_normals.ptr, &coll.coll_weld_normals.ptr,
                    &coll.bvh_min.ptr, &coll.bvh_max.ptr
                };
                launch_1d(fn_build_coll_leaves, nct, bl_args);

                void* nc_args[] = {&nwv, &coll.coll_weld_normals.ptr};
                launch_1d(fn_norm_coll, nwv, nc_args);

                void* rf_args[] = {
                    &nct, &coll.tri_to_leaf.ptr,
                    &coll.bvh_parent.ptr, &coll.bvh_left.ptr, &coll.bvh_right.ptr,
                    &coll.bvh_visit.ptr, &coll.bvh_min.ptr, &coll.bvh_max.ptr
                };
                launch_1d(fn_refit_bvh, nct, rf_args);
            }

            if (any_aero && nt > 0) {
                AeroKernelArgs aargs{};
                aargs.sim_tris = state.sim_tris.ptr;
                aargs.garment_id = state.garment_id.ptr;
                aargs.garments = state.garment_configs.ptr;
                aargs.pos = state.pos.ptr;
                aargs.vel = state.vel.ptr;
                aargs.ext_force = state.ext_force.ptr;
                aargs.num_tris = nt;
                launch_typed_1d(fn_aerodynamics, nt, aargs);
            }

            {
                PredictKernelArgs pargs{};
                pargs.garment_id = state.garment_id.ptr;
                pargs.garments = state.garment_configs.ptr;
                pargs.inv_mass = state.inv_mass.ptr;
                pargs.pin_weight = state.pin_weight.ptr;
                pargs.pin_prev = state.pin_prev.ptr;
                pargs.pin_curr = state.pin_curr.ptr;
                pargs.effectors = state.force_effectors.ptr;
                pargs.garment_eff_mask = state.garment_eff_mask.ptr;
                pargs.ext_force = state.ext_force.ptr;
                pargs.pos = state.pos.ptr;
                pargs.prev_pos = state.prev_pos.ptr;
                pargs.vel = state.vel.ptr;
                pargs.vel_pred = state.vel_pred.ptr;
                pargs.inv_mass_eff = state.inv_mass_eff.ptr;
                pargs.sc_pushed = sc.sc_pushed.ptr;
                pargs.num_verts = nv;
                pargs.dt = sub_dt;
                pargs.alpha = alpha;
                pargs.num_effectors = num_eff;
                launch_typed_1d(fn_predict, nv, pargs);
            }

            if (has_coll || any_ground) {
                BodyDetectArgs det{};
                det.garment_id = state.garment_id.ptr;
                det.garments = state.garment_configs.ptr;
                det.inv_mass_eff = state.inv_mass_eff.ptr;
                det.thick_mult = state.thick_mult.ptr;
                det.pos = state.pos.ptr;
                det.prev_pos = state.prev_pos.ptr;
                det.component_id = sc.comp_id.ptr;
                det.cloth_side = sc.comp_id.ptr + static_cast<size_t>(nv) * sizeof(int);
                det.component_votes = sc.comp_id.ptr + static_cast<size_t>(nv) * 3 * sizeof(int);
                det.rest_clearance = coll.rest_clearance.ptr;
                det.coll_tris = coll.coll_tris.ptr;
                det.coll_raw_to_weld = coll.coll_raw_to_weld.ptr;
                det.coll_tri_adj = coll.coll_tri_adj.ptr;
                det.coll_tri_open_mask = coll.coll_tri_open_mask.ptr;
                det.coll_pos_prev_sub = coll.coll_pos_prev_sub.ptr;
                det.coll_pos = coll.coll_pos.ptr;
                det.coll_vel = coll.coll_vel.ptr;
                det.coll_tri_normals = coll.coll_tri_normals.ptr;
                det.coll_weld_normals = coll.coll_weld_normals.ptr;
                det.bvh_min = coll.bvh_min.ptr;
                det.bvh_max = coll.bvh_max.ptr;
                det.bvh_left = coll.bvh_left.ptr;
                det.bvh_right = coll.bvh_right.ptr;
                det.bvh_tri = coll.bvh_tri.ptr;
                det.coll_tri_mat = coll.coll_tri_mat.ptr;
                det.contact_active = coll.contact_active.ptr;
                det.contact_point = coll.contact_point.ptr;
                det.contact_normal = coll.contact_normal.ptr;
                det.contact_vel = coll.contact_vel.ptr;
                det.contact_pushed = coll.contact_pushed.ptr;
                det.num_verts = nv;
                det.has_collider_bvh = hc;
                det.rc_slots = c.collider_rc_slots();
                det.dt = sub_dt;
                det.cloth_avg_edge = avg_e;
                det.max_coll_margin = c.max_coll_tri_margin;
                det.num_coll_comps = c.collider_component_count();
                CUdeviceptr inside = sc.comp_id.ptr + static_cast<size_t>(nv) * 2 * sizeof(int);
                void* det_args[] = {&det, &inside};
                launch_1d(fn_detect_contacts, nv, det_args);
            }

            bool do_sc = ((bounds.any_intra || bounds.any_inter) && nt > 0 && (step % sc_interval == 0));
            if (do_sc) {
                run_cloth_sc_pass(0, bounds.any_intra);
            }

            BodySolveArgs cp_args{};
            cp_args.garment_id = state.garment_id.ptr;
            cp_args.garments = state.garment_configs.ptr;
            cp_args.inv_mass_eff = state.inv_mass_eff.ptr;
            cp_args.thick_mult = state.thick_mult.ptr;
            cp_args.fric_mult = state.fric_mult.ptr;
            cp_args.prev_pos = state.prev_pos.ptr;
            cp_args.contact_active = coll.contact_active.ptr;
            cp_args.contact_point = coll.contact_point.ptr;
            cp_args.contact_normal = coll.contact_normal.ptr;
            cp_args.contact_vel = coll.contact_vel.ptr;
            cp_args.contact_pushed = coll.contact_pushed.ptr;
            cp_args.pos = state.pos.ptr;
            cp_args.num_verts = nv;
            cp_args.dt = sub_dt;
            cp_args.max_push_iter = max_push_iter;

            PinTetherArgs pt_args{};
            pt_args.garment_id = state.garment_id.ptr;
            pt_args.garments = state.garment_configs.ptr;
            pt_args.inv_mass = state.inv_mass.ptr;
            pt_args.inv_mass_eff = state.inv_mass_eff.ptr;
            pt_args.stretch_vert_mult = state.stretch_vert_mult.ptr;
            pt_args.pin_weight = state.pin_weight.ptr;
            pt_args.pin_prev = state.pin_prev.ptr;
            pt_args.pin_curr = state.pin_curr.ptr;
            pt_args.tether_anchor = state.tether_anchor.ptr;
            pt_args.tether_dist = state.tether_dist.ptr;
            pt_args.pin_lambdas = state.pin_lambdas.ptr;
            pt_args.pos = state.pos.ptr;
            pt_args.num_verts = nv;
            pt_args.alpha = alpha;
            pt_args.inv_dt2 = inv_dt2;

            for (int it = 0; it < iters; ++it) {
                int is_first = (it == 0) ? 1 : 0;
                solve_distance_group(c, c.stretch_set, cons.stretch_pairs, cons.stretch_lengths, cons.stretch_comp_mult, cons.stretch_lambdas, is_first, 0, inv_dt2);
                solve_distance_group(c, c.stretch_set, cons.stretch_pairs, cons.stretch_lengths, cons.stretch_comp_mult, cons.stretch_lambdas, 0, 0, inv_dt2);
                solve_dihedral_bend_group(c, is_first, inv_dt2);
                if (c.sew_set.total_count() > 0) {
                    solve_distance_group(c, c.sew_set, cons.sew_pairs, cons.sew_lengths, cons.sew_comp_mult, cons.sew_lambdas, is_first, 1, inv_dt2);
                }
                if (c.has_any_pins) {
                    pt_args.is_first_iter = is_first;
                    launch_typed_1d(fn_pins_tethers, nv, pt_args);
                }
                if (has_coll || any_ground) {
                    launch_typed_1d(fn_solve_contacts, nv, cp_args);
                }
            }

            if (do_sc && bounds.any_inter) {
                run_cloth_sc_pass(1, true);
                solve_distance_group(c, c.stretch_set, cons.stretch_pairs, cons.stretch_lengths, cons.stretch_comp_mult, cons.stretch_lambdas, 0, 2, inv_dt2);
                run_cloth_sc_pass(1, true);
                if (has_coll || any_ground) {
                    launch_typed_1d(fn_solve_contacts, nv, cp_args);
                }
            }

            if (any_vol_constraint && nt > 0 && nv > 0) {
                state.vol_accum_fp.zero_d32(stream);
                VolAccumArgs va_args{};
                va_args.sim_tris = state.sim_tris.ptr;
                va_args.garment_id = state.garment_id.ptr;
                va_args.garments = state.garment_configs.ptr;
                va_args.garment_ref_vert = state.garment_ref_vert.ptr;
                va_args.pos = state.pos.ptr;
                va_args.vol_grad_fp = cons.bend_accum_xyz.ptr;
                va_args.vol_accum_fp = state.vol_accum_fp.ptr;
                va_args.num_tris = nt;
                launch_typed_1d(fn_vol_accum, nt, va_args);

                VolDenomArgs vd_args{};
                vd_args.garment_id = state.garment_id.ptr;
                vd_args.garments = state.garment_configs.ptr;
                vd_args.inv_mass_eff = state.inv_mass_eff.ptr;
                vd_args.garment_denom_ref = state.garment_denom_ref.ptr;
                vd_args.vol_grad_fp = cons.bend_accum_xyz.ptr;
                vd_args.vol_accum_fp = state.vol_accum_fp.ptr;
                vd_args.num_verts = nv;
                launch_typed_1d(fn_vol_denom, nv, vd_args);

                VolApplyArgs vp_args{};
                vp_args.garment_id = state.garment_id.ptr;
                vp_args.garments = state.garment_configs.ptr;
                vp_args.inv_mass_eff = state.inv_mass_eff.ptr;
                vp_args.garment_denom_ref = state.garment_denom_ref.ptr;
                vp_args.vol_accum_fp = state.vol_accum_fp.ptr;
                vp_args.vol_grad_fp = cons.bend_accum_xyz.ptr;
                vp_args.pos = state.pos.ptr;
                vp_args.num_verts = nv;
                vp_args.inv_dt2 = inv_dt2;
                launch_typed_1d(fn_vol_apply, nv, vp_args);

                if (has_coll || any_ground) {
                    launch_typed_1d(fn_solve_contacts, nv, cp_args);
                }
            }

            {
                VelocityUpdateArgs vargs{};
                vargs.garment_id = state.garment_id.ptr;
                vargs.garments = state.garment_configs.ptr;
                vargs.thick_mult = state.thick_mult.ptr;
                vargs.fric_mult = state.fric_mult.ptr;
                vargs.pos = state.pos.ptr;
                vargs.prev_pos = state.prev_pos.ptr;
                vargs.vel_pred = state.vel_pred.ptr;
                vargs.contact_active = coll.contact_active.ptr;
                vargs.contact_point = coll.contact_point.ptr;
                vargs.contact_normal = coll.contact_normal.ptr;
                vargs.contact_vel = coll.contact_vel.ptr;
                vargs.contact_pushed = coll.contact_pushed.ptr;
                vargs.sc_normal = sc.sc_normal.ptr;
                vargs.sc_pushed = sc.sc_pushed.ptr;
                vargs.vel = state.vel.ptr;
                vargs.num_verts = nv;
                vargs.dt = sub_dt;
                vargs.inv_dt = inv_sub_dt;
                vargs.cloth_avg_edge = avg_e;
                launch_typed_1d(fn_update_vel, nv, vargs);
            }
        }

        if (pin_moved) {
            void* cp_pin[] = {&nv, &state.pin_curr.ptr, &state.pin_prev.ptr};
            launch_1d(fn_copy_vec3, nv, cp_pin);
        }
        if (has_coll && coll_moved) {
            void* cp_coll[] = {&ncv, &coll.coll_curr.ptr, &coll.coll_prev.ptr};
            launch_1d(fn_copy_vec3, ncv, cp_coll);
        }

        state.garment_max_stretch_bits.zero_d32(stream);
        state.sim_vert_stretch_bits.zero_d32(stream);
        if (num_stretch_edges > 0) {
            void* r_args[] = {
                &num_stretch_edges, &cons.stretch_pairs.ptr, &cons.stretch_lengths.ptr,
                &state.garment_id.ptr, &state.pos.ptr,
                &state.garment_max_stretch_bits.ptr, &state.sim_vert_stretch_bits.ptr
            };
            launch_1d(fn_reduce_stretch, num_stretch_edges, r_args);
        }

        {
            void* out_args[] = {
                &nrv, &state.render_to_sim.ptr, &state.pos.ptr, &state.render_pos_out.ptr,
                &state.sim_vert_stretch_bits.ptr, &state.render_stretch_out.ptr
            };
            launch_1d(fn_scatter_render, nrv, out_args);
        }
    }

    bool step_frame(
        SolverCommon& c,
        const float* render_pin_target_curr,
        const float* collider_verts_curr,
        float* out_render_positions
    ) override {
        ContextGuard guard(context);
        if (!guard.active) return false;

        auto t_start = std::chrono::high_resolution_clock::now();
        has_stepped = true;
        if (cloth_side_dirty) {
            refresh_cloth_side_only(c);
        }
        size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
        size_t gi_bytes = static_cast<size_t>(c.num_garments) * sizeof(int);
        int nv = c.num_sim_verts;

        bool any_body = false;
        for (const auto& gc : c.host_garments) {
            if (gc.enable_body_collision) { any_body = true; break; }
        }

        bool pin_moved = c.check_and_update_pins_moved(render_pin_target_curr);
        bool coll_moved = c.check_and_update_coll_moved(any_body, collider_verts_curr);

        if (pin_moved) {
            if (h_pin_pinned.ptr && h_pin_pinned.bytes == rv3) {
                std::memcpy(h_pin_pinned.ptr, render_pin_target_curr, rv3);
                g_cuda.cuMemcpyHtoDAsync_v2(state.render_pin_in.ptr, h_pin_pinned.ptr, rv3, stream);
            } else {
                state.render_pin_in.upload(render_pin_target_curr, rv3, stream);
            }
            void* gargs[] = {&nv, &state.sim_to_render_rep.ptr, &state.render_pin_in.ptr, &state.pin_curr.ptr};
            launch_1d(fn_gather_pins, nv, gargs);
        }

        if (coll_moved) {
            size_t cv3 = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
            if (h_coll_pinned.ptr && h_coll_pinned.bytes == cv3) {
                std::memcpy(h_coll_pinned.ptr, collider_verts_curr, cv3);
                g_cuda.cuMemcpyHtoDAsync_v2(coll.coll_curr.ptr, h_coll_pinned.ptr, cv3, stream);
            } else {
                coll.coll_curr.upload(collider_verts_curr, cv3, stream);
            }
        } else if (!c.coll_stationary_ready && c.num_coll_verts > 0) {
            int ncv = c.num_coll_verts;
            void* cs_args[] = {&ncv, &coll.coll_curr.ptr, &coll.coll_pos_prev_sub.ptr};
            launch_1d(fn_copy_vec3, ncv, cs_args);
            coll.coll_vel.zero_d32(stream);
            c.coll_stationary_ready = true;
        }

        int cur_num_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));
        if (pin_moved != recorded_pin_moved ||
            coll_moved != recorded_coll_moved ||
            c.has_any_pins != recorded_has_any_pins ||
            cur_num_eff != recorded_num_effectors) {
            graph_dirty = true;
            stable_param_steps = 1;
            recorded_pin_moved = pin_moved;
            recorded_coll_moved = coll_moved;
            recorded_has_any_pins = c.has_any_pins;
            recorded_num_effectors = cur_num_eff;
        } else {
            stable_param_steps += 1;
        }

        bool can_graph = (
            g_cuda.cuStreamBeginCapture_v2 &&
            g_cuda.cuStreamEndCapture &&
            g_cuda.cuGraphInstantiateWithFlags &&
            g_cuda.cuGraphLaunch &&
            g_cuda.cuGraphDestroy
        );

        if (can_graph && (graph_dirty || !graph_exec) && stable_param_steps >= 2) {
            if (graph_exec && g_cuda.cuGraphExecDestroy) {
                g_cuda.cuGraphExecDestroy(graph_exec);
                graph_exec = nullptr;
            }
            g_cuda.cuStreamSynchronize(stream);
            if (g_cuda.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
                enqueue_simulation_kernels(c, pin_moved, coll_moved);
                CUgraph graph = nullptr;
                if (g_cuda.cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS && graph) {
                    CUgraphExec exec = nullptr;
                    if (g_cuda.cuGraphInstantiateWithFlags(&exec, graph, 0) == CUDA_SUCCESS && exec) {
                        graph_exec = exec;
                        graph_dirty = false;
                    }
                    g_cuda.cuGraphDestroy(graph);
                }
            }
        }

        if (!graph_dirty && graph_exec && g_cuda.cuGraphLaunch) {
            g_cuda.cuGraphLaunch(graph_exec, stream);
        } else {
            enqueue_simulation_kernels(c, pin_moved, coll_moved);
        }

        int* stretch_dst = nullptr;
        std::vector<int> stretch_fallback;
        if (h_stretch_pinned.ptr && h_stretch_pinned.bytes == gi_bytes) {
            stretch_dst = static_cast<int*>(h_stretch_pinned.ptr);
        } else {
            stretch_fallback.resize(c.num_garments, 0);
            stretch_dst = stretch_fallback.data();
        }
        g_cuda.cuMemcpyDtoHAsync_v2(stretch_dst, state.garment_max_stretch_bits.ptr, gi_bytes, stream);

        if (h_out_pinned.ptr && h_out_pinned.bytes == rv3) {
            g_cuda.cuMemcpyDtoHAsync_v2(h_out_pinned.ptr, state.render_pos_out.ptr, rv3, stream);
            g_cuda.cuStreamSynchronize(stream);
            std::memcpy(out_render_positions, h_out_pinned.ptr, rv3);
        } else {
            g_cuda.cuMemcpyDtoHAsync_v2(out_render_positions, state.render_pos_out.ptr, rv3, stream);
            g_cuda.cuStreamSynchronize(stream);
        }

        for (int g = 0; g < c.num_garments; ++g) {
            float val = std::bit_cast<float>(static_cast<unsigned int>(stretch_dst[g]));
            c.host_last_max_stretch[g] = (val > 0.0f && std::isfinite(val)) ? val : 1.0f;
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        c.last_step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
        return true;
    }

    void free_all() {
        if (!context) return;
        {
            ContextGuard guard(context);
            if (stream && g_cuda.cuStreamSynchronize) {
                g_cuda.cuStreamSynchronize(stream);
            }
            destroy_graph();
            h_pin_pinned.free();
            h_coll_pinned.free();
            h_out_pinned.free();
            h_stretch_pinned.free();
            h_vert_stretch_pinned.free();

            state.free_all();
            cons.free_all();
            sc.free_all();
            coll.free_all();

            if (stream) {
                g_cuda.cuStreamDestroy_v2(stream);
                stream = nullptr;
            }
            if (module) {
                g_cuda.cuModuleUnload(module);
                module = nullptr;
            }
        }
        g_cuda.cuDevicePrimaryCtxRelease_v2(device);
        context = nullptr;
    }
};
