// SPDX-License-Identifier: GPL-2.0-or-later
// High-Performance Vulkan 1.1+ Compute Solver Backend (AMD / Intel / NVIDIA / macOS MoltenVK)
// Uses 2-Arena sub-allocation, pre-bound static DescriptorSets, and reusable single-submit VkCommandBuffer.

#pragma once

#include "solver_interface.h"
#include "vulkan_driver.h"

#include <bit>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <vector>

struct VkManagedBuffer {
    VkBuffer handle = VK_NULL_H;
    VkDeviceSize logical_bytes = 0;
    VkDeviceSize alloc_bytes = 0;
    VkDeviceSize arena_offset = 0;
};

class VulkanSolverBackend final : public IGpuSolverBackend {
public:
    VkDeviceMemory device_arena_mem = VK_NULL_H;
    VkDeviceSize device_arena_size = 0;
    std::vector<VkManagedBuffer*> all_device_bufs;

    // Persistent Host-Visible Coherent Cached I/O Staging Buffer (1 allocation)
    VkBuffer io_stage_buf = VK_NULL_H;
    VkDeviceMemory io_stage_mem = VK_NULL_H;
    uint8_t* io_stage_mapped = nullptr;
    VkDeviceSize off_pin_in = 0;
    VkDeviceSize off_coll_in = 0;
    VkDeviceSize off_pos_out = 0;
    VkDeviceSize off_stretch_out = 0;
    VkDeviceSize off_vert_stretch_out = 0;
    VkDeviceSize off_cfg_in = 0;
    VkDeviceSize off_eff_in = 0;
    VkDeviceSize io_stage_total = 0;

    // Cloth State Buffers
    VkManagedBuffer render_to_sim, sim_to_render_rep, garment_id, garment_configs;
    VkManagedBuffer render_pin_in, render_pos_out, render_stretch_out;
    VkManagedBuffer pos, prev_pos, rest_pos, vel, vel_pred, ext_force_fp;
    VkManagedBuffer inv_mass, inv_mass_eff, pin_weight, pin_prev, pin_curr, pin_lambdas;
    VkManagedBuffer sim_tris, tether_anchor, tether_dist;
    VkManagedBuffer stretch_vert_mult, thick_mult, fric_mult, garment_max_stretch_bits, sim_vert_stretch_bits;
    VkManagedBuffer force_effectors, garment_eff_mask, garment_ref_vert, garment_denom_ref, vol_accum_fp;

    // Constraint Buffers
    VkManagedBuffer stretch_pairs, stretch_lengths, stretch_comp_mult, stretch_lambdas;
    VkManagedBuffer bend_quads, bend_rest_info, bend_comp_mult, bend_lambdas;
    VkManagedBuffer sew_pairs, sew_lengths, sew_comp_mult, sew_lambdas;
    VkManagedBuffer jacobi_delta_fp, jacobi_counts;
    VkManagedBuffer bend_accum_xyz, bend_accum_cnt;

    // Self-Collision Buffers
    VkManagedBuffer sh_counts, sh_starts, sh_write_heads, sh_garment_padding, sh_block_sums, sh_sorted_refs;
    VkManagedBuffer comp_id, sc_edge_pairs, sc_nbr_offsets, sc_nbr_ids;
    VkManagedBuffer sc_accum_xyz, sc_accum_cnt, sc_normal, sc_pushed;
    int sh_table_size = GPUXPBD_SH_TABLE_SIZE;
    int num_sc_edges = 0;

    // Collider & BVH Buffers
    VkManagedBuffer coll_prev, coll_curr, coll_pos_prev_sub, coll_pos, coll_vel;
    VkManagedBuffer coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask, coll_tri_normals;
    VkManagedBuffer coll_weld_norm_accum, coll_weld_normals, coll_tris;
    VkManagedBuffer bvh_left, bvh_right, bvh_tri, tri_to_leaf, bvh_internal_nodes, bvh_min, bvh_max;
    VkManagedBuffer rest_clearance, contact_active, contact_point, contact_normal, contact_vel, contact_pushed;
    VkManagedBuffer coll_tri_mat;

    // Command Pools, Reusable Frame CommandBuffer & Descriptor Pool
    VkCommandPool cmd_pool = VK_NULL_H;
    VkCommandBuffer sim_cmd_buf = nullptr;
    VkCommandBuffer util_cmd_buf = nullptr;
    VkFence submit_fence = VK_NULL_H;
    VkDescriptorPool desc_pool = VK_NULL_H;

    // Pre-bound Descriptor Sets
    VkDescriptorSet ds_gather_pins = VK_NULL_H;
    VkDescriptorSet ds_gather_reset = VK_NULL_H;
    VkDescriptorSet ds_interp_coll = VK_NULL_H;
    VkDescriptorSet ds_build_leaves = VK_NULL_H;
    VkDescriptorSet ds_norm_coll = VK_NULL_H;
    VkDescriptorSet ds_refit_bvh = VK_NULL_H;
    VkDescriptorSet ds_init_side = VK_NULL_H;
    VkDescriptorSet ds_detect_contacts = VK_NULL_H;
    VkDescriptorSet ds_aerodynamics = VK_NULL_H;
    VkDescriptorSet ds_predict = VK_NULL_H;
    VkDescriptorSet ds_stretch_gs = VK_NULL_H;
    VkDescriptorSet ds_sew_gs = VK_NULL_H;
    VkDescriptorSet ds_stretch_jacobi = VK_NULL_H;
    VkDescriptorSet ds_sew_jacobi = VK_NULL_H;
    VkDescriptorSet ds_apply_dist_jacobi = VK_NULL_H;
    VkDescriptorSet ds_apply_bend_jacobi = VK_NULL_H;
    VkDescriptorSet ds_bend_gs = VK_NULL_H;
    VkDescriptorSet ds_bend_jacobi = VK_NULL_H;
    VkDescriptorSet ds_pins_tethers = VK_NULL_H;
    VkDescriptorSet ds_sh_count = VK_NULL_H;
    VkDescriptorSet ds_sh_scan_blocks = VK_NULL_H;
    VkDescriptorSet ds_sh_scan_top = VK_NULL_H;
    VkDescriptorSet ds_sh_scan_add = VK_NULL_H;
    VkDescriptorSet ds_sh_scatter = VK_NULL_H;
    VkDescriptorSet ds_sh_solve_sc = VK_NULL_H;
    VkDescriptorSet ds_sh_solve_ee = VK_NULL_H;
    VkDescriptorSet ds_sh_apply_sc = VK_NULL_H;
    VkDescriptorSet ds_solve_contacts = VK_NULL_H;
    VkDescriptorSet ds_vol_accum = VK_NULL_H;
    VkDescriptorSet ds_vol_denom = VK_NULL_H;
    VkDescriptorSet ds_vol_apply = VK_NULL_H;
    VkDescriptorSet ds_update_vel = VK_NULL_H;
    VkDescriptorSet ds_reduce_stretch = VK_NULL_H;
    VkDescriptorSet ds_scatter_render = VK_NULL_H;

    bool cmd_dirty = true;
    bool cloth_side_dirty = false;
    bool has_stepped = false;
    bool recorded_has_pin = false;
    bool recorded_has_coll = false;
    bool recorded_has_any_pins = false;
    int recorded_num_effectors = 0;

    ~VulkanSolverBackend() override {
        free_all();
    }

    int backend_kind() const override { return GPUXPBD_BACKEND_VULKAN; }
    int shader_code_tag() const override { return 2; } // SPIR-V

    void invalidate_schedule() override {
        cmd_dirty = true;
    }

    static VkDeviceSize align_up(VkDeviceSize val, VkDeviceSize alignment) {
        if (alignment <= 1) return val;
        return (val + alignment - 1) & ~(alignment - 1);
    }

    void reg_buf(VkManagedBuffer& b, size_t bytes) {
        b.logical_bytes = static_cast<VkDeviceSize>(bytes);
        // Clamp >= 16 bytes (multiple of 4) so vkCreateBuffer, vkCmdFillBuffer & DescriptorSets are always valid
        b.alloc_bytes = align_up(std::max<VkDeviceSize>(16, static_cast<VkDeviceSize>(bytes)), 16);
        all_device_bufs.push_back(&b);
    }

    static void cmd_barrier(VkCommandBuffer cmd, VkFlags src_stage, VkFlags dst_stage, VkFlags src_acc, VkFlags dst_acc) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src_acc;
        mb.dstAccessMask = dst_acc;
        g_vk.api.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    static void cmd_compute_barrier(VkCommandBuffer cmd) {
        cmd_barrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
            VK_ACCESS_SHADER_WRITE_BIT_V,
            VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V
        );
    }

    static void cmd_dispatch_1d(VkCommandBuffer cmd, VkKernelId kid, VkDescriptorSet ds, int total_threads, const void* pc_data = nullptr) {
        if (total_threads <= 0) return;
        const auto& k = g_vk.kernels[kid];
        g_vk.api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE_V, k.pipeline);
        g_vk.api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE_V, k.pipe_layout, 0, 1, &ds, 0, nullptr);
        if (pc_data && k.push_bytes > 0) {
            g_vk.api.vkCmdPushConstants(cmd, k.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT_V, 0, k.push_bytes, pc_data);
        }
        uint32_t groups = static_cast<uint32_t>((total_threads + 255) / 256);
        g_vk.api.vkCmdDispatch(cmd, groups, 1, 1);
    }

    static void cmd_dispatch_groups(VkCommandBuffer cmd, VkKernelId kid, VkDescriptorSet ds, uint32_t groups, const void* pc_data = nullptr) {
        const auto& k = g_vk.kernels[kid];
        g_vk.api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE_V, k.pipeline);
        g_vk.api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE_V, k.pipe_layout, 0, 1, &ds, 0, nullptr);
        if (pc_data && k.push_bytes > 0) {
            g_vk.api.vkCmdPushConstants(cmd, k.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT_V, 0, k.push_bytes, pc_data);
        }
        g_vk.api.vkCmdDispatch(cmd, groups, 1, 1);
    }

    bool submit_and_wait(VkCommandBuffer cmd) {
        std::lock_guard<std::mutex> lock(g_vk.mtx);
        g_vk.api.vkResetFences(g_vk.device, 1, &submit_fence);
        VkSubmitInfo si{};
        si.sType = VK_STYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (g_vk.api.vkQueueSubmit(g_vk.compute_queue, 1, &si, submit_fence) != VK_SUCCESS_V) {
            g_last_error = "vkQueueSubmit failed";
            return false;
        }
        if (g_vk.api.vkWaitForFences(g_vk.device, 1, &submit_fence, VK_TRUE_V, ~0ULL) != VK_SUCCESS_V) {
            g_last_error = "vkWaitForFences failed";
            return false;
        }
        return true;
    }

    struct UploadItem {
        VkManagedBuffer* dst;
        const void* src;
        size_t bytes;
    };

    bool batch_upload_and_zero(
        const std::vector<UploadItem>& uploads,
        const std::vector<VkManagedBuffer*>& zero_bufs
    ) {
        VkDeviceSize total_upload = 0;
        for (const auto& u : uploads) {
            if (u.src && u.bytes > 0) {
                total_upload = align_up(total_upload, 16) + static_cast<VkDeviceSize>(u.bytes);
            }
        }

        VkBuffer tmp_buf = VK_NULL_H;
        VkDeviceMemory tmp_mem = VK_NULL_H;
        if (total_upload > 0) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STYPE_BUFFER_CREATE_INFO;
            bci.size = total_upload;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V;
            if (g_vk.api.vkCreateBuffer(g_vk.device, &bci, nullptr, &tmp_buf) != VK_SUCCESS_V) return false;

            VkMemoryRequirements mreq{};
            g_vk.api.vkGetBufferMemoryRequirements(g_vk.device, tmp_buf, &mreq);
            int mtype = g_vk.find_memory_type(
                mreq.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V
            );
            if (mtype < 0) {
                g_vk.api.vkDestroyBuffer(g_vk.device, tmp_buf, nullptr);
                return false;
            }
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = mreq.size;
            mai.memoryTypeIndex = static_cast<uint32_t>(mtype);
            if (g_vk.api.vkAllocateMemory(g_vk.device, &mai, nullptr, &tmp_mem) != VK_SUCCESS_V) {
                g_vk.api.vkDestroyBuffer(g_vk.device, tmp_buf, nullptr);
                return false;
            }
            g_vk.api.vkBindBufferMemory(g_vk.device, tmp_buf, tmp_mem, 0);

            void* mapped = nullptr;
            if (g_vk.api.vkMapMemory(g_vk.device, tmp_mem, 0, total_upload, 0, &mapped) != VK_SUCCESS_V) {
                g_vk.api.vkDestroyBuffer(g_vk.device, tmp_buf, nullptr);
                g_vk.api.vkFreeMemory(g_vk.device, tmp_mem, nullptr);
                return false;
            }
            VkDeviceSize cur = 0;
            for (const auto& u : uploads) {
                if (u.src && u.bytes > 0) {
                    cur = align_up(cur, 16);
                    std::memcpy(static_cast<uint8_t*>(mapped) + cur, u.src, u.bytes);
                    cur += static_cast<VkDeviceSize>(u.bytes);
                }
            }
            g_vk.api.vkUnmapMemory(g_vk.device, tmp_mem);
        }

        g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);

        for (VkManagedBuffer* zb : zero_bufs) {
            g_vk.api.vkCmdFillBuffer(util_cmd_buf, zb->handle, 0, zb->alloc_bytes, 0U);
        }
        VkDeviceSize cur = 0;
        for (const auto& u : uploads) {
            if (u.src && u.bytes > 0) {
                cur = align_up(cur, 16);
                VkBufferCopy region{cur, 0, static_cast<VkDeviceSize>(u.bytes)};
                g_vk.api.vkCmdCopyBuffer(util_cmd_buf, tmp_buf, u.dst->handle, 1, &region);
                cur += static_cast<VkDeviceSize>(u.bytes);
            }
        }
        cmd_barrier(
            util_cmd_buf,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
            VK_ACCESS_TRANSFER_WRITE_BIT_V,
            VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V
        );
        g_vk.api.vkEndCommandBuffer(util_cmd_buf);

        bool ok = submit_and_wait(util_cmd_buf);
        if (tmp_buf) g_vk.api.vkDestroyBuffer(g_vk.device, tmp_buf, nullptr);
        if (tmp_mem) g_vk.api.vkFreeMemory(g_vk.device, tmp_mem, nullptr);
        return ok;
    }

    void record_collider_refit_commands(VkCommandBuffer cmd, const SolverCommon& c, float alpha_prev, float alpha, float inv_frame_dt) {
        int n_interp = std::max(c.num_coll_verts, c.num_weld_coll_verts);
        struct {
            int ncv, nwv;
            float ap, a, ifdt;
        } pc_ic{c.num_coll_verts, c.num_weld_coll_verts, alpha_prev, alpha, inv_frame_dt};
        cmd_dispatch_1d(cmd, VKK_INTERP_COLLIDER, ds_interp_coll, n_interp, &pc_ic);
        cmd_compute_barrier(cmd);

        struct {
            int nct;
            float pad;
        } pc_bl{c.num_coll_tris, std::max(1e-6f, c.collider_avg_edge * 0.04f)};
        cmd_dispatch_1d(cmd, VKK_BUILD_COLL_LEAVES, ds_build_leaves, c.num_coll_tris, &pc_bl);
        cmd_compute_barrier(cmd);

        int nwv = c.num_weld_coll_verts;
        cmd_dispatch_1d(cmd, VKK_NORM_COLL, ds_norm_coll, nwv, &nwv);

        int num_levels = static_cast<int>(c.bvh_level_offsets.size()) - 1;
        for (int lvl = 0; lvl < num_levels; ++lvl) {
            int off = c.bvh_level_offsets[lvl];
            int cnt = c.bvh_level_offsets[lvl + 1] - off;
            if (cnt <= 0) continue;
            // First level waits on BUILD_COLL_LEAVES (already barriered above); subsequent levels wait on child level
            if (lvl > 0) cmd_compute_barrier(cmd);
            struct { int offset, count; } pc_rf{off, cnt};
            cmd_dispatch_1d(cmd, VKK_REFIT_BVH_LEVEL, ds_refit_bvh, cnt, &pc_rf);
        }
        cmd_compute_barrier(cmd);
    }

    void record_cloth_side(VkCommandBuffer cmd, const SolverCommon& c) {
        ClothSidePush pc{c.num_sim_verts, c.num_cloth_components, pack_cloth_side_pass(c.num_solid_comps, 0),
                         c.max_coll_tri_margin, c.num_coll_comps};
        if (c.num_solid_comps != 0) {
            cmd_dispatch_1d(cmd, VKK_INIT_CLOTH_SIDE, ds_init_side, c.num_cloth_components, &pc);
            cmd_compute_barrier(cmd);
        }
        pc.rc_slots = c.collider_rc_slots();
        for (int pass_op = 1; pass_op <= 2; ++pass_op) {
            pc.pass = pack_cloth_side_pass(c.num_solid_comps, pass_op);
            cmd_dispatch_1d(cmd, VKK_INIT_CLOTH_SIDE, ds_init_side, c.num_sim_verts, &pc);
            cmd_compute_barrier(cmd);
        }
    }

    void record_refresh_collider_and_cloth_side(VkCommandBuffer cmd, const SolverCommon& c) {
        g_vk.api.vkCmdFillBuffer(cmd, contact_active.handle, 0, contact_active.alloc_bytes, 0U);
        g_vk.api.vkCmdFillBuffer(cmd, contact_pushed.handle, 0, contact_pushed.alloc_bytes, 0U);
        g_vk.api.vkCmdFillBuffer(cmd, sc_pushed.handle, 0, sc_pushed.alloc_bytes, 0U);

        if (c.num_coll_verts > 0 && c.num_coll_tris > 0 && c.num_weld_coll_verts > 0) {
            cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                        VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V);
            record_collider_refit_commands(cmd, c, 0.0f, 1.0f, 0.0f);
            record_cloth_side(cmd, c);
        } else if (c.num_sim_verts > 0) {
            VkDeviceSize vert_bytes = static_cast<VkDeviceSize>(c.num_sim_verts) * sizeof(int);
            g_vk.api.vkCmdFillBuffer(cmd, comp_id.handle, vert_bytes, vert_bytes, 1U);
            g_vk.api.vkCmdFillBuffer(cmd, comp_id.handle, 2 * vert_bytes, vert_bytes, 0U);
            g_vk.api.vkCmdFillBuffer(cmd, rest_clearance.handle, 0, rest_clearance.alloc_bytes, std::bit_cast<uint32_t>(1e6f));
            cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                        VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V);
        }
        cloth_side_dirty = false;
    }

    bool refresh_cloth_side_only(const SolverCommon& c) {
        cloth_side_dirty = false;
        if (c.num_sim_verts <= 0 || c.num_coll_verts <= 0 || c.num_coll_tris <= 0 || c.num_weld_coll_verts <= 0) {
            return true;
        }
        g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
        record_cloth_side(util_cmd_buf, c);
        g_vk.api.vkEndCommandBuffer(util_cmd_buf);
        return submit_and_wait(util_cmd_buf);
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
        if (!g_vk.ensure_ready(g_last_error)) return false;

        int V = c.num_sim_verts;
        size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
        size_t rf1 = static_cast<size_t>(c.num_render_verts) * sizeof(float);
        size_t sv3 = static_cast<size_t>(V) * 3 * sizeof(float);
        size_t sf1 = static_cast<size_t>(V) * sizeof(float);
        size_t si1 = static_cast<size_t>(V) * sizeof(int);
        size_t gi_bytes = static_cast<size_t>(c.num_garments) * sizeof(int);

        all_device_bufs.clear();
        reg_buf(render_to_sim, static_cast<size_t>(c.num_render_verts) * sizeof(int));
        reg_buf(sim_to_render_rep, si1);
        reg_buf(garment_id, si1);
        reg_buf(garment_configs, c.host_garments.size() * sizeof(GpuXpbdGarmentConfig));
        reg_buf(render_pin_in, rv3);
        reg_buf(render_pos_out, rv3);
        reg_buf(render_stretch_out, rf1);

        reg_buf(pos, sv3);
        reg_buf(prev_pos, sv3);
        reg_buf(rest_pos, sv3);
        reg_buf(vel, sv3);
        reg_buf(vel_pred, sv3);
        reg_buf(ext_force_fp, static_cast<size_t>(V) * 3 * sizeof(int));
        reg_buf(inv_mass, sf1);
        reg_buf(inv_mass_eff, sf1);
        reg_buf(pin_weight, sf1);
        reg_buf(pin_prev, sv3);
        reg_buf(pin_curr, sv3);
        reg_buf(pin_lambdas, sf1);
        reg_buf(sim_tris, topo.sim_tris.size() * sizeof(int));
        reg_buf(tether_anchor, si1);
        reg_buf(tether_dist, sf1);
        reg_buf(stretch_vert_mult, sf1);
        reg_buf(thick_mult, sf1);
        reg_buf(fric_mult, sf1);
        reg_buf(garment_max_stretch_bits, gi_bytes);
        reg_buf(sim_vert_stretch_bits, si1);
        reg_buf(force_effectors, static_cast<size_t>(GPUXPBD_MAX_EFFECTORS) * sizeof(GpuXpbdForceEffector));
        reg_buf(garment_eff_mask, static_cast<size_t>(std::max(1, c.num_garments)) * sizeof(uint32_t));
        reg_buf(garment_ref_vert, gi_bytes);
        reg_buf(garment_denom_ref, static_cast<size_t>(c.num_garments) * sizeof(float));
        reg_buf(vol_accum_fp, static_cast<size_t>(c.num_garments) * 2 * sizeof(int));

        size_t ne = static_cast<size_t>(c.stretch_set.total_count());
        reg_buf(stretch_pairs, ne * 2 * sizeof(int));
        reg_buf(stretch_lengths, ne * sizeof(float));
        reg_buf(stretch_comp_mult, ne * sizeof(float));
        reg_buf(stretch_lambdas, ne * sizeof(float));

        size_t ns = static_cast<size_t>(c.sew_set.total_count());
        reg_buf(sew_pairs, ns * 2 * sizeof(int));
        reg_buf(sew_lengths, ns * sizeof(float));
        reg_buf(sew_comp_mult, ns * sizeof(float));
        reg_buf(sew_lambdas, ns * sizeof(float));

        size_t nb = static_cast<size_t>(c.bend_set.total_count());
        reg_buf(bend_quads, nb * 4 * sizeof(int));
        reg_buf(bend_rest_info, nb * 2 * sizeof(float));
        reg_buf(bend_comp_mult, nb * sizeof(float));
        reg_buf(bend_lambdas, nb * sizeof(float));

        reg_buf(jacobi_delta_fp, static_cast<size_t>(V) * 3 * sizeof(int));
        reg_buf(jacobi_counts, si1);
        reg_buf(bend_accum_xyz, static_cast<size_t>(V) * 3 * sizeof(int));
        reg_buf(bend_accum_cnt, si1);

        sh_table_size = self_collision_table_size(c.num_sim_tris);
        size_t sh_tbl_bytes = static_cast<size_t>(sh_table_size) * sizeof(int);
        reg_buf(sh_counts, self_collision_hash_bytes(sh_table_size, c.num_sim_tris));
        reg_buf(sh_starts, sh_tbl_bytes);
        reg_buf(sh_write_heads, sh_tbl_bytes);
        reg_buf(sh_garment_padding, 2 * static_cast<size_t>(c.num_garments) * sizeof(float));
        reg_buf(sh_block_sums, 2048 * sizeof(int));
        reg_buf(sh_sorted_refs, self_collision_reference_bytes(c.num_sim_tris));
        const auto components = c.make_cloth_components(topo, coll_prep);
        reg_buf(comp_id, components.size() * sizeof(int));
        num_sc_edges = static_cast<int>(topo.sc_edge_pairs.size() / 2);
        reg_buf(sc_edge_pairs, topo.sc_edge_pairs.size() * sizeof(int));
        reg_buf(sc_nbr_offsets, static_cast<size_t>(V + 1) * sizeof(int));
        reg_buf(sc_nbr_ids, topo.sc_nbr_ids.size() * sizeof(int));
        reg_buf(sc_accum_xyz, static_cast<size_t>(V) * 3 * sizeof(int));
        reg_buf(sc_accum_cnt, si1);
        reg_buf(sc_normal, sv3);
        reg_buf(sc_pushed, sf1);

        bool has_coll_init = (coll_prep && c.num_coll_verts > 0 && c.num_coll_tris > 0 && coll_verts_init && coll_tris_init);
        size_t cv_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float) : 0;
        size_t wv_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_weld_verts) * 3 * sizeof(float) : 0;
        size_t wi_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_weld_verts) * 3 * sizeof(int) : 0;
        size_t ct_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(int) : 0;
        size_t tf_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(float) : 0;
        size_t n_int_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_bvh_nodes) * sizeof(int) : 0;
        size_t n_v3_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_bvh_nodes) * 3 * sizeof(float) : 0;
        size_t int_nodes_bytes = has_coll_init ? coll_prep->bvh.internal_nodes_by_depth.size() * sizeof(int) : 0;

        reg_buf(coll_prev, cv_bytes);
        reg_buf(coll_curr, cv_bytes);
        reg_buf(coll_pos_prev_sub, cv_bytes);
        reg_buf(coll_pos, cv_bytes);
        reg_buf(coll_vel, cv_bytes);
        reg_buf(coll_raw_to_weld, has_coll_init ? static_cast<size_t>(c.num_coll_verts) * sizeof(int) : 0);
        reg_buf(coll_tri_adj, ct_bytes);
        reg_buf(coll_tri_open_mask, has_coll_init ? static_cast<size_t>(c.num_coll_tris) * sizeof(int) : 0);
        reg_buf(coll_tri_normals, tf_bytes);
        reg_buf(coll_weld_norm_accum, wi_bytes);
        reg_buf(coll_weld_normals, wv_bytes);
        reg_buf(coll_tris, ct_bytes);
        reg_buf(bvh_left, n_int_bytes);
        reg_buf(bvh_right, n_int_bytes);
        reg_buf(bvh_tri, n_int_bytes);
        reg_buf(tri_to_leaf, has_coll_init ? static_cast<size_t>(c.num_coll_tris) * sizeof(int) : 0);
        reg_buf(bvh_internal_nodes, int_nodes_bytes);
        reg_buf(bvh_min, n_v3_bytes);
        reg_buf(bvh_max, n_v3_bytes);

        reg_buf(rest_clearance, sf1 * static_cast<size_t>(c.collider_rc_slots()));
        reg_buf(contact_active, si1 * 2);
        reg_buf(contact_point, sv3 * 2);
        reg_buf(contact_normal, sv3 * 2);
        reg_buf(contact_vel, sv3 * 2);
        reg_buf(contact_pushed, sf1);
        reg_buf(coll_tri_mat, static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2 * sizeof(float));

        // 1. Create all logical VkBuffers & sub-allocate from a SINGLE Device-Local VkDeviceMemory Arena!
        VkFlags buf_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT_V | VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V | VK_BUFFER_USAGE_TRANSFER_DST_BIT_V;
        VkDeviceSize min_ssbo_align = std::max<VkDeviceSize>(16, g_vk.props.limits.minStorageBufferOffsetAlignment);
        VkDeviceSize cursor = 0;
        uint32_t common_type_bits = ~0U;

        for (VkManagedBuffer* mb : all_device_bufs) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STYPE_BUFFER_CREATE_INFO;
            bci.size = mb->alloc_bytes;
            bci.usage = buf_usage;
            if (g_vk.api.vkCreateBuffer(g_vk.device, &bci, nullptr, &mb->handle) != VK_SUCCESS_V) {
                g_last_error = "vkCreateBuffer failed in Device Arena";
                return false;
            }
            VkMemoryRequirements mreq{};
            g_vk.api.vkGetBufferMemoryRequirements(g_vk.device, mb->handle, &mreq);
            VkDeviceSize align = std::max(min_ssbo_align, mreq.alignment);
            cursor = align_up(cursor, align);
            mb->arena_offset = cursor;
            cursor += mreq.size;
            common_type_bits &= mreq.memoryTypeBits;
        }
        device_arena_size = cursor;

        int dev_mem_type = g_vk.find_memory_type(common_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT_V);
        if (dev_mem_type < 0) dev_mem_type = g_vk.find_memory_type(common_type_bits, 0);
        if (dev_mem_type < 0) {
            g_last_error = "No compatible Vulkan device memory type for storage buffers";
            return false;
        }

        VkMemoryAllocateInfo dev_mai{};
        dev_mai.sType = VK_STYPE_MEMORY_ALLOCATE_INFO;
        dev_mai.allocationSize = device_arena_size;
        dev_mai.memoryTypeIndex = static_cast<uint32_t>(dev_mem_type);
        if (g_vk.api.vkAllocateMemory(g_vk.device, &dev_mai, nullptr, &device_arena_mem) != VK_SUCCESS_V) {
            g_last_error = "vkAllocateMemory failed for Device Arena";
            return false;
        }
        for (VkManagedBuffer* mb : all_device_bufs) {
            if (g_vk.api.vkBindBufferMemory(g_vk.device, mb->handle, device_arena_mem, mb->arena_offset) != VK_SUCCESS_V) {
                g_last_error = "vkBindBufferMemory failed";
                return false;
            }
        }

        // 2. Allocate persistent Host-Visible Coherent Cached I/O Staging Buffer
        size_t cfg_bytes = c.host_garments.size() * sizeof(GpuXpbdGarmentConfig);
        off_pin_in = 0;
        off_coll_in = align_up(off_pin_in + std::max<VkDeviceSize>(16, rv3), 64);
        off_pos_out = align_up(off_coll_in + std::max<VkDeviceSize>(16, cv_bytes), 64);
        off_stretch_out = align_up(off_pos_out + std::max<VkDeviceSize>(16, rv3), 64);
        off_vert_stretch_out = align_up(off_stretch_out + std::max<VkDeviceSize>(16, gi_bytes), 64);
        size_t eff_max_bytes = static_cast<size_t>(GPUXPBD_MAX_EFFECTORS) * sizeof(GpuXpbdForceEffector);
        off_cfg_in = align_up(off_vert_stretch_out + std::max<VkDeviceSize>(16, rf1), 64);
        off_eff_in = align_up(off_cfg_in + std::max<VkDeviceSize>(16, cfg_bytes + sh_garment_padding.logical_bytes), 64);
        io_stage_total = align_up(off_eff_in + std::max<VkDeviceSize>(16, eff_max_bytes), 64);

        VkBufferCreateInfo sbci{};
        sbci.sType = VK_STYPE_BUFFER_CREATE_INFO;
        sbci.size = io_stage_total;
        sbci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V | VK_BUFFER_USAGE_TRANSFER_DST_BIT_V;
        if (g_vk.api.vkCreateBuffer(g_vk.device, &sbci, nullptr, &io_stage_buf) != VK_SUCCESS_V) return false;

        VkMemoryRequirements smreq{};
        g_vk.api.vkGetBufferMemoryRequirements(g_vk.device, io_stage_buf, &smreq);
        int stage_type = g_vk.find_memory_type(
            smreq.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT_V
        );
        if (stage_type < 0) {
            g_last_error = "No Host-Visible Coherent Vulkan memory type found";
            return false;
        }
        VkMemoryAllocateInfo smai{};
        smai.sType = VK_STYPE_MEMORY_ALLOCATE_INFO;
        smai.allocationSize = smreq.size;
        smai.memoryTypeIndex = static_cast<uint32_t>(stage_type);
        if (g_vk.api.vkAllocateMemory(g_vk.device, &smai, nullptr, &io_stage_mem) != VK_SUCCESS_V) return false;
        g_vk.api.vkBindBufferMemory(g_vk.device, io_stage_buf, io_stage_mem, 0);
        void* raw_map = nullptr;
        if (g_vk.api.vkMapMemory(g_vk.device, io_stage_mem, 0, io_stage_total, 0, &raw_map) != VK_SUCCESS_V) return false;
        io_stage_mapped = static_cast<uint8_t*>(raw_map);

        // 3. Command Pool, Command Buffers & Fence
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT_V;
        cpci.queueFamilyIndex = g_vk.queue_family;
        if (g_vk.api.vkCreateCommandPool(g_vk.device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS_V) return false;

        VkCommandBuffer cmd_arr[2] = {};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = 0;
        cbai.commandBufferCount = 2;
        if (g_vk.api.vkAllocateCommandBuffers(g_vk.device, &cbai, cmd_arr) != VK_SUCCESS_V) return false;
        sim_cmd_buf = cmd_arr[0];
        util_cmd_buf = cmd_arr[1];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STYPE_FENCE_CREATE_INFO;
        if (g_vk.api.vkCreateFence(g_vk.device, &fci, nullptr, &submit_fence) != VK_SUCCESS_V) return false;

        // 4. Allocate & Bind All Static Descriptor Sets Once
        if (!allocate_and_bind_descriptors()) return false;

        // 5. Upload Initial Topology & Collider Data
        std::vector<float> ones_v(V, 1.0f);
        std::vector<float> ones_se(ne, 1.0f);
        std::vector<float> ones_sw(ns, 1.0f);
        const auto sh_padding = c.self_collision_padding(true);

        std::vector<UploadItem> uploads = {
            {&render_to_sim, c.host_render_to_sim.data(), static_cast<size_t>(c.num_render_verts) * sizeof(int)},
            {&sim_to_render_rep, topo.sim_to_render_rep.data(), si1},
            {&garment_id, topo.sim_garment_id.data(), si1},
            {&garment_configs, c.host_garments.data(), c.host_garments.size() * sizeof(GpuXpbdGarmentConfig)},
            {&sh_garment_padding, sh_padding.data(), sh_padding.size() * sizeof(float)},
            {&pos, topo.sim_pos.data(), sv3},
            {&prev_pos, topo.sim_pos.data(), sv3},
            {&rest_pos, topo.sim_pos.data(), sv3},
            {&inv_mass, topo.inv_mass.data(), sf1},
            {&inv_mass_eff, topo.inv_mass.data(), sf1},
            {&pin_weight, topo.sim_pin.data(), sf1},
            {&pin_prev, topo.sim_pos.data(), sv3},
            {&pin_curr, topo.sim_pos.data(), sv3},
            {&sim_tris, topo.sim_tris.data(), topo.sim_tris.size() * sizeof(int)},
            {&tether_anchor, topo.tether_anchor.data(), si1},
            {&tether_dist, topo.tether_dist.data(), sf1},
            {&stretch_vert_mult, ones_v.data(), sf1},
            {&thick_mult, ones_v.data(), sf1},
            {&fric_mult, ones_v.data(), sf1},
            {&stretch_pairs, c.stretch_set.pairs.data(), ne * 2 * sizeof(int)},
            {&stretch_lengths, c.stretch_set.rest_lengths.data(), ne * sizeof(float)},
            {&stretch_comp_mult, ones_se.data(), ne * sizeof(float)},
            {&sew_pairs, c.sew_set.pairs.data(), ns * 2 * sizeof(int)},
            {&sew_lengths, c.sew_set.rest_lengths.data(), ns * sizeof(float)},
            {&sew_comp_mult, ones_sw.data(), ns * sizeof(float)},
            {&bend_quads, c.bend_set.quads.data(), nb * 4 * sizeof(int)},
            {&bend_rest_info, c.bend_set.rest_info.data(), nb * 2 * sizeof(float)},
            {&bend_comp_mult, c.bend_set.base_comp_mult.data(), nb * sizeof(float)},
            {&comp_id, components.data(), components.size() * sizeof(int)},
            {&sc_edge_pairs, topo.sc_edge_pairs.data(), topo.sc_edge_pairs.size() * sizeof(int)},
            {&sc_nbr_offsets, topo.sc_nbr_offsets.data(), static_cast<size_t>(V + 1) * sizeof(int)},
            {&sc_nbr_ids, topo.sc_nbr_ids.data(), topo.sc_nbr_ids.size() * sizeof(int)},
            {&garment_ref_vert, c.garment_ref_vert.data(), gi_bytes},
            {&garment_denom_ref, c.garment_vol_denom_ref.data(), static_cast<size_t>(c.num_garments) * sizeof(float)},
        };

        if (has_coll_init) {
            uploads.push_back({&coll_prev, coll_verts_init, cv_bytes});
            uploads.push_back({&coll_curr, coll_verts_init, cv_bytes});
            uploads.push_back({&coll_pos_prev_sub, coll_verts_init, cv_bytes});
            uploads.push_back({&coll_raw_to_weld, coll_prep->raw_to_weld.data(), static_cast<size_t>(c.num_coll_verts) * sizeof(int)});
            uploads.push_back({&coll_tri_adj, coll_prep->tri_adj.data(), ct_bytes});
            uploads.push_back({&coll_tri_open_mask, coll_prep->tri_open_mask.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int)});
            uploads.push_back({&coll_tris, coll_tris_init, ct_bytes});
            uploads.push_back({&bvh_left, coll_prep->bvh.left.data(), n_int_bytes});
            uploads.push_back({&bvh_right, coll_prep->bvh.right.data(), n_int_bytes});
            uploads.push_back({&bvh_tri, coll_prep->bvh.tri_idx.data(), n_int_bytes});
            uploads.push_back({&tri_to_leaf, coll_prep->bvh.tri_to_leaf.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int)});
            uploads.push_back({&bvh_internal_nodes, coll_prep->bvh.internal_nodes_by_depth.data(), int_nodes_bytes});
        }

        std::vector<VkManagedBuffer*> zeros = {
            &vel, &vel_pred, &ext_force_fp, &pin_lambdas, &garment_max_stretch_bits, &sim_vert_stretch_bits,
            &force_effectors, &garment_eff_mask, &vol_accum_fp,
            &stretch_lambdas, &sew_lambdas, &bend_lambdas,
            &jacobi_delta_fp, &jacobi_counts, &bend_accum_xyz, &bend_accum_cnt,
            &sc_accum_xyz, &sc_accum_cnt, &sc_normal, &sc_pushed,
            &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed
        };
        if (!batch_upload_and_zero(uploads, zeros)) return false;

        // Initial BVH refit, render_stretch_out default (1.0f), coll_tri_mat default (-1.0f) & cloth_side initialization
        g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
        g_vk.api.vkCmdFillBuffer(util_cmd_buf, render_stretch_out.handle, 0, render_stretch_out.alloc_bytes, std::bit_cast<uint32_t>(1.0f));
        g_vk.api.vkCmdFillBuffer(util_cmd_buf, coll_tri_mat.handle, 0, coll_tri_mat.alloc_bytes, std::bit_cast<uint32_t>(-1.0f));
        record_refresh_collider_and_cloth_side(util_cmd_buf, c);
        g_vk.api.vkEndCommandBuffer(util_cmd_buf);
        if (!submit_and_wait(util_cmd_buf)) return false;

        cmd_dirty = true;
        return true;
    }

    bool allocate_and_bind_descriptors() {
        struct SetReq {
            VkDescriptorSet* out_set;
            VkKernelId kid;
            std::vector<VkManagedBuffer*> bufs;
        };

        std::vector<SetReq> reqs = {
            {&ds_gather_pins, VKK_GATHER_PINS, {&sim_to_render_rep, &render_pin_in, &pin_curr}},
            {&ds_gather_reset, VKK_GATHER_PINS, {&sim_to_render_rep, &render_pin_in, &pos}},
            {&ds_interp_coll, VKK_INTERP_COLLIDER, {&coll_prev, &coll_curr, &coll_pos_prev_sub, &coll_pos, &coll_vel, &coll_weld_norm_accum}},
            {&ds_build_leaves, VKK_BUILD_COLL_LEAVES, {&coll_tris, &coll_raw_to_weld, &coll_pos, &tri_to_leaf, &coll_tri_normals, &coll_weld_norm_accum, &bvh_min, &bvh_max}},
            {&ds_norm_coll, VKK_NORM_COLL, {&coll_weld_norm_accum, &coll_weld_normals}},
            {&ds_refit_bvh, VKK_REFIT_BVH_LEVEL, {&bvh_internal_nodes, &bvh_left, &bvh_right, &bvh_min, &bvh_max}},
            {&ds_init_side, VKK_INIT_CLOTH_SIDE, {
                &pos, &coll_tris, &coll_raw_to_weld, &coll_tri_adj, &coll_tri_open_mask,
                &coll_pos, &coll_tri_normals, &coll_weld_normals, &bvh_min, &bvh_max,
                &bvh_left, &bvh_right, &bvh_tri, &comp_id, &rest_clearance,
                &garment_id, &garment_configs, &thick_mult, &coll_tri_mat
            }},
            {&ds_detect_contacts, VKK_DETECT_CONTACTS, {
                &garment_id, &garment_configs, &inv_mass_eff, &thick_mult, &pos, &prev_pos,
                &comp_id, &rest_clearance, &coll_tris, &coll_raw_to_weld, &coll_tri_adj,
                &coll_tri_open_mask, &coll_pos_prev_sub, &coll_pos, &coll_vel, &coll_tri_normals,
                &coll_weld_normals, &bvh_min, &bvh_max, &bvh_left, &bvh_right, &bvh_tri,
                &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed, &coll_tri_mat
            }},
            {&ds_aerodynamics, VKK_AERODYNAMICS, {&sim_tris, &garment_id, &garment_configs, &pos, &vel, &ext_force_fp}},
            {&ds_predict, VKK_PREDICT, {
                &garment_id, &garment_configs, &inv_mass, &pin_weight, &pin_prev, &pin_curr,
                &ext_force_fp, &pos, &prev_pos, &vel, &vel_pred, &inv_mass_eff, &sc_pushed, &force_effectors,
                &garment_eff_mask
            }},
            {&ds_stretch_gs, VKK_SOLVE_DIST_GS, {&stretch_pairs, &stretch_lengths, &stretch_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &stretch_lambdas, &pos, &prev_pos}},
            {&ds_sew_gs, VKK_SOLVE_DIST_GS, {&sew_pairs, &sew_lengths, &sew_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &sew_lambdas, &pos, &prev_pos}},
            {&ds_stretch_jacobi, VKK_SOLVE_DIST_JACOBI, {&stretch_pairs, &stretch_lengths, &stretch_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &stretch_lambdas, &pos, &jacobi_delta_fp, &jacobi_counts, &prev_pos}},
            {&ds_sew_jacobi, VKK_SOLVE_DIST_JACOBI, {&sew_pairs, &sew_lengths, &sew_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &sew_lambdas, &pos, &jacobi_delta_fp, &jacobi_counts, &prev_pos}},
            {&ds_apply_dist_jacobi, VKK_APPLY_JACOBI, {&jacobi_delta_fp, &jacobi_counts, &pos}},
            {&ds_apply_bend_jacobi, VKK_APPLY_JACOBI, {&bend_accum_xyz, &bend_accum_cnt, &pos}},
            {&ds_bend_gs, VKK_SOLVE_BEND_GS, {&bend_quads, &bend_rest_info, &bend_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &pos, &bend_lambdas, &prev_pos}},
            {&ds_bend_jacobi, VKK_SOLVE_BEND_JACOBI, {&bend_quads, &bend_rest_info, &bend_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &pos, &bend_lambdas, &bend_accum_xyz, &bend_accum_cnt, &prev_pos}},
            {&ds_pins_tethers, VKK_PINS_TETHERS, {
                &garment_id, &garment_configs, &inv_mass, &inv_mass_eff, &stretch_vert_mult,
                &pin_weight, &pin_prev, &pin_curr, &tether_anchor, &tether_dist, &pin_lambdas, &pos
            }},
            {&ds_sh_count, VKK_SH_COUNT, {&sim_tris, &garment_id, &pos, &sh_counts, &sh_garment_padding}},
            {&ds_sh_scan_blocks, VKK_SH_SCAN_BLOCKS, {&sh_counts, &sh_starts, &sh_block_sums}},
            {&ds_sh_scan_top, VKK_SH_SCAN_TOP, {&sh_block_sums}},
            {&ds_sh_scan_add, VKK_SH_SCAN_ADD, {&sh_block_sums, &sh_starts, &sh_write_heads}},
            {&ds_sh_scatter, VKK_SH_SCATTER, {&sim_tris, &sh_counts, &sh_write_heads, &sh_sorted_refs}},
            {&ds_sh_solve_sc, VKK_SH_SOLVE_SC, {
                &garment_id, &comp_id, &garment_configs, &sc_edge_pairs, &sim_tris, &pos, &prev_pos,
                &sc_nbr_offsets, &sc_nbr_ids, &inv_mass_eff, &thick_mult, &fric_mult,
                &sh_starts, &sh_counts, &sh_counts, &sh_sorted_refs, &sc_accum_xyz, &sc_accum_cnt
            }},
            {&ds_sh_solve_ee, VKK_SH_SOLVE_EE, {
                &garment_id, &comp_id, &garment_configs, &sc_edge_pairs, &sim_tris, &pos, &prev_pos,
                &sc_nbr_offsets, &sc_nbr_ids, &inv_mass_eff, &thick_mult, &fric_mult,
                &sh_starts, &sh_counts, &sh_counts, &sh_sorted_refs, &sc_accum_xyz, &sc_accum_cnt
            }},
            {&ds_sh_apply_sc, VKK_SH_APPLY_SC, {&sc_accum_xyz, &sc_accum_cnt, &pos, &sc_normal, &sc_pushed}},
            {&ds_solve_contacts, VKK_SOLVE_CONTACTS, {
                &garment_id, &garment_configs, &inv_mass_eff, &thick_mult, &fric_mult, &prev_pos,
                &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed, &pos
            }},
            {&ds_vol_accum, VKK_VOL_ACCUM, {
                &sim_tris, &garment_id, &garment_configs, &garment_ref_vert, &pos, &bend_accum_xyz, &vol_accum_fp
            }},
            {&ds_vol_denom, VKK_VOL_DENOM, {
                &garment_id, &garment_configs, &inv_mass_eff, &garment_denom_ref, &bend_accum_xyz, &vol_accum_fp
            }},
            {&ds_vol_apply, VKK_VOL_APPLY, {
                &garment_id, &garment_configs, &inv_mass_eff, &garment_denom_ref, &vol_accum_fp, &bend_accum_xyz, &pos
            }},
            {&ds_update_vel, VKK_UPDATE_VEL, {
                &garment_id, &garment_configs, &thick_mult, &fric_mult, &pos, &prev_pos, &vel_pred,
                &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed,
                &sc_normal, &sc_pushed, &vel
            }},
            {&ds_reduce_stretch, VKK_REDUCE_STRETCH, {&stretch_pairs, &stretch_lengths, &garment_id, &pos, &garment_max_stretch_bits, &sim_vert_stretch_bits}},
            {&ds_scatter_render, VKK_SCATTER_RENDER, {&render_to_sim, &pos, &render_pos_out, &sim_vert_stretch_bits, &render_stretch_out}},
        };

        uint32_t total_ssbo_bindings = 0;
        std::vector<VkDescriptorSetLayout> layouts;
        layouts.reserve(reqs.size());
        for (const auto& r : reqs) {
            total_ssbo_bindings += static_cast<uint32_t>(r.bufs.size());
            layouts.push_back(g_vk.kernels[r.kid].ds_layout);
        }

        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V, total_ssbo_bindings};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = static_cast<uint32_t>(reqs.size());
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        if (g_vk.api.vkCreateDescriptorPool(g_vk.device, &dpci, nullptr, &desc_pool) != VK_SUCCESS_V) {
            g_last_error = "vkCreateDescriptorPool failed";
            return false;
        }

        std::vector<VkDescriptorSet> allocated(reqs.size(), VK_NULL_H);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = static_cast<uint32_t>(reqs.size());
        dsai.pSetLayouts = layouts.data();
        if (g_vk.api.vkAllocateDescriptorSets(g_vk.device, &dsai, allocated.data()) != VK_SUCCESS_V) {
            g_last_error = "vkAllocateDescriptorSets failed";
            return false;
        }

        std::vector<VkDescriptorBufferInfo> buf_infos(total_ssbo_bindings);
        std::vector<VkWriteDescriptorSet> writes(total_ssbo_bindings);
        size_t w_idx = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            *reqs[i].out_set = allocated[i];
            for (uint32_t b = 0; b < static_cast<uint32_t>(reqs[i].bufs.size()); ++b) {
                buf_infos[w_idx].buffer = reqs[i].bufs[b]->handle;
                buf_infos[w_idx].offset = 0;
                buf_infos[w_idx].range = VK_WHOLE_SIZE_V;

                writes[w_idx] = VkWriteDescriptorSet{};
                writes[w_idx].sType = VK_STYPE_WRITE_DESCRIPTOR_SET;
                writes[w_idx].dstSet = allocated[i];
                writes[w_idx].dstBinding = b;
                writes[w_idx].descriptorCount = 1;
                writes[w_idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V;
                writes[w_idx].pBufferInfo = &buf_infos[w_idx];
                w_idx += 1;
            }
        }
        g_vk.api.vkUpdateDescriptorSets(g_vk.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        return true;
    }

    bool upload_garment_configs(const SolverCommon& c, bool clear_contacts) override {
        size_t cfg_bytes = c.host_garments.size() * sizeof(GpuXpbdGarmentConfig);
        const auto sh_padding = c.self_collision_padding();
        const size_t pad_bytes = sh_padding.size() * sizeof(float);
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        invalidate_schedule();

        // Fast zero-allocation path via persistent mapped io_stage_buf
        if (io_stage_mapped && cfg_bytes > 0 && off_cfg_in + cfg_bytes + pad_bytes <= off_eff_in) {
            std::memcpy(io_stage_mapped + off_cfg_in, c.host_garments.data(), cfg_bytes);
            std::memcpy(io_stage_mapped + off_cfg_in + cfg_bytes, sh_padding.data(), pad_bytes);
            g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
            g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);

            if (clear_contacts) {
                g_vk.api.vkCmdFillBuffer(util_cmd_buf, contact_active.handle, 0, contact_active.alloc_bytes, 0U);
                g_vk.api.vkCmdFillBuffer(util_cmd_buf, contact_pushed.handle, 0, contact_pushed.alloc_bytes, 0U);
                g_vk.api.vkCmdFillBuffer(util_cmd_buf, sc_pushed.handle, 0, sc_pushed.alloc_bytes, 0U);
            }
            VkBufferCopy region{off_cfg_in, 0, static_cast<VkDeviceSize>(cfg_bytes)};
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, garment_configs.handle, 1, &region);
            VkBufferCopy pad_region{off_cfg_in + cfg_bytes, 0, static_cast<VkDeviceSize>(pad_bytes)};
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, sh_garment_padding.handle, 1, &pad_region);
            cmd_barrier(
                util_cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_ACCESS_TRANSFER_WRITE_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V
            );
            g_vk.api.vkEndCommandBuffer(util_cmd_buf);
            return submit_and_wait(util_cmd_buf);
        }

        std::vector<UploadItem> ups = {
            {&garment_configs, c.host_garments.data(), cfg_bytes},
            {&sh_garment_padding, sh_padding.data(), pad_bytes}
        };
        std::vector<VkManagedBuffer*> zs;
        if (clear_contacts) {
            zs = {&contact_active, &contact_pushed, &sc_pushed};
        }
        return batch_upload_and_zero(ups, zs);
    }

    bool upload_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_edge_mult,
        const std::vector<float>& bend_hinge_mult,
        const std::vector<float>& sim_stretch,
        const std::vector<float>& sim_thick,
        const std::vector<float>& sim_fric
    ) override {
        size_t vf = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
        const auto sh_padding = c.self_collision_padding();
        std::vector<UploadItem> ups = {
            {&stretch_vert_mult, sim_stretch.data(), vf},
            {&thick_mult, sim_thick.data(), vf},
            {&fric_mult, sim_fric.data(), vf},
            {&sh_garment_padding, sh_padding.data(), sh_padding.size() * sizeof(float)},
        };
        if (!stretch_edge_mult.empty()) {
            ups.push_back({&stretch_comp_mult, stretch_edge_mult.data(), stretch_edge_mult.size() * sizeof(float)});
        }
        if (!bend_hinge_mult.empty()) {
            ups.push_back({&bend_comp_mult, bend_hinge_mult.data(), bend_hinge_mult.size() * sizeof(float)});
        }
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        invalidate_schedule();
        return batch_upload_and_zero(ups, {});
    }

    bool upload_extra_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_rest_lens,
        const std::vector<float>& tether_dists,
        const std::vector<float>& sim_inv_mass
    ) override {
        std::vector<UploadItem> ups;
        if (!stretch_rest_lens.empty()) {
            ups.push_back({&stretch_lengths, stretch_rest_lens.data(), stretch_rest_lens.size() * sizeof(float)});
        }
        if (!tether_dists.empty()) {
            ups.push_back({&tether_dist, tether_dists.data(), tether_dists.size() * sizeof(float)});
        }
        if (!sim_inv_mass.empty()) {
            size_t vf = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
            ups.push_back({&inv_mass, sim_inv_mass.data(), vf});
            ups.push_back({&inv_mass_eff, sim_inv_mass.data(), vf});
        }
        invalidate_schedule();
        return batch_upload_and_zero(ups, {});
    }

    bool upload_collider_tri_props(
        const SolverCommon& c,
        const std::vector<float>& tri_margin_fric
    ) override {
        size_t ctm_count = static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2;
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        invalidate_schedule();
        if (tri_margin_fric.size() >= ctm_count) {
            return batch_upload_and_zero({{&coll_tri_mat, tri_margin_fric.data(), ctm_count * sizeof(float)}}, {});
        }
        std::vector<float> def_ctm(ctm_count, -1.0f);
        return batch_upload_and_zero({{&coll_tri_mat, def_ctm.data(), ctm_count * sizeof(float)}}, {});
    }

    bool upload_force_effectors(const SolverCommon& c) override {
        int n_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));
        if (n_eff != recorded_num_effectors) {
            invalidate_schedule();
        }
        if (n_eff <= 0) return true;
        size_t eff_bytes = static_cast<size_t>(n_eff) * sizeof(GpuXpbdForceEffector);
        if (io_stage_mapped && off_eff_in + eff_bytes <= io_stage_total) {
            std::memcpy(io_stage_mapped + off_eff_in, c.host_effectors.data(), eff_bytes);
            g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
            g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
            VkBufferCopy region{off_eff_in, 0, static_cast<VkDeviceSize>(eff_bytes)};
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, force_effectors.handle, 1, &region);
            cmd_barrier(
                util_cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_ACCESS_TRANSFER_WRITE_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V
            );
            g_vk.api.vkEndCommandBuffer(util_cmd_buf);
            return submit_and_wait(util_cmd_buf);
        }
        return batch_upload_and_zero({{&force_effectors, c.host_effectors.data(), eff_bytes}}, {});
    }

    bool upload_garment_effector_masks(const SolverCommon& c) override {
        if (c.host_garment_eff_masks.empty()) {
            return batch_upload_and_zero({}, {&garment_eff_mask});
        }
        size_t bytes = c.host_garment_eff_masks.size() * sizeof(uint32_t);
        return batch_upload_and_zero({{&garment_eff_mask, c.host_garment_eff_masks.data(), bytes}}, {});
    }

    bool upload_pin_weights(const SolverCommon& c, const std::vector<float>& sim_pin) override {
        size_t sf1 = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
        if (!batch_upload_and_zero({{&pin_weight, sim_pin.data(), sf1}}, {&pin_lambdas})) return false;
        if (c.num_sim_verts > 0) {
            VkBufferCopy cp_sv3{0, 0, static_cast<VkDeviceSize>(c.num_sim_verts) * 3 * sizeof(float)};
            g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
            g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, pos.handle, pin_prev.handle, 1, &cp_sv3);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, pos.handle, pin_curr.handle, 1, &cp_sv3);
            cmd_barrier(
                util_cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_ACCESS_TRANSFER_WRITE_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V
            );
            g_vk.api.vkEndCommandBuffer(util_cmd_buf);
            if (!submit_and_wait(util_cmd_buf)) return false;
        }
        if (c.has_any_pins != recorded_has_any_pins) {
            invalidate_schedule();
        }
        return true;
    }

    bool read_vertex_stretch_ratios(const SolverCommon& c, float* out_render_ratios) override {
        if (!out_render_ratios || !io_stage_mapped || c.num_render_verts <= 0) return false;
        size_t rf1 = static_cast<size_t>(c.num_render_verts) * sizeof(float);
        g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
        VkBufferCopy cp{0, off_vert_stretch_out, static_cast<VkDeviceSize>(rf1)};
        g_vk.api.vkCmdCopyBuffer(util_cmd_buf, render_stretch_out.handle, io_stage_buf, 1, &cp);
        cmd_barrier(
            util_cmd_buf,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_HOST_BIT_V,
            VK_ACCESS_TRANSFER_WRITE_BIT_V,
            VK_ACCESS_HOST_READ_BIT_V
        );
        g_vk.api.vkEndCommandBuffer(util_cmd_buf);
        if (!submit_and_wait(util_cmd_buf)) return false;
        std::memcpy(out_render_ratios, io_stage_mapped + off_vert_stretch_out, rf1);
        return true;
    }

    bool reset_state(
        const SolverCommon& c,
        const float* initial_render_positions,
        const float* initial_collider_positions
    ) override {
        if (!io_stage_mapped) return false;
        size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
        size_t cv3 = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
        bool has_rpos = (initial_render_positions != nullptr && rv3 > 0);
        bool has_cpos = (initial_collider_positions != nullptr && c.num_coll_verts > 0 && cv3 > 0);

        if (has_rpos) {
            std::memcpy(io_stage_mapped + off_pin_in, initial_render_positions, rv3);
        }
        if (has_cpos) {
            std::memcpy(io_stage_mapped + off_coll_in, initial_collider_positions, cv3);
        }

        g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);

        g_vk.api.vkCmdFillBuffer(util_cmd_buf, vel.handle, 0, vel.alloc_bytes, 0U);
        g_vk.api.vkCmdFillBuffer(util_cmd_buf, vel_pred.handle, 0, vel_pred.alloc_bytes, 0U);
        g_vk.api.vkCmdFillBuffer(util_cmd_buf, ext_force_fp.handle, 0, ext_force_fp.alloc_bytes, 0U);

        int nv = c.num_sim_verts;
        VkBufferCopy cp_sv3{0, 0, static_cast<VkDeviceSize>(nv) * 3 * sizeof(float)};

        if (has_cpos) {
            VkBufferCopy cp_coll{off_coll_in, 0, static_cast<VkDeviceSize>(cv3)};
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, coll_prev.handle, 1, &cp_coll);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, coll_curr.handle, 1, &cp_coll);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, coll_pos_prev_sub.handle, 1, &cp_coll);
        }

        if (has_rpos) {
            VkBufferCopy cp_pin{off_pin_in, 0, static_cast<VkDeviceSize>(rv3)};
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, io_stage_buf, render_pin_in.handle, 1, &cp_pin);
            cmd_barrier(util_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                        VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V);

            cmd_dispatch_1d(util_cmd_buf, VKK_GATHER_PINS, ds_gather_reset, nv, &nv);
            cmd_barrier(util_cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V, VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                        VK_ACCESS_SHADER_WRITE_BIT_V, VK_ACCESS_TRANSFER_READ_BIT_V);
        } else if (nv > 0) {
            // Pure device-to-device restore from resident rest_pos (zero staging allocation & zero PCIe transfer)
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, rest_pos.handle, pos.handle, 1, &cp_sv3);
            cmd_barrier(util_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                        VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_TRANSFER_READ_BIT_V);
        }

        if (nv > 0) {
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, pos.handle, prev_pos.handle, 1, &cp_sv3);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, pos.handle, pin_prev.handle, 1, &cp_sv3);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, pos.handle, pin_curr.handle, 1, &cp_sv3);
            cmd_barrier(util_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                        VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V);
        }

        record_refresh_collider_and_cloth_side(util_cmd_buf, c);
        g_vk.api.vkEndCommandBuffer(util_cmd_buf);
        return submit_and_wait(util_cmd_buf);
    }

    void record_distance_group(
        VkCommandBuffer cmd,
        const SolverCommon& c,
        const ColoredEdgeSet& cset,
        VkDescriptorSet ds_gs,
        VkDescriptorSet ds_jac,
        int is_first_iter,
        int constraint_kind,
        float inv_dt2
    ) {
        if (cset.total_count() == 0) return;

        struct {
            int offset, count, is_first, kind;
            float inv_dt2, sew_override;
        } pc_d{0, 0, is_first_iter, constraint_kind, inv_dt2, -1.0f};

        int num_colors = cset.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int off = cset.color_offsets[col];
            int cnt = cset.color_offsets[col + 1] - off;
            if (cnt <= 0) continue;
            pc_d.offset = off;
            pc_d.count = cnt;
            cmd_dispatch_1d(cmd, VKK_SOLVE_DIST_GS, ds_gs, cnt, &pc_d);
            cmd_compute_barrier(cmd);
        }

        if (cset.overflow_count > 0) {
            pc_d.offset = cset.overflow_offset;
            pc_d.count = cset.overflow_count;
            cmd_dispatch_1d(cmd, VKK_SOLVE_DIST_JACOBI, ds_jac, cset.overflow_count, &pc_d);
            cmd_compute_barrier(cmd);

            struct { int nv; float omega; } pc_aj{c.num_sim_verts, 1.0f};
            cmd_dispatch_1d(cmd, VKK_APPLY_JACOBI, ds_apply_dist_jacobi, c.num_sim_verts, &pc_aj);
            cmd_compute_barrier(cmd);
        }
    }

    void record_bend_group(VkCommandBuffer cmd, const SolverCommon& c, int is_first_iter, float inv_dt2) {
        if (c.bend_set.total_count() == 0) return;

        struct {
            int offset, count, is_first;
            float inv_dt2;
        } pc_b{0, 0, is_first_iter, inv_dt2};

        int num_colors = c.bend_set.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int off = c.bend_set.color_offsets[col];
            int cnt = c.bend_set.color_offsets[col + 1] - off;
            if (cnt <= 0) continue;
            pc_b.offset = off;
            pc_b.count = cnt;
            cmd_dispatch_1d(cmd, VKK_SOLVE_BEND_GS, ds_bend_gs, cnt, &pc_b);
            cmd_compute_barrier(cmd);
        }

        if (c.bend_set.overflow_count > 0) {
            pc_b.offset = c.bend_set.overflow_offset;
            pc_b.count = c.bend_set.overflow_count;
            cmd_dispatch_1d(cmd, VKK_SOLVE_BEND_JACOBI, ds_bend_jacobi, c.bend_set.overflow_count, &pc_b);
            cmd_compute_barrier(cmd);

            struct { int nv; float omega; } pc_aj{c.num_sim_verts, 1.0f};
            cmd_dispatch_1d(cmd, VKK_APPLY_JACOBI, ds_apply_bend_jacobi, c.num_sim_verts, &pc_aj);
            cmd_compute_barrier(cmd);
        }
    }

    bool record_frame_command_buffer(const SolverCommon& c, bool has_pin_in, bool has_coll_in) {
        g_vk.api.vkResetCommandBuffer(sim_cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = 0; // Reusable across all frames without re-recording!
        if (g_vk.api.vkBeginCommandBuffer(sim_cmd_buf, &bi) != VK_SUCCESS_V) return false;

        int nv = c.num_sim_verts;
        int nt = c.num_sim_tris;
        int nrv = c.num_render_verts;
        int ncv = c.num_coll_verts;
        int nct = c.num_coll_tris;
        int nwv = c.num_weld_coll_verts;
        size_t rv3 = static_cast<size_t>(nrv) * 3 * sizeof(float);
        size_t gi_bytes = static_cast<size_t>(c.num_garments) * sizeof(int);

        // HtoD Staging Copies
        if (has_pin_in && rv3 > 0) {
            VkBufferCopy cp{off_pin_in, 0, rv3};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, io_stage_buf, render_pin_in.handle, 1, &cp);
        }
        if (has_coll_in && ncv > 0) {
            VkBufferCopy cp{off_coll_in, 0, static_cast<VkDeviceSize>(ncv) * 3 * sizeof(float)};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, io_stage_buf, coll_curr.handle, 1, &cp);
        }
        if (has_pin_in || has_coll_in) {
            cmd_barrier(
                sim_cmd_buf,
                VK_PIPELINE_STAGE_HOST_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_ACCESS_HOST_WRITE_BIT_V | VK_ACCESS_TRANSFER_WRITE_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V
            );
        }
        if (has_pin_in) {
            cmd_dispatch_1d(sim_cmd_buf, VKK_GATHER_PINS, ds_gather_pins, nv, &nv);
            cmd_compute_barrier(sim_cmd_buf);
        }

        const GpuXpbdParams& p = c.params;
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
        int hc = has_coll ? (c.has_varied_coll_tri_margin ? 3 : (c.num_coll_comps > 1 ? 2 : 1)) : 0;

        float avg_e = std::max(1e-5f, c.cloth_avg_edge);
        float max_push_iter = std::min(avg_e * 0.95f, std::max(avg_e * 0.26f, std::max(avg_e * 0.60f, max_margin_ref * 0.80f)));

        int sc_interval = std::max(1, p.self_collision_interval);
        int sh_table_mask = sh_table_size - 1;
        int sh_num_blocks = sh_table_size / 512;
        int num_stretch_edges = c.stretch_set.total_count();

        auto record_sc_pass = [&](int inter_only, bool include_ee) {
            cmd_barrier(
                sim_cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V,
                VK_ACCESS_TRANSFER_WRITE_BIT_V
            );
            {
                g_vk.api.vkCmdFillBuffer(sim_cmd_buf, sh_counts.handle, 0,
                    self_collision_hash_clear_words(sh_table_size, bounds.any_inter) * sizeof(uint32_t), 0U);
                g_vk.api.vkCmdFillBuffer(sim_cmd_buf, sc_accum_xyz.handle, 0, sc_accum_xyz.alloc_bytes, 0U);
                g_vk.api.vkCmdFillBuffer(sim_cmd_buf, sc_accum_cnt.handle, 0, sc_accum_cnt.alloc_bytes, 0U);
                cmd_barrier(sim_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                            VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V);

                SelfCollisionHashPush pc_sh = self_collision_hash_push(nt, sh_table_size, bounds, inter_only != 0);
                cmd_dispatch_1d(sim_cmd_buf, VKK_SH_COUNT, ds_sh_count, nt, &pc_sh);
                cmd_compute_barrier(sim_cmd_buf);

                cmd_dispatch_groups(sim_cmd_buf, VKK_SH_SCAN_BLOCKS, ds_sh_scan_blocks, static_cast<uint32_t>(sh_num_blocks));
                cmd_compute_barrier(sim_cmd_buf);

                cmd_dispatch_groups(sim_cmd_buf, VKK_SH_SCAN_TOP, ds_sh_scan_top, 1, &sh_num_blocks);
                cmd_compute_barrier(sim_cmd_buf);

                cmd_dispatch_groups(sim_cmd_buf, VKK_SH_SCAN_ADD, ds_sh_scan_add, static_cast<uint32_t>(sh_num_blocks));
                cmd_compute_barrier(sim_cmd_buf);

                cmd_dispatch_1d(sim_cmd_buf, VKK_SH_SCATTER, ds_sh_scatter, nt, &pc_sh);
                cmd_compute_barrier(sim_cmd_buf);
            }

            SelfCollisionSolvePush pc_sc{nv, inter_only, sh_table_mask, SelfCollisionBounds::intra_floor,
                bounds.max_diameter, SelfCollisionBounds::inter_floor, SelfCollisionBounds::intra_cap};
            const bool point_pass = c.self_collision_needs_point_pass(inter_only != 0, bounds.any_inter);
            if (point_pass) cmd_dispatch_1d(sim_cmd_buf, VKK_SH_SOLVE_SC, ds_sh_solve_sc, nv, &pc_sc);

            if (include_ee && (inter_only ? bounds.any_inter : bounds.any_intra || bounds.any_inter) && num_sc_edges > 0) {
                if (point_pass) cmd_compute_barrier(sim_cmd_buf);
                pc_sc.num_items = num_sc_edges;
                cmd_dispatch_1d(sim_cmd_buf, VKK_SH_SOLVE_EE, ds_sh_solve_ee, num_sc_edges, &pc_sc);
            }
            cmd_compute_barrier(sim_cmd_buf);

            struct { int nv, pad; } pc_app{nv, 0};
            cmd_dispatch_1d(sim_cmd_buf, VKK_SH_APPLY_SC, ds_sh_apply_sc, nv, &pc_app);
            cmd_compute_barrier(sim_cmd_buf);
        };

        for (int step = 0; step < substeps; ++step) {
            float alpha_prev = static_cast<float>(step) / static_cast<float>(substeps);
            float alpha = static_cast<float>(step + 1) / static_cast<float>(substeps);

            if (has_coll && has_coll_in) {
                record_collider_refit_commands(sim_cmd_buf, c, alpha_prev, alpha, inv_frame_dt);
            }

            if (any_aero && nt > 0) {
                cmd_dispatch_1d(sim_cmd_buf, VKK_AERODYNAMICS, ds_aerodynamics, nt, &nt);
                cmd_compute_barrier(sim_cmd_buf);
            }

            {
                struct { int nv; float dt, alpha; int neff; } pc_pr{nv, sub_dt, alpha, num_eff};
                cmd_dispatch_1d(sim_cmd_buf, VKK_PREDICT, ds_predict, nv, &pc_pr);
                cmd_compute_barrier(sim_cmd_buf);
            }

            if (has_coll || any_ground) {
                DetectContactsPush pc_det{
                    nv, hc, c.collider_rc_slots(), sub_dt, avg_e, c.max_coll_tri_margin, c.num_coll_comps, c.num_solid_comps
                };
                cmd_dispatch_1d(sim_cmd_buf, VKK_DETECT_CONTACTS, ds_detect_contacts, nv, &pc_det);
                cmd_compute_barrier(sim_cmd_buf);
            }

            bool do_sc = ((bounds.any_intra || bounds.any_inter) && nt > 0 && (step % sc_interval == 0));
            if (do_sc) {
                record_sc_pass(0, bounds.any_intra);
            }

            struct { int nv; float dt, mpi; } pc_cp{nv, sub_dt, max_push_iter};
            struct { int nv, first; float alpha, idt2; } pc_pt{nv, 0, alpha, inv_dt2};

            for (int it = 0; it < iters; ++it) {
                int is_first = (it == 0) ? 1 : 0;
                record_distance_group(sim_cmd_buf, c, c.stretch_set, ds_stretch_gs, ds_stretch_jacobi, is_first, 0, inv_dt2);
                record_distance_group(sim_cmd_buf, c, c.stretch_set, ds_stretch_gs, ds_stretch_jacobi, 0, 0, inv_dt2);
                record_bend_group(sim_cmd_buf, c, is_first, inv_dt2);
                if (c.sew_set.total_count() > 0) {
                    record_distance_group(sim_cmd_buf, c, c.sew_set, ds_sew_gs, ds_sew_jacobi, is_first, 1, inv_dt2);
                }

                if (c.has_any_pins) {
                    pc_pt.first = is_first;
                    cmd_dispatch_1d(sim_cmd_buf, VKK_PINS_TETHERS, ds_pins_tethers, nv, &pc_pt);
                    cmd_compute_barrier(sim_cmd_buf);
                }

                if (has_coll || any_ground) {
                    cmd_dispatch_1d(sim_cmd_buf, VKK_SOLVE_CONTACTS, ds_solve_contacts, nv, &pc_cp);
                    cmd_compute_barrier(sim_cmd_buf);
                }
            }

            if (do_sc && bounds.any_inter) {
                record_sc_pass(1, true);
                record_distance_group(sim_cmd_buf, c, c.stretch_set, ds_stretch_gs, ds_stretch_jacobi, 0, 2, inv_dt2);
                record_sc_pass(1, true);
                if (has_coll || any_ground) {
                    cmd_dispatch_1d(sim_cmd_buf, VKK_SOLVE_CONTACTS, ds_solve_contacts, nv, &pc_cp);
                    cmd_compute_barrier(sim_cmd_buf);
                }
            }

            if (any_vol_constraint && nt > 0 && nv > 0) {
                cmd_barrier(
                    sim_cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                    VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                    VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V,
                    VK_ACCESS_TRANSFER_WRITE_BIT_V
                );
                g_vk.api.vkCmdFillBuffer(sim_cmd_buf, vol_accum_fp.handle, 0, vol_accum_fp.alloc_bytes, 0U);
                cmd_barrier(
                    sim_cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                    VK_ACCESS_TRANSFER_WRITE_BIT_V,
                    VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V
                );

                cmd_dispatch_1d(sim_cmd_buf, VKK_VOL_ACCUM, ds_vol_accum, nt, &nt);
                cmd_compute_barrier(sim_cmd_buf);

                cmd_dispatch_1d(sim_cmd_buf, VKK_VOL_DENOM, ds_vol_denom, nv, &nv);
                cmd_compute_barrier(sim_cmd_buf);

                struct { int nv; float idt2; } pc_va{nv, inv_dt2};
                cmd_dispatch_1d(sim_cmd_buf, VKK_VOL_APPLY, ds_vol_apply, nv, &pc_va);
                cmd_compute_barrier(sim_cmd_buf);

                if (has_coll || any_ground) {
                    cmd_dispatch_1d(sim_cmd_buf, VKK_SOLVE_CONTACTS, ds_solve_contacts, nv, &pc_cp);
                    cmd_compute_barrier(sim_cmd_buf);
                }
            }

            {
                struct { int nv; float dt, idt, cae; } pc_uv{nv, sub_dt, inv_sub_dt, avg_e};
                cmd_dispatch_1d(sim_cmd_buf, VKK_UPDATE_VEL, ds_update_vel, nv, &pc_uv);
                cmd_compute_barrier(sim_cmd_buf);
            }
        }

        // Advance kinematic buffers & clear stretch reduction accumulators
        cmd_barrier(sim_cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V, VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                    VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V,
                    VK_ACCESS_TRANSFER_READ_BIT_V | VK_ACCESS_TRANSFER_WRITE_BIT_V);

        if (has_pin_in && nv > 0) {
            VkBufferCopy cp_pin{0, 0, static_cast<VkDeviceSize>(nv) * 3 * sizeof(float)};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, pin_curr.handle, pin_prev.handle, 1, &cp_pin);
        }
        if (has_coll && has_coll_in) {
            VkBufferCopy cp_coll{0, 0, static_cast<VkDeviceSize>(ncv) * 3 * sizeof(float)};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, coll_curr.handle, coll_prev.handle, 1, &cp_coll);
        }
        g_vk.api.vkCmdFillBuffer(sim_cmd_buf, garment_max_stretch_bits.handle, 0, garment_max_stretch_bits.alloc_bytes, 0U);
        g_vk.api.vkCmdFillBuffer(sim_cmd_buf, sim_vert_stretch_bits.handle, 0, sim_vert_stretch_bits.alloc_bytes, 0U);

        cmd_barrier(sim_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                    VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V);

        if (num_stretch_edges > 0) {
            cmd_dispatch_1d(sim_cmd_buf, VKK_REDUCE_STRETCH, ds_reduce_stretch, num_stretch_edges, &num_stretch_edges);
            cmd_compute_barrier(sim_cmd_buf);
        }
        cmd_dispatch_1d(sim_cmd_buf, VKK_SCATTER_RENDER, ds_scatter_render, nrv, &nrv);

        // Copy outputs to Host-Visible Coherent Staging Arena
        cmd_barrier(sim_cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V, VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                    VK_ACCESS_SHADER_WRITE_BIT_V, VK_ACCESS_TRANSFER_READ_BIT_V);

        if (rv3 > 0) {
            VkBufferCopy out_pos_cp{0, off_pos_out, rv3};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, render_pos_out.handle, io_stage_buf, 1, &out_pos_cp);
        }
        if (gi_bytes > 0) {
            VkBufferCopy out_str_cp{0, off_stretch_out, gi_bytes};
            g_vk.api.vkCmdCopyBuffer(sim_cmd_buf, garment_max_stretch_bits.handle, io_stage_buf, 1, &out_str_cp);
        }
        cmd_barrier(sim_cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT_V, VK_PIPELINE_STAGE_HOST_BIT_V,
                    VK_ACCESS_TRANSFER_WRITE_BIT_V, VK_ACCESS_HOST_READ_BIT_V);

        if (g_vk.api.vkEndCommandBuffer(sim_cmd_buf) != VK_SUCCESS_V) return false;
        recorded_has_pin = has_pin_in;
        recorded_has_coll = has_coll_in;
        recorded_has_any_pins = c.has_any_pins;
        recorded_num_effectors = num_eff;
        cmd_dirty = false;
        return true;
    }

    bool step_frame(
        SolverCommon& c,
        const float* render_pin_target_curr,
        const float* collider_verts_curr,
        float* out_render_positions
    ) override {
        auto t_start = std::chrono::high_resolution_clock::now();
        has_stepped = true;
        if (cloth_side_dirty) {
            if (!refresh_cloth_side_only(c)) return false;
        }

        size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);

        bool any_body = false;
        for (const auto& gc : c.host_garments) {
            if (gc.enable_body_collision) { any_body = true; break; }
        }

        bool has_pin_in = c.check_and_update_pins_moved(render_pin_target_curr);
        if (has_pin_in && rv3 > 0) {
            std::memcpy(io_stage_mapped + off_pin_in, render_pin_target_curr, rv3);
        }

        bool has_coll_in = c.check_and_update_coll_moved(any_body, collider_verts_curr);
        if (has_coll_in) {
            size_t cv3 = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
            std::memcpy(io_stage_mapped + off_coll_in, collider_verts_curr, cv3);
        } else if (!c.coll_stationary_ready && c.num_coll_verts > 0) {
            VkBufferCopy cp_coll{0, 0, static_cast<VkDeviceSize>(c.num_coll_verts) * 3 * sizeof(float)};
            g_vk.api.vkResetCommandBuffer(util_cmd_buf, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
            g_vk.api.vkBeginCommandBuffer(util_cmd_buf, &bi);
            g_vk.api.vkCmdCopyBuffer(util_cmd_buf, coll_curr.handle, coll_pos_prev_sub.handle, 1, &cp_coll);
            g_vk.api.vkCmdFillBuffer(util_cmd_buf, coll_vel.handle, 0, coll_vel.alloc_bytes, 0U);
            cmd_barrier(
                util_cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V,
                VK_ACCESS_TRANSFER_WRITE_BIT_V,
                VK_ACCESS_SHADER_READ_BIT_V
            );
            g_vk.api.vkEndCommandBuffer(util_cmd_buf);
            if (!submit_and_wait(util_cmd_buf)) return false;
            c.coll_stationary_ready = true;
        }

        int cur_num_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));
        if (cmd_dirty ||
            has_pin_in != recorded_has_pin ||
            has_coll_in != recorded_has_coll ||
            c.has_any_pins != recorded_has_any_pins ||
            cur_num_eff != recorded_num_effectors) {
            if (!record_frame_command_buffer(c, has_pin_in, has_coll_in)) {
                g_last_error = "Failed to record Vulkan simulation command buffer";
                return false;
            }
        }

        if (!submit_and_wait(sim_cmd_buf)) return false;

        std::memcpy(out_render_positions, io_stage_mapped + off_pos_out, rv3);
        const int* stretch_bits = reinterpret_cast<const int*>(io_stage_mapped + off_stretch_out);
        for (int g = 0; g < c.num_garments; ++g) {
            float val = std::bit_cast<float>(static_cast<unsigned int>(stretch_bits[g]));
            c.host_last_max_stretch[g] = (val > 0.0f && std::isfinite(val)) ? val : 1.0f;
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        c.last_step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
        return true;
    }

    void free_all() {
        if (!g_vk.device) return;
        std::lock_guard<std::mutex> lock(g_vk.mtx);
        g_vk.api.vkQueueWaitIdle(g_vk.compute_queue);

        if (submit_fence) {
            g_vk.api.vkDestroyFence(g_vk.device, submit_fence, nullptr);
            submit_fence = VK_NULL_H;
        }
        if (cmd_pool) {
            g_vk.api.vkDestroyCommandPool(g_vk.device, cmd_pool, nullptr);
            cmd_pool = VK_NULL_H;
            sim_cmd_buf = nullptr;
            util_cmd_buf = nullptr;
        }
        if (desc_pool) {
            g_vk.api.vkDestroyDescriptorPool(g_vk.device, desc_pool, nullptr);
            desc_pool = VK_NULL_H;
        }
        if (io_stage_mapped) {
            g_vk.api.vkUnmapMemory(g_vk.device, io_stage_mem);
            io_stage_mapped = nullptr;
        }
        if (io_stage_buf) {
            g_vk.api.vkDestroyBuffer(g_vk.device, io_stage_buf, nullptr);
            io_stage_buf = VK_NULL_H;
        }
        if (io_stage_mem) {
            g_vk.api.vkFreeMemory(g_vk.device, io_stage_mem, nullptr);
            io_stage_mem = VK_NULL_H;
        }
        for (VkManagedBuffer* mb : all_device_bufs) {
            if (mb && mb->handle) {
                g_vk.api.vkDestroyBuffer(g_vk.device, mb->handle, nullptr);
                mb->handle = VK_NULL_H;
            }
        }
        all_device_bufs.clear();
        if (device_arena_mem) {
            g_vk.api.vkFreeMemory(g_vk.device, device_arena_mem, nullptr);
            device_arena_mem = VK_NULL_H;
        }
    }
};
