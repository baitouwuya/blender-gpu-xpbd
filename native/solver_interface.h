// SPDX-License-Identifier: GPL-2.0-or-later
// Backend-Agnostic Solver Session State & IGpuSolverBackend Interface (CUDA / Vulkan / Metal)

#pragma once

#include "collider_bvh.h"
#include "platform_dl.h"
#include "shared_types.h"
#include "topology_prep.h"

#include <algorithm>
#include <cmath>
#include <vector>

inline GpuXpbdGarmentConfig params_to_garment_config(const GpuXpbdParams& p, float avg_edge) {
    GpuXpbdGarmentConfig gc{};
    gc.stretch_compliance = p.stretch_compliance;
    gc.bend_compliance = p.bend_compliance;
    gc.sew_compliance = p.sew_compliance;
    gc.pin_compliance = p.pin_compliance;
    gc.shrink_factor = p.shrink_factor;
    gc.sew_rest_scale = p.sew_rest_scale;
    gc.sor_omega = p.sor_omega;
    gc.hard_pin_mode = p.hard_pin_mode;
    gc.enable_tether = p.enable_tether;
    gc.tether_max_scale = p.tether_max_scale;
    gc.tether_stiffness = p.tether_stiffness;
    gc.avg_edge_length = avg_edge;
    gc.gravity[0] = p.gravity[0];
    gc.gravity[1] = p.gravity[1];
    gc.gravity[2] = p.gravity[2];
    gc.damping = p.damping;
    gc.max_speed = p.max_speed;
    gc.sleep_threshold = p.sleep_threshold;
    gc.enable_wind = p.enable_wind;
    gc.wind_vel[0] = p.wind_vel[0];
    gc.wind_vel[1] = p.wind_vel[1];
    gc.wind_vel[2] = p.wind_vel[2];
    gc.air_drag = p.air_drag;
    gc.air_lift = p.air_lift;
    gc.enable_self_collision = p.enable_self_collision;
    gc.collide_other_garments = 1;
    gc.cloth_thickness = p.cloth_thickness;
    gc.self_friction = p.self_friction;
    gc.enable_body_collision = p.enable_body_collision;
    gc.collision_margin = p.collision_margin;
    gc.body_friction = p.body_friction;
    gc.enable_ground = p.enable_ground;
    gc.ground_z = p.ground_z;
    gc.ground_friction = p.ground_friction;
    return gc;
}

struct SolverCommon {
    int num_render_verts = 0;
    int num_sim_verts = 0;
    int num_sim_tris = 0;
    int num_garments = 1;
    int num_cloth_components = 1;
    int num_coll_verts = 0;
    int num_weld_coll_verts = 0;
    int num_coll_tris = 0;
    int num_bvh_nodes = 0;
    int collider_open_edges = 0;
    int collider_nonmanifold_edges = 0;
    float collider_max_edge = 0.0f;
    float collider_avg_edge = 0.02f;
    float cloth_avg_edge = 0.015f;
    float cloth_max_tri_radius = 0.015f;
    float max_thick_mult = 1.0f;
    float last_step_ms = 0.0f;

    ColoredEdgeSet stretch_set;
    ColoredHingeSet bend_set;
    ColoredEdgeSet sew_set;
    std::vector<int> bvh_level_offsets;

    std::vector<int> host_render_to_sim;
    std::vector<float> garment_avg_edge;
    std::vector<GpuXpbdGarmentConfig> host_garments;
    std::vector<float> host_last_max_stretch;
    bool using_explicit_garments = false;
    GpuXpbdParams params{};

    // Frees duplicate CPU topology buffers once they have been uploaded to device VRAM
    void release_uploaded_rest_data() {
        stretch_set.rest_lengths.clear();
        stretch_set.rest_lengths.shrink_to_fit();
        sew_set.pairs.clear();
        sew_set.pairs.shrink_to_fit();
        sew_set.rest_lengths.clear();
        sew_set.rest_lengths.shrink_to_fit();
        bend_set.rest_info.clear();
        bend_set.rest_info.shrink_to_fit();
    }

    void init_default_params() {
        params.substeps = 12;
        params.constraint_iters = 3;
        params.frame_dt = 1.0f / 24.0f;
        params.stretch_compliance = 1e-6f;
        params.bend_compliance = 0.02f;
        params.sew_compliance = 1e-5f;
        params.pin_compliance = 1e-5f;
        params.shrink_factor = 1.0f;
        params.sew_rest_scale = 0.0f;
        params.sor_omega = 1.05f;
        params.hard_pin_mode = 1;
        params.enable_tether = 1;
        params.tether_max_scale = 1.08f;
        params.tether_stiffness = 0.85f;
        params.gravity[0] = 0.0f;
        params.gravity[1] = 0.0f;
        params.gravity[2] = -9.81f;
        params.damping = 1.5f;
        params.max_speed = 25.0f;
        params.sleep_threshold = 0.006f;
        params.enable_wind = 0;
        params.air_drag = 0.4f;
        params.air_lift = 0.1f;
        params.enable_self_collision = 1;
        params.self_collision_interval = 1;
        params.cloth_thickness = 0.0035f;
        params.self_friction = 0.25f;
        params.enable_body_collision = 1;
        params.collision_margin = 0.008f;
        params.body_friction = 0.35f;
        params.enable_ground = 0;
        params.ground_z = 0.0f;
        params.ground_friction = 0.5f;
    }

    void reduce_vertex_maps(
        const float* stretch_comp_mult,
        const float* bend_comp_mult,
        const float* thickness_mult,
        const float* friction_mult,
        std::vector<float>& out_stretch_edges,
        std::vector<float>& out_bend_hinges,
        std::vector<float>& out_sim_stretch,
        std::vector<float>& out_sim_thick,
        std::vector<float>& out_sim_fric
    ) {
        const int R = num_render_verts;
        const int V = num_sim_verts;
        std::vector<int> counts(V, 0);
        for (int r = 0; r < R; ++r) {
            counts[host_render_to_sim[r]] += 1;
        }

        auto reduce_one = [&](const float* src, float lo, float hi, std::vector<float>& out_sim) {
            out_sim.assign(V, 0.0f);
            if (!src) {
                std::fill(out_sim.begin(), out_sim.end(), 1.0f);
                return;
            }
            for (int r = 0; r < R; ++r) {
                int sid = host_render_to_sim[r];
                float val = std::isfinite(src[r]) ? std::clamp(src[r], lo, hi) : 1.0f;
                out_sim[sid] += val;
            }
            for (int i = 0; i < V; ++i) {
                out_sim[i] = (counts[i] > 0) ? (out_sim[i] / static_cast<float>(counts[i])) : 1.0f;
            }
        };

        std::vector<float> sim_bend;
        reduce_one(stretch_comp_mult, 1e-6f, 1e6f, out_sim_stretch);
        reduce_one(bend_comp_mult, 1e-6f, 1e6f, sim_bend);
        reduce_one(thickness_mult, 0.05f, 10.0f, out_sim_thick);
        reduce_one(friction_mult, 0.0f, 10.0f, out_sim_fric);

        float max_tm = 1.0f;
        for (float tm : out_sim_thick) {
            if (tm > max_tm) max_tm = tm;
        }
        max_thick_mult = max_tm;

        int ne = stretch_set.total_count();
        out_stretch_edges.assign(ne, 1.0f);
        for (int k = 0; k < ne; ++k) {
            int u = stretch_set.pairs[k * 2 + 0];
            int v = stretch_set.pairs[k * 2 + 1];
            out_stretch_edges[k] = 0.5f * (out_sim_stretch[u] + out_sim_stretch[v]);
        }

        int nb = bend_set.total_count();
        out_bend_hinges.assign(nb, 1.0f);
        for (int k = 0; k < nb; ++k) {
            int i0 = bend_set.quads[k * 4 + 0];
            int i1 = bend_set.quads[k * 4 + 1];
            int i2 = bend_set.quads[k * 4 + 2];
            int i3 = bend_set.quads[k * 4 + 3];
            float base_cm = (k < static_cast<int>(bend_set.base_comp_mult.size())) ? bend_set.base_comp_mult[k] : 1.0f;
            out_bend_hinges[k] = base_cm * 0.25f * (sim_bend[i0] + sim_bend[i1] + sim_bend[i2] + sim_bend[i3]);
        }
    }
};

struct IGpuSolverBackend {
    virtual ~IGpuSolverBackend() = default;

    virtual int backend_kind() const = 0;
    virtual int shader_code_tag() const = 0; // 1=CUBIN, 0=PTX, 2=SPIR-V, 3=METAL

    virtual bool init(
        const SolverCommon& common,
        const PreparedClothTopology& topo,
        const PreparedColliderTopology* coll_prep,
        const float* coll_verts_init,
        const int* coll_tris_init
    ) = 0;

    virtual bool upload_garment_configs(const SolverCommon& common, bool clear_contacts) = 0;

    virtual bool upload_vertex_maps(
        const SolverCommon& common,
        const std::vector<float>& stretch_edge_mult,
        const std::vector<float>& bend_hinge_mult,
        const std::vector<float>& sim_stretch,
        const std::vector<float>& sim_thick,
        const std::vector<float>& sim_fric
    ) = 0;

    virtual void invalidate_schedule() = 0;

    virtual bool reset_state(
        const SolverCommon& common,
        const float* initial_render_positions,
        const float* initial_collider_positions
    ) = 0;

    virtual bool step_frame(
        SolverCommon& common,
        const float* render_pin_target_curr,
        const float* collider_verts_curr,
        float* out_render_positions
    ) = 0;

    // Optional Unified Memory (Apple Silicon Metal UMA) zero-copy render output pointer
    virtual float* mapped_render_output_ptr() const { return nullptr; }
};
