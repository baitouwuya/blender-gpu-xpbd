// SPDX-License-Identifier: GPL-2.0-or-later
// Backend-Agnostic Solver Session State & IGpuSolverBackend Interface (CUDA / Vulkan / Metal)

#pragma once

#include "collider_bvh.h"
#include "platform_dl.h"
#include "shared_types.h"
#include "topology_prep.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Host-owned rest_volume is zero or has magnitude >= 1e-7 for a cloth garment.
// This exact finite tag (0xb3800000) cannot collide with a signed cloth volume.
inline constexpr float strand_rest_volume_tag = -0x1p-24f;

inline GpuXpbdGarmentConfig params_to_garment_config(const GpuXpbdParams& p) {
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
    gc.constraint_damping = p.constraint_damping;
    gc.enable_pressure = p.enable_pressure;
    gc.pressure = p.pressure;
    gc.volume_scale = (p.volume_scale > 0.01f) ? p.volume_scale : 1.0f;
    gc.volume_compliance = p.volume_compliance;
    return gc;
}

struct SelfCollisionBounds {
    static constexpr float intra_floor = 0.11f; // edge contacts cover crossings; avoid padding sharp folds into a wedge
    static constexpr float inter_floor = 0.26f; // per participant
    static constexpr float intra_cap = 0.78f;

    static float intra_radius(float scaled_thickness, float avg_edge, bool strand) {
        return strand ? scaled_thickness
                      : std::min(std::max(scaled_thickness, intra_floor * avg_edge), intra_cap * avg_edge);
    }

    static float inter_radius(float scaled_thickness, float avg_edge, float edge_cap, bool strand) {
        return strand ? scaled_thickness : std::max(scaled_thickness, inter_floor * std::min(avg_edge, edge_cap));
    }

    bool any_intra;
    bool any_inter;
    float max_diameter;
    float inv_base_cell;
    float inter_edge_cap;
};

// Header: active levels, primitive count/flags, base reciprocal, inter edge cap.
// Then bucket counts, bucket masks, and four placement words per primitive.
inline size_t self_collision_hash_clear_words(int table_size, bool any_inter) {
    return 4 + (any_inter ? 2 : 1) * static_cast<size_t>(table_size);
}

inline size_t self_collision_hash_bytes(int table_size, int num_tris) {
    return (self_collision_hash_clear_words(table_size, true) + 4 * static_cast<size_t>(num_tris)) * sizeof(int);
}

// A face or segment can write at most 2 cells per axis. The scan uses signed indices.
inline constexpr int self_collision_max_tris = 0x7fffffff / 8;
inline size_t self_collision_reference_bytes(int num_tris) {
    return 8 * 4 * static_cast<size_t>(num_tris) * sizeof(uint32_t);
}

inline int self_collision_table_size(int num_tris) {
    if (num_tris >= 65536) return choose_sh_table_size(num_tris);
    int size = 1024; // minimum scan tile on CUDA
    while (size < 4 * num_tris) size *= 2;
    return size;
}

struct SelfCollisionHashPush {
    uint32_t tri_count_flags; // high bits: any inter-garment pairs, inter-only pass
    int table_size;
    float inv_base_cell;
    float inter_edge_cap;
};

inline SelfCollisionHashPush self_collision_hash_push(int num_tris, int table_size,
                                                      SelfCollisionBounds bounds, bool inter_only) {
    return {static_cast<uint32_t>(num_tris) | (bounds.any_inter ? 0x80000000u : 0u) |
            (inter_only ? 0x40000000u : 0u), table_size, bounds.inv_base_cell, bounds.inter_edge_cap};
}

struct SelfCollisionSolvePush {
    int num_items, inter_only, table_mask;
    float intra_floor, max_diameter, inter_floor, intra_cap;
};
static_assert(sizeof(SelfCollisionHashPush) == 16 && sizeof(SelfCollisionSolvePush) == 28);

// Component IDs, side flags, signed inside hints, strand recovery hints,
// overflow strand host-mask planes (eligible IDs 31+), collider source IDs,
// then cloth votes (only for interior-eligible components).
// Self-collision only reads the first array.
inline size_t collider_source_id_offset(int num_verts, int num_solid_comps) {
    return static_cast<size_t>(num_verts) * (4 + num_solid_comps / 32);
}

struct ClothSidePush { int num_verts, rc_slots, pass; float max_coll_margin; int num_coll_comps; };
struct DetectContactsPush {
    int num_verts, has_collider_bvh, rc_slots;
    float dt, cloth_avg_edge, max_coll_margin;
    int num_coll_comps, num_solid_comps;
};
static_assert(sizeof(ClothSidePush) == 20 && sizeof(DetectContactsPush) == 32);

inline int pack_cloth_side_pass(int num_solid_comps, int pass_op) {
    const uint32_t packed = (static_cast<uint32_t>(num_solid_comps) << 2) |
                            static_cast<uint32_t>(pass_op & 3);
    return static_cast<int>(packed);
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
    int num_coll_comps = 0;
    int num_solid_comps = 0;
    int collider_open_edges = 0;
    int collider_nonmanifold_edges = 0;
    float collider_max_edge = 0.0f;
    float collider_avg_edge = 0.02f;
    float cloth_avg_edge = 0.015f;
    float cloth_max_tri_radius = 0.015f;
    float max_thick_mult = 1.0f;
    float max_coll_tri_margin = 0.0f;
    bool has_varied_coll_tri_margin = false;
    float last_step_ms = 0.0f;

    ColoredEdgeSet stretch_set;
    ColoredHingeSet bend_set;
    ColoredEdgeSet sew_set;
    std::vector<int> bvh_level_offsets;

    std::vector<int> host_render_to_sim;
    std::vector<int> host_sim_to_render_rep;
    std::vector<int> host_sim_garment_id;
    std::vector<float> host_base_inv_mass;
    std::vector<float> host_stretch_base_lengths;
    std::vector<float> host_base_tether_dist;
    std::vector<int> pinned_render_reps;
    std::vector<float> host_last_compact_pins;
    std::vector<float> host_last_coll_verts;
    std::vector<float> garment_avg_edge;
    std::vector<float> garment_max_thick_mult;
    std::vector<uint8_t> garment_is_strand;
    std::vector<int> garment_ref_vert;
    std::vector<float> garment_rest_vol;
    std::vector<float> garment_vol_denom_ref;
    std::vector<GpuXpbdGarmentConfig> host_garments;
    std::vector<GpuXpbdForceEffector> host_effectors;
    std::vector<uint32_t> host_garment_eff_masks;
    std::vector<float> host_last_max_stretch;
    bool using_explicit_garments = false;
    bool has_any_pins = false;
    bool pin_tracking_valid = false;
    bool coll_stationary_ready = true;
    GpuXpbdParams params{};

    void apply_garment_topology(int g, GpuXpbdGarmentConfig& gc) const {
        gc.avg_edge_length = garment_avg_edge[g];
        const bool strand = garment_is_strand[g] != 0;
        gc.rest_volume = strand ? strand_rest_volume_tag : garment_rest_vol[g];
        if (strand) gc.enable_pressure = 0;
    }

    size_t cloth_component_vote_offset() const {
        return collider_source_id_offset(num_sim_verts, num_solid_comps) + num_coll_comps;
    }

    size_t cloth_component_words() const {
        return cloth_component_vote_offset() + static_cast<size_t>(num_cloth_components) * num_solid_comps;
    }

    std::vector<int> make_cloth_components(const PreparedClothTopology& topo, const PreparedColliderTopology* coll) const {
        std::vector<int> components(cloth_component_words());
        std::copy(topo.comp_id.begin(), topo.comp_id.end(), components.begin());
        if (coll) {
            std::copy(coll->component_source_ids.begin(), coll->component_source_ids.end(),
                      components.begin() + collider_source_id_offset(num_sim_verts, num_solid_comps));
        }
        return components;
    }

    int collider_rc_slots() const {
        if (num_coll_comps <= 1 || num_sim_verts <= 0) return 1;
        int max_by_mem = std::max(1, 16777216 / std::max(1, num_sim_verts));
        return std::clamp(num_coll_comps, 1, std::min(64, max_by_mem));
    }

    float self_collision_inter_edge_cap() const {
        // A strand's sampling length must not change a cloth face's gap padding.
        float inter_e0 = 0.0f, inter_e1 = 0.0f;
        for (int g = 0; g < num_garments; ++g) {
            if (!garment_is_strand[g] && garment_max_thick_mult[g] > 0.0f && host_garments[g].collide_other_garments) {
                const float e = std::max(1e-5f, host_garments[g].avg_edge_length);
                if (e >= inter_e0) { inter_e1 = inter_e0; inter_e0 = e; }
                else if (e > inter_e1) { inter_e1 = e; }
            }
        }
        return inter_e1 > 0.0f ? inter_e1 : inter_e0;
    }

    // Flat intra/inter radius columns, also the layout of the GPU vec2 array.
    // Initialization uploads unit vertex maps; subsequent uploads use their live maxima.
    std::vector<float> self_collision_padding(bool unit_thickness = false) const {
        std::vector<float> padding(static_cast<size_t>(num_garments) * 2);
        const float inter_cap = self_collision_inter_edge_cap();
        for (int g = 0; g < num_garments; ++g) {
            const auto& gc = host_garments[g];
            if (garment_max_thick_mult[g] == 0.0f) continue;
            const float tm = unit_thickness ? 1.0f : garment_max_thick_mult[g];
            const float e = std::max(1e-5f, gc.avg_edge_length);
            const float r = std::max(1e-4f, gc.cloth_thickness) * tm;
            const bool strand = garment_is_strand[g] != 0;
            if (gc.enable_self_collision) {
                padding[g * 2] = SelfCollisionBounds::intra_radius(r, e, strand);
            }
            if (gc.collide_other_garments) {
                padding[g * 2 + 1] = SelfCollisionBounds::inter_radius(r, e, inter_cap, strand);
            }
        }
        return padding;
    }

    SelfCollisionBounds self_collision_bounds() const {
        float intra_d = 0.0f;
        float inter_r0 = 0.0f, inter_r1 = 0.0f;
        float intra_min_e = 0.0f, inter_min_e = 0.0f;
        int inter_count = 0;
        const float inter_cap = self_collision_inter_edge_cap();
        for (int g = 0; g < num_garments; ++g) {
            const auto& gc = host_garments[g];
            const float tm = garment_max_thick_mult[g];
            if (tm == 0.0f) continue; // no sim vertices in this garment
            const float avg_e = std::max(1e-5f, gc.avg_edge_length);
            const float r = std::max(1e-4f, gc.cloth_thickness) * tm;
            const bool strand = garment_is_strand[g] != 0;
            if (gc.enable_self_collision) {
                intra_min_e = intra_min_e > 0.0f ? std::min(intra_min_e, avg_e) : avg_e;
                intra_d = std::max(intra_d, 2.0f * SelfCollisionBounds::intra_radius(r, avg_e, strand));
            }
            if (gc.collide_other_garments) {
                inter_min_e = inter_min_e > 0.0f ? std::min(inter_min_e, avg_e) : avg_e;
                ++inter_count;
                const float pad = SelfCollisionBounds::inter_radius(r, avg_e, inter_cap, strand);
                if (pad >= inter_r0) { inter_r1 = inter_r0; inter_r0 = pad; }
                else if (pad > inter_r1) { inter_r1 = pad; }
            }
        }
        // Inter-garment pairs use distinct participants, each bounded by its own padding.
        const bool any_inter = inter_count >= 2;
        const float inter_d = any_inter ? inter_r0 + inter_r1 : 0.0f;
        float fine_e = intra_min_e;
        if (any_inter) fine_e = fine_e > 0.0f ? std::min(fine_e, inter_min_e) : inter_min_e;
        // The base cell is a resolution choice, not a range limit: the device
        // promotes each padded live AABB until its span is at most 2 cells per axis.
        return {intra_d > 0.0f, any_inter, std::max(intra_d, inter_d),
                fine_e > 0.0f ? 1.0f / (1.5f * fine_e) : 0.0f, any_inter ? inter_cap : 0.0f};
    }

    bool self_collision_needs_point_pass(bool inter_only, bool any_inter) const {
        // Strand pairs are owned by the edge pass. Mixed pairs can need either pass.
        for (int g = 0; g < num_garments; ++g) {
            if (garment_is_strand[g] || garment_max_thick_mult[g] == 0.0f) continue;
            const auto& gc = host_garments[g];
            if ((!inter_only && gc.enable_self_collision) || (any_inter && gc.collide_other_garments)) return true;
        }
        return false;
    }

    void rebuild_pin_tracking(const std::vector<float>& sim_pin, const float* cur_render_pos) {
        pinned_render_reps.clear();
        const int V = num_sim_verts;
        for (int s = 0; s < V; ++s) {
            float pw = (s < static_cast<int>(sim_pin.size())) ? sim_pin[s] : 0.0f;
            float im = (s < static_cast<int>(host_base_inv_mass.size())) ? host_base_inv_mass[s] : 1.0f;
            if (pw > 1e-4f || im <= 0.0f) {
                pinned_render_reps.push_back(host_sim_to_render_rep[s]);
            }
        }
        has_any_pins = !pinned_render_reps.empty();
        if (has_any_pins && cur_render_pos) {
            const size_t K = pinned_render_reps.size();
            host_last_compact_pins.resize(K * 3);
            for (size_t idx = 0; idx < K; ++idx) {
                int r3 = pinned_render_reps[idx] * 3;
                host_last_compact_pins[idx * 3 + 0] = cur_render_pos[r3 + 0];
                host_last_compact_pins[idx * 3 + 1] = cur_render_pos[r3 + 1];
                host_last_compact_pins[idx * 3 + 2] = cur_render_pos[r3 + 2];
            }
            pin_tracking_valid = true;
        } else {
            host_last_compact_pins.clear();
            pin_tracking_valid = false;
        }
    }

    void init_motion_tracking(
        const PreparedClothTopology& topo,
        const float* rest_render_pos,
        const float* coll_verts_init
    ) {
        host_sim_to_render_rep = topo.sim_to_render_rep;
        host_sim_garment_id = topo.sim_garment_id;
        garment_max_thick_mult.assign(num_garments, 0.0f);
        for (int g : host_sim_garment_id) garment_max_thick_mult[g] = 1.0f;
        host_base_inv_mass = topo.inv_mass;
        host_base_tether_dist = topo.tether_dist;
        rebuild_pin_tracking(topo.sim_pin, rest_render_pos);
        if (num_coll_verts > 0 && coll_verts_init) {
            size_t nf = static_cast<size_t>(num_coll_verts) * 3;
            host_last_coll_verts.assign(coll_verts_init, coll_verts_init + nf);
        } else {
            host_last_coll_verts.clear();
        }
        coll_stationary_ready = true;
    }

    void reset_motion_tracking(const float* initial_render_pos, const float* initial_coll_pos) {
        if (has_any_pins && initial_render_pos) {
            const size_t K = pinned_render_reps.size();
            host_last_compact_pins.resize(K * 3);
            for (size_t idx = 0; idx < K; ++idx) {
                int r3 = pinned_render_reps[idx] * 3;
                host_last_compact_pins[idx * 3 + 0] = initial_render_pos[r3 + 0];
                host_last_compact_pins[idx * 3 + 1] = initial_render_pos[r3 + 1];
                host_last_compact_pins[idx * 3 + 2] = initial_render_pos[r3 + 2];
            }
            pin_tracking_valid = true;
        } else {
            pin_tracking_valid = false;
        }
        if (num_coll_verts > 0 && initial_coll_pos) {
            size_t nf = static_cast<size_t>(num_coll_verts) * 3;
            host_last_coll_verts.assign(initial_coll_pos, initial_coll_pos + nf);
        }
        coll_stationary_ready = true;
    }

    void reduce_pin_weights(const float* render_pin_weights, std::vector<float>& out_sim_pin) const {
        out_sim_pin.assign(static_cast<size_t>(num_sim_verts), 0.0f);
        if (!render_pin_weights) return;
        for (int r = 0; r < num_render_verts; ++r) {
            int sid = host_render_to_sim[r];
            float w = std::isfinite(render_pin_weights[r]) ? std::clamp(render_pin_weights[r], 0.0f, 1.0f) : 0.0f;
            if (w > out_sim_pin[sid]) {
                out_sim_pin[sid] = w;
            }
        }
    }

    bool check_and_update_pins_moved(const float* render_pin_target_curr) {
        if (!has_any_pins || !render_pin_target_curr) return false;
        const size_t K = pinned_render_reps.size();
        if (pin_tracking_valid && host_last_compact_pins.size() == K * 3) {
            bool same = true;
            for (size_t idx = 0; idx < K; ++idx) {
                int r3 = pinned_render_reps[idx] * 3;
                size_t o3 = idx * 3;
                if (render_pin_target_curr[r3 + 0] != host_last_compact_pins[o3 + 0] ||
                    render_pin_target_curr[r3 + 1] != host_last_compact_pins[o3 + 1] ||
                    render_pin_target_curr[r3 + 2] != host_last_compact_pins[o3 + 2]) {
                    same = false;
                    break;
                }
            }
            if (same) return false;
        }
        host_last_compact_pins.resize(K * 3);
        for (size_t idx = 0; idx < K; ++idx) {
            int r3 = pinned_render_reps[idx] * 3;
            host_last_compact_pins[idx * 3 + 0] = render_pin_target_curr[r3 + 0];
            host_last_compact_pins[idx * 3 + 1] = render_pin_target_curr[r3 + 1];
            host_last_compact_pins[idx * 3 + 2] = render_pin_target_curr[r3 + 2];
        }
        pin_tracking_valid = true;
        return true;
    }

    bool check_and_update_coll_moved(bool any_body_enabled, const float* collider_verts_curr) {
        if (!any_body_enabled || num_coll_verts <= 0 || num_coll_tris <= 0 || !collider_verts_curr) {
            return false;
        }
        size_t nf = static_cast<size_t>(num_coll_verts) * 3;
        size_t cv3 = nf * sizeof(float);
        if (host_last_coll_verts.size() == nf &&
            std::memcmp(host_last_coll_verts.data(), collider_verts_curr, cv3) == 0) {
            return false;
        }
        host_last_coll_verts.assign(collider_verts_curr, collider_verts_curr + nf);
        coll_stationary_ready = false;
        return true;
    }

    // Frees duplicate CPU topology buffers once they have been uploaded to device VRAM
    void release_uploaded_rest_data() {
        host_stretch_base_lengths = std::move(stretch_set.rest_lengths);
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
        params.constraint_damping = 0.0f;
        params.enable_pressure = 0;
        params.pressure = 0.0f;
        params.volume_scale = 1.0f;
        params.volume_compliance = 1e-4f;
        params.pad_params0 = 0;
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
        garment_max_thick_mult.assign(num_garments, 0.0f);
        for (int i = 0; i < V; ++i) {
            float tm = out_sim_thick[i];
            float& gmax = garment_max_thick_mult[host_sim_garment_id[i]];
            gmax = std::max(gmax, tm);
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
            // Rod endpoints are symmetric; the repeated apex gets half the map weight.
            float base_cm = bend_set.base_comp_mult[k];
            out_bend_hinges[k] = base_cm * 0.25f * (sim_bend[i0] + sim_bend[i1] + sim_bend[i2] + sim_bend[i3]);
        }
    }

    void reduce_extra_vertex_maps(
        const float* shrink_mult,
        const float* mass_mult,
        std::vector<float>& out_stretch_lengths,
        std::vector<float>& out_tether_dist,
        std::vector<float>& out_sim_inv_mass
    ) const {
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

        const std::vector<float>& base_lens = !host_stretch_base_lengths.empty()
            ? host_stretch_base_lengths
            : stretch_set.rest_lengths;
        const int ne = static_cast<int>(base_lens.size());
        if (shrink_mult) {
            std::vector<float> sim_shrink;
            reduce_one(shrink_mult, 0.1f, 5.0f, sim_shrink);
            out_stretch_lengths.resize(ne);
            for (int k = 0; k < ne; ++k) {
                int u = stretch_set.pairs[k * 2 + 0];
                int v = stretch_set.pairs[k * 2 + 1];
                float s_edge = 0.5f * (sim_shrink[u] + sim_shrink[v]);
                out_stretch_lengths[k] = base_lens[k] * s_edge;
            }
            std::vector<float> max_g_shrink(std::max(1, num_garments), 1.0f);
            for (int i = 0; i < V; ++i) {
                int gid = (i < static_cast<int>(host_sim_garment_id.size())) ? host_sim_garment_id[i] : 0;
                max_g_shrink[gid] = std::max(max_g_shrink[gid], sim_shrink[i]);
            }
            out_tether_dist.resize(V);
            for (int i = 0; i < V; ++i) {
                float d0 = (i < static_cast<int>(host_base_tether_dist.size())) ? host_base_tether_dist[i] : 1e30f;
                int gid = (i < static_cast<int>(host_sim_garment_id.size())) ? host_sim_garment_id[i] : 0;
                out_tether_dist[i] = (d0 < 1e20f) ? (d0 * max_g_shrink[gid]) : d0;
            }
        } else {
            out_stretch_lengths = base_lens;
            out_tether_dist = host_base_tether_dist;
        }

        if (mass_mult) {
            std::vector<float> sim_mass;
            reduce_one(mass_mult, 0.02f, 50.0f, sim_mass);
            out_sim_inv_mass.resize(V);
            for (int i = 0; i < V; ++i) {
                float w0 = (i < static_cast<int>(host_base_inv_mass.size())) ? host_base_inv_mass[i] : 1.0f;
                out_sim_inv_mass[i] = (w0 > 0.0f) ? (w0 / sim_mass[i]) : 0.0f;
            }
        } else {
            out_sim_inv_mass = host_base_inv_mass;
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

    virtual bool upload_extra_vertex_maps(
        const SolverCommon& common,
        const std::vector<float>& stretch_rest_lens,
        const std::vector<float>& tether_dists,
        const std::vector<float>& sim_inv_mass
    ) = 0;

    virtual bool upload_collider_tri_props(
        const SolverCommon& common,
        const std::vector<float>& tri_margin_fric
    ) = 0;

    virtual bool upload_force_effectors(const SolverCommon& common) = 0;

    virtual bool upload_garment_effector_masks(const SolverCommon& common) = 0;

    virtual bool upload_pin_weights(
        const SolverCommon& common,
        const std::vector<float>& sim_pin
    ) = 0;

    virtual bool read_vertex_stretch_ratios(
        const SolverCommon& common,
        float* out_render_ratios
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
