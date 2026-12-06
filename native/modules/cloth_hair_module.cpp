// SPDX-License-Identifier: GPL-2.0-or-later

#include "cloth_hair_module.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace xpbd::modules {
namespace {

constexpr uint32_t KERNEL_CLOTH_HAIR_PREDICT = 3u;
constexpr uint32_t KERNEL_CLOTH_HAIR_AERODYNAMICS = 5u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_DISTANCE = 6u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_BEND = 7u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_PINS_LRA = 8u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_COLLISION = 9u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_VOLUME = 10u;
constexpr uint32_t KERNEL_CLOTH_HAIR_VOLUME_DENOM = 11u;
constexpr uint32_t KERNEL_CLOTH_HAIR_VOLUME_APPLY = 12u;
constexpr uint32_t KERNEL_CLOTH_HAIR_VOLUME_CLEAR = 13u;
constexpr uint32_t KERNEL_CLOTH_HAIR_COMMIT = 14u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SCATTER = 15u;
constexpr uint32_t KERNEL_CLOTH_HAIR_RESIDUAL = 16u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_CLEAR = 17u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_COUNT = 18u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_SCAN = 19u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_TOP = 20u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_ADD = 21u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SELF_HASH_SCATTER = 22u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_SELF_COLLISION = 23u;
constexpr uint32_t KERNEL_SHARED_BVH_REFIT_LEVEL = 24u;
constexpr uint32_t KERNEL_CLOTH_HAIR_SOLVE_COLLISION_GROUND = 29u;

struct SelfHashParamsHost {
    uint32_t particle_count = 0;
    uint32_t table_mask = 0;
    float inv_cell_size = 0.0f;
    uint32_t reserved = 0;
};
static_assert(sizeof(SelfHashParamsHost) == 16);

struct SelfCollisionParamsHost {
    uint32_t particle_offset = 0;
    uint32_t particle_count = 0;
    uint32_t table_mask = 0;
    uint32_t phase_mask = XPBD_PHASE_CLOTH | XPBD_PHASE_HAIR;
    float inv_cell_size = 0.0f;
    float thickness = 0.0f;
    float dt = 0.0f;
    float reserved = 0.0f;
};
static_assert(sizeof(SelfCollisionParamsHost) == 32);

template <typename T>
bool grow_array_buffer(
    rhi::RhiDevice& dev,
    rhi::RhiBuffer& buffer,
    uint32_t& capacity,
    uint32_t required,
    uint32_t current_count,
    const char* label,
    std::string& err
) {
    if (required <= capacity) return true;
    const uint32_t new_capacity = core::next_grown_capacity(capacity, required, 256u);
    const uint32_t old_valid_count = std::min(current_count, capacity);
    if (!core::grow_gpu_buffer(
            dev, buffer,
            static_cast<size_t>(old_valid_count) * sizeof(T),
            static_cast<size_t>(new_capacity) * sizeof(T),
            label, err)) {
        return false;
    }
    capacity = new_capacity;
    return true;
}

float map_value(const float* values, uint32_t index, float fallback) {
    return values ? values[index] : fallback;
}

void set_default_topology(PreparedClothHair& out, uint32_t count, const float* positions, const float* inverse_masses) {
    out = PreparedClothHair{};
    out.render_vertex_count = count;
    out.topology.num_sim_verts = static_cast<int>(count);
    out.topology.num_sim_tris = 0;
    out.topology.num_garments = 1;
    out.topology.render_to_sim.resize(count);
    out.topology.sim_to_render_rep.resize(count);
    out.topology.sim_garment_id.assign(count, 0);
    out.topology.sc_1ring_offsets.assign(static_cast<size_t>(count) + 1, 0u);
    out.topology.sim_pos.assign(static_cast<size_t>(count) * 3u, 0.0f);
    out.topology.sim_pin.assign(count, 0.0f);
    out.topology.inv_mass.resize(count, 1.0f);
    out.render_positions.assign(static_cast<size_t>(count) * 3u, 0.0f);
    out.vertex_maps.assign(count, core::Float4{1.0f, 1.0f, 1.0f, 1.0f});
    out.sim_velocities.assign(static_cast<size_t>(count) * 3u, 0.0f);
    for (uint32_t i = 0; i < count; ++i) {
        out.topology.render_to_sim[i] = static_cast<int>(i);
        out.topology.sim_to_render_rep[i] = static_cast<int>(i);
        if (positions) {
            out.topology.sim_pos[i * 3u + 0u] = positions[i * 3u + 0u];
            out.topology.sim_pos[i * 3u + 1u] = positions[i * 3u + 1u];
            out.topology.sim_pos[i * 3u + 2u] = positions[i * 3u + 2u];
            out.render_positions[i * 3u + 0u] = positions[i * 3u + 0u];
            out.render_positions[i * 3u + 1u] = positions[i * 3u + 1u];
            out.render_positions[i * 3u + 2u] = positions[i * 3u + 2u];
        }
        if (inverse_masses) out.topology.inv_mass[i] = inverse_masses[i];
    }
}

void fill_sim_velocities(PreparedClothHair& out, const float* render_velocities) {
    if (!render_velocities) return;
    for (size_t i = 0; i < static_cast<size_t>(out.topology.num_sim_verts); ++i) {
        const int render = i < out.topology.sim_to_render_rep.size() ? out.topology.sim_to_render_rep[i] : static_cast<int>(i);
        if (render < 0) continue;
        out.sim_velocities[i * 3u + 0u] = render_velocities[render * 3u + 0u];
        out.sim_velocities[i * 3u + 1u] = render_velocities[render * 3u + 1u];
        out.sim_velocities[i * 3u + 2u] = render_velocities[render * 3u + 2u];
    }
}

void apply_weight_maps(
    PreparedClothHair& out,
    const XpbdClothDesc* cloth,
    const XpbdHairDesc* hair
) {
    const uint32_t sim_count = static_cast<uint32_t>(out.topology.num_sim_verts);
    const float* stretch = cloth ? cloth->stretch_weights : nullptr;
    const float* bend = cloth ? cloth->bend_weights : nullptr;
    const float* friction = cloth ? cloth->friction_weights : nullptr;
    const float* thickness = cloth ? cloth->thickness_weights : nullptr;
    const float* mass = cloth ? cloth->mass_weights : nullptr;
    const float* shrink = cloth ? cloth->shrink_weights : nullptr;
    const float* hair_radii = hair ? hair->radii : nullptr;
    for (uint32_t i = 0; i < sim_count; ++i) {
        const uint32_t render = (i < out.topology.sim_to_render_rep.size() && out.topology.sim_to_render_rep[i] >= 0)
            ? static_cast<uint32_t>(out.topology.sim_to_render_rep[i]) : i;
        const float s = std::clamp(map_value(stretch, render, 1.0f), 0.1f, 10.0f);
        const float b = std::clamp(map_value(bend, render, 1.0f), 0.1f, 10.0f);
        const float f = std::clamp(map_value(friction, render, hair ? map_value(hair_radii, render, 1.0f) : 1.0f), 0.0f, 10.0f);
        const float t = std::clamp(map_value(thickness, render, hair ? map_value(hair_radii, render, 1.0f) : 1.0f), 0.1f, 10.0f);
        out.vertex_maps[i] = core::Float4{s, b, f, t};
        if (mass) {
            const float mass_scale = std::clamp(mass[render], 0.02f, 50.0f);
            if (out.topology.inv_mass[i] > 0.0f) out.topology.inv_mass[i] /= mass_scale;
        }
        if (shrink) {
            const float shrink_scale = std::clamp(shrink[render], 0.1f, 5.0f);
            (void)shrink_scale;
        }
    }
}

} // namespace

ClothHairModule::~ClothHairModule() {
    if (tear_upload_.valid()) device_->destroy_buffer(tear_upload_);
    if (previous_hair_pins_.valid()) device_->destroy_buffer(previous_hair_pins_);
    if (substep_hair_pins_.valid()) device_->destroy_buffer(substep_hair_pins_);
}

bool ClothHairModule::on_register(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.device || !ctx.batch || !ctx.particles || !ctx.constraints) {
        err = "cloth_hair module requires device, command batch, particle pool and constraint bank";
        return false;
    }
    device_ = ctx.device;
    batch_ = ctx.batch;
    particles_ = ctx.particles;
    rods_ = ctx.cosserat_rods;
    constraints_ = ctx.constraints;
    force_field_pool_ = ctx.force_field_pool;
    shared_bvh_ = ctx.shared_bvh;
    return true;
}

bool ClothHairModule::ensure_self_hash_buffers(uint32_t particle_count, std::string& err) {
    if (!device_ || particle_count == 0) return true;
    const uint32_t required_particles = std::max(particle_count, particles_ ? particles_->capacity : particle_count);
    // The single top scan covers 2048 block sums of 512 buckets. A bucket
    // can hold any number of particles; only the table, not the scatter, is bounded.
    constexpr uint32_t max_buckets = 2048u * 512u;
    const uint32_t target_buckets = std::min(required_particles, max_buckets / 2u) * 2u;
    uint32_t required_table = 1024u;
    while (required_table < target_buckets) required_table <<= 1u;
    const uint32_t required_blocks = (required_table + 511u) / 512u;
    const bool particles_ok = required_particles <= self_hash_particle_capacity_;
    const bool table_ok = required_table == self_hash_table_size_;
    const bool blocks_ok = required_blocks <= self_hash_block_capacity_;
    if (particles_ok && table_ok && blocks_ok && self_hash_keys_.valid() && self_hash_block_sums_.valid()) return true;

    if (!core::grow_gpu_buffer(
            *device_, self_hash_keys_, self_hash_particle_capacity_ * sizeof(uint32_t),
            static_cast<size_t>(required_particles) * sizeof(uint32_t), "ClothHair.self_hash_keys", err) ||
        !core::grow_gpu_buffer(
            *device_, self_hash_indices_, self_hash_particle_capacity_ * sizeof(uint32_t),
            static_cast<size_t>(required_particles) * sizeof(uint32_t), "ClothHair.self_hash_indices", err) ||
        !core::grow_gpu_buffer(
            *device_, self_hash_counts_, self_hash_table_size_ * sizeof(uint32_t),
            static_cast<size_t>(required_table) * sizeof(uint32_t), "ClothHair.self_hash_counts", err) ||
        !core::grow_gpu_buffer(
            *device_, self_hash_offsets_, static_cast<size_t>(self_hash_table_size_ + 1u) * sizeof(uint32_t),
            static_cast<size_t>(required_table + 1u) * sizeof(uint32_t), "ClothHair.self_hash_offsets", err) ||
        !core::grow_gpu_buffer(
            *device_, self_hash_heads_, self_hash_table_size_ * sizeof(uint32_t),
            static_cast<size_t>(required_table) * sizeof(uint32_t), "ClothHair.self_hash_heads", err) ||
        !core::grow_gpu_buffer(
            *device_, self_hash_block_sums_, self_hash_block_capacity_ * sizeof(uint32_t),
            static_cast<size_t>(required_blocks) * sizeof(uint32_t), "ClothHair.self_hash_block_sums", err)) {
        return false;
    }
    self_hash_particle_capacity_ = required_particles;
    self_hash_table_size_ = required_table;
    self_hash_block_capacity_ = required_blocks;
    return true;
}

bool ClothHairModule::upload_self_1ring(std::string& err) {
    // ParticlePool is append-only and may have grown through a different module.
    host_1ring_offsets_.resize(static_cast<size_t>(particles_->count) + 1, host_1ring_offsets_.back());
    auto upload = [&](rhi::RhiBuffer& buf, const std::vector<uint32_t>& words, size_t& synced, const char* label) {
        // Empty ID tables still need a real storage-buffer descriptor.
        const size_t bytes = std::max<size_t>(1, words.size()) * sizeof(uint32_t);
        if (bytes > buf.byte_size) {
            if (!core::grow_gpu_buffer(*device_, buf, 0, std::max(bytes, buf.byte_size * 2), label, err)) return false;
            synced = 0;
        }
        if (synced != words.size() && !device_->upload_buffer(buf, synced * sizeof(uint32_t), words.data() + synced,
                (words.size() - synced) * sizeof(uint32_t), err)) return false;
        synced = words.size();
        return true;
    };
    return upload(self_1ring_offsets_, host_1ring_offsets_, synced_1ring_offsets_, "ClothHair.self_1ring_offsets") &&
           upload(self_1ring_ids_, host_1ring_ids_, synced_1ring_ids_, "ClothHair.self_1ring_ids");
}

bool ClothHairModule::build_self_hash(const XpbdModuleContext& ctx, std::string& err) {
    bool needed = false;
    float max_thickness = 0.001f;
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end() || (it->second.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION) == 0u) continue;
        needed = true;
        max_thickness = std::max(max_thickness, std::max(0.001f, it->second.thickness));
    }
    if (!needed || particles_->count == 0) return true;
    if (!upload_self_1ring(err) || !ensure_self_hash_buffers(particles_->count, err)) return false;
    self_hash_inv_cell_size_ = 1.0f / std::max(0.002f, max_thickness * 2.0f);
    SelfHashParamsHost p{};
    p.particle_count = particles_->count;
    p.table_mask = self_hash_table_size_ - 1u;
    p.inv_cell_size = self_hash_inv_cell_size_;

    const rhi::RhiPipeline* clear = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_CLEAR);
    const rhi::RhiBuffer clear_buffers[4] = {self_hash_counts_, self_hash_offsets_, self_hash_heads_, self_hash_keys_};
    if (!clear || !batch_->dispatch(*clear, std::max(p.particle_count, self_hash_table_size_), clear_buffers, 4u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const rhi::RhiPipeline* count = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_COUNT);
    const rhi::RhiBuffer count_buffers[4] = {particles_->pred_pos, particles_->meta, self_hash_keys_, self_hash_counts_};
    if (!count || !batch_->dispatch(*count, particles_->count, count_buffers, 4u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const uint32_t block_count = (self_hash_table_size_ + 511u) / 512u;
    const rhi::RhiPipeline* scan_blocks = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_SCAN);
    const rhi::RhiBuffer scan_block_buffers[3] = {self_hash_counts_, self_hash_offsets_, self_hash_block_sums_};
    if (!scan_blocks || !batch_->dispatch(*scan_blocks, block_count * 256u, scan_block_buffers, 3u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const rhi::RhiPipeline* scan_top = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_TOP);
    const rhi::RhiBuffer scan_top_buffers[3] = {self_hash_block_sums_, rhi::RhiBuffer{}, rhi::RhiBuffer{}};
    if (!scan_top || !batch_->dispatch(*scan_top, 256u, scan_top_buffers, 3u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const rhi::RhiPipeline* scan_add = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_ADD);
    const rhi::RhiBuffer scan_add_buffers[3] = {self_hash_block_sums_, self_hash_offsets_, self_hash_heads_};
    if (!scan_add || !batch_->dispatch(*scan_add, block_count * 256u, scan_add_buffers, 3u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const rhi::RhiPipeline* scatter = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_SCATTER);
    const rhi::RhiBuffer scatter_buffers[4] = {self_hash_keys_, self_hash_heads_, self_hash_indices_, particles_->meta};
    if (!scatter || !batch_->dispatch(*scatter, particles_->count, scatter_buffers, 4u, &p, sizeof(p), err)) return false;
    batch_->barrier();
    return true;
}

bool ClothHairModule::prepare_cloth(const XpbdClothDesc& desc, PreparedClothHair& out, std::string& err) const {
    const uint32_t render_count = desc.render_vertex_count > 0 ? desc.render_vertex_count : desc.vertex_count;
    if (render_count == 0 || !desc.positions_xyz) {
        err = "Cloth requires a non-empty positions_xyz stream";
        return false;
    }
    if (desc.triangle_count == 0 || !desc.triangle_indices) {
        set_default_topology(out, render_count, desc.positions_xyz, desc.inverse_masses);
        out.has_topology = false;
        fill_sim_velocities(out, desc.velocities_xyz);
        if (desc.pin_weights) out.topology.sim_pin.assign(desc.pin_weights, desc.pin_weights + render_count);
        apply_weight_maps(out, &desc, nullptr);
        return true;
    }

    float weld_tolerance = std::max(0.0f, desc.weld_tolerance);
    if (!prepare_cloth_topology(
            static_cast<int>(render_count), desc.positions_xyz,
            static_cast<int>(desc.triangle_count), reinterpret_cast<const int*>(desc.triangle_indices),
            static_cast<int>(desc.sewing_edge_count), reinterpret_cast<const int*>(desc.sewing_edge_indices),
            desc.pin_weights, 1, nullptr, nullptr, &weld_tolerance, out.topology, err)) {
        return false;
    }
    out.render_vertex_count = render_count;
    out.render_positions.assign(desc.positions_xyz, desc.positions_xyz + static_cast<size_t>(render_count) * 3u);
    out.sim_velocities.assign(static_cast<size_t>(out.topology.num_sim_verts) * 3u, 0.0f);
    out.vertex_maps.assign(static_cast<size_t>(out.topology.num_sim_verts), core::Float4{1.0f, 1.0f, 1.0f, 1.0f});
    out.sim_triangles.reserve(out.topology.sim_tris.size());
    for (int index : out.topology.sim_tris) out.sim_triangles.push_back(static_cast<uint32_t>(index));
    out.has_topology = true;
    fill_sim_velocities(out, desc.velocities_xyz);
    apply_weight_maps(out, &desc, nullptr);
    return true;
}

bool ClothHairModule::prepare_hair(const XpbdHairDesc& desc, PreparedClothHair& out, std::string& err) const {
    if (desc.point_count == 0 || !desc.positions_xyz) {
        err = "Hair requires a non-empty positions_xyz stream";
        return false;
    }
    const bool rest_chords = (desc.flags & XPBD_HAIR_FLAG_REST_CHORDS) != 0u;
    if (rest_chords && (!desc.strand_offsets || !desc.strand_count || desc.segment_count)) {
        err = "Hair rest chords require ordered strand offsets";
        return false;
    }
    if (bool(desc.cohesion_count) != bool(desc.cohesion) ||
        (desc.cohesion_count && (!desc.strand_offsets || !desc.strand_count ||
         desc.segment_count || desc.cohesion_count > uint64_t(desc.point_count) * 8u))) {
        err = "Hair cohesion requires bounded link data and ordered strand topology";
        return false;
    }
    std::vector<uint32_t> raw_segments;
    std::vector<int> render_garment_ids(desc.point_count, 0);
    if (desc.strand_count > 0 && desc.strand_offsets) {
        if (desc.strand_offsets[0] != 0 || desc.strand_offsets[desc.strand_count] != desc.point_count) {
            err = "Strand offsets must cover the point stream";
            return false;
        }
        for (uint32_t s = 0; s < desc.strand_count; ++s) {
            const uint32_t begin = desc.strand_offsets[s], end = desc.strand_offsets[s + 1];
            if (begin > end || end > desc.point_count) {
                err = "Invalid strand point range";
                return false;
            }
            std::fill(render_garment_ids.begin() + begin, render_garment_ids.begin() + end, static_cast<int>(s));
        }
    }
    if (desc.segment_count > 0 && desc.segment_indices) {
        raw_segments.reserve(static_cast<size_t>(desc.segment_count) * 3u);
        for (uint32_t s = 0; s < desc.segment_count; ++s) {
            const uint32_t i0 = desc.segment_indices[s * 2u + 0u];
            const uint32_t i1 = desc.segment_indices[s * 2u + 1u];
            raw_segments.push_back(i0);
            raw_segments.push_back(i1);
            raw_segments.push_back(i1);
        }
    } else if (desc.strand_count > 0 && desc.strand_offsets) {
        for (uint32_t s = 0; s < desc.strand_count; ++s) {
            const uint32_t begin = desc.strand_offsets[s];
            const uint32_t end = desc.strand_offsets[s + 1u];
            for (uint32_t i = begin; i + 1u < end; ++i) {
                raw_segments.push_back(i);
                raw_segments.push_back(i + 1u);
                raw_segments.push_back(i + 1u);
            }
        }
    }
    if (raw_segments.empty()) {
        if (desc.cohesion_count) {
            err = "Hair cohesion requires strand segments";
            return false;
        }
        set_default_topology(out, desc.point_count, desc.positions_xyz, desc.inverse_masses);
        out.has_topology = false;
        fill_sim_velocities(out, desc.velocities_xyz);
        if (desc.pin_weights) out.topology.sim_pin.assign(desc.pin_weights, desc.pin_weights + desc.point_count);
        apply_weight_maps(out, nullptr, &desc);
        return true;
    }
    if (!prepare_cloth_topology(
            static_cast<int>(desc.point_count), desc.positions_xyz,
            static_cast<int>(raw_segments.size() / 3u), reinterpret_cast<const int*>(raw_segments.data()),
            0, nullptr, desc.pin_weights,
            std::max(1u, desc.strand_count), render_garment_ids.data(), nullptr, nullptr, out.topology, err)) {
        return false;
    }
    out.render_vertex_count = desc.point_count;
    out.render_positions.assign(desc.positions_xyz, desc.positions_xyz + static_cast<size_t>(desc.point_count) * 3u);
    out.sim_velocities.assign(static_cast<size_t>(out.topology.num_sim_verts) * 3u, 0.0f);
    out.vertex_maps.assign(static_cast<size_t>(out.topology.num_sim_verts), core::Float4{1.0f, 1.0f, 1.0f, 1.0f});
    out.sim_triangles.reserve(out.topology.sim_tris.size());
    for (int index : out.topology.sim_tris) out.sim_triangles.push_back(static_cast<uint32_t>(index));
    out.has_topology = true;
    fill_sim_velocities(out, desc.velocities_xyz);
    apply_weight_maps(out, nullptr, &desc);
    if (rest_chords) {
        std::vector<std::pair<int, int>> pairs;
        std::vector<float> lengths, compliance;
        const auto& mapping = out.topology.render_to_sim;
        const auto* rest = out.topology.sim_pos.data();
        for (uint32_t s = 0; s < desc.strand_count; ++s) {
            const uint32_t first = desc.strand_offsets[s];
            const uint32_t end = desc.strand_offsets[s + 1];
            for (uint32_t hop : {2u, 3u}) {
                for (uint32_t i = first; end - i > hop; ++i) {
                    const int a = mapping[i], b = mapping[i + hop];
                    if (a < int(out.topology.sim_pin.size()) && b < int(out.topology.sim_pin.size()) &&
                        (out.topology.sim_pin[a] > 0.25f || out.topology.sim_pin[b] > 0.25f)) {
                        continue; // Never lock the free tail's collar pivot hinge to pinned root/collar knots!
                    }
                    const float* p = rest + 3ull * a;
                    const float* q = rest + 3ull * b;
                    const float chord = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                    if (chord <= 1e-8f) continue; // A coincident pair has no distance gradient.
                    float arc = 0.0f;
                    for (uint32_t k = 0; k < hop; ++k) {
                        const float* u0 = rest + 3ull * mapping[i + k];
                        const float* u1 = rest + 3ull * mapping[i + k + 1u];
                        arc += std::hypot(u1[0] - u0[0], u1[1] - u0[1], u1[2] - u0[2]);
                    }
                    // Curvature-adaptive compliance: straight shafts stay completely free to drape under gravity,
                    // while tight sculpted curls/J-hooks/spirals (bend_frac > 0) hold their local curl shape.
                    const float bend_frac = std::clamp((1.0f - chord / std::max(arc, 1e-8f) - 0.015f) / 0.065f, 0.0f, 1.0f);
                    if (bend_frac <= 0.02f) continue;
                    const float c_soft = (hop == 2u) ? 2.0e-2f : 4.0e-2f;
                    const float c_curled = (hop == 2u) ? 7.5e-4f : 2.0e-3f;
                    const float comp = c_soft * std::pow(c_curled / c_soft, bend_frac);
                    pairs.emplace_back(a, b);
                    lengths.push_back(chord);
                    compliance.push_back(comp);
                }
            }
        }
        build_colored_edges(out.topology.num_sim_verts, pairs, lengths, out.hair_rest_chords, &compliance);
    }
    if (desc.cohesion_count) {
        std::vector<std::pair<int, int>> links;
        std::vector<float> limits, compliance;
        std::unordered_set<uint64_t> unique;
        links.reserve(desc.cohesion_count);
        limits.reserve(desc.cohesion_count);
        compliance.reserve(desc.cohesion_count);
        unique.reserve(desc.cohesion_count);
        for (uint32_t i = 0; i < desc.cohesion_count; ++i) {
            const auto& row = desc.cohesion[i];
            const auto [a, b] = std::minmax(row.first, row.second);
            if (b >= desc.point_count || render_garment_ids[a] == render_garment_ids[b] ||
                !std::isfinite(row.compliance) || row.compliance <= 0.0f ||
                !std::isfinite(row.slack) || row.slack < 0.0f ||
                !unique.insert((uint64_t(a) << 32) | b).second) {
                err = "Invalid, duplicate, or intra-strand hair cohesion link";
                return false;
            }
            const int u = out.topology.render_to_sim[a], v = out.topology.render_to_sim[b];
            const float* p = out.topology.sim_pos.data() + 3ull * u;
            const float* q = out.topology.sim_pos.data() + 3ull * v;
            const float limit = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) + row.slack;
            if (!std::isfinite(limit) || limit <= 0.0f) {
                err = "Hair cohesion requires a positive finite separation limit";
                return false;
            }
            links.emplace_back(u, v);
            limits.push_back(limit);
            compliance.push_back(row.compliance);
        }
        // Shares the distance pass, including graph coloring and a barrier per color.
        // Cohesion must never enter axial stretch, bending, or collision exclusions.
        build_colored_edges(out.topology.num_sim_verts, links, limits, out.topology.sew_set, &compliance);
    }
    if (!desc.pin_weights && desc.root_stiffness > 0.0f && !out.topology.sim_pin.empty()) {
        out.topology.sim_pin[0] = std::clamp(desc.root_stiffness, 0.0f, 1.0f);
    }
    return true;
}

bool ClothHairModule::ensure_hair_pin_buffers(std::string& err) {
    const uint32_t capacity = particles_->capacity;
    return grow_array_buffer<core::Float4>(*device_, previous_hair_pins_, previous_hair_pin_capacity_, capacity,
                                          previous_hair_pin_capacity_, "ClothHair.previous_hair_pins", err) &&
           grow_array_buffer<core::Float4>(*device_, substep_hair_pins_, substep_hair_pin_capacity_, capacity,
                                          0u, "ClothHair.substep_hair_pins", err);
}

bool ClothHairModule::ensure_module_buffers(std::string& err, uint32_t render_slots) {
    if (!device_) return false;
    const auto render_count = static_cast<uint32_t>(host_render_to_sim_.size());
    const uint32_t map_required = std::max(static_cast<uint32_t>(host_vertex_maps_.size()), particles_ ? particles_->capacity : 0u);
    const uint32_t particle_capacity = particles_ ? particles_->capacity : 0u;
    if (!grow_array_buffer<core::Uint4>(*device_, triangle_indices_, triangle_capacity_, static_cast<uint32_t>(host_triangles_.size()), triangle_capacity_, "ClothHair.triangle_indices", err) ||
        !grow_array_buffer<core::Float4>(*device_, vertex_maps_, map_capacity_, map_required, map_capacity_, "ClothHair.vertex_maps", err) ||
        !grow_array_buffer<uint32_t>(*device_, render_to_sim_, render_capacity_, std::max(render_count, render_slots), render_count, "ClothHair.render_to_sim", err) ||
        !grow_array_buffer<uint32_t>(*device_, residual_sim_, residual_sim_capacity_, particle_capacity, particle_capacity, "ClothHair.residual_sim", err) ||
        !grow_array_buffer<uint32_t>(*device_, volume_gradient_, volume_gradient_capacity_, particle_capacity * 3u, particle_capacity * 3u, "ClothHair.volume_gradient", err)) {
        return false;
    }
    // The companion buffers may have different byte sizes after an allocation failure.
    const auto ensure_render_buffer = [&](rhi::RhiBuffer& buffer, size_t stride, const char* label) {
        const size_t required = size_t(std::max(1u, render_capacity_)) * stride;
        const size_t preserved = std::min(buffer.byte_size, size_t(render_count) * stride);
        return buffer.byte_size >= required || core::grow_gpu_buffer(*device_, buffer, preserved, required, label, err);
    };
    if (!ensure_render_buffer(render_positions_, sizeof(core::Float4), "ClothHair.render_positions") ||
        !ensure_render_buffer(residual_error_, sizeof(float), "ClothHair.residual_error")) return false;
    if (previous_hair_pins_.valid() && !ensure_hair_pin_buffers(err)) return false;
    if (!volume_accum_.valid() &&
        !core::grow_gpu_buffer(*device_, volume_accum_, 0, 2u * sizeof(uint32_t), "ClothHair.volume_accum", err)) return false;
    if (!volume_lambda_snapshot_.valid() &&
        !core::grow_gpu_buffer(*device_, volume_lambda_snapshot_, 0, sizeof(float), "ClothHair.volume_lambda_snapshot", err)) return false;
    return true;
}

bool ClothHairModule::append_constraints(
    const std::vector<core::Uint4>& indices,
    const std::vector<core::Float4>& rest,
    const std::vector<core::Float4>& props,
    const std::vector<uint32_t>& flags,
    ConstraintRange& out,
    std::string& err
) {
    out = ConstraintRange{};
    if (indices.empty()) return true;
    if (indices.size() != rest.size() || indices.size() != props.size() || indices.size() != flags.size()) {
        err = "ClothHair constraint vectors have mismatched sizes";
        return false;
    }
    const uint32_t offset = constraints_->count;
    if (!constraints_->ensure_capacity(*device_, offset + static_cast<uint32_t>(indices.size()), err)) return false;
    const size_t index_bytes = indices.size() * sizeof(core::Uint4);
    const size_t f4_bytes = indices.size() * sizeof(core::Float4);
    const size_t flag_bytes = indices.size() * sizeof(uint32_t);
    if (!device_->upload_buffer(constraints_->indices, static_cast<size_t>(offset) * sizeof(core::Uint4), indices.data(), index_bytes, err) ||
        !device_->upload_buffer(constraints_->rest_state, static_cast<size_t>(offset) * sizeof(core::Float4), rest.data(), f4_bytes, err) ||
        !device_->upload_buffer(constraints_->compliance_damping_limit, static_cast<size_t>(offset) * sizeof(core::Float4), props.data(), f4_bytes, err) ||
        !device_->upload_buffer(constraints_->flags, static_cast<size_t>(offset) * sizeof(uint32_t), flags.data(), flag_bytes, err) ||
        !device_->zero_buffer(constraints_->lambdas, static_cast<size_t>(offset) * sizeof(float), flag_bytes, err)) {
        return false;
    }
    constraints_->count += static_cast<uint32_t>(indices.size());
    out.offset = offset;
    out.count = out.capacity = static_cast<uint32_t>(indices.size());
    out.color_offsets = {0u, out.count};
    return true;
}

bool ClothHairModule::add_entity(
    XpbdEntityId id,
    XpbdEntityKind kind,
    uint32_t particle_offset,
    const PreparedClothHair& prepared,
    const XpbdClothDesc* cloth_desc,
    const XpbdHairDesc* hair_desc,
    std::string& err
) {
    if (!device_ || !particles_ || !constraints_ || id == 0) {
        err = "cloth_hair add_entity called before module registration";
        return false;
    }
    ClothHairEntityState state{};
    const auto& topo = prepared.topology;
    if (topo.sc_1ring_ids.size() > std::numeric_limits<uint32_t>::max() - host_1ring_ids_.size()) {
        err = "World self-collision adjacency exceeds 32-bit CSR offsets";
        return false;
    }
    state.id = id;
    state.kind = kind;
    state.particle_offset = particle_offset;
    state.particle_count = static_cast<uint32_t>(prepared.topology.num_sim_verts);
    state.particle_capacity = state.particle_count;
    state.render_offset = static_cast<uint32_t>(host_render_to_sim_.size());
    state.render_count = prepared.render_vertex_count;
    state.render_slot_capacity = state.render_count;
    state.triangle_offset = static_cast<uint32_t>(host_triangles_.size());
    state.triangle_count = static_cast<uint32_t>(prepared.sim_triangles.size() / 3u);
    state.phase_mask = kind == XPBD_ENTITY_HAIR ? XPBD_PHASE_HAIR : XPBD_PHASE_CLOTH;
    if (cloth_desc) {
        state.flags = cloth_desc->flags;
        state.compliance = cloth_desc->stretch_compliance;
        state.bend_compliance = cloth_desc->bend_compliance;
        state.sew_compliance = cloth_desc->sew_compliance;
        state.pin_compliance = cloth_desc->pin_compliance;
        state.constraint_damping = cloth_desc->constraint_damping;
        state.velocity_damping = cloth_desc->constraint_damping;
        state.thickness = cloth_desc->thickness > 0.0f ? cloth_desc->thickness : 0.0035f;
        state.friction = cloth_desc->friction;
        state.tether_max_scale = cloth_desc->tether_max_scale > 0.0f ? cloth_desc->tether_max_scale : 1.0f;
        state.tether_stiffness = cloth_desc->tether_stiffness;
        state.volume_compliance = cloth_desc->volume_compliance;
        state.volume_scale = cloth_desc->volume_scale > 0.0f ? cloth_desc->volume_scale : 1.0f;
        state.pressure = cloth_desc->pressure;
        state.air_drag = cloth_desc->air_drag;
        state.air_lift = cloth_desc->air_lift;
    } else if (hair_desc) {
        state.flags = hair_desc->flags;
        state.compliance = 1e-6f;
        const float sr = std::clamp(hair_desc->shape_retention, 0.0f, 1.0f);
        state.bend_compliance = (sr > 0.0f) ? (0.045f * (1.0f - sr) * (1.0f - sr) + 1e-4f) : 5e-4f;
        state.pin_compliance = (sr > 0.0f) ? (2e-3f * (1.0f - sr) * (1.0f - sr) + 1e-5f) : 1e-5f;
        state.constraint_damping = std::max(0.0f, hair_desc->constraint_damping);
        state.velocity_damping = hair_desc->linear_damping;
        state.friction = hair_desc->friction;
        state.thickness = hair_desc->thickness > 0.0f ? hair_desc->thickness : 0.001f;
        if (hair_desc->self_collision_radius > 0.0f) state.thickness = hair_desc->self_collision_radius;
        state.tether_max_scale = hair_desc->tether_max_scale > 0.0f ? hair_desc->tether_max_scale : 1.0f;
        state.tether_stiffness = (state.flags & XPBD_HAIR_FLAG_ENABLE_TETHER) != 0u ? hair_desc->tether_stiffness : 0.0f;
        state.air_drag = hair_desc->air_drag;
        state.air_lift = hair_desc->air_lift;
    }
    if (state.compliance <= 0.0f) state.compliance = 1e-8f;

    std::vector<core::Uint4> stretch_indices, sewing_indices, bend_indices, lra_indices, volume_indices;
    std::vector<core::Float4> stretch_rest, sewing_rest, bend_rest, lra_rest, volume_rest;
    std::vector<core::Float4> stretch_props, sewing_props, bend_props, lra_props, volume_props;
    std::vector<uint32_t> stretch_flags, sewing_flags, bend_flags, lra_flags, volume_flags;
    const auto map_for = [&](int local) -> core::Float4 {
        return local >= 0 && static_cast<size_t>(local) < prepared.vertex_maps.size() ? prepared.vertex_maps[local] : core::Float4{1, 1, 1, 1};
    };
    // Older descriptors baked the entity damping into distance rows as well as
    // the dispatch. Extended hair descriptors apply the value exactly once.
    const float row_damping = cloth_desc || hair_desc->struct_size == offsetof(XpbdHairDesc, linear_damping)
        ? state.constraint_damping : 0.0f;
    for (size_t k = 0; k < prepared.topology.stretch_set.pairs.size() / 2u; ++k) {
        const int u = prepared.topology.stretch_set.pairs[k * 2u + 0u];
        const int v = prepared.topology.stretch_set.pairs[k * 2u + 1u];
        const float compliance = state.compliance * 0.5f * (map_for(u).x + map_for(v).x);
        stretch_indices.push_back(core::Uint4{particle_offset + static_cast<uint32_t>(u), particle_offset + static_cast<uint32_t>(v), 0u, 0u});
        const float original = prepared.topology.stretch_set.rest_lengths[k];
        stretch_rest.push_back(core::Float4{original, 0, original, 0});
        stretch_props.push_back(core::Float4{compliance, row_damping, 0, 0});
        stretch_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    const auto& chords = prepared.hair_rest_chords;
    const auto axial_count = static_cast<uint32_t>(stretch_indices.size());
    // A second set of colors shares the distance kernel, with its own
    // compliance. It never enters the structural or contact topology.
    for (size_t k = 0; k < chords.rest_lengths.size(); ++k) {
        const auto u = static_cast<uint32_t>(chords.pairs[k * 2u]);
        const auto v = static_cast<uint32_t>(chords.pairs[k * 2u + 1u]);
        const float rest = chords.rest_lengths[k];
        stretch_indices.push_back({particle_offset + u, particle_offset + v, 0u, 0u});
        stretch_rest.push_back({rest, 0, rest, 0});
        stretch_props.push_back({chords.compliance[k], 0, 0, 0});
        stretch_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    for (size_t k = 0; k < prepared.topology.sew_set.pairs.size() / 2u; ++k) {
        const int u = prepared.topology.sew_set.pairs[k * 2u + 0u];
        const int v = prepared.topology.sew_set.pairs[k * 2u + 1u];
        sewing_indices.push_back(core::Uint4{particle_offset + static_cast<uint32_t>(u), particle_offset + static_cast<uint32_t>(v), 0u, 0u});
        sewing_rest.push_back(core::Float4{prepared.topology.sew_set.rest_lengths[k], 0, 0, 0});
        const bool cohesion = hair_desc != nullptr;
        const float compliance = cohesion ? prepared.topology.sew_set.compliance[k] : state.sew_compliance;
        sewing_props.push_back(core::Float4{compliance, row_damping, 0, 0});
        sewing_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE |
            (cohesion ? core::XPBD_CONSTRAINT_HAIR_COHESION : 0u));
    }
    // An authored rest groom gets its bending energy from the moving guide
    // Legacy authored rest uses the soft pin field. Macro spines can add
    // intrinsic curvature with their independently colored rest chords.
    const bool authored_rest = hair_desc && (state.flags & XPBD_HAIR_FLAG_AUTHORED_REST) != 0u;
    const size_t bend_count = authored_rest ? 0 : prepared.topology.bend_set.quads.size() / 4u;
    for (size_t k = 0; k < bend_count; ++k) {
        const int* q = prepared.topology.bend_set.quads.data() + k * 4u;
        const float* rest = prepared.topology.bend_set.rest_info.data() + k * 2u;
        bend_indices.push_back(core::Uint4{
            particle_offset + static_cast<uint32_t>(q[0]), particle_offset + static_cast<uint32_t>(q[1]),
            particle_offset + static_cast<uint32_t>(q[2]), particle_offset + static_cast<uint32_t>(q[3])});
        bend_rest.push_back(core::Float4{rest[0], rest[1], rest[0], 0});
        const float mult = k < prepared.topology.bend_set.base_comp_mult.size() ? prepared.topology.bend_set.base_comp_mult[k] : 1.0f;
        bend_props.push_back(core::Float4{state.bend_compliance * mult, 0, 0, 0});
        bend_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    std::vector<uint32_t> lra_colors;
    if (state.tether_stiffness > 0.0f) {
        const auto& anchors = prepared.topology.tether_anchor;
        const auto& distances = prepared.topology.tether_dist;
        std::vector<int> eligible;
        for (int i = 0; i < static_cast<int>(anchors.size()); ++i) {
            if (anchors[i] >= 0 && anchors[i] != i && distances[i] < 1e20f) eligible.push_back(i);
        }
        const auto groups = constraint_color_buckets(state.particle_count, eligible, [&](int i) {
            return std::array{i, anchors[i]};
        });
        lra_colors.push_back(0u);
        for (const auto& group : groups) {
            for (const int i : group) {
                lra_indices.push_back({particle_offset + uint32_t(i), particle_offset + uint32_t(anchors[i]), 0u, 0u});
                lra_rest.push_back({distances[i] * state.tether_max_scale, 0, 0, 0});
                lra_props.push_back({std::max(1e-8f, 1.0f - state.tether_stiffness), 0, 0, 0});
                lra_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE | core::XPBD_CONSTRAINT_TENSION_ONLY);
            }
            lra_colors.push_back(static_cast<uint32_t>(lra_indices.size()));
        }
    }
    if (prepared.topology.garment_rest_vol.size() > 0 && std::abs(prepared.topology.garment_rest_vol[0]) > 1e-7f && state.volume_compliance >= 0.0f) {
        volume_indices.push_back(core::Uint4{particle_offset, particle_offset, particle_offset, particle_offset});
        volume_rest.push_back(core::Float4{prepared.topology.garment_rest_vol[0], 0, 0, 0});
        volume_props.push_back(core::Float4{state.volume_compliance, 0, 0, 0});
        volume_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    if (!append_constraints(stretch_indices, stretch_rest, stretch_props, stretch_flags, state.stretch, err) ||
        !append_constraints(sewing_indices, sewing_rest, sewing_props, sewing_flags, state.sewing, err) ||
        !append_constraints(bend_indices, bend_rest, bend_props, bend_flags, state.bend, err) ||
        !append_constraints(lra_indices, lra_rest, lra_props, lra_flags, state.lra, err) ||
        !append_constraints(volume_indices, volume_rest, volume_props, volume_flags, state.volume, err)) {
        return false;
    }

    host_triangles_.reserve(host_triangles_.size() + prepared.sim_triangles.size() / 3u);
    for (size_t i = 0; i < prepared.sim_triangles.size(); i += 3u) {
        host_triangles_.push_back(core::Uint4{
            particle_offset + prepared.sim_triangles[i + 0u],
            particle_offset + prepared.sim_triangles[i + 1u],
            particle_offset + prepared.sim_triangles[i + 2u],
            id});
    }
    host_vertex_maps_.insert(host_vertex_maps_.end(), prepared.vertex_maps.begin(), prepared.vertex_maps.end());
    for (int sim : prepared.topology.render_to_sim) host_render_to_sim_.push_back(particle_offset + static_cast<uint32_t>(std::max(0, sim)));
    if (!ensure_module_buffers(err)) return false;
    const size_t tri_off = static_cast<size_t>(state.triangle_offset) * sizeof(core::Uint4);
    const size_t tri_bytes = static_cast<size_t>(state.triangle_count) * sizeof(core::Uint4);
    if (tri_bytes > 0 && !device_->upload_buffer(triangle_indices_, tri_off, host_triangles_.data() + state.triangle_offset, tri_bytes, err)) return false;
    const size_t map_off = static_cast<size_t>(particle_offset) * sizeof(core::Float4);
    if (!prepared.vertex_maps.empty() && !device_->upload_buffer(vertex_maps_, map_off, prepared.vertex_maps.data(), prepared.vertex_maps.size() * sizeof(core::Float4), err)) return false;
    const size_t render_map_off = static_cast<size_t>(state.render_offset) * sizeof(uint32_t);
    if (state.render_count > 0 && !device_->upload_buffer(render_to_sim_, render_map_off, host_render_to_sim_.data() + state.render_offset, static_cast<size_t>(state.render_count) * sizeof(uint32_t), err)) return false;
    std::vector<core::Float4> render_init(state.render_count);
    for (uint32_t i = 0; i < state.render_count; ++i) {
        const float* p = prepared.render_positions.data() + static_cast<size_t>(i) * 3u;
        render_init[i] = core::Float4{p[0], p[1], p[2], 1.0f};
    }
    if (state.render_count > 0) {
        if (!device_->upload_buffer(render_positions_, static_cast<size_t>(state.render_offset) * sizeof(core::Float4), render_init.data(), render_init.size() * sizeof(core::Float4), err) ||
            !device_->zero_buffer(residual_error_, static_cast<size_t>(state.render_offset) * sizeof(float), static_cast<size_t>(state.render_count) * sizeof(float), err)) return false;
    }
    std::vector<core::Float4> pin_targets(state.particle_count);
    for (uint32_t i = 0; i < state.particle_count; ++i) {
        pin_targets[i] = core::Float4{
            prepared.topology.sim_pos[i * 3u + 0u], prepared.topology.sim_pos[i * 3u + 1u], prepared.topology.sim_pos[i * 3u + 2u],
            i < prepared.topology.sim_pin.size() ? prepared.topology.sim_pin[i] : 0.0f};
    }
    if (!pin_targets.empty() && !device_->upload_buffer(particles_->pin_target, static_cast<size_t>(particle_offset) * sizeof(core::Float4), pin_targets.data(), pin_targets.size() * sizeof(core::Float4), err)) return false;
    if (kind == XPBD_ENTITY_HAIR &&
        (!ensure_hair_pin_buffers(err) || !device_->upload_buffer(previous_hair_pins_, map_off,
            pin_targets.data(), pin_targets.size() * sizeof(core::Float4), err))) return false;
    if (!prepared.sim_velocities.empty()) {
        std::vector<core::Float4> velocity_pack(state.particle_count);
        for (uint32_t i = 0; i < state.particle_count; ++i) {
            velocity_pack[i] = core::Float4{
                prepared.sim_velocities[i * 3u + 0u], prepared.sim_velocities[i * 3u + 1u], prepared.sim_velocities[i * 3u + 2u], 0.0f};
        }
        if (!device_->upload_buffer(particles_->vel, static_cast<size_t>(particle_offset) * sizeof(core::Float4), velocity_pack.data(), velocity_pack.size() * sizeof(core::Float4), err)) return false;
    }
    state.stretch.color_offsets.assign(prepared.topology.stretch_set.color_offsets.begin(), prepared.topology.stretch_set.color_offsets.end());
    if (chords.color_offsets.size() > 1) {
        if (state.stretch.color_offsets.empty()) state.stretch.color_offsets.push_back(0u);
        for (size_t i = 1; i < chords.color_offsets.size(); ++i)
            state.stretch.color_offsets.push_back(axial_count + static_cast<uint32_t>(chords.color_offsets[i]));
    }
    state.sewing.color_offsets.assign(prepared.topology.sew_set.color_offsets.begin(), prepared.topology.sew_set.color_offsets.end());
    if (state.bend.count)
        state.bend.color_offsets.assign(prepared.topology.bend_set.color_offsets.begin(), prepared.topology.bend_set.color_offsets.end());
    state.lra.color_offsets = std::move(lra_colors);
    for (const auto* range : {&state.stretch, &state.sewing, &state.bend}) {
        if (range->count && (range->color_offsets.empty() || range->color_offsets.back() != range->count)) {
            err = "ClothHair: colored dispatch does not cover every constraint";
            return false;
        }
    }
    const uint32_t base = static_cast<uint32_t>(host_1ring_ids_.size());
    host_1ring_offsets_.resize(static_cast<size_t>(particle_offset) + 1, base);
    for (size_t i = 1; i < topo.sc_1ring_offsets.size(); ++i) host_1ring_offsets_.push_back(base + topo.sc_1ring_offsets[i]);
    for (uint32_t neighbor : topo.sc_1ring_ids) host_1ring_ids_.push_back(particle_offset + neighbor);
    if (cloth_desc && prepared.has_topology) {
        for (uint32_t i = 0; i < cloth_desc->triangle_count; ++i) {
            auto t = cloth_desc->triangle_indices + 3ull * i;
            auto a = topo.render_to_sim[t[0]], b = topo.render_to_sim[t[1]], c = topo.render_to_sim[t[2]];
            if (a != b && b != c && c != a) {
                state.render_faces.push_back({t[0], t[1], t[2]});
            }
        }
    }
    if (hair_desc || state.lra.count) {
        state.rest_points.reserve(state.particle_count);
        for (uint32_t i = 0; i < state.particle_count; ++i) {
            state.rest_points.push_back({topo.sim_pos[3ull * i], topo.sim_pos[3ull * i + 1],
                                         topo.sim_pos[3ull * i + 2], topo.inv_mass[i]});
        }
    }
    if (cloth_desc && state.lra.count) state.tether_pin_weights = topo.sim_pin;
    if (hair_desc) {
        // Sample across all particles with pin_weight > 0 (full 3D groom volume!)
        std::vector<uint32_t> ref_pts;
        ref_pts.reserve(256);
        for (uint32_t i = 0; i < state.particle_count; ++i) {
            const float pw = i < topo.sim_pin.size() ? topo.sim_pin[i] : 0.0f;
            if (pw > 0.0f || topo.inv_mass[i] <= 0.0f) ref_pts.push_back(i);
        }
        if (!ref_pts.empty()) {
            const size_t stride = std::max<size_t>(1u, ref_pts.size() / 128u);
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (size_t k = 0; k < ref_pts.size(); k += stride) {
                const uint32_t pi = ref_pts[k];
                state.rigid_pin_samples.push_back(pi);
                cx += state.rest_points[pi].x;
                cy += state.rest_points[pi].y;
                cz += state.rest_points[pi].z;
            }
            const double inv_n = 1.0 / double(state.rigid_pin_samples.size());
            state.rest_pin_centroid = {float(cx * inv_n), float(cy * inv_n), float(cz * inv_n)};
        }
        auto add = [&](uint32_t a, uint32_t b) {
            state.segments.emplace_back(topo.render_to_sim[a], topo.render_to_sim[b]);
        };
        if (hair_desc->segment_indices && hair_desc->segment_count) {
            for (uint32_t i = 0; i < hair_desc->segment_count; ++i) {
                add(hair_desc->segment_indices[2ull * i], hair_desc->segment_indices[2ull * i + 1]);
            }
        } else if (hair_desc->strand_offsets) {
            for (uint32_t s = 0; s < hair_desc->strand_count; ++s) {
                for (uint32_t i = hair_desc->strand_offsets[s]; i + 1 < hair_desc->strand_offsets[s + 1]; ++i) {
                    add(i, i + 1);
                }
            }
        }
    }
    entities_.emplace(id, std::move(state));
    entity_order_.push_back(id);
    return true;
}

bool ClothHairModule::upload_force_fields(const std::vector<XpbdForceField>* fields, std::string& err) {
    host_force_fields_ = fields ? *fields : std::vector<XpbdForceField>{};
    if (force_field_pool_) return force_field_pool_->upload(*device_, host_force_fields_, err);
    const uint32_t count = static_cast<uint32_t>(host_force_fields_.size());
    if (!grow_array_buffer<core::Float4>(*device_, force_field_data_, field_data_capacity_, count * 4u, field_data_capacity_ * 4u, "ClothHair.force_field_data", err) ||
        !grow_array_buffer<core::Uint4>(*device_, force_field_meta_, field_meta_capacity_, count, field_meta_capacity_, "ClothHair.force_field_meta", err)) return false;
    if (count == 0) return true;
    std::vector<core::Float4> data;
    std::vector<core::Uint4> meta;
    data.reserve(static_cast<size_t>(count) * 4u);
    meta.reserve(count);
    for (const XpbdForceField& field : host_force_fields_) {
        data.push_back(core::Float4{field.position[0], field.position[1], field.position[2], 0.0f});
        data.push_back(core::Float4{field.direction[0], field.direction[1], field.direction[2], 0.0f});
        data.push_back(core::Float4{field.strength, field.radius, field.frequency, field.phase});
        data.push_back(core::Float4{});
        const uint32_t mask = field.flags == 0u ? XPBD_FORCE_MASK_ALL : field.flags;
        meta.push_back(core::Uint4{core::shader_force_kind(field.type), mask, 0u, 0u});
    }
    return device_->upload_buffer(force_field_data_, 0, data.data(), data.size() * sizeof(core::Float4), err) &&
           device_->upload_buffer(force_field_meta_, 0, meta.data(), meta.size() * sizeof(core::Uint4), err);
}

bool ClothHairModule::upload_broadphase(const XpbdModuleContext& ctx, std::string& err) {
    if (!shared_bvh_ || shared_bvh_->empty()) return true;
    if (!shared_bvh_->upload(*device_, err)) return false;
    const rhi::RhiPipeline* refit = ctx.device->get_pipeline(KERNEL_SHARED_BVH_REFIT_LEVEL);
    if (!refit) {
        err = "Missing shared BVH refit pipeline";
        return false;
    }
    return shared_bvh_->refit_gpu(*batch_, *refit, err);
}

ClothHairParamsHost ClothHairModule::make_params(const ClothHairEntityState& entity, const XpbdModuleContext& ctx) const {
    ClothHairParamsHost p{};
    p.particle_count = entity.particle_count;
    p.particle_offset = entity.particle_offset;
    p.field_count = static_cast<uint32_t>(host_force_fields_.size());
    p.triangle_count = entity.triangle_count;
    p.triangle_offset = entity.triangle_offset;
    p.constraint_offset = entity.stretch.offset;
    p.constraint_count = entity.stretch.count;
    p.render_count = entity.render_count;
    p.render_offset = entity.render_offset;
    p.flags = entity.flags;
    p.phase_mask = entity.phase_mask;
    p.dt = ctx.substep_dt;
    p.inv_dt = ctx.substep_dt > 0.0f ? 1.0f / ctx.substep_dt : 0.0f;
    p.time = static_cast<float>(ctx.frame_index) * ctx.substep_dt;
    p.compliance = entity.compliance;
    p.constraint_damping = entity.constraint_damping;
    p.velocity_damping = entity.velocity_damping;
    p.pin_target_inv_frame_dt = p.inv_dt / float(std::max(1u, ctx.substep_count));
    p.thickness = entity.thickness;
    p.ground_z = entity.ground_z;
    p.pin_target_fraction = float(ctx.substep_index + 1u) / float(std::max(1u, ctx.substep_count));
    p.tether_max_scale = entity.tether_max_scale;
    p.tether_stiffness = entity.tether_stiffness;
    p.volume_compliance = entity.volume_compliance;
    p.volume_scale = entity.volume_scale;
    p.pressure = entity.pressure;
    p.air_drag = entity.air_drag;
    p.air_lift = entity.air_lift;
    p.gravity_x = ctx.gravity[0];
    p.gravity_y = ctx.gravity[1];
    p.gravity_z = ctx.gravity[2];
    if (entity.kind == XPBD_ENTITY_HAIR) {
        const double f = double(p.pin_target_fraction);
        std::array<double, 4> qa = entity.prev_pin_quat;
        std::array<double, 4> qb = entity.curr_pin_quat;
        if (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3] < 0.0) {
            qb = {-qb[0], -qb[1], -qb[2], -qb[3]};
        }
        double qx = qa[0] * (1.0 - f) + qb[0] * f;
        double qy = qa[1] * (1.0 - f) + qb[1] * f;
        double qz = qa[2] * (1.0 - f) + qb[2] * f;
        double qw = qa[3] * (1.0 - f) + qb[3] * f;
        const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (qn > 1e-12) { qx /= qn; qy /= qn; qz /= qn; qw /= qn; } else { qx = qy = qz = 0.0; qw = 1.0; }
        // Exact unit-quaternion rotation of (-gravity): ||g_preload|| === ||gravity|| always!
        const double vx = -double(ctx.gravity[0]), vy = -double(ctx.gravity[1]), vz = -double(ctx.gravity[2]);
        const double tx = 2.0 * (qy * vz - qz * vy);
        const double ty = 2.0 * (qz * vx - qx * vz);
        const double tz = 2.0 * (qx * vy - qy * vx);
        p.volume_compliance = float(vx + qw * tx + (qy * tz - qz * ty));
        p.volume_scale      = float(vy + qw * ty + (qz * tx - qx * tz));
        p.pressure          = float(vz + qw * tz + (qx * ty - qy * tx));
    }
    p.bvh_node_count = shared_bvh_ ? shared_bvh_->node_count() : 0u;
    return p;
}

bool ClothHairModule::dispatch_entity(
    const ClothHairEntityState& entity,
    const rhi::RhiPipeline* pipeline,
    const ClothHairParamsHost& params,
    const rhi::RhiBuffer* buffers,
    uint32_t buffer_count,
    uint32_t thread_count,
    std::string& err
) {
    (void)entity;
    if (thread_count == 0u) return true;
    if (!pipeline) {
        err = "Missing Cloth/Hair Slang pipeline";
        return false;
    }
    return batch_->dispatch(*pipeline, thread_count, buffers, buffer_count, &params, sizeof(params), err);
}

bool ClothHairModule::on_frame_prep(XpbdModuleContext& ctx, std::string& err) {
    for (auto id : entity_order_) {
        auto& e = entities_.at(id);
        e.events.clear();
        if (e.tear_budget && !batch_->fill_zero(constraints_->flags, 4ull * e.scratch, 8, err)) {
            return false;
        }
    }
    // Removing an entity does not compact ParticlePool. Retire its phase before
    // any module hashes the pool again (including when the last cloth was removed).
    for (const auto& range : retired_particles_) {
        if (!device_->zero_buffer(particles_->meta, static_cast<size_t>(range.offset) * sizeof(core::Uint4),
                static_cast<size_t>(range.count) * sizeof(core::Uint4), err)) return false;
    }
    retired_particles_.clear();
    if (entity_order_.empty()) return true;
    if (!ensure_module_buffers(err)) return false;
    if (!upload_force_fields(ctx.force_fields, err) || !upload_broadphase(ctx, err)) return false;
    if (particles_->count > 0 &&
        (!batch_->fill_zero(particles_->ext_force, 0, static_cast<size_t>(particles_->count) * sizeof(core::Float4), err) ||
         !batch_->fill_zero(residual_sim_, 0, static_cast<size_t>(particles_->count) * sizeof(uint32_t), err))) return false;
    if (constraints_->count > 0 && !batch_->fill_zero(constraints_->lambdas, 0, static_cast<size_t>(constraints_->count) * sizeof(float), err)) return false;
    batch_->barrier();
    return true;
}

bool ClothHairModule::on_predict(XpbdModuleContext& ctx, std::string& err) {
    const rhi::RhiPipeline* aero = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_AERODYNAMICS);
    const rhi::RhiPipeline* predict = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_PREDICT);
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        const ClothHairEntityState& e = it->second;
        ClothHairParamsHost p = make_params(e, ctx);
        if (e.triangle_count > 0 && (e.air_drag != 0.0f || e.air_lift != 0.0f || e.pressure != 0.0f)) {
            const rhi::RhiBuffer aero_buffers[4] = {triangle_indices_, particles_->pos, particles_->vel, particles_->ext_force};
            if (!dispatch_entity(e, aero, p, aero_buffers, 4u, e.triangle_count, err)) return false;
            batch_->barrier();
        }
        const rhi::RhiBuffer field_data = force_field_pool_ ? force_field_pool_->data : force_field_data_;
        const rhi::RhiBuffer field_meta = force_field_pool_ ? force_field_pool_->meta : force_field_meta_;
        const bool hair = e.kind == XPBD_ENTITY_HAIR;
        if ((hair || e.tear) && ctx.substep_index > 0u) {
            // Each XPBD substep starts from a new prediction. Keep multipliers
            // local to that projection so strain does not depend on earlier substeps.
            for (const auto* rows : {&e.stretch, &e.tear_lips, &e.sewing, &e.bend, &e.lra}) {
                if (rows->count != 0u &&
                    !batch_->fill_zero(constraints_->lambdas, size_t(rows->offset) * sizeof(float),
                                       size_t(rows->count) * sizeof(float), err)) return false;
            }
            batch_->barrier();
        }
        const rhi::RhiBuffer buffers[10] = {
            particles_->pos, particles_->pred_pos, particles_->vel, particles_->ext_force, particles_->meta,
            particles_->pin_target, field_data, field_meta,
            hair ? previous_hair_pins_ : vertex_maps_, hair ? substep_hair_pins_ : vertex_maps_,
        };
        if (!dispatch_entity(e, predict, p, buffers, 10u, e.particle_count, err)) return false;
        if (e.rods_enabled && !dispatch_rods(e, 76, 0, ctx.substep_dt, err)) {
            return false;
        }
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::on_broadphase(XpbdModuleContext& ctx, std::string& err) {
    if (ctx.substep_index % std::max<uint32_t>(1u, ctx.self_collision_interval) != 0u) return true;
    return build_self_hash(ctx, err);
}

bool ClothHairModule::solve_range(const ClothHairEntityState& entity, const ConstraintRange& range, uint32_t iter, bool bend, float dt, std::string& err) {
    if (range.count == 0) return true;
    const rhi::RhiPipeline* pipeline = device_->get_pipeline(bend ? KERNEL_CLOTH_HAIR_SOLVE_BEND : KERNEL_CLOTH_HAIR_SOLVE_DISTANCE);
    for (size_t color = 0; color + 1u < range.color_offsets.size(); ++color) {
        ClothHairParamsHost p{};
        p.particle_count = entity.particle_count;
        p.particle_offset = entity.particle_offset;
        p.constraint_offset = range.offset + range.color_offsets[color];
        p.constraint_count = range.color_offsets[color + 1u] - range.color_offsets[color];
        p.flags = entity.flags;
        p.phase_mask = entity.phase_mask;
        p.dt = dt;
        p.inv_dt = dt > 0.0f ? 1.0f / dt : 0.0f;
        p.compliance = entity.compliance;
        p.constraint_damping = entity.constraint_damping;
        p.velocity_damping = entity.velocity_damping;
        p.thickness = entity.thickness;
        p.tether_max_scale = entity.tether_max_scale;
        p.tether_stiffness = entity.tether_stiffness;
        const rhi::RhiBuffer buffers[7] = {
            particles_->pred_pos, constraints_->indices, constraints_->rest_state,
            constraints_->compliance_damping_limit, constraints_->flags, constraints_->lambdas,
            bend ? particles_->pos : particles_->pin_target,
        };
        if (!dispatch_entity(entity, pipeline, p, buffers, 7u, p.constraint_count, err)) return false;
        batch_->barrier();
    }
    (void)iter;
    return true;
}

bool ClothHairModule::on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) {
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        const ClothHairEntityState& e = it->second;
        if ((!e.rods_enabled && !solve_range(e, e.stretch, iter, false, ctx.substep_dt, err)) ||
            !solve_range(e, e.tear_lips, iter, false, ctx.substep_dt, err) ||
            !solve_range(e, e.sewing, iter, false, ctx.substep_dt, err) ||
            !solve_range(e, e.lra, iter, false, ctx.substep_dt, err) ||
            (!e.rods_enabled && !solve_range(e, e.bend, iter, true, ctx.substep_dt, err))) {
            return false;
        }
        if (e.rods_enabled) {
            for (uint32_t k : {77u, 78u}) {
                for (uint32_t color : {0u, 1u}) {
                    if (!dispatch_rods(e, k, color, ctx.substep_dt, err)) {
                        return false;
                    }
                }
            }
        }
        const rhi::RhiPipeline* pins = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SOLVE_PINS_LRA);
        ClothHairParamsHost p = make_params(e, ctx);
        p.compliance = e.pin_compliance;
        const rhi::RhiBuffer pin_buffers[7] = {
            particles_->pred_pos, constraints_->indices, constraints_->rest_state,
            constraints_->compliance_damping_limit, constraints_->flags, constraints_->lambdas,
            e.kind == XPBD_ENTITY_HAIR ? substep_hair_pins_ : particles_->pin_target,
        };
        if (!dispatch_entity(e, pins, p, pin_buffers, 7u, e.particle_count, err)) return false;
        batch_->barrier();
        p.compliance = e.compliance;
        if (e.volume.count > 0) {
            const rhi::RhiPipeline* volume_clear = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_VOLUME_CLEAR);
            const rhi::RhiPipeline* volume = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SOLVE_VOLUME);
            const rhi::RhiPipeline* volume_denom = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_VOLUME_DENOM);
            const rhi::RhiPipeline* volume_apply = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_VOLUME_APPLY);
            p.constraint_offset = e.volume.offset;
            p.constraint_count = e.volume.count;
            const rhi::RhiBuffer volume_buffers[8] = {
                particles_->pred_pos, triangle_indices_, constraints_->rest_state, constraints_->lambdas,
                constraints_->flags, volume_accum_, volume_gradient_, volume_lambda_snapshot_,
            };
            if (!volume_clear || !dispatch_entity(e, volume_clear, p, volume_buffers, 8u, e.particle_count, err)) return false;
            batch_->barrier();
            if (!volume || !dispatch_entity(e, volume, p, volume_buffers, 8u, e.triangle_count, err)) return false;
            batch_->barrier();
            if (!volume_denom || !dispatch_entity(e, volume_denom, p, volume_buffers, 8u, e.particle_count, err)) return false;
            batch_->barrier();
            if (!volume_apply || !dispatch_entity(e, volume_apply, p, volume_buffers, 8u, e.particle_count, err)) return false;
            batch_->barrier();
        }
        if ((e.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION) != 0u && self_hash_table_size_ > 0u &&
            ctx.substep_index % std::max<uint32_t>(1u, ctx.self_collision_interval) == 0u) {
            const rhi::RhiPipeline* self_collision = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SOLVE_SELF_COLLISION);
            SelfCollisionParamsHost self_params{};
            self_params.particle_offset = e.particle_offset;
            self_params.particle_count = e.particle_count;
            self_params.table_mask = self_hash_table_size_ - 1u;
            self_params.inv_cell_size = self_hash_inv_cell_size_;
            self_params.thickness = std::max(0.001f, e.thickness);
            self_params.dt = ctx.substep_dt;
            const rhi::RhiBuffer self_buffers[6] = {
                particles_->pred_pos, particles_->meta, self_hash_indices_, self_hash_offsets_,
                self_1ring_offsets_, self_1ring_ids_,
            };
            if (!self_collision || !batch_->dispatch(*self_collision, e.particle_count, self_buffers, 6u, &self_params, sizeof(self_params), err)) return false;
            batch_->barrier();
        }
        const bool need_collision = (e.flags & XPBD_CLOTH_FLAG_ENABLE_GROUND) != 0u ||
            (p.bvh_node_count > 0u && (e.flags & XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION) != 0u);
        if (need_collision) {
            const bool ground_only = p.bvh_node_count == 0u;
            const rhi::RhiPipeline* collision = ctx.device->get_pipeline(
                ground_only ? KERNEL_CLOTH_HAIR_SOLVE_COLLISION_GROUND : KERNEL_CLOTH_HAIR_SOLVE_COLLISION);
            if (ground_only) {
                const rhi::RhiBuffer ground_buffers[1] = {particles_->pred_pos};
                if (!dispatch_entity(e, collision, p, ground_buffers, 1u, e.particle_count, err)) return false;
                continue;
            }
            const rhi::RhiBuffer collision_buffers[15] = {
                particles_->pred_pos, particles_->pos, particles_->meta,
                particles_->vel,
                shared_bvh_ ? shared_bvh_->gpu.bounds : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.topology : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.triangles : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.vertices : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.previous_vertices : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.surface_velocity : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.collider_props : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.triangle_open_masks : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.pseudo_normals : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.component_host_masks : rhi::RhiBuffer{},
                shared_bvh_ ? shared_bvh_->gpu.previous_normals : rhi::RhiBuffer{},
            };
            if (!dispatch_entity(e, collision, p, collision_buffers, 15u, e.particle_count, err)) return false;
        }
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::on_post_vel(XpbdModuleContext& ctx, std::string& err) {
    const rhi::RhiPipeline* commit = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_COMMIT);
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        const ClothHairEntityState& e = it->second;
        ClothHairParamsHost p = make_params(e, ctx);
        const rhi::RhiBuffer post_buffers[10] = {
            particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel,
            render_to_sim_, render_positions_, residual_error_, constraints_->indices, constraints_->rest_state, residual_sim_,
        };
        if (!dispatch_entity(e, commit, p, post_buffers, 10u, e.particle_count, err)) return false;
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::dispatch_render(const ClothHairEntityState& e, ClothHairParamsHost p, std::string& err) {
    const auto* residual = device_->get_pipeline(KERNEL_CLOTH_HAIR_RESIDUAL);
    const auto* scatter = device_->get_pipeline(KERNEL_CLOTH_HAIR_SCATTER);
    rhi::RhiBuffer buffers[10] = {
        particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel,
        render_to_sim_, render_positions_, constraints_->flags, constraints_->indices, constraints_->rest_state, residual_sim_,
    };
    // Slot 6 holds the uint constraint flags in the reduction and the
    // float-encoded render residuals in the scatter. See cloth_hair_post.slang.
    for (const auto* range : {&e.stretch, &e.tear_lips}) {
        p.constraint_offset = range->offset;
        p.constraint_count = range->count;
        if (!dispatch_entity(e, residual, p, buffers, 10u, range->count, err)) return false;
    }
    batch_->barrier();
    buffers[6] = residual_error_;
    return dispatch_entity(e, scatter, p, buffers, 10u, e.render_count, err);
}

bool ClothHairModule::on_frame_finish(XpbdModuleContext& ctx, std::string& err) {
    for (auto id : entity_order_) {
        const auto& e = entities_.at(id);
        if (!dispatch_render(e, make_params(e, ctx), err)) return false;
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::has_entity(XpbdEntityId id) const {
    return entities_.find(id) != entities_.end();
}

namespace {
template <class T>
bool read_rows(rhi::RhiDevice& d, rhi::RhiBuffer b, uint32_t off, uint32_t n, std::vector<T>& out,
               std::string& err) {
    out.resize(n);
    return !n || d.download_buffer(b, sizeof(T) * size_t(off), out.data(), sizeof(T) * size_t(n), err);
}
template <class T>
bool write_rows(rhi::RhiDevice& d, rhi::RhiBuffer b, uint32_t off, const std::vector<T>& v, std::string& err) {
    return v.empty() || d.upload_buffer(b, sizeof(T) * size_t(off), v.data(), sizeof(T) * v.size(), err);
}
// Sparse host patches share one upload and one transfer batch. Adjacent
// destinations collapse to a single copy, including dense relocation runs.
class TearUpload {
    struct Copy {
        rhi::RhiBuffer buffer;
        size_t source, destination, bytes;
    };
    std::vector<std::byte> data_;
    std::vector<Copy> copies_;

public:
    template<class T>
    void append_rows(rhi::RhiBuffer buffer, uint32_t row, std::span<const T> rows) {
        if (rows.empty()) return;
        const size_t source = data_.size();
        const size_t destination = size_t(row) * sizeof(T);
        const auto bytes = std::as_bytes(rows);
        data_.insert(data_.end(), bytes.begin(), bytes.end());
        if (!copies_.empty()) {
            auto& prev = copies_.back();
            if (prev.buffer.id == buffer.id && prev.destination + prev.bytes == destination) {
                prev.bytes += bytes.size();
                return;
            }
        }
        copies_.push_back({buffer, source, destination, bytes.size()});
    }

    template<class T>
    void append(rhi::RhiBuffer buffer, uint32_t row, const T& value) {
        append_rows(buffer, row, std::span<const T>(&value, 1));
    }

    bool empty() const { return data_.empty(); }

    bool upload(rhi::RhiDevice& device, rhi::RhiBuffer& staging, std::string& err) const {
        if (empty()) return true;
        if (data_.size() > staging.byte_size &&
            !core::grow_gpu_buffer(device, staging, 0, std::max(data_.size(), staging.byte_size * 2),
                                   "ClothHair.tear_upload", err)) return false;
        return device.upload_buffer(staging, 0, data_.data(), data_.size(), err);
    }

    bool record(rhi::RhiCommandBatch& batch, rhi::RhiBuffer staging, std::string& err) const {
        for (const auto& copy : copies_) {
            if (!batch.copy_buffer(staging, copy.source, copy.buffer, copy.destination, copy.bytes, err)) return false;
        }
        return true;
    }
};

struct TearCopyRun {
    uint32_t source, destination, count;
};

std::vector<TearCopyRun> tear_copy_runs(uint32_t source, uint32_t destination, uint32_t count,
                                       std::span<const uint32_t> parents) {
    std::vector<TearCopyRun> runs;
    if (source != destination) runs.push_back({source, destination, count});
    for (size_t i = 0; i < parents.size();) {
        size_t end = i + 1;
        while (end < parents.size() && parents[end] == parents[i] + (end - i)) ++end;
        runs.push_back({source + parents[i], destination + count + static_cast<uint32_t>(i),
                        static_cast<uint32_t>(end - i)});
        i = end;
    }
    return runs;
}

bool copy_tear_runs(rhi::RhiCommandBatch& batch, rhi::RhiBuffer buffer, size_t stride,
                    std::span<const TearCopyRun> runs, std::string& err) {
    for (const auto& r : runs) {
        if (!batch.copy_buffer(buffer, r.source * stride, buffer, r.destination * stride, r.count * stride, err)) {
            return false;
        }
    }
    return true;
}

std::array<ConstraintRange*, ClothTearState::SetCount> tear_ranges(ClothHairEntityState& e) {
    return {&e.stretch, &e.sewing, &e.bend};
}

bool split_enabled(const XpbdClothPhase3Config& config) {
    return config.enable_topology_split || (config.flags & XPBD_CLOTH_PHASE3_FLAG_ENABLE_TOPOLOGY_SPLIT);
}

constexpr uint32_t max_pool_span = 0x7fffffffu; // backing allocator's upper bound

uint32_t tear_span(uint32_t base, uint32_t required) {
    const uint64_t with_headroom = std::max(uint64_t(required) + 256, uint64_t(required) * 5 / 4);
    return static_cast<uint32_t>(std::min(with_headroom, uint64_t(max_pool_span - base)));
}

std::array<uint32_t, 4> endpoints(core::Uint4 q) { return {q.x, q.y, q.z, q.w}; }

core::Uint4 offset_indices(core::Uint4 q, unsigned arity, uint32_t offset) {
    q.x += offset;
    q.y += offset;
    if (arity == 4) {
        q.z += offset;
        q.w += offset;
    }
    return q;
}

bool active_tear_row(uint32_t flags) {
    return (flags & (core::XPBD_CONSTRAINT_ACTIVE | core::XPBD_CONSTRAINT_BROKEN)) == core::XPBD_CONSTRAINT_ACTIVE;
}

bool nonnegative(std::initializer_list<float> fields) {
    return std::all_of(fields.begin(), fields.end(), [](float v) { return std::isfinite(v) && v >= 0; });
}
} // namespace

bool ClothHairModule::reserve_tear_particles(uint32_t base, uint32_t required, uint32_t& capacity,
                                             std::string& err) {
    if (base > max_pool_span || required > max_pool_span - base) {
        err = "Split particle pool exceeds capacity limit";
        return false;
    }
    capacity = tear_span(base, required);
    return particles_->ensure_capacity(*device_, base + capacity, err) && ensure_module_buffers(err);
}

bool ClothHairModule::initialize_tearing(ClothHairEntityState& e, std::string& err) {
    auto tear = std::make_unique<ClothTearState>();
    const auto ranges = tear_ranges(e);
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (ranges[i]->count && !tear->row_offsets[i]) tear->bank_offset = ranges[i]->offset;
        tear->row_offsets[i + 1] = tear->row_offsets[i] + ranges[i]->count;
    }
    const uint32_t count = tear->row_offsets.back();
    if (!read_rows(*device_, constraints_->indices, tear->bank_offset, count, tear->indices, err) ||
        !read_rows(*device_, constraints_->flags, tear->bank_offset, count, tear->flags, err)) return false;

    auto& mesh = tear->mesh;
    mesh.faces.reserve(e.triangle_count);
    for (const auto t : surface_triangles(e.id)) {
        mesh.faces.push_back({t.x - e.particle_offset, t.y - e.particle_offset, t.z - e.particle_offset});
    }
    mesh.initialize(e.particle_count);
    tear->render_corners.resize(e.render_count);
    for (size_t f = 0; f < e.render_faces.size(); ++f) {
        for (size_t k = 0; k < 3; ++k) {
            const auto r = e.render_faces[f][k];
            if (r >= e.render_count || host_render_to_sim_[e.render_offset + r] != e.particle_offset + mesh.faces[f][k]) {
                err = "Cloth render and simulation topology do not match";
                return false;
            }
            tear->render_corners[r].push_back(3 * f + k);
        }
    }
    tear->support.resize(count);
    tear->face_rows.resize(mesh.faces.size());
    tear->unsupported_rows.resize(e.particle_count);
    for (uint32_t i = 0; i < count; ++i) {
        auto v = endpoints(tear->indices[i]);
        const unsigned arity = tear->arity(i);
        for (unsigned k = 0; k < arity; ++k) {
            if (v[k] < e.particle_offset || v[k] - e.particle_offset >= e.particle_count) {
                err = "Cloth constraint endpoint outside its particle span";
                return false;
            }
            v[k] -= e.particle_offset;
        }
        tear->indices[i] = {v[0], v[1], v[2], v[3]};
        auto& support = tear->support[i];
        if (tear->structural(i)) support = mesh.constraint_support(v, arity);
        for (const auto side : support.axis) tear->face_rows[side.face].push_back(i);
        for (const auto side : support.extensions) tear->face_rows[side.face].push_back(i);
        for (unsigned k = 0; k < arity; ++k) {
            if (support.corners[k] == SIZE_MAX) {
                tear->unsupported_rows[v[k]].push_back(i);
            } else {
                tear->face_rows[support.corners[k] / 3].push_back(i);
            }
        }
    }
    for (auto& rows : tear->face_rows) core::cloth3::sort_unique(rows);

    e.tear = std::move(tear);
    return true;
}

XpbdStatus ClothHairModule::configure_cloth_phase3(XpbdEntityId id, const XpbdClothPhase3Config& c,
                                                   std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || it->second.kind != XPBD_ENTITY_CLOTH) {
        err = "Expected cloth entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    auto& e = it->second;
    if (c.struct_size != sizeof(c) || (c.flags & ~7u) || c.enable_topology_split > 1 || c.reserved[0] ||
        c.reserved[1] ||
        !nonnegative({c.stretch_yield_strain, c.stretch_plastic_rate, c.stretch_plastic_max, c.bend_yield_angle,
                      c.bend_plastic_rate, c.bend_plastic_max, c.tear_stretch_threshold, c.tear_bend_threshold}) ||
        c.bend_plastic_max > 3.141593f ||
        ((c.flags & XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING) &&
         (e.render_faces.size() != e.triangle_count || e.render_faces.empty()))) {
        err = "Invalid cloth material or non-triangular tearing surface";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (!core::assert_no_active_mappings(*device_, "configure cloth material", err)) {
        return XPBD_STATUS_BUFFER_MAPPED;
    }
    const bool tearing = (c.flags & XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING) != 0;
    if (tearing && !e.tear && !initialize_tearing(e, err)) return XPBD_STATUS_BACKEND_FAILURE;
    const uint32_t n = (c.tear_stretch_threshold > 0 ? e.stretch.count : 0) +
                       (c.tear_bend_threshold > 0 ? e.bend.count : 0);
    const uint32_t budget = tearing ? std::min(n, c.max_tears_per_frame ? c.max_tears_per_frame : n) : 0;
    uint32_t reserved_capacity = e.particle_capacity;
    if (budget && split_enabled(c) && e.particle_count == e.particle_capacity &&
        e.particle_offset + e.particle_capacity == particles_->count) {
        // A tail reservation can't invalidate World/Coupling offsets. For a
        // non-tail cloth, defer moving it until the first actual split, when
        // World publishes the new offset via the post-submit hook.
        if (!reserve_tear_particles(e.particle_offset, e.particle_count, reserved_capacity, err)) {
            return XPBD_STATUS_CAPACITY_FAILURE;
        }
    }
    if (budget > e.scratch_capacity) {
        uint64_t blocks = (uint64_t(std::max(e.stretch.count, e.bend.count)) + 255) / 256;
        uint64_t end = uint64_t(constraints_->count) + 2 + budget + blocks;
        if (end > max_pool_span) {
            err = "Tear event bank exceeds capacity limit";
            return XPBD_STATUS_CAPACITY_FAILURE;
        }
        if (!constraints_->ensure_capacity(*device_, uint32_t(end), err)) {
            return XPBD_STATUS_CAPACITY_FAILURE;
        }
        e.scratch = constraints_->count;
        e.scratch_capacity = budget;
        constraints_->count = uint32_t(end);
    }
    for (auto r : {&e.stretch, &e.bend}) {
        bool bend = r == &e.bend;
        std::vector<core::Float4> props;
        std::vector<uint32_t> flags;
        if (!r->count) continue;
        if (!read_rows(*device_, constraints_->compliance_damping_limit, r->offset, r->count, props, err)) {
            return XPBD_STATUS_BACKEND_FAILURE;
        }
        uint32_t* mirrored_flags = e.tear ? e.tear->flags.data() + (r->offset - e.tear->bank_offset) : nullptr;
        if (mirrored_flags) {
            flags.assign(mirrored_flags, mirrored_flags + r->count);
        } else if (!read_rows(*device_, constraints_->flags, r->offset, r->count, flags, err)) {
            return XPBD_STATUS_BACKEND_FAILURE;
        }
        for (uint32_t i = 0; i < r->count; ++i) {
            props[i].z = bend ? c.bend_yield_angle : c.stretch_yield_strain;
            props[i].w = bend ? c.bend_plastic_rate : c.stretch_plastic_rate;
            flags[i] &= ~core::XPBD_CONSTRAINT_PLASTIC;
            if ((c.flags & 1u) && props[i].z > 0 && props[i].w > 0) {
                flags[i] |= core::XPBD_CONSTRAINT_PLASTIC;
            }
        }
        if (!write_rows(*device_, constraints_->compliance_damping_limit, r->offset, props, err) ||
            !write_rows(*device_, constraints_->flags, r->offset, flags, err)) {
            return XPBD_STATUS_BACKEND_FAILURE;
        }
        if (mirrored_flags) std::copy(flags.begin(), flags.end(), mirrored_flags);
    }
    e.particle_capacity = reserved_capacity;
    particles_->count = std::max(particles_->count, e.particle_offset + reserved_capacity);
    e.plastic = c;
    e.tear_budget = budget;
    return XPBD_STATUS_OK;
}

XpbdStatus ClothHairModule::configure_hair_cosserat(XpbdEntityId id, const XpbdHairCosseratConfig& c,
                                                    std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || it->second.kind != XPBD_ENTITY_HAIR) {
        err = "Expected hair entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    auto& e = it->second;
    if (c.struct_size != sizeof(c) || (c.flags & ~7u) || c.reserved0 || c.reserved1[0] || c.reserved1[1] ||
        (bool(c.flags & 2u) != bool(c.initial_orientations_xyzw)) ||
        (bool(c.flags & 4u) != bool(c.rest_darboux_xyz)) ||
        ((c.segment_count || (c.flags & 6u)) && c.segment_count != e.segments.size()) ||
        ((c.flags & 1u) &&
         (e.segments.empty() || !(c.frame_inertia_scale > 0) || !std::isfinite(c.rest_twist_rate) ||
          !nonnegative({c.frame_inertia_scale, c.stretch_shear_compliance, c.bend_compliance, c.twist_compliance,
                        c.angular_damping})))) {
        err = "Invalid Cosserat descriptor, material, or segment span";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (!core::assert_no_active_mappings(*device_, "configure Cosserat frames", err)) {
        return XPBD_STATUS_BUFFER_MAPPED;
    }
    if (!(c.flags & 1u)) {
        e.rods_enabled = false;
        return XPBD_STATUS_OK;
    }
    if (!rods_) {
        err = "CosseratRodPool missing from registered world context";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    uint32_t base = e.rod_count ? e.rod_offset : rods_->count;
    if (e.segments.size() > UINT32_MAX - base) {
        err = "Cosserat pool exceeds uint32";
        return XPBD_STATUS_CAPACITY_FAILURE;
    }
    core::cloth3::RodData d;
    std::vector<core::Float4> targets;
    std::vector<float> weights;
    if (!read_rows(*device_, particles_->pin_target, e.particle_offset, e.particle_count, targets, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    for (auto t : targets) {
        weights.push_back((e.flags & XPBD_CLOTH_FLAG_HARD_PINS) && t.w > 0 ? 1.f : t.w);
    }
    if (!core::cloth3::prepare_rods(e.segments, e.rest_points, weights, e.particle_offset, base, c, d, err)) {
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    uint32_t n = uint32_t(e.segments.size());
    if (!rods_->ensure_capacity(*device_, base + n, err)) {
        return XPBD_STATUS_CAPACITY_FAILURE;
    }
    std::vector<core::Float4> params(
        n, {c.stretch_shear_compliance, c.bend_compliance, c.twist_compliance, c.angular_damping});
    for (auto b : {rods_->orientations, rods_->pred_orientations, rods_->prev_orientations}) {
        if (!write_rows(*device_, b, base, d.q, err)) {
            return XPBD_STATUS_BACKEND_FAILURE;
        }
    }
    if (!write_rows(*device_, rods_->rod_params, base, params, err) ||
        !write_rows(*device_, rods_->rod_meta, base, d.meta, err) ||
        !write_rows(*device_, rods_->angular_velocities, base, d.omega, err) ||
        !write_rows(*device_, rods_->rest_darboux, base, d.rest, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    rods_->count = std::max(rods_->count, base + n);
    e.rod_count = n;
    e.rod_offset = base;
    e.root_frames = std::move(d.roots);
    e.rods_enabled = true;
    return XPBD_STATUS_OK;
}

bool ClothHairModule::on_hair_pin_targets(XpbdEntityId id, const float* targets, uint32_t count,
                                          std::string& err) {
    auto& e = entities_.at(id);
    if (e.rigid_pin_samples.size() >= 4u && targets) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        size_t valid_n = 0;
        for (uint32_t pi : e.rigid_pin_samples) {
            if (pi < count) {
                cx += targets[4ull * pi + 0];
                cy += targets[4ull * pi + 1];
                cz += targets[4ull * pi + 2];
                ++valid_n;
            }
        }
        if (valid_n >= 4u) {
            const double mcx = cx / double(valid_n);
            const double mcy = cy / double(valid_n);
            const double mcz = cz / double(valid_n);
            double h[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (uint32_t pi : e.rigid_pin_samples) {
                if (pi >= count) continue;
                const double qv[3] = {targets[4ull * pi + 0] - mcx, targets[4ull * pi + 1] - mcy, targets[4ull * pi + 2] - mcz};
                const double pv[3] = {double(e.rest_points[pi].x) - e.rest_pin_centroid[0],
                                      double(e.rest_points[pi].y) - e.rest_pin_centroid[1],
                                      double(e.rest_points[pi].z) - e.rest_pin_centroid[2]};
                for (int r_i = 0; r_i < 3; ++r_i)
                    for (int c_i = 0; c_i < 3; ++c_i)
                        h[r_i][c_i] += qv[r_i] * pv[c_i];
            }
            // Mueller et al. (2016) unconditionally stable unit-quaternion rotation extraction (zero matrix inversion!)
            std::array<double, 4> q = e.curr_pin_quat;
            for (int iter = 0; iter < 16; ++iter) {
                const double x = q[0], y = q[1], z = q[2], w = q[3];
                const double r[3][3] = {
                    {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)},
                    {2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)},
                    {2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)},
                };
                // Columns of R and H: omega = (sum_j r_j x h_j) / (|sum_j r_j . h_j| + 1e-9)
                double ox = 0.0, oy = 0.0, oz = 0.0, dot_sum = 0.0;
                for (int c_i = 0; c_i < 3; ++c_i) {
                    const double rx = r[0][c_i], ry = r[1][c_i], rz = r[2][c_i];
                    const double hx = h[0][c_i], hy = h[1][c_i], hz = h[2][c_i];
                    ox += ry * hz - rz * hy;
                    oy += rz * hx - rx * hz;
                    oz += rx * hy - ry * hx;
                    dot_sum += rx * hx + ry * hy + rz * hz;
                }
                const double denom = std::abs(dot_sum) + 1e-9;
                ox /= denom; oy /= denom; oz /= denom;
                const double w_len = std::sqrt(ox * ox + oy * oy + oz * oz);
                if (w_len < 1e-8) break;
                const double half = 0.5 * w_len;
                const double s = std::sin(half) / w_len;
                const double c_ang = std::cos(half);
                const double dx = ox * s, dy = oy * s, dz = oz * s, dw = c_ang;
                // q <- dq * q
                const double nx = dw * x + dx * w + dy * z - dz * y;
                const double ny = dw * y - dx * z + dy * w + dz * x;
                const double nz = dw * z + dx * y - dy * x + dz * w;
                const double nw = dw * w - dx * x - dy * y - dz * z;
                const double nn = std::sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
                if (nn > 1e-12) q = {nx / nn, ny / nn, nz / nn, nw / nn};
            }
            if (std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && std::isfinite(q[3])) {
                e.curr_pin_quat = q;
            }
        }
    }
    if (!e.rods_enabled) {
        return true;
    }
    for (auto& r : e.root_frames) {
        if (r.point < count) {
            float w = targets[4ull * r.point + 3];
            bool pinned =
                e.rest_points[r.point].w == 0 || w >= 0.999f || ((e.flags & XPBD_CLOTH_FLAG_HARD_PINS) && w > 0);
            if (r.pinned == pinned) {
                continue;
            }
            core::Float4 omega{0, 0, 0, pinned ? 0.f : r.free_inverse_inertia};
            if (!device_->upload_buffer(rods_->angular_velocities, 16ull * (e.rod_offset + r.segment), &omega,
                                        sizeof(omega), err)) {
                return false;
            }
            r.pinned = pinned;
        }
    }
    return true;
}

bool ClothHairModule::dispatch_rods(const ClothHairEntityState& e, uint32_t kernel, uint32_t color, float dt,
                                    std::string& err) {
    struct Push {
        uint32_t particles, base, count, offset, begin, color_count, flags, mask;
        float dt, inv_dt, pad[22];
    };
    static_assert(sizeof(Push) == 128 && offsetof(Push, dt) == 32);
    Push p{e.particle_count,
           e.particle_offset,
           e.rod_count,
           e.rod_offset,
           0,
           e.rod_count,
           color,
           e.phase_mask,
           dt,
           1 / dt,
           {}};
    rhi::RhiBuffer b[] = {particles_->pos,           particles_->pred_pos,     particles_->vel,
                          rods_->orientations,       rods_->pred_orientations, rods_->prev_orientations,
                          rods_->angular_velocities, rods_->rest_darboux,      rods_->rod_params,
                          rods_->rod_lambdas,        rods_->rod_meta};
    auto pipe = device_->get_pipeline(kernel);
    if (!pipe) {
        err = "Missing Cosserat pipeline";
        return false;
    }
    if (!batch_->dispatch(*pipe, e.rod_count, b, 11, &p, sizeof(p), err)) {
        return false;
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::on_substep_finish(WorldContext& ctx, rhi::RhiCommandList& commands) {
    for (auto id : entity_order_) {
        auto& e = entities_.at(id);
        if (!e.rods_enabled && !(e.plastic.flags & 3u)) {
            continue;
        }
        auto& err = *ctx.error;
        if (e.rods_enabled && !dispatch_rods(e, 79, 0, ctx.substep_dt, err)) {
            return false;
        }
        for (auto r : {&e.stretch, &e.bend}) {
            if (!r->count) {
                continue;
            }
            bool bend = r == &e.bend;
            auto p = make_params(e, ctx);
            p.constraint_offset = r->offset;
            p.constraint_count = r->count;
            p.flags = bend;
            p.render_offset = e.scratch;
            p.render_count = e.tear_budget;
            p.thickness = bend ? e.plastic.tear_bend_threshold : e.plastic.tear_stretch_threshold;
            p.compliance = bend ? e.plastic.bend_plastic_max : e.plastic.stretch_plastic_max;
            rhi::RhiBuffer b[] = {particles_->pred_pos,     constraints_->indices,
                                  constraints_->rest_state, constraints_->compliance_damping_limit,
                                  constraints_->flags,      constraints_->lambdas,
                                  particles_->pin_target};
            auto run = [&](uint32_t kernel, uint32_t count) {
                auto pipe = device_->get_pipeline(kernel);
                if (!pipe) {
                    err = "Missing Phase 3 cloth pipeline";
                    return false;
                }
                if (!commands.dispatch(*pipe, count, b, 7, &p, sizeof(p), err)) {
                    return false;
                }
                commands.barrier();
                return true;
            };
            if (e.tear_budget && p.thickness > 0) {
                if (!run(75, r->count)) {
                    return false;
                }
                p.flags = uint32_t(bend) | (1u << 1);
                if (!run(75, 1)) {
                    return false;
                }
                p.flags = uint32_t(bend) | (2u << 1);
                if (!run(75, r->count)) {
                    return false;
                }
                p.flags = uint32_t(bend);
            }
            if ((e.plastic.flags & 1u) && !run(74, r->count)) {
                return false;
            }
        }
    }
    return true;
}

namespace {
struct TearRenderUpdate {
    std::vector<uint32_t> parents;
    std::vector<std::pair<uint32_t, uint32_t>> map_rows; // render row -> local sim ID
    std::vector<std::pair<size_t, uint32_t>> corner_rows;
    std::vector<uint32_t> touched;
};

bool plan_tear_render(const ClothHairEntityState& e, const core::cloth3::TearTopology& mesh,
                      const core::cloth3::FanSplit& fan, TearRenderUpdate& update) {
    if (fan.corners.empty()) return true;
    const auto& tear = *e.tear;
    for (const auto corner : fan.corners) update.touched.push_back(e.render_faces[corner / 3][corner % 3]);
    core::cloth3::sort_unique(update.touched);
    std::vector<size_t> corners;
    for (auto r : update.touched) {
        const auto& incident = tear.render_corners[r];
        corners.insert(corners.end(), incident.begin(), incident.end());
    }
    std::sort(corners.begin(), corners.end());
    std::unordered_map<uint64_t, uint32_t> copies;
    copies.reserve(corners.size());
    // The first corner of each old render vertex keeps its ID. Treat welded
    // UV copies independently, while assigning new IDs in face/corner order.
    for (auto corner : corners) {
        const auto r = e.render_faces[corner / 3][corner % 3];
        const auto sim = mesh.image(static_cast<uint32_t>(corner / 3), static_cast<unsigned>(corner % 3));
        const auto [it, fresh] = copies.try_emplace((uint64_t(r) << 32) | sim, r);
        if (fresh) {
            if (corner != tear.render_corners[r].front()) {
                if (update.parents.size() == UINT32_MAX - e.render_count) return false;
                it->second = e.render_count + static_cast<uint32_t>(update.parents.size());
                update.parents.push_back(r);
            }
            update.map_rows.emplace_back(it->second, sim);
        }
        if (it->second != r) update.corner_rows.emplace_back(corner, it->second);
    }
    std::sort(update.map_rows.begin(), update.map_rows.end());
    return true;
}

void publish_tear_render(ClothHairEntityState& e, const TearRenderUpdate& update, uint32_t total) {
    auto& render_corners = e.tear->render_corners;
    render_corners.resize(total);
    for (const auto& [corner, r] : update.corner_rows) {
        e.render_faces[corner / 3][corner % 3] = r;
        render_corners[r].push_back(corner);
    }
    for (auto r : update.touched) {
        std::erase_if(render_corners[r], [&](size_t corner) { return e.render_faces[corner / 3][corner % 3] != r; });
    }
}
} // namespace

void ClothHairModule::replace_self_1ring(uint32_t base, uint32_t count, std::span<const uint32_t> offsets,
                                         std::span<const uint32_t> ids) {
    const size_t end = size_t(base) + count;
    if (base >= host_1ring_offsets_.size() - 1 && ids.empty()) return;
    if (end >= host_1ring_offsets_.size()) host_1ring_offsets_.resize(end + 1, host_1ring_offsets_.back());
    const uint32_t lo = host_1ring_offsets_[base], hi = host_1ring_offsets_[end];
    if (lo == hi && ids.empty()) return;
    const int64_t delta = int64_t(ids.size()) - (hi - lo);
    if (delta > 0) {
        host_1ring_ids_.insert(host_1ring_ids_.begin() + hi, static_cast<size_t>(delta), 0u);
    } else if (delta < 0) {
        host_1ring_ids_.erase(host_1ring_ids_.begin() + lo + ids.size(), host_1ring_ids_.begin() + hi);
    }
    std::copy(ids.begin(), ids.end(), host_1ring_ids_.begin() + lo);
    for (size_t i = 1; i <= count; ++i) host_1ring_offsets_[base + i] = lo + (offsets.empty() ? 0 : offsets[i]);
    if (delta) {
        for (size_t i = end + 1; i < host_1ring_offsets_.size(); ++i) {
            host_1ring_offsets_[i] = static_cast<uint32_t>(host_1ring_offsets_[i] + delta);
        }
    }
    synced_1ring_offsets_ = std::min(synced_1ring_offsets_, size_t(base) + 1);
    synced_1ring_ids_ = std::min(synced_1ring_ids_, size_t(lo));
}

bool ClothHairModule::plan_tear_self_1ring(const ClothHairEntityState& e, const core::cloth3::TearTopology& mesh,
                                            uint32_t base, uint32_t count, std::span<const uint32_t> broken_rows,
                                            std::vector<uint32_t>& offsets, std::vector<uint32_t>& ids,
                                            std::string& err) const {
    const auto& t = *e.tear;
    std::vector<uint32_t> neighbors;
    offsets.reserve(size_t(count) + 1);
    offsets.push_back(0);
    const auto old_base = e.particle_offset;
    const size_t end = std::min(size_t(old_base) + e.particle_count, host_1ring_offsets_.size() - 1);
    const size_t old_ids = old_base <= end ? host_1ring_offsets_[end] - host_1ring_offsets_[old_base] : 0;
    const size_t room = UINT32_MAX - (host_1ring_ids_.size() - old_ids);
    for (uint32_t v = 0; v < count; ++v) {
        neighbors.clear();
        mesh.visit_neighbors(v, [&](uint32_t u) { neighbors.push_back(base + u); });
        if (v < t.unsupported_rows.size()) {
            for (const auto row : t.unsupported_rows[v]) {
                if (t.structural(row) || !active_tear_row(t.flags[row]) ||
                    std::binary_search(broken_rows.begin(), broken_rows.end(), row)) continue;
                const auto q = t.indices[row];
                neighbors.push_back(base + (q.x == v ? q.y : q.x));
            }
        }
        core::cloth3::sort_unique(neighbors);
        if (neighbors.size() > room - ids.size()) {
            err = "Split self-collision CSR exceeds uint32";
            return false;
        }
        ids.insert(ids.end(), neighbors.begin(), neighbors.end());
        offsets.push_back(static_cast<uint32_t>(ids.size()));
    }
    return true;
}

namespace {
struct TearDistanceRow {
    core::Uint4 indices;
    core::Float4 rest, props;
};

struct TearDistanceUpdate {
    ConstraintRange range;
    std::vector<core::Uint4> indices;
    std::vector<core::Float4> rest, props;
    std::vector<uint32_t> flags;
    std::vector<float> lambdas;

    bool plan(const std::vector<TearDistanceRow>& rows, const ConstraintRange& current,
              uint32_t row_flags, uint32_t base, uint32_t vertex_count, uint32_t& bank_end, std::string& err) {
        range.offset = current.offset;
        range.capacity = current.capacity;
        if (rows.empty()) return true;
        if (rows.size() > max_pool_span) {
            err = "Rebuilt cloth constraints exceed capacity limit";
            return false;
        }
        range.count = static_cast<uint32_t>(rows.size());
        if (range.count > range.capacity) {
            if (bank_end > max_pool_span || range.count > max_pool_span - bank_end) {
                err = "Rebuilt cloth constraints exceed capacity limit";
                return false;
            }
            range.offset = bank_end;
            range.capacity = tear_span(bank_end, range.count);
            bank_end += range.capacity;
        }
        for (const auto& row : rows) {
            if (row.indices.x >= vertex_count || row.indices.y >= vertex_count) {
                err = "Rebuilt cloth constraint endpoint outside its particle span";
                return false;
            }
        }
        std::vector<int> order(rows.size());
        std::iota(order.begin(), order.end(), 0);
        const auto groups = constraint_color_buckets(static_cast<int>(vertex_count), order, [&](int row) {
            return std::array{rows[row].indices.x, rows[row].indices.y};
        });
        indices.reserve(rows.size());
        rest.reserve(rows.size());
        props.reserve(rows.size());
        range.color_offsets.push_back(0);
        for (const auto& group : groups) {
            for (const auto i : group) {
                indices.push_back(offset_indices(rows[i].indices, 2, base));
                rest.push_back(rows[i].rest);
                props.push_back(rows[i].props);
            }
            range.color_offsets.push_back(static_cast<uint32_t>(indices.size()));
        }
        flags.assign(rows.size(), row_flags);
        lambdas.resize(rows.size());
        return true;
    }

    void append(TearUpload& patches, const core::ConstraintBank& bank) const {
        const auto row = range.offset;
        patches.append_rows<core::Uint4>(bank.indices, row, indices);
        patches.append_rows<core::Float4>(bank.rest_state, row, rest);
        patches.append_rows<core::Float4>(bank.compliance_damping_limit, row, props);
        patches.append_rows<uint32_t>(bank.flags, row, flags);
        patches.append_rows<float>(bank.lambdas, row, lambdas);
    }
};
} // namespace

bool ClothHairModule::apply_tears(ClothHairEntityState& e, const std::vector<uint32_t>& accepted, uint64_t epoch,
                                  std::string& err) {
    using namespace core::cloth3;
    auto& t = *e.tear;
    // Keep cut sides and changed incidences private until the GPU commit.
    auto mesh = t.mesh;
    const uint32_t old_base = e.particle_offset, old_count = e.particle_count;
    const bool split = split_enabled(e.plastic);
    const auto broken = core::XPBD_CONSTRAINT_BROKEN;
    std::vector<FaceSide> added_sides;
    std::vector<uint32_t> touched;
    std::vector<XpbdTopologyEvent> events;
    events.reserve(accepted.size());
    touched = t.pending_split_vertices;
    std::vector<uint32_t> flag_rows;
    for (const auto bank_row : accepted) {
        if (bank_row < t.bank_offset || bank_row - t.bank_offset >= t.indices.size() ||
            !t.structural(bank_row - t.bank_offset) || !active_tear_row(t.flags[bank_row - t.bank_offset])) {
            err = "Invalid GPU tear row";
            return false;
        }
        const auto row = bank_row - t.bank_offset;
        flag_rows.push_back(row);
        const auto q = t.indices[row];
        events.push_back({sizeof(XpbdTopologyEvent), XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN, e.id, bank_row,
                          epoch, broken, q.x, q.y, {}});
    }
    sort_unique(flag_rows);
    for (const auto row : flag_rows) {
        for (const auto side : t.support[row].axis) mesh.cut(side, added_sides);
    }
    for (const auto side : added_sides) {
        const auto& face = mesh.faces[side.face];
        touched.push_back(face[side.corner]);
        touched.push_back(face[(side.corner + 1) % 3]);
    }
    sort_unique(touched);
    FanSplit fan;
    auto cancel_plan = [&] {
        // Discard the GPU pending bits if allocation failed before publication.
        std::string rollback_error;
        for (const auto row : accepted) {
            if (!device_->upload_buffer(constraints_->flags, sizeof(uint32_t) * size_t(row),
                                        &t.flags[row - t.bank_offset], sizeof(uint32_t), rollback_error)) break;
        }
        return false;
    };
    if (split && !mesh.split(touched, old_count, fan)) {
        err = "Torn cloth exceeds uint32";
        return cancel_plan();
    }
    const uint32_t total = old_count + static_cast<uint32_t>(fan.parents.size());
    uint32_t base = old_base, capacity = e.particle_capacity;
    if (total > capacity) {
        if (old_base + capacity != particles_->count) base = particles_->count;
        if (!reserve_tear_particles(base, total, capacity, err)) return cancel_plan();
    }
    TearRenderUpdate render;
    if (!plan_tear_render(e, mesh, fan, render)) {
        err = "Split render map exceeds uint32";
        return cancel_plan();
    }
    const uint32_t render_total = e.render_count + static_cast<uint32_t>(render.parents.size());
    uint32_t render_base = e.render_offset, render_span = e.render_slot_capacity;
    if (render_total > render_span) {
        if (render_base + render_span != host_render_to_sim_.size()) {
            render_base = static_cast<uint32_t>(host_render_to_sim_.size());
        }
        if (render_base > max_pool_span || render_total > max_pool_span - render_base) {
            err = "Split render map exceeds capacity limit";
            return cancel_plan();
        }
        render_span = tear_span(render_base, render_total);
        if (!ensure_module_buffers(err, render_base + render_span)) return cancel_plan();
    }

    std::vector<uint32_t> dirty, changed_faces;
    for (const auto side : added_sides) {
        const auto& rows = t.face_rows[side.face];
        dirty.insert(dirty.end(), rows.begin(), rows.end());
    }
    for (const auto corner : fan.corners) {
        const auto f = static_cast<uint32_t>(corner / 3);
        if (!changed_faces.empty() && changed_faces.back() == f) continue;
        changed_faces.push_back(f);
        const auto& rows = t.face_rows[f];
        dirty.insert(dirty.end(), rows.begin(), rows.end());
    }
    for (const auto v : fan.sources) {
        // Unbound endpoints retain their original IDs. Duplicated vertices
        // can only be referenced by face-supported rows.
        if (v >= t.unsupported_rows.size()) continue;
        const auto& rows = t.unsupported_rows[v];
        dirty.insert(dirty.end(), rows.begin(), rows.end());
    }
    sort_unique(dirty);

    std::vector<std::pair<uint32_t, core::Uint4>> index_rows;
    const auto accepted_rows = flag_rows;
    for (const auto row : dirty) {
        if (!active_tear_row(t.flags[row]) || std::binary_search(accepted_rows.begin(), accepted_rows.end(), row)) continue;
        const auto& support = t.support[row];
        const auto v = endpoints(t.indices[row]);
        auto remapped = v;
        auto is_cut = [&](FaceSide side) { return mesh.is_cut(side); };
        bool dead = std::any_of(support.axis.begin(), support.axis.end(), is_cut) ||
                    std::any_of(support.extensions.begin(), support.extensions.end(), is_cut);
        for (unsigned k = 0; k < t.arity(row) && !dead; ++k) {
            const auto corner = support.corners[k];
            if (corner != SIZE_MAX) {
                remapped[k] = mesh.image(static_cast<uint32_t>(corner / 3), static_cast<unsigned>(corner % 3));
            } else {
                // Sewing has no face support. Release an ambiguous stitch when
                // its endpoint splits so it cannot join two unrelated fans.
                dead = (t.structural(row) && !fan.parents.empty()) ||
                       std::binary_search(fan.sources.begin(), fan.sources.end(), v[k]);
            }
        }
        if (dead) {
            flag_rows.push_back(row);
        } else if (remapped != v) {
            index_rows.push_back({row, {remapped[0], remapped[1], remapped[2], remapped[3]}});
        }
    }
    std::sort(flag_rows.begin(), flag_rows.end());
    auto lip_sources = t.lip_sources;
    for (const auto row : flag_rows) {
        const auto& support = t.support[row];
        if (row < t.row_offsets[ClothTearState::Sewing] && support.physical && !support.axis.empty()) {
            lip_sources.push_back(row);
        }
    }
    sort_unique(lip_sources);

    const bool vertices_split = !fan.parents.empty();
    const bool update_lips = split && !lip_sources.empty();
    const bool update_tethers = vertices_split && !e.tether_pin_weights.empty();
    const bool update_1ring = vertices_split && (e.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION);
    if (vertices_split) mesh.apply(fan);
    std::vector<uint32_t> ring_offsets, ring_ids;
    if (update_1ring && !plan_tear_self_1ring(e, mesh, base, total, flag_rows, ring_offsets, ring_ids, err)) {
        return cancel_plan();
    }

    uint32_t bank_end = constraints_->count;
    TearDistanceUpdate lips, tethers;
    if (update_lips) {
        // Each cut side is still part of a triangle. Keep one elastic row
        // for every distinct side, including a tip where both sides share IDs.
        std::vector<core::Float4> source_rest, source_props;
        if (!read_rows(*device_, constraints_->rest_state, e.stretch.offset, e.stretch.count, source_rest, err) ||
            !read_rows(*device_, constraints_->compliance_damping_limit, e.stretch.offset, e.stretch.count,
                       source_props, err)) return cancel_plan();
        std::vector<std::pair<Edge, uint32_t>> sides;
        for (const auto row : lip_sources) {
            for (auto side : t.support[row].axis) {
                const auto a = mesh.image(side.face, side.corner);
                const auto b = mesh.image(side.face, (side.corner + 1) % 3);
                sides.emplace_back(edge(a, b), row);
            }
        }
        std::sort(sides.begin(), sides.end());
        std::vector<TearDistanceRow> rows;
        rows.reserve(sides.size());
        Edge previous{UINT32_MAX, UINT32_MAX};
        for (const auto& [side, row] : sides) {
            if (side == previous) continue;
            previous = side;
            rows.push_back({{side.first, side.second, 0, 0}, source_rest[row], source_props[row]});
        }
        if (!lips.plan(rows, e.tear_lips, core::XPBD_CONSTRAINT_ACTIVE, base, total, bank_end, err)) {
            return cancel_plan();
        }
    }
    std::vector<core::Float4> rest_points;
    std::vector<float> pin_weights;
    if (update_tethers) {
        rest_points = e.rest_points;
        pin_weights = e.tether_pin_weights;
        rest_points.reserve(total);
        pin_weights.reserve(total);
        for (const auto parent : fan.parents) {
            rest_points.push_back(e.rest_points[parent]);
            pin_weights.push_back(e.tether_pin_weights[parent]);
        }
        std::vector<int> anchors;
        std::vector<float> distances;
        rebuild_tethers(mesh, rest_points, pin_weights, anchors, distances);
        std::vector<TearDistanceRow> rows;
        const core::Float4 props{std::max(1e-8f, 1.0f - e.tether_stiffness), 0, 0, 0};
        for (uint32_t i = 0; i < total; ++i) {
            if (anchors[i] < 0 || static_cast<uint32_t>(anchors[i]) == i || distances[i] >= 1e20f) continue;
            rows.push_back({{i, static_cast<uint32_t>(anchors[i]), 0, 0},
                            {distances[i] * e.tether_max_scale, 0, 0, 0}, props});
        }
        if (!tethers.plan(rows, e.lra, core::XPBD_CONSTRAINT_ACTIVE | core::XPBD_CONSTRAINT_TENSION_ONLY,
                          base, total, bank_end, err)) return cancel_plan();
    }
    if (!constraints_->ensure_capacity(*device_, bank_end, err)) return cancel_plan();

    TearUpload patches;
    if (update_lips) lips.append(patches, *constraints_);
    if (update_tethers) tethers.append(patches, *constraints_);
    auto patch_indices = [&](uint32_t row, core::Uint4 indices) {
        patches.append(constraints_->indices, t.bank_offset + row, offset_indices(indices, t.arity(row), base));
    };
    if (base != old_base) {
        auto changed = index_rows.begin();
        for (uint32_t row = 0; row < t.indices.size(); ++row) {
            if (changed != index_rows.end() && changed->first == row) {
                patch_indices(row, changed->second);
                ++changed;
            } else if (active_tear_row(t.flags[row]) && !std::binary_search(flag_rows.begin(), flag_rows.end(), row)) {
                patch_indices(row, t.indices[row]);
            }
        }
    } else {
        for (const auto& [row, indices] : index_rows) patch_indices(row, indices);
    }
    for (auto row : flag_rows) {
        patches.append(constraints_->flags, t.bank_offset + row, t.flags[row] | broken);
        patches.append(constraints_->lambdas, t.bank_offset + row, 0.0f);
    }
    for (const auto& [row, indices] : index_rows) patches.append(constraints_->lambdas, t.bank_offset + row, 0.0f);

    if (base != old_base) {
        changed_faces.resize(e.triangle_count);
        std::iota(changed_faces.begin(), changed_faces.end(), 0u);
    }
    std::vector<core::Uint4> triangle_rows;
    triangle_rows.reserve(changed_faces.size());
    for (const auto f : changed_faces) {
        triangle_rows.push_back({base + mesh.image(f, 0), base + mesh.image(f, 1), base + mesh.image(f, 2), e.id});
        patches.append(triangle_indices_, e.triangle_offset + f, triangle_rows.back());
    }
    const bool full_render_map = base != old_base || render_base != e.render_offset;
    std::vector<uint32_t> new_render_map;
    if (full_render_map) {
        new_render_map.resize(render_total);
        for (uint32_t r = 0; r < e.render_count; ++r) {
            new_render_map[r] = base + (host_render_to_sim_[e.render_offset + r] - old_base);
        }
        for (const auto& [r, sim] : render.map_rows) new_render_map[r] = base + sim;
        patches.append_rows<uint32_t>(render_to_sim_, render_base, new_render_map);
    } else {
        for (const auto& [r, sim] : render.map_rows) patches.append(render_to_sim_, render_base + r, base + sim);
    }
    auto render_sim = [&](uint32_t r) {
        if (full_render_map) return new_render_map[r];
        const auto row = std::lower_bound(render.map_rows.begin(), render.map_rows.end(), r,
                                          [](const auto& pair, uint32_t id) { return pair.first < id; });
        if (row != render.map_rows.end() && row->first == r) return base + row->second;
        return r < e.render_count ? host_render_to_sim_[e.render_offset + r] : UINT32_MAX;
    };
    auto render_corner = render.corner_rows.begin();
    for (const auto f : changed_faces) {
        for (unsigned k = 0; k < 3; ++k) {
            uint32_t r = e.render_faces[f][k];
            if (render_corner != render.corner_rows.end() && render_corner->first == 3ull * f + k) {
                r = render_corner->second;
                ++render_corner;
            }
            if (r >= render_total || render_sim(r) != base + mesh.image(f, k)) {
                err = "Cloth tear produced unmatched render and simulation corners";
                return cancel_plan();
            }
        }
    }
    // Reserve publication storage before issuing GPU writes.
    if (vertices_split) {
        host_render_to_sim_.reserve(size_t(render_base) + render_span);
        if (update_1ring || base != old_base) host_1ring_offsets_.reserve(size_t(base) + total + 1);
        if (update_1ring) host_1ring_ids_.reserve(host_1ring_ids_.size() + ring_ids.size());
        t.render_corners.resize(render_total);
        std::vector<size_t> corner_counts(render.parents.size());
        for (const auto& row : render.corner_rows) ++corner_counts[row.second - e.render_count];
        for (size_t i = 0; i < corner_counts.size(); ++i) {
            t.render_corners[e.render_count + i].reserve(corner_counts[i]);
        }
        events.reserve(events.size() + fan.parents.size());
    }
    if (!patches.empty() || vertices_split) {
        // Clone pos.w (base inverse mass) as well as the coordinates. Copy
        // previous, predicted, and velocity together so a split adds no impulse.
        // The source ranges are disjoint from the appended or relocated span.
        const auto particle_copies = tear_copy_runs(old_base, base, old_count, fan.parents);
        if (!patches.upload(*device_, tear_upload_, err) || !batch_->begin(err)) return cancel_plan();
        batch_->barrier();
        auto record = [&] {
            if (!patches.record(*batch_, tear_upload_, err)) return false;
            for (auto b : {particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel,
                           particles_->ext_force, particles_->pin_target, vertex_maps_}) {
                if (!copy_tear_runs(*batch_, b, sizeof(core::Float4), particle_copies, err)) return false;
            }
            if (!copy_tear_runs(*batch_, particles_->meta, sizeof(core::Uint4), particle_copies, err) ||
                (particles_->has_wetness_storage &&
                 !copy_tear_runs(*batch_, particles_->wetness, sizeof(float), particle_copies, err)) ||
                (particles_->has_fluid_storage &&
                 !copy_tear_runs(*batch_, particles_->active, sizeof(uint32_t), particle_copies, err))) return false;
            if (base != old_base) {
                batch_->barrier(); // finish reading the old rows before retiring them
                if (!batch_->fill_zero(particles_->meta, sizeof(core::Uint4) * old_base,
                                       sizeof(core::Uint4) * old_count, err) ||
                    (particles_->has_fluid_storage &&
                     !batch_->fill_zero(particles_->active, sizeof(uint32_t) * old_base,
                                        sizeof(uint32_t) * old_count, err))) return false;
            }
            batch_->barrier();
            return true;
        };
        if (!record()) {
            std::string cleanup_error;
            batch_->submit_and_wait(cleanup_error);
            return false;
        }
        if (!batch_->submit_and_wait(err)) return false;
    }

    // Publish only after the new particle and constraint rows are ready.
    t.mesh = std::move(mesh);
    if (split) t.pending_split_vertices.clear();
    else t.pending_split_vertices = std::move(touched);
    t.lip_sources = std::move(lip_sources);
    for (const auto& [row, indices] : index_rows) t.indices[row] = indices;
    for (const auto row : flag_rows) t.flags[row] |= broken;
    if (update_lips) e.tear_lips = std::move(lips.range);
    if (update_tethers) {
        e.rest_points = std::move(rest_points);
        e.tether_pin_weights = std::move(pin_weights);
        e.lra = std::move(tethers.range);
    }
    constraints_->count = bank_end;
    for (size_t i = 0; i < changed_faces.size(); ++i) host_triangles_[e.triangle_offset + changed_faces[i]] = triangle_rows[i];
    if (vertices_split) {
        if (base != old_base) replace_self_1ring(old_base, old_count, {}, {});
        if (update_1ring) replace_self_1ring(base, total, ring_offsets, ring_ids);
        if (render_base + render_span > host_render_to_sim_.size()) {
            host_render_to_sim_.resize(size_t(render_base) + render_span);
        }
        if (full_render_map) {
            std::copy(new_render_map.begin(), new_render_map.end(), host_render_to_sim_.begin() + render_base);
        } else {
            for (const auto& [r, sim] : render.map_rows) host_render_to_sim_[render_base + r] = base + sim;
        }
        publish_tear_render(e, render, render_total);
        e.render_offset = render_base;
        e.render_count = render_total;
        e.render_slot_capacity = render_span;
        e.particle_offset = base;
        e.particle_count = total;
        e.particle_capacity = capacity;
        particles_->count = std::max(particles_->count, base + capacity);
        for (uint32_t i = old_count; i < total; ++i) {
            events.push_back({sizeof(XpbdTopologyEvent), XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT, e.id, UINT32_MAX,
                              epoch, 0, fan.parents[i - old_count], i, {}});
        }
        e.split_count += total - old_count;
    }
    if (split) {
        e.volume.count = 0;
        e.pressure = 0; // A torn shell is no longer a sealed pressure vessel.
    }
    // Splitting only replaces a vertex by disjoint subsets of its old
    // incidences. If two rows shared an endpoint after splitting, they
    // already shared its parent before it. Existing graph colors stay valid.
    e.broken_count += static_cast<uint32_t>(flag_rows.size());
    e.events = std::move(events);
    return true;
}

bool ClothHairModule::on_frame_post_submit(WorldContext& ctx) {
    for (auto id : entity_order_) {
        auto& e = entities_.at(id);
        e.prev_pin_quat = e.curr_pin_quat;
        const bool resume_split = e.tear && split_enabled(e.plastic) && !e.tear->pending_split_vertices.empty();
        if (!e.tear_budget && !resume_split) continue;
        auto& err = *ctx.error;
        std::array<uint32_t, 2> header{};
        if (e.tear_budget && !device_->download_buffer(constraints_->flags, sizeof(uint32_t) * size_t(e.scratch),
                                                       header.data(), sizeof(header), err)) return false;
        const auto n = header[0];
        if (!n && !resume_split) continue;
        if (n > e.tear_budget || header[1] > n || ctx.topology_epoch == UINT64_MAX) {
            err = "Tear counter or topology epoch out of range";
            return false;
        }
        std::vector<uint32_t> rows;
        if (!core::assert_no_active_mappings(*device_, "cloth topology publication", err) ||
            (n && !read_rows(*device_, constraints_->flags, e.scratch + 2, n, rows, err)) ||
            !apply_tears(e, rows, ctx.topology_epoch + 1, err)) return false;

        // Readback must use the published map immediately on the tear frame.
        // Gather from the actual simulation slots, including changed mappings
        // of existing render vertices and welded copies that never needed a new ID.
        if (!batch_->begin(err)) return false;
        batch_->barrier();
        const bool recorded = batch_->fill_zero(residual_sim_, sizeof(uint32_t) * size_t(e.particle_offset),
                                                sizeof(uint32_t) * size_t(e.particle_count), err);
        if (recorded) batch_->barrier();
        if (!recorded || !dispatch_render(e, make_params(e, ctx), err)) {
            std::string ignored;
            batch_->submit_and_wait(ignored);
            return false;
        }
        batch_->barrier();
        if (!batch_->submit_and_wait(err)) return false;
        e.epoch = ++ctx.topology_epoch;
    }
    return true;
}

XpbdStatus ClothHairModule::get_entity_topology_info(XpbdEntityId id, XpbdTopologyInfo& info,
                                                     std::string& err) const {
    auto it = entities_.find(id);
    if (it == entities_.end() || it->second.kind != XPBD_ENTITY_CLOTH) {
        err = "Expected cloth entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (info.struct_size != sizeof(info)) {
        err = "Invalid topology info size";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    const auto& e = it->second;
    info = {sizeof(info),
            e.plastic.flags,
            id,
            0,
            e.epoch,
            uint32_t(e.events.size()),
            e.broken_count,
            e.render_count,
            uint32_t(e.render_faces.size()),
            e.split_count,
            {}};
    return XPBD_STATUS_OK;
}
XpbdStatus ClothHairModule::copy_entity_topology(XpbdEntityId id, uint32_t* tris, uint32_t nt, uint32_t* map,
                                                 uint32_t nv, std::string& err) const {
    auto it = entities_.find(id);
    if (it == entities_.end() || it->second.kind != XPBD_ENTITY_CLOTH) {
        err = "Expected cloth entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    const auto& e = it->second;
    if (nt < e.render_faces.size() || nv < e.render_count || (!tris && !e.render_faces.empty()) ||
        (!map && e.render_count)) {
        err = "Insufficient topology output span";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    for (auto t : e.render_faces) {
        std::copy(t.begin(), t.end(), tris);
        tris += 3;
    }
    for (uint32_t i = 0; i < e.render_count; ++i) {
        map[i] = host_render_to_sim_[e.render_offset + i] - e.particle_offset;
    }
    return XPBD_STATUS_OK;
}
XpbdStatus ClothHairModule::copy_entity_topology_events(XpbdEntityId id, XpbdTopologyEvent* events, uint32_t cap,
                                                        uint32_t* count, std::string& err) const {
    auto it = entities_.find(id);
    if (it == entities_.end() || it->second.kind != XPBD_ENTITY_CLOTH) {
        err = "Expected cloth entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    const auto& src = it->second.events;
    if (!count || cap < src.size() || (!events && !src.empty())) {
        err = "Insufficient event output span";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (!src.empty()) {
        std::copy(src.begin(), src.end(), events);
    }
    *count = uint32_t(src.size());
    return XPBD_STATUS_OK;
}

bool ClothHairModule::map_buffer(
    XpbdEntityId id,
    XpbdBufferSemantic semantic,
    rhi::RhiBuffer& out_buffer,
    size_t& out_offset,
    size_t& out_bytes,
    uint32_t& out_stride,
    std::string& err
) const {
    auto it = entities_.find(id);
    if (it == entities_.end()) {
        err = "Invalid Cloth/Hair entity handle";
        return false;
    }
    const ClothHairEntityState& e = it->second;
    out_offset = static_cast<size_t>(e.render_offset);
    if (semantic == XPBD_BUFFER_ROD_ORIENTATIONS && e.rods_enabled) {
        out_buffer = rods_->orientations;
        out_offset = 16ull * e.rod_offset;
        out_bytes = 16ull * e.rod_count;
        out_stride = 16;
        return true;
    }
    out_bytes = static_cast<size_t>(e.render_count);
    if (semantic == XPBD_BUFFER_RENDER_POS) {
        out_buffer = render_positions_;
        out_offset *= sizeof(core::Float4);
        out_bytes *= sizeof(core::Float4);
        out_stride = sizeof(core::Float4);
        return true;
    }
    if (semantic == XPBD_BUFFER_RESIDUAL_ERROR) {
        out_buffer = residual_error_;
        out_offset *= sizeof(float);
        out_bytes *= sizeof(float);
        out_stride = sizeof(float);
        return true;
    }
    err = "Requested semantic is not owned by Cloth/Hair module";
    return false;
}

bool ClothHairModule::remove_entity(XpbdEntityId id) {
    auto it = entities_.find(id);
    if (it == entities_.end()) return false;
    const auto& e = it->second;
    retired_particles_.push_back({e.particle_offset, e.particle_count});
    replace_self_1ring(e.particle_offset, e.particle_count, {}, {});
    entities_.erase(it);
    entity_order_.erase(std::remove(entity_order_.begin(), entity_order_.end(), id), entity_order_.end());
    return true;
}

} // namespace xpbd::modules
