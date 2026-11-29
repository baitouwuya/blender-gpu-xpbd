// SPDX-License-Identifier: GPL-2.0-or-later

#include "cloth_hair_module.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

namespace xpbd::modules {
namespace {

constexpr uint32_t KERNEL_CLOTH_HAIR_PREDICT = 3u;
constexpr uint32_t KERNEL_CLOTH_HAIR_CLEAR_FORCE = 4u;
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

uint32_t shader_force_kind(XpbdForceFieldType type) {
    switch (type) {
        case XPBD_FORCE_DIRECTIONAL: return 1u; // Wind
        case XPBD_FORCE_POINT: return 2u;       // Force
        case XPBD_FORCE_VORTEX: return 3u;
        case XPBD_FORCE_TURBULENCE: return 4u;
        case XPBD_FORCE_HARMONIC: return 5u;
        case XPBD_FORCE_GRAVITY: return 2u;     // ABI gravity maps to a directional force.
        default: return 0u;
    }
}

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
    for (uint32_t i = 0; i < out.topology.num_sim_verts; ++i) {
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
    if (predicted_snapshot_.valid()) device_->destroy_buffer(predicted_snapshot_);
}

bool ClothHairModule::on_register(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.device || !ctx.batch || !ctx.particles || !ctx.constraints) {
        err = "cloth_hair module requires device, command batch, particle pool and constraint bank";
        return false;
    }
    device_ = ctx.device;
    batch_ = ctx.batch;
    particles_ = ctx.particles;
    constraints_ = ctx.constraints;
    force_field_pool_ = ctx.force_field_pool;
    shared_bvh_ = ctx.shared_bvh;
    return true;
}

bool ClothHairModule::ensure_self_hash_buffers(std::string& err) {
    const uint32_t required_particles = particles_->capacity;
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

    if (!particles_ok && !core::grow_gpu_buffer(
            *device_, predicted_snapshot_, 0, particles_->pred_pos.byte_size, "ClothHair.predicted_snapshot", err)) {
        return false;
    }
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

bool ClothHairModule::validate_1ring_capacity(size_t added_ids, std::string& err) const {
    // Topology preparation can reject admission before the world appends particles.
    constexpr size_t max_ids = std::numeric_limits<uint32_t>::max();
    if (added_ids > max_ids - host_1ring_ids_.size()) {
        err = "Aggregate self-collision adjacency exceeds 32-bit CSR offsets";
        return false;
    }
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
    // Make constraint writes visible to the copy, then publish the copied positions to compute.
    batch_->barrier();
    const size_t snapshot_bytes = static_cast<size_t>(particles_->count) * sizeof(core::Float4);
    if (!batch_->copy_buffer(particles_->pred_pos, 0, predicted_snapshot_, 0, snapshot_bytes, err)) {
        return false;
    }
    batch_->barrier();

    SelfHashParamsHost p{};
    p.particle_count = particles_->count;
    p.table_mask = self_hash_table_size_ - 1u;
    p.inv_cell_size = self_hash_inv_cell_size_;

    const rhi::RhiPipeline* clear = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_CLEAR);
    const rhi::RhiBuffer clear_buffers[4] = {self_hash_counts_, self_hash_offsets_, self_hash_heads_, self_hash_keys_};
    if (!clear || !batch_->dispatch(*clear, std::max(p.particle_count, self_hash_table_size_), clear_buffers, 4u, &p, sizeof(p), err)) return false;
    batch_->barrier();

    const rhi::RhiPipeline* count = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SELF_HASH_COUNT);
    const rhi::RhiBuffer count_buffers[4] = {predicted_snapshot_, particles_->meta, self_hash_keys_, self_hash_counts_};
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
    if (!validate_1ring_capacity(out.topology.sc_1ring_ids.size(), err)) return false;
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
    if (!validate_1ring_capacity(out.topology.sc_1ring_ids.size(), err)) return false;
    out.render_vertex_count = desc.point_count;
    out.render_positions.assign(desc.positions_xyz, desc.positions_xyz + static_cast<size_t>(desc.point_count) * 3u);
    out.sim_velocities.assign(static_cast<size_t>(out.topology.num_sim_verts) * 3u, 0.0f);
    out.vertex_maps.assign(static_cast<size_t>(out.topology.num_sim_verts), core::Float4{1.0f, 1.0f, 1.0f, 1.0f});
    out.sim_triangles.reserve(out.topology.sim_tris.size());
    for (int index : out.topology.sim_tris) out.sim_triangles.push_back(static_cast<uint32_t>(index));
    out.has_topology = true;
    fill_sim_velocities(out, desc.velocities_xyz);
    apply_weight_maps(out, nullptr, &desc);
    if (!desc.pin_weights && desc.root_stiffness > 0.0f && !out.topology.sim_pin.empty()) {
        out.topology.sim_pin[0] = std::clamp(desc.root_stiffness, 0.0f, 1.0f);
    }
    return true;
}

bool ClothHairModule::ensure_module_buffers(std::string& err) {
    if (!device_) return false;
    const uint32_t old_render_capacity = render_capacity_;
    const uint32_t map_required = std::max(static_cast<uint32_t>(host_vertex_maps_.size()), particles_ ? particles_->capacity : 0u);
    const uint32_t particle_capacity = particles_ ? particles_->capacity : 0u;
    if (!grow_array_buffer<core::Uint4>(*device_, triangle_indices_, triangle_capacity_, static_cast<uint32_t>(host_triangles_.size()), triangle_capacity_, "ClothHair.triangle_indices", err) ||
        !grow_array_buffer<core::Float4>(*device_, vertex_maps_, map_capacity_, map_required, map_capacity_, "ClothHair.vertex_maps", err) ||
        !grow_array_buffer<uint32_t>(*device_, render_to_sim_, render_capacity_, static_cast<uint32_t>(host_render_to_sim_.size()), static_cast<uint32_t>(host_render_to_sim_.size()), "ClothHair.render_to_sim", err) ||
        !grow_array_buffer<uint32_t>(*device_, residual_sim_, residual_sim_capacity_, particle_capacity, particle_capacity, "ClothHair.residual_sim", err) ||
        !grow_array_buffer<uint32_t>(*device_, volume_gradient_, volume_gradient_capacity_, particle_capacity * 3u, particle_capacity * 3u, "ClothHair.volume_gradient", err)) {
        return false;
    }
    // render_capacity_ is shared by render_to_sim, render_positions and residual_error.
    const uint32_t render_count = static_cast<uint32_t>(host_render_to_sim_.size());
    if (!render_positions_.valid() || render_positions_.byte_size < static_cast<size_t>(std::max(1u, render_capacity_)) * sizeof(core::Float4)) {
        if (!core::grow_gpu_buffer(*device_, render_positions_, static_cast<size_t>(old_render_capacity) * sizeof(core::Float4), static_cast<size_t>(std::max(1u, render_capacity_)) * sizeof(core::Float4), "ClothHair.render_positions", err)) return false;
    }
    if (!residual_error_.valid() || residual_error_.byte_size < static_cast<size_t>(std::max(1u, render_capacity_)) * sizeof(float)) {
        if (!core::grow_gpu_buffer(*device_, residual_error_, static_cast<size_t>(old_render_capacity) * sizeof(float), static_cast<size_t>(std::max(1u, render_capacity_)) * sizeof(float), "ClothHair.residual_error", err)) return false;
    }
    if (!volume_accum_.valid() &&
        !core::grow_gpu_buffer(*device_, volume_accum_, 0, 2u * sizeof(uint32_t), "ClothHair.volume_accum", err)) return false;
    if (!volume_lambda_snapshot_.valid() &&
        !core::grow_gpu_buffer(*device_, volume_lambda_snapshot_, 0, sizeof(float), "ClothHair.volume_lambda_snapshot", err)) return false;
    (void)render_count;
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
    out.count = static_cast<uint32_t>(indices.size());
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
    state.render_offset = static_cast<uint32_t>(host_render_to_sim_.size());
    state.render_count = prepared.render_vertex_count;
    state.triangle_offset = static_cast<uint32_t>(host_triangles_.size());
    state.triangle_count = static_cast<uint32_t>(prepared.sim_triangles.size() / 3u);
    state.phase_mask = kind == XPBD_ENTITY_HAIR ? XPBD_PHASE_HAIR : XPBD_PHASE_CLOTH;
    if (cloth_desc) {
        state.flags = cloth_desc->flags;
        state.compliance = cloth_desc->stretch_compliance;
        state.bend_compliance = cloth_desc->bend_compliance;
        state.sew_compliance = cloth_desc->sew_compliance;
        state.pin_compliance = cloth_desc->pin_compliance;
        state.damping = cloth_desc->constraint_damping;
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
        state.bend_compliance = 1e-4f;
        state.damping = hair_desc->constraint_damping;
        state.friction = hair_desc->friction;
        state.thickness = hair_desc->thickness > 0.0f ? hair_desc->thickness : 0.001f;
        if (hair_desc->self_collision_radius > 0.0f) state.thickness = hair_desc->self_collision_radius;
        state.tether_max_scale = hair_desc->tether_max_scale > 0.0f ? hair_desc->tether_max_scale : 1.0f;
        state.tether_stiffness = std::max(hair_desc->tether_stiffness, hair_desc->shape_retention);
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
    for (size_t k = 0; k < prepared.topology.stretch_set.pairs.size() / 2u; ++k) {
        const int u = prepared.topology.stretch_set.pairs[k * 2u + 0u];
        const int v = prepared.topology.stretch_set.pairs[k * 2u + 1u];
        const float compliance = state.compliance * 0.5f * (map_for(u).x + map_for(v).x);
        stretch_indices.push_back(core::Uint4{particle_offset + static_cast<uint32_t>(u), particle_offset + static_cast<uint32_t>(v), 0u, 0u});
        stretch_rest.push_back(core::Float4{prepared.topology.stretch_set.rest_lengths[k], 0, 0, 0});
        stretch_props.push_back(core::Float4{compliance, state.damping, 0, 0});
        stretch_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    for (size_t k = 0; k < prepared.topology.sew_set.pairs.size() / 2u; ++k) {
        const int u = prepared.topology.sew_set.pairs[k * 2u + 0u];
        const int v = prepared.topology.sew_set.pairs[k * 2u + 1u];
        sewing_indices.push_back(core::Uint4{particle_offset + static_cast<uint32_t>(u), particle_offset + static_cast<uint32_t>(v), 0u, 0u});
        sewing_rest.push_back(core::Float4{prepared.topology.sew_set.rest_lengths[k], 0, 0, 0});
        sewing_props.push_back(core::Float4{state.sew_compliance, state.damping, 0, 0});
        sewing_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    for (size_t k = 0; k < prepared.topology.bend_set.quads.size() / 4u; ++k) {
        const int* q = prepared.topology.bend_set.quads.data() + k * 4u;
        const float* rest = prepared.topology.bend_set.rest_info.data() + k * 2u;
        bend_indices.push_back(core::Uint4{
            particle_offset + static_cast<uint32_t>(q[0]), particle_offset + static_cast<uint32_t>(q[1]),
            particle_offset + static_cast<uint32_t>(q[2]), particle_offset + static_cast<uint32_t>(q[3])});
        bend_rest.push_back(core::Float4{rest[0], rest[1], 0, 0});
        const float mult = k < prepared.topology.bend_set.base_comp_mult.size() ? prepared.topology.bend_set.base_comp_mult[k] : 1.0f;
        bend_props.push_back(core::Float4{state.bend_compliance * mult, state.damping, 0, 0});
        bend_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE);
    }
    if (state.tether_stiffness > 0.0f) {
        for (uint32_t i = 0; i < prepared.topology.tether_anchor.size(); ++i) {
            const int anchor = prepared.topology.tether_anchor[i];
            if (anchor < 0 || anchor == static_cast<int>(i) || prepared.topology.tether_dist[i] >= 1e20f) continue;
            lra_indices.push_back(core::Uint4{particle_offset + i, particle_offset + static_cast<uint32_t>(anchor), 0u, 0u});
            lra_rest.push_back(core::Float4{prepared.topology.tether_dist[i], 0, 0, 0});
            lra_props.push_back(core::Float4{std::max(1e-8f, 1.0f - state.tether_stiffness), 0, 0, 0});
            lra_flags.push_back(core::XPBD_CONSTRAINT_ACTIVE | core::XPBD_CONSTRAINT_TENSION_ONLY);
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
    if (!prepared.sim_velocities.empty()) {
        std::vector<core::Float4> velocity_pack(state.particle_count);
        for (uint32_t i = 0; i < state.particle_count; ++i) {
            velocity_pack[i] = core::Float4{
                prepared.sim_velocities[i * 3u + 0u], prepared.sim_velocities[i * 3u + 1u], prepared.sim_velocities[i * 3u + 2u], 0.0f};
        }
        if (!device_->upload_buffer(particles_->vel, static_cast<size_t>(particle_offset) * sizeof(core::Float4), velocity_pack.data(), velocity_pack.size() * sizeof(core::Float4), err)) return false;
    }
    state.stretch.color_offsets.assign(prepared.topology.stretch_set.color_offsets.begin(), prepared.topology.stretch_set.color_offsets.end());
    state.sewing.color_offsets.assign(prepared.topology.sew_set.color_offsets.begin(), prepared.topology.sew_set.color_offsets.end());
    state.bend.color_offsets.assign(prepared.topology.bend_set.color_offsets.begin(), prepared.topology.bend_set.color_offsets.end());
    if (state.stretch.color_offsets.empty() && state.stretch.count > 0) state.stretch.color_offsets = {0u, state.stretch.count};
    if (state.sewing.color_offsets.empty() && state.sewing.count > 0) state.sewing.color_offsets = {0u, state.sewing.count};
    if (state.bend.color_offsets.empty() && state.bend.count > 0) state.bend.color_offsets = {0u, state.bend.count};
    const uint32_t base = static_cast<uint32_t>(host_1ring_ids_.size());
    host_1ring_offsets_.resize(static_cast<size_t>(particle_offset) + 1, base);
    for (size_t i = 1; i < topo.sc_1ring_offsets.size(); ++i) host_1ring_offsets_.push_back(base + topo.sc_1ring_offsets[i]);
    for (uint32_t neighbor : topo.sc_1ring_ids) host_1ring_ids_.push_back(particle_offset + neighbor);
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
        meta.push_back(core::Uint4{shader_force_kind(field.type), mask, 0u, 0u});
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
    p.damping = entity.damping;
    p.friction = entity.friction;
    p.thickness = entity.thickness;
    p.ground_z = entity.ground_z;
    p.ground_friction = entity.ground_friction;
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
    // Removing an entity does not compact ParticlePool. Retire its phase before
    // any module hashes the pool again (including when the last cloth was removed).
    for (const auto& range : retired_particles_) {
        if (!device_->zero_buffer(particles_->meta, static_cast<size_t>(range.offset) * sizeof(core::Uint4),
                static_cast<size_t>(range.count) * sizeof(core::Uint4), err)) return false;
    }
    retired_particles_.clear();
    if (entity_order_.empty()) return true;
    if (!ensure_module_buffers(err)) return false;
    float max_self_collision_thickness = 0.0f;
    for (const auto& [id, entity] : entities_) {
        if ((entity.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION) != 0u) {
            max_self_collision_thickness = std::max(max_self_collision_thickness, std::max(0.001f, entity.thickness));
        }
    }
    if (max_self_collision_thickness > 0.0f) {
        self_hash_inv_cell_size_ = 1.0f / (max_self_collision_thickness * 2.0f);
        if (!upload_self_1ring(err) || !ensure_self_hash_buffers(err)) return false;
    }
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
        const rhi::RhiBuffer buffers[9] = {
            particles_->pos, particles_->pred_pos, particles_->vel, particles_->ext_force, particles_->meta,
            particles_->pin_target, field_data, field_meta, vertex_maps_,
        };
        if (!dispatch_entity(e, predict, p, buffers, 9u, e.particle_count, err)) return false;
    }
    batch_->barrier();
    return true;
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
        p.damping = entity.damping;
        p.thickness = entity.thickness;
        p.tether_max_scale = entity.tether_max_scale;
        p.tether_stiffness = entity.tether_stiffness;
        const rhi::RhiBuffer buffers[7] = {
            particles_->pred_pos, constraints_->indices, constraints_->rest_state,
            constraints_->compliance_damping_limit, constraints_->flags, constraints_->lambdas, particles_->pin_target,
        };
        if (!dispatch_entity(entity, pipeline, p, buffers, 7u, p.constraint_count, err)) return false;
        batch_->barrier();
    }
    (void)iter;
    return true;
}

bool ClothHairModule::on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) {
    bool has_self_collision = false;
    for (XpbdEntityId id : entity_order_) {
        const ClothHairEntityState& e = entities_.at(id);
        has_self_collision |= (e.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION) != 0u;
        if (!solve_range(e, e.stretch, iter, false, ctx.substep_dt, err) ||
            !solve_range(e, e.sewing, iter, false, ctx.substep_dt, err) ||
            !solve_range(e, e.lra, iter, false, ctx.substep_dt, err) ||
            !solve_range(e, e.bend, iter, true, ctx.substep_dt, err)) return false;
        const rhi::RhiPipeline* pins = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SOLVE_PINS_LRA);
        ClothHairParamsHost p = make_params(e, ctx);
        const rhi::RhiBuffer pin_buffers[7] = {
            particles_->pred_pos, constraints_->indices, constraints_->rest_state,
            constraints_->compliance_damping_limit, constraints_->flags, constraints_->lambdas, particles_->pin_target,
        };
        if (!dispatch_entity(e, pins, p, pin_buffers, 7u, e.particle_count, err)) return false;
        batch_->barrier();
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
    }

    // All cloth/hair constraints must finish before any entity samples the shared snapshot.
    const bool solve_self_collision = has_self_collision &&
        ctx.substep_index % std::max<uint32_t>(1u, ctx.self_collision_interval) == 0u;
    if (solve_self_collision && !build_self_hash(ctx, err)) return false;

    const bool has_bvh = shared_bvh_ && shared_bvh_->node_count() > 0u;
    for (XpbdEntityId id : entity_order_) {
        const ClothHairEntityState& e = entities_.at(id);
        if (solve_self_collision && (e.flags & XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION) != 0u) {
            const rhi::RhiPipeline* self_collision = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SOLVE_SELF_COLLISION);
            SelfCollisionParamsHost self_params{};
            self_params.particle_offset = e.particle_offset;
            self_params.particle_count = e.particle_count;
            self_params.table_mask = self_hash_table_size_ - 1u;
            self_params.inv_cell_size = self_hash_inv_cell_size_;
            self_params.thickness = std::max(0.001f, e.thickness);
            self_params.dt = ctx.substep_dt;
            const rhi::RhiBuffer self_buffers[7] = {
                particles_->pred_pos, particles_->meta, self_hash_indices_, self_hash_offsets_,
                self_1ring_offsets_, self_1ring_ids_, predicted_snapshot_,
            };
            if (!self_collision || !batch_->dispatch(*self_collision, e.particle_count, self_buffers, 7u, &self_params, sizeof(self_params), err)) return false;
            batch_->barrier();
        }
        const bool need_collision = (e.flags & XPBD_CLOTH_FLAG_ENABLE_GROUND) != 0u ||
            (has_bvh && (e.flags & XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION) != 0u);
        if (need_collision) {
            const ClothHairParamsHost p = make_params(e, ctx);
            const bool ground_only = !has_bvh;
            const rhi::RhiPipeline* collision = ctx.device->get_pipeline(
                ground_only ? KERNEL_CLOTH_HAIR_SOLVE_COLLISION_GROUND : KERNEL_CLOTH_HAIR_SOLVE_COLLISION);
            if (ground_only) {
                const rhi::RhiBuffer ground_buffers[1] = {particles_->pred_pos};
                if (!dispatch_entity(e, collision, p, ground_buffers, 1u, e.particle_count, err)) return false;
                continue;
            }
            const rhi::RhiBuffer collision_buffers[14] = {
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
            };
            if (!dispatch_entity(e, collision, p, collision_buffers, 14u, e.particle_count, err)) return false;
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

bool ClothHairModule::on_frame_finish(XpbdModuleContext& ctx, std::string& err) {
    const rhi::RhiPipeline* residual = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_RESIDUAL);
    const rhi::RhiPipeline* scatter = ctx.device->get_pipeline(KERNEL_CLOTH_HAIR_SCATTER);
    const rhi::RhiBuffer post_buffers[10] = {
        particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel,
        render_to_sim_, render_positions_, residual_error_, constraints_->indices, constraints_->rest_state, residual_sim_,
    };
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        const ClothHairEntityState& e = it->second;
        ClothHairParamsHost p = make_params(e, ctx);
        if (!dispatch_entity(e, residual, p, post_buffers, 10u, e.stretch.count, err)) return false;
    }
    batch_->barrier();
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        const ClothHairEntityState& e = it->second;
        ClothHairParamsHost p = make_params(e, ctx);
        if (!dispatch_entity(e, scatter, p, post_buffers, 10u, e.render_count, err)) return false;
    }
    batch_->barrier();
    return true;
}

bool ClothHairModule::has_entity(XpbdEntityId id) const {
    return entities_.find(id) != entities_.end();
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
    const size_t first = it->second.particle_offset, end = first + it->second.particle_count;
    retired_particles_.push_back({it->second.particle_offset, it->second.particle_count});
    const uint32_t lo = host_1ring_offsets_[first], hi = host_1ring_offsets_[end];
    if (lo != hi) {
        host_1ring_ids_.erase(host_1ring_ids_.begin() + lo, host_1ring_ids_.begin() + hi);
        std::fill(host_1ring_offsets_.begin() + first + 1, host_1ring_offsets_.begin() + end, lo);
        for (size_t i = end; i < host_1ring_offsets_.size(); ++i) host_1ring_offsets_[i] -= hi - lo;
        synced_1ring_offsets_ = std::min(synced_1ring_offsets_, first + 1);
        synced_1ring_ids_ = std::min<size_t>(synced_1ring_ids_, lo);
    }
    entities_.erase(it);
    entity_order_.erase(std::remove(entity_order_.begin(), entity_order_.end(), id), entity_order_.end());
    return true;
}

} // namespace xpbd::modules
