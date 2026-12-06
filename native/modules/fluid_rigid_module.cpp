// SPDX-License-Identifier: GPL-2.0-or-later

#include "fluid_rigid_module.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace xpbd::modules {
namespace {

// Tagged XpbdFluidDesc.flags holds the initial live count. With the tag,
// particle_count reserves an explicit range without changing the C ABI.
constexpr uint32_t FLUID_EXPLICIT_SLOTS = 1u << 31u;

constexpr uint32_t KERNEL_FLUID_GRID_CLEAR = 30u;
constexpr uint32_t KERNEL_FLUID_GRID_COUNT = 31u;
constexpr uint32_t KERNEL_FLUID_GRID_SCAN_BLOCKS = 32u;
constexpr uint32_t KERNEL_FLUID_GRID_SCAN_TOP = 33u;
constexpr uint32_t KERNEL_FLUID_GRID_SCAN_ADD = 34u;
constexpr uint32_t KERNEL_FLUID_GRID_SCATTER = 35u;
constexpr uint32_t KERNEL_FLUID_PREDICT = 36u;
constexpr uint32_t KERNEL_FLUID_DENSITY = 37u;
constexpr uint32_t KERNEL_FLUID_OUTFLOW = 38u;
constexpr uint32_t KERNEL_FLUID_INFLOW = 39u;
constexpr uint32_t KERNEL_FLUID_BODY_PREDICT = 40u;
constexpr uint32_t KERNEL_FLUID_BODY_SOLVE = 41u;
constexpr uint32_t KERNEL_FLUID_BODY_PROJECT = 42u;
constexpr uint32_t KERNEL_FLUID_BODY_COMMIT = 43u;
constexpr uint32_t KERNEL_FLUID_BODY_DRAG_GATHER = 44u;
constexpr uint32_t KERNEL_FLUID_BODY_DRAG_APPLY = 45u;
constexpr uint32_t KERNEL_FLUID_VELOCITY_POST = 46u;
constexpr uint32_t KERNEL_FLUID_COMMIT = 47u;
constexpr uint32_t KERNEL_FLUID_VORTICITY = 48u;
constexpr uint32_t KERNEL_FLUID_CORRECT = 49u;
constexpr uint32_t KERNEL_FLUID_BODY_RESET = 51u;

constexpr uint32_t FLUID_MAX_GRID_CELLS = 4194304u;
constexpr uint32_t FLUID_FINAL_CONTACT_PASS = 1u;
constexpr uint32_t FLUID_APPLY_RIGID_DRAG_PASS = 2u;
constexpr uint32_t FLUID_DRAG_STRIDE = 7u;

bool ensure_buffer(rhi::RhiDevice& dev, rhi::RhiBuffer& buffer, size_t bytes, const char* label, std::string& err) {
    if (buffer.valid() && buffer.byte_size >= bytes) return true;
    dev.destroy_buffer(buffer);
    buffer = dev.create_buffer(std::max<size_t>(bytes, 16u), rhi::RHI_BUFFER_DEFAULT, label, err);
    return buffer.valid();
}

struct FluidGridShape {
    uint32_t nx = 1u;
    uint32_t ny = 1u;
    uint32_t nz = 1u;

    uint32_t cell_count() const { return nx * ny * nz; }
};

FluidGridShape make_grid_shape(const FluidRigidEntityState& state) {
    const float h = 4.0f * state.particle_radius;
    const double ex = std::max<double>(state.domain_upper[0] - state.domain_lower[0], h);
    const double ey = std::max<double>(state.domain_upper[1] - state.domain_lower[1], h);
    const double ez = std::max<double>(state.domain_upper[2] - state.domain_lower[2], h);
    // A +/-1 stencil is complete only if each cell is at least h wide.
    const auto dim = [h](double extent) {
        return static_cast<uint32_t>(std::clamp(std::floor(extent / h), 1.0, double(FLUID_MAX_GRID_CELLS)));
    };
    FluidGridShape shape{dim(ex), dim(ey), dim(ez)};
    while (uint64_t(shape.nx) * shape.ny > FLUID_MAX_GRID_CELLS / shape.nz) {
        if (shape.nx >= shape.ny && shape.nx >= shape.nz) shape.nx = (shape.nx + 1u) / 2u;
        else if (shape.ny >= shape.nz) shape.ny = (shape.ny + 1u) / 2u;
        else shape.nz = (shape.nz + 1u) / 2u;
    }
    return shape;
}

} // namespace

bool FluidRigidModule::on_register(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.device || !ctx.batch || !ctx.particles || !ctx.rigids || !ctx.shared_bvh) {
        err = "Fluid/Rigid module requires a complete XpbdModuleContext";
        return false;
    }
    device_ = ctx.device;
    batch_ = ctx.batch;
    particles_ = ctx.particles;
    rigids_ = ctx.rigids;
    force_fields_ = ctx.force_field_pool;
    shared_bvh_ = ctx.shared_bvh;
    return true;
}

bool FluidRigidModule::add_entity(XpbdEntityId id, uint32_t particle_offset, const XpbdFluidDesc& desc, std::string& err) {
    if (id == 0 || !device_ || !particles_) {
        err = "Fluid/Rigid add_entity called before module registration";
        return false;
    }
    FluidRigidEntityState state{};
    state.particle_offset = particle_offset;
    state.slot_count = desc.particle_count;
    state.owns_slot_range = (desc.flags & FLUID_EXPLICIT_SLOTS) != 0u;
    const uint32_t initial_count = state.owns_slot_range ? (desc.flags & ~FLUID_EXPLICIT_SLOTS) : desc.particle_count;
    if (initial_count > state.slot_count) {
        err = "Fluid initial particle count exceeds the reserved slot range";
        return false;
    }
    state.material_id = desc.material_id;
    for (float v : {desc.particle_radius, desc.rest_density, desc.compliance, desc.viscosity,
                    desc.vorticity, desc.pair_separation, desc.xsph_blend, desc.surface_tension,
                    desc.obstacle_margin, desc.obstacle_friction}) {
        if (!std::isfinite(v)) {
            err = "Fluid material parameters must be finite";
            return false;
        }
    }
    state.particle_radius = desc.particle_radius > 0.0f ? desc.particle_radius : 0.02f;
    const float support = 4.0f * state.particle_radius;
    if (!std::isnormal(support * support)) {
        err = "Fluid particle radius is outside the supported numeric range";
        return false;
    }
    state.rest_density = desc.rest_density > 0.0f ? desc.rest_density : 1.0f;
    state.compliance = std::max(0.0f, desc.compliance);
    state.viscosity = std::clamp(desc.viscosity, 0.0f, 1.0f);
    state.vorticity = std::max(0.0f, desc.vorticity);
    state.pair_separation = std::clamp(desc.pair_separation, 0.0f, support);
    state.xsph_blend = std::clamp(desc.xsph_blend, 0.0f, 1.0f);
    state.surface_tension = std::clamp(desc.surface_tension, 0.0f, 1.0f);
    state.obstacle_margin = std::max(0.0f, desc.obstacle_margin);
    state.obstacle_friction = std::clamp(desc.obstacle_friction, 0.0f, 1.0f);

    std::memcpy(state.domain_lower, desc.domain_lower, sizeof(state.domain_lower));
    std::memcpy(state.domain_upper, desc.domain_upper, sizeof(state.domain_upper));
    if (!(state.domain_lower[0] < state.domain_upper[0] && state.domain_lower[1] < state.domain_upper[1] && state.domain_lower[2] < state.domain_upper[2])) {
        state.domain_lower[0] = state.domain_lower[1] = state.domain_lower[2] = -1.0e6f;
        state.domain_upper[0] = state.domain_upper[1] = state.domain_upper[2] = 1.0e6f;
    }
    for (unsigned axis = 0; axis < 3; ++axis) {
        const float extent = state.domain_upper[axis] - state.domain_lower[axis];
        if (!std::isfinite(extent) || extent < 2.0f * state.particle_radius) {
            err = "Fluid domain must have finite extent and fit a particle on every axis";
            return false;
        }
    }

    if (desc.emitter_count > 0u && !desc.emitters) {
        err = "Fluid emitter count is non-zero but emitter buffer is null";
        return false;
    }
    if (desc.emitters && desc.emitter_count > 0u) {
        for (uint32_t i = 0; i < desc.emitter_count; ++i) {
            const auto& sample = desc.emitters[i];
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(sample.position[axis]) || !std::isfinite(sample.velocity[axis])) {
                    err = "Fluid emitter has a non-finite position or velocity";
                    return false;
                }
            }
        }
        state.emitters.assign(desc.emitters, desc.emitters + desc.emitter_count);
    }

    if (desc.outflow_count > 0u && !desc.outflows) {
        err = "Fluid outflow count is non-zero but outflow buffer is null";
        return false;
    }
    if (desc.outflows && desc.outflow_count > 0u) {
        state.outflows.assign(desc.outflows, desc.outflows + desc.outflow_count);
    }

    if (!desc.velocities_xyz && initial_count > 0u) {
        const core::Float4 velocity{desc.initial_velocity[0], desc.initial_velocity[1], desc.initial_velocity[2], 0.0f};
        if (!std::isfinite(velocity.x) || !std::isfinite(velocity.y) || !std::isfinite(velocity.z)) {
            err = "Fluid initial velocity must be finite";
            return false;
        }
        if (velocity.x != 0.0f || velocity.y != 0.0f || velocity.z != 0.0f) {
            const std::vector<core::Float4> velocities(initial_count, velocity);
            const size_t offset = static_cast<size_t>(particle_offset) * sizeof(core::Float4);
            if (!device_->upload_buffer(particles_->vel, offset, velocities.data(),
                                        velocities.size() * sizeof(core::Float4), err)) return false;
        }
    }

    if (initial_count < state.slot_count) {
        const size_t first = static_cast<size_t>(particle_offset) + initial_count;
        const size_t count = state.slot_count - initial_count;
        const size_t bytes = count * sizeof(core::Float4);
        const core::Float4 inactive_pos{state.domain_lower[0], state.domain_lower[1],
                                       state.domain_lower[2] - 32.0f * state.particle_radius, 0.0f};
        const std::vector<core::Float4> parked(count, inactive_pos);
        if (!device_->upload_buffer(particles_->pos, first * sizeof(core::Float4), parked.data(), bytes, err) ||
            !device_->upload_buffer(particles_->pred_pos, first * sizeof(core::Float4), parked.data(), bytes, err) ||
            !device_->upload_buffer(particles_->prev_pos, first * sizeof(core::Float4), parked.data(), bytes, err) ||
            !device_->zero_buffer(particles_->vel, first * sizeof(core::Float4), bytes, err) ||
            !device_->zero_buffer(particles_->active, first * sizeof(uint32_t), count * sizeof(uint32_t), err) ||
            !device_->zero_buffer(particles_->meta, first * sizeof(core::Uint4), count * sizeof(core::Uint4), err)) return false;
    }

    entities_[id] = std::move(state);
    entity_order_.push_back(id);
    free_list_initialized_ = false;
    emitters_dirty_ = true;
    return ensure_buffers(err);
}

bool FluidRigidModule::remove_entity(XpbdEntityId id) {
    auto it = entities_.find(id);
    if (it == entities_.end()) return false;
    entities_.erase(it);
    entity_order_.erase(std::remove(entity_order_.begin(), entity_order_.end(), id), entity_order_.end());
    free_list_initialized_ = false;
    emitters_dirty_ = true;
    return true;
}

bool FluidRigidModule::has_fluid_entity() const {
    return !entities_.empty();
}

float FluidRigidModule::active_particle_radius() const {
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end()) return it->second.particle_radius;
    }
    return 0.02f;
}

float FluidRigidModule::active_rest_density() const {
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end()) return it->second.rest_density;
    }
    return 1000.0f;
}

void FluidRigidModule::active_domain_bounds(float out_min[3], float out_max[3]) const {
    out_min[0] = out_min[1] = out_min[2] = -1.0e6f;
    out_max[0] = out_max[1] = out_max[2] = 1.0e6f;
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end()) {
            std::memcpy(out_min, it->second.domain_lower, 3u * sizeof(float));
            std::memcpy(out_max, it->second.domain_upper, 3u * sizeof(float));
            return;
        }
    }
}

uint32_t FluidRigidModule::active_particle_span() const {
    if (!particles_) return 0u;
    if (emitter_capacity_ > 0u) {
        for (const auto& [id, state] : entities_) {
            if (!state.owns_slot_range && !state.emitters.empty()) return particles_->capacity;
        }
    }
    return std::min(particles_->capacity, particles_->count);
}

bool FluidRigidModule::ensure_buffers(std::string& err) {
    if (entities_.empty()) return true;
    const FluidRigidEntityState* grid_state = nullptr;
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end()) {
            grid_state = &it->second;
            break;
        }
    }
    if (!grid_state) return true;
    const uint32_t capacity = std::max<uint32_t>(1u, particles_->capacity);
    if (capacity > grid_capacity_) {
        if (!ensure_buffer(*device_, grid_keys_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.grid_keys", err) ||
            !ensure_buffer(*device_, grid_write_offsets_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.grid_ranks", err) ||
            !ensure_buffer(*device_, sorted_velocities_, static_cast<size_t>(capacity) * sizeof(core::Float4), "Fluid.sorted_velocities", err) ||
            !ensure_buffer(*device_, sorted_slots_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.sorted_slots", err) ||
            !ensure_buffer(*device_, vorticity_, static_cast<size_t>(capacity) * sizeof(core::Float4), "Fluid.vorticity", err)) return false;
        grid_capacity_ = capacity;
    }
    const size_t position_rows = static_cast<size_t>(capacity) * (shared_bvh_->empty() ? 1u : 4u);
    if (!ensure_buffer(*device_, grid_positions_and_contacts_, position_rows * sizeof(core::Float4),
                       "Fluid.grid_positions_and_contacts", err)) return false;
    const FluidGridShape shape = make_grid_shape(*grid_state);
    const uint32_t required_table = std::max<uint32_t>(1u, shape.cell_count());
    if (required_table > table_size_) {
        const uint32_t blocks = (required_table + 1023u) / 1024u;
        if (!ensure_buffer(*device_, grid_counts_, static_cast<size_t>(required_table) * sizeof(uint32_t), "Fluid.grid_counts", err) ||
            !ensure_buffer(*device_, grid_offsets_, static_cast<size_t>(required_table + 1u) * sizeof(uint32_t), "Fluid.grid_offsets", err) ||
            !ensure_buffer(*device_, grid_block_sums_, static_cast<size_t>(blocks) * sizeof(uint32_t), "Fluid.grid_block_sums", err) ||
            !ensure_buffer(*device_, grid_block_offsets_, static_cast<size_t>(blocks) * sizeof(uint32_t), "Fluid.grid_block_offsets", err)) return false;
        table_size_ = required_table;
    }
    return true;
}

bool FluidRigidModule::upload_sources(std::string& err) {
    if (!emitters_dirty_) return true;
    const FluidRigidEntityState& domain = entities_.at(entity_order_.front());
    const FluidGridShape grid = make_grid_shape(domain);
    const uint32_t dims[3] = {grid.nx, grid.ny, grid.nz};
    const float radius = domain.particle_radius;
    const float support = 4.0f * radius;
    const double min_separation = 0.92 * (2.0 * radius);
    double cell_width[3];
    for (int axis = 0; axis < 3; ++axis) {
        const float extent = domain.domain_upper[axis] - domain.domain_lower[axis];
        cell_width[axis] = std::max<double>(std::max(extent, support) / double(dims[axis]), support);
    }

    // Keep simultaneous candidates separated before dispatch. The GPU then
    // checks each candidate against the immutable snapshot of resident water.
    std::vector<XpbdFluidEmitterSample> accepted;
    std::unordered_map<uint32_t, std::vector<size_t>> by_cell;
    const auto key = [&](uint32_t x, uint32_t y, uint32_t z) { return x + grid.nx * (y + grid.ny * z); };
    const auto conflicts = [&](const XpbdFluidEmitterSample& sample, const uint32_t cell[3]) {
        const uint32_t lo[3] = {cell[0] > 0u ? cell[0] - 1u : 0u, cell[1] > 0u ? cell[1] - 1u : 0u,
                                cell[2] > 0u ? cell[2] - 1u : 0u};
        const uint32_t hi[3] = {std::min(cell[0] + 1u, grid.nx - 1u), std::min(cell[1] + 1u, grid.ny - 1u),
                                std::min(cell[2] + 1u, grid.nz - 1u)};
        for (uint32_t z = lo[2]; z <= hi[2]; ++z) {
            for (uint32_t y = lo[1]; y <= hi[1]; ++y) {
                for (uint32_t x = lo[0]; x <= hi[0]; ++x) {
                    auto bucket = by_cell.find(key(x, y, z));
                    if (bucket == by_cell.end()) continue;
                    for (size_t index : bucket->second) {
                        const auto& other = accepted[index];
                        if (sample.frame_end < other.frame_start || sample.frame_start > other.frame_end) continue;
                        const double dx = double(sample.position[0]) - other.position[0];
                        const double dy = double(sample.position[1]) - other.position[1];
                        const double dz = double(sample.position[2]) - other.position[2];
                        if (dx * dx + dy * dy + dz * dz < min_separation * min_separation) return true;
                    }
                }
            }
        }
        return false;
    };

    // Store positions, velocities and integer frame metadata in one storage
    // buffer to leave room for both obstacle and rigid geometry in inflow.
    std::vector<core::Uint4> rows;
    const auto append_vector = [&](core::Float4 v) { rows.push_back(std::bit_cast<core::Uint4>(v)); };
    const auto append_frames = [&](int32_t start, int32_t end, XpbdEntityId id, uint32_t material_id) {
        rows.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(end), id, material_id});
    };
    for (XpbdEntityId id : entity_order_) {
        const auto& state = entities_.at(id);
        for (auto sample : state.emitters) {
            sample.frame_start = std::max(0, sample.frame_start);
            if (sample.frame_end < sample.frame_start) continue;
            uint32_t cell[3];
            bool inside = true;
            for (int axis = 0; axis < 3; ++axis) {
                const float p = sample.position[axis];
                inside &= p >= domain.domain_lower[axis] + radius && p <= domain.domain_upper[axis] - radius;
                const double q = (double(p) - domain.domain_lower[axis]) / cell_width[axis];
                cell[axis] = static_cast<uint32_t>(std::clamp(q, 0.0, double(dims[axis] - 1u)));
            }
            if (!inside || conflicts(sample, cell)) continue;
            by_cell[key(cell[0], cell[1], cell[2])].push_back(accepted.size());
            accepted.push_back(sample);
            append_vector({sample.position[0], sample.position[1], sample.position[2], state.particle_radius});
            append_vector({sample.velocity[0], sample.velocity[1], sample.velocity[2], 0.0f});
            append_frames(sample.frame_start, sample.frame_end, id, state.material_id);
        }
    }
    uint32_t outflow_count = 0u;
    for (XpbdEntityId id : entity_order_) {
        for (const auto& outflow : entities_.at(id).outflows) {
            const int32_t start = std::max(0, outflow.frame_start);
            if (outflow.frame_end < start) continue;
            append_vector({outflow.center[0], outflow.center[1], outflow.center[2], 0.0f});
            for (int i = 0; i < 9; i += 3) {
                append_vector({outflow.inverse_basis[i], outflow.inverse_basis[i + 1], outflow.inverse_basis[i + 2], 0.0f});
            }
            append_frames(start, outflow.frame_end, id, 0u);
            ++outflow_count;
        }
    }
    if (!rows.empty()) {
        const size_t bytes = rows.size() * sizeof(core::Uint4);
        if (!ensure_buffer(*device_, source_data_, bytes, "Fluid.sources", err) ||
            !device_->upload_buffer(source_data_, 0, rows.data(), bytes, err)) return false;
    }
    emitter_capacity_ = static_cast<uint32_t>(accepted.size());
    outflow_capacity_ = outflow_count;
    emitters_dirty_ = false;
    return true;
}

bool FluidRigidModule::initialize_free_list(std::string& err) {
    if (free_list_initialized_ || !particles_->has_fluid_storage) return true;
    std::vector<uint32_t> slots;
    bool legacy_inflow = false;
    for (XpbdEntityId id : entity_order_) {
        const auto& state = entities_.at(id);
        legacy_inflow |= !state.owns_slot_range && !state.emitters.empty();
        if (state.emitters.empty() && state.outflows.empty()) continue;
        std::vector<uint32_t> active(state.slot_count);
        if (!device_->download_buffer(particles_->active, static_cast<size_t>(state.particle_offset) * sizeof(uint32_t),
                                      active.data(), active.size() * sizeof(uint32_t), err)) return false;
        for (uint32_t i = state.slot_count; i > 0u; --i) {
            if (active[i - 1u] == 0u) slots.push_back(state.particle_offset + i - 1u);
        }
    }
    if (legacy_inflow) {
        for (uint32_t i = particles_->capacity; i > particles_->count; --i) slots.push_back(i - 1u);
    }
    if (!slots.empty() && !device_->upload_buffer(particles_->free_slots, 0, slots.data(), slots.size() * sizeof(uint32_t), err)) return false;
    const int32_t top = static_cast<int32_t>(slots.size());
    if (!device_->upload_buffer(particles_->free_top, 0, &top, sizeof(top), err)) return false;
    free_list_initialized_ = true;
    return true;
}

FluidParamsHost FluidRigidModule::make_params(const XpbdModuleContext& ctx) const {
    FluidParamsHost params{};
    params.rigid_count = rigids_ ? rigids_->count : 0u;
    params.bvh_node_count = shared_bvh_ ? shared_bvh_->node_count() : 0u;
    params.field_count = force_fields_ ? force_fields_->count : 0u;
    params.dt = ctx.substep_dt;
    params.inv_frame_dt = 1.0f / (params.dt * static_cast<float>(ctx.substep_count));
    params.collider_pose = collider_motion_
        ? static_cast<float>(ctx.substep_index + 1u) / static_cast<float>(ctx.substep_count) : 0.0f;
    params.gravity_x = ctx.gravity[0];
    params.gravity_y = ctx.gravity[1];
    params.gravity_z = ctx.gravity[2];
    if (!has_fluid_entity()) return params;
    auto it = entities_.end();
    for (XpbdEntityId id : entity_order_) {
        auto candidate = entities_.find(id);
        if (candidate != entities_.end()) { it = candidate; break; }
    }
    if (it == entities_.end()) return params;
    const FluidRigidEntityState& state = it->second;
    const FluidGridShape shape = make_grid_shape(state);
    params.obstacle_margin = state.obstacle_margin;
    params.obstacle_friction = state.obstacle_friction;
    params.active_capacity = particles_ ? particles_->capacity : 0u;
    params.table_size = shape.cell_count();
    params.grid_ny = shape.ny;
    params.grid_nz = shape.nz;
    params.frame_index = ctx.frame_index;
    params.rest_density = state.rest_density;
    params.particle_radius = state.particle_radius;
    params.density_alpha = state.compliance / (params.dt * params.dt);
    params.pair_separation = std::max(0.0f, state.pair_separation);
    const uint32_t iterations = ctx.step_params ? std::max(1u, ctx.step_params->solver_iterations) : 1u;
    params.surface_separation = state.surface_tension / static_cast<float>(iterations);
    const float frame_viscosity = state.xsph_blend > 0.0f ? state.xsph_blend : state.viscosity;
    params.xsph_blend = frame_viscosity < 1.0f
        ? -std::expm1(std::log1p(-frame_viscosity) / static_cast<float>(ctx.substep_count)) : 1.0f;
    params.vorticity = state.vorticity;
    params.domain_min_x = state.domain_lower[0];
    params.domain_min_y = state.domain_lower[1];
    params.domain_min_z = state.domain_lower[2];
    params.domain_max_x = state.domain_upper[0];
    params.domain_max_y = state.domain_upper[1];
    params.domain_max_z = state.domain_upper[2];
    params.emitter_count = emitter_capacity_;
    params.outflow_count = outflow_capacity_;
    return params;
}

uint32_t FluidRigidModule::particle_span(const FluidParamsHost& params) const {
    return std::min(params.active_capacity, active_particle_span());
}

bool FluidRigidModule::dispatch(uint32_t kernel_id, uint32_t thread_count, const rhi::RhiBuffer* buffers, uint32_t buffer_count, const FluidParamsHost& params, std::string& err) {
    const rhi::RhiPipeline* pipeline = device_->get_pipeline(kernel_id);
    if (!pipeline) {
        err = "Missing Fluid/Rigid Slang pipeline " + std::to_string(kernel_id);
        return false;
    }
    return batch_->dispatch(*pipeline, thread_count, buffers, buffer_count, &params, sizeof(params), err);
}

bool FluidRigidModule::dispatch_empty_safe(uint32_t kernel_id, uint32_t thread_count, const rhi::RhiBuffer* buffers, uint32_t buffer_count, const FluidParamsHost& params, std::string& err) {
    return thread_count == 0u ? true : dispatch(kernel_id, thread_count, buffers, buffer_count, params, err);
}

bool FluidRigidModule::rebuild_grid(const FluidParamsHost& params, const rhi::RhiBuffer& positions, std::string& err) {
    const rhi::RhiBuffer buffers[13] = {
        positions, particles_->vel, particles_->active, particles_->meta,
        grid_keys_, grid_counts_, grid_offsets_, grid_write_offsets_, grid_block_sums_, grid_block_offsets_,
        grid_positions_and_contacts_, sorted_velocities_, sorted_slots_,
    };
    const uint32_t span = particle_span(params);
    const uint32_t blocks = (params.table_size + 1023u) / 1024u;
    if (!dispatch(KERNEL_FLUID_GRID_CLEAR, std::max(span, params.table_size), buffers, 13u, params, err)) return false;
    batch_->barrier();
    if (!dispatch_empty_safe(KERNEL_FLUID_GRID_COUNT, span, buffers, 13u, params, err)) return false;
    batch_->barrier();
    if (!dispatch(KERNEL_FLUID_GRID_SCAN_BLOCKS, blocks * 256u, buffers, 13u, params, err)) return false;
    batch_->barrier();
    if (!dispatch(KERNEL_FLUID_GRID_SCAN_TOP, 256u, buffers, 13u, params, err)) return false;
    batch_->barrier();
    if (!dispatch(KERNEL_FLUID_GRID_SCAN_ADD, params.table_size, buffers, 13u, params, err)) return false;
    batch_->barrier();
    if (!dispatch_empty_safe(KERNEL_FLUID_GRID_SCATTER, span, buffers, 13u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::on_frame_prep(XpbdModuleContext& ctx, std::string& err) {
    if (!has_fluid_entity()) return true;
    if (!std::isfinite(ctx.substep_dt) || ctx.substep_dt <= 0.0f || ctx.substep_dt * ctx.substep_dt <= 0.0f) {
        err = "Fluid substep duration must be finite and positive";
        return false;
    }
    if (!ensure_buffers(err) || !upload_sources(err) || !initialize_free_list(err)) return false;
    if (force_fields_ && ctx.force_fields && !force_fields_->upload(*device_, *ctx.force_fields, err)) return false;
    if (!shared_bvh_->empty() && !shared_bvh_->upload(*device_, err)) return false;
    collider_motion_ = !std::equal(shared_bvh_->vertices.begin(), shared_bvh_->vertices.end(),
        shared_bvh_->previous_vertices.begin(), shared_bvh_->previous_vertices.end(),
        [](const core::Float4& a, const core::Float4& b) { return a.x == b.x && a.y == b.y && a.z == b.z; });
    const size_t rigid_count = rigids_->count;
    if (rigid_count > 0u) {
        if (!ensure_buffer(*device_, rigid_drag_accumulator_, FLUID_DRAG_STRIDE * rigid_count * sizeof(uint32_t), "Fluid.rigid_drag_accumulator", err) ||
            !ensure_buffer(*device_, rigid_drag_history_, 2u * rigid_count * sizeof(core::Float4),
                           "Fluid.rigid_drag_history", err)) return false;
    }
    return true;
}

bool FluidRigidModule::on_predict(XpbdModuleContext& ctx, std::string& err) {
    const FluidParamsHost params = make_params(ctx);
    if (!has_fluid_entity() && params.rigid_count == 0u) return true;
    if (!has_fluid_entity()) {
        const rhi::RhiBuffer body_buffers[9] = {
            particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
            rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, {},
        };
        if (!dispatch(KERNEL_FLUID_BODY_PREDICT, params.rigid_count, body_buffers, 9u, params, err)) return false;
        batch_->barrier();
        return true;
    }
    const auto& bvh = shared_bvh_->gpu;
    const rhi::RhiBuffer emit_buffers[20] = {
        particles_->active, particles_->pos, particles_->vel, particles_->ext_force, particles_->meta,
        particles_->free_slots, particles_->free_top, source_data_, grid_positions_and_contacts_, grid_offsets_,
        bvh.bounds, bvh.topology, bvh.triangles, bvh.vertices, bvh.previous_vertices,
        bvh.collider_props, bvh.triangle_open_masks, bvh.component_host_masks, rigids_->states, rigids_->sdf_pool,
    };
    const uint32_t span = particle_span(params);
    if (params.outflow_count > 0u) {
        if (!dispatch(KERNEL_FLUID_OUTFLOW, span, emit_buffers, 8u, params, err)) return false;
        batch_->barrier();
    }
    if (params.emitter_count > 0u) {
        if (!rebuild_grid(params, particles_->pos, err)) return false;
        if (!dispatch(KERNEL_FLUID_INFLOW, params.emitter_count, emit_buffers, 20u, params, err)) return false;
        batch_->barrier();
    }

    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigid_drag_accumulator_,
    };
    if (params.rigid_count > 0u) {
        if (!dispatch(KERNEL_FLUID_BODY_PREDICT, params.rigid_count, body_buffers, 9u, params, err)) return false;
        batch_->barrier();
    }

    const rhi::RhiBuffer predict_buffers[18] = {
        particles_->pos, particles_->lambda_density, particles_->pred_pos, particles_->vel, particles_->ext_force,
        particles_->meta, particles_->active, force_fields_ ? force_fields_->data : rhi::RhiBuffer{},
        force_fields_ ? force_fields_->meta : rhi::RhiBuffer{},
        bvh.bounds, bvh.topology, bvh.triangles, bvh.vertices, bvh.previous_vertices,
        bvh.collider_props, bvh.triangle_open_masks, bvh.component_host_masks, grid_positions_and_contacts_,
    };
    if (!dispatch(KERNEL_FLUID_PREDICT, span, predict_buffers, 18u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::on_broadphase(XpbdModuleContext& ctx, std::string& err) {
    if (!has_fluid_entity()) return true;
    const FluidParamsHost params = make_params(ctx);
    return rebuild_grid(params, particles_->pred_pos, err);
}

bool FluidRigidModule::dispatch_correction(const FluidParamsHost& params, std::string& err) {
    const auto& bvh = shared_bvh_->gpu;
    const rhi::RhiBuffer correct_buffers[13] = {
        particles_->pred_pos, particles_->pos_delta, sorted_slots_, grid_offsets_,
        bvh.bounds, bvh.topology, bvh.triangles, bvh.vertices, bvh.previous_vertices,
        bvh.collider_props, bvh.triangle_open_masks, bvh.component_host_masks, grid_positions_and_contacts_,
    };
    if (!dispatch(KERNEL_FLUID_CORRECT, particle_span(params), correct_buffers, 13u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) {
    if (!has_fluid_entity()) return true;
    const FluidParamsHost params = make_params(ctx);
    // Density, rigid projection, and coupling can all move particles across cells.
    if (iter > 0u && !rebuild_grid(params, particles_->pred_pos, err)) return false;
    const rhi::RhiBuffer density_buffers[5] = {
        particles_->lambda_density, particles_->pos_delta, grid_positions_and_contacts_, sorted_slots_, grid_offsets_,
    };
    if (!dispatch(KERNEL_FLUID_DENSITY, particle_span(params), density_buffers, 5u, params, err)) return false;
    batch_->barrier();

    if (!dispatch_correction(params, err)) return false;

    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, {},
    };
    if (params.rigid_count > 0u) {
        if (ctx.coupling_rigid_active) {
            if (!dispatch(KERNEL_FLUID_BODY_RESET, params.rigid_count, body_buffers, 9u, params, err)) return false;
            batch_->barrier();
        }
        if (!dispatch(KERNEL_FLUID_BODY_SOLVE, particle_span(params), body_buffers, 9u, params, err)) return false;
        batch_->barrier();
        if (!ctx.coupling_rigid_active) {
            if (!dispatch(KERNEL_FLUID_BODY_PROJECT, params.rigid_count, body_buffers, 9u, params, err)) return false;
            batch_->barrier();
        }
    }
    return true;
}

bool FluidRigidModule::on_post_vel(XpbdModuleContext& ctx, std::string& err) {
    FluidParamsHost params = make_params(ctx);
    if (!has_fluid_entity()) {
        if (params.rigid_count > 0u) {
            const rhi::RhiBuffer body_buffers[9] = {
                particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
                rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, {},
            };
            if (!dispatch(KERNEL_FLUID_BODY_COMMIT, params.rigid_count, body_buffers, 9u, params, err)) return false;
            batch_->barrier();
        }
        return true;
    }
    // Rigid and cloth coupling can modify predicted positions after density
    // correction. Record the contacts of the final projected positions only.
    if (params.bvh_node_count > 0u || ctx.coupling_active) {
        FluidParamsHost contact_params = params;
        contact_params.stage = FLUID_FINAL_CONTACT_PASS;
        if (!dispatch_correction(contact_params, err)) return false;
    }
    const rhi::RhiBuffer post_buffers[10] = {
        particles_->active, particles_->vel, particles_->pred_pos, grid_positions_and_contacts_, sorted_velocities_, sorted_slots_, grid_offsets_, particles_->meta,
        particles_->pos, particles_->prev_pos,
    };
    const uint32_t span = particle_span(params);
    if (!dispatch(KERNEL_FLUID_COMMIT, span, post_buffers, 10u, params, err)) return false;
    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, {},
    };
    if (params.rigid_count > 0u && !dispatch(KERNEL_FLUID_BODY_COMMIT, params.rigid_count, body_buffers, 9u, params, err)) return false;
    batch_->barrier();
    if (params.rigid_count > 0u) {
        const rhi::RhiBuffer drag_buffers[11] = {
            particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
            rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g,
            rigid_drag_accumulator_, rigid_drag_history_, grid_positions_and_contacts_,
        };
        if (!dispatch(KERNEL_FLUID_BODY_DRAG_GATHER, span, drag_buffers, 11u, params, err)) return false;
        batch_->barrier();
        if (!dispatch(KERNEL_FLUID_BODY_DRAG_APPLY, params.rigid_count, drag_buffers, 10u, params, err)) return false;
        batch_->barrier();
        FluidParamsHost drag_params = params;
        drag_params.stage = FLUID_APPLY_RIGID_DRAG_PASS;
        if (!dispatch(KERNEL_FLUID_BODY_DRAG_GATHER, span, drag_buffers, 11u, drag_params, err)) return false;
        batch_->barrier();
    }
    if (params.xsph_blend > 0.0f || params.vorticity > 0.0f) {
        if (!rebuild_grid(params, particles_->pos, err)) return false;
        const rhi::RhiBuffer post_neighbor_buffers[11] = {
            particles_->active, particles_->vel, particles_->pred_pos, grid_positions_and_contacts_, sorted_velocities_, sorted_slots_, grid_offsets_, particles_->meta,
            particles_->pos, particles_->prev_pos, vorticity_,
        };
        if (params.vorticity > 0.0f && !dispatch(KERNEL_FLUID_VORTICITY, span, post_neighbor_buffers, 11u, params, err)) return false;
        if (params.vorticity > 0.0f) batch_->barrier();
        if (!dispatch(KERNEL_FLUID_VELOCITY_POST, span, post_neighbor_buffers, 11u, params, err)) return false;
        batch_->barrier();
    }
    return true;
}

bool FluidRigidModule::on_frame_finish(XpbdModuleContext& /*ctx*/, std::string& /*err*/) {
    return true;
}

bool FluidRigidModule::map_buffer(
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
        err = "Invalid Fluid entity handle";
        return false;
    }
    uint32_t stride = 0;
    out_buffer = particles_->buffer_for_semantic(semantic, stride);
    if (!out_buffer.valid()) {
        err = "Requested semantic is not allocated for Fluid";
        return false;
    }
    out_stride = stride;
    const auto& state = it->second;
    // Keep the global active view for untagged C callers. Managed domains
    // expose both position and active buffers relative to their own range.
    const bool global_active = !state.owns_slot_range && semantic == XPBD_BUFFER_ACTIVE;
    const uint32_t offset = global_active ? 0u : state.particle_offset;
    const uint32_t count = state.owns_slot_range ? state.slot_count : particles_->capacity - offset;
    out_offset = static_cast<size_t>(offset) * stride;
    out_bytes = static_cast<size_t>(count) * stride;
    return true;
}

} // namespace xpbd::modules
