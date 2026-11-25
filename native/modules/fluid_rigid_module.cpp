// SPDX-License-Identifier: GPL-2.0-or-later

#include "fluid_rigid_module.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

namespace xpbd::modules {
namespace {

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
constexpr uint32_t KERNEL_FLUID_GRID_REFRESH = 50u;
constexpr uint32_t KERNEL_FLUID_BODY_RESET = 51u;

constexpr uint32_t FLUID_MAX_GRID_CELLS = 4194304u;

template <typename T>
bool descriptor_has(uint32_t struct_size, size_t offset) {
    return struct_size >= offset + sizeof(T);
}

template <typename T>
T descriptor_value(const void* descriptor, uint32_t struct_size, size_t offset, T fallback = T{}) {
    if (!descriptor || !descriptor_has<T>(struct_size, offset)) return fallback;
    T value{};
    std::memcpy(&value, static_cast<const uint8_t*>(descriptor) + offset, sizeof(T));
    return value;
}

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
    const float h = std::max(state.particle_radius * 4.0f, state.particle_radius + 1e-4f);
    const double ex = std::max<double>(state.domain_upper[0] - state.domain_lower[0], h);
    const double ey = std::max<double>(state.domain_upper[1] - state.domain_lower[1], h);
    const double ez = std::max<double>(state.domain_upper[2] - state.domain_lower[2], h);
    FluidGridShape shape{
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(ex / h))),
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(ey / h))),
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(ez / h))),
    };
    for (uint32_t i = 0u; i < 32u &&
         static_cast<long double>(shape.nx) * shape.ny * shape.nz > FLUID_MAX_GRID_CELLS; ++i) {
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
    state.id = id;
    state.phase1b_enabled = desc.struct_size > 40u;
    state.particle_offset = particle_offset;
    state.particle_count = desc.particle_count;
    state.particle_radius = desc.particle_radius > 0.0f ? desc.particle_radius : 0.02f;
    state.rest_density = desc.rest_density > 0.0f ? desc.rest_density : 1.0f;
    state.compliance = descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, compliance), 0.0f);
    state.viscosity = std::clamp(descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, viscosity), 0.0f), 0.0f, 1.0f);
    state.vorticity = std::max(0.0f, descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, vorticity), 0.0f));
    state.pair_separation = descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, pair_separation), state.particle_radius * 0.35f);
    state.xsph_blend = std::clamp(descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, xsph_blend), state.viscosity), 0.0f, 1.0f);
    state.surface_tension = std::max(0.0f, descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, surface_tension), 0.0f));
    state.obstacle_margin = std::max(0.0f, descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, obstacle_margin), 0.0f));
    state.obstacle_friction = std::clamp(descriptor_value<float>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, obstacle_friction), 0.0f), 0.0f, 1.0f);

    if (descriptor_has<float[3]>(desc.struct_size, offsetof(XpbdFluidDesc, domain_lower))) {
        std::memcpy(state.domain_lower, desc.domain_lower, sizeof(state.domain_lower));
        std::memcpy(state.domain_upper, desc.domain_upper, sizeof(state.domain_upper));
        if (!(state.domain_lower[0] < state.domain_upper[0] && state.domain_lower[1] < state.domain_upper[1] && state.domain_lower[2] < state.domain_upper[2])) {
            state.domain_lower[0] = state.domain_lower[1] = state.domain_lower[2] = -1.0e6f;
            state.domain_upper[0] = state.domain_upper[1] = state.domain_upper[2] = 1.0e6f;
        }
        std::memcpy(state.initial_velocity, desc.initial_velocity, sizeof(state.initial_velocity));
    }

    const uint32_t emitter_count = descriptor_value<uint32_t>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, emitter_count), 0u);
    const auto* emitters = descriptor_value<const XpbdFluidEmitterSample*>(
        &desc, desc.struct_size, offsetof(XpbdFluidDesc, emitters), nullptr);
    if (emitter_count > 0u && !emitters) {
        err = "Fluid emitter count is non-zero but emitter buffer is null";
        return false;
    }
    if (emitters) state.emitters.assign(emitters, emitters + emitter_count);

    const uint32_t outflow_count = descriptor_value<uint32_t>(&desc, desc.struct_size, offsetof(XpbdFluidDesc, outflow_count), 0u);
    const auto* outflows = descriptor_value<const XpbdFluidOutflow*>(
        &desc, desc.struct_size, offsetof(XpbdFluidDesc, outflows), nullptr);
    if (outflow_count > 0u && !outflows) {
        err = "Fluid outflow count is non-zero but outflow buffer is null";
        return false;
    }
    if (outflows) state.outflows.assign(outflows, outflows + outflow_count);

    entities_[id] = std::move(state);
    entity_order_.push_back(id);
    free_list_initialized_ = false;
    return ensure_buffers(err);
}

bool FluidRigidModule::remove_entity(XpbdEntityId id) {
    auto it = entities_.find(id);
    if (it == entities_.end()) return false;
    entities_.erase(it);
    entity_order_.erase(std::remove(entity_order_.begin(), entity_order_.end(), id), entity_order_.end());
    free_list_initialized_ = false;
    return true;
}

bool FluidRigidModule::has_phase1b_entity() const {
    for (const auto& [id, state] : entities_) {
        (void)id;
        if (state.phase1b_enabled) return true;
    }
    return false;
}

float FluidRigidModule::active_particle_radius() const {
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end() && it->second.phase1b_enabled) {
            return it->second.particle_radius;
        }
    }
    return 0.02f;
}

float FluidRigidModule::active_rest_density() const {
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end() && it->second.phase1b_enabled) {
            return it->second.rest_density;
        }
    }
    return 1000.0f;
}

void FluidRigidModule::active_domain_bounds(float out_min[3], float out_max[3]) const {
    out_min[0] = out_min[1] = out_min[2] = -1.0e6f;
    out_max[0] = out_max[1] = out_max[2] = 1.0e6f;
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end() && it->second.phase1b_enabled) {
            std::memcpy(out_min, it->second.domain_lower, 3u * sizeof(float));
            std::memcpy(out_max, it->second.domain_upper, 3u * sizeof(float));
            return;
        }
    }
}

uint32_t FluidRigidModule::active_particle_span() const {
    if (!particles_) return 0u;
    if (emitter_capacity_ > 0u) return particles_->capacity;
    return std::min(particles_->capacity, particles_->count);
}

bool FluidRigidModule::ensure_buffers(std::string& err) {
    if (entities_.empty()) return true;
    const FluidRigidEntityState* grid_state = nullptr;
    for (XpbdEntityId id : entity_order_) {
        auto it = entities_.find(id);
        if (it != entities_.end() && it->second.phase1b_enabled) {
            grid_state = &it->second;
            break;
        }
    }
    if (!grid_state) return true;
    const uint32_t capacity = std::max<uint32_t>(1u, particles_->capacity);
    if (capacity > grid_capacity_) {
        grid_capacity_ = capacity;
        if (!ensure_buffer(*device_, grid_keys_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.grid_keys", err) ||
            !ensure_buffer(*device_, grid_write_offsets_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.grid_ranks", err) ||
            !ensure_buffer(*device_, sorted_positions_, static_cast<size_t>(capacity) * sizeof(core::Float4), "Fluid.sorted_positions", err) ||
            !ensure_buffer(*device_, sorted_velocities_, static_cast<size_t>(capacity) * sizeof(core::Float4), "Fluid.sorted_velocities", err) ||
            !ensure_buffer(*device_, sorted_slots_, static_cast<size_t>(capacity) * sizeof(uint32_t), "Fluid.sorted_slots", err) ||
            !ensure_buffer(*device_, vorticity_, static_cast<size_t>(capacity) * sizeof(core::Float4), "Fluid.vorticity", err)) return false;
    }
    const FluidGridShape shape = make_grid_shape(*grid_state);
    const uint32_t required_table = std::max<uint32_t>(1u, shape.cell_count());
    if (required_table > table_size_) {
        table_size_ = required_table;
        const uint32_t blocks = (table_size_ + 1023u) / 1024u;
        if (!ensure_buffer(*device_, grid_counts_, static_cast<size_t>(table_size_) * sizeof(uint32_t), "Fluid.grid_counts", err) ||
            !ensure_buffer(*device_, grid_offsets_, static_cast<size_t>(table_size_ + 1u) * sizeof(uint32_t), "Fluid.grid_offsets", err) ||
            !ensure_buffer(*device_, grid_block_sums_, static_cast<size_t>(blocks) * sizeof(uint32_t), "Fluid.grid_block_sums", err) ||
            !ensure_buffer(*device_, grid_block_offsets_, static_cast<size_t>(blocks) * sizeof(uint32_t), "Fluid.grid_block_offsets", err)) return false;
    }
    return true;
}

bool FluidRigidModule::upload_emitters_and_outflows(std::string& err) {
    std::vector<core::Float4> emitter_data;
    std::vector<core::Uint4> emitter_meta;
    std::vector<core::Float4> outflow_data;
    std::vector<core::Uint4> outflow_meta;
    for (XpbdEntityId id : entity_order_) {
        const auto it = entities_.find(id);
        if (it == entities_.end()) continue;
        if (!it->second.phase1b_enabled) continue;
        for (const XpbdFluidEmitterSample& sample : it->second.emitters) {
            emitter_data.push_back(core::Float4{sample.position[0], sample.position[1], sample.position[2], it->second.particle_radius});
            emitter_data.push_back(core::Float4{sample.velocity[0], sample.velocity[1], sample.velocity[2], 0.0f});
            emitter_meta.push_back(core::Uint4{static_cast<uint32_t>(std::max<int32_t>(0, sample.frame_start)), static_cast<uint32_t>(std::max<int32_t>(0, sample.frame_end)), id, 0u});
        }
        for (const XpbdFluidOutflow& outflow : it->second.outflows) {
            outflow_data.push_back(core::Float4{outflow.center[0], outflow.center[1], outflow.center[2], 0.0f});
            outflow_data.push_back(core::Float4{outflow.inverse_basis[0], outflow.inverse_basis[1], outflow.inverse_basis[2], 0.0f});
            outflow_data.push_back(core::Float4{outflow.inverse_basis[3], outflow.inverse_basis[4], outflow.inverse_basis[5], 0.0f});
            outflow_data.push_back(core::Float4{outflow.inverse_basis[6], outflow.inverse_basis[7], outflow.inverse_basis[8], 0.0f});
            outflow_meta.push_back(core::Uint4{static_cast<uint32_t>(std::max<int32_t>(0, outflow.frame_start)), static_cast<uint32_t>(std::max<int32_t>(0, outflow.frame_end)), id, 0u});
        }
    }
    emitter_capacity_ = static_cast<uint32_t>(emitter_meta.size());
    outflow_capacity_ = static_cast<uint32_t>(outflow_meta.size());
    if (!ensure_buffer(*device_, emitter_data_, std::max<size_t>(1u, emitter_data.size()) * sizeof(core::Float4), "Fluid.emitter_data", err) ||
        !ensure_buffer(*device_, emitter_meta_, std::max<size_t>(1u, emitter_meta.size()) * sizeof(core::Uint4), "Fluid.emitter_meta", err) ||
        !ensure_buffer(*device_, outflow_data_, std::max<size_t>(1u, outflow_data.size()) * sizeof(core::Float4), "Fluid.outflow_data", err) ||
        !ensure_buffer(*device_, outflow_meta_, std::max<size_t>(1u, outflow_meta.size()) * sizeof(core::Uint4), "Fluid.outflow_meta", err)) return false;
    if (!emitter_data.empty() && !device_->upload_buffer(emitter_data_, 0, emitter_data.data(), emitter_data.size() * sizeof(core::Float4), err)) return false;
    if (!emitter_meta.empty() && !device_->upload_buffer(emitter_meta_, 0, emitter_meta.data(), emitter_meta.size() * sizeof(core::Uint4), err)) return false;
    if (!outflow_data.empty() && !device_->upload_buffer(outflow_data_, 0, outflow_data.data(), outflow_data.size() * sizeof(core::Float4), err)) return false;
    if (!outflow_meta.empty() && !device_->upload_buffer(outflow_meta_, 0, outflow_meta.data(), outflow_meta.size() * sizeof(core::Uint4), err)) return false;
    return true;
}

bool FluidRigidModule::initialize_free_list(std::string& err) {
    if (free_list_initialized_ || !particles_->has_fluid_storage) return true;
    const uint32_t used = particles_->count;
    std::vector<uint32_t> slots;
    slots.reserve(particles_->capacity > used ? particles_->capacity - used : 0u);
    for (uint32_t i = used; i < particles_->capacity; ++i) slots.push_back(i);
    if (!slots.empty() && !device_->upload_buffer(particles_->free_slots, 0, slots.data(), slots.size() * sizeof(uint32_t), err)) return false;
    const int32_t top = static_cast<int32_t>(slots.size());
    if (!device_->upload_buffer(particles_->free_top, 0, &top, sizeof(top), err)) return false;
    free_list_initialized_ = true;
    return true;
}

FluidParamsHost FluidRigidModule::make_params(const XpbdModuleContext& ctx, uint32_t substep_index) const {
    FluidParamsHost params{};
    params.rigid_count = rigids_ ? rigids_->count : 0u;
    params.bvh_node_count = shared_bvh_ ? shared_bvh_->node_count() : 0u;
    params.field_count = force_fields_ ? force_fields_->count : 0u;
    params.dt = ctx.substep_dt;
    params.inv_dt = ctx.substep_dt > 0.0f ? 1.0f / ctx.substep_dt : 0.0f;
    params.gravity_x = ctx.gravity[0];
    params.gravity_y = ctx.gravity[1];
    params.gravity_z = ctx.gravity[2];
    if (!has_phase1b_entity()) return params;
    auto it = entities_.end();
    for (XpbdEntityId id : entity_order_) {
        auto candidate = entities_.find(id);
        if (candidate != entities_.end() && candidate->second.phase1b_enabled) { it = candidate; break; }
    }
    if (it == entities_.end()) return params;
    const FluidRigidEntityState& state = it->second;
    const FluidGridShape shape = make_grid_shape(state);
    params.particle_offset = state.particle_offset;
    params.particle_count = state.particle_count;
    params.active_capacity = particles_ ? particles_->capacity : 0u;
    params.table_size = table_size_;
    params.grid_ny = shape.ny;
    params.grid_nz = shape.nz;
    params.frame_index = ctx.frame_index;
    params.rest_density = state.rest_density;
    params.particle_radius = state.particle_radius;
    params.support_radius = std::max(state.particle_radius * 4.0f, state.particle_radius + 1e-4f);
    params.compliance = std::max(0.0f, state.compliance);
    params.pair_separation = std::max(0.0f, state.pair_separation);
    params.relaxation = 0.8f;
    params.xsph_blend = state.xsph_blend;
    params.vorticity = state.vorticity;
    params.gravity_x = ctx.gravity[0];
    params.gravity_y = ctx.gravity[1];
    params.gravity_z = ctx.gravity[2];
    params.domain_min_x = state.domain_lower[0];
    params.domain_min_y = state.domain_lower[1];
    params.domain_min_z = state.domain_lower[2];
    params.domain_max_x = state.domain_upper[0];
    params.domain_max_y = state.domain_upper[1];
    params.domain_max_z = state.domain_upper[2];
    params.fluid_entity_id = state.id;
    params.emitter_count = emitter_capacity_;
    params.outflow_count = outflow_capacity_;
    (void)substep_index;
    return params;
}

uint32_t FluidRigidModule::particle_span(const FluidParamsHost& params) const {
    if (!particles_) return 0u;
    if (params.emitter_count > 0u) return params.active_capacity;
    return std::min(params.active_capacity, particles_->count);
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

bool FluidRigidModule::rebuild_grid(const FluidParamsHost& params, std::string& err) {
    const rhi::RhiBuffer buffers[13] = {
        particles_->pred_pos, particles_->vel, particles_->active, particles_->meta,
        grid_keys_, grid_counts_, grid_offsets_, grid_write_offsets_, grid_block_sums_, grid_block_offsets_,
        sorted_positions_, sorted_velocities_, sorted_slots_,
    };
    const uint32_t span = particle_span(params);
    const uint32_t blocks = (params.table_size + 1023u) / 1024u;
    if (!dispatch(KERNEL_FLUID_GRID_CLEAR, std::max(span, params.table_size), buffers, 13u, params, err) ||
        !dispatch(KERNEL_FLUID_GRID_COUNT, span, buffers, 13u, params, err) ||
        !dispatch(KERNEL_FLUID_GRID_SCAN_BLOCKS, blocks * 256u, buffers, 13u, params, err) ||
        !dispatch(KERNEL_FLUID_GRID_SCAN_TOP, 256u, buffers, 13u, params, err) ||
        !dispatch(KERNEL_FLUID_GRID_SCAN_ADD, params.table_size, buffers, 13u, params, err) ||
        !dispatch(KERNEL_FLUID_GRID_SCATTER, span, buffers, 13u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::refresh_sorted(const FluidParamsHost& params, std::string& err) {
    const rhi::RhiBuffer buffers[13] = {
        particles_->pred_pos, particles_->vel, particles_->active, particles_->meta,
        grid_keys_, grid_counts_, grid_offsets_, grid_write_offsets_, grid_block_sums_, grid_block_offsets_,
        sorted_positions_, sorted_velocities_, sorted_slots_,
    };
    if (!dispatch(KERNEL_FLUID_GRID_REFRESH, particle_span(params), buffers, 13u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::on_frame_prep(XpbdModuleContext& ctx, std::string& err) {
    if (!has_phase1b_entity()) return true;
    if (!ensure_buffers(err) || !upload_emitters_and_outflows(err) || !initialize_free_list(err)) return false;
    if (force_fields_ && ctx.force_fields && !force_fields_->upload(*device_, *ctx.force_fields, err)) return false;
    if (shared_bvh_ && !shared_bvh_->empty() && !shared_bvh_->upload(*device_, err)) return false;
    return true;
}

bool FluidRigidModule::on_predict(XpbdModuleContext& ctx, std::string& err) {
    const FluidParamsHost params = make_params(ctx, ctx.substep_index);
    if (!has_phase1b_entity() && params.rigid_count == 0u) return true;
    if (!has_phase1b_entity()) {
        const rhi::RhiBuffer body_buffers[9] = {
            particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
            rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigids_->drag_impulse,
        };
        if (!dispatch(KERNEL_FLUID_BODY_PREDICT, params.rigid_count, body_buffers, 9u, params, err)) return false;
        batch_->barrier();
        return true;
    }
    const rhi::RhiBuffer emit_buffers[14] = {
        particles_->active, particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel,
        particles_->ext_force, particles_->meta, particles_->lambda_density, particles_->free_slots, particles_->free_top,
        emitter_data_, emitter_meta_, outflow_data_, outflow_meta_,
    };
    const uint32_t span = particle_span(params);
    if (params.outflow_count > 0u && !dispatch(KERNEL_FLUID_OUTFLOW, span, emit_buffers, 14u, params, err)) return false;
    if (params.emitter_count > 0u && !dispatch(KERNEL_FLUID_INFLOW, params.emitter_count, emit_buffers, 14u, params, err)) return false;

    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigids_->drag_impulse,
    };
    if (params.rigid_count > 0u && !dispatch(KERNEL_FLUID_BODY_PREDICT, params.rigid_count, body_buffers, 9u, params, err)) return false;

    const rhi::RhiBuffer predict_buffers[19] = {
        particles_->pos, particles_->prev_pos, particles_->pred_pos, particles_->vel, particles_->ext_force,
        particles_->meta, particles_->active, force_fields_ ? force_fields_->data : rhi::RhiBuffer{}, force_fields_ ? force_fields_->meta : rhi::RhiBuffer{},
        shared_bvh_ ? shared_bvh_->gpu.bounds : rhi::RhiBuffer{}, shared_bvh_ ? shared_bvh_->gpu.topology : rhi::RhiBuffer{},
        shared_bvh_ ? shared_bvh_->gpu.triangles : rhi::RhiBuffer{}, shared_bvh_ ? shared_bvh_->gpu.vertices : rhi::RhiBuffer{},
        shared_bvh_ ? shared_bvh_->gpu.previous_vertices : rhi::RhiBuffer{}, shared_bvh_ ? shared_bvh_->gpu.surface_velocity : rhi::RhiBuffer{},
        shared_bvh_ ? shared_bvh_->gpu.collider_props : rhi::RhiBuffer{}, shared_bvh_ ? shared_bvh_->gpu.triangle_open_masks : rhi::RhiBuffer{},
        shared_bvh_ ? shared_bvh_->gpu.pseudo_normals : rhi::RhiBuffer{}, shared_bvh_ ? shared_bvh_->gpu.component_host_masks : rhi::RhiBuffer{},
    };
    if (!dispatch(KERNEL_FLUID_PREDICT, span, predict_buffers, 19u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool FluidRigidModule::on_broadphase(XpbdModuleContext& ctx, std::string& err) {
    if (!has_phase1b_entity()) return true;
    const FluidParamsHost params = make_params(ctx, ctx.substep_index);
    return rebuild_grid(params, err);
}

bool FluidRigidModule::on_solve_iter(XpbdModuleContext& ctx, uint32_t iter, std::string& err) {
    if (!has_phase1b_entity()) return true;
    const FluidParamsHost params = make_params(ctx, ctx.substep_index);
    if (iter > 0u && !refresh_sorted(params, err)) return false;
    const rhi::RhiBuffer density_buffers[5] = {
        particles_->lambda_density, particles_->pos_delta, sorted_positions_, sorted_slots_, grid_offsets_,
    };
    if (!dispatch(KERNEL_FLUID_DENSITY, particle_span(params), density_buffers, 5u, params, err)) return false;
    batch_->barrier();

    const rhi::RhiBuffer correct_buffers[14] = {
        particles_->pred_pos, particles_->pos_delta, sorted_slots_, grid_offsets_,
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
    if (!dispatch(KERNEL_FLUID_CORRECT, particle_span(params), correct_buffers, 14u, params, err)) return false;
    batch_->barrier();

    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigids_->drag_impulse,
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
    FluidParamsHost params = make_params(ctx, ctx.substep_index);
    if (!has_phase1b_entity()) {
        if (ctx.coupling_rigid_active && params.rigid_count > 0u) {
            const rhi::RhiBuffer body_buffers[9] = {
                particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
                rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigids_->drag_impulse,
            };
            if (!dispatch(KERNEL_FLUID_BODY_COMMIT, params.rigid_count, body_buffers, 9u, params, err)) return false;
            batch_->barrier();
        }
        return true;
    }
    const rhi::RhiBuffer post_buffers[10] = {
        particles_->active, particles_->vel, particles_->pred_pos, sorted_positions_, sorted_velocities_, sorted_slots_, grid_offsets_, particles_->meta,
        particles_->pos, particles_->prev_pos,
    };
    const uint32_t span = particle_span(params);
    if (!dispatch(KERNEL_FLUID_COMMIT, span, post_buffers, 10u, params, err)) return false;
    const rhi::RhiBuffer body_buffers[9] = {
        particles_->active, particles_->pred_pos, particles_->meta, particles_->vel,
        rigids_->states, rigids_->sdf_pool, rigids_->schur_A, rigids_->schur_g, rigids_->drag_impulse,
    };
    if (params.rigid_count > 0u && !dispatch(KERNEL_FLUID_BODY_COMMIT, params.rigid_count, body_buffers, 9u, params, err)) return false;
    batch_->barrier();
    if (params.xsph_blend > 0.0f || params.vorticity > 0.0f) {
        if (!refresh_sorted(params, err)) return false;
        const rhi::RhiBuffer post_neighbor_buffers[11] = {
            particles_->active, particles_->vel, particles_->pred_pos, sorted_positions_, sorted_velocities_, sorted_slots_, grid_offsets_, particles_->meta,
            particles_->pos, particles_->prev_pos, vorticity_,
        };
        if (params.vorticity > 0.0f && !dispatch(KERNEL_FLUID_VORTICITY, span, post_neighbor_buffers, 11u, params, err)) return false;
        if (params.vorticity > 0.0f) batch_->barrier();
        if (!dispatch(KERNEL_FLUID_VELOCITY_POST, span, post_neighbor_buffers, 11u, params, err)) return false;
        if (params.rigid_count > 0u) batch_->barrier();
    }
    if (params.rigid_count > 0u) {
        if (!dispatch(KERNEL_FLUID_BODY_DRAG_GATHER, span, body_buffers, 9u, params, err)) return false;
        batch_->barrier();
        if (!dispatch(KERNEL_FLUID_BODY_DRAG_APPLY, params.rigid_count, body_buffers, 9u, params, err)) return false;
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
    if (semantic == XPBD_BUFFER_ACTIVE) {
        out_offset = 0;
        out_bytes = static_cast<size_t>(particles_->capacity) * stride;
    } else if (it->second.phase1b_enabled) {
        out_offset = static_cast<size_t>(it->second.particle_offset) * stride;
        out_bytes = static_cast<size_t>(particles_->capacity - it->second.particle_offset) * stride;
    } else {
        out_offset = static_cast<size_t>(it->second.particle_offset) * stride;
        out_bytes = static_cast<size_t>(it->second.particle_count) * stride;
    }
    return true;
}

} // namespace xpbd::modules
