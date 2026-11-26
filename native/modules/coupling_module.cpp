// SPDX-License-Identifier: GPL-2.0-or-later

#include "coupling_module.h"

#include "../core/world.h"
#include "cloth_hair_module.h"
#include "fluid_rigid_module.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace xpbd::modules {
namespace {

constexpr uint32_t KERNEL_COUPLING_SURFACE_CLEAR = 52u;
constexpr uint32_t KERNEL_COUPLING_SURFACE_BUILD = 53u;
constexpr uint32_t KERNEL_COUPLING_WETNESS_PREDICT = 54u;
constexpr uint32_t KERNEL_COUPLING_FLUID_CLOTH_SOLVE = 55u;
constexpr uint32_t KERNEL_COUPLING_CLOTH_RIGID_SOLVE = 56u;
constexpr uint32_t KERNEL_COUPLING_RIGID_PROJECT = 57u;
constexpr uint32_t KERNEL_COUPLING_APPLY_ACCUM = 58u;
constexpr uint32_t KERNEL_COUPLING_POST_VELOCITY = 59u;
constexpr uint32_t KERNEL_COUPLING_RIGID_VELOCITY = 60u;
constexpr uint32_t KERNEL_COUPLING_ATTACHMENT_VELOCITY = 61u;
constexpr uint32_t KERNEL_COUPLING_RIGID_DRAG_APPLY = 62u;

uint32_t next_pow2(uint32_t value) {
    uint32_t result = 1u;
    while (result < std::max(value, 1u)) result <<= 1u;
    return result;
}

bool ensure_buffer(
    rhi::RhiDevice& device,
    rhi::RhiBuffer& buffer,
    size_t bytes,
    const char* label,
    std::string& err
) {
    if (buffer.valid() && buffer.byte_size >= bytes) return true;
    device.destroy_buffer(buffer);
    buffer = device.create_buffer(std::max<size_t>(bytes, 16u), rhi::RHI_BUFFER_DEFAULT, label, err);
    return buffer.valid();
}

} // namespace

CouplingModule::~CouplingModule() {
    if (!device_) return;
    device_->destroy_buffer(surface_primitives_);
    device_->destroy_buffer(surface_hash_heads_);
    device_->destroy_buffer(surface_hash_next_);
    device_->destroy_buffer(accum_);
    device_->destroy_buffer(attachment_meta_);
    device_->destroy_buffer(attachment_offsets_);
}

bool CouplingModule::on_register(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.device || !ctx.batch || !ctx.particles || !ctx.rigids) {
        err = "Coupling module requires device, command batch, particle pool and rigid pool";
        return false;
    }
    device_ = ctx.device;
    batch_ = ctx.batch;
    particles_ = ctx.particles;
    rigids_ = ctx.rigids;
    shared_bvh_ = ctx.shared_bvh;
    return true;
}

bool CouplingModule::add_entity(
    XpbdEntityId id,
    XpbdEntityKind kind,
    uint32_t particle_offset,
    const PreparedClothHair& prepared,
    std::string& err
) {
    if (!device_ || !particles_ || id == 0 || (kind != XPBD_ENTITY_CLOTH && kind != XPBD_ENTITY_HAIR)) {
        err = "Invalid Coupling entity registration";
        return false;
    }
    CouplingSurfaceEntityState state{};
    state.id = id;
    state.kind = kind;
    state.particle_offset = particle_offset;
    state.particle_count = static_cast<uint32_t>(prepared.topology.num_sim_verts);
    state.phase_mask = kind == XPBD_ENTITY_HAIR ? XPBD_PHASE_HAIR : XPBD_PHASE_CLOTH;
    float max_prim_r = 0.02f;
    if (prepared.has_topology) {
        state.primitives.reserve(prepared.sim_triangles.size() / 3u);
        const auto& sim_pos = prepared.topology.sim_pos;
        const size_t num_verts = sim_pos.size() / 3u;
        for (size_t i = 0; i + 2u < prepared.sim_triangles.size(); i += 3u) {
            const uint32_t a = prepared.sim_triangles[i + 0u];
            const uint32_t b = prepared.sim_triangles[i + 1u];
            const uint32_t c = prepared.sim_triangles[i + 2u];
            state.primitives.push_back(core::Uint4{
                particle_offset + a,
                particle_offset + b,
                particle_offset + c,
                id,
            });
            if (a < num_verts && b < num_verts && c < num_verts) {
                const float ax = sim_pos[a * 3u + 0u], ay = sim_pos[a * 3u + 1u], az = sim_pos[a * 3u + 2u];
                const float bx = sim_pos[b * 3u + 0u], by = sim_pos[b * 3u + 1u], bz = sim_pos[b * 3u + 2u];
                const float cx = sim_pos[c * 3u + 0u], cy = sim_pos[c * 3u + 1u], cz = sim_pos[c * 3u + 2u];
                const float mx = (b == c) ? 0.5f * (ax + bx) : (ax + bx + cx) / 3.0f;
                const float my = (b == c) ? 0.5f * (ay + by) : (ay + by + cy) / 3.0f;
                const float mz = (b == c) ? 0.5f * (az + bz) : (az + bz + cz) / 3.0f;
                const auto dist = [&](float px, float py, float pz) {
                    const float dx = px - mx, dy = py - my, dz = pz - mz;
                    return std::sqrt(dx * dx + dy * dy + dz * dz);
                };
                max_prim_r = std::max(max_prim_r, std::max({dist(ax, ay, az), dist(bx, by, bz), dist(cx, cy, cz)}));
            }
        }
    }
    state.max_primitive_radius = max_prim_r;
    surface_entities_[id] = std::move(state);
    if (std::find(surface_order_.begin(), surface_order_.end(), id) == surface_order_.end()) {
        surface_order_.push_back(id);
    }
    primitives_dirty_ = true;
    return rebuild_host_primitives(err);
}

bool CouplingModule::refresh_entity_surface(
    XpbdEntityId id,
    uint32_t particle_offset,
    uint32_t particle_count,
    const core::Uint4* triangles,
    uint32_t triangle_count,
    std::string& err
) {
    if (!core::assert_no_active_mappings(*device_, "Refresh coupling surface", err)) return false;
    auto it = surface_entities_.find(id);
    if (it == surface_entities_.end() || (triangle_count && !triangles)) {
        err = "Invalid coupling surface refresh";
        return false;
    }
    auto& state = it->second;
    const uint32_t old_offset = state.particle_offset;
    const uint32_t old_count = state.particle_count;
    if (old_offset != particle_offset) {
        for (auto& meta : host_attachment_meta_) {
            if (meta.z != id || meta.x < old_offset || meta.x - old_offset >= old_count) continue;
            meta.x = particle_offset + (meta.x - old_offset);
        }
        attachments_dirty_ = true;
    }
    state.particle_offset = particle_offset;
    state.particle_count = particle_count;
    state.primitives.clear();
    if (triangle_count) state.primitives.assign(triangles, triangles + triangle_count);
    primitives_dirty_ = true;
    return rebuild_host_primitives(err);
}

bool CouplingModule::rebuild_host_primitives(std::string& /*err*/) {
    host_primitives_.clear();
    for (XpbdEntityId id : surface_order_) {
        auto it = surface_entities_.find(id);
        if (it == surface_entities_.end()) continue;
        host_primitives_.insert(host_primitives_.end(), it->second.primitives.begin(), it->second.primitives.end());
    }
    primitives_dirty_ = true;
    return true;
}

bool CouplingModule::remove_entity(XpbdEntityId id) {
    if (surface_entities_.erase(id) == 0) return false;
    surface_order_.erase(std::remove(surface_order_.begin(), surface_order_.end(), id), surface_order_.end());
    std::vector<core::Uint4> retained_meta;
    std::vector<core::Float4> retained_offsets;
    retained_meta.reserve(host_attachment_meta_.size());
    retained_offsets.reserve(host_attachment_offsets_.size());
    for (size_t i = 0; i < host_attachment_meta_.size(); ++i) {
        if (host_attachment_meta_[i].z == id) continue;
        retained_meta.push_back(host_attachment_meta_[i]);
        if (i < host_attachment_offsets_.size()) retained_offsets.push_back(host_attachment_offsets_[i]);
    }
    host_attachment_meta_.swap(retained_meta);
    host_attachment_offsets_.swap(retained_offsets);
    attachments_dirty_ = true;
    std::string ignored;
    rebuild_host_primitives(ignored);
    return true;
}

bool CouplingModule::attach_particles_to_rigid(
    XpbdEntityId owner_entity,
    uint32_t particle_offset,
    uint32_t particle_count,
    uint32_t owner_phase_mask,
    uint32_t rigid_index,
    const uint32_t* particle_indices,
    const float* local_offsets_xyz,
    uint32_t count,
    float compliance,
    std::string& err
) {
    if (owner_entity == 0 || particle_count == 0 || rigid_index >= rigids_->count) {
        err = "Invalid rigid attachment entity or rigid index";
        return false;
    }
    if (count == 0) return true;
    if (!particle_indices || !local_offsets_xyz || !std::isfinite(compliance) || compliance < 0.0f) {
        err = "Rigid attachment requires particle indices, local offsets and finite non-negative compliance";
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (particle_indices[i] >= particle_count) {
            err = "Rigid attachment particle index is outside the cloth/hair entity";
            return false;
        }
    }
    host_attachment_meta_.reserve(host_attachment_meta_.size() + count);
    host_attachment_offsets_.reserve(host_attachment_offsets_.size() + count);
    for (uint32_t i = 0; i < count; ++i) {
        host_attachment_meta_.push_back(core::Uint4{
            particle_offset + particle_indices[i], rigid_index, owner_entity, owner_phase_mask,
        });
        host_attachment_offsets_.push_back(core::Float4{
            local_offsets_xyz[i * 3u + 0u],
            local_offsets_xyz[i * 3u + 1u],
            local_offsets_xyz[i * 3u + 2u],
            compliance,
        });
    }
    attachments_dirty_ = true;
    return true;
}

bool CouplingModule::has_surface_phase(uint32_t phase_mask) const {
    for (const auto& [id, state] : surface_entities_) {
        (void)id;
        if (state.phase_mask == phase_mask && !state.primitives.empty()) return true;
    }
    return false;
}

bool CouplingModule::fluid_cloth_active(const XpbdCouplingConfig& cfg) const {
    if (!fluid_module_ || !fluid_module_->has_fluid_entity()) return false;
    return ((cfg.flags & XPBD_COUPLING_ENABLE_FLUID_CLOTH) != 0u && has_surface_phase(XPBD_PHASE_CLOTH)) ||
           ((cfg.flags & XPBD_COUPLING_ENABLE_FLUID_HAIR) != 0u && has_surface_phase(XPBD_PHASE_HAIR));
}

bool CouplingModule::cloth_rigid_active(const XpbdCouplingConfig& cfg) const {
    if (!rigids_ || rigids_->count == 0) return false;
    bool active = (cfg.flags & XPBD_COUPLING_ENABLE_CLOTH_RIGID) != 0u && has_surface_phase(XPBD_PHASE_CLOTH);
    active = active || ((cfg.flags & XPBD_COUPLING_ENABLE_HAIR_RIGID) != 0u && has_surface_phase(XPBD_PHASE_HAIR));
    if (!active) {
        for (const core::Uint4& meta : host_attachment_meta_) {
            if ((meta.w & XPBD_PHASE_CLOTH) != 0u && (cfg.flags & XPBD_COUPLING_ENABLE_CLOTH_RIGID) != 0u) return true;
            if ((meta.w & XPBD_PHASE_HAIR) != 0u && (cfg.flags & XPBD_COUPLING_ENABLE_HAIR_RIGID) != 0u) return true;
        }
    }
    return active;
}

bool CouplingModule::active_for_context(const XpbdCouplingConfig& cfg) const {
    return fluid_cloth_active(cfg) || cloth_rigid_active(cfg);
}

bool CouplingModule::rigid_active_for_context(const XpbdCouplingConfig& cfg) const {
    return cloth_rigid_active(cfg);
}

bool CouplingModule::ensure_buffers(const XpbdCouplingConfig& cfg, std::string& err) {
    if (!active_for_context(cfg)) return true;
    if (!particles_->enable_pin_storage(*device_, err)) return false;
    if (fluid_cloth_active(cfg) && !particles_->enable_wetness_storage(*device_, err)) return false;

    const uint32_t primitive_count = static_cast<uint32_t>(host_primitives_.size());
    if (primitive_count > primitive_capacity_) {
        const uint32_t old_capacity = primitive_capacity_;
        primitive_capacity_ = core::next_grown_capacity(old_capacity, primitive_count, 256u);
        if (!core::grow_gpu_buffer(
                *device_, surface_primitives_, static_cast<size_t>(old_capacity) * sizeof(core::Uint4),
                static_cast<size_t>(primitive_capacity_) * sizeof(core::Uint4), "Coupling.surface_primitives", err) ||
            !core::grow_gpu_buffer(
                *device_, surface_hash_next_, static_cast<size_t>(old_capacity) * sizeof(uint32_t),
                static_cast<size_t>(primitive_capacity_) * sizeof(uint32_t), "Coupling.surface_hash_next", err)) return false;
        primitives_dirty_ = true;
    }
    const uint32_t required_hash = next_pow2(std::max(primitive_count * 2u, 1u));
    if (required_hash > surface_hash_capacity_) {
        surface_hash_capacity_ = required_hash;
        if (!ensure_buffer(*device_, surface_hash_heads_, static_cast<size_t>(surface_hash_capacity_) * sizeof(uint32_t), "Coupling.surface_hash_heads", err)) return false;
    }

    const uint32_t required_accum = std::max<uint32_t>(particles_->capacity, 1u);
    if (required_accum > accum_capacity_) {
        const uint32_t old_capacity = accum_capacity_;
        accum_capacity_ = core::next_grown_capacity(old_capacity, required_accum, 256u);
        const size_t old_bytes = static_cast<size_t>(old_capacity) * 8u * sizeof(uint32_t);
        const size_t new_bytes = static_cast<size_t>(accum_capacity_) * 8u * sizeof(uint32_t);
        if (!core::grow_gpu_buffer(*device_, accum_, old_bytes, new_bytes, "Coupling.accum", err)) return false;
        if (!device_->zero_buffer(accum_, old_bytes, new_bytes - old_bytes, err)) return false;
    }

    const uint32_t attachment_count = static_cast<uint32_t>(host_attachment_meta_.size());
    if (attachment_count > attachment_capacity_) {
        const uint32_t old_capacity = attachment_capacity_;
        attachment_capacity_ = core::next_grown_capacity(old_capacity, attachment_count, 64u);
        if (!core::grow_gpu_buffer(
                *device_, attachment_meta_, static_cast<size_t>(old_capacity) * sizeof(core::Uint4),
                static_cast<size_t>(attachment_capacity_) * sizeof(core::Uint4), "Coupling.attachment_meta", err) ||
            !core::grow_gpu_buffer(
                *device_, attachment_offsets_, static_cast<size_t>(old_capacity) * sizeof(core::Float4),
                static_cast<size_t>(attachment_capacity_) * sizeof(core::Float4), "Coupling.attachment_offsets", err)) return false;
        attachments_dirty_ = true;
    }

    if (primitives_dirty_ && primitive_count > 0u) {
        if (!device_->upload_buffer(surface_primitives_, 0, host_primitives_.data(), static_cast<size_t>(primitive_count) * sizeof(core::Uint4), err)) return false;
        primitives_dirty_ = false;
    }
    if (attachments_dirty_) {
        if (!upload_attachments(err)) return false;
        attachments_dirty_ = false;
    }
    return true;
}

bool CouplingModule::upload_attachments(std::string& err) {
    if (host_attachment_meta_.empty()) return true;
    if (!device_->upload_buffer(
            attachment_meta_, 0, host_attachment_meta_.data(), host_attachment_meta_.size() * sizeof(core::Uint4), err) ||
        !device_->upload_buffer(
            attachment_offsets_, 0, host_attachment_offsets_.data(), host_attachment_offsets_.size() * sizeof(core::Float4), err)) return false;
    return true;
}

CouplingParamsHost CouplingModule::make_params(const XpbdModuleContext& ctx, uint32_t stage) const {
    CouplingParamsHost p{};
    p.particle_count = particles_ ? particles_->count : 0u;
    const uint32_t fluid_span = fluid_module_ ? fluid_module_->active_particle_span() : p.particle_count;
    const uint32_t cap = particles_ ? particles_->capacity : 0u;
    p.particle_capacity = std::min(cap, std::max(p.particle_count, fluid_span));
    p.surface_count = static_cast<uint32_t>(host_primitives_.size());
    p.surface_table_size = surface_hash_capacity_;
    p.rigid_count = rigids_ ? rigids_->count : 0u;
    p.attachment_count = static_cast<uint32_t>(host_attachment_meta_.size());
    p.flags = ctx.coupling ? ctx.coupling->flags : 0u;
    p.stage = stage;
    p.dt = ctx.substep_dt;
    p.inv_dt = ctx.substep_dt > 0.0f ? 1.0f / ctx.substep_dt : 0.0f;
    p.surface_thickness = 0.0035f;

    float max_prim_r = 0.02f;
    for (const auto& [id, state] : surface_entities_) {
        (void)id;
        max_prim_r = std::max(max_prim_r, state.max_primitive_radius);
    }
    const float fluid_r = fluid_module_ ? fluid_module_->active_particle_radius() : 0.02f;
    const float fluid_rho = fluid_module_ ? fluid_module_->active_rest_density() : 1000.0f;
    const float fluid_mass = std::max(fluid_rho, 1e-4f) * (8.0f * fluid_r * fluid_r * fluid_r);
    p.fluid_inv_mass = 1.0f / std::max(fluid_mass, 1e-8f);
    p.surface_cell_size = std::max(max_prim_r * 1.15f + fluid_r * 2.5f + p.surface_thickness, 0.05f);

    if (fluid_module_ && fluid_module_->has_fluid_entity()) {
        float dmin[3] = {-1.0e6f, -1.0e6f, -1.0e6f};
        float dmax[3] = {1.0e6f, 1.0e6f, 1.0e6f};
        fluid_module_->active_domain_bounds(dmin, dmax);
        p.domain_min_x = dmin[0];
        p.domain_min_y = dmin[1];
        p.domain_min_z = dmin[2];
        p.domain_max_x = dmax[0];
        p.domain_max_y = dmax[1];
        p.domain_max_z = dmax[2];
    }

    if (ctx.coupling) {
        const XpbdCouplingConfig& cfg = *ctx.coupling;
        p.compliance = std::max(0.0f, cfg.fluid_cloth_compliance);
        p.fluid_drag = std::max(0.0f, cfg.fluid_cloth_drag);
        p.buoyancy = cfg.fluid_buoyancy;
        p.wetness_rate = std::max(0.0f, cfg.wetness_accumulation_rate);
        p.wetness_mass_multiplier = std::max(0.0f, cfg.wetness_mass_multiplier);
        p.max_effective_mass_ratio = std::max(1.0f, cfg.max_effective_mass_ratio);
        p.rigid_compliance = std::max(0.0f, cfg.cloth_rigid_compliance);
        p.rigid_friction = std::max(0.0f, cfg.cloth_rigid_friction);
        p.max_rigid_mass_ratio = std::max(1.0f, cfg.max_rigid_mass_ratio);
        p.max_position_correction = std::max(0.0f, cfg.max_position_correction);
    }
    p.gravity_x = ctx.gravity[0];
    p.gravity_y = ctx.gravity[1];
    p.gravity_z = ctx.gravity[2];
    return p;
}

void CouplingModule::make_common_buffers(rhi::RhiBuffer (&buffers)[18]) const {
    buffers[0] = surface_primitives_;
    buffers[1] = particles_ ? particles_->pred_pos : rhi::RhiBuffer{};
    buffers[2] = particles_ ? particles_->pos : rhi::RhiBuffer{};
    buffers[3] = particles_ ? particles_->vel : rhi::RhiBuffer{};
    buffers[4] = particles_ ? particles_->meta : rhi::RhiBuffer{};
    buffers[5] = particles_ && particles_->active.valid() ? particles_->active : rhi::RhiBuffer{};
    buffers[6] = particles_ && particles_->wetness.valid() ? particles_->wetness : rhi::RhiBuffer{};
    buffers[7] = accum_;
    buffers[8] = surface_hash_heads_;
    buffers[9] = surface_hash_next_;
    buffers[10] = rigids_ ? rigids_->states : rhi::RhiBuffer{};
    buffers[11] = rigids_ ? rigids_->schur_A : rhi::RhiBuffer{};
    buffers[12] = rigids_ ? rigids_->schur_g : rhi::RhiBuffer{};
    buffers[13] = rigids_ ? rigids_->drag_impulse : rhi::RhiBuffer{};
    buffers[14] = attachment_meta_;
    buffers[15] = attachment_offsets_;
    buffers[16] = rigids_ && rigids_->sdf_pool.valid() ? rigids_->sdf_pool : rhi::RhiBuffer{};
    buffers[17] = particles_ && particles_->pin_target.valid() ? particles_->pin_target : rhi::RhiBuffer{};
}

bool CouplingModule::dispatch(
    uint32_t kernel_id,
    uint32_t thread_count,
    const rhi::RhiBuffer* buffers,
    uint32_t buffer_count,
    const CouplingParamsHost& params,
    std::string& err
) {
    if (thread_count == 0u) return true;
    const rhi::RhiPipeline* pipeline = device_->get_pipeline(kernel_id);
    if (!pipeline) {
        err = "Missing Coupling Slang pipeline " + std::to_string(kernel_id);
        return false;
    }
    return batch_->dispatch(*pipeline, thread_count, buffers, buffer_count, &params, sizeof(params), err);
}

bool CouplingModule::on_frame_prep(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.coupling_active || !ctx.coupling) return true;
    return ensure_buffers(*ctx.coupling, err);
}

bool CouplingModule::on_predict(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.coupling_active || !ctx.coupling || !fluid_cloth_active(*ctx.coupling)) return true;
    rhi::RhiBuffer buffers[18]{};
    make_common_buffers(buffers);
    const CouplingParamsHost params = make_params(ctx);
    if (!dispatch(KERNEL_COUPLING_WETNESS_PREDICT, params.particle_count, buffers, 18u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool CouplingModule::on_broadphase(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.coupling_active || !ctx.coupling || !fluid_cloth_active(*ctx.coupling) || host_primitives_.empty()) return true;
    rhi::RhiBuffer buffers[18]{};
    make_common_buffers(buffers);
    const CouplingParamsHost params = make_params(ctx);
    if (!dispatch(KERNEL_COUPLING_SURFACE_CLEAR, params.surface_table_size, buffers, 18u, params, err)) return false;
    batch_->barrier();
    if (!dispatch(KERNEL_COUPLING_SURFACE_BUILD, params.surface_count, buffers, 18u, params, err)) return false;
    batch_->barrier();
    return true;
}

bool CouplingModule::on_solve_iter(XpbdModuleContext& ctx, uint32_t /*iter*/, std::string& err) {
    if (!ctx.coupling_active || !ctx.coupling) return true;
    const bool fluid_cloth = fluid_cloth_active(*ctx.coupling) && !host_primitives_.empty();
    const bool rigid = cloth_rigid_active(*ctx.coupling);
    if (!fluid_cloth && !rigid) return true;

    rhi::RhiBuffer buffers[18]{};
    make_common_buffers(buffers);
    CouplingParamsHost params = make_params(ctx, 0u);
    if (fluid_cloth) {
        if (!dispatch(KERNEL_COUPLING_FLUID_CLOTH_SOLVE, params.particle_capacity, buffers, 18u, params, err)) return false;
        batch_->barrier();
    }
    if (rigid) {
        params.stage = 0u;
        if (!dispatch(
                KERNEL_COUPLING_CLOTH_RIGID_SOLVE,
                std::max(params.particle_count, params.attachment_count), buffers, 18u, params, err)) return false;
        batch_->barrier();
        if (!dispatch(KERNEL_COUPLING_RIGID_PROJECT, params.rigid_count, buffers, 18u, params, err)) return false;
        batch_->barrier();
    }
    params.stage = 0u;
    const uint32_t apply_span = fluid_cloth ? params.particle_capacity : params.particle_count;
    if (!dispatch(KERNEL_COUPLING_APPLY_ACCUM, apply_span, buffers, 18u, params, err)) return false;
    batch_->barrier();
    if (rigid && params.attachment_count > 0u) {
        params.stage = 1u;
        if (!dispatch(KERNEL_COUPLING_CLOTH_RIGID_SOLVE, params.attachment_count, buffers, 18u, params, err)) return false;
        batch_->barrier();
    }
    return true;
}

bool CouplingModule::on_post_vel(XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.coupling_active || !ctx.coupling) return true;
    const bool fluid_cloth = fluid_cloth_active(*ctx.coupling) && !host_primitives_.empty();
    const bool rigid = cloth_rigid_active(*ctx.coupling);
    if (!fluid_cloth && !rigid) return true;

    rhi::RhiBuffer buffers[18]{};
    make_common_buffers(buffers);
    const uint32_t post_stage = (fluid_cloth && particles_->wetness.valid()) ? 2u : 1u;
    const CouplingParamsHost params = make_params(ctx, post_stage);
    if (fluid_cloth && !dispatch(KERNEL_COUPLING_POST_VELOCITY, params.particle_capacity, buffers, 18u, params, err)) return false;
    if (rigid && !dispatch(KERNEL_COUPLING_RIGID_VELOCITY, params.particle_count, buffers, 18u, params, err)) return false;
    if (rigid && params.attachment_count > 0u && !dispatch(KERNEL_COUPLING_ATTACHMENT_VELOCITY, params.attachment_count, buffers, 18u, params, err)) return false;
    batch_->barrier();
    const uint32_t apply_span = fluid_cloth ? params.particle_capacity : params.particle_count;
    if (!dispatch(KERNEL_COUPLING_APPLY_ACCUM, apply_span, buffers, 18u, params, err)) return false;
    batch_->barrier();
    if (rigid) {
        if (!dispatch(KERNEL_COUPLING_RIGID_DRAG_APPLY, params.rigid_count, buffers, 18u, params, err)) return false;
        batch_->barrier();
    }
    return true;
}

bool CouplingModule::on_frame_finish(XpbdModuleContext& /*ctx*/, std::string& /*err*/) {
    return true;
}

bool CouplingModule::map_buffer(
    XpbdEntityId id,
    XpbdBufferSemantic semantic,
    rhi::RhiBuffer& out_buffer,
    size_t& out_offset,
    size_t& out_bytes,
    uint32_t& out_stride,
    std::string& err
) {
    if (semantic != XPBD_BUFFER_WETNESS) {
        err = "Requested semantic is not owned by Coupling";
        return false;
    }
    auto it = surface_entities_.find(id);
    if (it == surface_entities_.end() || !particles_->wetness.valid()) {
        err = "Wetness requires an active Phase 2A fluid/cloth or fluid/hair coupling";
        return false;
    }
    out_buffer = particles_->wetness;
    out_stride = sizeof(float);
    out_offset = static_cast<size_t>(it->second.particle_offset) * out_stride;
    out_bytes = static_cast<size_t>(it->second.particle_count) * out_stride;
    return true;
}

} // namespace xpbd::modules
