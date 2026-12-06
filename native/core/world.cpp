// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Unified World Core & C ABI v1.0 Exports

#include "world.h"
#include "../modules/cloth_hair_module.h"
#include "../modules/coupling_module.h"
#include "../modules/fluid_rigid_module.h"
#include "../modules/rigid_joint_module.h"
#include "../modules/soft_body_module.h"
#include "sdf_inertia.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iterator>
#include <mutex>

namespace xpbd::core {
namespace {

// Kernel enum IDs emitted by tools/compile_shaders.py (must match world_shaders_*.h)
constexpr uint32_t KERNEL_PHASE0_PREDICT = 0u;
constexpr uint32_t KERNEL_PHASE0_ACCUMULATE = 1u;
constexpr uint32_t KERNEL_PHASE0_HOT_KERNEL = 2u;
constexpr float XPBD_INV_FP_SCALE = 1.0f / 1048576.0f;

// RHI / hot-kernel override diagnostic step (invoked only when XPBD_STEP_FLAG_RHI_DIAGNOSTIC
// or XPBD_STEP_FLAG_PROBE_OVERRIDE is explicitly requested by unit verification).
bool run_rhi_diagnostic_step(modules::XpbdModuleContext& ctx, std::string& err) {
    if (!ctx.batch->fill_zero(ctx.smoke_accumulator, 0, 6u * sizeof(uint32_t), err)) {
        return false;
    }
    ctx.batch->barrier();

    const rhi::RhiPipeline* predict = ctx.device->get_pipeline(KERNEL_PHASE0_PREDICT);
    const rhi::RhiPipeline* accum = ctx.device->get_pipeline(KERNEL_PHASE0_ACCUMULATE);
    const rhi::RhiPipeline* hot = ctx.device->get_pipeline(KERNEL_PHASE0_HOT_KERNEL);
    if (!predict || !accum || !hot) {
        err = "Missing RHI diagnostic pipelines";
        return false;
    }

    Phase0ParamsHost params{};
    params.particle_count = ctx.particles->count;
    params.dt = ctx.substep_dt;
    params.override_mode = (ctx.step_params && (ctx.step_params->flags & XPBD_STEP_FLAG_PROBE_OVERRIDE)) ? 1u : 0u;
    params.gravity_x = ctx.gravity[0];
    params.gravity_y = ctx.gravity[1];
    params.gravity_z = ctx.gravity[2];
    params.accum_scale = 1.0f / static_cast<float>(std::max<uint32_t>(1u, ctx.particles->count));

    const rhi::RhiBuffer bufs[3] = {
        ctx.particles->pos,
        ctx.particles->vel,
        ctx.smoke_accumulator,
    };

    for (uint32_t s = 0; s < ctx.substep_count; ++s) {
        if (ctx.particles->count > 0) {
            if (!ctx.batch->dispatch(*predict, ctx.particles->count, bufs, 3u, &params, sizeof(params), err)) {
                return false;
            }
            ctx.batch->barrier();
        }
    }
    if (ctx.particles->count > 0) {
        if (!ctx.batch->dispatch(*accum, ctx.particles->count, bufs, 3u, &params, sizeof(params), err)) {
            return false;
        }
        ctx.batch->barrier();
    }
    if (!ctx.batch->dispatch(*hot, 1u, bufs, 3u, &params, sizeof(params), err)) {
        return false;
    }
    ctx.batch->barrier();
    return true;
}

std::unique_ptr<rhi::RhiDevice> create_backend_device(XpbdBackendKind requested, std::string& err) {
    if (requested == XPBD_BACKEND_METAL) {
        return rhi::create_rhi_metal_device(err);
    }
    if (requested == XPBD_BACKEND_VULKAN) {
        return rhi::create_rhi_vulkan_device(err);
    }
    if (requested == XPBD_BACKEND_CUDA) {
        return rhi::create_rhi_cuda_device(err);
    }
    if (requested != XPBD_BACKEND_AUTO) {
        err = "Unknown XpbdBackendKind value";
        return nullptr;
    }

    std::string primary_err;
    std::string fallback_err;
#if defined(__APPLE__)
    if (auto dev = rhi::create_rhi_metal_device(primary_err)) {
        return dev;
    }
    if (auto dev = rhi::create_rhi_vulkan_device(fallback_err)) {
        return dev;
    }
    err = "AUTO backend failed (Metal: " + primary_err + "; Vulkan: " + fallback_err + ")";
    return nullptr;
#else
    if (auto dev = rhi::create_rhi_cuda_device(primary_err)) {
        return dev;
    }
    if (auto dev = rhi::create_rhi_vulkan_device(fallback_err)) {
        return dev;
    }
    err = "AUTO backend failed (CUDA: " + primary_err + "; Vulkan: " + fallback_err + ")";
    return nullptr;
#endif
}

thread_local std::string g_world_last_error;
// An exception handler must be able to report allocation failures.
thread_local char g_world_exception_error[1024]{};

void record_abi_exception(const char* entry, const char* detail) noexcept {
    std::snprintf(g_world_exception_error, sizeof(g_world_exception_error), "%s: %s", entry, detail);
}

void set_last_error(const std::string& msg) {
    g_world_last_error = msg;
}

void clear_last_error() {
    g_world_last_error.clear();
    g_world_exception_error[0] = '\0';
}

struct WorldRegistry {
    std::mutex mtx;
    XpbdWorldHandle next_handle = 1;
    std::unordered_map<XpbdWorldHandle, std::unique_ptr<XpbdWorld>> worlds;
};

WorldRegistry& world_registry() {
    static WorldRegistry reg;
    return reg;
}

XpbdWorld* lookup_world(XpbdWorldHandle handle) {
    if (handle == 0) return nullptr;
    auto& reg = world_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.worlds.find(handle);
    return (it == reg.worlds.end()) ? nullptr : it->second.get();
}

} // namespace

XpbdWorld::~XpbdWorld() {
    if (device_) {
        for (auto& kv : active_views_) {
            device_->unmap_buffer(kv.second);
        }
        active_views_.clear();
        modules_.clear();
        device_->destroy_buffer(smoke_accumulator_);
        tet_pool_.release(device_.get());
        rigid_joint_pool_.release(device_.get());
        cosserat_rod_pool_.release(device_.get());
        force_field_pool_.release(device_.get());
        particles_.release(device_.get());
        rigids_.release(device_.get());
        constraints_.release(device_.get());
        shared_bvh_.release(device_.get());
    }
    modules_.clear();
    batch_.reset();
    device_.reset();
}

bool XpbdWorld::init(const XpbdWorldDesc& desc, std::string& err) {
    if (desc.abi_version != XPBD_WORLD_ABI_VERSION) {
        err = "ABI version mismatch: got " + std::to_string(desc.abi_version) +
              ", expected " + std::to_string(XPBD_WORLD_ABI_VERSION);
        return false;
    }
    if (desc.struct_size != sizeof(XpbdWorldDesc)) {
        err = "XpbdWorldDesc struct_size mismatch";
        return false;
    }

    device_ = create_backend_device(desc.backend, err);
    if (!device_) return false;

    batch_ = device_->create_command_batch(err);
    if (!batch_) return false;

    gravity_[0] = desc.gravity[0];
    gravity_[1] = desc.gravity[1];
    gravity_[2] = desc.gravity[2];
    fixed_dt_ = (desc.fixed_dt > 0.0f) ? desc.fixed_dt : (1.0f / 60.0f);

    coupling_.struct_size = sizeof(XpbdCouplingConfig);
    coupling_.compliance = 1e-6f;
    coupling_.damping = 0.05f;
    coupling_.max_position_correction = 0.05f;
    coupling_.wetness_mass_gain = 0.5f;
    coupling_.fluid_cloth_compliance = 1e-6f;
    coupling_.fluid_cloth_drag = 0.2f;
    coupling_.fluid_buoyancy = 0.15f;
    coupling_.wetness_accumulation_rate = 0.5f;
    coupling_.wetness_mass_multiplier = 0.5f;
    coupling_.max_effective_mass_ratio = 8.0f;
    coupling_.cloth_rigid_compliance = 1e-7f;
    coupling_.cloth_rigid_friction = 0.2f;
    coupling_.max_rigid_mass_ratio = 8.0f;

    smoke_accumulator_ = device_->create_buffer(
        6u * sizeof(uint32_t), rhi::RHI_BUFFER_DEFAULT, "XpbdWorld.smoke_accumulator", err
    );
    if (!smoke_accumulator_.valid()) return false;

    if (desc.initial_particle_capacity > 0) {
        if (!particles_.ensure_capacity(*device_, desc.initial_particle_capacity, err)) return false;
    }
    if (desc.initial_rigid_capacity > 0) {
        if (!rigids_.ensure_capacity(*device_, desc.initial_rigid_capacity, err)) return false;
    }
    if (desc.initial_constraint_capacity > 0) {
        if (!constraints_.ensure_capacity(*device_, desc.initial_constraint_capacity, err)) return false;
    }

    auto cloth_hair = std::make_unique<modules::ClothHairModule>();
    cloth_hair_module_ = cloth_hair.get();
    if (!register_module(std::move(cloth_hair), err)) return false;
    auto soft_body = std::make_unique<modules::SoftBodyModule>();
    soft_body_module_ = soft_body.get();
    if (!register_module(std::move(soft_body), err)) return false;
    auto fluid_rigid = std::make_unique<modules::FluidRigidModule>();
    fluid_rigid_module_ = fluid_rigid.get();
    if (!register_module(std::move(fluid_rigid), err)) return false;
    auto coupling = std::make_unique<modules::CouplingModule>();
    coupling_module_ = coupling.get();
    coupling_module_->set_fluid_module(fluid_rigid_module_);
    if (!register_module(std::move(coupling), err)) return false;
    auto rigid_joint = std::make_unique<modules::RigidJointModule>();
    rigid_joint_module_ = rigid_joint.get();
    return register_module(std::move(rigid_joint), err);
}

bool XpbdWorld::register_module(std::unique_ptr<modules::IXpbdModule> mod, std::string& err) {
    if (!mod) {
        err = "Cannot register null module";
        return false;
    }
    modules::XpbdModuleContext ctx{};
    ctx.device = device_.get();
    ctx.batch = batch_.get();
    ctx.particles = &particles_;
    ctx.rigids = &rigids_;
    ctx.constraints = &constraints_;
    ctx.tet_pool = &tet_pool_;
    ctx.rigid_joint_pool = &rigid_joint_pool_;
    ctx.cosserat_rods = &cosserat_rod_pool_;
    ctx.force_field_pool = &force_field_pool_;
    ctx.shared_bvh = &shared_bvh_;
    ctx.smoke_accumulator = smoke_accumulator_;
    ctx.coupling = &coupling_;
    ctx.force_fields = &force_fields_;
    ctx.gravity[0] = gravity_[0];
    ctx.gravity[1] = gravity_[1];
    ctx.gravity[2] = gravity_[2];
    ctx.topology_epoch = topology_epoch_;
    ctx.error = &err;
    if (!mod->on_register(ctx, err)) return false;
    modules_.push_back(std::move(mod));
    return true;
}

XpbdEntityId XpbdWorld::add_particle_entity(
    XpbdEntityKind kind,
    uint32_t phase_bit,
    uint32_t count,
    uint32_t material_id,
    const float* positions_xyz,
    const float* velocities_xyz,
    const float* inverse_masses,
    float uniform_w,
    std::string& err
) {
    if (count == 0) {
        err = "Entity particle/vertex count must be > 0";
        return 0;
    }
    const uint32_t offset = particles_.count;
    const uint32_t required = offset + count;
    if (!particles_.ensure_capacity(*device_, required, err)) {
        return 0;
    }
    if (kind == XPBD_ENTITY_FLUID_DOMAIN || kind == XPBD_ENTITY_GRANULAR) {
        if (!particles_.enable_fluid_storage(*device_, err)) return 0;
    } else if (kind == XPBD_ENTITY_CLOTH || kind == XPBD_ENTITY_HAIR || kind == XPBD_ENTITY_SOFT_BODY) {
        if (!particles_.enable_pin_storage(*device_, err)) return 0;
    }

    const XpbdEntityId id = next_entity_id_++;
    std::vector<Float4> pos_pack(count);
    std::vector<Float4> vel_pack(count);
    std::vector<Uint4> meta_pack(count);

    for (uint32_t i = 0; i < count; ++i) {
        const float px = positions_xyz ? positions_xyz[i * 3u + 0u] : 0.0f;
        const float py = positions_xyz ? positions_xyz[i * 3u + 1u] : 0.0f;
        const float pz = positions_xyz ? positions_xyz[i * 3u + 2u] : 0.0f;
        const float pw = inverse_masses ? inverse_masses[i] : uniform_w;
        pos_pack[i] = Float4{px, py, pz, pw};

        if (velocities_xyz) {
            vel_pack[i] = Float4{
                velocities_xyz[i * 3u + 0u],
                velocities_xyz[i * 3u + 1u],
                velocities_xyz[i * 3u + 2u],
                0.0f,
            };
        }
        meta_pack[i] = Uint4{id, material_id, phase_bit, XPBD_PARTICLE_ACTIVE};
    }

    const size_t f4_off = static_cast<size_t>(offset) * sizeof(Float4);
    const size_t f4_bytes = static_cast<size_t>(count) * sizeof(Float4);
    const size_t u4_off = static_cast<size_t>(offset) * sizeof(Uint4);
    const size_t u4_bytes = static_cast<size_t>(count) * sizeof(Uint4);

    if (!device_->upload_buffer(particles_.pos, f4_off, pos_pack.data(), f4_bytes, err) ||
        !device_->upload_buffer(particles_.prev_pos, f4_off, pos_pack.data(), f4_bytes, err) ||
        !device_->upload_buffer(particles_.pred_pos, f4_off, pos_pack.data(), f4_bytes, err) ||
        !device_->upload_buffer(particles_.vel, f4_off, vel_pack.data(), f4_bytes, err) ||
        !device_->upload_buffer(particles_.meta, u4_off, meta_pack.data(), u4_bytes, err)) {
        return 0;
    }
    if (!device_->zero_buffer(particles_.ext_force, f4_off, f4_bytes, err)) return 0;
    if (particles_.active.valid()) {
        std::vector<uint32_t> active_pack(count, 1u);
        if (!device_->upload_buffer(particles_.active, static_cast<size_t>(offset) * sizeof(uint32_t), active_pack.data(), static_cast<size_t>(count) * sizeof(uint32_t), err)) return 0;
    }
    if (particles_.has_pin_storage && !device_->upload_buffer(particles_.pin_target, f4_off, pos_pack.data(), f4_bytes, err)) return 0;
    if (particles_.has_wetness_storage && !device_->zero_buffer(particles_.wetness, static_cast<size_t>(offset) * sizeof(float), static_cast<size_t>(count) * sizeof(float), err)) return 0;

    particles_.count = required;
    EntityRecord rec{};
    rec.id = id;
    rec.kind = kind;
    rec.alive = true;
    rec.material_id = material_id;
    rec.particle_offset = offset;
    rec.particle_count = count;
    entities_.emplace(id, std::move(rec));
    return id;
}

XpbdEntityId XpbdWorld::add_cloth(const XpbdClothDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdClothDesc)) {
        err = "XpbdClothDesc struct_size mismatch";
        return 0;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return 0;
    }
    modules::PreparedClothHair prepared;
    if (!cloth_hair_module_->prepare_cloth(desc, prepared, err)) return 0;
    const XpbdEntityId id = add_particle_entity(
        XPBD_ENTITY_CLOTH, XPBD_PHASE_CLOTH,
        static_cast<uint32_t>(prepared.topology.num_sim_verts), desc.material_id,
        prepared.topology.sim_pos.data(), nullptr, prepared.topology.inv_mass.data(), 1.0f, err
    );
    if (id == 0) return 0;
    auto it = entities_.find(id);
    if (it == entities_.end() || !cloth_hair_module_->add_entity(id, XPBD_ENTITY_CLOTH, it->second.particle_offset, prepared, &desc, nullptr, err)) {
        entities_.erase(id);
        return 0;
    }
    if (coupling_module_ && !coupling_module_->add_entity(id, XPBD_ENTITY_CLOTH, it->second.particle_offset, prepared, err)) return 0;
    return id;
}

XpbdEntityId XpbdWorld::add_hair(const XpbdHairDesc& desc, std::string& err) {
    if (!std::isfinite(desc.linear_damping) || desc.linear_damping < 0.0f ||
        desc.reserved0 != 0 || desc.reserved1 != 0 || desc.reserved2 != 0) {
        err = "Invalid XpbdHairDesc linear_damping or reserved field";
        return 0;
    }
    if ((desc.flags & XPBD_HAIR_FLAG_AUTHORED_REST) != 0u) {
        if ((desc.flags & XPBD_HAIR_FLAG_COMPLIANT_PINS) == 0u || !desc.pin_weights ||
            !std::all_of(desc.pin_weights, desc.pin_weights + desc.point_count,
                         [](float weight) { return std::isfinite(weight) && weight > 0.0f && weight <= 1.0f; })) {
            err = "Authored hair rest requires a positive compliant pin weight on every guide knot";
            return 0;
        }
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return 0;
    }
    modules::PreparedClothHair prepared;
    if (!cloth_hair_module_->prepare_hair(desc, prepared, err)) return 0;
    const XpbdEntityId id = add_particle_entity(
        XPBD_ENTITY_HAIR, XPBD_PHASE_HAIR,
        static_cast<uint32_t>(prepared.topology.num_sim_verts), desc.material_id,
        prepared.topology.sim_pos.data(), nullptr, prepared.topology.inv_mass.data(), 1.0f, err
    );
    if (id == 0) return 0;
    auto it = entities_.find(id);
    if (it == entities_.end() || !cloth_hair_module_->add_entity(id, XPBD_ENTITY_HAIR, it->second.particle_offset, prepared, nullptr, &desc, err)) {
        entities_.erase(id);
        return 0;
    }
    if (coupling_module_ && !coupling_module_->add_entity(id, XPBD_ENTITY_HAIR, it->second.particle_offset, prepared, err)) return 0;
    return id;
}

XpbdEntityId XpbdWorld::add_soft_body(const XpbdSoftBodyDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdSoftBodyDesc)) {
        err = "XpbdSoftBodyDesc struct_size mismatch";
        return 0;
    }
    if (!soft_body_module_) {
        err = "Soft-body module is not registered";
        return 0;
    }
    const XpbdEntityId id = next_entity_id_++;
    uint32_t particle_offset = 0;
    if (!soft_body_module_->add_soft_body(id, desc, particle_offset, err)) return 0;
    EntityRecord rec{};
    rec.id = id;
    rec.kind = XPBD_ENTITY_SOFT_BODY;
    rec.alive = true;
    rec.material_id = desc.material_id;
    rec.particle_offset = particle_offset;
    rec.particle_count = desc.vertex_count;
    rec.topology_epoch = topology_epoch_;
    entities_.emplace(id, std::move(rec));
    return id;
}

XpbdEntityId XpbdWorld::add_rigid_joint(const XpbdRigidJointDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdRigidJointDesc)) {
        err = "XpbdRigidJointDesc struct_size mismatch";
        return 0;
    }
    if (!rigid_joint_module_) {
        err = "Rigid-joint module is not registered";
        return 0;
    }
    auto find_rigid = [&](XpbdEntityId id, uint32_t& index, const char* label) {
        auto it = entities_.find(id);
        if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_RIGID_BODY) {
            err = std::string(label) + " must reference a live rigid-body entity";
            return false;
        }
        index = it->second.rigid_index;
        return true;
    };
    modules::RigidJointModule::Endpoints endpoints{};
    if (!find_rigid(desc.body_a, endpoints.a, "body_a")) return 0;
    if (desc.body_b == 0) {
        endpoints.b = UINT32_MAX;
    } else if (!find_rigid(desc.body_b, endpoints.b, "body_b")) {
        return 0;
    }
    const XpbdEntityId id = next_entity_id_++;
    const XpbdStatus st = rigid_joint_module_->add_rigid_joint(id, desc, endpoints, err);
    if (st != XPBD_STATUS_OK) return 0;
    EntityRecord rec{};
    rec.id = id;
    rec.kind = XPBD_ENTITY_RIGID_JOINT;
    rec.alive = true;
    rec.topology_epoch = topology_epoch_;
    entities_.emplace(id, std::move(rec));
    return id;
}

XpbdEntityId XpbdWorld::add_fluid_domain(const XpbdFluidDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdFluidDesc)) {
        err = "XpbdFluidDesc struct_size mismatch";
        return 0;
    }
    const float radius = (desc.particle_radius > 0.0f) ? desc.particle_radius : 0.02f;
    const XpbdEntityId id = add_particle_entity(
        XPBD_ENTITY_FLUID_DOMAIN, XPBD_PHASE_FLUID,
        desc.particle_count, desc.material_id,
        desc.positions_xyz, desc.velocities_xyz, nullptr, radius, err
    );
    if (id == 0) return 0;
    auto it = entities_.find(id);
    if (it == entities_.end() || !fluid_rigid_module_ ||
        !fluid_rigid_module_->add_entity(id, it->second.particle_offset, desc, err)) {
        entities_.erase(id);
        return 0;
    }
    return id;
}

XpbdEntityId XpbdWorld::add_rigid_body(const XpbdRigidBodyDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdRigidBodyDesc)) {
        err = "XpbdRigidBodyDesc struct_size mismatch";
        return 0;
    }
    const uint32_t idx = rigids_.count;
    if (!rigids_.ensure_capacity(*device_, idx + 1u, err)) {
        return 0;
    }
    const XpbdEntityId id = next_entity_id_++;

    if (!sdf_inertia::append_to_pool(*device_, rigids_, idx, id, desc, err)) return 0;

    rigids_.count = idx + 1u;
    EntityRecord rec{};
    rec.id = id;
    rec.kind = XPBD_ENTITY_RIGID_BODY;
    rec.alive = true;
    rec.rigid_index = idx;
    entities_.emplace(id, std::move(rec));
    return id;
}

XpbdEntityId XpbdWorld::add_collider(const XpbdColliderDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdColliderDesc)) {
        err = "XpbdColliderDesc struct_size mismatch";
        return 0;
    }
    const XpbdEntityId id = next_entity_id_++;
    EntityRecord rec{};
    rec.id = id;
    rec.kind = XPBD_ENTITY_COLLIDER;
    rec.alive = true;
    rec.collider_type = desc.type;
    rec.collider_position[0] = desc.position[0];
    rec.collider_position[1] = desc.position[1];
    rec.collider_position[2] = desc.position[2];
    rec.collider_radius = desc.radius;
    rec.collider_flags = desc.flags;
    rec.collider_margin = std::max(0.0f, desc.margin);
    rec.collider_friction = std::max(0.0f, desc.friction);
    if (desc.vertex_count > 0 && desc.vertices_xyz) {
        rec.collider_verts_xyz.assign(desc.vertices_xyz, desc.vertices_xyz + static_cast<size_t>(desc.vertex_count) * 3u);
    }
    if (desc.triangle_count > 0 && desc.triangle_indices) {
        rec.collider_triangles.assign(desc.triangle_indices, desc.triangle_indices + static_cast<size_t>(desc.triangle_count) * 3u);
    }
    entities_.emplace(id, std::move(rec));
    if (!rebuild_shared_bvh(err)) {
        entities_.erase(id);
        return 0;
    }
    return id;
}

bool XpbdWorld::rebuild_shared_bvh(std::string& err) {
    std::vector<SharedBvhColliderInput> inputs;
    for (const auto& [id, entity] : entities_) {
        if (!entity.alive || entity.kind != XPBD_ENTITY_COLLIDER || entity.collider_verts_xyz.empty()) continue;
        SharedBvhColliderInput input{};
        input.entity_id = id;
        input.flags = entity.collider_flags;
        input.margin = entity.collider_margin;
        input.friction = entity.collider_friction;
        input.vertices_xyz = entity.collider_verts_xyz;
        input.triangle_indices = entity.collider_triangles;
        if (input.triangle_indices.empty()) {
            const uint32_t vertex_count = static_cast<uint32_t>(input.vertices_xyz.size() / 3u);
            if (vertex_count % 3u != 0u) continue;
        }
        inputs.push_back(std::move(input));
    }
    return shared_bvh_.build(inputs, err);
}

XpbdStatus XpbdWorld::remove_entity(XpbdEntityId id, std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    const XpbdEntityKind kind = it->second.kind;
    std::vector<XpbdEntityId> retired_joints;
    if (rigid_joint_module_ && (kind == XPBD_ENTITY_RIGID_BODY || kind == XPBD_ENTITY_RIGID_JOINT)) {
        const XpbdStatus st = rigid_joint_module_->remove_entity(id, retired_joints, err);
        if (st != XPBD_STATUS_OK) return st;
    }
    if (kind == XPBD_ENTITY_SOFT_BODY && soft_body_module_ && !soft_body_module_->remove_entity(id, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    if ((kind == XPBD_ENTITY_CLOTH || kind == XPBD_ENTITY_HAIR) && cloth_hair_module_) {
        cloth_hair_module_->remove_entity(id);
    }
    if (fluid_rigid_module_) fluid_rigid_module_->remove_entity(id);
    if (coupling_module_) coupling_module_->remove_entity(id);
    if (kind == XPBD_ENTITY_COLLIDER && !rebuild_shared_bvh(err)) return XPBD_STATUS_BACKEND_FAILURE;
    it->second.alive = false;
    for (XpbdEntityId retired : retired_joints) {
        auto joint_it = entities_.find(retired);
        if (joint_it != entities_.end()) joint_it->second.alive = false;
    }
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::update_collider_mesh(XpbdEntityId id, const float* verts, uint32_t count, std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_COLLIDER) {
        err = "Invalid collider handle " + std::to_string(id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (count > 0 && !verts) {
        err = "Null collider vertices pointer";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    it->second.collider_verts_xyz.assign(verts, verts + static_cast<size_t>(count) * 3u);
    if (!shared_bvh_.update_collider_vertices(id, verts, count, fixed_dt_, err)) {
        if (!rebuild_shared_bvh(err)) return XPBD_STATUS_BACKEND_FAILURE;
    }
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::update_pins(XpbdEntityId id, const float* targets, uint32_t count, std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (count > it->second.particle_count || (count > 0 && !targets)) {
        err = "Invalid pin count or null target pointer";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (device_->active_mapping_count() > 0) {
        err = "Cannot update pins while entity buffers are mapped";
        return XPBD_STATUS_BUFFER_MAPPED;
    }
    if (count == 0) return XPBD_STATUS_OK;
    if (it->second.kind == XPBD_ENTITY_SOFT_BODY && soft_body_module_) {
        return soft_body_module_->update_pins(id, targets, count, err) ? XPBD_STATUS_OK : XPBD_STATUS_BACKEND_FAILURE;
    }
    if (it->second.kind == XPBD_ENTITY_HAIR && cloth_hair_module_ &&
        !cloth_hair_module_->on_hair_pin_targets(id, targets, count, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    if (!particles_.enable_pin_storage(*device_, err)) {
        return XPBD_STATUS_CAPACITY_FAILURE;
    }
    const size_t off = static_cast<size_t>(it->second.particle_offset) * sizeof(Float4);
    const size_t bytes = static_cast<size_t>(count) * sizeof(Float4);
    if (!device_->upload_buffer(particles_.pin_target, off, targets, bytes, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::set_force_fields(const XpbdForceField* fields, uint32_t count, std::string& err) {
    if (count > 0 && !fields) {
        err = "Null force fields pointer";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const XpbdForceField& field = fields[i];
        if (field.struct_size != sizeof(XpbdForceField)) {
            err = "XpbdForceField struct_size mismatch";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        if (field.type == XPBD_FORCE_HAIR_WIND &&
            (!std::isfinite(field.strength) || field.strength < 0.0f ||
             !std::isfinite(field.radius) || field.radius < 0.0f ||
             !std::all_of(std::begin(field.direction), std::end(field.direction), [](float v) { return std::isfinite(v); }) ||
             !std::all_of(std::begin(field.position), std::end(field.position), [](float v) { return std::isfinite(v); }))) {
            err = "Hair wind requires a finite air velocity, origin and non-negative drag and radius";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
    }
    force_fields_.assign(fields, fields + count);
    if (!force_field_pool_.upload(*device_, force_fields_, err)) return XPBD_STATUS_BACKEND_FAILURE;
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::set_coupling_matrix(const XpbdCouplingConfig& cfg, std::string& err) {
    if (cfg.struct_size != sizeof(XpbdCouplingConfig)) {
        err = "XpbdCouplingConfig struct_size mismatch";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    coupling_ = cfg;
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::attach_particles_to_rigid(
    XpbdEntityId cloth_or_hair_entity,
    XpbdEntityId rigid_entity,
    const uint32_t* particle_indices,
    const float* local_offsets_xyz,
    uint32_t count,
    float compliance,
    std::string& err
) {
    auto cloth_it = entities_.find(cloth_or_hair_entity);
    auto rigid_it = entities_.find(rigid_entity);
    if (cloth_it == entities_.end() || !cloth_it->second.alive ||
        (cloth_it->second.kind != XPBD_ENTITY_CLOTH && cloth_it->second.kind != XPBD_ENTITY_HAIR)) {
        err = "Rigid attachment requires a live Cloth or Hair entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (rigid_it == entities_.end() || !rigid_it->second.alive || rigid_it->second.kind != XPBD_ENTITY_RIGID_BODY) {
        err = "Rigid attachment requires a live rigid-body entity";
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (!coupling_module_) {
        err = "Coupling module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    const uint32_t phase = cloth_it->second.kind == XPBD_ENTITY_HAIR ? XPBD_PHASE_HAIR : XPBD_PHASE_CLOTH;
    if (!coupling_module_->attach_particles_to_rigid(
            cloth_or_hair_entity,
            cloth_it->second.particle_offset,
            cloth_it->second.particle_count,
            phase,
            rigid_it->second.rigid_index,
            particle_indices,
            local_offsets_xyz,
            count,
            compliance,
            err)) return XPBD_STATUS_INVALID_ARGUMENT;
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::update_rigid_joint(XpbdEntityId joint_id, const XpbdRigidJointDesc& desc, std::string& err) {
    if (desc.struct_size != sizeof(XpbdRigidJointDesc)) {
        err = "XpbdRigidJointDesc struct_size mismatch";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    auto joint_it = entities_.find(joint_id);
    if (joint_it == entities_.end() || !joint_it->second.alive || joint_it->second.kind != XPBD_ENTITY_RIGID_JOINT) {
        err = "Invalid rigid-joint handle " + std::to_string(joint_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    auto find_rigid = [&](XpbdEntityId id, uint32_t& index, const char* label) {
        auto it = entities_.find(id);
        if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_RIGID_BODY) {
            err = std::string(label) + " must reference a live rigid-body entity";
            return false;
        }
        index = it->second.rigid_index;
        return true;
    };
    modules::RigidJointModule::Endpoints endpoints{};
    if (!find_rigid(desc.body_a, endpoints.a, "body_a")) return XPBD_STATUS_INVALID_HANDLE;
    if (desc.body_b == 0) {
        endpoints.b = UINT32_MAX;
    } else if (!find_rigid(desc.body_b, endpoints.b, "body_b")) {
        return XPBD_STATUS_INVALID_HANDLE;
    }
    return rigid_joint_module_->update_rigid_joint(joint_id, desc, endpoints, err);
}

XpbdStatus XpbdWorld::get_rigid_joint_state(
    XpbdEntityId joint_id, XpbdRigidJointState& out_state, std::string& err
) const {
    auto it = entities_.find(joint_id);
    if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_RIGID_JOINT) {
        err = "Invalid rigid-joint handle " + std::to_string(joint_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (!rigid_joint_module_) {
        err = "Rigid-joint module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return rigid_joint_module_->get_rigid_joint_state(joint_id, out_state, err);
}

XpbdStatus XpbdWorld::configure_cloth_phase3(
    XpbdEntityId entity_id, const XpbdClothPhase3Config& cfg, std::string& err
) {
    auto it = entities_.find(entity_id);
    if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_CLOTH) {
        err = "Invalid cloth entity handle " + std::to_string(entity_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return cloth_hair_module_->configure_cloth_phase3(entity_id, cfg, err);
}

XpbdStatus XpbdWorld::configure_hair_cosserat(
    XpbdEntityId entity_id, const XpbdHairCosseratConfig& cfg, std::string& err
) {
    auto it = entities_.find(entity_id);
    if (it == entities_.end() || !it->second.alive || it->second.kind != XPBD_ENTITY_HAIR) {
        err = "Invalid hair entity handle " + std::to_string(entity_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return cloth_hair_module_->configure_hair_cosserat(entity_id, cfg, err);
}

XpbdStatus XpbdWorld::get_entity_topology_info(
    XpbdEntityId entity_id, XpbdTopologyInfo& out_info, std::string& err
) const {
    auto it = entities_.find(entity_id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(entity_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (it->second.kind == XPBD_ENTITY_RIGID_JOINT) {
        if (!rigid_joint_module_) {
            err = "Rigid-joint module is not registered";
            return XPBD_STATUS_BACKEND_FAILURE;
        }
        out_info = {};
        out_info.struct_size = sizeof(XpbdTopologyInfo);
        out_info.entity_id = entity_id;
        out_info.topology_epoch = it->second.topology_epoch;
        uint32_t event_count = 0u;
        for (const auto& event : rigid_joint_module_->break_events()) {
            if (event.entity_id == entity_id) ++event_count;
        }
        out_info.pending_event_count = event_count;
        XpbdRigidJointState js{};
        std::string ignored;
        if (rigid_joint_module_->get_rigid_joint_state(entity_id, js, ignored) == XPBD_STATUS_OK && js.broken) {
            out_info.broken_constraint_count = 1u;
        }
        return XPBD_STATUS_OK;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return cloth_hair_module_->get_entity_topology_info(entity_id, out_info, err);
}

XpbdStatus XpbdWorld::copy_entity_topology(
    XpbdEntityId entity_id,
    uint32_t* out_triangles,
    uint32_t max_triangles,
    uint32_t* out_render_to_sim_map,
    uint32_t max_render_verts,
    std::string& err
) const {
    auto it = entities_.find(entity_id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(entity_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return cloth_hair_module_->copy_entity_topology(
        entity_id, out_triangles, max_triangles, out_render_to_sim_map, max_render_verts, err);
}

XpbdStatus XpbdWorld::copy_entity_topology_events(
    XpbdEntityId entity_id,
    XpbdTopologyEvent* out_events,
    uint32_t max_events,
    uint32_t* out_event_count,
    std::string& err
) const {
    auto it = entities_.find(entity_id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(entity_id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    if (it->second.kind == XPBD_ENTITY_RIGID_JOINT) {
        if (!rigid_joint_module_) {
            err = "Rigid-joint module is not registered";
            return XPBD_STATUS_BACKEND_FAILURE;
        }
        std::vector<XpbdTopologyEvent> matching;
        for (const auto& event : rigid_joint_module_->break_events()) {
            if (event.entity_id != entity_id) continue;
            matching.push_back(event);
        }
        if (!out_event_count || max_events < matching.size() || (!out_events && !matching.empty())) {
            err = "Insufficient event output span";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        for (auto event : matching) {
            event.topology_epoch = it->second.topology_epoch;
            *out_events++ = event;
        }
        *out_event_count = static_cast<uint32_t>(matching.size());
        return XPBD_STATUS_OK;
    }
    if (!cloth_hair_module_) {
        err = "Cloth/Hair module is not registered";
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    return cloth_hair_module_->copy_entity_topology_events(entity_id, out_events, max_events, out_event_count, err);
}

uint32_t XpbdWorld::phase3_capabilities() const {
    return XPBD_CAP_SOFT_BODY | XPBD_CAP_RIGID_JOINTS | XPBD_CAP_CLOTH_PLASTICITY |
           XPBD_CAP_CLOTH_TEARING | XPBD_CAP_COSSERAT_HAIR | XPBD_CAP_HAIR_COHESION |
           XPBD_CAP_HAIR_REST_CHORDS | XPBD_CAP_HAIR_WIND;
}

XpbdStatus XpbdWorld::step(const XpbdStepParams& params, XpbdStepStats* out_stats, std::string& err) {
    if (params.struct_size != sizeof(XpbdStepParams)) {
        err = "XpbdStepParams struct_size mismatch";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    if (device_->active_mapping_count() > 0) {
        err = "Cannot step XpbdWorld while entity buffers are mapped (call xpbd_unmap_entity_buffer first)";
        return XPBD_STATUS_BUFFER_MAPPED;
    }

    const float total_dt = (params.dt > 0.0f) ? params.dt : fixed_dt_;
    const uint32_t substeps = std::max<uint32_t>(1u, params.substeps);
    const uint32_t iters = std::max<uint32_t>(1u, params.solver_iterations);
    const float sub_dt = total_dt / static_cast<float>(substeps);
    const bool rhi_diagnostic = (params.flags & (XPBD_STEP_FLAG_RHI_DIAGNOSTIC | XPBD_STEP_FLAG_PROBE_OVERRIDE)) != 0u;

    modules::XpbdModuleContext ctx{};
    ctx.device = device_.get();
    ctx.batch = batch_.get();
    ctx.particles = &particles_;
    ctx.rigids = &rigids_;
    ctx.constraints = &constraints_;
    ctx.tet_pool = &tet_pool_;
    ctx.rigid_joint_pool = &rigid_joint_pool_;
    ctx.cosserat_rods = &cosserat_rod_pool_;
    ctx.force_field_pool = &force_field_pool_;
    ctx.shared_bvh = &shared_bvh_;
    ctx.smoke_accumulator = smoke_accumulator_;
    ctx.step_params = &params;
    ctx.coupling = &coupling_;
    ctx.force_fields = &force_fields_;
    ctx.coupling_active = coupling_module_ && coupling_module_->active_for_context(coupling_);
    ctx.coupling_rigid_active = coupling_module_ && coupling_module_->rigid_active_for_context(coupling_);
    ctx.gravity[0] = gravity_[0];
    ctx.gravity[1] = gravity_[1];
    ctx.gravity[2] = gravity_[2];
    ctx.substep_dt = sub_dt;
    ctx.substep_count = substeps;
    ctx.self_collision_interval = std::max<uint32_t>(1u, params.self_collision_interval);
    ctx.frame_index = frame_index_;
    ctx.topology_epoch = topology_epoch_;
    ctx.error = &err;

    if (rigid_joint_module_ && !rigid_joint_module_->prepare_frame(err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    if (!batch_->begin(err)) return XPBD_STATUS_BACKEND_FAILURE;

    if (rhi_diagnostic) {
        if (!run_rhi_diagnostic_step(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
    } else {
        for (auto& mod : modules_) {
            if (!mod->on_frame_prep(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
        }

        for (uint32_t s = 0; s < substeps; ++s) {
            ctx.substep_index = s;
            for (auto& mod : modules_) {
                if (!mod->on_predict(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
            }
            for (auto& mod : modules_) {
                if (!mod->on_broadphase(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
            }
            for (uint32_t it = 0; it < iters; ++it) {
                for (auto& mod : modules_) {
                    if (!mod->on_solve_iter(ctx, it, err)) return XPBD_STATUS_BACKEND_FAILURE;
                }
            }
            for (auto& mod : modules_) {
                if (!mod->on_substep_finish(ctx, *batch_)) return XPBD_STATUS_BACKEND_FAILURE;
            }
            for (auto& mod : modules_) {
                if (!mod->on_post_vel(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
            }
        }

        for (auto& mod : modules_) {
            if (!mod->on_frame_finish(ctx, err)) return XPBD_STATUS_BACKEND_FAILURE;
        }
    }

    if (!batch_->submit_and_wait(err)) return XPBD_STATUS_BACKEND_FAILURE;

    for (auto& mod : modules_) {
        if (!mod->on_frame_post_submit(ctx)) return XPBD_STATUS_BACKEND_FAILURE;
    }
    topology_epoch_ = ctx.topology_epoch;

    if (rigid_joint_module_) {
        const auto& breaks = rigid_joint_module_->break_events();
        if (!breaks.empty()) {
            if (ctx.topology_epoch == UINT64_MAX) {
                err = "Topology epoch overflow while publishing rigid-joint breaks";
                return XPBD_STATUS_BACKEND_FAILURE;
            }
            topology_epoch_ = ++ctx.topology_epoch;
            for (const auto& event : breaks) {
                auto it = entities_.find(event.entity_id);
                if (it != entities_.end()) it->second.topology_epoch = topology_epoch_;
            }
        }
    }

    if (cloth_hair_module_) {
        for (auto& [id, rec] : entities_) {
            if (!rec.alive || (rec.kind != XPBD_ENTITY_CLOTH && rec.kind != XPBD_ENTITY_HAIR) ||
                !cloth_hair_module_->has_entity(id)) {
                continue;
            }
            const auto& state = cloth_hair_module_->entity_state(id);
            const bool topology_changed = rec.particle_offset != state.particle_offset ||
                                          rec.particle_count != state.particle_count ||
                                          rec.topology_epoch != state.epoch;
            rec.particle_offset = state.particle_offset;
            rec.particle_count = state.particle_count;
            rec.topology_epoch = state.epoch;
            if (topology_changed && coupling_module_) {
                const auto triangles = cloth_hair_module_->surface_triangles(id);
                if (!coupling_module_->refresh_entity_surface(
                        id,
                        state.particle_offset,
                        state.particle_count,
                        triangles.data(),
                        static_cast<uint32_t>(triangles.size()),
                        err)) {
                    return XPBD_STATUS_BACKEND_FAILURE;
                }
            }
        }
    }

    if (!rhi_diagnostic) shared_bvh_.finish_frame();
    frame_index_++;

    if (out_stats) {
        if (out_stats->struct_size != 0 && out_stats->struct_size != sizeof(XpbdStepStats)) {
            err = "XpbdStepStats struct_size mismatch";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        std::memset(out_stats, 0, sizeof(XpbdStepStats));
        out_stats->struct_size = sizeof(XpbdStepStats);
        out_stats->backend = device_->backend_kind();
        out_stats->frame_index = frame_index_;
        out_stats->substeps = substeps;
        out_stats->particle_count = particles_.count;
        out_stats->rigid_body_count = rigids_.count;

        const rhi::RhiDeviceInfo info = device_->info();
        out_stats->hot_kernel_override_active = info.hot_kernel_override_active ? 1u : 0u;

        const float g_mag = std::sqrt(
            gravity_[0] * gravity_[0] + gravity_[1] * gravity_[1] + gravity_[2] * gravity_[2]
        );
        out_stats->max_position_delta = g_mag * total_dt * total_dt;

        if (rhi_diagnostic) {
            if (device_->uses_fixed_point_atomics()) {
                int32_t raw[6] = {};
                if (!device_->download_buffer(smoke_accumulator_, 0, raw, sizeof(raw), err)) {
                    return XPBD_STATUS_BACKEND_FAILURE;
                }
                for (int i = 0; i < 6; ++i) {
                    out_stats->rigid_accumulator[i] = static_cast<float>(raw[i]) * XPBD_INV_FP_SCALE;
                }
            } else {
                float raw[6] = {};
                if (!device_->download_buffer(smoke_accumulator_, 0, raw, sizeof(raw), err)) {
                    return XPBD_STATUS_BACKEND_FAILURE;
                }
                for (int i = 0; i < 6; ++i) {
                    out_stats->rigid_accumulator[i] = raw[i];
                }
            }
        }
    }

    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::get_info(XpbdWorldInfo& out_info, std::string& err) const {
    if (out_info.struct_size != 0 && out_info.struct_size != sizeof(XpbdWorldInfo)) {
        err = "XpbdWorldInfo struct_size mismatch";
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    const rhi::RhiDeviceInfo dinfo = device_->info();
    std::memset(&out_info, 0, sizeof(XpbdWorldInfo));
    out_info.struct_size = sizeof(XpbdWorldInfo);
    out_info.backend = dinfo.backend;
    out_info.particle_count = particles_.count;
    out_info.particle_capacity = particles_.capacity;
    out_info.rigid_body_count = rigids_.count;
    out_info.rigid_body_capacity = rigids_.capacity;
    out_info.constraint_capacity = constraints_.capacity;
    out_info.active_mappings = device_->active_mapping_count();
    out_info.hot_kernel_override_active = dinfo.hot_kernel_override_active ? 1u : 0u;
    out_info.binary_archive_hit = dinfo.binary_archive_hit ? 1u : 0u;
    out_info.binary_archive_bypassed = dinfo.binary_archive_bypassed ? 1u : 0u;
    out_info.uma_zero_copy = dinfo.uma_zero_copy ? 1u : 0u;
    out_info.shader_content_hash = dinfo.shader_content_hash;
    std::strncpy(out_info.device_name, dinfo.device_name.c_str(), sizeof(out_info.device_name) - 1);
    std::strncpy(out_info.archive_path, dinfo.archive_path.c_str(), sizeof(out_info.archive_path) - 1);
    return XPBD_STATUS_OK;
}

XpbdStatus XpbdWorld::map_entity_buffer(
    XpbdEntityId id, XpbdBufferSemantic sem, XpbdMappedView& out_view, std::string& err
) {
    auto it = entities_.find(id);
    if (it == entities_.end() || !it->second.alive) {
        err = "Invalid entity handle " + std::to_string(id);
        return XPBD_STATUS_INVALID_HANDLE;
    }
    const EntityRecord& rec = it->second;

    rhi::RhiBuffer buf{};
    size_t byte_off = 0;
    size_t byte_size = 0;
    uint32_t stride = 0;

    if (rec.kind == XPBD_ENTITY_FLUID_DOMAIN && fluid_rigid_module_ &&
        fluid_rigid_module_->map_buffer(id, sem, buf, byte_off, byte_size, stride, err)) {
        // Fluid mappings expose the full dynamic slot range so emitters and
        // drains can be inspected without a second ABI entry point.
    } else if (sem == XPBD_BUFFER_WETNESS) {
        if (coupling_module_ && coupling_module_->active_for_context(coupling_) &&
            !particles_.has_wetness_storage &&
            !particles_.enable_wetness_storage(*device_, err)) {
            return XPBD_STATUS_CAPACITY_FAILURE;
        }
        if (!coupling_module_ || (rec.kind != XPBD_ENTITY_CLOTH && rec.kind != XPBD_ENTITY_HAIR) ||
            !coupling_module_->map_buffer(id, sem, buf, byte_off, byte_size, stride, err)) {
            if (err.empty()) err = "Requested wetness semantic requires an active Coupling entity";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
    } else if (sem == XPBD_BUFFER_RENDER_POS || sem == XPBD_BUFFER_RENDER_TO_SIM) {
        if (rec.kind == XPBD_ENTITY_SOFT_BODY && soft_body_module_ &&
            soft_body_module_->map_buffer(id, sem, buf, byte_off, byte_size, stride, err)) {
            // Soft-body render storage is owned by SoftBodyModule.
        } else if (!cloth_hair_module_ || (rec.kind != XPBD_ENTITY_CLOTH && rec.kind != XPBD_ENTITY_HAIR) ||
            !cloth_hair_module_->map_buffer(id, sem, buf, byte_off, byte_size, stride, err)) {
            if (err.empty()) err = "Requested render semantic requires a Cloth/Hair or SoftBody entity";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
    } else if (sem == XPBD_BUFFER_RESIDUAL_ERROR || sem == XPBD_BUFFER_ROD_ORIENTATIONS ||
               sem == XPBD_BUFFER_BROKEN_CONSTRAINTS || sem == XPBD_BUFFER_RENDER_TRIANGLES) {
        if (!cloth_hair_module_ || (rec.kind != XPBD_ENTITY_CLOTH && rec.kind != XPBD_ENTITY_HAIR) ||
            !cloth_hair_module_->map_buffer(id, sem, buf, byte_off, byte_size, stride, err)) {
            if (err.empty()) err = "Requested Phase 3 semantic requires a Cloth/Hair entity";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
    } else if (sem == XPBD_BUFFER_RIGID_STATE) {
        if (rec.kind != XPBD_ENTITY_RIGID_BODY) {
            err = "XPBD_BUFFER_RIGID_STATE requires a rigid body entity";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        buf = rigids_.states;
        stride = sizeof(RigidBodyGpuState);
        byte_off = static_cast<size_t>(rec.rigid_index) * stride;
        byte_size = stride;
    } else {
        if (rec.particle_count == 0) {
            err = "Entity has no particle storage";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        buf = particles_.buffer_for_semantic(sem, stride);
        if (!buf.valid()) {
            err = "Requested buffer semantic is not allocated for this scene";
            return XPBD_STATUS_INVALID_ARGUMENT;
        }
        byte_off = static_cast<size_t>(rec.particle_offset) * stride;
        byte_size = static_cast<size_t>(rec.particle_count) * stride;
    }

    rhi::RhiMappedView rhi_view{};
    if (!device_->map_buffer(buf, byte_off, byte_size, rhi_view, err)) {
        return XPBD_STATUS_BACKEND_FAILURE;
    }
    active_views_.emplace(rhi_view.token, rhi_view);

    out_view.data = rhi_view.data;
    out_view.byte_size = rhi_view.byte_size;
    out_view.stride = stride;
    out_view.entity_id = id;
    out_view.semantic = sem;
    out_view.token = rhi_view.token;
    return XPBD_STATUS_OK;
}

void XpbdWorld::unmap_entity_buffer(XpbdMappedView& view) {
    if (view.token == 0) return;
    auto it = active_views_.find(view.token);
    if (it != active_views_.end()) {
        device_->unmap_buffer(it->second);
        active_views_.erase(it);
    }
    view.data = nullptr;
    view.byte_size = 0;
    view.token = 0;
}

} // namespace xpbd::core

// ---------------------------------------------------------------------------
// Public C ABI v1.0 Entry Points
// ---------------------------------------------------------------------------
using namespace xpbd::core;

#define XPBD_C_ABI_CATCH(failure) \
    catch (const std::exception& ex) { \
        record_abi_exception(__func__, ex.what()); \
        return failure; \
    } catch (...) { \
        record_abi_exception(__func__, "Unknown C++ exception"); \
        return failure; \
    }

extern "C" {

XPBD_WORLD_API uint32_t xpbd_world_abi_version(void) {
    return XPBD_WORLD_ABI_VERSION;
}

XPBD_WORLD_API uint32_t xpbd_world_phase3_capabilities(void) {
    return XPBD_CAP_SOFT_BODY | XPBD_CAP_RIGID_JOINTS | XPBD_CAP_CLOTH_PLASTICITY |
           XPBD_CAP_CLOTH_TEARING | XPBD_CAP_COSSERAT_HAIR | XPBD_CAP_HAIR_COHESION |
           XPBD_CAP_HAIR_REST_CHORDS | XPBD_CAP_HAIR_WIND;
}

XPBD_WORLD_API const char* xpbd_world_last_error(void) {
    return g_world_exception_error[0] ? g_world_exception_error : g_world_last_error.c_str();
}

XPBD_WORLD_API XpbdWorldHandle xpbd_world_create(const XpbdWorldDesc* desc) try {
    clear_last_error();
    if (!desc) {
        set_last_error("xpbd_world_create: null desc");
        return 0;
    }
    auto world = std::make_unique<XpbdWorld>();
    std::string err;
    if (!world->init(*desc, err)) {
        set_last_error(err);
        return 0;
    }
    auto& reg = world_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    const XpbdWorldHandle h = reg.next_handle++;
    reg.worlds.emplace(h, std::move(world));
    return h;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API void xpbd_world_destroy(XpbdWorldHandle handle) try {
    if (handle == 0) return;
    std::unique_ptr<XpbdWorld> doomed;
    {
        auto& reg = world_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.worlds.find(handle);
        if (it != reg.worlds.end()) {
            doomed = std::move(it->second);
            reg.worlds.erase(it);
        }
    }
    doomed.reset();
} XPBD_C_ABI_CATCH()

XPBD_WORLD_API XpbdStatus xpbd_world_get_info(XpbdWorldHandle handle, XpbdWorldInfo* out_info) try {
    clear_last_error();
    if (!out_info) {
        set_last_error("xpbd_world_get_info: null out_info");
        return XPBD_STATUS_INVALID_ARGUMENT;
    }
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_world_get_info: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->get_info(*out_info, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdEntityId xpbd_add_cloth(XpbdWorldHandle handle, const XpbdClothDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_cloth: invalid world handle" : "xpbd_add_cloth: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_cloth(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_hair(XpbdWorldHandle handle, const XpbdHairDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_hair: invalid world handle" : "xpbd_add_hair: null desc");
        return 0;
    }
    std::string err;
    constexpr size_t legacy_size = offsetof(XpbdHairDesc, linear_damping);
    XpbdHairDesc normalized{};
    if (desc->struct_size == legacy_size) {
        // Copy just the old fields; its tail padding was never initialized by the ABI.
        std::memcpy(&normalized, desc, offsetof(XpbdHairDesc, reserved0));
        normalized.linear_damping = std::max(0.0f, normalized.constraint_damping);
    } else if (desc->struct_size == offsetof(XpbdHairDesc, cohesion_count)) {
        // This layout already has linear damping, but reserved1 was padding.
        std::memcpy(&normalized, desc, offsetof(XpbdHairDesc, reserved1));
    } else if (desc->struct_size == sizeof(XpbdHairDesc)) {
        normalized = *desc;
    } else {
        set_last_error("XpbdHairDesc struct_size mismatch");
        return 0;
    }
    const XpbdEntityId id = w->add_hair(normalized, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_fluid_domain(XpbdWorldHandle handle, const XpbdFluidDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_fluid_domain: invalid world handle" : "xpbd_add_fluid_domain: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_fluid_domain(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_rigid_body(XpbdWorldHandle handle, const XpbdRigidBodyDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_rigid_body: invalid world handle" : "xpbd_add_rigid_body: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_rigid_body(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_collider(XpbdWorldHandle handle, const XpbdColliderDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_collider: invalid world handle" : "xpbd_add_collider: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_collider(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_soft_body(XpbdWorldHandle handle, const XpbdSoftBodyDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_soft_body: invalid world handle" : "xpbd_add_soft_body: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_soft_body(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdEntityId xpbd_add_rigid_joint(XpbdWorldHandle handle, const XpbdRigidJointDesc* desc) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_add_rigid_joint: invalid world handle" : "xpbd_add_rigid_joint: null desc");
        return 0;
    }
    std::string err;
    const XpbdEntityId id = w->add_rigid_joint(*desc, err);
    if (id == 0) set_last_error(err);
    return id;
} XPBD_C_ABI_CATCH(0)

XPBD_WORLD_API XpbdStatus xpbd_remove_entity(XpbdWorldHandle handle, XpbdEntityId id) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_remove_entity: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->remove_entity(id, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_update_collider_mesh(XpbdWorldHandle handle, XpbdEntityId id, const float* verts, uint32_t count) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_update_collider_mesh: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->update_collider_mesh(id, verts, count, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_update_pins(XpbdWorldHandle handle, XpbdEntityId id, const float* targets, uint32_t count) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_update_pins: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->update_pins(id, targets, count, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_update_rigid_joint(
    XpbdWorldHandle handle, XpbdEntityId joint_id, const XpbdRigidJointDesc* desc
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !desc) {
        set_last_error(!w ? "xpbd_update_rigid_joint: invalid world handle" : "xpbd_update_rigid_joint: null desc");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->update_rigid_joint(joint_id, *desc, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_get_rigid_joint_state(
    XpbdWorldHandle handle, XpbdEntityId joint_id, XpbdRigidJointState* out_state
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !out_state) {
        set_last_error(!w ? "xpbd_get_rigid_joint_state: invalid world handle" : "xpbd_get_rigid_joint_state: null out_state");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->get_rigid_joint_state(joint_id, *out_state, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_configure_cloth_phase3(
    XpbdWorldHandle handle, XpbdEntityId entity_id, const XpbdClothPhase3Config* cfg
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !cfg) {
        set_last_error(!w ? "xpbd_configure_cloth_phase3: invalid world handle" : "xpbd_configure_cloth_phase3: null cfg");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->configure_cloth_phase3(entity_id, *cfg, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_configure_hair_cosserat(
    XpbdWorldHandle handle, XpbdEntityId entity_id, const XpbdHairCosseratConfig* cfg
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !cfg) {
        set_last_error(!w ? "xpbd_configure_hair_cosserat: invalid world handle" : "xpbd_configure_hair_cosserat: null cfg");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->configure_hair_cosserat(entity_id, *cfg, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_get_entity_topology_info(
    XpbdWorldHandle handle, XpbdEntityId entity_id, XpbdTopologyInfo* out_info
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !out_info) {
        set_last_error(!w ? "xpbd_get_entity_topology_info: invalid world handle" : "xpbd_get_entity_topology_info: null out_info");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->get_entity_topology_info(entity_id, *out_info, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_copy_entity_topology(
    XpbdWorldHandle handle,
    XpbdEntityId entity_id,
    uint32_t* out_triangles,
    uint32_t max_triangles,
    uint32_t* out_render_to_sim_map,
    uint32_t max_render_verts
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_copy_entity_topology: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->copy_entity_topology(
        entity_id, out_triangles, max_triangles, out_render_to_sim_map, max_render_verts, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_copy_entity_topology_events(
    XpbdWorldHandle handle,
    XpbdEntityId entity_id,
    XpbdTopologyEvent* out_events,
    uint32_t max_events,
    uint32_t* out_event_count
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_copy_entity_topology_events: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->copy_entity_topology_events(
        entity_id, out_events, max_events, out_event_count, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_set_force_fields(XpbdWorldHandle handle, const XpbdForceField* fields, uint32_t count) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_set_force_fields: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->set_force_fields(fields, count, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_set_coupling_matrix(XpbdWorldHandle handle, const XpbdCouplingConfig* cfg) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !cfg) {
        set_last_error(!w ? "xpbd_set_coupling_matrix: invalid world handle" : "xpbd_set_coupling_matrix: null cfg");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->set_coupling_matrix(*cfg, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_attach_particles_to_rigid(
    XpbdWorldHandle handle,
    XpbdEntityId cloth_or_hair_entity,
    XpbdEntityId rigid_entity,
    const uint32_t* particle_indices,
    const float* local_offsets_xyz,
    uint32_t count,
    float compliance
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w) {
        set_last_error("xpbd_attach_particles_to_rigid: invalid world handle");
        return XPBD_STATUS_INVALID_HANDLE;
    }
    std::string err;
    const XpbdStatus st = w->attach_particles_to_rigid(
        cloth_or_hair_entity, rigid_entity, particle_indices, local_offsets_xyz, count, compliance, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_world_step(XpbdWorldHandle handle, const XpbdStepParams* step, XpbdStepStats* out_stats) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !step) {
        set_last_error(!w ? "xpbd_world_step: invalid world handle" : "xpbd_world_step: null step");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->step(*step, out_stats, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API XpbdStatus xpbd_map_entity_buffer(
    XpbdWorldHandle handle, XpbdEntityId id, XpbdBufferSemantic semantic, XpbdMappedView* out_view
) try {
    clear_last_error();
    XpbdWorld* w = lookup_world(handle);
    if (!w || !out_view) {
        set_last_error(!w ? "xpbd_map_entity_buffer: invalid world handle" : "xpbd_map_entity_buffer: null out_view");
        return !w ? XPBD_STATUS_INVALID_HANDLE : XPBD_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const XpbdStatus st = w->map_entity_buffer(id, semantic, *out_view, err);
    if (st != XPBD_STATUS_OK) set_last_error(err);
    return st;
} XPBD_C_ABI_CATCH(XPBD_STATUS_BACKEND_FAILURE)

XPBD_WORLD_API void xpbd_unmap_entity_buffer(XpbdWorldHandle handle, XpbdMappedView* view) try {
    if (!view) return;
    XpbdWorld* w = lookup_world(handle);
    if (!w) return;
    w->unmap_entity_buffer(*view);
} XPBD_C_ABI_CATCH()

} // extern "C"

#undef XPBD_C_ABI_CATCH
