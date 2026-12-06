// SPDX-License-Identifier: GPL-2.0-or-later
#include "soft_body_module.h"
#include <bit>

namespace xpbd::modules {
using core::Float4;
using core::Uint4;
using rhi::RhiBuffer;
namespace {
template <class T>
bool upload(rhi::RhiDevice& dev, RhiBuffer buf, uint32_t first, const std::vector<T>& v, std::string& err) {
    return dev.upload_buffer(buf, size_t(first) * sizeof(T), v.data(), v.size() * sizeof(T), err);
}
using Range = std::pair<uint32_t, uint32_t>;
uint32_t first_fit(std::vector<Range>& used, uint32_t count) {
    std::sort(used.begin(), used.end());
    uint32_t start = 0;
    for (auto [off, len] : used) {
        if (off - start >= count)
            break;
        start = off + len;
    }
    return start;
}

uint32_t next_pow2(uint32_t value) {
    uint32_t result = 1u;
    while (result < std::max(value, 1u)) result <<= 1u;
    return result;
}
} // namespace

SoftBodyModule::~SoftBodyModule() {
    if (!device_) return;
    device_->destroy_buffer(surface_hash_heads_);
    device_->destroy_buffer(surface_hash_next_);
    device_->destroy_buffer(surface_accum_);
    device_->destroy_buffer(surface_props_);
}

bool SoftBodyModule::on_register(WorldContext& c, std::string& err) {
    if (!c.device || !c.batch || !c.particles || !c.tet_pool || !c.force_field_pool || !c.shared_bvh) {
        err = "SoftBodyModule requires the world device, batch, particle, tet, force-field and BVH pools";
        return false;
    }
    device_ = c.device;
    particles_ = c.particles;
    tets_ = c.tet_pool;
    return true;
}

bool SoftBodyModule::add_soft_body(XpbdEntityId id, const XpbdSoftBodyDesc& d, uint32_t& particle_offset,
                                   std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Add soft body", err))
        return false;
    if (!id || entities_.contains(id)) {
        err = "Invalid or duplicate soft-body ID";
        return false;
    }
    core::tet::Prepared mesh;
    if (!core::tet::prepare(d, mesh, err))
        return false;

    float min_xyz[3] = {d.positions_xyz[0], d.positions_xyz[1], d.positions_xyz[2]};
    float max_xyz[3] = {min_xyz[0], min_xyz[1], min_xyz[2]};
    for (uint32_t i = 1; i < d.vertex_count; ++i) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const float value = d.positions_xyz[3u * i + axis];
            min_xyz[axis] = std::min(min_xyz[axis], value);
            max_xyz[axis] = std::max(max_xyz[axis], value);
        }
    }
    const float max_extent = std::max({
        max_xyz[0] - min_xyz[0],
        max_xyz[1] - min_xyz[1],
        max_xyz[2] - min_xyz[2],
    });
    surface_cell_size_ = std::max(surface_cell_size_, 4.0f * d.thickness);
    for (const auto& face : mesh.surface) {
        const float* a = d.positions_xyz + 3u * face[0];
        const float* b = d.positions_xyz + 3u * face[1];
        const float* c = d.positions_xyz + 3u * face[2];
        const float ab = std::sqrt(
            (a[0] - b[0]) * (a[0] - b[0]) +
            (a[1] - b[1]) * (a[1] - b[1]) +
            (a[2] - b[2]) * (a[2] - b[2]));
        const float ac = std::sqrt(
            (a[0] - c[0]) * (a[0] - c[0]) +
            (a[1] - c[1]) * (a[1] - c[1]) +
            (a[2] - c[2]) * (a[2] - c[2]));
        const float bc = std::sqrt(
            (b[0] - c[0]) * (b[0] - c[0]) +
            (b[1] - c[1]) * (b[1] - c[1]) +
            (b[2] - c[2]) * (b[2] - c[2]));
        surface_cell_size_ = std::max(surface_cell_size_, std::max({ab, ac, bc}));
    }

    auto& dev = *device_;
    auto& p = *particles_;
    auto& t = *tets_;
    const uint32_t np = d.vertex_count, nt = d.tet_count, ns = static_cast<uint32_t>(mesh.surface.size()),
                   po = p.count;
    std::vector<Range> tr, sr;
    for (auto& [k, e] : entities_) {
        tr.emplace_back(e.base.tet_offset, e.base.tet_count);
        sr.emplace_back(e.base.surface_offset, e.base.surface_count);
    }
    const uint32_t to = first_fit(tr, nt), so = first_fit(sr, ns);
    // Slot-3 scalar lane addressing in the post shaders uses 4*i+[0..3].
    if (uint64_t(po) + np > (uint64_t(1) << 30) || uint64_t(to) + nt > (uint64_t(1) << 30) ||
        uint64_t(so) + ns > 0x7fffffffu) {
        err = "Soft-body buffer addressing limit exceeded";
        return false;
    }
    if (!p.ensure_capacity(dev, po + np, err) || !p.enable_pin_storage(dev, err) ||
        !t.ensure_capacity(dev, to + nt, err) || !t.ensure_surface_capacity(dev, so + ns, err))
        return false;
    if (!ensure_surface_storage(err))
        return false;
    // A staging node owns render buffers immediately. Inserting its node handle
    // publishes the entity only after all fallible GPU operations have completed.
    decltype(entities_) pending;
    auto& e = pending.try_emplace(id, dev).first->second;
    e.colors = std::move(mesh.offsets);
    e.faces = std::move(mesh.surface);

    std::vector<uint32_t> surface_vertex(np, 0u);
    for (const auto& face : e.faces) {
        surface_vertex[face[0]] = 1u;
        surface_vertex[face[1]] = 1u;
        surface_vertex[face[2]] = 1u;
    }

    auto& b = e.base;
    b.particle_offset = po;
    b.particle_count = np;
    b.tet_offset = to;
    b.tet_count = nt;
    b.surface_offset = so;
    b.surface_count = ns;
    b.flags = d.flags;
    b.phase_mask = XPBD_PHASE_SOFT_BODY;
    b.damping = d.damping;
    b.friction = d.friction;
    b.volume_scale = d.volume_scale;
    b.thickness = d.thickness;
    b.young_modulus = d.young_modulus;
    b.poisson_ratio = d.poisson_ratio;
    b.hydrostatic_compliance = d.hydrostatic_compliance;
    b.deviatoric_compliance = d.deviatoric_compliance;
    std::vector<Float4> pos(np), vel(np), pins(np), props(np);
    std::vector<Uint4> meta(np);
    for (size_t i = 0; i < np; ++i) {
        const float* x = d.positions_xyz + 3 * i;
        pos[i] = {x[0], x[1], x[2], d.inverse_masses ? d.inverse_masses[i] : 1.f};
        if (d.velocities_xyz) {
            const float* v = d.velocities_xyz + 3 * i;
            vel[i] = {v[0], v[1], v[2], 0};
        }
        pins[i] = {x[0], x[1], x[2], d.pin_weights ? d.pin_weights[i] : 0.f};
        props[i] = {d.thickness, d.friction, 0.0f, 0.0f};
        meta[i] = {
            id,
            d.material_id,
            XPBD_PHASE_SOFT_BODY,
            XPBD_PARTICLE_ACTIVE | (surface_vertex[i] ? (1u << 10) : 0u),
        };
    }
    std::vector<Uint4> ids(nt), tet_meta(nt), faces(ns);
    std::vector<Float4> cols[3], material(nt), parameters(nt), lambdas(nt);
    for (auto& col : cols)
        col.resize(nt);
    for (uint32_t c = 0; c + 1 < e.colors.size(); ++c)
        for (uint32_t j = e.colors[c]; j < e.colors[c + 1]; ++j) {
            auto& elem = mesh.elements[j];
            auto i = elem.ids;
            ids[j] = {po + i[0], po + i[1], po + i[2], po + i[3]};
            tet_meta[j] = {id, core::XPBD_CONSTRAINT_ACTIVE, c, 0};
            lambdas[j] = {0, 0, std::bit_cast<float>(tet_meta[j].y), std::bit_cast<float>(id)};
            material[j] = elem.material;
            parameters[j] = elem.params;
            for (size_t k = 0; k < 3; ++k)
                cols[k][j] = elem.inv[k];
        }
    std::vector<uint32_t> render_map(size_t(ns) * 3);
    std::vector<Float4> render(render_map.size());
    for (size_t j = 0; j < ns; ++j) {
        auto f = e.faces[j];
        faces[j] = {po + f[0], po + f[1], po + f[2], id};
        for (size_t k = 0; k < 3; ++k) {
            render_map[3 * j + k] = f[k];
            render[3 * j + k] = pos[f[k]];
        }
    }
    e.render = dev.create_buffer(render.size() * sizeof(Float4), rhi::RHI_BUFFER_DEFAULT, "SoftBody.render", err);
    if (!e.render.valid())
        return false;
    e.render_map = dev.create_buffer(render_map.size() * sizeof(uint32_t), rhi::RHI_BUFFER_DEFAULT,
                                     "SoftBody.render_to_sim", err);
    if (!e.render_map.valid())
        return false;
    if (!upload(dev, e.render, 0, render, err) || !upload(dev, e.render_map, 0, render_map, err) ||
        !upload(dev, t.tet_indices, to, ids, err) || !upload(dev, t.dm_inv_col0, to, cols[0], err) ||
        !upload(dev, t.dm_inv_col1, to, cols[1], err) || !upload(dev, t.dm_inv_col2, to, cols[2], err) ||
        !upload(dev, t.rest_material, to, material, err) || !upload(dev, t.tet_params, to, parameters, err) ||
        !upload(dev, t.tet_meta, to, tet_meta, err) || !upload(dev, t.tet_lambdas, to, lambdas, err) ||
        !upload(dev, t.surface_triangles, so, faces, err) ||
        !upload(dev, surface_props_, po, props, err) ||
        !upload(dev, p.pos, po, pos, err) ||
        !upload(dev, p.prev_pos, po, pos, err) || !upload(dev, p.pred_pos, po, pos, err) ||
        !upload(dev, p.vel, po, vel, err) || !upload(dev, p.pin_target, po, pins, err) ||
        !dev.zero_buffer(p.ext_force, size_t(po) * 16, size_t(np) * 16, err))
        return false;
    if (p.has_fluid_storage && !upload(dev, p.active, po, std::vector<uint32_t>(np, 1), err))
        return false;
    if (p.has_wetness_storage && !dev.zero_buffer(p.wetness, size_t(po) * 4, size_t(np) * 4, err))
        return false;
    if (!upload(dev, p.meta, po, meta, err))
        return false;
    entities_.insert(pending.extract(id));
    t.count = std::max(t.count, to + nt);
    t.surface_count = std::max(t.surface_count, so + ns);
    p.count = po + np;
    particle_offset = po;
    return true;
}

bool SoftBodyModule::remove_entity(XpbdEntityId id, std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Remove soft body", err))
        return false;
    auto it = entities_.find(id);
    if (it == entities_.end()) {
        err = "Unknown soft body";
        return false;
    }
    auto b = it->second.base;
    if (!device_->zero_buffer(particles_->meta, size_t(b.particle_offset) * 16, size_t(b.particle_count) * 16,
                              err) ||
        (particles_->has_fluid_storage && !device_->zero_buffer(particles_->active, size_t(b.particle_offset) * 4,
                                                                size_t(b.particle_count) * 4, err)) ||
        !device_->zero_buffer(tets_->tet_meta, size_t(b.tet_offset) * 16, size_t(b.tet_count) * 16, err))
        return false;
    entities_.erase(it);
    tets_->count = tets_->surface_count = 0;
    for (auto& [k, e] : entities_) {
        tets_->count = std::max(tets_->count, e.base.tet_offset + e.base.tet_count);
        tets_->surface_count = std::max(tets_->surface_count, e.base.surface_offset + e.base.surface_count);
    }
    // Particle offsets are shared with other modules and remain stable.
    return true;
}
bool SoftBodyModule::update_pins(XpbdEntityId id, const float* xyzw, uint32_t n, std::string& err) {
    if (!core::assert_no_active_mappings(*device_, "Update soft-body pins", err))
        return false;
    auto it = entities_.find(id);
    if (it == entities_.end() || !(it->second.base.flags & XPBD_SOFT_BODY_FLAG_ENABLE_PINS) ||
        n > it->second.base.particle_count || (n && !xyzw)) {
        err = "Invalid soft-body pin update";
        return false;
    }
    for (size_t i = 0; i < size_t(n) * 4; ++i)
        if (!std::isfinite(xyzw[i]) || (i % 4 == 3 && !(xyzw[i] >= 0 && xyzw[i] <= 1))) {
            err = "Invalid soft-body pin target or weight";
            return false;
        }
    return !n || device_->upload_buffer(particles_->pin_target, size_t(it->second.base.particle_offset) * 16, xyzw,
                                        size_t(n) * 16, err);
}
bool SoftBodyModule::set_plasticity(XpbdEntityId id, float yield, float creep, std::string& err) {
    auto it = entities_.find(id);
    if (it == entities_.end() || !(yield >= 0 && creep >= 0 && std::isfinite(yield) && std::isfinite(creep))) {
        err = "Invalid soft-body plasticity configuration";
        return false;
    }
    it->second.base.yield = yield;
    it->second.base.creep = creep;
    return true;
}
const std::vector<core::tet::Face>& SoftBodyModule::surface_triangles(XpbdEntityId id) const {
    return entities_.at(id).faces;
}
bool SoftBodyModule::map_buffer(XpbdEntityId id, XpbdBufferSemantic s, RhiBuffer& buf, size_t& off, size_t& bytes,
                                uint32_t& stride, std::string& err) const {
    auto it = entities_.find(id);
    if (it == entities_.end()) {
        err = "Unknown soft body";
        return false;
    }
    const auto& e = it->second;
    if (s == XPBD_BUFFER_RENDER_POS) {
        buf = e.render;
        stride = 16;
    } else if (s == XPBD_BUFFER_RENDER_TO_SIM) {
        buf = e.render_map;
        stride = 4;
    } else {
        err = "Not a soft-body render buffer";
        return false;
    }
    off = 0;
    bytes = buf.byte_size;
    return true;
}

SoftBodyModule::Params SoftBodyModule::params(const Entity& e, const WorldContext& c) const {
    auto p = e.base;
    p.dt = c.substep_dt;
    p.inv_dt = 1.f / p.dt;
    p.time = static_cast<float>(elapsed_ + double(c.substep_index) * p.dt);
    p.gravity_x = c.gravity[0];
    p.gravity_y = c.gravity[1];
    p.gravity_z = c.gravity[2];
    p.max_margin = max_margin_;
    p.surface_cell_size = surface_cell_size_;
    p.surface_hash_size = surface_hash_capacity_;
    p.bvh_node_count = c.shared_bvh->node_count();
    p.field_count = c.force_field_pool->count;
    return p;
}
std::array<RhiBuffer, 9> SoftBodyModule::tet_buffers() const {
    auto& t = *tets_;
    return {particles_->pred_pos, t.tet_indices, t.dm_inv_col0, t.dm_inv_col1, t.dm_inv_col2,
            t.rest_material,      t.tet_params,  t.tet_lambdas, t.tet_meta};
}
template <size_t N>
bool SoftBodyModule::dispatch(rhi::RhiCommandBatch& batch, Kernel k, uint32_t count, const Params& p,
                              const std::array<RhiBuffer, N>& buffers, std::string& err) const {
    const auto* pipe = device_->get_pipeline(k);
    if (!pipe || pipe->num_storage_buffers != N || pipe->push_constant_bytes != sizeof(p) ||
        pipe->threadgroup_size != 256) {
        err = "Soft-body kernel contract mismatch at ID " + std::to_string(k);
        return false;
    }
    constexpr uint32_t limit = 65535u * 256u; // Vulkan 1.1 minimum guaranteed dispatch range
    for (uint32_t start = 0; start < count;) {
        auto chunk = p;
        uint32_t n = std::min(limit, count - start);
        switch (k) {
        case SurfaceClear:
            break;
        case SurfaceBuild:
            chunk.surface_offset += start;
            chunk.surface_count = n;
            break;
        case Hydro:
        case Deviatoric:
            chunk.tet_color_begin += start;
            chunk.tet_color_count = n;
            break;
        case FinishTet:
            chunk.tet_offset += start;
            chunk.tet_count = n;
            break;
        case Scatter:
            chunk.surface_offset += start;
            chunk.surface_count = n;
            chunk.tet_color_begin = start;
            break;
        default:
            chunk.particle_offset += start;
            chunk.particle_count = n;
            break;
        }
        if (!batch.dispatch(*pipe, n, buffers.data(), N, &chunk, sizeof(chunk), err))
            return false;
        start += n;
    }
    batch.barrier();
    return true;
}

bool SoftBodyModule::ensure_surface_storage(std::string& err) {
    if (!device_ || !particles_ || !tets_) {
        err = "Soft-body surface storage is unavailable";
        return false;
    }

    if (particles_->capacity > surface_props_capacity_) {
        const uint32_t old_capacity = surface_props_capacity_;
        surface_props_capacity_ = core::next_grown_capacity(
            old_capacity, particles_->capacity, 256u);
        if (!core::grow_gpu_buffer(
                *device_,
                surface_props_,
                static_cast<size_t>(old_capacity) * sizeof(Float4),
                static_cast<size_t>(surface_props_capacity_) * sizeof(Float4),
                "SoftBody.surface_props",
                err))
            return false;
        if (!device_->zero_buffer(
                surface_props_,
                static_cast<size_t>(old_capacity) * sizeof(Float4),
                static_cast<size_t>(surface_props_capacity_ - old_capacity) * sizeof(Float4),
                err))
            return false;
    }

    if (particles_->capacity > surface_accum_capacity_) {
        const uint32_t old_capacity = surface_accum_capacity_;
        surface_accum_capacity_ = core::next_grown_capacity(
            old_capacity, particles_->capacity, 256u);
        if (!core::grow_gpu_buffer(
                *device_,
                surface_accum_,
                static_cast<size_t>(old_capacity) * 8u * sizeof(uint32_t),
                static_cast<size_t>(surface_accum_capacity_) * 8u * sizeof(uint32_t),
                "SoftBody.surface_accum",
                err))
            return false;
        if (!device_->zero_buffer(
                surface_accum_,
                static_cast<size_t>(old_capacity) * 8u * sizeof(uint32_t),
                static_cast<size_t>(surface_accum_capacity_ - old_capacity) * 8u * sizeof(uint32_t),
                err))
            return false;
    }

    if (tets_->surface_capacity > surface_next_capacity_) {
        const uint32_t old_capacity = surface_next_capacity_;
        surface_next_capacity_ = core::next_grown_capacity(
            old_capacity, tets_->surface_capacity, 256u);
        if (!core::grow_gpu_buffer(
                *device_,
                surface_hash_next_,
                static_cast<size_t>(old_capacity) * sizeof(uint32_t),
                static_cast<size_t>(surface_next_capacity_) * sizeof(uint32_t),
                "SoftBody.surface_hash_next",
                err))
            return false;
    }

    const uint32_t required_hash = next_pow2(
        std::max(tets_->surface_count * 4u, 256u));
    if (required_hash > surface_hash_capacity_) {
        rhi::RhiBuffer fresh = device_->create_buffer(
            static_cast<size_t>(required_hash) * sizeof(uint32_t),
            rhi::RHI_BUFFER_DEFAULT,
            "SoftBody.surface_hash_heads",
            err);
        if (!fresh.valid())
            return false;
        device_->destroy_buffer(surface_hash_heads_);
        surface_hash_heads_ = fresh;
        surface_hash_capacity_ = required_hash;
    }

    return true;
}

bool SoftBodyModule::rebuild_surface_hash(WorldContext& c, std::string& err) {
    if (entities_.empty() || !surface_hash_heads_.valid() || surface_hash_capacity_ == 0)
        return true;

    const auto& first = entities_.begin()->second;
    const auto clear_params = params(first, c);
    const std::array clear_buffers = {surface_hash_heads_};
    if (!dispatch(
            *c.batch,
            SurfaceClear,
            surface_hash_capacity_,
            clear_params,
            clear_buffers,
            err))
        return false;

    const std::array build_buffers = {
        particles_->pred_pos,
        tets_->surface_triangles,
        surface_hash_heads_,
        surface_hash_next_,
    };
    for (auto& [id, entity] : entities_) {
        if (entity.base.surface_count == 0)
            continue;
        if (!dispatch(
                *c.batch,
                SurfaceBuild,
                entity.base.surface_count,
                params(entity, c),
                build_buffers,
                err))
            return false;
    }
    return true;
}

bool SoftBodyModule::on_frame_prep(WorldContext& c, std::string& err) {
    if (entities_.empty())
        return true;
    if (!(c.substep_dt > 0 && std::isfinite(c.substep_dt) && std::isfinite(1.f / c.substep_dt))) {
        err = "Invalid soft-body substep";
        return false;
    }
    if (!ensure_surface_storage(err))
        return false;

    max_margin_ = 0;
    for (const auto& col : c.shared_bvh->colliders)
        max_margin_ = std::max(max_margin_, col.margin);

    const bool body_collision = std::any_of(
        entities_.begin(),
        entities_.end(),
        [](const auto& kv) {
            return (kv.second.base.flags & XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION) != 0;
        });

    if (!body_collision)
        return true;

    if (!c.shared_bvh->empty()) {
        if (!core::assert_no_active_mappings(*device_, "Prepare soft-body colliders", err) ||
            !c.shared_bvh->upload(*device_, err))
            return false;
        const auto* refit = device_->get_pipeline(24u);
        if (!refit) {
            err = "Missing shared BVH refit pipeline";
            return false;
        }
        if (!c.shared_bvh->refit_gpu(*c.batch, *refit, err))
            return false;
    }
    return true;
}

bool SoftBodyModule::on_predict(WorldContext& c, std::string& err) {
    auto& p = *particles_;
    auto& f = *c.force_field_pool;
    const std::array buffers = {p.pos,  p.prev_pos,   p.pred_pos, p.vel, p.ext_force,
                                p.meta, p.pin_target, f.data,     f.meta};
    for (auto& [id, e] : entities_)
        if (!dispatch(*c.batch, Predict, e.base.particle_count, params(e, c), buffers, err))
            return false;
    return true;
}

bool SoftBodyModule::on_broadphase(WorldContext& c, std::string& err) {
    if (entities_.size() < 2u)
        return true;
    const bool body_collision = std::any_of(
        entities_.begin(),
        entities_.end(),
        [](const auto& kv) {
            return (kv.second.base.flags & XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION) != 0;
        });
    if (!body_collision)
        return true;
    return rebuild_surface_hash(c, err);
}

bool SoftBodyModule::on_solve_iter(WorldContext& c, uint32_t, std::string& err) {
    auto tb = tet_buffers();
    auto& g = c.shared_bvh->gpu;
    auto& p = *particles_;
    const std::array cb = {p.pred_pos,
                           p.pos,
                           p.meta,
                           p.vel,
                           g.bounds,
                           g.topology,
                           g.triangles,
                           g.vertices,
                           g.previous_vertices,
                           g.surface_velocity,
                           g.collider_props,
                           g.triangle_open_masks,
                           g.pseudo_normals,
                           g.component_host_masks};
    const bool pair_collision =
        entities_.size() >= 2u &&
        std::any_of(
            entities_.begin(),
            entities_.end(),
            [](const auto& kv) {
                return (kv.second.base.flags & XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION) != 0;
            });
    if (pair_collision) {
        const std::array surface_buffers = {
            p.pred_pos,
            p.prev_pos,
            p.meta,
            tets_->surface_triangles,
            surface_hash_heads_,
            surface_hash_next_,
            surface_props_,
            surface_accum_,
        };
        for (auto& [id, e] : entities_) {
            if ((e.base.flags & XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION) == 0)
                continue;
            if (!dispatch(*c.batch, SurfaceSolve, e.base.particle_count, params(e, c), surface_buffers, err))
                return false;
        }

        const std::array apply_buffers = {p.pred_pos, surface_accum_, p.meta};
        for (auto& [id, e] : entities_) {
            if (!dispatch(*c.batch, SurfaceApply, e.base.particle_count, params(e, c), apply_buffers, err))
                return false;
        }
    }

    for (auto& [id, e] : entities_) {
        auto b = params(e, c);
        for (size_t color = 0; color + 1 < e.colors.size(); ++color) {
            b.tet_color_begin = e.colors[color];
            b.tet_color_count = e.colors[color + 1] - e.colors[color];
            if (!dispatch(*c.batch, Deviatoric, b.tet_color_count, b, tb, err) ||
                !dispatch(*c.batch, Hydro, b.tet_color_count, b, tb, err))
                return false;
        }
        if ((b.flags & (XPBD_SOFT_BODY_FLAG_ENABLE_GROUND | XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION)) &&
            !dispatch(*c.batch, Collision, b.particle_count, b, cb, err))
            return false;
    }
    return true;
}
bool SoftBodyModule::on_substep_finish(WorldContext& c, rhi::RhiCommandList& list) {
    // The hook has no error argument. World must set context.error to its step error.
    for (auto& [id, e] : entities_)
        if (!dispatch(list, FinishTet, e.base.tet_count, params(e, c), tet_buffers(), *c.error))
            return false;
    return true;
}
bool SoftBodyModule::on_post_vel(WorldContext& c, std::string& err) {
    auto& p = *particles_;
    const std::array buffers = {p.pos, p.pred_pos, p.vel, p.meta};
    for (auto& [id, e] : entities_)
        if (!dispatch(*c.batch, Commit, e.base.particle_count, params(e, c), buffers, err))
            return false;
    return true;
}
bool SoftBodyModule::on_frame_finish(WorldContext& c, std::string& err) {
    for (auto& [id, e] : entities_) {
        const std::array buffers = {particles_->pred_pos, tets_->surface_triangles, e.render, e.render_map};
        if (!dispatch(*c.batch, Scatter, e.base.surface_count, params(e, c), buffers, err))
            return false;
    }
    return true;
}
bool SoftBodyModule::on_frame_post_submit(WorldContext& c) {
    elapsed_ += double(c.substep_dt) * c.substep_count;
    return true;
}
} // namespace xpbd::modules
