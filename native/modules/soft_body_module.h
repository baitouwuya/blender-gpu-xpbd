// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "module_interface.h"
#include "../core/tet_prep.h"
#include <map>

namespace xpbd::modules {
class SoftBodyModule final : public IXpbdModule {
public:
    ~SoftBodyModule() override;

    const char* name() const override { return "soft_body"; }
    bool on_register(WorldContext&, std::string&) override;
    bool on_frame_prep(WorldContext&, std::string&) override;
    bool on_predict(WorldContext&, std::string&) override;
    bool on_broadphase(WorldContext&, std::string&) override;
    bool on_solve_iter(WorldContext&, uint32_t, std::string&) override;
    bool on_substep_finish(WorldContext&, rhi::RhiCommandList&) override;
    bool on_post_vel(WorldContext&, std::string&) override;
    bool on_frame_finish(WorldContext&, std::string&) override;
    bool on_frame_post_submit(WorldContext&) override;

    // World supplies an unpublished entity ID. This method owns particle and
    // tet allocation as one transaction; do NOT also call add_particle_entity.
    bool add_soft_body(XpbdEntityId, const XpbdSoftBodyDesc&, uint32_t& particle_offset, std::string&);
    bool remove_entity(XpbdEntityId, std::string&);
    bool update_pins(XpbdEntityId, const float* targets_xyzw, uint32_t count, std::string&);
    // Optional native control. No existing public descriptor bit denotes FEM plasticity.
    bool set_plasticity(XpbdEntityId, float yield_strain, float creep_per_second, std::string&);
    const std::vector<core::tet::Face>& surface_triangles(XpbdEntityId) const; // local sim indices
    bool map_buffer(XpbdEntityId, XpbdBufferSemantic, rhi::RhiBuffer&, size_t& offset, size_t& bytes,
                    uint32_t& stride, std::string&) const;

private:
    struct Params {
        uint32_t particle_count{}, particle_offset{}, tet_count{}, tet_offset{}, surface_count{}, surface_offset{},
            tet_color_begin{}, tet_color_count{}, flags{}, phase_mask{}, bvh_node_count{}, field_count{};
        float dt{}, inv_dt{}, time{}, hydrostatic_compliance{}, deviatoric_compliance{}, damping{}, volume_scale{},
            thickness{}, friction{}, ground_z{}, gravity_x{}, gravity_y{}, gravity_z{}, young_modulus{},
            poisson_ratio{}, yield{}, creep{}, max_margin{}, surface_cell_size{};
        uint32_t surface_hash_size{};
    };
    static_assert(sizeof(Params) == 128 && offsetof(Params, dt) == 48 && offsetof(Params, gravity_z) == 96 &&
                  offsetof(Params, yield) == 108);
    struct Entity {
        explicit Entity(rhi::RhiDevice& dev) : device(dev) {}
        ~Entity() {
            device.destroy_buffer(render);
            device.destroy_buffer(render_map);
        }
        Entity(const Entity&) = delete;
        rhi::RhiDevice& device;
        Params base;
        rhi::RhiBuffer render{}, render_map{};
        std::vector<uint32_t> colors;
        std::vector<core::tet::Face> faces;
    };
    enum Kernel : uint32_t {
        Predict = 63,
        Hydro,
        Deviatoric,
        Collision,
        FinishTet,
        Commit,
        Scatter,
        SurfaceClear = 80,
        SurfaceBuild,
        SurfaceSolve,
        SurfaceApply,
    };
    rhi::RhiDevice* device_{};
    rhi::RhiBuffer surface_hash_heads_{};
    rhi::RhiBuffer surface_hash_next_{};
    rhi::RhiBuffer surface_accum_{};
    rhi::RhiBuffer surface_props_{};
    uint32_t surface_hash_capacity_{};
    uint32_t surface_next_capacity_{};
    uint32_t surface_accum_capacity_{};
    uint32_t surface_props_capacity_{};
    float surface_cell_size_{0.05f};

    core::ParticlePool* particles_{};
    core::TetPool* tets_{};
    std::map<XpbdEntityId, Entity> entities_;
    float max_margin_{};
    double elapsed_{};
    Params params(const Entity&, const WorldContext&) const;
    bool ensure_surface_storage(std::string&);
    bool rebuild_surface_hash(WorldContext&, std::string&);
    std::array<rhi::RhiBuffer, 9> tet_buffers() const;
    template <size_t N>
    bool dispatch(rhi::RhiCommandBatch&, Kernel, uint32_t, const Params&, const std::array<rhi::RhiBuffer, N>&,
                  std::string&) const;
};
} // namespace xpbd::modules
