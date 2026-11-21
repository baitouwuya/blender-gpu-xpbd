// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "cuda_driver.h"
#include "embedded_fluid_kernels.h"

#include <mutex>

namespace {

bool check_cuda(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return true;
    g_last_error = std::string(operation) + " failed (CUDA error " + std::to_string(result) + ")";
    return false;
}

bool select_fluid_device(CUdevice& device, int& major, int& minor) {
    static std::mutex driver_init_mutex;
    std::lock_guard<std::mutex> guard(driver_init_mutex);
    if (!g_cuda.load(g_last_error) || !g_cuda.select_best_device(device, g_last_error)) return false;
    if (!check_cuda(g_cuda.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
                    "Read CUDA compute capability") ||
        !check_cuda(g_cuda.cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
                    "Read CUDA compute capability")) return false;
    return major > 7 || (major == 7 && minor >= 5) ||
           fail("CUDA liquid requires an NVIDIA GPU with compute capability 7.5 or newer");
}

class FluidBackend {
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUmodule module = nullptr;
    std::array<CUfunction, fluid_passes.size()> functions{};

    DevBuffer pos, vel, vel_tmp, pred_a, pred_b, omega;
    DevBuffer active, free_slots, free_top, heads, links, lambda, delta, status;
    DevBuffer nodes, tris, bodies, sdf, emitters, outflows;
    PinnedBuffer staging;

public:
    ~FluidBackend() {
        if (!context) return;
        {
            ContextGuard guard(context);
            if (guard.active) {
                if (stream) g_cuda.cuStreamSynchronize(stream);
                for (auto* buffer : {&pos, &vel, &vel_tmp, &pred_a, &pred_b, &omega,
                                     &active, &free_slots, &free_top, &heads, &links, &lambda, &delta, &status,
                                     &nodes, &tris, &bodies, &sdf, &emitters, &outflows}) {
                    buffer->free();
                }
                if (module) g_cuda.cuModuleUnload(module);
                if (stream) g_cuda.cuStreamDestroy_v2(stream);
            }
            staging.free();
        }
        g_cuda.cuDevicePrimaryCtxRelease_v2(device);
    }

    static bool available() {
        CUdevice device = 0;
        int major = 0, minor = 0;
        return select_fluid_device(device, major, minor);
    }

    bool init(size_t cells, bool needs_post, bool needs_omega, const FluidInitialData& data) {
        int major = 0, minor = 0;
        if (!select_fluid_device(device, major, minor)) return false;
        CUcontext retained = nullptr;
        if (!check_cuda(g_cuda.cuDevicePrimaryCtxRetain(&retained, device), "Retain CUDA liquid context")) return false;
        context = retained;
        ContextGuard guard(context);
        if (!guard.active) return fail("Could not activate CUDA liquid context");

        CUresult loaded = -1;
        if (major == 8 && minor == 9) loaded = g_cuda.cuModuleLoadData(&module, g_fluid_cubin);
        if (loaded != CUDA_SUCCESS) loaded = g_cuda.cuModuleLoadData(&module, g_fluid_ptx);
        if (!check_cuda(loaded, "Load CUDA liquid kernels")) return false;
        for (size_t i = 0; i < fluid_passes.size(); ++i) {
            if (!check_cuda(g_cuda.cuModuleGetFunction(&functions[i], module, fluid_passes[i]), fluid_passes[i])) {
                g_last_error = "CUDA liquid module is missing required kernels";
                return false;
            }
        }
        if (!check_cuda(g_cuda.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "Create CUDA liquid stream")) return false;

        const size_t vec_bytes = data.positions.size_bytes();
        const size_t int_bytes = data.active.size_bytes();
        for (auto* buffer : {&pos, &vel, &pred_a, &pred_b}) {
            if (!buffer->alloc(vec_bytes)) return fail("Could not allocate CUDA liquid particle buffer");
        }
        if ((needs_post && !vel_tmp.alloc(vec_bytes)) || (needs_omega && !omega.alloc(vec_bytes)) ||
            !active.alloc(int_bytes) || !free_slots.alloc(int_bytes) || !free_top.alloc(sizeof(int)) ||
            !heads.alloc(cells * sizeof(int)) || !links.alloc(int_bytes) ||
            !lambda.alloc(data.positions.size() * sizeof(float)) || !delta.alloc(data.positions.size() * sizeof(float)) ||
            !status.alloc(sizeof(unsigned int))) return fail("Could not allocate CUDA liquid grid or state buffers");

        const size_t staging_bytes = std::max(2 * vec_bytes,
            vec_bytes + int_bytes + sizeof(unsigned int) + data.bodies.size_bytes());
        if (!staging.alloc(staging_bytes)) return fail("Could not allocate CUDA liquid pinned staging buffer");

        const auto upload = [&]() -> const char* {
            const auto send = [&](DevBuffer& buf, auto src) { return buf.upload(src.data(), src.size_bytes(), stream); };
            if (!send(nodes, data.bvh) || !send(tris, data.tris)) return "Could not upload static obstacle BVH";
            if (!send(bodies, data.bodies)) return "Could not upload CUDA liquid rigid bodies";
            if (!send(sdf, data.sdf)) return "Could not upload rigid body SDF grids";
            if (!send(emitters, data.emitters)) return "Could not upload CUDA liquid emitters";
            if (!send(outflows, data.outflows)) return "Could not upload CUDA liquid outflows";
            if (!send(pos, data.positions) || !send(vel, data.velocities) || !send(active, data.active) ||
                !send(free_slots, data.free_slots) || !free_top.upload(&data.free_top, sizeof(int), stream)) {
                return "Could not upload CUDA liquid particles";
            }
            return nullptr;
        };
        const char* error = upload();
        // Retire even partial uploads while the caller's CPU vectors still live.
        const CUresult retired = g_cuda.cuStreamSynchronize(stream);
        return error ? fail(error) : check_cuda(retired, "Initialize CUDA liquid particles");
    }

    class Frame {
        FluidBackend& b;
        const FluidFrameParams& k;
        ContextGuard guard;

        template<typename... Args>
        bool launch(CUfunction f, unsigned int count, unsigned int threads, Args... args) const {
            void* inputs[] = {&args...};
            return check_cuda(g_cuda.cuLaunchKernel(f, (count + threads - 1) / threads, 1, 1, threads, 1, 1,
                                                   0, b.stream, inputs, nullptr), "Launch CUDA liquid pass");
        }

    public:
        Frame(FluidBackend& backend, const FluidFrameParams& params) : b(backend), k(params), guard(b.context) {}

        bool begin() {
            if (!guard.active) return fail("Could not activate CUDA liquid context");
            return check_cuda(g_cuda.cuMemsetD32Async(b.status.ptr, 0, 1, b.stream), "Clear liquid simulation status");
        }

        bool clear_grid() const {
            return check_cuda(g_cuda.cuMemsetD32Async(b.heads.ptr, 0xffffffffu, k.cells, b.stream), "Clear liquid neighbor grid");
        }

        bool run(FluidPass pass, const FluidBindings& io) const {
            constexpr unsigned int threads = 128;
            const CUfunction f = b.functions[size_t(pass)];
            const CUdeviceptr positions[] = {b.pos.ptr, b.pred_a.ptr, b.pred_b.ptr};
            const auto pred = positions[size_t(io.pred)], corrected = positions[size_t(io.corrected)];
            const bool swap = io.swap_velocities;
            const auto vel = swap ? b.vel_tmp.ptr : b.vel.ptr;
            const auto vel_out = swap ? b.vel.ptr : b.vel_tmp.ptr;
            const int cap = k.capacity;
            const auto active = b.active.ptr, pos = b.pos.ptr, heads = b.heads.ptr, links = b.links.ptr;
            const auto nodes = b.nodes.ptr, tris = b.tris.ptr, bodies = b.bodies.ptr, sdf = b.sdf.ptr;
            const auto status = b.status.ptr;

            switch (pass) {
                case FluidPass::Outflow:
                    return launch(f, cap, threads, cap, k.frame_index, active, pos, vel, b.free_slots.ptr,
                                  b.free_top.ptr, b.outflows.ptr, k.num_outflows);
                case FluidPass::Bin:
                    return launch(f, cap, threads, cap, active, pred, k.grid, heads, links);
                case FluidPass::Inflow:
                    return launch(f, k.num_emitters, threads, k.num_emitters, k.frame_index, b.emitters.ptr,
                                  k.grid, heads, links, pos, active, pos, vel, b.free_slots.ptr, b.free_top.ptr,
                                  k.obs_clearance, nodes, k.num_bvh_nodes, tris, bodies, k.num_bodies, sdf);
                case FluidPass::Predict:
                    return launch(f, cap, threads, cap, active, pos, vel, pred, b.lambda.ptr, k.gravity, k.dt, k.grid,
                                  k.obs_clearance, nodes, k.num_bvh_nodes, tris, status);
                case FluidPass::Density:
                    return launch(f, cap, threads, cap, active, pred, k.grid, heads, links, k.alpha, b.lambda.ptr, b.delta.ptr);
                case FluidPass::Correct:
                    return launch(f, cap, threads, cap, active, pred, corrected, k.grid, heads, links, b.delta.ptr,
                                  k.pair_sep, k.obs_clearance, nodes, k.num_bvh_nodes, tris, bodies, k.num_bodies, sdf, status);
                case FluidPass::BodyPredict:
                    return launch(f, 1, 1, bodies, k.num_bodies, k.gravity, k.dt, k.grid, nodes, k.num_bvh_nodes, tris, sdf, status);
                case FluidPass::BodySolve:
                    return launch(f, 1, 1, bodies, k.num_bodies, k.grid, nodes, k.num_bvh_nodes, tris, sdf, status);
                case FluidPass::BodyProject:
                    return launch(f, cap, threads, cap, active, corrected, bodies, k.num_bodies, sdf, k.grid,
                                  k.obs_clearance, nodes, k.num_bvh_nodes, tris, status);
                case FluidPass::Commit:
                    return launch(f, cap, threads, cap, active, pred, pos, vel, k.grid, k.inv_dt, k.obs_clearance,
                                  k.obs_friction, nodes, k.num_bvh_nodes, tris);
                case FluidPass::BodyCommit:
                    return launch(f, 1, 1, bodies, k.num_bodies, k.grid, k.inv_dt);
                case FluidPass::DragGather:
                    return launch(f, cap, threads, cap, active, pos, vel, bodies, k.num_bodies, sdf);
                case FluidPass::DragBodies:
                    return launch(f, 1, 1, bodies, k.num_bodies);
                case FluidPass::DragParticles:
                    return launch(f, cap, threads, cap, active, pos, vel, bodies, k.num_bodies, sdf, k.grid);
                case FluidPass::Vorticity:
                    return launch(f, cap, threads, cap, active, pos, vel, b.omega.ptr, k.grid, heads, links);
                case FluidPass::VelocityPost:
                    return launch(f, cap, threads, cap, active, pos, vel, k.vort_eps_dt > 0.0f ? b.omega.ptr : CUdeviceptr(0),
                                  vel_out, k.grid, heads, links, k.xsph_blend, k.vort_eps_dt, k.obs_clearance,
                                  nodes, k.num_bvh_nodes, tris);
                case FluidPass::Count: std::terminate();
            }
            std::terminate();
        }

        bool finish(FluidReadback& read) const {
            const size_t vec_bytes = size_t(k.capacity) * sizeof(FluidVec3);
            const size_t int_bytes = size_t(k.capacity) * sizeof(int);
            auto* staging = static_cast<char*>(b.staging.ptr);
            auto* active = reinterpret_cast<int*>(staging + vec_bytes);
            auto* status = reinterpret_cast<unsigned int*>(staging + vec_bytes + int_bytes);
            auto* bodies = reinterpret_cast<FluidBodyState*>(status + 1);
            const auto copy = [&](void* dst, const DevBuffer& src, size_t size, const char* name) {
                return check_cuda(g_cuda.cuMemcpyDtoHAsync_v2(dst, src.ptr, size, b.stream), name);
            };
            if (!copy(staging, b.pos, vec_bytes, "Read liquid positions") ||
                !copy(active, b.active, int_bytes, "Read liquid active flags") ||
                !copy(status, b.status, sizeof(*status), "Read liquid status") ||
                (k.num_bodies > 0 && !copy(bodies, b.bodies, size_t(k.num_bodies) * sizeof(FluidBodyState), "Read liquid rigid bodies")) ||
                !check_cuda(g_cuda.cuStreamSynchronize(b.stream), "CUDA liquid frame")) return false;
            read = {reinterpret_cast<const FluidVec3*>(staging), active, bodies, *status};
            return true;
        }
    };
};

} // namespace
