// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "fluid_metal_common_msl.h"
#include "fluid_metal_particles_msl.h"
#include "fluid_metal_bodies_msl.h"

namespace {

std::string fluid_metal_error(const char* op, NSError* error) {
    return error ? std::string(op) + ": " + error.localizedDescription.UTF8String : std::string(op) + " failed";
}

struct FluidMetalPipeline {
    id<MTLComputePipelineState> state = nil;
    NSUInteger threads = 0;
};

struct FluidMetalPipelines {
    id<MTLDevice> device = nil;
    std::array<FluidMetalPipeline, fluid_passes.size()> passes;
    FluidMetalPipeline clear_counts, scan_totals, scan_offsets, scan_cells, scatter, gather_vel;
    std::string error;

    FluidMetalPipelines() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                error = "Metal liquid requires a Metal GPU";
                return;
            }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_0;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            const std::string source = std::string(fluid_metal::common_msl) + fluid_metal::particles_msl + fluid_metal::bodies_msl;
            NSError* diagnostic = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:@(source.c_str()) options:opts error:&diagnostic];
            if (!library || diagnostic) {
                error = fluid_metal_error("Compile Metal liquid MSL", diagnostic);
                return;
            }
            for (size_t i = 0; i < fluid_passes.size(); ++i) {
                const auto pass = static_cast<FluidPass>(i);
                const bool serial = pass == FluidPass::BodyPredict || pass == FluidPass::BodySolve ||
                    pass == FluidPass::BodyCommit || pass == FluidPass::DragBodies;
                if (!compile(library, fluid_passes[i], serial ? 1 : 256, passes[i])) return;
            }
            if (!compile(library, "fluid_clear_counts", 256, clear_counts) ||
                !compile(library, "fluid_scan_block_totals", fluid_metal::scan_threads, scan_totals) ||
                !compile(library, "fluid_scan_block_offsets", fluid_metal::scan_threads, scan_offsets) ||
                !compile(library, "fluid_scan_cells", fluid_metal::scan_threads, scan_cells) ||
                !compile(library, "fluid_scatter_sorted", 256, scatter)) return;
            compile(library, "fluid_gather_sorted_vel", 256, gather_vel);
        }
    }

    bool compile(id<MTLLibrary> library, const char* name, NSUInteger threads, FluidMetalPipeline& out) {
        id<MTLFunction> function = [library newFunctionWithName:@(name)];
        if (!function) {
            error = std::string("Missing Metal liquid kernel ") + name;
            return false;
        }
        NSError* diagnostic = nil;
        out.state = [device newComputePipelineStateWithFunction:function error:&diagnostic];
        if (!out.state || diagnostic) {
            error = fluid_metal_error(name, diagnostic);
            return false;
        }
        if (out.state.threadExecutionWidth != 32 || out.state.maxTotalThreadsPerThreadgroup < threads) {
            error = std::string("Unsupported Metal launch geometry for ") + name +
                    " (SIMD width " + std::to_string(out.state.threadExecutionWidth) +
                    ", max threads " + std::to_string(out.state.maxTotalThreadsPerThreadgroup) + ")";
            return false;
        }
        out.threads = threads;
        return true;
    }
};

const FluidMetalPipelines& fluid_metal_pipelines() {
    // C++ initializes this cache once per dylib, including concurrent create/available calls.
    static const FluidMetalPipelines cache;
    return cache;
}

class FluidBackend {
    using Slot = fluid_metal::BufferIndex;
    static constexpr size_t slots_count = Slot::buf_block_offsets + 1;
    id<MTLCommandQueue> queue = nil;
    std::array<id<MTLBuffer>, slots_count> storage{};

public:
    static bool available() {
        const auto& cache = fluid_metal_pipelines();
        return cache.error.empty() || fail_str(cache.error);
    }

    bool init(size_t cells, bool needs_post, bool needs_omega, const FluidInitialData& data) {
        @autoreleasepool {
            if (!available()) return false;
            id<MTLDevice> device = fluid_metal_pipelines().device;
            queue = [device newCommandQueue];
            if (!queue) return fail("Could not create Metal liquid command queue");
            constexpr auto options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
            // Metal requires a nonempty binding even for count-zero or disabled inputs.
            // The largest disabled element is a BodyState; none of these bindings are accessed.
            id<MTLBuffer> unused = [device newBufferWithLength:sizeof(FluidBodyState) options:options];
            if (!unused) return fail("Could not allocate Metal liquid empty input binding");
            const auto alloc = [&](Slot slot, size_t bytes) {
                storage[slot] = bytes ? [device newBufferWithLength:bytes options:options] : unused;
                return storage[slot] != nil;
            };
            const auto upload = [&](Slot slot, auto src) {
                if (!alloc(slot, src.size_bytes())) return false;
                if (!src.empty()) std::memcpy([storage[slot] contents], src.data(), src.size_bytes());
                return true;
            };
            const size_t vec_bytes = data.positions.size_bytes(), int_bytes = data.active.size_bytes();
            const size_t sorted_vec_bytes = data.positions.size() * 4 * sizeof(float);
            const size_t scan_blocks = (cells + fluid_metal::scan_tile - 1) / fluid_metal::scan_tile;
            if (!upload(Slot::buf_pos, data.positions) || !upload(Slot::buf_vel, data.velocities) ||
                !alloc(Slot::buf_pred, vec_bytes) || !alloc(Slot::buf_corrected, vec_bytes) ||
                !alloc(Slot::buf_out_vel, needs_post ? vec_bytes : 0) ||
                !alloc(Slot::buf_omega, needs_omega ? sorted_vec_bytes : 0) ||
                !upload(Slot::buf_active, data.active) || !upload(Slot::buf_free_slots, data.free_slots) ||
                !upload(Slot::buf_free_top, std::span(&data.free_top, 1)) ||
                !alloc(Slot::buf_cell_counts, cells * sizeof(unsigned)) || !alloc(Slot::buf_slot_bin, 2 * int_bytes) ||
                !alloc(Slot::buf_cell_starts, (cells + 1) * sizeof(unsigned)) ||
                !alloc(Slot::buf_block_offsets, scan_blocks * sizeof(unsigned)) ||
                !alloc(Slot::buf_sorted_slots, int_bytes) || !alloc(Slot::buf_sorted_pos, sorted_vec_bytes) ||
                !alloc(Slot::buf_sorted_vel, needs_post ? sorted_vec_bytes : 0) ||
                !alloc(Slot::buf_lambda, data.positions.size() * sizeof(float)) ||
                !alloc(Slot::buf_pos_delta, sorted_vec_bytes) || !alloc(Slot::buf_status, sizeof(unsigned int))) {
                return fail("Could not allocate Metal liquid particle or grid state");
            }
            if (!upload(Slot::buf_bvh_nodes, data.bvh) || !upload(Slot::buf_tris, data.tris) ||
                !upload(Slot::buf_bodies, data.bodies) || !upload(Slot::buf_sdf_pool, data.sdf) ||
                !upload(Slot::buf_samples, data.emitters) || !upload(Slot::buf_outflows, data.outflows)) {
                return fail("Could not allocate Metal liquid scene data");
            }
            return true;
        }
    }

    class Frame {
        FluidBackend& b;
        const FluidFrameParams& k;
        const FluidMetalPipelines& pipelines;
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        __unsafe_unretained id<MTLBuffer> bound[slots_count]{};

        void bind(Slot i, id<MTLBuffer> buffer) {
            if (bound[i] == buffer) return;
            [enc setBuffer:buffer offset:0 atIndex:i];
            bound[i] = buffer;
        }

        bool open_encoder() {
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            if (!enc) return fail("Could not create Metal liquid compute encoder");
            const fluid_metal::DispatchParams args{
                k.grid, k.gravity, k.capacity, k.frame_index, k.num_bvh_nodes, k.num_bodies, k.num_outflows, k.num_emitters,
                k.dt, k.inv_dt, k.alpha, k.pair_sep, k.obs_clearance, k.obs_friction, k.xsph_blend, k.vort_eps_dt,
            };
            [enc setBytes:&args length:sizeof(args) atIndex:Slot::buf_params];
            for (size_t i = 1; i < slots_count; ++i) bind(static_cast<Slot>(i), b.storage[i]);
            return true;
        }

        void dispatch(const FluidMetalPipeline& pipeline, NSUInteger count) {
            const NSUInteger threads = pipeline.threads;
            [enc setComputePipelineState:pipeline.state];
            [enc dispatchThreadgroups:MTLSizeMake((count + threads - 1) / threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }

    public:
        Frame(FluidBackend& backend, const FluidFrameParams& params) : b(backend), k(params), pipelines(fluid_metal_pipelines()) {}
        ~Frame() { if (enc) [enc endEncoding]; }

        bool begin() {
            // The previous frame is already complete. Only the grid is cleared repeatedly on the GPU.
            *static_cast<unsigned int*>([b.storage[Slot::buf_status] contents]) = 0u;
            cb = [b.queue commandBuffer];
            if (!cb) return fail("Could not create Metal liquid command buffer");
            cb.label = @"XPBD Liquid v3";
            // Serial dispatch plus directly bound tracked buffers orders all dependent accesses.
            return open_encoder();
        }

        bool clear_grid() {
            dispatch(pipelines.clear_counts, (k.cells + 3) / 4);
            return true;
        }

        bool run(FluidPass pass, const FluidBindings& io) {
            constexpr Slot positions[] = {Slot::buf_pos, Slot::buf_pred, Slot::buf_corrected};
            bind(Slot::buf_pred, b.storage[positions[size_t(io.pred)]]);
            bind(Slot::buf_corrected, b.storage[positions[size_t(io.corrected)]]);
            bind(Slot::buf_vel, b.storage[io.swap_velocities ? Slot::buf_out_vel : Slot::buf_vel]);
            bind(Slot::buf_out_vel, b.storage[io.swap_velocities ? Slot::buf_vel : Slot::buf_out_vel]);
            if (pass == FluidPass::Vorticity || (pass == FluidPass::VelocityPost && k.vort_eps_dt == 0.0f)) {
                // The committed grid was rebuilt after drag; gather the current velocity once.
                dispatch(pipelines.gather_vel, k.capacity);
            }
            const auto& pipeline = pipelines.passes[size_t(pass)];
            const NSUInteger count = pipeline.threads == 1 ? 1 : pass == FluidPass::Inflow ? k.num_emitters : k.capacity;
            dispatch(pipeline, count);
            if (pass == FluidPass::Bin) {
                const NSUInteger count_vectors = (k.cells + 3) / 4;
                if (k.cells > fluid_metal::scan_tile) {
                    dispatch(pipelines.scan_totals, count_vectors);
                    dispatch(pipelines.scan_offsets, fluid_metal::scan_threads);
                }
                dispatch(pipelines.scan_cells, count_vectors);
                dispatch(pipelines.scatter, k.capacity);
            }
            return true;
        }

        bool finish(FluidReadback& read) {
            [enc endEncoding];
            enc = nil;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return fail_str(fluid_metal_error("Metal liquid frame", cb.error));
            read = {static_cast<const FluidVec3*>([b.storage[Slot::buf_pos] contents]),
                    static_cast<const int*>([b.storage[Slot::buf_active] contents]),
                    static_cast<const FluidBodyState*>([b.storage[Slot::buf_bodies] contents]),
                    *static_cast<const unsigned int*>([b.storage[Slot::buf_status] contents])};
            return true;
        }
    };
};

} // namespace
