// SPDX-License-Identifier: GPL-2.0-or-later
// Reserved macOS Apple Silicon Native Metal Compute Backend Slot (GPUXPBD_BACKEND_METAL)
//
// Architectural Notes for macOS Bring-Up:
//   1. Immediate macOS path: VulkanSolverBackend (vulkan_backend.h) already supports MoltenVK
//      out-of-the-box (VK_KHR_portability_enumeration + VK_KHR_portability_subset + <=27 SSBOs
//      fitting Apple Metal's 31-slot [[buffer(0..30)]] argument table + local_size_x <= 256).
//   2. Direct Metal.framework path (zero MoltenVK dependency):
//      - Translate embedded_spirv.h -> embedded_msl.h via `spirv-cross --msl --msl-version 20300`.
//      - Allocate buffers with `MTLResourceStorageModeShared` on Apple Silicon UMA (zero staging copies!).
//      - Encode all substep dispatches into one `id<MTLCommandBuffer>` + `id<MTLComputeCommandEncoder>`
//        with `memoryBarrierWithScope:MTLBarrierScopeBuffers` between color passes.

#pragma once

#include "solver_interface.h"

inline bool query_metal_device_stub(
    char* out_name,
    int name_cap,
    int* out_major,
    int* out_minor,
    int* out_cores,
    unsigned long long* out_vram_bytes,
    int* out_driver_version
) {
    (void)out_name; (void)name_cap; (void)out_major; (void)out_minor;
    (void)out_cores; (void)out_vram_bytes; (void)out_driver_version;
#if defined(__APPLE__)
    g_last_error = "Native Metal backend slot reserved; use GPUXPBD_BACKEND_VULKAN (MoltenVK) or compile Objective-C++ Metal adapter.";
#else
    g_last_error = "Metal backend is only supported on macOS (Apple Silicon / Metal 2.3+).";
#endif
    return false;
}

inline IGpuSolverBackend* create_metal_backend_stub() {
#if defined(__APPLE__)
    g_last_error = "Native Metal backend slot reserved; select AUTO or VULKAN (MoltenVK) on macOS.";
#else
    g_last_error = "Metal backend is only available on macOS.";
#endif
    return nullptr;
}
