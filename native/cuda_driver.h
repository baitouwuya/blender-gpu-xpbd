// SPDX-License-Identifier: GPL-2.0-or-later
// Cross-Platform Dynamic CUDA Driver API Loader & RAII Memory Wrappers

#pragma once

#include "platform_dl.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUgraph = void*;
using CUgraphExec = void*;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
constexpr int CU_STREAM_CAPTURE_MODE_RELAXED = 2;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;

struct CudaDriverApi {
    DynLib dll;
    bool initialized = false;

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDriverGetVersion)(int*) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease_v2)(CUdevice) = nullptr;
    CUresult (*cuCtxPushCurrent_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent_v2)(CUcontext*) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemAllocHost_v2)(void**, size_t) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;

    bool load(std::string& err) {
        if (initialized) return true;
#if defined(_WIN32)
        if (!dll.open_any({"nvcuda.dll"})) {
#elif defined(__APPLE__)
        if (!dll.open_any({"libcuda.dylib"})) {
#else
        if (!dll.open_any({"libcuda.so.1", "libcuda.so"})) {
#endif
            err = "Failed to load CUDA Driver library (NVIDIA GPU driver not found)";
            return false;
        }
        auto sym = [&](auto& fn, const char* name, const char* fallback = nullptr) -> bool {
            void* p = dll.sym(name);
            if (!p && fallback) p = dll.sym(fallback);
            if (!p) {
                err = std::string("Missing CUDA Driver symbol: ") + name;
                return false;
            }
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return true;
        };
        auto opt_sym = [&](auto& fn, const char* name, const char* fallback = nullptr) {
            void* p = dll.sym(name);
            if (!p && fallback) p = dll.sym(fallback);
            if (p) fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
        };

        if (!sym(cuInit, "cuInit")) return false;
        if (!sym(cuDriverGetVersion, "cuDriverGetVersion")) return false;
        if (!sym(cuDeviceGetCount, "cuDeviceGetCount")) return false;
        if (!sym(cuDeviceGet, "cuDeviceGet")) return false;
        if (!sym(cuDeviceGetName, "cuDeviceGetName")) return false;
        if (!sym(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2", "cuDeviceTotalMem")) return false;
        if (!sym(cuDeviceGetAttribute, "cuDeviceGetAttribute")) return false;
        if (!sym(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")) return false;
        if (!sym(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease")) return false;
        if (!sym(cuCtxPushCurrent_v2, "cuCtxPushCurrent_v2", "cuCtxPushCurrent")) return false;
        if (!sym(cuCtxPopCurrent_v2, "cuCtxPopCurrent_v2", "cuCtxPopCurrent")) return false;
        if (!sym(cuModuleLoadData, "cuModuleLoadData")) return false;
        if (!sym(cuModuleUnload, "cuModuleUnload")) return false;
        if (!sym(cuModuleGetFunction, "cuModuleGetFunction")) return false;
        if (!sym(cuMemAlloc_v2, "cuMemAlloc_v2", "cuMemAlloc")) return false;
        if (!sym(cuMemFree_v2, "cuMemFree_v2", "cuMemFree")) return false;
        if (!sym(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync")) return false;
        if (!sym(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync")) return false;
        if (!sym(cuMemsetD32Async, "cuMemsetD32Async")) return false;
        if (!sym(cuStreamCreate, "cuStreamCreate")) return false;
        if (!sym(cuStreamDestroy_v2, "cuStreamDestroy_v2", "cuStreamDestroy")) return false;
        if (!sym(cuStreamSynchronize, "cuStreamSynchronize")) return false;
        if (!sym(cuLaunchKernel, "cuLaunchKernel")) return false;

        opt_sym(cuMemAllocHost_v2, "cuMemAllocHost_v2", "cuMemAllocHost");
        opt_sym(cuMemFreeHost, "cuMemFreeHost");
        opt_sym(cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2");
        opt_sym(cuStreamEndCapture, "cuStreamEndCapture");
        opt_sym(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        opt_sym(cuGraphLaunch, "cuGraphLaunch");
        opt_sym(cuGraphExecDestroy, "cuGraphExecDestroy");
        opt_sym(cuGraphDestroy, "cuGraphDestroy");

        CUresult rc = cuInit(0);
        if (rc != CUDA_SUCCESS) {
            err = "cuInit(0) failed with code " + std::to_string(rc);
            return false;
        }
        initialized = true;
        return true;
    }

    // Selects the highest-capability / highest-SM CUDA device (supports multi-GPU workstations)
    bool select_best_device(CUdevice& out_dev, std::string& err) const {
        int count = 0;
        if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
            err = "No CUDA-capable NVIDIA GPU detected";
            return false;
        }
        CUdevice best_dev = 0;
        long long best_score = -1;
        for (int idx = 0; idx < count; ++idx) {
            CUdevice cand = 0;
            if (cuDeviceGet(&cand, idx) != CUDA_SUCCESS) continue;
            int maj = 0, min = 0, sms = 0;
            cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cand);
            cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cand);
            cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cand);
            long long score = static_cast<long long>(maj * 10 + min) * 1000LL + static_cast<long long>(sms);
            if (score > best_score) {
                best_score = score;
                best_dev = cand;
            }
        }
        out_dev = best_dev;
        return true;
    }
};

inline CudaDriverApi g_cuda;

struct ContextGuard {
    CUcontext ctx = nullptr;
    bool active = false;
    explicit ContextGuard(CUcontext c) : ctx(c) {
        if (ctx && g_cuda.cuCtxPushCurrent_v2(ctx) == CUDA_SUCCESS) {
            active = true;
        }
    }
    ~ContextGuard() {
        if (active) {
            CUcontext popped = nullptr;
            g_cuda.cuCtxPopCurrent_v2(&popped);
        }
    }
};

struct DevBuffer {
    CUdeviceptr ptr = 0;
    size_t bytes = 0;

    bool alloc(size_t sz) {
        if (sz == 0) {
            free();
            return true;
        }
        if (ptr && bytes == sz) return true;
        free();
        if (g_cuda.cuMemAlloc_v2(&ptr, sz) != CUDA_SUCCESS) {
            ptr = 0;
            bytes = 0;
            return false;
        }
        bytes = sz;
        return true;
    }

    void free() {
        if (ptr) {
            g_cuda.cuMemFree_v2(ptr);
            ptr = 0;
            bytes = 0;
        }
    }

    bool upload(const void* host_src, size_t sz, CUstream stream) {
        if (sz == 0) return true;
        if (!alloc(sz)) return false;
        return g_cuda.cuMemcpyHtoDAsync_v2(ptr, host_src, sz, stream) == CUDA_SUCCESS;
    }

    void zero_d32(CUstream stream) {
        if (ptr && bytes >= 4) {
            g_cuda.cuMemsetD32Async(ptr, 0, bytes / 4, stream);
        }
    }
};

struct PinnedBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    bool alloc(size_t sz) {
        if (sz == 0 || !g_cuda.cuMemAllocHost_v2) {
            free();
            return false;
        }
        if (ptr && bytes == sz) return true;
        free();
        if (g_cuda.cuMemAllocHost_v2(&ptr, sz) != CUDA_SUCCESS) {
            ptr = nullptr;
            bytes = 0;
            return false;
        }
        bytes = sz;
        return true;
    }

    void free() {
        if (ptr && g_cuda.cuMemFreeHost) {
            g_cuda.cuMemFreeHost(ptr);
        }
        ptr = nullptr;
        bytes = 0;
    }
};
