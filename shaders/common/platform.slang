// Unified XPBD Multi-Physics Engine (v1.0) — Cross-Backend Slang Platform Header
//
// Binding & Layout Contract (verified empirically via slangc reflection):
//   - All storage buffers live in Vulkan DescriptorSet 0, bindings 0..N-1 (strictly N <= 20).
//   - Push constants occupy [[vk::push_constant]] (<= 128 B).
//   - On Metal, Slang maps push constants to [[buffer(0)]] and storage buffer binding i
//     to [[buffer(i + 1)]].
//   - On CUDA, Slang places global bindings into __constant__ SLANG_globalParams
//     (reflected offsets emitted into world_shaders_cuda.h).
//   - NEVER place bare float3 in push-constant / uniform structs (Metal align=16 size=16,
//     SPIR-V std430 align=16 size=12, CUDA align=4 size=12). Always use explicit scalars
//     or float4 at 16-byte boundaries.

#ifndef XPBD_TARGET_METAL
#define XPBD_TARGET_METAL 0
#endif
#ifndef XPBD_TARGET_VULKAN
#define XPBD_TARGET_VULKAN 0
#endif
#ifndef XPBD_TARGET_CUDA
#define XPBD_TARGET_CUDA 0
#endif

static const int XPBD_FP_SCALE_INT = 1048576;
static const float XPBD_FP_SCALE = 1048576.0;
static const float XPBD_INV_FP_SCALE = 1.0 / 1048576.0;

// 32-byte Phase 0 push-constant payload (identical layout on C++, Metal,
// SPIR-V, CUDA). Phase 1A modules declare their own explicit-scalar payloads;
// keeping this declaration opt-in prevents a source unit from exposing two
// push-constant blocks to slangc reflection.
struct Phase0Params {
    uint particle_count;
    float dt;
    uint override_mode;
    uint reserved0;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float accum_scale;
};

#ifndef XPBD_DECLARE_PHASE0_PARAMS
#define XPBD_DECLARE_PHASE0_PARAMS 0
#endif

#if XPBD_DECLARE_PHASE0_PARAMS
[[vk::push_constant]] ConstantBuffer<Phase0Params> phase0_params;
#endif

#if XPBD_TARGET_VULKAN
// Signed 32-bit fixed-point (Q11.20, scale = 2^20 = 1048576) avoids Vulkan float32 atomic extensions
// and correctly handles signed (negative) forces, torques, and position deltas.
typedef int XpbdAtomicScalar;
#else
typedef float XpbdAtomicScalar;
#endif

float wave_sum_float(float value) {
    return WaveActiveSum(value);
}

bool wave_is_leader() {
    return WaveIsFirstLane();
}

void xpbd_atomic_add_float(RWStructuredBuffer<XpbdAtomicScalar> target, uint index, float value) {
#if XPBD_TARGET_VULKAN
    int fixed_value = (int)round(value * XPBD_FP_SCALE);
    InterlockedAdd(target[index], fixed_value);
#else
    InterlockedAdd(target[index], value);
#endif
}

float xpbd_atomic_decode_float(RWStructuredBuffer<XpbdAtomicScalar> target, uint index) {
#if XPBD_TARGET_VULKAN
    return (float)target[index] * XPBD_INV_FP_SCALE;
#else
    return target[index];
#endif
}

void atomic_add_float(RWStructuredBuffer<XpbdAtomicScalar> target, uint index, float value) {
    xpbd_atomic_add_float(target, index, value);
}

float decode_atomic_float(RWStructuredBuffer<XpbdAtomicScalar> target, uint index) {
    return xpbd_atomic_decode_float(target, index);
}
