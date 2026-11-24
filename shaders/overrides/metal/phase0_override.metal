#include <metal_stdlib>
using namespace metal;

// Hot-kernel Apple Metal override for logical kernel 'phase0_hot_kernel'.
// Uses the exact same buffer slot contract as Slang:
//   buffer(0): Phase0Params push constants
//   buffer(3): rigid_accumulator (binding 2 + 1)
// Normal mode (override_mode == 0): adds 1.0f (bit-compatible with Vulkan/CUDA Slang kernel).
// Probe mode  (override_mode == 1): adds 2.0f vs Slang's 0.25f to prove GPU override dispatch.
struct Phase0OverrideParams {
    uint particle_count;
    float dt;
    uint override_mode;
    uint reserved0;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float accum_scale;
};

kernel void phase0_hot_override(
    constant Phase0OverrideParams* phase0_params [[buffer(0)]],
    device float* rigid_accumulator [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        float delta = (phase0_params->override_mode == 1u) ? 2.0f : 1.0f;
        atomic_fetch_add_explicit((device atomic_float*)rigid_accumulator, delta,
                                  memory_order_relaxed);
    }
}
