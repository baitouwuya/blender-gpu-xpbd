#include "slang-cuda-prelude.h"

struct XpbdCudaClothParams {
    unsigned int particle_count;
    unsigned int particle_offset;
    unsigned int field_count;
    unsigned int triangle_count;
    unsigned int triangle_offset;
    unsigned int constraint_offset;
    unsigned int constraint_count;
    unsigned int render_count;
    unsigned int render_offset;
    unsigned int flags;
    unsigned int phase_mask;
    float velocity_damping;
    float dt;
    float inv_dt;
    float time;
    float compliance;
    float constraint_damping;
    float pin_target_inv_frame_dt;
    float thickness;
    float ground_z;
    float pin_target_fraction;
    float tether_max_scale;
    float tether_stiffness;
    float volume_compliance;
    float volume_scale;
    float pressure;
    float air_drag;
    float air_lift;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    unsigned int bvh_node_count;
};

static_assert(sizeof(XpbdCudaClothParams) == 128, "ClothHairParamsHost ABI width mismatch");

__device__ inline float3 xpbd_ch_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ inline float3 xpbd_ch_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ inline float3 xpbd_ch_mul(float3 a, float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

__device__ inline float3 xpbd_ch_neg(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}

__device__ inline float xpbd_ch_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float3 xpbd_ch_cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ inline float3 xpbd_ch_clamp(float3 v, float lo, float hi) {
    return make_float3(
        fminf(hi, fmaxf(lo, v.x)),
        fminf(hi, fmaxf(lo, v.y)),
        fminf(hi, fmaxf(lo, v.z))
    );
}

extern "C" __global__ void cloth_hair_solve_distance_cuda(
    XpbdCudaClothParams params,
    float4* predicted,
    const uint4* indices,
    const float4* rest,
    const float4* props,
    const unsigned int* flags,
    float* lambdas,
    const float4* pin_targets
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.constraint_count) return;
    const unsigned int c = params.constraint_offset + tid;
    const unsigned int f = flags[c];
    if ((f & 1u) == 0u || (f & 4u) != 0u) return;
    const uint4 ids = indices[c];
    const float4 p0 = predicted[ids.x];
    const float4 p1 = predicted[ids.y];
    const float3 delta = xpbd_ch_sub(make_float3(p0.x, p0.y, p0.z), make_float3(p1.x, p1.y, p1.z));
    const float length_delta_sq = xpbd_ch_dot(delta, delta);
    if (length_delta_sq < 1e-16f) return;
    const float inv_length = rsqrtf(length_delta_sq);
    const float length_delta = sqrtf(length_delta_sq);
    const float C = length_delta - fabsf(rest[c].x);
    if ((f & 2u) != 0u && C < 0.0f) return;
    const float w0 = fmaxf(0.0f, p0.w);
    const float w1 = fmaxf(0.0f, p1.w);
    const float alpha = fmaxf(0.0f, props[c].x) * params.inv_dt * params.inv_dt;
    const float denom = w0 + w1 + alpha;
    if (denom <= 1e-12f) return;
    const float lambda = lambdas[c];
    const float damping = fmaxf(0.0f, props[c].y + params.constraint_damping);
    float d_lambda = (-C - alpha * lambda) / (denom + damping * params.inv_dt);
    // Upper-bound XPBD uses a non-positive multiplier and releases it in slack.
    if ((f & 16u) != 0u) d_lambda = fminf(0.0f, lambda + d_lambda) - lambda;
    lambdas[c] = lambda + d_lambda;
    float3 correction = xpbd_ch_mul(delta, inv_length * d_lambda);
    const float max_correction = fmaxf(0.05f, params.thickness * 8.0f);
    correction = xpbd_ch_clamp(correction, -max_correction, max_correction);
    predicted[ids.x] = make_float4(
        p0.x + correction.x * w0,
        p0.y + correction.y * w0,
        p0.z + correction.z * w0,
        p0.w
    );
    predicted[ids.y] = make_float4(
        p1.x - correction.x * w1,
        p1.y - correction.y * w1,
        p1.z - correction.z * w1,
        p1.w
    );
}

extern "C" __global__ void cloth_hair_solve_bend_cuda(
    XpbdCudaClothParams params,
    float4* predicted,
    const uint4* indices,
    const float4* rest,
    const float4* props,
    const unsigned int* flags,
    float* lambdas,
    const float4* start_positions
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.constraint_count) return;
    const unsigned int c = params.constraint_offset + tid;
    const unsigned int f = flags[c];
    if ((f & 1u) == 0u || (f & 4u) != 0u) return;

    const uint4 ids = indices[c];
    const float4 p0 = predicted[ids.x];
    const float4 p1 = predicted[ids.y];
    const float4 p2 = predicted[ids.z];
    const float w0 = fmaxf(0.0f, p0.w);
    const float w1 = fmaxf(0.0f, p1.w);
    const float w2 = fmaxf(0.0f, p2.w);
    if (ids.z == ids.w) {
        if (w0 + w1 + w2 <= 0.0f) return;
        const float3 edge0 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
        const float3 edge1 = make_float3(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z);
        const float l0 = sqrtf(xpbd_ch_dot(edge0, edge0)), l1 = sqrtf(xpbd_ch_dot(edge1, edge1));
        if (fminf(l0, l1) < 1e-7f) return;
        const float3 t0 = xpbd_ch_mul(edge0, 1.0f / l0), t1 = xpbd_ch_mul(edge1, 1.0f / l1);
        const float3 turn = xpbd_ch_sub(t0, t1);
        const float magnitude = sqrtf(xpbd_ch_dot(turn, turn) + 1e-8f);
        const float3 n = xpbd_ch_mul(turn, 1.0f / magnitude);
        const float scale = rest[c].y;
        const float C = scale * (magnitude - rest[c].x);
        const float3 g0 = xpbd_ch_mul(xpbd_ch_sub(n, xpbd_ch_mul(t0, xpbd_ch_dot(t0, n))), -scale / l0);
        const float3 g1 = xpbd_ch_mul(xpbd_ch_sub(n, xpbd_ch_mul(t1, xpbd_ch_dot(t1, n))), -scale / l1);
        const float3 g2 = xpbd_ch_mul(xpbd_ch_add(g0, g1), -1.0f);
        const float denom = w0 * xpbd_ch_dot(g0, g0) + w1 * xpbd_ch_dot(g1, g1) + w2 * xpbd_ch_dot(g2, g2);
        if (denom <= 1e-12f) return;
        const float alpha = fmaxf(0.0f, props[c].x) * params.inv_dt * params.inv_dt;
        if (denom + alpha <= 1e-12f) return;
        const float lambda = lambdas[c];
        const float gamma = 1.4f * sqrtf(alpha / denom);
        const float4 old0 = start_positions[ids.x], old1 = start_positions[ids.y], old2 = start_positions[ids.z];
        const float rate_step = xpbd_ch_dot(g0, make_float3(p0.x - old0.x, p0.y - old0.y, p0.z - old0.z))
                              + xpbd_ch_dot(g1, make_float3(p1.x - old1.x, p1.y - old1.y, p1.z - old1.z))
                              + xpbd_ch_dot(g2, make_float3(p2.x - old2.x, p2.y - old2.y, p2.z - old2.z));
        const float d_lambda = (-C - alpha * lambda - gamma * rate_step) / ((1.0f + gamma) * denom + alpha);
        lambdas[c] = lambda + d_lambda;
        if (w0 > 0.0f) {
            const float3 d = xpbd_ch_mul(g0, w0 * d_lambda);
            predicted[ids.x] = make_float4(p0.x + d.x, p0.y + d.y, p0.z + d.z, p0.w);
        }
        if (w1 > 0.0f) {
            const float3 d = xpbd_ch_mul(g1, w1 * d_lambda);
            predicted[ids.y] = make_float4(p1.x + d.x, p1.y + d.y, p1.z + d.z, p1.w);
        }
        if (w2 > 0.0f) {
            const float3 d = xpbd_ch_mul(g2, w2 * d_lambda);
            predicted[ids.z] = make_float4(p2.x + d.x, p2.y + d.y, p2.z + d.z, p2.w);
        }
        return;
    }
    const float4 p3 = predicted[ids.w];
    const float w3 = fmaxf(0.0f, p3.w);
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    const float3 edge = xpbd_ch_sub(make_float3(p1.x, p1.y, p1.z), make_float3(p0.x, p0.y, p0.z));
    const float edge_len_sq = xpbd_ch_dot(edge, edge);
    if (edge_len_sq < 1e-14f) return;
    const float inv_edge_len = rsqrtf(edge_len_sq);
    const float edge_len = edge_len_sq * inv_edge_len;
    const float3 edge_dir = xpbd_ch_mul(edge, inv_edge_len);
    const float3 d2 = xpbd_ch_sub(make_float3(p2.x, p2.y, p2.z), make_float3(p0.x, p0.y, p0.z));
    const float3 d3 = xpbd_ch_sub(make_float3(p3.x, p3.y, p3.z), make_float3(p0.x, p0.y, p0.z));
    const float3 raw_n0 = xpbd_ch_cross(edge, d2);
    const float3 raw_n1 = xpbd_ch_cross(d3, edge);
    const float area0_sq = xpbd_ch_dot(raw_n0, raw_n0);
    const float area1_sq = xpbd_ch_dot(raw_n1, raw_n1);
    const float hinge_height = fmaxf(1e-6f, fabsf(rest[c].y));
    const float min_area = 0.05f * edge_len * hinge_height;
    if (area0_sq < min_area * min_area || area1_sq < min_area * min_area) return;

    const float inv_area0 = rsqrtf(area0_sq);
    const float inv_area1 = rsqrtf(area1_sq);
    const float3 n0 = xpbd_ch_mul(raw_n0, inv_area0);
    const float3 n1 = xpbd_ch_mul(raw_n1, inv_area1);
    const float sin_angle = xpbd_ch_dot(xpbd_ch_cross(n0, n1), edge_dir);
    const float cos_angle = fminf(1.0f, fmaxf(-1.0f, xpbd_ch_dot(n0, n1)));
    const float angle = atan2f(sin_angle, cos_angle);
    float delta_angle = angle - rest[c].x;
    if (delta_angle > 3.14159265f) delta_angle -= 6.28318530f;
    if (delta_angle < -3.14159265f) delta_angle += 6.28318530f;
    const float taper = fminf(1.0f, fmaxf(0.0f, (3.10f - fabsf(delta_angle)) * 2.0f));
    if (taper <= 1e-5f) return;

    const float C = hinge_height * delta_angle * taper;
    const float inv_edge_sq = inv_edge_len * inv_edge_len;
    const float s2 = fminf(2.0f, fmaxf(-1.0f, xpbd_ch_dot(d2, edge) * inv_edge_sq));
    const float s3 = fminf(2.0f, fmaxf(-1.0f, xpbd_ch_dot(d3, edge) * inv_edge_sq));
    const float k2 = fminf(3.0f, (hinge_height * edge_len) * inv_area0);
    const float k3 = fminf(3.0f, (hinge_height * edge_len) * inv_area1);
    const float3 g2 = xpbd_ch_mul(n0, -k2);
    const float3 g3 = xpbd_ch_mul(n1, -k3);
    const float3 g1 = xpbd_ch_neg(xpbd_ch_add(xpbd_ch_mul(g2, s2), xpbd_ch_mul(g3, s3)));
    const float3 g0 = xpbd_ch_neg(xpbd_ch_add(xpbd_ch_add(g1, g2), g3));
    const float denom = w0 * xpbd_ch_dot(g0, g0) + w1 * xpbd_ch_dot(g1, g1) +
        w2 * xpbd_ch_dot(g2, g2) + w3 * xpbd_ch_dot(g3, g3);
    const float alpha = fmaxf(0.0f, props[c].x) * params.inv_dt * params.inv_dt;
    if (denom + alpha <= 1e-12f) return;
    const float lambda = lambdas[c];
    const float d_lambda = (-C - alpha * lambda) / (denom + alpha);
    lambdas[c] = lambda + d_lambda;
    if (w0 > 0.0f) {
        const float3 q = xpbd_ch_mul(g0, w0 * d_lambda);
        predicted[ids.x] = make_float4(p0.x + q.x, p0.y + q.y, p0.z + q.z, p0.w);
    }
    if (w1 > 0.0f) {
        const float3 q = xpbd_ch_mul(g1, w1 * d_lambda);
        predicted[ids.y] = make_float4(p1.x + q.x, p1.y + q.y, p1.z + q.z, p1.w);
    }
    if (w2 > 0.0f) {
        const float3 q = xpbd_ch_mul(g2, w2 * d_lambda);
        predicted[ids.z] = make_float4(p2.x + q.x, p2.y + q.y, p2.z + q.z, p2.w);
    }
    if (w3 > 0.0f) {
        const float3 q = xpbd_ch_mul(g3, w3 * d_lambda);
        predicted[ids.w] = make_float4(p3.x + q.x, p3.y + q.y, p3.z + q.z, p3.w);
    }
}

extern "C" __global__ void cloth_hair_solve_pins_lra_cuda(
    XpbdCudaClothParams params,
    float4* predicted,
    const uint4* indices,
    const float4* rest,
    const float4* props,
    const unsigned int* flags,
    float* lambdas,
    const float4* pin_targets
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.particle_count) return;
    const unsigned int i = params.particle_offset + tid;
    const float4 target = pin_targets[i];
    const float weight = fminf(1.0f, fmaxf(0.0f, target.w));
    if (params.phase_mask == 2u && (params.flags & 16u) != 0u && weight < 0.999f) return;
    if (weight <= 0.0f) return;
    float4 p = predicted[i];
    if ((params.flags & 32u) != 0u || weight >= 0.999f) {
        p.x = target.x;
        p.y = target.y;
        p.z = target.z;
    } else {
        const float blend = weight / (1.0f + fmaxf(0.0f, params.compliance) * params.inv_dt * params.inv_dt);
        p.x += (target.x - p.x) * blend;
        p.y += (target.y - p.y) * blend;
        p.z += (target.z - p.z) * blend;
    }
    predicted[i] = p;
}
