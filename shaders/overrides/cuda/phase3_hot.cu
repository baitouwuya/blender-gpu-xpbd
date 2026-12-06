#include "slang-cuda-prelude.h"
#define XPBD_OFFSETOF(type, member) __builtin_offsetof(type, member)

__device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ inline float3 operator-(float s, float3 a) { return make_float3(s - a.x, s - a.y, s - a.z); }
__device__ inline float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ inline float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ inline float3 operator*(float s, float3 a) { return a * s; }
__device__ inline float3 operator/(float3 a, float s) { return make_float3(a.x / s, a.y / s, a.z / s); }
__device__ inline float3& operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__device__ inline float3& operator-=(float3& a, float3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
__device__ inline int3 operator+(int3 a, int3 b) { return make_int3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ inline float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__device__ inline float4 operator-(float4 a) { return make_float4(-a.x, -a.y, -a.z, -a.w); }
__device__ inline float4 operator*(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
__device__ inline float4 operator*(float s, float4 a) { return a * s; }
__device__ inline float4 operator/(float4 a, float s) { return make_float4(a.x / s, a.y / s, a.z / s, a.w / s); }

struct XpbdCudaSoftBodyParams {
    unsigned int particle_count;
    unsigned int particle_offset;
    unsigned int tet_count;
    unsigned int tet_offset;
    unsigned int surface_count;
    unsigned int surface_offset;
    unsigned int tet_color_begin;
    unsigned int tet_color_count;
    unsigned int flags;
    unsigned int phase_mask;
    unsigned int bvh_node_count;
    unsigned int reserved0;
    float dt;
    float inv_dt;
    float time;
    float hydrostatic_compliance;
    float deviatoric_compliance;
    float damping;
    float volume_scale;
    float thickness;
    float friction;
    float ground_z;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float young_modulus;
    float poisson_ratio;
    float reserved1;
    float reserved2;
    float reserved3;
    float reserved4;
    float reserved5;
};

struct XpbdCudaRigidJointParams {
    unsigned int joint_count;
    unsigned int joint_offset;
    unsigned int body_count;
    unsigned int joint_color_begin;
    unsigned int joint_color_count;
    unsigned int flags;
    unsigned int reserved0;
    unsigned int reserved1;
    float dt;
    float inv_dt;
    float time;
    float break_force;
    float break_torque;
    float max_position_correction;
    float max_angular_correction;
    float reserved2;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float reserved3;
    float reserved4;
    float reserved5;
    float reserved6;
    float reserved7;
    float reserved8;
    float reserved9;
    float reserved10;
    float reserved11;
    float reserved12;
    float reserved13;
    float reserved14;
    float reserved15;
};

struct XpbdCudaClothHairParams {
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

struct XpbdCudaCosseratParams {
    unsigned int particle_count;
    unsigned int particle_offset;
    unsigned int segment_count;
    unsigned int segment_offset;
    unsigned int segment_color_begin;
    unsigned int segment_color_count;
    unsigned int flags;
    unsigned int phase_mask;
    float dt;
    float inv_dt;
    float time;
    float stretch_shear_compliance;
    float bend_compliance;
    float twist_compliance;
    float angular_damping;
    float frame_inertia_scale;
    float rest_twist_rate;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float reserved0;
    float reserved1;
    float reserved2;
    float reserved3;
    float reserved4;
    float reserved5;
    float reserved6;
    float reserved7;
    float reserved8;
    float reserved9;
    float reserved10;
    float reserved11;
};

static_assert(sizeof(XpbdCudaSoftBodyParams) == 128, "soft body push ABI width mismatch");
static_assert(sizeof(XpbdCudaRigidJointParams) == 128, "rigid joint push ABI width mismatch");
static_assert(sizeof(XpbdCudaClothHairParams) == 128, "cloth hair push ABI width mismatch");
static_assert(sizeof(XpbdCudaCosseratParams) == 128, "cosserat push ABI width mismatch");
/* Field offsets are verified by the host ABI audit in the NVRTC check. */

__device__ inline float3 xpbd_p3c_make3(float4 v) {
    return make_float3(v.x, v.y, v.z);
}

__device__ inline float4 xpbd_p3c_make4(float3 v, float w) {
    return make_float4(v.x, v.y, v.z, w);
}

__device__ inline float3 xpbd_p3c_cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

__device__ inline float xpbd_p3c_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float3 xpbd_p3c_normalize(float3 v) {
    return v * rsqrtf(xpbd_p3c_dot(v, v));
}

__device__ inline float4 xpbd_p3c_quat_mul(float4 a, float4 b) {
    return make_float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

__device__ inline float4 xpbd_p3c_quat_normalize(float4 q) {
    const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return n2 > 1e-20f ? q * rsqrtf(n2) : make_float4(0.0f, 0.0f, 0.0f, 1.0f);
}

__device__ inline float4 xpbd_p3c_quat_conjugate(float4 q) {
    return make_float4(-q.x, -q.y, -q.z, q.w);
}

__device__ inline float3 xpbd_p3c_quat_rotate(float4 q, float3 v) {
    const float3 qv = make_float3(q.x, q.y, q.z);
    const float3 t = 2.0f * xpbd_p3c_cross(qv, v);
    return v + q.w * t + xpbd_p3c_cross(qv, t);
}

__device__ inline float4 xpbd_p3c_quat_integrate(float4 q, float3 omega, float dt) {
    return xpbd_p3c_quat_normalize(q + 0.5f * dt * xpbd_p3c_quat_mul(make_float4(omega.x, omega.y, omega.z, 0.0f), q));
}

__device__ inline float4 xpbd_p3c_quat_shortest(float4 q) {
    return q.w < 0.0f ? -q : q;
}

__device__ inline float3 xpbd_p3c_quat_log(float4 q) {
    q = xpbd_p3c_quat_shortest(xpbd_p3c_quat_normalize(q));
    const float s = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z);
    if (s <= 1e-8f) return 2.0f * make_float3(q.x, q.y, q.z);
    return make_float3(q.x, q.y, q.z) * (2.0f * atan2f(s, fminf(1.0f, fmaxf(-1.0f, q.w))) / s);
}

__device__ inline float4 xpbd_p3c_quat_exp(float3 v) {
    const float angle = sqrtf(xpbd_p3c_dot(v, v));
    if (angle <= 1e-8f) return xpbd_p3c_quat_normalize(make_float4(0.5f * v.x, 0.5f * v.y, 0.5f * v.z, 1.0f));
    const float s = sinf(0.5f * angle) / angle;
    return make_float4(v.x * s, v.y * s, v.z * s, cosf(0.5f * angle));
}

__device__ inline float xpbd_p3c_f4(float4 v, unsigned int index) {
    return index == 0u ? v.x : index == 1u ? v.y : index == 2u ? v.z : v.w;
}

__device__ inline unsigned int xpbd_p3c_u4(uint4 v, unsigned int index) {
    return index == 0u ? v.x : index == 1u ? v.y : index == 2u ? v.z : v.w;
}

__device__ inline float3 xpbd_p3c_mat3_mul(float3 c0, float3 c1, float3 c2, float3 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z;
}

__device__ inline float xpbd_p3c_mat3_det(float3 c0, float3 c1, float3 c2) {
    return xpbd_p3c_dot(c0, xpbd_p3c_cross(c1, c2));
}

__device__ inline float xpbd_p3c_wrapped(float a) {
    const float pi = 3.14159265358979323846f;
    return a - (2.0f * pi) * floorf((a + pi) / (2.0f * pi));
}

struct XpbdP3cForceField {
    float4 position;
    float4 direction;
    float4 params;
    uint4 mask;
};

__device__ inline float xpbd_p3c_hash_noise(int3 cell, unsigned int seed) {
    unsigned int h = static_cast<unsigned int>(cell.x) * 374761393u +
                     static_cast<unsigned int>(cell.y) * 668265263u +
                     static_cast<unsigned int>(cell.z) * 2147483647u + seed;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return static_cast<float>(h & 0x00ffffffu) * (2.0f / 16777215.0f) - 1.0f;
}

__device__ inline float xpbd_p3c_value_noise(float3 p, unsigned int seed) {
    const float fx = floorf(p.x);
    const float fy = floorf(p.y);
    const float fz = floorf(p.z);
    const int3 cell = make_int3(static_cast<int>(fx), static_cast<int>(fy), static_cast<int>(fz));
    const float3 f = make_float3(p.x - fx, p.y - fy, p.z - fz);
    const float3 u = f * f * (3.0f - 2.0f * f);
    const float c000 = xpbd_p3c_hash_noise(cell + make_int3(0, 0, 0), seed);
    const float c100 = xpbd_p3c_hash_noise(cell + make_int3(1, 0, 0), seed);
    const float c010 = xpbd_p3c_hash_noise(cell + make_int3(0, 1, 0), seed);
    const float c110 = xpbd_p3c_hash_noise(cell + make_int3(1, 1, 0), seed);
    const float c001 = xpbd_p3c_hash_noise(cell + make_int3(0, 0, 1), seed);
    const float c101 = xpbd_p3c_hash_noise(cell + make_int3(1, 0, 1), seed);
    const float c011 = xpbd_p3c_hash_noise(cell + make_int3(0, 1, 1), seed);
    const float c111 = xpbd_p3c_hash_noise(cell + make_int3(1, 1, 1), seed);
    const float x00 = c000 + (c100 - c000) * u.x;
    const float x10 = c010 + (c110 - c010) * u.x;
    const float x01 = c001 + (c101 - c001) * u.x;
    const float x11 = c011 + (c111 - c011) * u.x;
    const float y0 = x00 + (x10 - x00) * u.y;
    const float y1 = x01 + (x11 - x01) * u.y;
    return y0 + (y1 - y0) * u.z;
}

__device__ inline float3 xpbd_p3c_turbulence(float3 q) {
    const float3 q2 = q * 2.03f;
    return make_float3(
        xpbd_p3c_value_noise(q, 0u) + 0.5f * xpbd_p3c_value_noise(q2, 17u),
        xpbd_p3c_value_noise(q, 1013904223u) + 0.5f * xpbd_p3c_value_noise(q2, 1013904241u),
        xpbd_p3c_value_noise(q, 2246822519u) + 0.5f * xpbd_p3c_value_noise(q2, 2246822533u));
}

__device__ inline float3 xpbd_p3c_eval_force(const XpbdP3cForceField& field, float3 position,
                                              float3 velocity, unsigned int phase_mask, float time) {
    if (field.mask.y != 0u && (field.mask.y & phase_mask) == 0u) return make_float3(0.0f, 0.0f, 0.0f);
    const float3 direction = xpbd_p3c_normalize(xpbd_p3c_make3(field.direction) + make_float3(1e-20f, 0.0f, 0.0f));
    const float3 delta = position - xpbd_p3c_make3(field.position);
    const float radius = field.params.y;
    const float atten = radius <= 1e-6f ? 1.0f : fminf(1.0f, fmaxf(0.0f, 1.0f - sqrtf(xpbd_p3c_dot(delta, delta)) / radius));
    const float strength = field.params.x * atten;
    if (field.mask.x == 1u) {
        const float3 rel = xpbd_p3c_make3(field.direction) - velocity;
        return rel * (strength * sqrtf(xpbd_p3c_dot(rel, rel)));
    }
    if (field.mask.x == 2u) {
        return xpbd_p3c_normalize(delta + make_float3(1e-20f, 0.0f, 0.0f)) * strength;
    }
    if (field.mask.x == 3u) {
        const float3 radial = delta - direction * xpbd_p3c_dot(delta, direction);
        return xpbd_p3c_normalize(xpbd_p3c_cross(direction, radial) + make_float3(1e-20f, 0.0f, 0.0f)) * strength;
    }
    if (field.mask.x == 4u) {
        const float phase = field.params.w + time * field.params.z;
        return xpbd_p3c_turbulence(position * fmaxf(1e-4f, field.params.z) + make_float3(phase, phase, phase)) * strength;
    }
    if (field.mask.x == 5u) {
        const float omega = fmaxf(1e-4f, field.params.z);
        return -delta * (strength * sinf(omega * time + field.params.w));
    }
    return make_float3(0.0f, 0.0f, 0.0f);
}

struct XpbdP3cBvhHit {
    unsigned int triangle;
    unsigned int collider;
    float distance;
    float3 point;
    float3 normal;
    float3 surface_velocity;
    unsigned int open_mask;
    float margin;
    float friction;
    unsigned int collider_flags;
};

__device__ inline float xpbd_p3c_point_aabb_distance_sq(float3 p, float3 mn, float3 mx) {
    const float3 q = make_float3(fmaxf(mn.x - p.x, 0.0f) + fminf(mx.x - p.x, 0.0f),
                                 fmaxf(mn.y - p.y, 0.0f) + fminf(mx.y - p.y, 0.0f),
                                 fmaxf(mn.z - p.z, 0.0f) + fminf(mx.z - p.z, 0.0f));
    return xpbd_p3c_dot(q, q);
}

__device__ inline float3 xpbd_p3c_closest_point_triangle(float3 p, float3 a, float3 b, float3 c, float3& bary) {
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = p - a;
    const float d1 = xpbd_p3c_dot(ab, ap);
    const float d2 = xpbd_p3c_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { bary = make_float3(1.0f, 0.0f, 0.0f); return a; }
    const float3 bp = p - b;
    const float d3 = xpbd_p3c_dot(ab, bp);
    const float d4 = xpbd_p3c_dot(ac, bp);
    const float vc = d1 * d4 - d3 * d2;
    if (d3 >= 0.0f && d4 <= d3) { bary = make_float3(0.0f, 1.0f, 0.0f); return b; }
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / fmaxf(1e-20f, d1 - d3);
        bary = make_float3(1.0f - v, v, 0.0f);
        return a + v * ab;
    }
    const float3 cp = p - c;
    const float d5 = xpbd_p3c_dot(ab, cp);
    const float d6 = xpbd_p3c_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { bary = make_float3(0.0f, 0.0f, 1.0f); return c; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / fmaxf(1e-20f, d2 - d6);
        bary = make_float3(1.0f - w, 0.0f, w);
        return a + w * ac;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / fmaxf(1e-20f, (d4 - d3) + (d5 - d6));
        bary = make_float3(0.0f, 1.0f - w, w);
        return b + w * (c - b);
    }
    const float denom = 1.0f / fmaxf(1e-20f, va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    bary = make_float3(1.0f - v - w, v, w);
    return a + ab * v + ac * w;
}

__device__ inline bool xpbd_p3c_bvh_closest(
    float3 query, float max_distance, const float4* bounds, const uint4* topology,
    const uint4* triangles, const float4* vertices, const float4* previous_vertices,
    const float4* surface_velocity, const float4* collider_props,
    const unsigned int* triangle_open_masks, const float4* pseudo_normals,
    const unsigned int* component_host_masks, unsigned int node_count, XpbdP3cBvhHit& hit) {
    hit.triangle = 0xffffffffu;
    hit.collider = 0u;
    hit.distance = max_distance;
    hit.point = query;
    hit.normal = make_float3(0.0f, 0.0f, 1.0f);
    hit.surface_velocity = make_float3(0.0f, 0.0f, 0.0f);
    hit.open_mask = 0u;
    hit.margin = 0.0f;
    hit.friction = 0.0f;
    hit.collider_flags = 0u;
    if (node_count == 0u) return false;
    unsigned int stack[64];
    unsigned int stack_size = 0u;
    stack[stack_size++] = 0u;
    bool found = false;
    float best_sq = max_distance * max_distance;
    while (stack_size > 0u) {
        const unsigned int node = stack[--stack_size];
        const float3 mn = xpbd_p3c_make3(bounds[node * 2u]);
        const float3 mx = xpbd_p3c_make3(bounds[node * 2u + 1u]);
        if (xpbd_p3c_point_aabb_distance_sq(query, mn, mx) > best_sq) continue;
        const uint4 top = topology[node];
        if (top.z != 0xffffffffu) {
            const uint4 tri = triangles[top.z];
            const float3 a = xpbd_p3c_make3(vertices[tri.x]);
            const float3 b = xpbd_p3c_make3(vertices[tri.y]);
            const float3 c = xpbd_p3c_make3(vertices[tri.z]);
            float3 bary;
            const float3 q = xpbd_p3c_closest_point_triangle(query, a, b, c, bary);
            const float3 d = query - q;
            const float d2 = xpbd_p3c_dot(d, d);
            if (d2 < best_sq) {
                const float3 face_n = xpbd_p3c_normalize(xpbd_p3c_cross(b - a, c - a) + make_float3(1e-20f, 0.0f, 0.0f));
                const float3 smooth_n = xpbd_p3c_normalize(
                    bary.x * xpbd_p3c_make3(pseudo_normals[tri.x]) +
                    bary.y * xpbd_p3c_make3(pseudo_normals[tri.y]) +
                    bary.z * xpbd_p3c_make3(pseudo_normals[tri.z]) + make_float3(1e-20f, 0.0f, 0.0f));
                const float signed_side = xpbd_p3c_dot(query - q, smooth_n);
                const float3 n = fabsf(signed_side) > 1e-7f ?
                    (signed_side >= 0.0f ? smooth_n : -smooth_n) : face_n;
                const float3 pa = xpbd_p3c_make3(previous_vertices[tri.x]);
                const float3 pb = xpbd_p3c_make3(previous_vertices[tri.y]);
                const float3 pc = xpbd_p3c_make3(previous_vertices[tri.z]);
                const float3 previous_q = pa * bary.x + pb * bary.y + pc * bary.z;
                const float3 observed_velocity =
                    bary.x * xpbd_p3c_make3(surface_velocity[tri.x]) +
                    bary.y * xpbd_p3c_make3(surface_velocity[tri.y]) +
                    bary.z * xpbd_p3c_make3(surface_velocity[tri.z]);
                hit.triangle = top.z;
                hit.collider = tri.w;
                hit.distance = sqrtf(fmaxf(0.0f, d2));
                hit.point = q;
                hit.normal = n;
                hit.surface_velocity = observed_velocity;
                if (sqrtf(xpbd_p3c_dot(observed_velocity, observed_velocity)) < 1e-12f)
                    hit.surface_velocity = q - previous_q;
                hit.open_mask = triangle_open_masks[top.z] | (component_host_masks[top.z] << 16u);
                const float4 props = collider_props[tri.w];
                hit.margin = fmaxf(0.0f, props.x);
                hit.friction = fmaxf(0.0f, props.y);
                hit.collider_flags = __float_as_uint(props.z);
                best_sq = d2;
                found = true;
            }
        } else {
            if (top.x != 0xffffffffu && stack_size < 64u) stack[stack_size++] = top.x;
            if (top.y != 0xffffffffu && stack_size < 64u) stack[stack_size++] = top.y;
        }
    }
    return found;
}

__device__ inline float3 xpbd_p3c_contact(float3 x, float3 relative, float3 n, float penetration, float friction) {
    if (penetration <= 0.0f) return x;
    const float3 tangent = relative - n * xpbd_p3c_dot(relative, n);
    const float tangent_length = sqrtf(xpbd_p3c_dot(tangent, tangent));
    return x + n * penetration - tangent * fminf(1.0f, friction * penetration / fmaxf(tangent_length, 1e-20f));
}

extern "C" __global__ void soft_body_predict_cuda(
    XpbdCudaSoftBodyParams params,
    const float4* pos, float4* prev, float4* pred, float4* vel, float* external_force,
    const uint4* meta, const float4* pin, const float4* field_data, const uint4* field_meta) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.particle_count) return;
    const unsigned int i = params.particle_offset + tid;
    const uint4 particle_meta = meta[i];
    if ((particle_meta.z & params.phase_mask) == 0u || (particle_meta.w & 256u) == 0u) return;
    const float4 p = pos[i];
    float4 v = vel[i];
    prev[i] = p;
    const float4 target = pin[i];
    const float weight = (params.flags & 4u) != 0u ? target.w : 0.0f;
    float3 x = xpbd_p3c_make3(p);
    if (p.w > 0.0f && weight < 1.0f) {
        float3 force = make_float3(external_force[4u * i], external_force[4u * i + 1u], external_force[4u * i + 2u]);
        for (unsigned int f = 0u; f < params.reserved0; ++f) {
            XpbdP3cForceField field{field_data[4u * f], field_data[4u * f + 1u], field_data[4u * f + 2u], field_meta[f]};
            force += xpbd_p3c_eval_force(field, x, xpbd_p3c_make3(v), params.phase_mask, params.time);
        }
        v.x += params.dt * (params.gravity_x + p.w * force.x);
        v.y += params.dt * (params.gravity_y + p.w * force.y);
        v.z += params.dt * (params.gravity_z + p.w * force.z);
        x += params.dt * xpbd_p3c_make3(v);
    } else {
        v.x = 0.0f;
        v.y = 0.0f;
        v.z = 0.0f;
    }
    const float3 next = x + (xpbd_p3c_make3(target) - x) * weight;
    pred[i] = xpbd_p3c_make4(next, p.w * (1.0f - weight));
    vel[i] = v;
}

__device__ inline void xpbd_p3c_project_row(
    const XpbdCudaSoftBodyParams& sb, unsigned int thread, bool hydro, float4* pred,
    const uint4* indices, const float4* inv0, const float4* inv1, const float4* inv2,
    const float4* material, const float4* params, float4* lambdas, const uint4* tet_meta) {
    if (thread >= sb.tet_color_count) return;
    const unsigned int t = sb.tet_offset + sb.tet_color_begin + thread;
    if ((tet_meta[t].y & 1u) == 0u || material[t].x <= 0.0f) return;
    const uint4 ids = indices[t];
    const float4 row = params[t];
    const float compliance = hydro ? row.x : row.y;
    if (compliance == 0.0f) return;
    const float4 x0 = pred[ids.x], x1 = pred[ids.y], x2 = pred[ids.z], x3 = pred[ids.w];
    const float3 a = xpbd_p3c_make3(x1) - xpbd_p3c_make3(x0);
    const float3 b = xpbd_p3c_make3(x2) - xpbd_p3c_make3(x0);
    const float3 c = xpbd_p3c_make3(x3) - xpbd_p3c_make3(x0);
    const float4 u = inv0[t], v = inv1[t], w = inv2[t];
    const float3 f = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(u));
    const float3 g = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(v));
    const float3 h = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(w));
    float value;
    float previous;
    float3 df;
    float3 dg;
    float3 dh;
    if (hydro) {
        df = xpbd_p3c_cross(g, h);
        dg = xpbd_p3c_cross(h, f);
        dh = xpbd_p3c_cross(f, g);
        value = xpbd_p3c_dot(f, df) - row.z;
        previous = u.w - row.z;
    } else {
        const float norm = sqrtf(xpbd_p3c_dot(f, f) + xpbd_p3c_dot(g, g) + xpbd_p3c_dot(h, h));
        if (norm < 1e-8f) return;
        value = norm;
        previous = v.w;
        df = f / norm;
        dg = g / norm;
        dh = h / norm;
    }
    const float3 g1 = df * u.x + dg * v.x + dh * w.x;
    const float3 g2 = df * u.y + dg * v.y + dh * w.y;
    const float3 g3 = df * u.z + dg * v.z + dh * w.z;
    const float3 g0 = -(g1 + g2 + g3);
    const float mass = x0.w * xpbd_p3c_dot(g0, g0) + x1.w * xpbd_p3c_dot(g1, g1) +
                       x2.w * xpbd_p3c_dot(g2, g2) + x3.w * xpbd_p3c_dot(g3, g3);
    if (mass == 0.0f) return;
    float4 state = lambdas[t];
    const float old_lambda = hydro ? state.x : state.y;
    const float alpha = compliance * sb.inv_dt * sb.inv_dt;
    const float rate = row.w * sb.inv_dt;
    const float delta = -(value + alpha * old_lambda + rate * (value - previous)) /
                        (alpha + (1.0f + rate) * mass);
    pred[ids.x] = xpbd_p3c_make4(xpbd_p3c_make3(x0) + x0.w * delta * g0, x0.w);
    pred[ids.y] = xpbd_p3c_make4(xpbd_p3c_make3(x1) + x1.w * delta * g1, x1.w);
    pred[ids.z] = xpbd_p3c_make4(xpbd_p3c_make3(x2) + x2.w * delta * g2, x2.w);
    pred[ids.w] = xpbd_p3c_make4(xpbd_p3c_make3(x3) + x3.w * delta * g3, x3.w);
    if (hydro) state.x += delta; else state.y += delta;
    lambdas[t] = state;
}

extern "C" __global__ void soft_body_solve_tet_hydro_cuda(
    XpbdCudaSoftBodyParams params, float4* pred, const uint4* indices, const float4* inv0,
    const float4* inv1, const float4* inv2, const float4* material, const float4* tet_params,
    float4* lambdas, const uint4* tet_meta) {
    xpbd_p3c_project_row(params, blockIdx.x * blockDim.x + threadIdx.x, true, pred, indices, inv0, inv1, inv2,
                          material, tet_params, lambdas, tet_meta);
}

extern "C" __global__ void soft_body_solve_tet_deviatoric_cuda(
    XpbdCudaSoftBodyParams params, float4* pred, const uint4* indices, const float4* inv0,
    const float4* inv1, const float4* inv2, const float4* material, const float4* tet_params,
    float4* lambdas, const uint4* tet_meta) {
    xpbd_p3c_project_row(params, blockIdx.x * blockDim.x + threadIdx.x, false, pred, indices, inv0, inv1, inv2,
                          material, tet_params, lambdas, tet_meta);
}

extern "C" __global__ void soft_body_collision_cuda(
    XpbdCudaSoftBodyParams sb, float4* pred, const float4* pos, const uint4* meta, const float4* vel,
    const float4* bounds, const uint4* topology, const uint4* triangles, const float4* vertices,
    const float4* previous_vertices, const float4* surface_velocity, const float4* props,
    const unsigned int* open_masks, const float4* normals, const unsigned int* component_masks) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= sb.particle_count) return;
    const unsigned int i = sb.particle_offset + tid;
    float4 p = pred[i];
    if (p.w <= 0.0f || (meta[i].w & 256u) == 0u) return;
    const float3 old = xpbd_p3c_make3(pos[i]);
    if ((sb.flags & 1u) != 0u && sb.bvh_node_count != 0u) {
        XpbdP3cBvhHit hit;
        const float3 displacement = xpbd_p3c_make3(p) - old;
        const float reach = sb.thickness + sb.reserved3 + fmaxf(sqrtf(xpbd_p3c_dot(displacement, displacement)),
                                                                  sqrtf(xpbd_p3c_dot(xpbd_p3c_make3(vel[i]), xpbd_p3c_make3(vel[i]))) * sb.dt) + 1e-6f;
        if (xpbd_p3c_bvh_closest(xpbd_p3c_make3(p), reach, bounds, topology, triangles, vertices, previous_vertices,
                                 surface_velocity, props, open_masks, normals, component_masks, sb.bvh_node_count, hit)) {
            float3 n = hit.normal;
            const float3 r = xpbd_p3c_make3(p) - hit.point;
            const float3 relative = displacement - hit.surface_velocity * sb.dt;
            const float axial = xpbd_p3c_dot(r, n);
            const bool face_contact = sqrtf(xpbd_p3c_dot(r - axial * n, r - axial * n)) <=
                                      1e-5f * fmaxf(1.0f, hit.distance);
            if (face_contact && xpbd_p3c_dot(r - relative, n) < 0.0f) n = -n;
            if (!face_contact && hit.distance > 1e-8f) n = r / hit.distance;
            p = xpbd_p3c_make4(xpbd_p3c_contact(xpbd_p3c_make3(p), relative, n,
                                                sb.thickness + hit.margin - xpbd_p3c_dot(r, n),
                                                fmaxf(sb.friction, hit.friction)), p.w);
        }
    }
    if ((sb.flags & 2u) != 0u)
        p = xpbd_p3c_make4(xpbd_p3c_contact(xpbd_p3c_make3(p), xpbd_p3c_make3(p) - old,
                                            make_float3(0.0f, 0.0f, 1.0f), sb.ground_z + sb.thickness - p.z,
                                            sb.friction), p.w);
    pred[i] = p;
}

extern "C" __global__ void soft_body_plastic_update_cuda(
    XpbdCudaSoftBodyParams sb, float4* slot0, const uint4* slot1, float4* slot2, unsigned int* slot3,
    float4* inv2, const float4* material, const float4* params, float4* lambdas, const uint4* tet_meta) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= sb.tet_count) return;
    const unsigned int t = sb.tet_offset + tid;
    if ((tet_meta[t].y & 1u) == 0u) return;
    const uint4 ids = slot1[t];
    const float3 x = xpbd_p3c_make3(slot0[ids.x]);
    const float3 a = xpbd_p3c_make3(slot0[ids.y]) - x;
    const float3 b = xpbd_p3c_make3(slot0[ids.z]) - x;
    const float3 c = xpbd_p3c_make3(slot0[ids.w]) - x;
    float4 u = slot2[t];
    float4 v = make_float4(__uint_as_float(slot3[4u * t]), __uint_as_float(slot3[4u * t + 1u]),
                           __uint_as_float(slot3[4u * t + 2u]), __uint_as_float(slot3[4u * t + 3u]));
    float4 w = inv2[t];
    float3 f = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(u));
    float3 g = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(v));
    float3 h = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(w));
    float J = xpbd_p3c_mat3_det(f, g, h);
    float I1 = xpbd_p3c_dot(f, f) + xpbd_p3c_dot(g, g) + xpbd_p3c_dot(h, h);
    if (sb.reserved2 > 0.0f && params[t].y > 0.0f && material[t].x > 0.0f && J > 1e-8f) {
        const float m = I1 / 3.0f;
        const float3 e0 = make_float3(xpbd_p3c_dot(f, f) - m, xpbd_p3c_dot(f, g), xpbd_p3c_dot(f, h));
        const float3 e1 = make_float3(e0.y, xpbd_p3c_dot(g, g) - m, xpbd_p3c_dot(g, h));
        const float3 e2 = make_float3(e0.z, e1.z, xpbd_p3c_dot(h, h) - m);
        const float strain = sqrtf((xpbd_p3c_dot(e0, e0) + xpbd_p3c_dot(e1, e1) + xpbd_p3c_dot(e2, e2)) / 6.0f);
        if (strain > sb.reserved1) {
            const float k = (1.0f - expf(-sb.reserved2 * sb.dt)) * (1.0f - sb.reserved1 / strain) /
                            (2.0f * fmaxf(1.0f, I1));
            const float3 p0 = make_float3(1.0f, 0.0f, 0.0f) - k * e0;
            const float3 p1 = make_float3(0.0f, 1.0f, 0.0f) - k * e1;
            const float3 p2 = make_float3(0.0f, 0.0f, 1.0f) - k * e2;
            const float norm = powf(xpbd_p3c_mat3_det(p0, p1, p2), -1.0f / 3.0f);
            const float3 nu = xpbd_p3c_mat3_mul(xpbd_p3c_make3(u), xpbd_p3c_make3(v), xpbd_p3c_make3(w), norm * p0);
            const float3 nv = xpbd_p3c_mat3_mul(xpbd_p3c_make3(u), xpbd_p3c_make3(v), xpbd_p3c_make3(w), norm * p1);
            const float3 nw = xpbd_p3c_mat3_mul(xpbd_p3c_make3(u), xpbd_p3c_make3(v), xpbd_p3c_make3(w), norm * p2);
            w.x = nw.x; w.y = nw.y; w.z = nw.z;
            u.x = nu.x; u.y = nu.y; u.z = nu.z;
            v.x = nv.x; v.y = nv.y; v.z = nv.z;
            f = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(u));
            g = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(v));
            h = xpbd_p3c_mat3_mul(a, b, c, xpbd_p3c_make3(w));
            I1 = xpbd_p3c_dot(f, f) + xpbd_p3c_dot(g, g) + xpbd_p3c_dot(h, h);
        }
    }
    if (isfinite(J) && isfinite(I1)) {
        u.w = J;
        v.w = sqrtf(I1);
        slot2[t] = u;
        inv2[t] = w;
        slot3[4u * t] = __float_as_uint(v.x);
        slot3[4u * t + 1u] = __float_as_uint(v.y);
        slot3[4u * t + 2u] = __float_as_uint(v.z);
        slot3[4u * t + 3u] = __float_as_uint(v.w);
    }
    float4 state = lambdas[t];
    state.x = 0.0f;
    state.y = 0.0f;
    lambdas[t] = state;
}

extern "C" __global__ void soft_body_commit_cuda(
    XpbdCudaSoftBodyParams sb, float4* slot0, uint4* slot1, float4* slot2, unsigned int* slot3) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= sb.particle_count) return;
    const unsigned int i = sb.particle_offset + tid;
    if ((slot3[4u * i + 3u] & 256u) == 0u) return;
    const float4 old = slot0[i];
    float3 next = make_float3(__uint_as_float(slot1[i].x), __uint_as_float(slot1[i].y), __uint_as_float(slot1[i].z));
    float3 v = (next - xpbd_p3c_make3(old)) * sb.inv_dt;
    if (!isfinite(next.x) || !isfinite(next.y) || !isfinite(next.z) ||
        !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) {
        next = xpbd_p3c_make3(old);
        v = make_float3(0.0f, 0.0f, 0.0f);
        slot1[i] = make_uint4(__float_as_uint(old.x), __float_as_uint(old.y), __float_as_uint(old.z), __float_as_uint(old.w));
    }
    slot0[i] = xpbd_p3c_make4(next, old.w);
    slot2[i] = xpbd_p3c_make4(v, 0.0f);
}

extern "C" __global__ void soft_body_surface_scatter_cuda(
    XpbdCudaSoftBodyParams sb, const float4* slot0, const uint4* slot1, float4* slot2, unsigned int* slot3) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= sb.surface_count) return;
    const uint4 tri = slot1[sb.surface_offset + tid];
    const unsigned int base = 3u * (sb.tet_color_begin + tid);
    slot2[base] = slot0[tri.x]; slot3[base] = tri.x - sb.particle_offset;
    slot2[base + 1u] = slot0[tri.y]; slot3[base + 1u] = tri.y - sb.particle_offset;
    slot2[base + 2u] = slot0[tri.z]; slot3[base + 2u] = tri.z - sb.particle_offset;
}

struct XpbdP3cBody {
    float3 x;
    float3 oldX;
    float4 q;
    float4 oldQ;
    float im;
    float3 i0;
    float3 i1;
    float3 i2;
};

__device__ inline XpbdP3cBody xpbd_p3c_load_body(const float4* poses, unsigned int index) {
    XpbdP3cBody b{};
    if (index == 0xffffffffu) {
        b.q.w = 1.0f;
        b.oldQ.w = 1.0f;
        return b;
    }
    const unsigned int t = 15u * index;
    const float4 com = poses[t];
    b.oldX = xpbd_p3c_make3(com);
    b.oldQ = poses[t + 1u];
    b.x = xpbd_p3c_make3(poses[t + 4u]);
    b.q = poses[t + 5u];
    b.im = ((__float_as_uint(poses[t + 2u].w) & 1u) == 0u) ? fmaxf(com.w, 0.0f) : 0.0f;
    const float4 v = poses[t + 11u];
    b.i0 = make_float3(poses[t + 10u].y, poses[t + 10u].z, poses[t + 10u].w);
    b.i1 = make_float3(v.x, v.y, v.z);
    b.i2 = make_float3(v.w, poses[t + 12u].x, poses[t + 12u].y);
    return b;
}

__device__ inline float3 xpbd_p3c_inverse_inertia(const XpbdP3cBody& b, float3 v) {
    if (b.im <= 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    const float3 local = xpbd_p3c_quat_rotate(xpbd_p3c_quat_conjugate(b.q), v);
    return xpbd_p3c_quat_rotate(b.q, make_float3(xpbd_p3c_dot(b.i0, local), xpbd_p3c_dot(b.i1, local), xpbd_p3c_dot(b.i2, local)));
}

struct XpbdP3cGeometry {
    float3 ra;
    float3 rb;
    float3 dx;
    float4 qa;
    float4 rel;
};

__device__ inline XpbdP3cGeometry xpbd_p3c_geometry(const XpbdCudaRigidJointParams& jp, unsigned int j,
                                                     const XpbdP3cBody& a, const XpbdP3cBody& b,
                                                     const float4* frames, bool previous) {
    (void)jp;
    const float4 u = previous ? a.oldQ : a.q;
    const float4 v = previous ? b.oldQ : b.q;
    XpbdP3cGeometry g;
    g.ra = xpbd_p3c_quat_rotate(u, xpbd_p3c_make3(frames[4u * j]));
    g.rb = xpbd_p3c_quat_rotate(v, xpbd_p3c_make3(frames[4u * j + 1u]));
    g.dx = (previous ? a.oldX - b.oldX : a.x - b.x) + g.ra - g.rb;
    g.qa = xpbd_p3c_quat_mul(u, frames[4u * j + 2u]);
    g.rel = xpbd_p3c_quat_shortest(xpbd_p3c_quat_normalize(
        xpbd_p3c_quat_mul(xpbd_p3c_quat_conjugate(g.qa), xpbd_p3c_quat_mul(v, frames[4u * j + 3u]))));
    if (g.rel.w == 0.0f) {
        const float3 vabs = make_float3(fabsf(g.rel.x), fabsf(g.rel.y), fabsf(g.rel.z));
        const unsigned int k = vabs.x >= fmaxf(vabs.y, vabs.z) ? 0u : (vabs.y >= vabs.z ? 1u : 2u);
        if (xpbd_p3c_f4(g.rel, k) < 0.0f) g.rel = -g.rel;
    }
    return g;
}

__device__ inline float3 xpbd_p3c_basis(unsigned int k) {
    return make_float3(k == 0u ? 1.0f : 0.0f, k == 1u ? 1.0f : 0.0f, k == 2u ? 1.0f : 0.0f);
}

__device__ inline float3 xpbd_p3c_log_grad(float3 phi, float3 e) {
    const float s = sqrtf(xpbd_p3c_dot(phi, phi));
    const float h = s * 0.5f;
    const float k = s < 0.01f ? (1.0f / 12.0f + s * s / 720.0f) :
                    (1.0f - h * cosf(h) / sinf(h)) / (s * s);
    return e + 0.5f * xpbd_p3c_cross(phi, e) + k * xpbd_p3c_cross(phi, xpbd_p3c_cross(phi, e));
}

struct XpbdP3cRow {
    float x;
    float3 n;
    float3 ja;
    float3 jb;
};

__device__ inline XpbdP3cRow xpbd_p3c_row_at(const XpbdP3cGeometry& g, unsigned int kind, unsigned int r) {
    XpbdP3cRow z{};
    if (r < 3u) {
        z.n = xpbd_p3c_quat_rotate(g.qa, xpbd_p3c_basis(r));
        if (kind == 4u) {
            z.x = sqrtf(xpbd_p3c_dot(g.dx, g.dx));
            if (z.x > 1e-12f) z.n = g.dx / z.x;
            z.ja = xpbd_p3c_cross(g.ra, z.n);
        } else {
            z.x = xpbd_p3c_dot(z.n, g.dx);
            z.ja = xpbd_p3c_cross(g.ra, z.n) + xpbd_p3c_cross(z.n, g.dx);
        }
        z.jb = -xpbd_p3c_cross(g.rb, z.n);
        return z;
    }
    float3 grad;
    if (kind == 1u || kind == 2u) {
        const float4 q = g.rel;
        const float t2 = q.w * q.w + q.x * q.x;
        const float4 t = t2 > 1e-10f ? make_float4(q.x, 0.0f, 0.0f, q.w) * rsqrtf(t2) : make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        const float3 u = xpbd_p3c_quat_rotate(q, make_float3(1.0f, 0.0f, 0.0f));
        const float3 gt = t2 > 1e-10f ? make_float3(1.0f, (q.w * q.z + q.x * q.y) / t2,
                                                       (q.x * q.z - q.w * q.y) / t2) : make_float3(0.0f, 0.0f, 0.0f);
        if (r == 3u) {
            z.x = 2.0f * atan2f(t.x, t.w);
            grad = gt;
        } else {
            const float3 swing = xpbd_p3c_quat_log(xpbd_p3c_quat_mul(q, xpbd_p3c_quat_conjugate(t)));
            const float angle = sqrtf(swing.y * swing.y + swing.z * swing.z);
            const float3 e = r == 6u ?
                (angle > 1e-8f ? make_float3(0.0f, swing.y / angle, swing.z / angle) : make_float3(0.0f, 1.0f, 0.0f)) :
                xpbd_p3c_basis(r - 3u);
            z.x = xpbd_p3c_dot(e, swing);
            const float3 gs = xpbd_p3c_log_grad(swing, e);
            grad = r == 6u ? e : gs - gt * xpbd_p3c_dot(gs, u);
        }
    } else {
        const float3 phi = xpbd_p3c_quat_log(g.rel);
        const float3 e = xpbd_p3c_basis(r - 3u);
        z.x = xpbd_p3c_dot(e, phi);
        grad = xpbd_p3c_log_grad(phi, e);
    }
    z.jb = xpbd_p3c_quat_rotate(g.qa, grad);
    z.ja = -z.jb;
    return z;
}

__device__ inline float xpbd_p3c_delta_row(const XpbdCudaRigidJointParams& jp, float x, float travel, float w,
                                            float old, unsigned int mode, float lo, float hi, float comp,
                                            float damp, float target, float speed, float k, bool twist) {
    const float motor_error = twist ? xpbd_p3c_wrapped(x - target) : x - target;
    const float sk = k * jp.dt * jp.dt;
    const float sd = damp * jp.dt;
    const float rhs = old + sk * motor_error + sd * (travel - speed * jp.dt);
    const float slope = sk + sd;
    const float trial = -rhs / (1.0f + w * slope);
    const float y = x + w * trial;
    if (mode == 0u || (mode == 1u && y >= lo && y <= hi)) return trial;
    const float bound = mode == 2u ? 0.0f : fminf(hi, fmaxf(lo, y));
    const float alpha = comp * jp.inv_dt * jp.inv_dt;
    return (bound - x - alpha * rhs) / (w + alpha * (1.0f + slope));
}

extern "C" __global__ void rigid_joint_clear_cuda(
    XpbdCudaRigidJointParams jp, float4* poses, const uint4* endpoints, const float4* frames,
    const uint4* modes, float4* bounds, float4* material, const float4* targets, const float4* speeds,
    const float4* springs, const float4* thresholds, float4* lambdas, unsigned int* joint_flags,
    unsigned int* break_words) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jp.joint_color_count) return;
    const unsigned int j = jp.joint_offset + tid;
    if ((joint_flags[j] & 0x80000000u) != 0u) return;
    lambdas[2u * j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lambdas[2u * j + 1u] = make_float4(0.0f, 0.0f, 0.0f, jp.inv_dt);
}

extern "C" __global__ void rigid_joint_solve_cuda(
    XpbdCudaRigidJointParams jp, float4* poses, const uint4* endpoints, const float4* frames,
    const uint4* modes, float4* bounds, float4* material, const float4* targets, const float4* speeds,
    const float4* springs, const float4* thresholds, float4* lambdas, unsigned int* joint_flags,
    unsigned int* break_words) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jp.joint_color_count) return;
    const unsigned int j = jp.joint_color_begin + tid;
    const unsigned int f = joint_flags[j];
    if ((f & 0x80000000u) != 0u) return;
    const uint4 ep = endpoints[j];
    XpbdP3cBody a = xpbd_p3c_load_body(poses, ep.x);
    XpbdP3cBody b = xpbd_p3c_load_body(poses, ep.y);
    const XpbdP3cGeometry previous = xpbd_p3c_geometry(jp, j, a, b, frames, true);
    float4 l0 = lambdas[2u * j];
    float4 l1 = lambdas[2u * j + 1u];
    const bool cone = modes[2u * j + 1u].w != 0u;
    const unsigned int row_count = ep.z == 4u ? 1u : (cone ? 7u : 6u);
    for (unsigned int r = 0u; r < row_count; ++r) {
        const unsigned int group = r < 3u ? 0u : 1u;
        const unsigned int axis = r == 6u ? 1u : r % 3u;
        unsigned int m = xpbd_p3c_u4(modes[2u * j + group], axis);
        if (cone && (r == 4u || r == 5u)) m = 0u;
        float lo = xpbd_p3c_f4(bounds[4u * j + 2u * group], axis);
        const float hi = xpbd_p3c_f4(bounds[4u * j + 2u * group + 1u], axis);
        if (r == 6u) { m = 1u; lo = 0.0f; }
        const float k = (f & 1u) != 0u && m != 2u && r != 6u ? xpbd_p3c_f4(springs[2u * j + group], axis) : 0.0f;
        float damp = xpbd_p3c_f4(material[4u * j + 2u + group], axis);
        if (cone && (r == 4u || r == 5u) && k == 0.0f) damp = 0.0f;
        if (m == 0u && k == 0.0f && damp == 0.0f) continue;
        const XpbdP3cGeometry current = xpbd_p3c_geometry(jp, j, a, b, frames, false);
        XpbdP3cRow z = xpbd_p3c_row_at(current, ep.z, r);
        const float3 ia = xpbd_p3c_inverse_inertia(a, z.ja);
        const float3 ib = xpbd_p3c_inverse_inertia(b, z.jb);
        const float w = (a.im + b.im) * xpbd_p3c_dot(z.n, z.n) + xpbd_p3c_dot(ia, z.ja) + xpbd_p3c_dot(ib, z.jb);
        if (w <= 0.0f) continue;
        float speed = (f & 1u) != 0u && m != 2u && r != 6u ? xpbd_p3c_f4(speeds[2u * j + group], axis) : 0.0f;
        float target = xpbd_p3c_f4(targets[2u * j + group], axis) + (jp.time - thresholds[j].z) * speed;
        const bool twist = (ep.z == 1u || ep.z == 2u) && r == 3u;
        float travel = z.x - xpbd_p3c_row_at(previous, ep.z, r).x;
        if (m == 1u) {
            if (target < lo || target > hi) speed = 0.0f;
            target = fminf(hi, fmaxf(lo, target));
        }
        if (twist) travel = xpbd_p3c_wrapped(travel);
        const float old = r < 4u ? xpbd_p3c_f4(l0, r & 3u) : xpbd_p3c_f4(l1, r & 3u);
        const float dl = xpbd_p3c_delta_row(jp, z.x, travel, w, old, m, lo, hi,
                                             xpbd_p3c_f4(material[4u * j + group], axis), damp,
                                             target, speed, k, twist && m == 0u);
        if (r < 4u) {
            const unsigned int lane = r & 3u;
            if (lane == 0u) l0.x += dl; else if (lane == 1u) l0.y += dl; else if (lane == 2u) l0.z += dl; else l0.w += dl;
        } else {
            const unsigned int lane = r - 4u;
            if (lane == 0u) l1.x += dl; else if (lane == 1u) l1.y += dl; else if (lane == 2u) l1.z += dl; else l1.w += dl;
        }
        if (a.im > 0.0f) {
            a.x += a.im * dl * z.n;
            a.q = xpbd_p3c_quat_integrate(a.q, ia * dl, 1.0f);
        }
        if (b.im > 0.0f) {
            b.x -= b.im * dl * z.n;
            b.q = xpbd_p3c_quat_integrate(b.q, ib * dl, 1.0f);
        }
    }
    if (a.im > 0.0f) {
        float4 pose = poses[15u * ep.x + 4u];
        pose.x = a.x.x; pose.y = a.x.y; pose.z = a.x.z;
        poses[15u * ep.x + 4u] = pose;
        poses[15u * ep.x + 5u] = a.q;
    }
    if (b.im > 0.0f) {
        float4 pose = poses[15u * ep.y + 4u];
        pose.x = b.x.x; pose.y = b.x.y; pose.z = b.x.z;
        poses[15u * ep.y + 4u] = pose;
        poses[15u * ep.y + 5u] = b.q;
    }
    lambdas[2u * j] = l0;
    lambdas[2u * j + 1u] = l1;
}

extern "C" __global__ void rigid_joint_break_cuda(
    XpbdCudaRigidJointParams jp, float4* poses, const uint4* endpoints, const float4* frames,
    const uint4* modes, float4* bounds, float4* material, const float4* targets, const float4* speeds,
    const float4* springs, const float4* thresholds, float4* lambdas, unsigned int* joint_flags,
    unsigned int* break_words) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jp.joint_color_count) return;
    const unsigned int word = jp.joint_offset + tid;
    const unsigned int first = 32u * word;
    if (first >= jp.joint_count) return;
    unsigned int bits = break_words[word];
    const unsigned int end = first + 32u < jp.joint_count ? first + 32u : jp.joint_count;
    for (unsigned int j = first; j < end; ++j) {
        const unsigned int f = joint_flags[j];
        if ((f & (2u | 0x80000000u)) != 2u) continue;
        const float4 impulse = lambdas[2u * j];
        const float4 angular_impulse = lambdas[2u * j + 1u];
        const uint4 ep = endpoints[j];
        const XpbdP3cGeometry g = xpbd_p3c_geometry(jp, j, xpbd_p3c_load_body(poses, ep.x), xpbd_p3c_load_body(poses, ep.y), frames, false);
        float3 torque = make_float3(0.0f, 0.0f, 0.0f);
        if (ep.z != 4u) {
            const unsigned int rows = modes[2u * j + 1u].w != 0u ? 7u : 6u;
            for (unsigned int r = 3u; r < rows; ++r) {
                const float l = r == 3u ? impulse.w : xpbd_p3c_f4(angular_impulse, r & 3u);
                torque += xpbd_p3c_row_at(g, ep.z, r).jb * l;
            }
        }
        const float cap_force = thresholds[j].x * jp.dt * jp.dt;
        const float cap_torque = thresholds[j].y * jp.dt * jp.dt;
        if ((cap_force > 0.0f && sqrtf(xpbd_p3c_dot(xpbd_p3c_make3(impulse), xpbd_p3c_make3(impulse))) > cap_force) ||
            (cap_torque > 0.0f && sqrtf(xpbd_p3c_dot(torque, torque)) > cap_torque)) {
            bits |= 1u << (j - first);
            joint_flags[j] = f | 0x80000000u | 0x40000000u;
        }
    }
    break_words[word] = bits;
}

extern "C" __global__ void rigid_joint_velocity_cuda(
    XpbdCudaRigidJointParams jp, float4* poses, const uint4* endpoints, const float4* frames,
    const uint4* modes, float4* bounds, float4* material, const float4* targets, const float4* speeds,
    const float4* springs, const float4* thresholds, float4* lambdas, unsigned int* joint_flags,
    unsigned int* break_words) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= jp.joint_color_count) return;
    const unsigned int j = jp.joint_offset + tid;
    const unsigned int f = joint_flags[j];
    if ((f & 0x80000000u) != 0u && (f & 0x40000000u) == 0u) return;
    const uint4 ep = endpoints[j];
    const XpbdP3cGeometry g = xpbd_p3c_geometry(jp, j, xpbd_p3c_load_body(poses, ep.x), xpbd_p3c_load_body(poses, ep.y), frames, true);
    for (unsigned int r = 0u; r < 6u; ++r) {
        const float x = ep.z == 4u && r != 0u ? 0.0f : xpbd_p3c_row_at(g, ep.z, r).x;
        if (r < 4u) bounds[4u * j + r].w = x;
        else material[4u * j + r - 4u].w = x;
    }
    if ((f & 0x40000000u) != 0u) joint_flags[j] = f & ~0x40000000u;
}

__device__ inline float xpbd_p3c_cloth_wrapped(float a) {
    return atan2f(sinf(a), cosf(a));
}

// Match the transient flags in cloth_hair_phase3.slang.
constexpr unsigned int xpbd_p3c_tear_candidate = 32u;
constexpr unsigned int xpbd_p3c_tear_pending = 64u;

__device__ inline bool xpbd_p3c_cloth_strain(const XpbdCudaClothHairParams& p, unsigned int c,
                                              const float4* predicted, const uint4* indices,
                                              const float4* rest, float& delta) {
    const uint4 v = indices[c];
    const float3 e = xpbd_p3c_make3(predicted[v.y]) - xpbd_p3c_make3(predicted[v.x]);
    const float l = sqrtf(xpbd_p3c_dot(e, e));
    delta = 0.0f;
    if ((p.flags & 1u) == 0u) {
        delta = l - fabsf(rest[c].x);
        return true;
    }
    if (v.z == v.w || l < 1e-7f) return false;
    float3 a = xpbd_p3c_cross(e, xpbd_p3c_make3(predicted[v.z]) - xpbd_p3c_make3(predicted[v.x]));
    float3 b = xpbd_p3c_cross(xpbd_p3c_make3(predicted[v.w]) - xpbd_p3c_make3(predicted[v.x]), e);
    if (fminf(sqrtf(xpbd_p3c_dot(a, a)), sqrtf(xpbd_p3c_dot(b, b))) < fmaxf(1e-12f, 0.05f * l * fabsf(rest[c].y))) return false;
    a = xpbd_p3c_normalize(a);
    b = xpbd_p3c_normalize(b);
    delta = xpbd_p3c_cloth_wrapped(atan2f(xpbd_p3c_dot(xpbd_p3c_cross(a, b), e / l), xpbd_p3c_dot(a, b)) - rest[c].x);
    return true;
}

extern "C" __global__ void cloth_hair_plastic_update_cuda(
    XpbdCudaClothHairParams p, const float4* predicted, const uint4* indices, float4* rest,
    const float4* props, unsigned int* flags, float* lambdas, const float4* pin_targets) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.constraint_count) return;
    const unsigned int c = p.constraint_offset + tid;
    const float4 r0 = rest[c];
    const float4 prop = props[c];
    float delta;
    if ((flags[c] & (13u | xpbd_p3c_tear_pending)) != 9u || prop.z <= 0.0f || !xpbd_p3c_cloth_strain(p, c, predicted, indices, rest, delta)) return;
    const bool bend = p.flags != 0u;
    if (fabsf(delta) <= prop.z * (bend ? 1.0f : fmaxf(1e-6f, fabsf(r0.x)))) return;
    const float creep = delta * (1.0f - expf(-prop.w * p.dt));
    const float limit = p.compliance;
    float4 r = r0;
    if (bend) {
        r.x = xpbd_p3c_cloth_wrapped(r.z + fminf(limit, fmaxf(-limit, xpbd_p3c_cloth_wrapped(r.x - r.z) + creep)));
    } else {
        const float orig = fabsf(r.z);
        const float value = fminf(orig * (1.0f + limit), fmaxf(orig * fmaxf(0.0f, 1.0f - limit), fabsf(r.x) + creep));
        r.x = (r.z < 0.0f ? -1.0f : 1.0f) * value;
    }
    rest[c] = r;
    lambdas[c] = 0.0f;
}

extern "C" __global__ void cloth_hair_tear_mark_cuda(
    XpbdCudaClothHairParams p, const float4* predicted, const uint4* indices, float4* rest,
    const float4* props, unsigned int* flags, float* lambdas, const float4* pin_targets) {
    __shared__ unsigned int block_total;
    __shared__ unsigned int ranks[256];
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x;
    const unsigned int group = blockIdx.x;
    const unsigned int base = p.render_offset;
    const unsigned int cap = p.render_count;
    const unsigned int begin = p.constraint_offset;
    const unsigned int n = p.constraint_count;
    const unsigned int blocks = base + 2u + cap;
    const unsigned int stage = p.flags >> 1;
    if (stage == 1u) {
        if (tid != 0u) return;
        unsigned int count = flags[base];
        flags[base + 1u] = count;
        if (count == cap) return;
        for (unsigned int g = 0u; g < 1u + (n - 1u) / 256u; ++g) {
            const unsigned int v = flags[blocks + g];
            const unsigned int take = v < cap - count ? v : cap - count;
            flags[blocks + g] = count;
            count += take;
        }
        flags[base] = count;
        return;
    }
    const unsigned int c = begin + tid;
    if (stage == 0u) {
        if (flags[base] == cap) return;
        if (lane == 0u) block_total = 0u;
        __syncthreads();
        if (tid < n) {
            float d;
            if ((flags[c] & (5u | xpbd_p3c_tear_pending)) == 1u &&
                xpbd_p3c_cloth_strain(p, c, predicted, indices, rest, d)) {
                const bool bend = (p.flags & 1u) != 0u;
                const float rest_length = fabsf(rest[c].x);
                const float threshold = p.thickness;
                // Measure tensile fracture against the original material length.
                const float material_length = fabsf(rest[c].z);
                const bool exceeded = bend ? fabsf(d) > threshold :
                    material_length > 0.0f && d + (rest_length - material_length) > threshold * material_length;
                if (exceeded) {
                    flags[c] |= xpbd_p3c_tear_candidate;
                    atomicAdd(&block_total, 1u);
                }
            }
        }
        __syncthreads();
        if (lane == 0u) flags[blocks + group] = block_total;
        return;
    }
    if (flags[base] == flags[base + 1u]) return;
    unsigned int selected = 0u;
    if (tid < n) selected = (flags[c] & xpbd_p3c_tear_candidate) != 0u ? 1u : 0u;
    ranks[lane] = selected;
    __syncthreads();
    for (unsigned int stride = 1u; stride < 256u; stride *= 2u) {
        const unsigned int add = lane >= stride ? ranks[lane - stride] : 0u;
        __syncthreads();
        ranks[lane] += add;
        __syncthreads();
    }
    if (selected == 0u) return;
    const unsigned int start = flags[blocks + group];
    const unsigned int rank = ranks[lane] - 1u;
    unsigned int f = flags[c] & ~xpbd_p3c_tear_candidate;
    if (rank < cap - start) {
        flags[base + 2u + start + rank] = c;
        f |= xpbd_p3c_tear_pending;
    }
    flags[c] = f;
}

extern "C" __global__ void cosserat_predict_cuda(
    XpbdCudaCosseratParams rod, const float4* pos, float4* pred, const float4* vel,
    float4* orientation, float4* frame, float4* previous, float4* omega,
    const float4* darboux, const float4* material, float4* lambda, const uint4* segment) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rod.segment_count) return;
    const unsigned int i = rod.segment_offset + tid;
    const float4 q = orientation[i];
    const float4 w = omega[i];
    previous[i] = q;
    frame[i] = w.w > 0.0f ? xpbd_p3c_quat_integrate(q, xpbd_p3c_make3(w), rod.dt) : q;
    lambda[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

extern "C" __global__ void cosserat_solve_stretch_shear_cuda(
    XpbdCudaCosseratParams rod, const float4* pos, float4* pred, const float4* vel,
    float4* orientation, float4* frame, float4* previous, float4* omega,
    const float4* darboux, const float4* material, float4* lambda, const uint4* segment) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rod.segment_count) return;
    const unsigned int i = rod.segment_offset + tid;
    const uint4 s = segment[i];
    if ((s.w & 1u) != rod.flags) return;
    const float4 a = pred[s.x];
    const float4 b = pred[s.y];
    const float4 q = frame[i];
    const float il = 1.0f / darboux[i].w;
    const float3 d = xpbd_p3c_quat_rotate(q, make_float3(0.0f, 0.0f, 1.0f));
    const float3 C = (xpbd_p3c_make3(b) - xpbd_p3c_make3(a)) * il - d;
    const float norm = sqrtf(xpbd_p3c_dot(C, C));
    if (norm < 1e-8f) return;
    const float3 n = C / norm;
    const float3 g = xpbd_p3c_cross(n, d);
    const float inertia = omega[i].w;
    const float alpha = material[i].x * rod.inv_dt * rod.inv_dt;
    const float denom = (a.w + b.w) * il * il + inertia * xpbd_p3c_dot(g, g) + alpha;
    if (denom <= 1e-16f) return;
    float4 l = lambda[i];
    const float dl = (-norm - alpha * l.x) / denom;
    l.x += dl;
    pred[s.x] = xpbd_p3c_make4(xpbd_p3c_make3(a) - n * (il * a.w * dl), a.w);
    pred[s.y] = xpbd_p3c_make4(xpbd_p3c_make3(b) + n * (il * b.w * dl), b.w);
    frame[i] = xpbd_p3c_quat_integrate(q, g * inertia * dl, 1.0f);
    lambda[i] = l;
}

extern "C" __global__ void cosserat_solve_bend_twist_cuda(
    XpbdCudaCosseratParams rod, const float4* pos, float4* pred, const float4* vel,
    float4* orientation, float4* frame, float4* previous, float4* omega,
    const float4* darboux, const float4* material, float4* lambda, const uint4* segment) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rod.segment_count) return;
    const unsigned int i = rod.segment_offset + tid;
    const uint4 s = segment[i];
    const unsigned int j = s.z;
    if ((s.w & 1u) != rod.flags || j == 0xffffffffu) return;
    const float il = 2.0f / (darboux[i].w + darboux[j].w);
    float4 a = frame[i];
    float4 b = frame[j];
    float4 l = lambda[i];
    const float wa = omega[i].w;
    const float wb = omega[j].w;
    for (unsigned int k = 1u; k <= 2u; ++k) {
        const float4 r = xpbd_p3c_quat_shortest(xpbd_p3c_quat_mul(xpbd_p3c_quat_conjugate(a), b));
        const float3 diff = 2.0f * il * xpbd_p3c_make3(r) - xpbd_p3c_make3(darboux[i]);
        const float C = k == 1u ? sqrtf(diff.x * diff.x + diff.y * diff.y) : diff.z;
        if (fabsf(C) < 1e-8f) continue;
        const float3 n = k == 1u ? make_float3(diff.x / C, diff.y / C, 0.0f) : make_float3(0.0f, 0.0f, 1.0f);
        const float3 g = il * xpbd_p3c_quat_rotate(a, fmaxf(r.w, 1e-4f) * n + xpbd_p3c_cross(xpbd_p3c_make3(r), n));
        const float alpha = xpbd_p3c_f4(material[i], k) * rod.inv_dt * rod.inv_dt;
        const float den = (wa + wb) * xpbd_p3c_dot(g, g) + alpha;
        if (den <= 1e-16f) continue;
        const float lv = xpbd_p3c_f4(l, k);
        float dl = (-C - alpha * lv) / den;
        const float bound = 0.5f / fmaxf(1e-12f, fmaxf(wa, wb) * sqrtf(xpbd_p3c_dot(g, g)));
        dl = fminf(bound, fmaxf(-bound, dl));
        if (k == 1u) l.y += dl; else l.z += dl;
        a = xpbd_p3c_quat_integrate(a, -wa * dl * g, 1.0f);
        b = xpbd_p3c_quat_integrate(b, wb * dl * g, 1.0f);
    }
    frame[i] = a;
    frame[j] = b;
    lambda[i] = l;
}

extern "C" __global__ void cosserat_commit_cuda(
    XpbdCudaCosseratParams rod, const float4* pos, float4* pred, const float4* vel,
    float4* orientation, float4* frame, float4* previous, float4* omega,
    const float4* darboux, const float4* material, float4* lambda, const uint4* segment) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rod.segment_count) return;
    const unsigned int i = rod.segment_offset + tid;
    float4 q = frame[i];
    const float4 p = previous[i];
    if (xpbd_p3c_dot(xpbd_p3c_make3(q), xpbd_p3c_make3(p)) + q.w * p.w < 0.0f) q = -q;
    const float4 dq = xpbd_p3c_quat_mul(q, xpbd_p3c_quat_conjugate(p));
    const float3 v = 2.0f * rod.inv_dt * xpbd_p3c_make3(dq);
    const float4 old_omega = omega[i];
    omega[i] = xpbd_p3c_make4(v * expf(-material[i].w * rod.dt), old_omega.w);
    orientation[i] = q;
}
