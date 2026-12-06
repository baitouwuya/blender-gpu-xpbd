// Unified spatial force fields shared by Cloth, Hair, Fluid and Rigid bodies.

struct XpbdForceFieldGpu {
    float4 position;
    float4 direction;
    float4 params; // strength, radius, frequency, phase
    uint4 mask;    // kind, entity phase mask, flags, reserved
};

static const uint XPBD_FORCE_WIND = 1u;
static const uint XPBD_FORCE_FORCE = 2u;
static const uint XPBD_FORCE_VORTEX = 3u;
static const uint XPBD_FORCE_TURBULENCE = 4u;
static const uint XPBD_FORCE_HARMONIC = 5u;
// Hair integrates this mass-specific airflow in its predictor, outside the force sum.
static const uint XPBD_FORCE_HAIR_WIND = 6u;

float xpbd_hash_noise(int3 cell, uint seed) {
    uint h = uint(cell.x) * 374761393u + uint(cell.y) * 668265263u + uint(cell.z) * 2147483647u + seed;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return (float)(h & 0x00FFFFFFu) * (2.0 / 16777215.0) - 1.0;
}

float xpbd_value_noise(float3 p, uint seed) {
    int3 cell = int3(floor(p));
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float c000 = xpbd_hash_noise(cell + int3(0, 0, 0), seed);
    float c100 = xpbd_hash_noise(cell + int3(1, 0, 0), seed);
    float c010 = xpbd_hash_noise(cell + int3(0, 1, 0), seed);
    float c110 = xpbd_hash_noise(cell + int3(1, 1, 0), seed);
    float c001 = xpbd_hash_noise(cell + int3(0, 0, 1), seed);
    float c101 = xpbd_hash_noise(cell + int3(1, 0, 1), seed);
    float c011 = xpbd_hash_noise(cell + int3(0, 1, 1), seed);
    float c111 = xpbd_hash_noise(cell + int3(1, 1, 1), seed);
    float x00 = lerp(c000, c100, u.x);
    float x10 = lerp(c010, c110, u.x);
    float x01 = lerp(c001, c101, u.x);
    float x11 = lerp(c011, c111, u.x);
    return lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
}

float3 xpbd_turbulence(float3 q) {
    float3 q2 = q * 2.03;
    return float3(
        xpbd_value_noise(q, 0u) + 0.5 * xpbd_value_noise(q2, 17u),
        xpbd_value_noise(q, 1013904223u) + 0.5 * xpbd_value_noise(q2, 1013904241u),
        xpbd_value_noise(q, 2246822519u) + 0.5 * xpbd_value_noise(q2, 2246822533u)
    );
}

float xpbd_force_falloff(float distance, float radius) {
    if (radius <= 1e-6) return 1.0;
    return saturate(1.0 - distance / radius);
}

bool xpbd_field_affects_phase(XpbdForceFieldGpu field, uint phase_mask) {
    return field.mask.y == 0u || (field.mask.y & phase_mask) != 0u;
}

float3 xpbd_eval_force(XpbdForceFieldGpu field, float3 position, float3 velocity, uint phase_mask, float time) {
    if (!xpbd_field_affects_phase(field, phase_mask)) return float3(0.0, 0.0, 0.0);

    float3 origin = field.position.xyz;
    float3 direction = normalize(field.direction.xyz + float3(1e-20, 0.0, 0.0));
    float3 delta = position - origin;
    float distance = length(delta);
    float atten = xpbd_force_falloff(distance, field.params.y);
    float strength = field.params.x * atten;
    uint kind = field.mask.x;

    if (kind == XPBD_FORCE_WIND) {
        float3 rel = field.direction.xyz - velocity;
        float speed = length(rel);
        return rel * (strength * speed);
    }
    if (kind == XPBD_FORCE_FORCE) {
        float3 radial = normalize(delta + float3(1e-20, 0.0, 0.0));
        return radial * strength;
    }
    if (kind == XPBD_FORCE_VORTEX) {
        float3 radial = delta - direction * dot(delta, direction);
        float3 tangent = normalize(cross(direction, radial) + float3(1e-20, 0.0, 0.0));
        return tangent * strength;
    }
    if (kind == XPBD_FORCE_TURBULENCE) {
        float phase = field.params.w + time * field.params.z;
        return xpbd_turbulence(position * max(1e-4, field.params.z) + phase) * strength;
    }
    if (kind == XPBD_FORCE_HARMONIC) {
        float omega = max(1e-4, field.params.z);
        return -delta * (strength * sin(omega * time + field.params.w));
    }
    return float3(0.0, 0.0, 0.0);
}
