// Shared Dynamic SAH BVH traversal and deadlock-free refit helpers.

struct XpbdBvhHit {
    uint triangle;
    uint collider;
    float distance;
    float3 point;
    float3 normal;
    float3 surface_velocity;
    uint open_mask;
    float margin;
    float friction;
    uint collider_flags;
};

float xpbd_point_aabb_distance_sq(float3 p, float3 mn, float3 mx) {
    float3 q = max(mn - p, 0.0) + min(mx - p, 0.0);
    return dot(q, q);
}

float3 xpbd_closest_point_triangle(float3 p, float3 a, float3 b, float3 c, out float3 bary) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { bary = float3(1.0, 0.0, 0.0); return a; }
    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { bary = float3(0.0, 1.0, 0.0); return b; }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / max(1e-20, d1 - d3);
        bary = float3(1.0 - v, v, 0.0);
        return a + v * ab;
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { bary = float3(0.0, 0.0, 1.0); return c; }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / max(1e-20, d2 - d6);
        bary = float3(1.0 - w, 0.0, w);
        return a + w * ac;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / max(1e-20, (d4 - d3) + (d5 - d6));
        bary = float3(0.0, 1.0 - w, w);
        return b + w * (c - b);
    }
    float denom = 1.0 / max(1e-20, va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    bary = float3(1.0 - v - w, v, w);
    return a + ab * v + ac * w;
}

bool xpbd_bvh_closest_at_pose(
    float3 query,
    float max_distance,
    StructuredBuffer<float4> bounds,
    StructuredBuffer<uint4> topology,
    StructuredBuffer<uint4> triangles,
    StructuredBuffer<float4> vertices,
    StructuredBuffer<float4> previous_vertices,
    StructuredBuffer<float4> surface_velocity,
    StructuredBuffer<float4> collider_props,
    StructuredBuffer<uint> triangle_open_masks,
    StructuredBuffer<float4> pseudo_normals,
    StructuredBuffer<uint> component_host_masks,
    uint node_count,
    StructuredBuffer<float4> previous_normals,
    float pose,
    float inv_frame_dt,
    bool solid_contact,
    out XpbdBvhHit hit
) {
    hit.triangle = 0xFFFFFFFFu;
    hit.collider = 0u;
    hit.distance = max_distance;
    hit.point = query;
    hit.normal = float3(0.0, 0.0, 1.0);
    hit.surface_velocity = float3(0.0, 0.0, 0.0);
    hit.open_mask = 0u;
    hit.margin = 0.0;
    hit.friction = 0.0;
    hit.collider_flags = 0u;
    if (node_count == 0u) return false;
    uint stack[64];
    uint stack_size = 0u;
    stack[stack_size++] = 0u;
    bool found = false;
    float best_sq = max_distance * max_distance;
    while (stack_size > 0u) {
        uint node = stack[--stack_size];
        float3 mn = bounds[node * 2u + 0u].xyz;
        float3 mx = bounds[node * 2u + 1u].xyz;
        if (xpbd_point_aabb_distance_sq(query, mn, mx) > best_sq) continue;
        uint4 top = topology[node];
        if (top.z != 0xFFFFFFFFu) {
            uint4 tri = triangles[top.z];
            float3 va = vertices[tri.x].xyz;
            float3 vb = vertices[tri.y].xyz;
            float3 vc = vertices[tri.z].xyz;
            float3 pa = previous_vertices[tri.x].xyz;
            float3 pb = previous_vertices[tri.y].xyz;
            float3 pc = previous_vertices[tri.z].xyz;
            float3 a = lerp(pa, va, pose);
            float3 b = lerp(pb, vb, pose);
            float3 c = lerp(pc, vc, pose);
            float3 bary;
            float3 q = xpbd_closest_point_triangle(query, a, b, c, bary);
            float3 d = query - q;
            float d2 = dot(d, d);
            if (d2 < best_sq) {
                float3 face_n = normalize(cross(b - a, c - a) + float3(1e-20, 0.0, 0.0));
                float3 na = lerp(previous_normals[tri.x].xyz, pseudo_normals[tri.x].xyz, pose);
                float3 nb = lerp(previous_normals[tri.y].xyz, pseudo_normals[tri.y].xyz, pose);
                float3 nc = lerp(previous_normals[tri.z].xyz, pseudo_normals[tri.z].xyz, pose);
                float3 blended_n = bary.x * na + bary.y * nb + bary.z * nc;
                float3 smooth_n = dot(blended_n, blended_n) > 1e-12 ? normalize(blended_n) : face_n;
                float signed_side = dot(query - q, smooth_n);
                float3 n = abs(signed_side) > 1e-7 ? (signed_side >= 0.0 ? smooth_n : -smooth_n) : face_n;
                float3 previous_q = pa * bary.x + pb * bary.y + pc * bary.z;
                float3 current_q = va * bary.x + vb * bary.y + vc * bary.z;
                float3 observed_velocity =
                    bary.x * surface_velocity[tri.x].xyz +
                    bary.y * surface_velocity[tri.y].xyz +
                    bary.z * surface_velocity[tri.z].xyz;
                uint open_mask = triangle_open_masks[top.z];
                uint component_mask = component_host_masks[top.z];
                if (solid_contact && (component_mask & 1u) != 0u && (open_mask & 128u) == 0u) {
                    // Closed surfaces always resolve toward the exterior.
                    n = (component_mask & 2u) != 0u ? -smooth_n : smooth_n;
                }
                hit.triangle = top.z;
                hit.collider = tri.w;
                hit.distance = sqrt(max(0.0, d2));
                hit.point = q;
                hit.normal = n;
                hit.surface_velocity = inv_frame_dt > 0.0 ? (current_q - previous_q) * inv_frame_dt : observed_velocity;
                if (inv_frame_dt <= 0.0 && length(observed_velocity) < 1e-12) {
                    hit.surface_velocity = current_q - previous_q;
                }
                hit.open_mask = open_mask | (component_mask << 16u);
                float4 props = collider_props[tri.w];
                hit.margin = max(0.0, props.x);
                hit.friction = max(0.0, props.y);
                hit.collider_flags = asuint(props.z);
                best_sq = d2;
                found = true;
            }
        } else {
            if (top.x != 0xFFFFFFFFu && stack_size < 64u) stack[stack_size++] = top.x;
            if (top.y != 0xFFFFFFFFu && stack_size < 64u) stack[stack_size++] = top.y;
        }
    }
    return found;
}

bool xpbd_bvh_closest(
    float3 query,
    float max_distance,
    StructuredBuffer<float4> bounds,
    StructuredBuffer<uint4> topology,
    StructuredBuffer<uint4> triangles,
    StructuredBuffer<float4> vertices,
    StructuredBuffer<float4> previous_vertices,
    StructuredBuffer<float4> surface_velocity,
    StructuredBuffer<float4> collider_props,
    StructuredBuffer<uint> triangle_open_masks,
    StructuredBuffer<float4> pseudo_normals,
    StructuredBuffer<uint> component_host_masks,
    uint node_count,
    out XpbdBvhHit hit
) {
    return xpbd_bvh_closest_at_pose(query, max_distance, bounds, topology, triangles, vertices,
        previous_vertices, surface_velocity, collider_props, triangle_open_masks, pseudo_normals,
        component_host_masks, node_count, pseudo_normals, 1.0, 0.0, false, hit);
}
