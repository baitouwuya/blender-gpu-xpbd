#include "../common/bvh.slang"

struct FluidObstacleContact {
    float3 normal;
    float3 velocity;
    float friction;
    float depth;
};

// BVH bounds already include each collider's margin. Rank by unsigned
// overlap so a nearby back face does not win simply because its signed
// distance is negative. A face crossed during the sweep takes precedence.
bool fluid_obstacle_contact(float3 p, float3 from, float pose, float from_pose, float slop,
                            out FluidObstacleContact contact) {
    contact.normal = float3(0.0);
    contact.velocity = float3(0.0);
    contact.friction = 0.0;
    contact.depth = 0.0;
    if (fluid_params.bvh_node_count == 0u) return false;

    float pad = fluid_params.particle_radius + fluid_params.obstacle_margin + slop;
    float pad_sq = pad * pad;
    float best_overlap = 0.0;
    bool best_crossing = false;
    uint stack[64];
    uint count = 1u;
    stack[0] = 0u;
    while (count > 0u) {
        uint node = stack[--count];
        float3 lower = bvh_bounds[2u * node].xyz;
        float3 upper = bvh_bounds[2u * node + 1u].xyz;
        if (xpbd_point_aabb_distance_sq(p, lower, upper) > pad_sq) continue;
        uint4 top = bvh_topology[node];
        if (top.z == 0xFFFFFFFFu) {
            if (top.x != 0xFFFFFFFFu && count < 64u) stack[count++] = top.x;
            if (top.y != 0xFFFFFFFFu && count < 64u) stack[count++] = top.y;
            continue;
        }

        uint4 tri = bvh_triangles[top.z];
        float4 props = bvh_collider_props[tri.w];
        float clearance = pad + props.x;
        float3 a0 = bvh_previous_vertices[tri.x].xyz;
        float3 b0 = bvh_previous_vertices[tri.y].xyz;
        float3 c0 = bvh_previous_vertices[tri.z].xyz;
        float3 da = bvh_vertices[tri.x].xyz - a0;
        float3 db = bvh_vertices[tri.y].xyz - b0;
        float3 dc = bvh_vertices[tri.z].xyz - c0;
        float3 a = a0 + da * pose;
        float3 b = b0 + db * pose;
        float3 c = c0 + dc * pose;
        float3 bary;
        float3 offset = p - xpbd_closest_point_triangle(p, a, b, c, bary);
        float d2 = dot(offset, offset);
        if (d2 >= clearance * clearance) continue;

        float3 face = cross(b - a, c - a);
        float face_sq = dot(face, face);
        if (face_sq <= 0.0) continue;
        face *= rsqrt(face_sq);
        float distance = sqrt(d2);
        float3 normal = distance > 0.0 ? offset / distance : face;
        bool on_face = all(bary > float3(1e-4));
        uint component = bvh_component_masks[top.z];
        bool closed = (component & 1u) != 0u && (bvh_open_masks[top.z] & 128u) == 0u;
        float overlap = clearance - distance;
        bool crossing = false;
        if (on_face && closed) {
            float orientation = (component & 2u) != 0u ? -1.0 : 1.0;
            normal = face * orientation;
            distance = dot(offset, normal);
            if (distance < 0.0) {
                float3 old_a = a0 + da * from_pose;
                float3 old_b = b0 + db * from_pose;
                float3 old_c = c0 + dc * from_pose;
                crossing = dot(from - old_a, cross(old_b - old_a, old_c - old_a)) * orientation > 0.0;
            }
        } else if (on_face) {
            // A sweep that just crossed a two-sided face resolves to the
            // approach side using that face's pose at the start of the sweep.
            float3 old_a = a0 + da * from_pose;
            float3 old_face = cross(b0 + db * from_pose - old_a, c0 + dc * from_pose - old_a);
            float old_side = dot(from - old_a, old_face);
            float side = old_side == 0.0 ? dot(offset, face) : old_side;
            normal = side < 0.0 ? -face : face;
            distance = dot(offset, normal);
        }
        if ((best_crossing && !crossing) || (best_crossing == crossing && overlap <= best_overlap)) continue;
        best_overlap = overlap;
        best_crossing = crossing;
        contact.normal = normal;
        contact.velocity = (bary.x * da + bary.y * db + bary.z * dc) * fluid_params.inv_frame_dt;
        contact.friction = saturate(max(props.y, fluid_params.obstacle_friction));
        contact.depth = clearance - distance;
    }
    return contact.depth > 0.0;
}

float fluid_collider_start_pose() {
    return max(0.0, fluid_params.collider_pose - fluid_params.dt * fluid_params.inv_frame_dt);
}

float3 fluid_project_obstacles(float3 from, float3 target, float from_pose, float pose,
                               inout float3 projection_delta, inout FluidObstacleContact last_hit) {
    if (fluid_params.bvh_node_count == 0u) return fluid_box_project(target);
    float spacing = fluid_spacing();
    float step_max = max(0.20 * spacing, 0.45 * (fluid_params.particle_radius + fluid_params.obstacle_margin));
    // Match the legacy bounded particle sweep. Sampling an advancing mesh
    // pose also catches collisions with incoming animated geometry.
    uint sweeps = uint(clamp(ceil(length(target - from) / step_max), 1.0, 4.0));
    if (pose > from_pose) sweeps = 4u;
    float3 step = (target - from) / float(sweeps);
    float3 p = from;
    float previous_pose = from_pose;
    for (uint sweep = 1u; sweep <= sweeps; ++sweep) {
        float current_pose = lerp(from_pose, pose, float(sweep) / float(sweeps));
        float3 previous_p = p;
        p = fluid_box_project(p + step);
        for (uint projection = 0u; projection < 3u; ++projection) {
            FluidObstacleContact hit;
            if (!fluid_obstacle_contact(p, previous_p, current_pose, previous_pose, 0.0, hit)) break;
            float3 next = fluid_box_project(p + hit.normal * hit.depth);
            // Keep geometric depenetration out of the physical velocity.
            projection_delta += next - p;
            p = next;
            last_hit = hit;
        }
        previous_pose = current_pose;
    }
    return p;
}

void fluid_load_obstacle_contact(RWStructuredBuffer<float4> data, uint slot,
                                 out FluidObstacleContact contact, out float3 projection_delta) {
    contact = (FluidObstacleContact)0;
    projection_delta = float3(0.0);
    if (fluid_params.bvh_node_count == 0u) return;
    uint index = fluid_contact_index(slot);
    contact.normal = data[index].xyz;
    contact.friction = data[index].w;
    contact.velocity = data[index + 1u].xyz;
    projection_delta = data[index + 2u].xyz;
}

void fluid_store_obstacle_contact(RWStructuredBuffer<float4> data, uint slot,
                                  FluidObstacleContact contact, float3 projection_delta) {
    if (fluid_params.bvh_node_count == 0u) return;
    uint index = fluid_contact_index(slot);
    data[index] = float4(contact.normal, contact.friction);
    data[index + 1u] = float4(contact.velocity, 0.0);
    data[index + 2u] = float4(projection_delta, 0.0);
}
