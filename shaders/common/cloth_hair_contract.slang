// Explicit-scalar push constants shared by all Cloth/Hair Phase 1A kernels.
// Keep every field 4-byte aligned; no bare float3 is allowed here.

static const uint XPBD_HAIR_COMPLIANT_PIN = 16u;
static const uint XPBD_HAIR_AUTHORED_REST = 64u;
static const uint XPBD_HAIR_REST_CHORDS = 128u;

struct XpbdClothHairParams {
    uint particle_count;
    uint particle_offset;
    uint field_count;
    uint triangle_count;
    uint triangle_offset;
    uint constraint_offset;
    uint constraint_count;
    uint render_count;
    uint render_offset;
    uint flags;
    uint phase_mask;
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
    uint bvh_node_count;
};

[[vk::push_constant]] ConstantBuffer<XpbdClothHairParams> cloth_hair_params;
