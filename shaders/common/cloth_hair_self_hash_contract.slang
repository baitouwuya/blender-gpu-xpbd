static const uint XPBD_PHASE_CLOTH = 1u;
static const uint XPBD_PHASE_HAIR = 2u;

struct ClothHairSelfHashParams {
    uint particle_count;
    uint table_mask;
    float inv_cell_size;
    uint reserved;
};

