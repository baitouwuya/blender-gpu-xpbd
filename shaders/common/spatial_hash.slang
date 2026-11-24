// Multi-level AABB spatial hash helpers for cloth V-T/E-T, cross-garment and
// future Fluid<->Cloth broadphase queries.

struct XpbdHashLevel {
    float cell_size;
    float inv_cell_size;
    uint table_mask;
    uint reserved;
};

uint xpbd_hash_cell(int3 cell, uint level, uint table_mask) {
    uint h = uint(cell.x) * 73856093u;
    h ^= uint(cell.y) * 19349663u;
    h ^= uint(cell.z) * 83492791u;
    h ^= level * 2654435761u;
    return h & table_mask;
}

int3 xpbd_hash_coord(float3 p, float inv_cell_size) {
    return int3(floor(p * inv_cell_size));
}

uint xpbd_hash_key(float3 p, XpbdHashLevel level, uint level_index) {
    return xpbd_hash_cell(xpbd_hash_coord(p, level.inv_cell_size), level_index, level.table_mask);
}

bool xpbd_aabb_overlaps(float3 a_min, float3 a_max, float3 b_min, float3 b_max) {
    return all(a_min <= b_max) && all(b_min <= a_max);
}

uint xpbd_hash_level_for_extent(float extent, float base_cell, uint level_count) {
    uint level = 0u;
    float cell = max(1e-6, base_cell);
    while (level + 1u < level_count && extent > cell * 4.0) {
        cell *= 2.0;
        level += 1u;
    }
    return level;
}

uint xpbd_hash_level_mask(uint base_mask, uint level) {
    return max(1u, base_mask >> min(level, 5u));
}
