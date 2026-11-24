// Reusable parallel counting-sort float4 packing contract.

uint xpbd_grid_hash(int3 cell, uint table_mask) {
    uint h = uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u ^ uint(cell.z) * 83492791u;
    return h & table_mask;
}

uint xpbd_grid_key(float4 position, float inv_cell_size, uint table_mask) {
    return xpbd_grid_hash(int3(floor(position.xyz * inv_cell_size)), table_mask);
}

uint xpbd_prefix_exclusive(uint value, uint inclusive_sum) {
    return inclusive_sum - value;
}

float4 xpbd_pack_sorted(float4 position, float4 velocity) {
    // Kept as a named primitive so Metal overrides can replace the packing
    // kernel without changing the shared buffer contract.
    return float4(position.xyz, velocity.w);
}
