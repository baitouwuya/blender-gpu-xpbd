// SPDX-License-Identifier: GPL-2.0-or-later
// Shared counting-sort grid contract for Fluid, Cloth/Hair broadphase and future Granular.
#pragma once

#include "pools.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace xpbd::core {

struct CountingSortGridConfig {
    float cell_size = 0.02f;
    uint32_t table_size = 1024u;
    uint32_t level_count = 1u;
};

class CountingSortGrid {
public:
    CountingSortGridConfig config{};
    std::vector<uint32_t> keys;
    std::vector<uint32_t> indices;
    std::vector<Float4> sorted_positions;
    std::vector<Float4> sorted_velocities;
    std::vector<uint32_t> bucket_offsets;
    std::vector<uint32_t> bucket_counts;

    static uint32_t hash_cell(int32_t x, int32_t y, int32_t z, uint32_t level, uint32_t mask) {
        const uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                           static_cast<uint32_t>(y) * 19349663u ^
                           static_cast<uint32_t>(z) * 83492791u ^
                           level * 2654435761u;
        return h & mask;
    }

    static uint32_t key_for_position(const Float4& p, const CountingSortGridConfig& cfg) {
        const float cell = std::max(1e-6f, cfg.cell_size);
        const int32_t x = static_cast<int32_t>(std::floor(p.x / cell));
        const int32_t y = static_cast<int32_t>(std::floor(p.y / cell));
        const int32_t z = static_cast<int32_t>(std::floor(p.z / cell));
        const uint32_t mask = std::max(1u, cfg.table_size) - 1u;
        return hash_cell(x, y, z, 0u, mask);
    }

    void sort(const std::vector<Float4>& positions, const std::vector<Float4>& velocities) {
        const uint32_t table = std::max(1u, config.table_size);
        keys.resize(positions.size());
        indices.resize(positions.size());
        bucket_counts.assign(table, 0u);
        for (uint32_t i = 0; i < positions.size(); ++i) {
            keys[i] = key_for_position(positions[i], config);
            indices[i] = i;
            bucket_counts[keys[i]] += 1u;
        }
        bucket_offsets.assign(table + 1u, 0u);
        for (uint32_t i = 0; i < table; ++i) bucket_offsets[i + 1u] = bucket_offsets[i] + bucket_counts[i];
        std::vector<uint32_t> write = bucket_offsets;
        std::vector<uint32_t> order(positions.size());
        for (uint32_t i = 0; i < positions.size(); ++i) order[write[keys[i]]++] = i;
        sorted_positions.resize(positions.size());
        sorted_velocities.resize(positions.size());
        for (uint32_t dst = 0; dst < order.size(); ++dst) {
            const uint32_t src = order[dst];
            sorted_positions[dst] = positions[src];
            sorted_velocities[dst] = src < velocities.size() ? velocities[src] : Float4{};
        }
    }

    bool validate_permutation(const std::vector<Float4>& positions) const {
        if (sorted_positions.size() != positions.size()) return false;
        std::vector<uint8_t> seen(positions.size(), 0u);
        for (const Float4& p : sorted_positions) {
            bool found = false;
            for (size_t i = 0; i < positions.size(); ++i) {
                if (!seen[i] && p.x == positions[i].x && p.y == positions[i].y && p.z == positions[i].z && p.w == positions[i].w) {
                    seen[i] = 1u;
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }
};

} // namespace xpbd::core
