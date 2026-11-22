// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "metal_apple_collider_msl.h"

#if defined(__APPLE__) && defined(__OBJC__)

static constexpr char apple_msl_contact_garments[] = R"MSL(
inline bool collider_is_strand(const device GarmentConfig& gp) {
    return as_type<uint>(gp.rest_volume) == 0xb3800000u;
}
)MSL";

static constexpr char apple_msl_contact_query[] = R"MSL(
struct ContactBvh {
    const device packed_float3* min_bounds;
    const device packed_float3* max_bounds;
    const device int* left;
    const device int* right;
    const device int* tri;
};

struct ColliderMesh {
    const device packed_int3* tris;
    const device packed_float3* pos;
    const device int* masks;
    const device int* raw_to_weld;
    const device int* adj;
    const device packed_float3* face_normals;
    const device packed_float3* weld_normals;
};

// Internal nodes carry ~payload; leaves carry a nonnegative triangle ID.
// See collider_bvh.h for the homogeneous tags and heterogeneous modulo-30 filter.
constant uint collider_bvh_homogeneous = 1u << 30;
constant uint collider_bvh_query_eligible = 1u << 29;
constant uint collider_bvh_non_solid = 1u << 28;
constant uint collider_bvh_solid = 1u << 27;
constant uint collider_bvh_cid_mask = (1u << 27) - 1u;
constant int collider_lining_vote = 1;
constant int collider_overflow_host = -2147483647 - 1;

inline float collider_aabb_dist_sq(const thread ContactBvh& bvh, int node, float3 p) {
    float3 d = max(float3(0.0f), max(float3(bvh.min_bounds[node]) - p, p - float3(bvh.max_bounds[node])));
    return dot(d, d);
}

struct ColliderPoint { float3 q, bary; };

inline ColliderPoint collider_closest_point(const thread ColliderMesh& mesh, int tri, float3 p) {
    int3 ids = int3(mesh.tris[tri]);
    float3 a = float3(mesh.pos[ids.x]), b = float3(mesh.pos[ids.y]), c = float3(mesh.pos[ids.z]);
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return {a, float3(1.0f, 0.0f, 0.0f)};

    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return {b, float3(0.0f, 1.0f, 0.0f)};

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        return {a + ab * v, float3(1.0f - v, v, 0.0f)};
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return {c, float3(0.0f, 0.0f, 1.0f)};

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        return {a + ac * w, float3(1.0f - w, 0.0f, w)};
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {b + (c - b) * w, float3(0.0f, 1.0f - w, w)};
    }

    float denom = 1.0f / (va + vb + vc + 1e-20f);
    float v = vb * denom, w = vc * denom;
    return {a + ab * v + ac * w, float3(1.0f - v - w, v, w)};
}

struct ColliderNormal { float3 face, pseudo, smooth; bool open; };

inline ColliderNormal collider_feature_normal(const thread ColliderMesh& mesh, int tri, int mask, float3 bary) {
    float3 nf = float3(mesh.face_normals[tri]);
    int3 ids = int3(mesh.tris[tri]);
    float3 n0 = float3(mesh.weld_normals[mesh.raw_to_weld[ids.x]]);
    float3 n1 = float3(mesh.weld_normals[mesh.raw_to_weld[ids.y]]);
    float3 n2 = float3(mesh.weld_normals[mesh.raw_to_weld[ids.z]]);
    float3 ns = collider_normalize_or(n0 * bary.x + n1 * bary.y + n2 * bary.z, nf);
    if (dot(ns, nf) < 0.0f) ns = nf;

    constexpr float eps = 1e-4f;
    if (bary.x >= 1.0f - eps) return {nf, n0, ns, (mask & 8) != 0};
    if (bary.y >= 1.0f - eps) return {nf, n1, ns, (mask & 16) != 0};
    if (bary.z >= 1.0f - eps) return {nf, n2, ns, (mask & 32) != 0};
    // Adjacency slots are AB, BC, CA, not the order of the barycentric axes.
    int edge = bary.z <= eps ? 0 : (bary.x <= eps ? 1 : (bary.y <= eps ? 2 : -1));
    if (edge < 0) return {nf, nf, ns, false};
    int adj = mesh.adj[3 * tri + edge];
    float3 pn = adj >= 0 ? collider_normalize_or(nf + float3(mesh.face_normals[adj]), nf) : nf;
    return {nf, pn, ns, (mask & (1 << edge)) != 0 || adj < 0};
}

inline int collider_source_offset(int nv, int solids) { return (4 + solids / 32) * nv; }
inline int collider_source_id(int id) { return id < 0 ? ~id : id; }
inline bool collider_strand_host(const device int* overflow, int nv, int i, int host, int cid, int solids) {
    if (cid < 0 || cid >= solids) return false;
    // Unsigned negation also handles the overflow-only INT_MIN marker.
    if (cid < 31) return ((0u - uint(host)) & (1u << uint(cid))) != 0u;
    int bit = cid - 31;
    return (uint(overflow[(bit / 32) * nv + i]) & (1u << uint(bit % 32))) != 0u;
}

struct NearestCollider { int tri; float d2; ColliderPoint point; };

inline NearestCollider collider_nearest(const thread ContactBvh& bvh, const thread ColliderMesh& mesh,
                                        float3 p, float radius, int cid, bool solid_only, float probe) {
    bool probing = probe > 0.0f && probe < radius;
    float max_d2 = radius * radius;
    NearestCollider best{-1, probing ? probe * probe : max_d2, {p, float3(1.0f, 0.0f, 0.0f)}};
    uint cid_bit = cid < 0 ? 0u : 1u << (cid % 30);

    int stack[64];
    int sp = 0;
    int next = collider_aabb_dist_sq(bvh, 0, p) <= best.d2 ? 0 : -1;
    while (next >= 0 || sp > 0) {
        int node;
        if (next >= 0) {
            node = next;
            next = -1;
        } else {
            node = stack[--sp];
            if (collider_aabb_dist_sq(bvh, node, p) > best.d2) continue;
        }
        int tri = bvh.tri[node];
        if (tri >= 0) {
            if (cid >= 0) {
                int mask = mesh.masks[tri];
                if ((mask >> 8) != cid || (solid_only && (mask & 192) != 0)) continue;
            }
            ColliderPoint pt = collider_closest_point(mesh, tri, p);
            float3 d = p - pt.q;
            float d2 = dot(d, d);
            if (d2 < best.d2 || (d2 == best.d2 && tri < best.tri)) best = {tri, d2, pt};
        } else {
            if (cid_bit != 0u) {
                uint payload = uint(~tri);
                if ((payload & collider_bvh_homogeneous) != 0u) {
                    if ((payload & collider_bvh_cid_mask) != uint(cid) ||
                        (payload & collider_bvh_query_eligible) == 0u ||
                        (solid_only && (payload & collider_bvh_solid) == 0u)) continue;
                } else if ((payload & cid_bit) == 0u) continue;
            }
            int l = bvh.left[node], r = bvh.right[node];
            float dl = collider_aabb_dist_sq(bvh, l, p), dr = collider_aabb_dist_sq(bvh, r, p);
            bool left_first = dl < dr;
            // Keep wide-query deferred stack pressure until a probe hit; a cap
            // ambiguity invalidates the probe and requests the original wide search.
            float admit_d2 = probing && best.tri < 0 ? max_d2 : best.d2;
            if ((left_first ? dr : dl) <= admit_d2 && sp < 63) stack[sp++] = left_first ? r : l;
            if (probing && sp == 63) {
                best.tri = -1;
                break;
            }
            if ((left_first ? dl : dr) <= best.d2 && sp < 63) next = left_first ? l : r;
        }
    }
    return best;
}

// Traversal only needs these keys and distances. Re-evaluate geometry for the
// surviving triangles rather than carrying eight closest points and barycentrics.
struct ColliderCandidate { int cid, margin_key, tri; float d2, gap; };
inline int collider_candidate_slot(const thread ColliderCandidate* slots, int n, int cid, int mq) {
    for (int s = 0; s < n; ++s) {
        if (slots[s].cid == cid && slots[s].margin_key == mq) return s;
    }
    return -1;
}
inline int collider_worst_slot(const thread ColliderCandidate* slots) {
    int worst = 0;
    for (int s = 1; s < 8; ++s) {
        if (slots[s].gap > slots[worst].gap) worst = s;
    }
    return worst;
}
)MSL";

static constexpr char apple_msl_init_cloth_side[] = R"MSL(
struct ClothSidePC {
    int num_verts, rc_slots, pass;
    float max_coll_margin;
    int num_coll_comps;
};

inline float collider_estimate_clearance(const thread ColliderMesh& mesh, int tri, const thread ColliderPoint& pt,
                                         float d2, float3 p, bool strand, float avg_e,
                                         float min_rc, float rc_pad, float fall_rc) {
    int mask = mesh.masks[tri];
    ColliderNormal normal = collider_feature_normal(mesh, tri, mask, pt.bary);
    float d = sqrt(d2);
    bool allow = normal.open || (mask & 128) != 0
        ? (strand || d > 0.10f * avg_e)
        : (strand ? dot(p - pt.q, normal.pseudo) >= 0.0f : dot(p - pt.q, normal.pseudo) > 0.065f * avg_e);
    return allow ? max(min_rc, d - rc_pad) : fall_rc;
}

kernel void xpbd_init_cloth_side(
    const device packed_float3* pos           [[buffer(0)]],
    const device packed_int3* coll_tris       [[buffer(1)]],
    const device int* raw_to_weld             [[buffer(2)]],
    const device int* coll_adj                [[buffer(3)]],
    const device int* coll_masks              [[buffer(4)]],
    const device packed_float3* coll_pos      [[buffer(5)]],
    const device packed_float3* face_normals  [[buffer(6)]],
    const device packed_float3* weld_normals  [[buffer(7)]],
    const device packed_float3* bvh_min       [[buffer(8)]],
    const device packed_float3* bvh_max       [[buffer(9)]],
    const device int* bvh_left                [[buffer(10)]],
    const device int* bvh_right               [[buffer(11)]],
    const device int* bvh_tri                 [[buffer(12)]],
    device int* components                    [[buffer(13)]],
    device float* rest_clearance              [[buffer(14)]],
    const device int* garment_id              [[buffer(15)]],
    const device GarmentConfig* garments      [[buffer(16)]],
    const device float* thick_mult            [[buffer(17)]],
    const device float2* coll_mat             [[buffer(18)]],
    constant ClothSidePC& pc                  [[buffer(30)]],
    uint tid                                  [[thread_position_in_grid]]) {
    int i = int(tid), nv = pc.num_verts;
    uint pass_code = uint(pc.pass);
    int op = int(pass_code & 3u), solids = int(pass_code >> 2);
    device int* overflow = components + 4 * nv;
    device int* source_ids = components + collider_source_offset(nv, solids);
    device int* votes = source_ids + pc.num_coll_comps;
    if (op == 0) {
        if (i < pc.rc_slots) {
            for (int cid = 0; cid < solids; ++cid) votes[i * solids + cid] = collider_lining_vote;
        }
        return;
    }
    if (i >= nv) return;
    const device GarmentConfig& gp = garments[garment_id[i]];
    bool strand = collider_is_strand(gp);
    if (op == 2) {
        if (strand) return;
        const device int* row = votes + components[i] * solids;
        uint lining_mask = 0u;
        bool has_host = false;
        for (int cid = 0; cid < solids; ++cid) {
            if ((row[cid] & collider_lining_vote) != 0) {
                has_host = true;
                if (cid < 31) lining_mask |= 1u << uint(cid);
            }
        }
        components[nv + i] = has_host ? 0 : 1;
        if (has_host) components[2 * nv + i] = solids > 31 ? collider_overflow_host : -int(lining_mask);
        return;
    }

    ContactBvh bvh{bvh_min, bvh_max, bvh_left, bvh_right, bvh_tri};
    ColliderMesh mesh{coll_tris, coll_pos, coll_masks, raw_to_weld, coll_adj, face_normals, weld_normals};
    bool rest_contacts = strand && gp.hard_pin_mode != 0;
    float thickness = gp.cloth_thickness * thick_mult[i];
    float avg_e = max(1e-5f, gp.avg_edge_length);
    float contact_scale = strand ? min(avg_e, max(1e-6f, thickness)) : avg_e;
    float min_rc = strand ? 1e-6f : 0.13f * avg_e;
    float rc_pad = 0.033f * contact_scale;
    float margin = gp.collision_margin;
    float max_raw_m = max(1e-6f, max(margin, pc.max_coll_margin) + thickness);
    float init_search = max(avg_e * 17.0f, max_raw_m + avg_e);
    float3 p = float3(pos[i]);
    NearestCollider nearest = collider_nearest(bvh, mesh, p, init_search, -1, false, 0.0f);
    float fall_rc = max(avg_e * 65.0f, max_raw_m * 4.0f);
    int n_rc = max(pc.rc_slots, 1);
    for (int s = 0; s < n_rc; ++s) rest_clearance[s * nv + i] = fall_rc;

    int best_inside_cid = -1;
    float best_inside_d2 = 1e30f;
    uint lining_mask = 0u;
    bool overflow_host = false;
    float strand_depth = min(1e-3f, max(2e-4f, 0.10f * avg_e));
    if (strand) {
        for (int w = 0; w < solids / 32; ++w) overflow[w * nv + i] = 0;
    }
    // Only side-classification pass 1 atomically clears the shared cloth votes.
    // The initializing/consuming dispatches use plain accesses with encoder barriers.
    device atomic_int* row = reinterpret_cast<device atomic_int*>(votes + components[i] * solids);
    if (solids > 0 && collider_aabb_dist_sq(bvh, 0, p) == 0.0f) {
        for (int cid = 0; cid < solids; ++cid) {
            bool closed = source_ids[cid] >= 0;
            if (rest_contacts && !closed) continue;
            bool can_host = strand && closed;
            NearestCollider hit = collider_nearest(bvh, mesh, p, 1e15f, cid, !can_host, 0.0f);
            bool deep_inside = false;
            if (hit.tri >= 0) {
                int mask = coll_masks[hit.tri];
                ColliderNormal normal = collider_feature_normal(mesh, hit.tri, mask, hit.point.bary);
                float signed_dist = dot(p - hit.point.q, normal.pseudo);
                if (!normal.open && signed_dist < 0.0f) {
                    if (can_host && signed_dist < -strand_depth) {
                        if (cid < 31) {
                            lining_mask |= 1u << uint(cid);
                        } else {
                            int bit = cid - 31, idx = (bit / 32) * nv + i;
                            overflow[idx] = int(uint(overflow[idx]) | (1u << uint(bit % 32)));
                            overflow_host = true;
                        }
                    } else if ((hit.d2 < best_inside_d2 || (hit.d2 == best_inside_d2 && best_inside_cid >= 0 &&
                               collider_source_id(source_ids[cid]) < collider_source_id(source_ids[best_inside_cid]))) &&
                               (!can_host || (mask & 192) == 0)) {
                        best_inside_d2 = hit.d2;
                        best_inside_cid = cid;
                    }
                    deep_inside = signed_dist < -0.20f * avg_e;
                }
            }
            if (!strand && !deep_inside) atomic_fetch_and_explicit(row + cid, ~collider_lining_vote, memory_order_relaxed);
        }
    } else if (!strand) {
        for (int cid = 0; cid < solids; ++cid) atomic_fetch_and_explicit(row + cid, ~collider_lining_vote, memory_order_relaxed);
    }
    int recovery_hint = best_inside_cid + 1;
    bool strand_lining = lining_mask != 0u || overflow_host;
    if (strand) components[nv + i] = strand_lining ? 0 : 1;
    int host = strand_lining ? (lining_mask != 0u ? -int(lining_mask) : collider_overflow_host) : recovery_hint;
    components[2 * nv + i] = host;
    if (strand_lining) components[3 * nv + i] = recovery_hint;
    if (nearest.tri < 0 || (strand_lining && pc.num_coll_comps == 1)) return;

    if (n_rc == 1 && pc.max_coll_margin <= 0.0f && !strand_lining) {
        rest_clearance[i] = collider_estimate_clearance(mesh, nearest.tri, nearest.point, nearest.d2, p,
                                                        strand, avg_e, min_rc, rc_pad, fall_rc);
        return;
    }

    float r_check = max_raw_m + rc_pad, r_check2 = r_check * r_check;
    ColliderCandidate slots[8];
    int n = 0, sp = 0, stack[64];
    if (collider_aabb_dist_sq(bvh, 0, p) <= r_check2) stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        if (collider_aabb_dist_sq(bvh, node, p) > r_check2) continue;
        int tri = bvh_tri[node];
        if (tri < 0) {
            // Rest clearance visits right before left, unlike nearest-first detection.
            int l = bvh_left[node], r = bvh_right[node];
            if (collider_aabb_dist_sq(bvh, l, p) <= r_check2 && sp < 63) stack[sp++] = l;
            if (collider_aabb_dist_sq(bvh, r, p) <= r_check2 && sp < 63) stack[sp++] = r;
            continue;
        }
        int cid = coll_masks[tri] >> 8;
        if (strand_lining && collider_strand_host(overflow, nv, i, host, cid, solids)) continue;
        float tri_m = coll_mat[tri].x;
        float raw_m = max(1e-6f, (tri_m >= 0.0f ? tri_m : margin) + thickness);
        float limit = raw_m + rc_pad;
        float3 d = p - collider_closest_point(mesh, tri, p).q;
        float d2 = dot(d, d);
        if (d2 >= limit * limit) continue;
        float gap = sqrt(d2) - raw_m;
        int mq = tri_m >= 0.0f ? int(tri_m * 10000.0f + 0.5f) : -1;
        int slot = collider_candidate_slot(slots, n, cid, mq);
        if (slot >= 0) {
            if (!(d2 < slots[slot].d2)) continue;
        } else if (n < 8) {
            slot = n++;
        } else {
            slot = collider_worst_slot(slots);
            if (!(gap < slots[slot].gap)) continue;
        }
        slots[slot] = {cid, mq, tri, d2, gap};
    }

    for (int k = 0; k < n; ++k) {
        ColliderCandidate candidate = slots[k];
        int dst = n_rc > 1 ? collider_source_id(source_ids[candidate.cid]) : 0;
        if (dst < 0 || dst >= n_rc) continue;
        ColliderPoint pt = collider_closest_point(mesh, candidate.tri, p);
        float rc = collider_estimate_clearance(mesh, candidate.tri, pt, candidate.d2, p,
                                               strand, avg_e, min_rc, rc_pad, fall_rc);
        int rc_idx = dst * nv + i;
        if (rc < rest_clearance[rc_idx]) rest_clearance[rc_idx] = rc;
    }
}
)MSL";

static constexpr char apple_msl_detect_contacts[] = R"MSL(
struct DetectContactsPC {
    int num_verts, has_collider_bvh, rc_slots;
    float dt, cloth_avg_edge, max_coll_margin;
    int num_coll_comps, num_solid_comps;
};

struct ContactClearance {
    const device int* source_ids;
    const device float* first;
    int nv, slot_count, num_components;
    float extra;
};

inline float collider_clearance(const thread ContactClearance& rc, int cid) {
    float base = 1e6f;
    if (rc.slot_count <= 1) {
        base = rc.first[0];
    } else if (cid >= 0 && cid < rc.num_components) {
        int slot = collider_source_id(rc.source_ids[cid]);
        if (slot < rc.slot_count) base = rc.first[slot * rc.nv];
    }
    return base + rc.extra;
}

inline bool collider_cloth_host(const device int* votes, int cloth_cid, int host, int cid, int solids) {
    if (host >= 0 || cid < 0 || cid >= solids) return false;
    if (host == collider_overflow_host) return (votes[cloth_cid * solids + cid] & collider_lining_vote) != 0;
    return cid < 31 && ((0u - uint(host)) & (1u << uint(cid))) != 0u;
}

inline NearestCollider collider_probe_solid(const thread ContactBvh& bvh, const thread ColliderMesh& mesh,
                                            float3 p, int cid, float radius) {
    NearestCollider hit = collider_nearest(bvh, mesh, p, 1e15f, cid, true, radius);
    if (hit.tri < 0 && radius < 1e15f) hit = collider_nearest(bvh, mesh, p, 1e15f, cid, true, 0.0f);
    return hit;
}

inline float3 collider_blend(const device packed_float3* field, int3 ids, float3 bary) {
    return float3(field[ids.x]) * bary.x + float3(field[ids.y]) * bary.y + float3(field[ids.z]) * bary.z;
}

inline void collider_transport_shortest_arc(float3 before, float3 after, thread float3& n) {
    float a2 = dot(before, before), b2 = dot(after, after);
    if (min(a2, b2) <= 1e-16f) return;
    float3 a = before * rsqrt(a2), b = after * rsqrt(b2);
    float c = dot(a, b);
    if (c < -0.999f) return;
    float3 axis = cross(a, b), first = cross(axis, n);
    n += first + cross(axis, first) / (1.0f + c);
}

struct RankedContact {
    float3 point, normal, velocity;
    float gap;
    int tri, code;
    bool inside;
};

inline bool collider_contact_beats(const thread RankedContact& cand, const thread RankedContact& best) {
    if (best.code == 0) return true;
    if (cand.inside != best.inside) return cand.inside;
    return cand.gap < best.gap - 1e-7f || (abs(cand.gap - best.gap) <= 1e-7f && cand.tri < best.tri);
}

inline void collider_store_contact(int i, const thread RankedContact& contact, device int* active,
                                   device packed_float3* point, device packed_float3* normal,
                                   device packed_float3* velocity) {
    active[i] = contact.code;
    if (contact.code == 0) return;
    point[i] = packed_float3(contact.point);
    normal[i] = packed_float3(contact.normal);
    velocity[i] = packed_float3(contact.velocity);
}

kernel void xpbd_detect_contacts(
    const device int* garment_id              [[buffer(0)]],
    const device GarmentConfig* garments      [[buffer(1)]],
    const device float* inv_mass_eff           [[buffer(2)]],
    const device float* thick_mult             [[buffer(3)]],
    const device packed_float3* pos            [[buffer(4)]],
    const device packed_float3* prev_pos       [[buffer(5)]],
    device int* components                     [[buffer(6)]],
    const device float* rest_clearance         [[buffer(7)]],
    const device packed_int3* coll_tris        [[buffer(8)]],
    const device int* raw_to_weld              [[buffer(9)]],
    const device int* coll_adj                 [[buffer(10)]],
    const device int* coll_masks               [[buffer(11)]],
    const device packed_float3* coll_prev_sub  [[buffer(12)]],
    const device packed_float3* coll_pos       [[buffer(13)]],
    const device packed_float3* coll_vel       [[buffer(14)]],
    const device packed_float3* face_normals   [[buffer(15)]],
    const device packed_float3* weld_normals   [[buffer(16)]],
    const device packed_float3* bvh_min        [[buffer(17)]],
    const device packed_float3* bvh_max        [[buffer(18)]],
    const device int* bvh_left                 [[buffer(19)]],
    const device int* bvh_right                [[buffer(20)]],
    const device int* bvh_tri                  [[buffer(21)]],
    device int* contact_active                 [[buffer(22)]],
    device packed_float3* contact_point        [[buffer(23)]],
    device packed_float3* contact_normal       [[buffer(24)]],
    device packed_float3* contact_vel          [[buffer(25)]],
    device float* contact_pushed               [[buffer(26)]],
    const device float2* coll_mat              [[buffer(27)]],
    constant DetectContactsPC& pc              [[buffer(30)]],
    uint tid                                    [[thread_position_in_grid]]) {
    int i = int(tid), nv = pc.num_verts;
    if (i >= nv) return;
    contact_pushed[i] = 0.0f;
    const device GarmentConfig& gp = garments[garment_id[i]];
    bool strand = collider_is_strand(gp);
    int host = components[2 * nv + i];
    bool strand_lining = strand && host < 0;
    int mode = pc.has_collider_bvh;
    if (mode == 0 || gp.enable_body_collision == 0 || inv_mass_eff[i] <= 0.0f ||
        (strand_lining && pc.num_coll_comps == 1)) {
        contact_active[i] = contact_active[nv + i] = 0;
        return;
    }

    ContactBvh bvh{bvh_min, bvh_max, bvh_left, bvh_right, bvh_tri};
    ColliderMesh mesh{coll_tris, coll_pos, coll_masks, raw_to_weld, coll_adj, face_normals, weld_normals};
    float3 p = float3(pos[i]), p_prev = float3(prev_pos[i]);
    float tm = thick_mult[i];
    float thickness = gp.cloth_thickness * tm;
    float avg_e = max(1e-5f, gp.avg_edge_length);
    float contact_scale = strand ? min(avg_e, max(1e-6f, thickness)) : avg_e;
    float solver_margin = max(1e-6f, gp.collision_margin + thickness);
    float move = length(p - p_prev);
    float lookahead = max(move, min(avg_e * 2.7f, max(avg_e, move * 2.0f + avg_e * 0.8f)));
    int solids = pc.num_solid_comps;
    const device int* overflow = components + 4 * nv;
    const device int* source_ids = components + collider_source_offset(nv, solids);
    ContactClearance rc{source_ids, rest_clearance + i, nv, pc.rc_slots, pc.num_coll_comps,
                        !strand && tm > 1.001f ? gp.cloth_thickness * (tm - 1.0f) : 0.0f};
    float first_margin = coll_mat[0].x;
    // The host selects mode 3 for any default/custom mix. Near-uniform
    // all-custom margins can still select mode 2, so load them per triangle.
    bool default_margins = mode != 3 && first_margin < 0.0f;
    bool rest_contacts = strand && gp.hard_pin_mode != 0;
    int recovery_idx = (strand_lining ? 3 : 2) * nv + i;
    int recovery_hint = strand_lining ? components[recovery_idx] : host;
    int next_inside = strand_lining ? 0 : min(0, host);
    float inside_d2 = 1e30f;

    ColliderCandidate slots[8];
    int n = 0, tracked_cid = -1;
    if (recovery_hint > 0 && recovery_hint <= solids && collider_aabb_dist_sq(bvh, 0, p) == 0.0f) {
        int cid = recovery_hint - 1;
        float radius = max(solver_margin * 2.5f + lookahead, avg_e * 4.0f);
        NearestCollider hit = collider_probe_solid(bvh, mesh, p, cid, radius);
        if (hit.tri >= 0) {
            tracked_cid = cid;
            slots[n++] = {-1, -2, hit.tri, hit.d2, -1e30f};
        }
    }
    if (mode == 1 && n == 0) {
        float raw = first_margin >= 0.0f ? max(1e-6f, first_margin + thickness) : solver_margin;
        float margin = min(raw, collider_clearance(rc, 0));
        float radius = first_margin >= 0.0f ? max(margin * 1.8f, margin + lookahead) : margin + lookahead;
        NearestCollider hit = collider_nearest(bvh, mesh, p, radius, -1, false, 0.0f);
        if (hit.tri >= 0) slots[n++] = {-1, -2, hit.tri, hit.d2, -1e30f};
    } else if (mode != 1) {
        float max_raw = max(1e-6f, max(gp.collision_margin, pc.max_coll_margin) + thickness);
        float global_radius = max(max_raw * 1.8f, max_raw + lookahead);
        float global_radius2 = global_radius * global_radius;
        bool tighten = mode == 2 && default_margins;
        // Each deferred entry retains its immutable node ID and AABB distance.
        uint2 stack[64];
        int sp = 0;
        float next_d2 = collider_aabb_dist_sq(bvh, 0, p);
        int next = next_d2 <= global_radius2 ? 0 : -1;
        while (next >= 0 || sp > 0) {
            int node = next;
            if (node < 0) {
                uint2 top = stack[--sp];
                node = int(top.x);
                next_d2 = as_type<float>(top.y);
            }
            next = -1;
            int tri = bvh_tri[node];
            int mask = tri >= 0 ? coll_masks[tri] : 0;
            uint payload = uint(~tri);
            int cid = tri >= 0 ? mask >> 8 : ((payload & collider_bvh_homogeneous) != 0u
                ? int(payload & collider_bvh_cid_mask) : -1);
            if (cid >= 0 && (cid == tracked_cid || (strand_lining && collider_strand_host(overflow, nv, i, host, cid, solids)))) continue;

            if (tri < 0) {
                constexpr uint surfaces = collider_bvh_solid | collider_bvh_non_solid;
                if (tighten && cid >= 0 && (payload & surfaces) != surfaces) {
                    int mq = (payload & collider_bvh_solid) != 0u ? -2 : -1;
                    int slot = collider_candidate_slot(slots, n, cid, mq);
                    // Test against the slot at visit time, not when the deferred
                    // node is pushed: a nearer subtree may replace the key.
                    if (slot >= 0 && next_d2 > slots[slot].d2) continue;
                }
                int l = bvh_left[node], r = bvh_right[node];
                float dl = collider_aabb_dist_sq(bvh, l, p), dr = collider_aabb_dist_sq(bvh, r, p);
                bool left_first = dl < dr;
                float far_d2 = left_first ? dr : dl;
                if (far_d2 <= global_radius2 && sp < 63) {
                    stack[sp++] = uint2(uint(left_first ? r : l), as_type<uint>(far_d2));
                }
                float near_d2 = left_first ? dl : dr;
                if (near_d2 <= global_radius2 && sp < 63) {
                    next = left_first ? l : r;
                    next_d2 = near_d2;
                }
                continue;
            }

            bool solid = (mask & 192) == 0;
            float tri_m = default_margins ? -1.0f : coll_mat[tri].x;
            float raw = tri_m >= 0.0f ? max(1e-6f, tri_m + thickness) : solver_margin;
            float margin = min(raw, collider_clearance(rc, cid));
            float radius = solid ? global_radius : max(margin * 1.8f, margin + lookahead);
            float3 d = p - collider_closest_point(mesh, tri, p).q;
            float d2 = dot(d, d);
            if (d2 >= radius * radius) continue;

            // Material regions cannot nominate a farther escape face on a solid.
            int mq = solid ? -2 : (tri_m >= 0.0f ? int(tri_m * 10000.0f + 0.5f) : -1);
            int slot = collider_candidate_slot(slots, n, cid, mq);
            if (slot >= 0 && !(d2 < slots[slot].d2 || (d2 == slots[slot].d2 && tri < slots[slot].tri))) continue;
            float gap = sqrt(d2) - margin;
            if (slot < 0) {
                if (n < 8) {
                    slot = n++;
                } else {
                    slot = collider_worst_slot(slots);
                    if (!(gap < slots[slot].gap)) continue;
                }
            }
            slots[slot] = {cid, mq, tri, d2, gap};
        }
    }

    RankedContact best0{}, best1{};
    for (int k = 0; k < n; ++k) {
        int tri = slots[k].tri;
        int mask = coll_masks[tri], cid = mask >> 8;
        float d2 = slots[k].d2, dist = sqrt(d2);
        ColliderPoint pt = collider_closest_point(mesh, tri, p);
        float3 d = p - pt.q;
        float2 mat = coll_mat[tri];
        float raw = mat.x >= 0.0f ? max(1e-6f, mat.x + thickness) : solver_margin;
        float margin = min(raw, collider_clearance(rc, cid));
        ColliderNormal normal = collider_feature_normal(mesh, tri, mask, pt.bary);
        int3 ids = int3(coll_tris[tri]);
        bool thin = (mask & 128) != 0;
        RankedContact cand;
        cand.tri = tri;
        cand.inside = false;

        if (normal.open || thin) {
            float rim = thin && mat.x < 0.0f ? min(margin, max(0.26f * contact_scale, margin * 0.55f)) : margin;
            if (!(dist < rim * 1.6f)) continue;
            float3 d_prev = p_prev - collider_blend(coll_prev_sub, ids, pt.bary);
            float prev_len = length(d_prev);
            float3 n_rim = dist > 0.005f * contact_scale ? d / dist : normal.smooth;
            if (prev_len > 0.005f * contact_scale && dot(n_rim, d_prev) < 0.0f) n_rim = d_prev / prev_len;
            float target = rim;
            if (rest_contacts) {
                target = min(target, dot(n_rim, d_prev));
                if (dot(n_rim, d) >= target) continue;
            }
            cand.gap = strand ? dot(n_rim, d) - target : dist - rim;
            cand.point = pt.q - n_rim * (solver_margin - target);
            cand.normal = n_rim;
        } else {
            float signed_dist = dot(d, normal.pseudo);
            float shift = solver_margin - margin;
            if (rest_contacts && source_ids[cid] < 0) {
                if (signed_dist >= margin) continue;
                float3 a = float3(coll_prev_sub[ids.x]), b = float3(coll_prev_sub[ids.y]), c = float3(coll_prev_sub[ids.z]);
                float3 prev_q = a * pt.bary.x + b * pt.bary.y + c * pt.bary.z;
                float3 prev_n = normal.pseudo;
                collider_transport_shortest_arc(normal.face, collider_normalize_or(cross(b - a, c - a), normal.face), prev_n);
                float target = min(margin, dot(p_prev - prev_q, prev_n));
                if (signed_dist >= target) continue;
                cand.gap = signed_dist - target;
                cand.normal = normal.pseudo;
                cand.point = pt.q - cand.normal * (solver_margin - target);
            } else if (signed_dist >= 0.0f) {
                if (!(dist < margin * 1.8f)) continue;
                float3 n_out = dist > 1e-6f ? d / dist : normal.smooth;
                if (dot(n_out, normal.pseudo) < 0.1f) n_out = normal.smooth;
                cand.gap = dist - margin;
                cand.point = pt.q - n_out * shift;
                cand.normal = n_out;
            } else {
                if ((mask & 64) != 0 || (!strand && components[nv + i] <= 0 &&
                    collider_cloth_host(source_ids + pc.num_coll_comps, components[i], host, cid, solids))) continue;
                if ((strand || host >= 0) && d2 < inside_d2) {
                    next_inside = cid + 1;
                    inside_d2 = d2;
                }
                cand.inside = true;
                cand.gap = dist;
                cand.normal = dot(normal.smooth, normal.pseudo) > 0.0f && dot(d, normal.smooth) < 0.5f * (margin + signed_dist)
                    ? normal.smooth : normal.pseudo;
                cand.point = pt.q - cand.normal * shift;
                cand.velocity = collider_blend(coll_vel, ids, pt.bary);
                float3 p_safe = p_prev + cand.velocity * pc.dt;
                float3 back = p_safe - p;
                if (dot(back, normal.pseudo) < -1e-5f * contact_scale && dot(back, back) > max(d2, 0.16f * contact_scale * contact_scale)) {
                    float radius = length(p_safe - pt.q) * 1.05f + solver_margin;
                    NearestCollider hit = collider_probe_solid(bvh, mesh, p_safe, cid, radius);
                    if (hit.tri >= 0) {
                        ColliderNormal safe_n = collider_feature_normal(mesh, hit.tri, coll_masks[hit.tri], hit.point.bary);
                        if (dot(p_safe - hit.point.q, safe_n.pseudo) >= 0.0f) {
                            cand.normal = back / length(back);
                            cand.point = p_safe - cand.normal * solver_margin;
                        }
                    }
                }
            }
        }

        if (!cand.inside) cand.velocity = collider_blend(coll_vel, ids, pt.bary);
        float f = mat.y;
        float base_friction = gp.body_friction;
        cand.code = f < 0.0f ? 1 : 2 + int(rint(clamp(base_friction <= 0.0f || f <= 0.0f
            ? 0.0f : sqrt(base_friction * f), 0.0f, 10.0f) * 65536.0f));
        if (collider_contact_beats(cand, best0)) {
            if (best0.code > 0 && dot(cand.normal, best0.normal) < 0.70f) {
                best1 = best0;
            } else if (best1.code > 0 && dot(cand.normal, best1.normal) >= 0.70f) {
                best1.code = 0;
            }
            best0 = cand;
        } else if (dot(cand.normal, best0.normal) < 0.70f && collider_contact_beats(cand, best1)) {
            best1 = cand;
        }
    }

    components[recovery_idx] = next_inside;
    collider_store_contact(i, best0, contact_active, contact_point, contact_normal, contact_vel);
    collider_store_contact(nv + i, best1, contact_active, contact_point, contact_normal, contact_vel);
}
)MSL";

static constexpr char apple_msl_solve_contacts[] = R"MSL(
struct SolveContactsPC { int num_verts; float dt, max_push_iter; };

kernel void xpbd_solve_contacts(
    const device int* garment_id              [[buffer(0)]],
    const device GarmentConfig* garments      [[buffer(1)]],
    const device float* inv_mass_eff           [[buffer(2)]],
    const device float* thick_mult             [[buffer(3)]],
    const device float* fric_mult              [[buffer(4)]],
    const device packed_float3* prev_pos       [[buffer(5)]],
    const device int* contact_active           [[buffer(6)]],
    const device packed_float3* contact_point  [[buffer(7)]],
    const device packed_float3* contact_normal [[buffer(8)]],
    const device packed_float3* contact_vel    [[buffer(9)]],
    device float* contact_pushed               [[buffer(10)]],
    device packed_float3* pos                  [[buffer(11)]],
    constant SolveContactsPC& pc               [[buffer(30)]],
    uint i                                      [[thread_position_in_grid]]) {
    if (i >= uint(pc.num_verts) || inv_mass_eff[i] <= 0.0f) return;
    const device GarmentConfig& gp = garments[garment_id[i]];
    int code = gp.enable_body_collision != 0 ? contact_active[i] : 0;
    if (code <= 0 && gp.enable_ground == 0) return;

    float3 p = float3(pos[i]), prev = float3(prev_pos[i]);
    float margin = max(1e-6f, gp.collision_margin + gp.cloth_thickness * thick_mult[i]);
    float fm = fric_mult[i];
    float pushed = contact_pushed[i];
    if (code > 0) {
        bool rest_contacts = collider_is_strand(gp) && gp.hard_pin_mode != 0;
        uint cidx = i;
        for (int slot = 0; slot < 2; ++slot) {
            float3 q = float3(contact_point[cidx]), n = float3(contact_normal[cidx]);
            float dist = dot(p - q, n);
            if (dist < margin) {
                float limit = rest_contacts ? max(0.0f, 0.08f * gp.avg_edge_length - pushed) : pc.max_push_iter;
                float pen = min(limit, margin - dist);
                p += n * pen;
                pushed += pen;

                float base_friction = code == 1 ? gp.body_friction : float(code - 2) * (1.0f / 65536.0f);
                float friction = base_friction * fm;
                if (friction > 0.0f) {
                    float3 dx = (p - prev) - float3(contact_vel[cidx]) * pc.dt;
                    float3 tangent = dx - n * dot(dx, n);
                    float len = length(tangent);
                    if (len > 1e-8f) p -= tangent * min(1.0f, (friction * pen) / len);
                }
            }
            if (slot == 0) {
                cidx += pc.num_verts;
                code = contact_active[cidx];
                if (code <= 0) break;
            }
        }
    }
    if (gp.enable_ground != 0) {
        float min_z = gp.ground_z + margin;
        if (p.z < min_z) {
            float pen = min(pc.max_push_iter, min_z - p.z);
            p.z += pen;
            pushed += pen;
            float friction = gp.ground_friction * fm;
            if (friction > 0.0f) {
                float2 dx = p.xy - prev.xy;
                float len = length(dx);
                if (len > 1e-8f) p.xy -= dx * min(1.0f, (friction * pen) / len);
            }
        }
    }
    contact_pushed[i] = pushed;
    pos[i] = packed_float3(p);
}
)MSL";

inline constexpr auto g_apple_msl_init_cloth_side = apple_msl_source(
    apple_msl_collider_common, apple_msl_garment_layout, apple_msl_contact_garments,
    apple_msl_contact_query, apple_msl_init_cloth_side);
inline constexpr auto g_apple_msl_detect_contacts = apple_msl_source(
    apple_msl_collider_common, apple_msl_garment_layout, apple_msl_contact_garments,
    apple_msl_contact_query, apple_msl_detect_contacts);
inline constexpr auto g_apple_msl_solve_contacts = apple_msl_source(
    apple_msl_collider_common, apple_msl_garment_layout, apple_msl_contact_garments, apple_msl_solve_contacts);

#endif
