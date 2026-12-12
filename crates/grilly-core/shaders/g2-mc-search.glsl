#version 450
#extension GL_GOOGLE_include_directive : require
// Block-matching motion search between two luma images A and B, by the
// sum of absolute differences over each block. Two modes:
//
//   symmetric (forward = 0): the d that best matches A at (p - d) with B at
//     (p + d), for a frame halfway between them. The motion from A to B is
//     2d, and the in-between frame has no holes: every block gets a vector.
//   forward (forward = 1): the m that best matches A at p with B at
//     (p + m). The coarse level uses it, because a total motion that is odd
//     at half resolution has no whole-pixel symmetric answer there; m at
//     half resolution is exactly d at full resolution.
//
// Candidates are c0 + (i, j) for i, j in [-radius, radius], where c0 is
// `init` scaled by `init_mul` (the coarse level's answer, doubled for the
// full level) or zero. Ties go to the smaller |d|, then the lower
// candidate index, so the result does not depend on thread timing.
// Samples outside the image clamp to its edge.
//
// One workgroup of 64 per block: the lanes split the candidates, then
// reduce to the best. Writes d (two int32 per block) and the best SAD per
// pixel.

layout(local_size_x = 64) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer A { float la[]; };
layout(std430, binding = 1) readonly buffer B { float lb[]; };
layout(std430, binding = 2) readonly buffer Init { int init[]; };
layout(std430, binding = 3) writeonly buffer V { int vec_out[]; };
layout(std430, binding = 4) writeonly buffer C { float cost[]; };
layout(push_constant) uniform P {
    uint W; uint H; uint bw; uint nbx; uint nby; uint radius; uint init_mul; uint forward;
} p;

shared float s_sad[64];
shared uint s_dist[64];
shared uint s_idx[64];

float at_a(int x, int y) { return la[uint(clamp(y, 0, int(p.H) - 1)) * p.W + uint(clamp(x, 0, int(p.W) - 1))]; }
float at_b(int x, int y) { return lb[uint(clamp(y, 0, int(p.H) - 1)) * p.W + uint(clamp(x, 0, int(p.W) - 1))]; }

bool better(float s, uint d, uint i, float bs, uint bd, uint bi) {
    if (s != bs) return s < bs;
    if (d != bd) return d < bd;
    return i < bi;
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint blk = flat_index() / 64u;          // uniform over the workgroup
    if (blk >= p.nbx * p.nby) return;
    int bx = int((blk % p.nbx) * p.bw), by = int((blk / p.nbx) * p.bw);
    ivec2 c0 = p.init_mul != 0u ? ivec2(init[2u * blk], init[2u * blk + 1u]) * int(p.init_mul) : ivec2(0);
    int r = int(p.radius), side = 2 * r + 1;
    uint cands = uint(side * side);

    float best = uintBitsToFloat(0x7f800000u);
    uint best_d = 0xffffffffu, best_i = 0xffffffffu;
    for (uint c = lane; c < cands; c += 64u) {
        ivec2 d = c0 + ivec2(int(c) % side - r, int(c) / side - r);
        float sad = 0.0;
        for (int v = 0; v < int(p.bw); ++v) {
            for (int u = 0; u < int(p.bw); ++u) {
                ivec2 da = p.forward != 0u ? ivec2(0) : d;
                sad += abs(at_a(bx + u - da.x, by + v - da.y) - at_b(bx + u + d.x, by + v + d.y));
            }
        }
        uint dist = uint(abs(d.x) + abs(d.y));
        if (better(sad, dist, c, best, best_d, best_i)) {
            best = sad; best_d = dist; best_i = c;
        }
    }
    s_sad[lane] = best; s_dist[lane] = best_d; s_idx[lane] = best_i;
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride && better(s_sad[lane + stride], s_dist[lane + stride], s_idx[lane + stride],
                                    s_sad[lane], s_dist[lane], s_idx[lane])) {
            s_sad[lane] = s_sad[lane + stride];
            s_dist[lane] = s_dist[lane + stride];
            s_idx[lane] = s_idx[lane + stride];
        }
        barrier();
    }
    if (lane == 0u) {
        int c = int(s_idx[0]);
        ivec2 d = c0 + ivec2(c % side - r, c / side - r);
        vec_out[2u * blk] = d.x;
        vec_out[2u * blk + 1u] = d.y;
        cost[blk] = s_sad[0] / float(p.bw * p.bw);
    }
}
