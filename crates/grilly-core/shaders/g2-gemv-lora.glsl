#version 450
#extension GL_GOOGLE_include_directive : require
// `out = x @ W^T (+ b) + scale * (u @ Bl^T)` for a few rows: `g2-gemv` with a
// low-rank term added in its epilogue, so a LoRA layer whose `u = x @ A^T` is
// already computed is one launch instead of four (the base product, `Bl`'s,
// the scale and the add). docs/decode.md, section 3.
//
// The base dot is `g2-gemv`'s, word for word: the same strided slice per
// thread, the same fixed tree. Then thread 0 adds the bias and the low-rank
// dot, summed serially over `rank` with fma from zero (as the tiled kernel
// sums a K of 16 or less), scaled and added with the unfused layer's
// roundings (`precise`: no contraction into one fma). So it is bit-identical
// to `linear(x, W, b) + linear(u, Bl) * scale` wherever that `linear(u, Bl)`
// runs the tiled kernel (always under gemv_by_shape, which never gives gemv
// a short input).

layout(local_size_x = 64) in;
#include "g2-common.glsl"

const uint THREADS = 64u;
/// Rows this kernel serves. Above it the tiled kernel has tiles to fill.
const uint MAX_M = 8u;

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer W { float wt[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) readonly buffer U { float u[]; };
layout(std430, binding = 4) readonly buffer L { float lb[]; };
layout(std430, binding = 5) writeonly buffer O { float o[]; };
layout(push_constant) uniform P { uint rows; uint k; uint n; uint has_bias; uint rank; float scale; } p;

shared float partial[THREADS * MAX_M];

void main() {
    uint col = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (col >= p.n) return;                 // uniform per workgroup
    uint tid = gl_LocalInvocationID.x;

    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; ++m) {
        acc[m] = 0.0;
    }
    uint row = col * p.k;
    for (uint e = tid; e < p.k; e += THREADS) {
        float weight = wt[row + e];         // coalesced: neighbours read neighbours
        for (uint m = 0u; m < MAX_M; ++m) {
            float v = m < p.rows ? x[m * p.k + e] : 0.0;
            acc[m] = fma(v, weight, acc[m]);
        }
    }
    for (uint m = 0u; m < MAX_M; ++m) {
        partial[tid * MAX_M + m] = acc[m];
    }
    barrier();
    for (uint stride = THREADS / 2u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            for (uint m = 0u; m < MAX_M; ++m) {
                partial[tid * MAX_M + m] += partial[(tid + stride) * MAX_M + m];
            }
        }
        barrier();
    }
    if (tid == 0u) {
        float b = p.has_bias != 0u ? bias[col] : 0.0;
        for (uint m = 0u; m < p.rows; ++m) {
            float low = 0.0;
            for (uint r = 0u; r < p.rank; ++r) {
                low = fma(u[m * p.rank + r], lb[col * p.rank + r], low);
            }
            precise float scaled = low * p.scale;  // rounded as the unfused layer rounds:
            precise float total = (partial[m] + b) + scaled;  // the product, then the add
            o[m * p.n + col] = total;
        }
    }
}
