#version 450
#extension GL_GOOGLE_include_directive : require
// The gradient of g2-conv2d with respect to its weight:
//
//   dw[k, c, ky, kx] = sum over n, oy, ox of
//       gy[n, k, oy, ox] * x[n, g*Cg + c, oy*SH - PH + ky*DH, ox*SW - PW + kx*DW]
//
// (out-of-range x samples are zero). Push block and geometry: g2-conv2d's.
//
// Each weight element sums over every output position, which is a long
// reduction for few elements (a 64x64x3x3 weight has 36,864 elements and
// a 960x540 frame has 518,400 positions). So one workgroup of 64 per
// weight element: each invocation sums a strided slice of the positions,
// neighbouring invocations reading neighbouring ox, then a fixed tree in
// shared memory. No atomics; deterministic.
//
// Launched flat over (weight elements * 64) invocations, so the workgroup
// index is flat_index() / 64 and large weights stay within dispatch limits.

layout(local_size_x = 64) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer GY { float gy[]; };
layout(std430, binding = 2) writeonly buffer DW { float dw[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
} p;

shared float part[64];

void main() {
    uint e = flat_index() / 64u;
    uint lane = gl_LocalInvocationID.x;
    uint cg = p.C / p.G;
    uint total = p.K * cg * p.KH * p.KW;
    // whole workgroups are in or out together, so the barriers below are
    // reached by all of a workgroup or none of it
    if (e >= total) return;

    uint kx = e % p.KW;
    uint t = e / p.KW;
    uint ky = t % p.KH;
    t /= p.KH;
    uint c = t % cg;
    uint k = t / cg;
    uint g = k / (p.K / p.G);
    uint xc = g * cg + c;

    uint plane = p.OH * p.OW;
    uint positions = p.N * plane;
    float acc = 0.0;
    for (uint r = lane; r < positions; r += 64u) {
        uint n = r / plane;
        uint q = r - n * plane;
        uint oy = q / p.OW;
        uint ox = q - oy * p.OW;
        int iy = int(oy * p.SH) - int(p.PH) + int(ky * p.DH);
        int ix = int(ox * p.SW) - int(p.PW) + int(kx * p.DW);
        if (iy < 0 || iy >= int(p.H) || ix < 0 || ix >= int(p.W)) continue;
        acc = fma(gy[(n * p.K + k) * plane + q],
                  x[((n * p.C + xc) * p.H + uint(iy)) * p.W + uint(ix)], acc);
    }
    part[lane] = acc;
    barrier();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) part[lane] += part[lane + s];
        barrier();
    }
    if (lane == 0u) dw[e] = part[0];
}
