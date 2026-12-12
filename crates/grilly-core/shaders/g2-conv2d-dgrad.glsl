#version 450
#extension GL_GOOGLE_include_directive : require
// The gradient of g2-conv2d with respect to its input, which is also
// torch's F.conv_transpose2d:
//
//   dx[n, c, iy, ix] = bias[c] + sum over k in c's group, ky, kx of
//       gy[n, k, oy, ox] * w[k, c - g*Cg, ky, kx]
//
// over the (oy, ox) with oy*SH - PH + ky*DH == iy (likewise x), inside
// the output. Push block and geometry: g2-conv2d's, with (C, H, W) the
// size written here and (K, OH, OW) the size read. `bias` (indexed by c)
// is only for conv_transpose2d; a conv2d input gradient has none.
//
// Gather form, one invocation per written element: no atomics, so the
// result is deterministic. A tap contributes only where the stride
// divides it; at stride 2 three of every four taps are skipped.
//
// Summation order: ky, then kx, then k, with fma; bias added last.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer GY { float gy[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer DX { float dx[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
} p;

void main() {
    uint i = flat_index();
    if (i >= p.N * p.C * p.H * p.W) return;
    uint ix = i % p.W;
    uint t = i / p.W;
    uint iy = t % p.H;
    t /= p.H;
    uint c = t % p.C;
    uint n = t / p.C;

    uint cg = p.C / p.G;
    uint kg = p.K / p.G;
    uint g = c / cg;
    uint cl = c - g * cg;

    // taps outermost: whether a tap lands on an output position depends
    // only on (ky, kx), so it is decided once, not once per channel
    float acc = 0.0;
    uint k_first = g * kg;
    for (uint ky = 0u; ky < p.KH; ++ky) {
        int ty = int(iy + p.PH) - int(ky * p.DH);
        if (ty < 0 || uint(ty) % p.SH != 0u) continue;
        uint oy = uint(ty) / p.SH;
        if (oy >= p.OH) continue;
        for (uint kx = 0u; kx < p.KW; ++kx) {
            int tx = int(ix + p.PW) - int(kx * p.DW);
            if (tx < 0 || uint(tx) % p.SW != 0u) continue;
            uint ox = uint(tx) / p.SW;
            if (ox >= p.OW) continue;
            uint gi = (n * p.K + k_first) * p.OH * p.OW + oy * p.OW + ox;
            uint wi = ((k_first * cg + cl) * p.KH + ky) * p.KW + kx;
            for (uint kk = 0u; kk < kg; ++kk)
                acc = fma(gy[gi + kk * p.OH * p.OW], w[wi + kk * cg * p.KH * p.KW], acc);
        }
    }
    if (p.has_bias != 0u) acc += bias[c];
    dx[i] = acc;
}
