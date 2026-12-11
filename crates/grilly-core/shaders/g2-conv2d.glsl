#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution, direct: torch's F.conv2d (cross-correlation, zero
// padding, stride, dilation, groups).
//
//   out[n, k, oy, ox] = bias[k] + sum over c, ky, kx of
//       x[n, g*Cg + c, oy*SH - PH + ky*DH, ox*SW - PW + kx*DW] * w[k, c, ky, kx]
//
// where g = k / Kg is k's group, Cg = C / G and Kg = K / G. Out-of-range
// input samples are zero (they are skipped).
//
// One invocation per output element. Neighbouring invocations differ in ox,
// so their x reads are neighbours and their w reads are the same address.
// There is no im2col: at a video model's sizes (64 channels, 3x3, a
// 960x540 frame) the unfolded matrix would be over a gigabyte.
//
// Summation order: c, then ky, then kx, with fma; bias added last. Fixed,
// so the result is deterministic. It is not torch's order, so the two
// agree within the bound of a dot product of length Cg*KH*KW.
//
// The same push block serves g2-conv2d-dgrad and g2-conv2d-wgrad, which
// share this geometry. `conv_transpose2d` runs this kernel as its
// input gradient.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;        // conv input
    uint K, OH, OW;         // conv output channels and size
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
} p;

void main() {
    uint i = flat_index();
    if (i >= p.N * p.K * p.OH * p.OW) return;
    uint ox = i % p.OW;
    uint t = i / p.OW;
    uint oy = t % p.OH;
    t /= p.OH;
    uint k = t % p.K;
    uint n = t / p.K;

    uint cg = p.C / p.G;
    uint g = k / (p.K / p.G);
    int iy0 = int(oy * p.SH) - int(p.PH);
    int ix0 = int(ox * p.SW) - int(p.PW);

    float acc = 0.0;
    for (uint c = 0u; c < cg; ++c) {
        uint xc = (n * p.C + g * cg + c) * p.H;
        uint wc = (k * cg + c) * p.KH;
        for (uint ky = 0u; ky < p.KH; ++ky) {
            int iy = iy0 + int(ky * p.DH);
            if (iy < 0 || iy >= int(p.H)) continue;
            uint xr = (xc + uint(iy)) * p.W;
            uint wr = (wc + ky) * p.KW;
            for (uint kx = 0u; kx < p.KW; ++kx) {
                int ix = ix0 + int(kx * p.DW);
                if (ix < 0 || ix >= int(p.W)) continue;
                acc = fma(x[xr + uint(ix)], w[wr + kx], acc);
            }
        }
    }
    if (p.has_bias != 0u) acc += bias[k];
    o[i] = acc;
}
