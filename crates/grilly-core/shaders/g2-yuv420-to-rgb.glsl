#version 450
#extension GL_GOOGLE_include_directive : require
// 4:2:0 YUV, as hardware video decoders emit it, to planar RGB float
// (3, H, W) in [0, 1] -- the layout an image model takes.
//
// Both planes arrive as packed 32-bit words, little-endian: 8-bit samples
// four to a word (NV12), 16-bit two to a word (P010, whose 10 significant
// bits sit at the top of each sample: `shift` = 6). The luma plane is W*H
// samples; the chroma plane interleaves U and V, one pair per 2x2 block of
// pixels, W/2 pairs to a row. Chroma is taken from the block a pixel is in
// (nearest, no filtering).
//
// The host folds the range (limited or full) and the matrix (BT.601, 709,
// 2020) into the push constants:
//   Y = (code - y_bias) * y_scale,  Cb/Cr = (code - c_bias) * c_scale
//   R = Y + r_cr Cr,  G = Y + g_cb Cb + g_cr Cr,  B = Y + b_cb Cb
// then clamps each to [0, 1]. One invocation per pixel.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer Yb { uint yw[]; };
layout(std430, binding = 1) readonly buffer Cb { uint cw[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
layout(push_constant) uniform P {
    uint W; uint H; uint wide; uint shift; uint y_off; uint c_off;
    float y_bias; float y_scale; float c_bias; float c_scale;
    float r_cr; float g_cb; float g_cr; float b_cb;
} p;

uint luma(uint index) {
    if (p.wide != 0u) return ((yw[p.y_off + (index >> 1u)] >> ((index & 1u) * 16u)) & 0xffffu) >> p.shift;
    return (yw[p.y_off + (index >> 2u)] >> ((index & 3u) * 8u)) & 0xffu;
}

uint chroma(uint index) {
    if (p.wide != 0u) return ((cw[p.c_off + (index >> 1u)] >> ((index & 1u) * 16u)) & 0xffffu) >> p.shift;
    return (cw[p.c_off + (index >> 2u)] >> ((index & 3u) * 8u)) & 0xffu;
}

void main() {
    uint i = flat_index();
    uint n = p.W * p.H;
    if (i >= n) return;
    uint x = i % p.W, y = i / p.W;
    uint pair = (y >> 1u) * (p.W >> 1u) + (x >> 1u);

    float Y = (float(luma(i)) - p.y_bias) * p.y_scale;
    float U = (float(chroma(2u * pair)) - p.c_bias) * p.c_scale;
    float V = (float(chroma(2u * pair + 1u)) - p.c_bias) * p.c_scale;

    o[i] = clamp(Y + p.r_cr * V, 0.0, 1.0);
    o[n + i] = clamp(Y + p.g_cb * U + p.g_cr * V, 0.0, 1.0);
    o[2u * n + i] = clamp(Y + p.b_cb * U, 0.0, 1.0);
}
