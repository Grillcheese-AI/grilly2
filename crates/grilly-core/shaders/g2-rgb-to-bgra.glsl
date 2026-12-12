#version 450
#extension GL_GOOGLE_include_directive : require
// A planar RGB tensor to a screen frame: the top-left W x H of a
// (3, IH, IW) float32 image as BGRA8, one little-endian word per pixel (B
// in the low byte, alpha 255), W words to a row.
//
// A value v becomes round(clamp(v, 0, 1) * 255), half to even. NaN counts
// as zero. Every byte survives the round trip through g2-bgra-to-rgb.
//
// One invocation per output pixel. Bindings: rgb, out words. Push: {W, H,
// IW, IH}.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer S { float rgb[]; };
layout(std430, binding = 1) writeonly buffer O { uint px[]; };

layout(push_constant) uniform P { uint W, H, IW, IH; } p;

uint code(float v) {
    v = v > 0.0 ? min(v, 1.0) : 0.0;        // NaN is not > 0
    precise float scaled = v * 255.0;
    return uint(roundEven(scaled));
}

void main() {
    uint i = flat_index();
    if (i >= p.W * p.H) return;
    uint x = i % p.W, y = i / p.W;
    uint area = p.IW * p.IH;
    uint at = y * p.IW + x;
    px[i] = code(rgb[2u * area + at]) | (code(rgb[area + at]) << 8u) | (code(rgb[at]) << 16u) | 0xFF000000u;
}
