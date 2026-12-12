#version 450
#extension GL_GOOGLE_include_directive : require
// A screen frame, as Windows hands it over, to a planar RGB tensor.
//
// The source is BGRA8, one little-endian word per pixel (B in the low
// byte), `pitch` words to a row: a mapped Direct3D texture's rows are
// often longer than the image. The result is (3, OH, OW) float32 with
// OH >= H and OW >= W: the image in the top-left corner and zeros below
// and to the right, which is the padding a network with a size multiple
// wants, so no separate pad pass is needed.
//
// A byte v becomes float(v) * (1/255 rounded to float32): one correctly
// rounded multiply, so every device gives the same 256 values, and 255
// gives exactly 1.0.
//
// One invocation per output pixel, writing three channels. Bindings:
// words, out. Push: {W, H, pitch, OW, OH}.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer S { uint px[]; };
layout(std430, binding = 1) writeonly buffer O { float o[]; };

layout(push_constant) uniform P { uint W, H, pitch, OW, OH; } p;

const float INV255 = 0.003921568859368563;

void main() {
    uint i = flat_index();
    uint area = p.OW * p.OH;
    if (i >= area) return;
    uint x = i % p.OW, y = i / p.OW;
    vec3 rgb = vec3(0.0);
    if (x < p.W && y < p.H) {
        uint v = px[y * p.pitch + x];
        precise float r = float((v >> 16u) & 255u) * INV255;
        precise float g = float((v >> 8u) & 255u) * INV255;
        precise float b = float(v & 255u) * INV255;
        rgb = vec3(r, g, b);
    }
    o[i] = rgb.r;
    o[area + i] = rgb.g;
    o[2u * area + i] = rgb.b;
}
