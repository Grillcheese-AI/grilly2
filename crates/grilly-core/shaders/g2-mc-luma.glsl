#version 450
#extension GL_GOOGLE_include_directive : require
// Luma for motion search: BT.601 weights over a (3, H, W) RGB frame,
// averaged over `scale` x `scale` blocks (1: full resolution, 2: half, the
// coarse level of the search). Only matching uses it, so the weights need
// not be the video's own matrix. One invocation per output pixel.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer I { float rgb[]; };
layout(std430, binding = 1) writeonly buffer O { float o[]; };
layout(push_constant) uniform P { uint W; uint H; uint scale; uint off; } p;

void main() {
    uint w = p.W / p.scale, h = p.H / p.scale;
    uint i = flat_index();
    if (i >= w * h) return;
    uint x = i % w, y = i / w, n = p.W * p.H;
    float s = 0.0;
    for (uint dy = 0u; dy < p.scale; ++dy) {
        for (uint dx = 0u; dx < p.scale; ++dx) {
            uint j = p.off + (y * p.scale + dy) * p.W + x * p.scale + dx;
            s += 0.299 * rgb[j] + 0.587 * rgb[n + j] + 0.114 * rgb[2u * n + j];
        }
    }
    o[i] = s / float(p.scale * p.scale);
}
