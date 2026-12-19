#version 450
#extension GL_GOOGLE_include_directive : require
// How much of a BGRA8 screen frame is black: counts the sampled pixels
// whose red, green and blue are all at most `level` (out of 255).
//
// Protected video comes back black from screen capture, so a captured
// frame that is mostly black is either such video or a black scene;
// either way there is nothing to generate. Every `step`-th pixel of every
// `step`-th row is sampled.
//
// One invocation per sample; each workgroup counts its own in shared
// memory and adds that once to the total (integer atomics: the count is
// exact and does not depend on the order). Bindings: words, count (one
// uint, zero on entry). Push: {W, H, pitch, step, level}.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer S { uint px[]; };
layout(std430, binding = 1) buffer C { uint count; };

layout(push_constant) uniform P { uint W, H, pitch, step, level; } p;

shared uint local_count;

void main() {
    if (gl_LocalInvocationIndex == 0u) local_count = 0u;
    barrier();
    uint sw = (p.W + p.step - 1u) / p.step;
    uint sh = (p.H + p.step - 1u) / p.step;
    uint i = flat_index();
    if (i < sw * sh) {
        uint x = (i % sw) * p.step, y = (i / sw) * p.step;
        uint v = px[y * p.pitch + x];
        uint brightest = max(max(v & 255u, (v >> 8u) & 255u), (v >> 16u) & 255u);
        if (brightest <= p.level) atomicAdd(local_count, 1u);
    }
    barrier();
    if (gl_LocalInvocationIndex == 0u && local_count > 0u) atomicAdd(count, local_count);
}
