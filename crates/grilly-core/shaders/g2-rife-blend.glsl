#version 450
#extension GL_GOOGLE_include_directive : require
// RIFE's last step: both frames warped by the final flow and blended by
// the mask, written at the frame's own size (the network ran on a padded
// frame; the padding is never written).
//
//   m = sigmoid(mask)
//   out = warp(frame 0, flow[0:2]) * m + warp(frame 1, flow[2:4]) * (1 - m)
//
// With `still` > 0, a pixel that is the same in both frames and that both
// flows move by less than `still` pixels is copied from the frames
// instead: it is not moving, and warping it by a fraction of a pixel
// would only blur it. That is not the network as published (`still` = 0
// is), but a captured window is mostly such pixels, text and interface,
// and they must not shimmer between the frames shown as they are and the
// frames generated.
//
// One invocation per output pixel, writing three channels. Bindings:
// frame 0, frame 1, state, base_x, base_y, out (N, 3, oh, ow). Push: {N,
// H, W, oh, ow, ppx, ppy, still}; H and W are the padded size.

layout(local_size_x = 256) in;
#include "g2-common.glsl"
#include "g2-rife.inc"

layout(std430, binding = 0) readonly buffer I0 { float img0[]; };
layout(std430, binding = 1) readonly buffer I1 { float img1[]; };
layout(std430, binding = 2) readonly buffer St { float state[]; };
layout(std430, binding = 3) readonly buffer BX { float base_x[]; };
layout(std430, binding = 4) readonly buffer BY { float base_y[]; };
layout(std430, binding = 5) writeonly buffer O { float o[]; };

layout(push_constant) uniform P {
    uint N, H, W, oh, ow;
    float ppx, ppy, still;
} p;

RIFE_DEFINE_WARP(warp_img0, img0, p.H, p.W)
RIFE_DEFINE_WARP(warp_img1, img1, p.H, p.W)

void main() {
    uint idx = flat_index();
    uint oarea = p.oh * p.ow;
    if (idx >= p.N * oarea) return;
    uint n = idx / oarea;
    uint q = idx - n * oarea;
    uint y = q / p.ow, x = q % p.ow;

    uint area = p.H * p.W;
    uint at = n * 13u * area + y * p.W + x;
    if (p.still > 0.0) {
        uint px = y * p.W + x;
        float moved = max(max(abs(state[at]), abs(state[at + area])),
                          max(abs(state[at + 2u * area]), abs(state[at + 3u * area])));
        vec3 a = vec3(img0[n * 3u * area + px], img0[(n * 3u + 1u) * area + px], img0[(n * 3u + 2u) * area + px]);
        vec3 b = vec3(img1[n * 3u * area + px], img1[(n * 3u + 1u) * area + px], img1[(n * 3u + 2u) * area + px]);
        if (a == b && moved < p.still) {
            for (uint c = 0u; c < 3u; ++c) o[(n * 3u + c) * oarea + q] = a[c];
            return;
        }
    }
    float bx = base_x[x], by = base_y[y];
    RifeSample s0 = rife_sample(bx, by, state[at], state[at + area], p.ppx, p.ppy, p.W, p.H);
    RifeSample s1 = rife_sample(bx, by, state[at + 2u * area], state[at + 3u * area], p.ppx, p.ppy, p.W, p.H);
    float m = g2_unary(UN_SIGMOID, state[at + 4u * area], 0.0, 0.0);
    precise float rest = 1.0 - m;
    for (uint c = 0u; c < 3u; ++c) {
        precise float a = warp_img0(n * 3u + c, s0) * m;
        precise float b = warp_img1(n * 3u + c, s1) * rest;
        precise float v = a + b;
        o[(n * 3u + c) * oarea + q] = v;
    }
}
