#version 450
#extension GL_GOOGLE_include_directive : require
// A RIFE block's output folded into the running state.
//
// A block ends in a transposed convolution to 52 channels at half its
// resolution. The plain network then pixel-shuffles that to 13 channels,
// resizes them up to the frame, slices them into a flow update, a mask
// and features, scales the flow update and adds it to the flow: six
// full-resolution passes. This kernel does it in one, per frame pixel:
// find the pixel's bilinear taps in the block's grid, read each through
// the pixel-shuffle index, blend, and write the state in place:
//
//   state[0..3]  = state[0..3] + blend * flow_mul     (just blend * flow_mul for the first block)
//   state[4]     = blend                              (the mask)
//   state[5..12] = blend                              (features for the next block)
//
// A pixel reads and writes only its own state, so in place is safe.
//
// One invocation per frame pixel. Bindings: raw (N, 52, hs/2, ws/2),
// state (N, 13, H, W). Push: {N, H, W, hs, ws, first, scale, flow_mul}.

layout(local_size_x = 256) in;
#include "g2-common.glsl"
#include "g2-rife.inc"

layout(std430, binding = 0) readonly buffer R { float raw[]; };
layout(std430, binding = 1) buffer St { float state[]; };

layout(push_constant) uniform P {
    uint N, H, W, hs, ws, first;
    float scale, flow_mul;
} p;

// pixel_shuffle(2): shuffled[c, y, x] = raw[c * 4 + (y & 1) * 2 + (x & 1), y / 2, x / 2]
float shuffled(uint n, uint c, uint y, uint x) {
    uint plane = n * 52u + c * 4u + (y & 1u) * 2u + (x & 1u);
    return raw[(plane * (p.hs / 2u) + (y >> 1u)) * (p.ws / 2u) + (x >> 1u)];
}

void main() {
    uint idx = flat_index();
    uint area = p.H * p.W;
    if (idx >= p.N * area) return;
    uint n = idx / area;
    uint q = idx - n * area;

    uint y0, y1, x0, x1;
    float fy, fx;
    rife_axis(q / p.W, p.scale, p.hs, y0, y1, fy);
    rife_axis(q % p.W, p.scale, p.ws, x0, x1, fx);
    bool on_x = fx != 0.0, on_y = fy != 0.0;

    for (uint c = 0u; c < 13u; ++c) {
        float v00 = shuffled(n, c, y0, x0);
        float v01 = on_x ? shuffled(n, c, y0, x1) : 0.0;
        float v10 = on_y ? shuffled(n, c, y1, x0) : 0.0;
        float v11 = on_x && on_y ? shuffled(n, c, y1, x1) : 0.0;
        float v = rife_blend(v00, v01, v10, v11, fx, fy);
        uint at = (n * 13u + c) * area + q;
        if (c < 4u) {
            precise float d = v * p.flow_mul;
            if (p.first == 0u) {
                precise float sum = state[at] + d;
                d = sum;
            }
            v = d;
        }
        state[at] = v;
    }
}
