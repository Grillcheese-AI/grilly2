#version 450
#extension GL_GOOGLE_include_directive : require
// The input of one RIFE block, straight from the full-resolution sources.
//
// The plain network builds it in about twenty passes: warp both frames
// and both feature maps by the current flow, concatenate them with the
// timestep, the mask and the previous block's features (24 channels at
// full resolution), resize that down to the block's resolution, resize
// the flow down too and scale it, and concatenate again. A resized pixel
// reads only the (at most four) full-resolution pixels its bilinear rule
// names. So this kernel computes, for each low-resolution pixel, the 24
// values at just those pixels and blends them, never forming the
// full-resolution tensors:
//
//   channels  0..2   frame 0 warped by flow[0:2]     14      the timestep
//             3..5   frame 1 warped by flow[2:4]     15      mask
//             6..9   features 0 warped by flow[0:2]  16..23  features
//            10..13  features 1 warped by flow[2:4]  24..27  flow / s
//
// The first block (`first`) has no flow yet: its 15 channels are the two
// frames, the two feature maps and the timestep, resized.
//
// A tap whose bilinear weight is zero is not computed (at a block
// working at full resolution that is three of every four). Its value
// enters the blend as zero, times zero.
//
// One invocation per low-resolution pixel, writing every channel.
// Bindings: frame 0, frame 1, features 0, features 1, state (flow 4,
// mask 1, features 8), base_x, base_y (the normalised pixel grid, as the
// network's warp holds it), out. Push: {N, H, W, hs, ws, first, scale,
// t, ppx, ppy, flow_mul}.

layout(local_size_x = 256) in;
#include "g2-common.glsl"
#include "g2-rife.inc"

layout(std430, binding = 0) readonly buffer I0 { float img0[]; };
layout(std430, binding = 1) readonly buffer I1 { float img1[]; };
layout(std430, binding = 2) readonly buffer F0 { float feat0[]; };
layout(std430, binding = 3) readonly buffer F1 { float feat1[]; };
layout(std430, binding = 4) readonly buffer St { float state[]; };
layout(std430, binding = 5) readonly buffer BX { float base_x[]; };
layout(std430, binding = 6) readonly buffer BY { float base_y[]; };
layout(std430, binding = 7) writeonly buffer O { float o[]; };

layout(push_constant) uniform P {
    uint N, H, W, hs, ws, first;
    float scale, t, ppx, ppy, flow_mul;
} p;

RIFE_DEFINE_WARP(warp_img0, img0, p.H, p.W)
RIFE_DEFINE_WARP(warp_img1, img1, p.H, p.W)
RIFE_DEFINE_WARP(warp_feat0, feat0, p.H, p.W)
RIFE_DEFINE_WARP(warp_feat1, feat1, p.H, p.W)

// the four taps: their pixel, whether they count, and where each flow sends them
uint tap_y[4], tap_x[4];
bool tap_on[4];
RifeSample tap_s0[4], tap_s1[4];

float state_at(uint plane, uint tap) {
    return tap_on[tap] ? state[(plane * p.H + tap_y[tap]) * p.W + tap_x[tap]] : 0.0;
}

void main() {
    uint idx = flat_index();
    uint area = p.hs * p.ws;
    if (idx >= p.N * area) return;
    uint n = idx / area;
    uint q = idx - n * area;

    uint y0, y1, x0, x1;
    float fy, fx;
    rife_axis(q / p.ws, p.scale, p.H, y0, y1, fy);
    rife_axis(q % p.ws, p.scale, p.W, x0, x1, fx);
    tap_y[0] = y0; tap_x[0] = x0; tap_on[0] = true;
    tap_y[1] = y0; tap_x[1] = x1; tap_on[1] = fx != 0.0;
    tap_y[2] = y1; tap_x[2] = x0; tap_on[2] = fy != 0.0;
    tap_y[3] = y1; tap_x[3] = x1; tap_on[3] = fx != 0.0 && fy != 0.0;

    bool first = p.first != 0u;
    uint cin = first ? 15u : 28u;
    uint obase = n * cin * area + q;
    float v[4];

    if (!first) {
        for (uint k = 0u; k < 4u; ++k) {
            if (!tap_on[k]) continue;
            uint at = tap_y[k] * p.W + tap_x[k];
            uint fl = n * 13u * p.H * p.W + at;
            uint plane = p.H * p.W;
            float bx = base_x[tap_x[k]], by = base_y[tap_y[k]];
            tap_s0[k] = rife_sample(bx, by, state[fl], state[fl + plane], p.ppx, p.ppy, p.W, p.H);
            tap_s1[k] = rife_sample(bx, by, state[fl + 2u * plane], state[fl + 3u * plane], p.ppx, p.ppy, p.W, p.H);
        }
    }

    // the frames (3 channels each) and the feature maps (4 each)
    for (uint c = 0u; c < 14u; ++c) {
        uint which = c < 3u ? 0u : c < 6u ? 1u : c < 10u ? 2u : 3u;
        uint ch = c - (which == 0u ? 0u : which == 1u ? 3u : which == 2u ? 6u : 10u);
        uint plane = n * (which < 2u ? 3u : 4u) + ch;
        for (uint k = 0u; k < 4u; ++k) {
            float r = 0.0;
            if (tap_on[k]) {
                if (first) {
                    uint at = (plane * p.H + tap_y[k]) * p.W + tap_x[k];
                    r = which == 0u ? img0[at] : which == 1u ? img1[at] : which == 2u ? feat0[at] : feat1[at];
                } else {
                    r = which == 0u ? warp_img0(plane, tap_s0[k])
                      : which == 1u ? warp_img1(plane, tap_s1[k])
                      : which == 2u ? warp_feat0(plane, tap_s0[k])
                      :               warp_feat1(plane, tap_s1[k]);
                }
            }
            v[k] = r;
        }
        o[obase + c * area] = rife_blend(v[0], v[1], v[2], v[3], fx, fy);
    }

    // the timestep: a constant plane, resized like the rest
    for (uint k = 0u; k < 4u; ++k) v[k] = tap_on[k] ? p.t : 0.0;
    o[obase + 14u * area] = rife_blend(v[0], v[1], v[2], v[3], fx, fy);
    if (first) return;

    // mask and features (state planes 4..12), then the flow (planes 0..3), scaled
    for (uint c = 0u; c < 9u; ++c) {
        for (uint k = 0u; k < 4u; ++k) v[k] = state_at(n * 13u + 4u + c, k);
        o[obase + (15u + c) * area] = rife_blend(v[0], v[1], v[2], v[3], fx, fy);
    }
    for (uint c = 0u; c < 4u; ++c) {
        for (uint k = 0u; k < 4u; ++k) v[k] = state_at(n * 13u + c, k);
        precise float f = rife_blend(v[0], v[1], v[2], v[3], fx, fy) * p.flow_mul;
        o[obase + (24u + c) * area] = f;
    }
}
