#version 450
#extension GL_GOOGLE_include_directive : require
// Planar RGB float (3, H, W) back to 4:2:0 YUV: NV12 (8-bit) or P010
// (10-bit in the top of 16), as packed little-endian 32-bit words, one
// plane per launch (`plane` 0 = luma, 1 = interleaved chroma).
//
// One invocation per output word, so no two invocations write one word:
// a word holds four 8-bit samples or two 16-bit ones. Samples past the end
// of the plane are written as 0.
//
//   Y  = kr R + kg G + kb B,  code = roundEven(Y * y_mul + y_add)
//   Cb = (B - Y) * cb_div,    Cr   = (R - Y) * cr_div,
//   code = roundEven(C * c_mul + c_add)
// each code clamped to [0, max_code] and shifted left by `shift` (6 for
// P010). Chroma is taken from the mean RGB of the pixel's 2x2 block, the
// counterpart of the nearest-block read in g2-yuv420-to-rgb. roundEven is
// numpy's rint, so a float64 reference can round the same way.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer I { float rgb[]; };
layout(std430, binding = 1) writeonly buffer O { uint ow[]; };
layout(push_constant) uniform P {
    uint W; uint H; uint wide; uint shift; uint plane; uint words; uint rgb_off; uint max_code;
    float kr; float kg; float kb; float cb_div; float cr_div;
    float y_mul; float y_add; float c_mul; float c_add;
} p;

vec3 pixel(uint x, uint y) {
    uint n = p.W * p.H, i = p.rgb_off + y * p.W + x;
    return vec3(rgb[i], rgb[n + i], rgb[2u * n + i]);
}

uint code_of(float v, float mul, float add) {
    float c = clamp(roundEven(v * mul + add), 0.0, float(p.max_code));
    return uint(c) << p.shift;
}

uint sample_code(uint s) {
    if (p.plane == 0u) {
        vec3 c = pixel(s % p.W, s / p.W);
        return code_of(p.kr * c.r + p.kg * c.g + p.kb * c.b, p.y_mul, p.y_add);
    }
    uint pair = s >> 1u, half_w = p.W >> 1u;
    uint bx = (pair % half_w) * 2u, by = (pair / half_w) * 2u;
    vec3 c = (pixel(bx, by) + pixel(bx + 1u, by) + pixel(bx, by + 1u) + pixel(bx + 1u, by + 1u)) * 0.25;
    float Y = p.kr * c.r + p.kg * c.g + p.kb * c.b;
    float C = (s & 1u) == 0u ? (c.b - Y) * p.cb_div : (c.r - Y) * p.cr_div;
    return code_of(C, p.c_mul, p.c_add);
}

void main() {
    uint w = flat_index();
    if (w >= p.words) return;
    uint samples = p.plane == 0u ? p.W * p.H : p.W * p.H / 2u;
    uint per = p.wide != 0u ? 2u : 4u, bits = p.wide != 0u ? 16u : 8u;
    uint word = 0u;
    for (uint k = 0u; k < per; ++k) {
        uint s = w * per + k;
        if (s < samples) word |= sample_code(s) << (k * bits);
    }
    ow[w] = word;
}
