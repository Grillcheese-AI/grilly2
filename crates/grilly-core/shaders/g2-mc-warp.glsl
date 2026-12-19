#version 450
#extension GL_GOOGLE_include_directive : require
// The frame at time t in [0, 1] between A and B, from the symmetric vector
// field of g2-mc-search (each block's d; motion A -> B is 2d).
//
// Per pixel p, the vector is bilinear between block centres, then
//   a = A(p - t * 2d),  b = B(p + (1 - t) * 2d)   (bilinear, edge-clamped)
//   out = a + t * (b - a)
// unless the two disagree by more than `occlusion` (summed over RGB): then
// the pixel is covered in one frame and uncovered in the other, and it
// takes the frame nearer in time. Interpolation is written as
// lo + f * (hi - lo), so equal neighbours and integer positions give
// their input exactly. One invocation per pixel.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer A { float fa[]; };
layout(std430, binding = 1) readonly buffer B { float fb[]; };
layout(std430, binding = 2) readonly buffer V { int vec_in[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };
layout(push_constant) uniform P {
    uint W; uint H; uint bw; uint nbx; uint nby; uint a_off; uint b_off; float t; float occlusion;
} p;

vec2 field(int bx, int by) {
    uint b = uint(clamp(by, 0, int(p.nby) - 1)) * p.nbx + uint(clamp(bx, 0, int(p.nbx) - 1));
    return vec2(float(vec_in[2u * b]), float(vec_in[2u * b + 1u]));
}

vec3 texel(bool from_a, int x, int y) {
    uint n = p.W * p.H;
    uint i = uint(clamp(y, 0, int(p.H) - 1)) * p.W + uint(clamp(x, 0, int(p.W) - 1));
    if (from_a) { i += p.a_off; return vec3(fa[i], fa[n + i], fa[2u * n + i]); }
    i += p.b_off;
    return vec3(fb[i], fb[n + i], fb[2u * n + i]);
}

vec3 bilinear(bool from_a, vec2 q) {
    vec2 f0 = floor(q);
    vec2 f = q - f0;
    int x = int(f0.x), y = int(f0.y);
    vec3 top = texel(from_a, x, y), bot = texel(from_a, x, y + 1);
    if (f.x != 0.0) {
        top = top + f.x * (texel(from_a, x + 1, y) - top);
        bot = bot + f.x * (texel(from_a, x + 1, y + 1) - bot);
    }
    return f.y != 0.0 ? top + f.y * (bot - top) : top;
}

void main() {
    uint i = flat_index();
    if (i >= p.W * p.H) return;
    int x = int(i % p.W), y = int(i / p.W);

    vec2 g = (vec2(float(x), float(y)) + 0.5) / float(p.bw) - 0.5;
    vec2 g0 = floor(g);
    vec2 w = clamp(g - g0, 0.0, 1.0);
    int gx = int(g0.x), gy = int(g0.y);
    vec2 v00 = field(gx, gy), v10 = field(gx + 1, gy), v01 = field(gx, gy + 1), v11 = field(gx + 1, gy + 1);
    vec2 top = v00 + w.x * (v10 - v00), bot = v01 + w.x * (v11 - v01);
    vec2 m = 2.0 * (top + w.y * (bot - top));

    vec2 q = vec2(float(x), float(y));
    vec3 a = bilinear(true, q - p.t * m);
    vec3 b = bilinear(false, q + (1.0 - p.t) * m);
    vec3 diff = abs(a - b);
    vec3 c = (diff.x + diff.y + diff.z) > p.occlusion ? (p.t < 0.5 ? a : b) : a + p.t * (b - a);

    uint n = p.W * p.H;
    o[i] = c.x;
    o[n + i] = c.y;
    o[2u * n + i] = c.z;
}
