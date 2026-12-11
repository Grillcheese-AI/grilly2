#version 450
#extension GL_GOOGLE_include_directive : require
// A 3x3 median over a block vector field, each component on its own: an
// isolated wrong vector (a block that matched noise) takes its
// neighbours' value, and an edge between two motions stays sharp. Blocks
// past the field's edge repeat the edge. One invocation per block.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer I { int vin[]; };
layout(std430, binding = 1) writeonly buffer O { int vout[]; };
layout(push_constant) uniform P { uint nbx; uint nby; } p;

int median9(int v[9]) {
    for (int i = 1; i < 9; ++i) {
        int key = v[i], j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; --j; }
        v[j + 1] = key;
    }
    return v[4];
}

void main() {
    uint b = flat_index();
    if (b >= p.nbx * p.nby) return;
    int bx = int(b % p.nbx), by = int(b / p.nbx);
    for (uint comp = 0u; comp < 2u; ++comp) {
        int v[9];
        int k = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int x = clamp(bx + dx, 0, int(p.nbx) - 1), y = clamp(by + dy, 0, int(p.nby) - 1);
                v[k++] = vin[2u * (uint(y) * p.nbx + uint(x)) + comp];
            }
        }
        vout[2u * b + comp] = median9(v);
    }
}
