#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM: g2-conv2d's result, tiled.
//
// Viewed as a matrix product, a convolution is
//   out[m, k] = sum over r of A[m, r] * B[r, k]
// with m an output pixel (n, oy, ox), k an output channel, and r a tap
// (c, ky, kx) of length R = Cg*KH*KW. B is the weight as stored
// (w[k*R + r]); A is the input gathered through the taps, the im2col
// matrix, which is never built: each tile of it is gathered straight into
// shared memory, zeros where a tap falls in the padding.
//
// One workgroup of 16x16 computes a 64-pixel x 64-channel tile, 16
// outputs per invocation: pixels tx + 16i and channels ty + 16j. That
// layout makes the stores coalesced (neighbouring tx, neighbouring
// pixels), the A reads from shared memory conflict-free, and the B reads
// broadcasts. The reduction walks r in chunks of 16; A and B chunks are
// 4 KB each.
//
// Each output is summed in r order, one fma per term, bias last: the same
// order as g2-conv2d. A tap in the padding is a multiply by zero here and
// skipped there, which leaves the sum unchanged, so the two kernels agree
// bit for bit on finite inputs.
//
// Workgroups: x = pixel tiles, y = (group, channel tile). Push block:
// g2-conv2d's.

layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
} p;

const uint TM = 64u;    // pixels per tile
const uint TK = 64u;    // channels per tile
const uint TR = 16u;    // taps per chunk

shared float As[TR][TM];
shared float Bs[TR][TK];

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 16u + tx;

    uint cg = p.C / p.G;
    uint kg = p.K / p.G;
    uint ktiles = (kg + TK - 1u) / TK;
    uint g = gl_WorkGroupID.y / ktiles;
    uint k0 = g * kg + (gl_WorkGroupID.y % ktiles) * TK;   // first channel of the tile
    uint kend = (g + 1u) * kg;                               // end of the group
    uint m0 = gl_WorkGroupID.x * TM;

    uint plane = p.OH * p.OW;
    uint M = p.N * plane;
    uint taps = p.KH * p.KW;
    uint R = cg * taps;

    // the pixel this invocation gathers for A, the same for every chunk
    uint ap = tid % TM;
    uint am = m0 + ap;
    bool a_in = am < M;
    uint an = a_in ? am / plane : 0u;
    uint aq = am - an * plane;
    int ay0 = int((aq / p.OW) * p.SH) - int(p.PH);
    int ax0 = int((aq % p.OW) * p.SW) - int(p.PW);
    uint xbase = (an * p.C + g * cg) * p.H;

    float acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = 0.0;

    for (uint r0 = 0u; r0 < R; r0 += TR) {
        // A chunk: 16 taps x 64 pixels; this invocation fills 4 taps of pixel ap
        for (uint q = 0u; q < 4u; ++q) {
            uint rr = tid / TM + 4u * q;
            uint r = r0 + rr;
            float v = 0.0;
            if (a_in && r < R) {
                uint c = r / taps;
                uint t = r - c * taps;
                uint ky = t / p.KW;
                uint kx = t - ky * p.KW;
                int iy = ay0 + int(ky * p.DH);
                int ix = ax0 + int(kx * p.DW);
                if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W))
                    v = x[(xbase + c * p.H + uint(iy)) * p.W + uint(ix)];
            }
            As[rr][ap] = v;
        }
        // B chunk: 16 taps x 64 channels, read along r (contiguous in w)
        for (uint q = 0u; q < 4u; ++q) {
            uint e = tid + 256u * q;
            uint rr = e % TR;
            uint kk = e / TR;
            uint r = r0 + rr;
            uint k = k0 + kk;
            Bs[rr][kk] = (k < kend && r < R) ? w[k * R + r] : 0.0;
        }
        barrier();
        for (uint rr = 0u; rr < TR; ++rr) {
            float a[4], b[4];
            for (uint i = 0u; i < 4u; ++i) a[i] = As[rr][tx + 16u * i];
            for (uint j = 0u; j < 4u; ++j) b[j] = Bs[rr][ty + 16u * j];
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier();
    }

    for (uint j = 0u; j < 4u; ++j) {
        uint k = k0 + ty + 16u * j;
        if (k >= kend) continue;
        bool hb = p.has_bias != 0u;
        float bk = hb ? bias[k] : 0.0;
        for (uint i = 0u; i < 4u; ++i) {
            uint m = m0 + tx + 16u * i;
            if (m >= M) continue;
            uint n = m / plane;
            uint q = m - n * plane;
            o[(n * p.K + k) * plane + q] = hb ? acc[i][j] + bk : acc[i][j];
        }
    }
}
