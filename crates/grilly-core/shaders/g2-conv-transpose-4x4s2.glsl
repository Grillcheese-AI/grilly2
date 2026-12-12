#version 450
#extension GL_GOOGLE_include_directive : require
// A transposed convolution with a 4x4 kernel, stride 2, padding 1, no
// output padding, dilation or groups: every upsampling layer of a RIFE
// block. g2-conv2d-dgrad's result, computed from a patch.
//
// Each written pixel (iy, ix) reads two input rows and two input columns:
// rows oy = (iy + 1) / 2 and oy - 1 through kernel rows ky0 = (iy + 1) % 2
// and ky0 + 2, and the same along x. A workgroup writes 32 x 8 pixels of
// 32 channels; it loads the input patch they read, 18 x 6 values with a
// border, into shared memory once per eight input channels, and every tap
// reads it from there. Each invocation owns 4 pixels of one row, every
// other column so all four use the same kernel columns (each weight read
// serves four pixels), and 8 written channels.
//
// Summation order: input channel k, then ky, then kx, one fma a term, bias
// last: g2-conv2d-dgrad's order. A tap outside the input multiplies zero,
// and channels past K multiply zero by zero, so the result is
// g2-conv2d-dgrad's bit for bit.
//
// Geometry is the convolution's (g2-conv2d-dgrad's push block): (C, H, W)
// is the size written, (K, OH, OW) the size read. Bindings: gy, w, bias,
// dx. Workgroups: x = 32-column tiles, y = 8-row tiles, z = images *
// 32-channel tiles.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;

layout(std430, binding = 0) readonly buffer GY { float gy[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer DX { float dx[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
} p;

const uint TW = 32u;            // written columns per tile
const uint TH = 8u;             // written rows per tile
const uint TC = 32u;            // written channels per tile
const uint CC = 8u;             // input channels per chunk
const uint ROWS = TH / 2u + 2u; // input rows the tile reads
const uint COLS = TW / 2u + 2u; // input columns
const uint STRIDE = 19u;
const uint NT = 256u;

shared float tile_in[CC][ROWS][STRIDE];
shared vec4 wts[CC][16][TC / 4u];

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tz = gl_LocalInvocationID.z;
    uint tid = tx + 8u * ty + 64u * tz;

    uint ctiles = (p.C + TC - 1u) / TC;
    uint n = gl_WorkGroupID.z / ctiles;
    uint c0 = (gl_WorkGroupID.z % ctiles) * TC;
    uint ix0 = gl_WorkGroupID.x * TW;
    uint iy0 = gl_WorkGroupID.y * TH;
    // the patch starts one input row and column before the tile's first
    int oy_base = int(iy0 / 2u) - 1;
    int ox_base = int(ix0 / 2u) - 1;

    // this invocation's row: its two taps, first kernel row and patch row
    uint ky0 = (ty + 1u) & 1u;
    uint ly = ((ty + 1u) >> 1u) + 1u;
    // and its columns: ix0 + 8 grp + 2 j + phase for j = 0..3, all with
    // first kernel column kx0; pixel j reads patch columns base + j + 1
    // (through kx0) and base + j (through kx0 + 2)
    uint phase = tx & 1u;
    uint grp = tx >> 1u;
    uint kx0 = (phase + 1u) & 1u;
    uint base = 4u * grp + phase;

    vec4 acc[4][2];
    for (uint j = 0u; j < 4u; ++j) {
        acc[j][0] = vec4(0.0);
        acc[j][1] = vec4(0.0);
    }

    for (uint k0 = 0u; k0 < p.K; k0 += CC) {
        for (uint e = tid; e < CC * ROWS * COLS; e += NT) {
            uint kc = e / (ROWS * COLS);
            uint rest = e - kc * (ROWS * COLS);
            uint r = rest / COLS;
            uint col = rest - r * COLS;
            int oy = oy_base + int(r);
            int ox = ox_base + int(col);
            uint k = k0 + kc;
            float v = 0.0;
            if (k < p.K && oy >= 0 && oy < int(p.OH) && ox >= 0 && ox < int(p.OW))
                v = gy[((n * p.K + k) * p.OH + uint(oy)) * p.OW + uint(ox)];
            tile_in[kc][r][col] = v;
        }
        // weights w[k][c][ky][kx]: for each k, (c, tap) is contiguous
        for (uint e = tid; e < CC * TC * 16u; e += NT) {
            uint kc = e / (TC * 16u);
            uint rest = e - kc * (TC * 16u);
            uint cl = rest / 16u;
            uint tap = rest - cl * 16u;
            uint k = k0 + kc, c = c0 + cl;
            wts[kc][tap][cl >> 2u][cl & 3u] =
                (k < p.K && c < p.C) ? w[(k * p.C + c) * 16u + tap] : 0.0;
        }
        barrier();
        for (uint kc = 0u; kc < CC; ++kc) {
            for (uint a = 0u; a < 2u; ++a) {
                uint ky = ky0 + 2u * a;
                uint r = ly - a;
                float v[5];
                for (uint i = 0u; i < 5u; ++i) v[i] = tile_in[kc][r][base + i];
                for (uint b = 0u; b < 2u; ++b) {
                    uint tap = 4u * ky + kx0 + 2u * b;
                    vec4 w0 = wts[kc][tap][2u * tz];
                    vec4 w1 = wts[kc][tap][2u * tz + 1u];
                    for (uint j = 0u; j < 4u; ++j) {
                        float x = v[j + 1u - b];
                        acc[j][0] = fma(vec4(x), w0, acc[j][0]);
                        acc[j][1] = fma(vec4(x), w1, acc[j][1]);
                    }
                }
            }
        }
        barrier();
    }

    uint iy = iy0 + ty;
    if (iy >= p.H) return;
    for (uint h = 0u; h < 2u; ++h) {
        for (uint comp = 0u; comp < 4u; ++comp) {
            uint c = c0 + 8u * tz + 4u * h + comp;
            if (c >= p.C) continue;
            for (uint j = 0u; j < 4u; ++j) {
                uint ix = ix0 + 8u * grp + 2u * j + phase;
                if (ix >= p.W) continue;
                float v = acc[j][h][comp];
                if (p.has_bias != 0u) v += bias[c];
                dx[((n * p.C + c) * p.H + iy) * p.W + ix] = v;
            }
        }
    }
}
