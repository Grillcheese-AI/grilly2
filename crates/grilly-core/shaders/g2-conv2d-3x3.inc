// A 3x3 convolution, stride 1, padding 1, no dilation, no groups: the
// shape of most of a video network's layers, with g2-conv2d's result.
//
// The implicit GEMM (g2-conv2d-tiled.inc) gathers every input value once
// per tap: nine times, with an address computed each time. Here a
// workgroup loads an input patch, its TW x TH output pixels plus a
// one-pixel border, into shared memory once per eight input channels, and
// every tap reads it from there. Each invocation owns PX adjacent pixels
// of one row and KC output channels: per input channel and kernel row it
// reads PX + 2 patch values and 3 KC / 4 weight vectors and does 3 PX KC
// multiply-adds.
//
// The including file defines the tile: TW, TH, TK (output channels per
// workgroup), PX, KC and STRIDE, the patch's row stride, chosen so the
// invocations of a wave read different banks. local_size is
// (TW / PX, TH, TK / KC).
//
// Each output is summed over (c, ky, kx) in that order, one fma a term,
// then the epilogue: g2-conv2d's order. A tap in the padding multiplies
// zero, and channels past C multiply zero by zero, which leaves the sum
// unchanged, so the result is g2-conv2d's bit for bit.
//
// Epilogue, by `flags`, as g2-conv2d: bit 0 + bias[k], bit 1 * scale[k],
// bit 2 + residual, bit 3 leaky_relu with `slope`, each rounded on its own.
//
// Workgroups: x = TW-pixel column tiles, y = TH-row tiles, z = image *
// TK-channel tiles. Bindings and push block: g2-conv2d's.

layout(local_size_x = TW / PX, local_size_y = TH, local_size_z = TK / KC) in;

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };
layout(std430, binding = 4) readonly buffer Sc { float scale[]; };
layout(std430, binding = 5) readonly buffer Rs { float residual[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, flags;
    float slope;
} p;

const uint CC = 8u;             // input channels per chunk
const uint ROWS = TH + 2u;      // patch rows
const uint COLS = TW + 2u;      // patch columns
const uint NX = TW / PX;        // invocations across a row
const uint KV = KC / 4u;        // weight vectors per invocation
const uint NT = NX * TH * (TK / KC);

shared float tile_in[CC][ROWS][STRIDE];
shared vec4 wts[CC][9][TK / 4u];

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tz = gl_LocalInvocationID.z;
    uint tid = tx + NX * (ty + TH * tz);

    uint ktiles = (p.K + TK - 1u) / TK;
    uint n = gl_WorkGroupID.z / ktiles;
    uint k0 = (gl_WorkGroupID.z % ktiles) * TK;
    uint ox0 = gl_WorkGroupID.x * TW;
    uint oy0 = gl_WorkGroupID.y * TH;

    // acc[j][h]: pixel ox0 + PX tx + j, channels k0 + KC tz + 4 h .. + 3
    vec4 acc[PX][KV];
    for (uint j = 0u; j < PX; ++j)
        for (uint h = 0u; h < KV; ++h) acc[j][h] = vec4(0.0);

    for (uint c0 = 0u; c0 < p.C; c0 += CC) {
        // the patch: CC channels x ROWS x COLS, zeros outside the image
        for (uint e = tid; e < CC * ROWS * COLS; e += NT) {
            uint cc = e / (ROWS * COLS);
            uint rest = e - cc * (ROWS * COLS);
            uint py = rest / COLS;
            uint px = rest - py * COLS;
            int iy = int(oy0 + py) - 1;
            int ix = int(ox0 + px) - 1;
            uint c = c0 + cc;
            float v = 0.0;
            if (c < p.C && iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W))
                v = x[((n * p.C + c) * p.H + uint(iy)) * p.W + uint(ix)];
            tile_in[cc][py][px] = v;
        }
        // the weights: TK output channels x CC input channels x 9 taps,
        // read along (c, tap), which is contiguous for each output channel
        for (uint e = tid; e < TK * CC * 9u; e += NT) {
            uint kk = e / (CC * 9u);
            uint rest = e - kk * (CC * 9u);
            uint cc = rest / 9u;
            uint tap = rest - cc * 9u;
            uint k = k0 + kk, c = c0 + cc;
            wts[cc][tap][kk >> 2u][kk & 3u] =
                (k < p.K && c < p.C) ? w[(k * p.C + c) * 9u + tap] : 0.0;
        }
        barrier();
        for (uint cc = 0u; cc < CC; ++cc) {
            for (uint ky = 0u; ky < 3u; ++ky) {
                float row[PX + 2u];
                for (uint i = 0u; i < PX + 2u; ++i) row[i] = tile_in[cc][ty + ky][PX * tx + i];
                for (uint kx = 0u; kx < 3u; ++kx) {
                    vec4 wv[KV];
                    for (uint h = 0u; h < KV; ++h) wv[h] = wts[cc][3u * ky + kx][KV * tz + h];
                    for (uint j = 0u; j < PX; ++j)
                        for (uint h = 0u; h < KV; ++h)
                            acc[j][h] = fma(vec4(row[j + kx]), wv[h], acc[j][h]);
                }
            }
        }
        barrier();
    }

    bool has_bias = (p.flags & 1u) != 0u, has_scale = (p.flags & 2u) != 0u;
    bool has_res = (p.flags & 4u) != 0u, leaky = (p.flags & 8u) != 0u;
    uint oy = oy0 + ty;
    if (oy >= p.OH) return;
    for (uint h = 0u; h < KV; ++h) {
        for (uint comp = 0u; comp < 4u; ++comp) {
            uint k = k0 + KC * tz + 4u * h + comp;
            if (k >= p.K) continue;
            float bk = has_bias ? bias[k] : 0.0;
            float sk = has_scale ? scale[k] : 1.0;
            for (uint j = 0u; j < PX; ++j) {
                uint ox = ox0 + PX * tx + j;
                if (ox >= p.OW) continue;
                uint idx = ((n * p.K + k) * p.OH + oy) * p.OW + ox;
                precise float v = acc[j][h][comp];
                if (has_bias) v = v + bk;
                if (has_scale) v = v * sk;
                if (has_res) v = v + residual[idx];
                if (leaky) v = v > 0.0 ? v : v * p.slope;
                o[idx] = v;
            }
        }
    }
}
