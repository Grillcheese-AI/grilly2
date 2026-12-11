// The body of the tiled transposed-convolution kernels (a convolution's
// input gradient, g2-conv2d-dgrad's result). Not compiled alone: each
// g2-conv2d-dgrad-tiled*.glsl defines TILE_K, the written channels per
// tile (64, 32 or 16), and includes this.
//
//   dx[n, c, iy, ix] = bias[c] + sum over ky, kx, k of
//       gy[n, k, oy, ox] * w[k, c - g*Cg, ky, kx]
//
// over the taps with oy*SH - PH + ky == iy (likewise x): dilation 1 only.
// Which taps those are depends only on iy mod SH and ix mod SW. So the
// written pixels are split into SH*SW classes by that remainder, one
// launch per class (`py`, `px`), and within a class every pixel has the
// same taps: ky = ky0 + SH*jy with ky0 = (py + PH) mod SH, and then
// oy = a + qy - jy for the class's a-th row (qy = (py + PH - ky0) / SH).
// That makes a class an ordinary matrix product,
//   dx[m, c] = sum over r of A[m, r] * B[r, c],   r = (k, jy, jx),
// with A gathered from gy (zero outside it) and B from the weight, tiled
// exactly as g2-conv2d-tiled.inc tiles a convolution: tiles of 64 pixels
// by TILE_K channels, a 4 x 4 block per invocation, chunks of TILE_R
// along r.
//
// At stride 2 with a 4x4 kernel each class has 2x2 taps, a quarter of the
// kernel: the taps that miss are never visited at all.
//
// Summation order: k, then ky, then kx, one fma per term, bias last: the
// order of g2-conv2d-dgrad, which skips a tap outside gy where this
// multiplies by zero. The two agree bit for bit on finite inputs.
//
// Workgroups: x = pixel tiles of the class, y = (group, channel tile).
// Bindings: gy, w, bias, dx. Push: g2-conv2d-dgrad's, then {py, px}.

#ifndef TILE_R
#define TILE_R 16
#endif
layout(local_size_x = 16, local_size_y = TILE_K / 4) in;

layout(std430, binding = 0) readonly buffer GY { float gy[]; };
layout(std430, binding = 1) readonly buffer Wt { float w[]; };
layout(std430, binding = 2) readonly buffer B { float bias[]; };
layout(std430, binding = 3) writeonly buffer DX { float dx[]; };

layout(push_constant) uniform P {
    uint N, C, H, W;
    uint K, OH, OW;
    uint KH, KW, SH, SW, PH, PW, DH, DW;
    uint G, has_bias;
    uint py, px;
} p;

const uint TM = 64u;
const uint TK = uint(TILE_K);
const uint TR = uint(TILE_R);
const uint ROWS = TK / 4u;
const uint NT = 16u * ROWS;
const uint A_EACH = TR * TM / NT;
const uint A_STEP = NT / TM;
const uint B_EACH = TR * TK / NT;

shared float As[TR][TM];
shared float Bs[TR][TK];

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 16u + tx;

    uint cg = p.C / p.G;
    uint kg = p.K / p.G;
    uint ctiles = (cg + TK - 1u) / TK;
    uint g = gl_WorkGroupID.y / ctiles;
    uint c0 = g * cg + (gl_WorkGroupID.y % ctiles) * TK;
    uint cend = (g + 1u) * cg;
    uint m0 = gl_WorkGroupID.x * TM;

    // the class: its rows and columns, and its taps
    uint HA = (p.H - p.py + p.SH - 1u) / p.SH;
    uint WA = (p.W - p.px + p.SW - 1u) / p.SW;
    uint planeA = HA * WA;
    uint M = p.N * planeA;
    uint ky0 = (p.py + p.PH) % p.SH;
    uint kx0 = (p.px + p.PW) % p.SW;
    uint nky = p.KH > ky0 ? (p.KH - ky0 + p.SH - 1u) / p.SH : 0u;
    uint nkx = p.KW > kx0 ? (p.KW - kx0 + p.SW - 1u) / p.SW : 0u;
    uint qy = (p.py + p.PH - ky0) / p.SH;
    uint qx = (p.px + p.PW - kx0) / p.SW;
    uint ntaps = nky * nkx;
    uint R = ntaps * kg;

    // the pixel this invocation gathers for A
    uint ap = tid % TM;
    uint am = m0 + ap;
    bool a_in = am < M;
    uint an = a_in ? am / planeA : 0u;
    uint aq = am - an * planeA;
    int ay = int(aq / WA + qy);
    int ax = int(aq % WA + qx);
    uint gbase = (an * p.K + g * kg) * p.OH;
    // and the tap column it loads for B
    uint brr = tid % TR;

    float acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = 0.0;

    for (uint r0 = 0u; r0 < R; r0 += TR) {
        // r = (kk * nky + jy) * nkx + jx, decoded once and stepped (R > 0
        // here, so ntaps and nkx are too)
        uint rr = tid / TM;
        uint r = r0 + rr;
        uint kk = r / ntaps;
        uint t = r - kk * ntaps;
        uint jy = t / nkx;
        uint jx = t - jy * nkx;
        for (uint q = 0u; q < A_EACH; ++q) {
            float v = 0.0;
            if (a_in && kk < kg) {
                int oy = ay - int(jy);
                int ox = ax - int(jx);
                if (oy >= 0 && oy < int(p.OH) && ox >= 0 && ox < int(p.OW))
                    v = gy[(gbase + kk * p.OH + uint(oy)) * p.OW + uint(ox)];
            }
            As[rr][ap] = v;
            rr += A_STEP;
            jx += A_STEP;
            while (jx >= nkx) { jx -= nkx; ++jy; }
            while (jy >= nky) { jy -= nky; ++kk; }
        }
        // B: this invocation's tap column, for channels tid / TR, + NT / TR, ...
        uint rb = r0 + brr;
        uint kb = rb / ntaps;
        uint tb = rb - kb * ntaps;
        uint jyb = tb / nkx;
        uint jxb = tb - jyb * nkx;
        uint wb = ((g * kg + kb) * cg * p.KH + (ky0 + p.SH * jyb)) * p.KW + (kx0 + p.SW * jxb);
        for (uint q = 0u; q < B_EACH; ++q) {
            uint cc = (tid + NT * q) / TR;
            uint c = c0 + cc;
            Bs[brr][cc] = (c < cend && rb < R) ? w[wb + (c - g * cg) * p.KH * p.KW] : 0.0;
        }
        barrier();
        for (uint rr2 = 0u; rr2 < TR; ++rr2) {
            float a[4], b[4];
            for (uint i = 0u; i < 4u; ++i) a[i] = As[rr2][tx + 16u * i];
            for (uint j = 0u; j < 4u; ++j) b[j] = Bs[rr2][ty + ROWS * j];
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier();
    }

    for (uint j = 0u; j < 4u; ++j) {
        uint c = c0 + ty + ROWS * j;
        if (c >= cend) continue;
        float bc = p.has_bias != 0u ? bias[c] : 0.0;
        for (uint i = 0u; i < 4u; ++i) {
            uint m = m0 + tx + 16u * i;
            if (m >= M) continue;
            uint n = m / planeA;
            uint q = m - n * planeA;
            uint iy = p.py + p.SH * (q / WA);
            uint ix = p.px + p.SW * (q % WA);
            float v = acc[i][j];
            if (p.has_bias != 0u) v += bc;
            dx[((n * p.C + c) * p.H + iy) * p.W + ix] = v;
        }
    }
}
