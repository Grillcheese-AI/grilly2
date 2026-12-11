// The body of the tiled transposed-convolution kernels (a convolution's
// input gradient, g2-conv2d-dgrad's result). Not compiled alone: each
// g2-conv2d-dgrad-tiled*.glsl defines TILE_M and TILE_K and includes this.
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
//   dx[m, c] = sum over r of A[m, r] * B[r, c],   r = (jy, jx, k),
// with A gathered from gy (zero outside it) and B from the weight, tiled
// exactly as g2-conv2d-tiled.inc tiles a convolution: 16x16 workgroups,
// TILE_M pixels by TILE_K channels, chunks of 16 along r.
//
// At stride 2 with a 4x4 kernel each class has 2x2 taps, a quarter of the
// kernel: the taps that miss are never visited at all.
//
// Summation order: ky, then kx, then k, one fma per term, bias last: the
// order of g2-conv2d-dgrad, which skips a tap outside gy where this
// multiplies by zero. The two agree bit for bit on finite inputs.
//
// Workgroups: x = pixel tiles of the class, y = (group, channel tile).
// Bindings: gy, w, bias, dx. Push: g2-conv2d-dgrad's, then {py, px}.

layout(local_size_x = 16, local_size_y = 16) in;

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

const uint TM = uint(TILE_M);
const uint TK = uint(TILE_K);
const uint TR = 16u;
const uint PI = TM / 16u;
const uint KJ = TK / 16u;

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
    uint R = nky * nkx * kg;

    // the pixel this invocation gathers for A
    uint ap = tid % TM;
    uint am = m0 + ap;
    bool a_in = am < M;
    uint an = a_in ? am / planeA : 0u;
    uint aq = am - an * planeA;
    int ay = int(aq / WA + qy);
    int ax = int(aq % WA + qx);
    uint gbase = (an * p.K + g * kg) * p.OH;

    float acc[PI][KJ];
    for (uint i = 0u; i < PI; ++i)
        for (uint j = 0u; j < KJ; ++j) acc[i][j] = 0.0;

    for (uint r0 = 0u; r0 < R; r0 += TR) {
        for (uint q = 0u; q < PI; ++q) {
            uint rr = tid / TM + (256u / TM) * q;
            uint r = r0 + rr;
            float v = 0.0;
            if (a_in && r < R) {
                uint t = r / kg;
                uint kk = r - t * kg;
                uint jy = t / nkx;
                uint jx = t - jy * nkx;
                int oy = ay - int(jy);
                int ox = ax - int(jx);
                if (oy >= 0 && oy < int(p.OH) && ox >= 0 && ox < int(p.OW))
                    v = gy[(gbase + kk * p.OH + uint(oy)) * p.OW + uint(ox)];
            }
            As[rr][ap] = v;
        }
        for (uint q = 0u; q < KJ; ++q) {
            uint e = tid + 256u * q;
            uint rr = e % TR;
            uint cc = e / TR;
            uint r = r0 + rr;
            uint c = c0 + cc;
            float v = 0.0;
            if (c < cend && r < R) {
                uint t = r / kg;
                uint kk = r - t * kg;
                uint jy = t / nkx;
                uint jx = t - jy * nkx;
                uint ky = ky0 + p.SH * jy;
                uint kx = kx0 + p.SW * jx;
                v = w[(((g * kg + kk) * cg + (c - g * cg)) * p.KH + ky) * p.KW + kx];
            }
            Bs[rr][cc] = v;
        }
        barrier();
        for (uint rr = 0u; rr < TR; ++rr) {
            float a[PI], b[KJ];
            for (uint i = 0u; i < PI; ++i) a[i] = As[rr][tx + 16u * i];
            for (uint j = 0u; j < KJ; ++j) b[j] = Bs[rr][ty + 16u * j];
            for (uint i = 0u; i < PI; ++i)
                for (uint j = 0u; j < KJ; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier();
    }

    for (uint j = 0u; j < KJ; ++j) {
        uint c = c0 + ty + 16u * j;
        if (c >= cend) continue;
        float bc = p.has_bias != 0u ? bias[c] : 0.0;
        for (uint i = 0u; i < PI; ++i) {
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
