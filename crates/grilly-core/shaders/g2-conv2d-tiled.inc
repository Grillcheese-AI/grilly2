// The body of the tiled convolution kernels. Not compiled alone: each
// g2-conv2d-tiled*.glsl defines TILE_K, the channels per tile (64, 32 or
// 16), and includes this.
//
// Viewed as a matrix product, a convolution is
//   out[m, k] = sum over r of A[m, r] * B[r, k]
// with m an output pixel (n, oy, ox), k an output channel, and r a tap
// (c, ky, kx) of length R = Cg*KH*KW. B is the weight as stored
// (w[k*R + r]); A is the input gathered through the taps, the im2col
// matrix, which is never built: each tile of it is gathered straight into
// shared memory, zeros where a tap falls in the padding.
//
// One workgroup computes a tile of TM = 16 * TILE_PX pixels by TILE_K
// channels, 16 x TILE_K / 4 invocations. Each invocation owns TILE_PX
// pixels (groups of four adjacent ones, 64 apart) by four adjacent
// channels. Shared memory holds the tile's chunk as vec4s, so per tap an
// invocation reads TILE_PX / 4 + 1 vectors and does 4 * TILE_PX
// multiply-adds: 3 reads for 32 at TILE_PX = 8, where one scalar read per
// pixel and per channel took 8 for 16. Adjacent invocations own adjacent
// groups of pixels, so the stores are coalesced. The reduction walks r in
// chunks of TILE_R, the next one fetched into registers while the current
// one is multiplied out.
//
// The tile's width follows the layer: a layer with 16 output channels in
// a 64-channel tile would compute 48 columns of zeros. A narrower tile is
// a smaller workgroup.
//
// Each output is summed in r order, one fma per term, then the epilogue
// below: the same order as g2-conv2d. A tap in the padding is a multiply
// by zero here and skipped there, which leaves the sum unchanged, so the
// kernels agree bit for bit on finite inputs.
//
// Epilogue, by `flags`, in this order and each step rounded on its own
// (`precise`), so it equals the separate ops bit for bit:
//   bit 0: + bias[k]       bit 1: * scale[k]
//   bit 2: + residual      bit 3: leaky_relu with `slope`
//
// Workgroups: x = pixel tiles, y = (group, channel tile). Bindings: x, w,
// bias, out, scale, residual. Push block: g2-conv2d's.

#ifndef TILE_R
#define TILE_R 16
#endif
#ifndef TILE_PX
#define TILE_PX 4
#endif
layout(local_size_x = 16, local_size_y = TILE_K / 4) in;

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

const uint PX = uint(TILE_PX);          // pixels per invocation, a multiple of 4
const uint PQ = PX / 4u;                // groups of four of them
const uint TM = 16u * PX;               // pixels per tile
const uint TK = uint(TILE_K);           // channels per tile
const uint TR = uint(TILE_R);           // taps per chunk
const uint ROWS = TK / 4u;              // local_size_y
const uint NT = 16u * ROWS;             // invocations per workgroup
// every invocation gathers for one pixel of the tile: NT is a multiple of TM
const uint A_EACH = TR * TM / NT;       // A elements one invocation gathers per chunk
const uint A_STEP = NT / TM;            // and how far apart their taps are
const uint B_EACH = TR * TK / NT;       // B elements one invocation loads per chunk

shared vec4 As[TR][TM / 4u];
shared vec4 Bs[TR][TK / 4u];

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
    // (NT is a multiple of TM)
    uint ap = tid % TM;
    uint am = m0 + ap;
    bool a_in = am < M;
    uint an = a_in ? am / plane : 0u;
    uint aq = am - an * plane;
    int ay0 = int((aq / p.OW) * p.SH) - int(p.PH);
    int ax0 = int((aq % p.OW) * p.SW) - int(p.PW);
    uint xbase = (an * p.C + g * cg) * p.H;
    // and the tap column this invocation loads for B (NT is a multiple of TR)
    uint brr = tid % TR;

    // acc[i] holds pixel i's four channels
    vec4 acc[PX];
    for (uint i = 0u; i < PX; ++i) acc[i] = vec4(0.0);

    // The next chunk is fetched into registers while the current one is
    // multiplied out of shared memory, so the wait on global memory
    // overlaps the arithmetic instead of following it.
    float a_next[A_EACH];
    float b_next[B_EACH];

    // fetch chunk r0 into a_next / b_next
    #define FETCH(r0)                                                          \
    {                                                                         \
        uint r = (r0) + tid / TM;                                             \
        uint c = r / taps;                                                    \
        uint t = r - c * taps;                                                \
        uint ky = t / p.KW;                                                   \
        uint kx = t - ky * p.KW;                                              \
        for (uint q = 0u; q < A_EACH; ++q) {                                  \
            float v = 0.0;                                                    \
            if (a_in && c < cg) {                                             \
                int iy = ay0 + int(ky * p.DH);                                \
                int ix = ax0 + int(kx * p.DW);                                \
                if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W))    \
                    v = x[(xbase + c * p.H + uint(iy)) * p.W + uint(ix)];     \
            }                                                                 \
            a_next[q] = v;                                                    \
            kx += A_STEP;                                                     \
            while (kx >= p.KW) { kx -= p.KW; ++ky; }                          \
            while (ky >= p.KH) { ky -= p.KH; ++c; }                           \
        }                                                                     \
        uint rb = (r0) + brr;                                                 \
        for (uint q = 0u; q < B_EACH; ++q) {                                  \
            uint k = k0 + (tid + NT * q) / TR;                                \
            b_next[q] = (k < kend && rb < R) ? w[k * R + rb] : 0.0;           \
        }                                                                     \
    }

    // the fetched chunk into shared memory
    #define STORE()                                                           \
    {                                                                         \
        uint rr = tid / TM;                                                   \
        for (uint q = 0u; q < A_EACH; ++q) {                                  \
            As[rr][ap >> 2u][ap & 3u] = a_next[q];                            \
            rr += A_STEP;                                                     \
        }                                                                     \
        for (uint q = 0u; q < B_EACH; ++q) {                                  \
            uint kk = (tid + NT * q) / TR;                                    \
            Bs[brr][kk >> 2u][kk & 3u] = b_next[q];                           \
        }                                                                     \
    }

    if (R > 0u) {
        FETCH(0u)
        STORE()
    }
    barrier();
    for (uint r0 = 0u; r0 < R; r0 += TR) {
        bool more = r0 + TR < R;
        if (more) FETCH(r0 + TR)
        for (uint rr2 = 0u; rr2 < TR; ++rr2) {
            vec4 b = Bs[rr2][ty];
            for (uint q = 0u; q < PQ; ++q) {
                vec4 a = As[rr2][tx + 16u * q];
                acc[4u * q + 0u] = fma(vec4(a.x), b, acc[4u * q + 0u]);
                acc[4u * q + 1u] = fma(vec4(a.y), b, acc[4u * q + 1u]);
                acc[4u * q + 2u] = fma(vec4(a.z), b, acc[4u * q + 2u]);
                acc[4u * q + 3u] = fma(vec4(a.w), b, acc[4u * q + 3u]);
            }
        }
        barrier();
        if (more) STORE()
        barrier();
    }

    bool has_bias = (p.flags & 1u) != 0u, has_scale = (p.flags & 2u) != 0u;
    bool has_res = (p.flags & 4u) != 0u, leaky = (p.flags & 8u) != 0u;
    for (uint j = 0u; j < 4u; ++j) {
        uint k = k0 + 4u * ty + j;
        if (k >= kend) continue;
        float bk = has_bias ? bias[k] : 0.0;
        float sk = has_scale ? scale[k] : 1.0;
        for (uint i = 0u; i < PX; ++i) {
            uint m = m0 + 4u * tx + 64u * (i >> 2u) + (i & 3u);
            if (m >= M) continue;
            uint n = m / plane;
            uint q = m - n * plane;
            uint idx = (n * p.K + k) * plane + q;
            precise float v = acc[i][j];
            if (has_bias) v = v + bk;
            if (has_scale) v = v * sk;
            if (has_res) v = v + residual[idx];
            if (leaky) v = v > 0.0 ? v : v * p.slope;
            o[idx] = v;
        }
    }
}
