// The body of the tiled convolution kernels. Not compiled alone: each
// g2-conv2d-tiled*.glsl defines TILE_M (pixels per tile) and TILE_K
// (channels per tile), both multiples of 16 with TILE_M * TILE_K = 4096,
// and includes this.
//
// Viewed as a matrix product, a convolution is
//   out[m, k] = sum over r of A[m, r] * B[r, k]
// with m an output pixel (n, oy, ox), k an output channel, and r a tap
// (c, ky, kx) of length R = Cg*KH*KW. B is the weight as stored
// (w[k*R + r]); A is the input gathered through the taps, the im2col
// matrix, which is never built: each tile of it is gathered straight into
// shared memory, zeros where a tap falls in the padding.
//
// One workgroup of 16x16 computes a TILE_M-pixel by TILE_K-channel tile,
// 16 outputs per invocation: pixels tx + 16i and channels ty + 16j. That
// layout makes the stores coalesced (neighbouring tx, neighbouring
// pixels), the A reads from shared memory conflict-free, and the B reads
// broadcasts. The reduction walks r in chunks of 16.
//
// The tile shape follows the layer: a layer with 16 output channels in a
// 64-channel tile would compute 48 columns of zeros, so narrow layers use
// the wide-and-short tiles (128 x 32, 256 x 16).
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

layout(local_size_x = 16, local_size_y = 16) in;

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

const uint TM = uint(TILE_M);
const uint TK = uint(TILE_K);
const uint TR = 16u;            // taps per chunk
const uint PI = TM / 16u;       // pixels per invocation
const uint KJ = TK / 16u;       // channels per invocation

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

    float acc[PI][KJ];
    for (uint i = 0u; i < PI; ++i)
        for (uint j = 0u; j < KJ; ++j) acc[i][j] = 0.0;

    for (uint r0 = 0u; r0 < R; r0 += TR) {
        // A chunk: 16 taps x TM pixels; this invocation fills PI taps of pixel ap
        for (uint q = 0u; q < PI; ++q) {
            uint rr = tid / TM + (256u / TM) * q;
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
        // B chunk: 16 taps x TK channels, read along r (contiguous in w)
        for (uint q = 0u; q < KJ; ++q) {
            uint e = tid + 256u * q;
            uint rr = e % TR;
            uint kk = e / TR;
            uint r = r0 + rr;
            uint k = k0 + kk;
            Bs[rr][kk] = (k < kend && r < R) ? w[k * R + r] : 0.0;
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

    bool has_bias = (p.flags & 1u) != 0u, has_scale = (p.flags & 2u) != 0u;
    bool has_res = (p.flags & 4u) != 0u, leaky = (p.flags & 8u) != 0u;
    for (uint j = 0u; j < KJ; ++j) {
        uint k = k0 + ty + 16u * j;
        if (k >= kend) continue;
        float bk = has_bias ? bias[k] : 0.0;
        float sk = has_scale ? scale[k] : 1.0;
        for (uint i = 0u; i < PI; ++i) {
            uint m = m0 + tx + 16u * i;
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
