#version 450
#extension GL_GOOGLE_include_directive : require
// F.interpolate on (planes, H, W) -> (planes, OH, OW), nearest or
// bilinear, and its gradient.
//
// Along each axis an output index d reads input indices i0 and i1 with
// weights (1 - f) and f, by torch's rules, in float32 as torch computes
// them:
//
//   nearest:                 i0 = min(floor(d * scale), in - 1), f = 0
//   bilinear, align_corners: s = scale * d
//   bilinear, otherwise:     s = max(scale * (d + 0.5) - 0.5, 0)
//                            i0 = min(floor(s), in - 1), i1 = min(i0 + 1, in - 1)
//                            f = s - i0
//
// `scale` is computed by the caller (in / out, 1 / scale_factor, or
// (in - 1) / (out - 1)). The index arithmetic is `precise`: a contracted
// multiply-add would move a sample across a pixel boundary.
//
// pass 0, forward, one invocation per output element:
//   out = (1 - fy) * ((1 - fx) * v00 + fx * v01) + fy * ((1 - fx) * v10 + fx * v11)
//
// pass 1, backward, one invocation per *input* element, gather form: it
// visits the output rows and columns that can read this input pixel (a
// window found by inverting the map, widened by one, then checked with
// the forward rule itself) and sums gy * wy * wx. No atomics, so it is
// deterministic, and it uses exactly the forward's indices and weights.
//
// Bindings: src, dst. Push: {planes, H, W, OH, OW, mode, align, pass,
// scale_h, scale_w}; mode 0 nearest, 1 bilinear.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer S { float src[]; };
layout(std430, binding = 1) writeonly buffer D { float dst[]; };

layout(push_constant) uniform P {
    uint planes, H, W, OH, OW, mode, align, pass;
    float scale_h, scale_w;
} p;

void axis(uint d, float scale, uint size, out uint i0, out uint i1, out float f) {
    if (p.mode == 0u) {
        precise float s = float(d) * scale;
        i0 = min(uint(floor(s)), size - 1u);
        i1 = i0;
        f = 0.0;
        return;
    }
    precise float s;
    if (p.align != 0u) {
        s = scale * float(d);
    } else {
        precise float c = float(d) + 0.5;
        precise float m = scale * c;
        s = max(m - 0.5, 0.0);
    }
    i0 = min(uint(floor(s)), size - 1u);
    i1 = min(i0 + 1u, size - 1u);
    precise float fr = s - float(i0);
    f = clamp(fr, 0.0, 1.0);
}

// The weight with which output index d reads input index i.
float weight(uint d, float scale, uint size, uint i) {
    uint i0, i1;
    float f;
    axis(d, scale, size, i0, i1, f);
    float w = 0.0;
    if (i0 == i) w += 1.0 - f;
    if (i1 == i) w += f;
    return w;
}

// Output indices [lo, hi] that can read input index i (a superset).
void window(uint i, float scale, uint size, uint osize, out uint lo, out uint hi) {
    lo = 0u;
    hi = osize - 1u;
    if (scale <= 0.0) return;                 // one output, reading index 0
    float shift = (p.mode == 1u && p.align == 0u) ? 0.5 : 0.0;
    // nearest reads i from s in [i, i + 1); bilinear from s in (i - 1, i + 1)
    float below = p.mode == 0u ? float(i) : float(i) - 1.0;
    float a = (below + shift) / scale - shift;
    float b = (float(i) + 1.0 + shift) / scale - shift;
    if (i > 0u) lo = uint(clamp(floor(a) - 1.0, 0.0, float(osize - 1u)));
    if (i < size - 1u) hi = uint(clamp(ceil(b) + 1.0, 0.0, float(osize - 1u)));
}

void main() {
    uint idx = flat_index();
    if (p.pass == 0u) {
        if (idx >= p.planes * p.OH * p.OW) return;
        uint ox = idx % p.OW;
        uint t = idx / p.OW;
        uint oy = t % p.OH;
        uint base = (t / p.OH) * p.H;
        uint y0, y1, x0, x1;
        float fy, fx;
        axis(oy, p.scale_h, p.H, y0, y1, fy);
        axis(ox, p.scale_w, p.W, x0, x1, fx);
        if (p.mode == 0u) {
            dst[idx] = src[(base + y0) * p.W + x0];
            return;
        }
        precise float top = (1.0 - fx) * src[(base + y0) * p.W + x0] + fx * src[(base + y0) * p.W + x1];
        precise float bot = (1.0 - fx) * src[(base + y1) * p.W + x0] + fx * src[(base + y1) * p.W + x1];
        precise float v = (1.0 - fy) * top + fy * bot;
        dst[idx] = v;
        return;
    }

    if (idx >= p.planes * p.H * p.W) return;
    uint ix = idx % p.W;
    uint t = idx / p.W;
    uint iy = t % p.H;
    uint base = (t / p.H) * p.OH;
    uint ylo, yhi, xlo, xhi;
    window(iy, p.scale_h, p.H, p.OH, ylo, yhi);
    window(ix, p.scale_w, p.W, p.OW, xlo, xhi);
    float acc = 0.0;
    for (uint oy = ylo; oy <= yhi; ++oy) {
        float wy = weight(oy, p.scale_h, p.H, iy);
        if (wy == 0.0) continue;
        float row = 0.0;
        for (uint ox = xlo; ox <= xhi; ++ox) {
            float wx = weight(ox, p.scale_w, p.W, ix);
            if (wx != 0.0) row = fma(src[(base + oy) * p.OW + ox], wx, row);
        }
        acc = fma(row, wy, acc);
    }
    dst[idx] = acc;
}
