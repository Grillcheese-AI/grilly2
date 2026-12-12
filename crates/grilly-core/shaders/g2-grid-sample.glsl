#version 450
#extension GL_GOOGLE_include_directive : require
// F.grid_sample on a (N, C, H, W) input with a (N, OH, OW, 2) grid of
// (x, y) in [-1, 1]: bilinear or nearest, zeros or border padding.
//
// A grid coordinate c maps to a pixel coordinate by torch's rule,
//   align_corners:  (c + 1) / 2 * (size - 1)
//   otherwise:      ((c + 1) * size - 1) / 2
// and with border padding is clamped to [0, size - 1]. Bilinear reads the
// four pixels around it with weights
//   nw = (x1 - x)(y1 - y), ne = (x - x0)(y1 - y),
//   sw = (x1 - x)(y - y0), se = (x - x0)(y - y0)
// (x0 = floor(x), x1 = x0 + 1); a pixel outside the input reads as zero.
// Nearest reads the pixel at the coordinate rounded half to even.
//
// pass 0, forward, one invocation per output element (n, c, oy, ox):
//   out = nw * v_nw + ne * v_ne + sw * v_sw + se * v_se
//
// pass 1, the gradient with respect to the grid, one invocation per grid
// point (n, oy, ox), summing over channels in order: torch's formula,
//   d/dx = sum_c gy * (-(y1 - y) v_nw + (y1 - y) v_ne - (y - y0) v_sw + (y - y0) v_se)
//   d/dy = sum_c gy * (-(x1 - x) v_nw - (x - x0) v_ne + (x1 - x) v_sw + (x - x0) v_se)
// times the slope of the coordinate map (zero where border padding
// clamped it; zero everywhere for nearest). Gather form: deterministic.
//
// The gradient with respect to the *input* scatters, and is not here.
//
// Bindings: input, grid, gy (pass 1; anything in pass 0), dst. Push: {N,
// C, H, W, OH, OW, mode, padding, align, pass}; mode 0 bilinear, 1
// nearest; padding 0 zeros, 1 border.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer G { float grid[]; };
layout(std430, binding = 2) readonly buffer GY { float gy[]; };
layout(std430, binding = 3) writeonly buffer D { float dst[]; };

layout(push_constant) uniform P {
    uint N, C, H, W, OH, OW, mode, padding, align, pass;
} p;

// Pixel coordinate of grid coordinate c, and the slope d(pixel)/d(c).
float unnormalize(float c, uint size, out float slope) {
    precise float v;
    if (p.align != 0u) {
        precise float h = (c + 1.0) / 2.0;
        v = h * float(size - 1u);
        slope = float(size - 1u) / 2.0;
    } else {
        precise float m = (c + 1.0) * float(size);
        v = (m - 1.0) / 2.0;
        slope = float(size) / 2.0;
    }
    if (p.padding == 1u) {
        float top = float(size - 1u);
        if (v <= 0.0) { v = 0.0; slope = 0.0; }
        else if (v >= top) { v = top; slope = 0.0; }
    }
    return v;
}

float fetch(uint plane, int iy, int ix) {
    if (iy < 0 || iy >= int(p.H) || ix < 0 || ix >= int(p.W)) return 0.0;
    return x[(plane * p.H + uint(iy)) * p.W + uint(ix)];
}

void main() {
    uint idx = flat_index();
    uint area = p.OH * p.OW;

    if (p.pass == 0u) {
        if (idx >= p.N * p.C * area) return;
        uint q = idx % area;
        uint plane = idx / area;                 // n * C + c
        uint n = plane / p.C;
        uint gi = (n * area + q) * 2u;
        float sx, sy;
        float px = unnormalize(grid[gi], p.W, sx);
        float py = unnormalize(grid[gi + 1u], p.H, sy);
        if (p.mode == 1u) {
            dst[idx] = fetch(plane, int(roundEven(py)), int(roundEven(px)));
            return;
        }
        float x0 = floor(px), y0 = floor(py);
        precise float wx1 = px - x0;             // weight of the east column
        precise float wx0 = (x0 + 1.0) - px;
        precise float wy1 = py - y0;
        precise float wy0 = (y0 + 1.0) - py;
        int ix = int(x0), iy = int(y0);
        precise float nw = wx0 * wy0;
        precise float ne = wx1 * wy0;
        precise float sw = wx0 * wy1;
        precise float se = wx1 * wy1;
        precise float a = fetch(plane, iy, ix) * nw;
        precise float b = fetch(plane, iy, ix + 1) * ne;
        precise float c = fetch(plane, iy + 1, ix) * sw;
        precise float d = fetch(plane, iy + 1, ix + 1) * se;
        precise float v = ((a + b) + c) + d;
        dst[idx] = v;
        return;
    }

    if (idx >= p.N * area) return;
    uint n = idx / area;
    uint q = idx - n * area;
    float sx, sy;
    float px = unnormalize(grid[idx * 2u], p.W, sx);
    float py = unnormalize(grid[idx * 2u + 1u], p.H, sy);
    float gx = 0.0, gyy = 0.0;
    if (p.mode == 0u) {
        float x0 = floor(px), y0 = floor(py);
        float wx1 = px - x0, wx0 = (x0 + 1.0) - px;
        float wy1 = py - y0, wy0 = (y0 + 1.0) - py;
        int ix = int(x0), iy = int(y0);
        for (uint c = 0u; c < p.C; ++c) {
            uint plane = n * p.C + c;
            float g = gy[plane * area + q];
            float vnw = fetch(plane, iy, ix), vne = fetch(plane, iy, ix + 1);
            float vsw = fetch(plane, iy + 1, ix), vse = fetch(plane, iy + 1, ix + 1);
            gx = fma(g, (vne - vnw) * wy0 + (vse - vsw) * wy1, gx);
            gyy = fma(g, (vsw - vnw) * wx0 + (vse - vne) * wx1, gyy);
        }
    }
    dst[idx * 2u] = gx * sx;
    dst[idx * 2u + 1u] = gyy * sy;
}
