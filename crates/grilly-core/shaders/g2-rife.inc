// Shared by the g2-rife-* kernels (not compiled alone). These repeat, step
// for step and each step `precise`, the arithmetic of the generic kernels
// the plain network runs (g2-resize's bilinear rule, g2-grid-sample's
// border-clamped bilinear sample), so a fused kernel gives the plain
// network's bits. tests/python/test_video_rife.py holds them to that.

// g2-resize, bilinear, align_corners = false: output index d reads input
// indices i0 and i1 with weights (1 - f) and f.
void rife_axis(uint d, float scale, uint size, out uint i0, out uint i1, out float f) {
    precise float c = float(d) + 0.5;
    precise float m = scale * c;
    precise float s = max(m - 0.5, 0.0);
    i0 = min(uint(floor(s)), size - 1u);
    i1 = min(i0 + 1u, size - 1u);
    precise float fr = s - float(i0);
    f = clamp(fr, 0.0, 1.0);
}

// g2-resize's blend of the four values around a sample.
float rife_blend(float v00, float v01, float v10, float v11, float fx, float fy) {
    precise float top = (1.0 - fx) * v00 + fx * v01;
    precise float bot = (1.0 - fx) * v10 + fx * v11;
    precise float v = (1.0 - fy) * top + fy * bot;
    return v;
}

// Where a warp reads: the pixel north-west of the sample and the four
// bilinear weights (g2-grid-sample, border padding, align_corners = true).
struct RifeSample { int ix, iy; float nw, ne, sw, se; };

float rife_unnormalize(float c, uint size) {
    precise float h = (c + 1.0) / 2.0;
    precise float v = h * float(size - 1u);
    float top = float(size - 1u);
    if (v <= 0.0) v = 0.0;
    else if (v >= top) v = top;
    return v;
}

// The sample for the pixel whose normalised grid position is (bx, by),
// moved by a flow of (fx, fy) pixels; (ppx, ppy) = 2 / (W - 1), 2 / (H - 1).
RifeSample rife_sample(float bx, float by, float fx, float fy, float ppx, float ppy, uint W, uint H) {
    precise float mx = fx * ppx;
    precise float my = fy * ppy;
    precise float gx = bx + mx;
    precise float gy = by + my;
    float px = rife_unnormalize(gx, W);
    float py = rife_unnormalize(gy, H);
    float x0 = floor(px), y0 = floor(py);
    precise float wx1 = px - x0;
    precise float wx0 = (x0 + 1.0) - px;
    precise float wy1 = py - y0;
    precise float wy0 = (y0 + 1.0) - py;
    RifeSample s;
    s.ix = int(x0);
    s.iy = int(y0);
    precise float nw = wx0 * wy0;
    precise float ne = wx1 * wy0;
    precise float sw = wx0 * wy1;
    precise float se = wx1 * wy1;
    s.nw = nw; s.ne = ne; s.sw = sw; s.se = se;
    return s;
}

// g2-grid-sample's sum of the four weighted pixels.
float rife_mix(float vnw, float vne, float vsw, float vse, RifeSample s) {
    precise float a = vnw * s.nw;
    precise float b = vne * s.ne;
    precise float c = vsw * s.sw;
    precise float d = vse * s.se;
    precise float v = ((a + b) + c) + d;
    return v;
}

// A warp of buffer BUF, holding (planes, H, W) images: NAME(plane, s).
#define RIFE_DEFINE_WARP(NAME, BUF, H, W)                                         \
    float NAME##_at(uint plane, int iy, int ix) {                                 \
        if (iy < 0 || iy >= int(H) || ix < 0 || ix >= int(W)) return 0.0;         \
        return BUF[(plane * (H) + uint(iy)) * (W) + uint(ix)];                    \
    }                                                                             \
    float NAME(uint plane, RifeSample s) {                                        \
        return rife_mix(NAME##_at(plane, s.iy, s.ix), NAME##_at(plane, s.iy, s.ix + 1), \
                        NAME##_at(plane, s.iy + 1, s.ix), NAME##_at(plane, s.iy + 1, s.ix + 1), s); \
    }
