#version 450
#extension GL_GOOGLE_include_directive : require
// A generalized integrate-and-fire neuron through a run of steps, one thread a
// neuron. Multi-bit spikes (0..L a step) and an adaptive threshold:
//
//   v     = v * decay + x                         charge
//   lim   = L * theta * 2;  v = clamp(v, -lim, lim)
//   s     = clamp(floor(v / (theta + 1e-6)), 0, L)  fire, up to L
//   v     = v - s * theta                         soft reset
//   theta = theta + alpha * s - alpha * (theta - threshold)   (alpha > 0)
//
// The input is time-first, (pieces, n); each piece is held `hold` steps and
// its out is the spikes summed over them (hold = 1: every step's spikes).
// Neurons do not talk to each other, so a thread runs its neuron through the
// pieces [p0, p1) of this launch alone; the host splits a long run into
// launches (state carried in v and theta, which this launch reads from the
// inputs when `first` and from itself after) so no dispatch runs long.
//
// Bit for bit against numpy's float32 loop: every value is `precise` (no
// contraction into an fma), the order is the reference's, and the division is
// correctly rounded (`div_ieee`), where native division may be 2.5 ulp off and
// move a floor across an integer. 1e-6 is float32's 0x358637bd, as numpy
// rounds the Python constant.
//
// Forward only: no gradient through the multi-bit spike.

layout(local_size_x = 256) in;
#include "g2-common.glsl"

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 1) readonly buffer VI { float v_in[]; };
layout(std430, binding = 2) readonly buffer TI { float th_in[]; };
layout(std430, binding = 3) buffer V { float v[]; };
layout(std430, binding = 4) buffer TH { float th[]; };
layout(std430, binding = 5) writeonly buffer O { float o[]; };
layout(push_constant) uniform P {
    uint n; uint p0; uint p1; uint hold; uint L;
    float decay; float threshold; float alpha;
    uint x_off; uint v_off; uint th_off; uint first;
} p;

void main() {
    uint i = flat_index();
    if (i >= p.n) return;

    precise float vm = p.first != 0u ? v_in[p.v_off + i] : v[i];
    precise float t = p.first != 0u ? th_in[p.th_off + i] : th[i];
    const float EPS = uintBitsToFloat(0x358637bdu);
    const float fl = float(p.L);
    for (uint q = p.p0; q < p.p1; ++q) {
        float cur = x[p.x_off + q * p.n + i];
        precise float count = 0.0;
        for (uint k = 0u; k < p.hold; ++k) {
            precise float dv = vm * p.decay;
            vm = dv + cur;
            precise float lt = fl * t;
            precise float lim = lt * 2.0;
            vm = min(max(vm, -lim), lim);
            precise float den = t + EPS;
            precise float s = min(max(floor(div_ieee(vm, den)), 0.0), fl);
            precise float st = s * t;
            vm = vm - st;
            if (p.alpha > 0.0) {
                precise float up = p.alpha * s;
                precise float gap = t - p.threshold;
                precise float down = p.alpha * gap;
                precise float tu = t + up;
                t = tu - down;
            }
            count = count + s;
        }
        o[q * p.n + i] = count;
    }
    v[i] = vm;
    th[i] = t;
}
