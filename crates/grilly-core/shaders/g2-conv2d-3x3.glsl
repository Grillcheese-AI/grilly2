#version 450
#extension GL_GOOGLE_include_directive : require
// g2-conv2d-3x3.inc in tiles of 32 x 8 pixels by 32 channels; each
// invocation 4 pixels by 8 channels. For layers large enough to fill the GPU.
// Patch row stride 35 = 3 mod 32 banks: the 32 invocations of a wave
// (tx 0..7, ty 0..3) read 32 different banks.
#define TW 32u
#define TH 8u
#define TK 32u
#define PX 4u
#define KC 8u
#define STRIDE 35u
#include "g2-conv2d-3x3.inc"
