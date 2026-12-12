#version 450
#extension GL_GOOGLE_include_directive : require
// g2-conv2d-3x3.inc in tiles of 16 x 4 pixels by 16 channels; each
// invocation 2 pixels by 4 channels. For layers that g2-conv2d-3x3's tiles
// leave mostly idle (fewer than MIN_WIDE_PATCH_GROUPS workgroups,
// crates/grilly-torch/src/conv.rs): sixteen times the workgroups, each a
// quarter of the size.
// Patch row stride 19: of the 32 row reads of a wave (tx 0..7, ty 0..3),
// at most two fall in one bank.
#define TW 16u
#define TH 4u
#define TK 16u
#define PX 2u
#define KC 4u
#define STRIDE 19u
#include "g2-conv2d-3x3.inc"
