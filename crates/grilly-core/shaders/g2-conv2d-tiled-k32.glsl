#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM, in tiles of 128 output pixels by
// 32 output channels. The kernel is g2-conv2d-tiled.inc; see there.
#define TILE_M 128
#define TILE_K 32
#include "g2-conv2d-tiled.inc"
