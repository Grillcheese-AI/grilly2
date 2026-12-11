#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM, in tiles of 64 output pixels by
// 64 output channels. The kernel is g2-conv2d-tiled.inc; see there.
#define TILE_M 64
#define TILE_K 64
#include "g2-conv2d-tiled.inc"
