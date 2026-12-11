#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM, in tiles of 256 output pixels by
// 16 output channels. The kernel is g2-conv2d-tiled.inc; see there.
#define TILE_M 256
#define TILE_K 16
#include "g2-conv2d-tiled.inc"
