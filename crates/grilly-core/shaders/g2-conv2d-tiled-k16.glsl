#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM, in tiles of 64 pixels by
// 16 channels. The kernel is g2-conv2d-tiled.inc; see there.
#define TILE_K 16
#define TILE_PX 4
#include "g2-conv2d-tiled.inc"
