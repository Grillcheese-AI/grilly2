#version 450
#extension GL_GOOGLE_include_directive : require
// 2-D convolution as an implicit GEMM, in tiles of 128 pixels by
// 64 channels. The kernel is g2-conv2d-tiled.inc; see there.
#define TILE_K 64
#define TILE_PX 8
#include "g2-conv2d-tiled.inc"
