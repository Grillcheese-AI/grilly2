#version 450
#extension GL_GOOGLE_include_directive : require
// A transposed convolution (a convolution's input gradient) as an implicit
// GEMM per stride class, in tiles of 128 written pixels by 32 written
// channels. The kernel is g2-conv2d-dgrad-tiled.inc; see there.
#define TILE_M 128
#define TILE_K 32
#include "g2-conv2d-dgrad-tiled.inc"
