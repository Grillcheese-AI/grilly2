#version 450
#extension GL_GOOGLE_include_directive : require
// A transposed convolution (a convolution's input gradient) as an implicit
// GEMM per stride class, in tiles of 256 written pixels by 16 written
// channels. The kernel is g2-conv2d-dgrad-tiled.inc; see there.
#define TILE_M 256
#define TILE_K 16
#include "g2-conv2d-dgrad-tiled.inc"
