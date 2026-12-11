//! Every kernel grilly-torch launches. The only place shader names appear.
//! Binding order and push layout are taken from each shader's GLSL source.

use grilly_core::Kernel;

/// `out[i] = max(0, x[i])`. Bindings: x, out. Push: {n}.
pub const RELU: Kernel = Kernel {
    shader: "g2-relu",
    bindings: 2,
    push_words: 1,
    local_size: [256, 1, 1],
};

/// `grad_in[i] = grad_out[i] * (x[i] > 0)`. Bindings: grad_out, x, grad_in.
/// Push: {n}.
pub const RELU_BACKWARD: Kernel = Kernel {
    shader: "g2-relu-backward",
    bindings: 3,
    push_words: 1,
    local_size: [256, 1, 1],
};

/// `out = x @ W^T (+ b)`, 16x16 tiles; x is (rows, in), W is (out, in).
/// Bindings: x, W, b, out. Push: {rows, in, out, has_bias}.
/// Threads: x = output feature, y = row.
pub const LINEAR: Kernel = Kernel {
    shader: "g2-linear",
    bindings: 4,
    push_words: 4,
    local_size: [16, 16, 1],
};

/// `out = x @ W^T (+ b)` for at most [`GEMV_MAX_ROWS`] rows — the decode
/// shape. One workgroup per output feature, so the weight row is read once
/// and shared across every input row.
/// Bindings: x, W, b, out. Push: {rows, in, out, has_bias}.
/// Threads: one workgroup of 64 per output feature.
pub const GEMV: Kernel = Kernel {
    shader: "g2-gemv",
    bindings: 4,
    push_words: 4,
    local_size: [64, 1, 1],
};

/// Rows at or below which [`GEMV`] beats the tiled kernel.
///
/// **Two, measured, not the shader's MAX_M of 8.** A first guess of 8 was
/// wrong: the tiled kernel's cost is flat in M up to a full tile, while
/// this one's grows with it, so they cross early. Speedup over the tiled
/// kernel on an RX 6750 XT:
///
/// | shape | M=1 | M=2 | M=4 | M=8 |
/// |---|---|---|---|---|
/// | (512,512) | 1.33x | ~1.00x | 0.80x | 0.64x |
/// | (2048,512) | 1.25x | 1.16x | 0.82x | — |
/// | (4096,1024) | 2.44x | 2.09x | 1.21x | 0.68x |
/// | (127996,512) | 1.69x | 1.40x | 1.11x | 0.79x |
///
/// Two never loses; four loses at small `out_features` and wins at large,
/// which would need a second condition on shape to exploit and is worth
/// nothing to decode — decode is M=1 everywhere. The shader still serves 8
/// so that raising this needs no shader change if a batched-decode shape
/// ever makes the large-N column worth taking.
pub const GEMV_MAX_ROWS: usize = 2;

/// Linear backward, one pass per push `pass`; each pass writes only its own
/// output, without atomics.
/// Bindings: grad_out, x, W, grad_x, grad_W, grad_b.
/// Push: {rows, in, out, pass}.
/// - pass 0: grad_x = grad_out @ W; threads (in, rows)
/// - pass 1: grad_W = grad_out^T @ x; threads (in, out)
/// - pass 2: grad_b = sum over rows of grad_out; threads (out, 1)
pub const LINEAR_BACKWARD: Kernel = Kernel {
    shader: "g2-linear-backward",
    bindings: 6,
    push_words: 4,
    local_size: [16, 16, 1],
};

/// Direct 2-D convolution (g2-conv2d.glsl). Bindings: x, w, bias, out,
/// scale, residual. Push: {N, C, H, W, K, OH, OW, KH, KW, SH, SW, PH, PW,
/// DH, DW, G, flags, slope}; flags select the epilogue (bias, scale,
/// residual, leaky_relu). One invocation per output element.
pub const CONV2D: Kernel = Kernel {
    shader: "g2-conv2d",
    bindings: 6,
    push_words: 18,
    local_size: [256, 1, 1],
};

/// A tiled forward kernel with tiles `channels` wide: a workgroup is
/// 16 x channels / 4 invocations, each owning a 4 x 4 block of the tile.
const fn conv2d_tiled(shader: &'static str, channels: u32) -> Kernel {
    Kernel {
        shader,
        bindings: 6,
        push_words: 18,
        local_size: [16, channels / 4, 1],
    }
}

/// [`CONV2D`] as an implicit GEMM (g2-conv2d-tiled.inc): the same
/// bindings, push block and result. One workgroup per tile of 128 output
/// pixels by 64 output channels; workgroups x = pixel tiles, y = groups *
/// channel tiles.
pub const CONV2D_TILED: Kernel = conv2d_tiled("g2-conv2d-tiled", 64);
/// [`CONV2D_TILED`] in tiles 128 pixels by 32 channels.
pub const CONV2D_TILED_K32: Kernel = conv2d_tiled("g2-conv2d-tiled-k32", 32);
/// [`CONV2D_TILED`] in tiles 64 pixels by 16 channels.
pub const CONV2D_TILED_K16: Kernel = conv2d_tiled("g2-conv2d-tiled-k16", 16);
/// [`CONV2D_TILED`] in tiles 64 pixels by 64 channels: twice the
/// workgroups, for layers too small to fill the GPU with 128-pixel tiles.
pub const CONV2D_TILED_K64N: Kernel = conv2d_tiled("g2-conv2d-tiled-k64n", 64);
/// [`CONV2D`] for 3x3 kernels at stride 1, padding 1 (g2-conv2d-3x3.glsl):
/// an input patch in shared memory, read by all nine taps. The same
/// bindings, push block and result. Workgroups: x = 32-column tiles,
/// y = 8-row tiles, z = images * 32-channel tiles.
pub const CONV2D_3X3: Kernel = Kernel {
    shader: "g2-conv2d-3x3",
    bindings: 6,
    push_words: 18,
    local_size: [8, 8, 4],
};
/// [`CONV2D_3X3`] in tiles of 16 x 4 pixels by 16 channels
/// (g2-conv2d-3x3-small.glsl), for layers too small to fill the GPU with
/// the 32 x 8 x 32 tiles. The same bindings, push block and result.
/// Workgroups: x = 16-column tiles, y = 4-row tiles, z = images *
/// 16-channel tiles.
pub const CONV2D_3X3_SMALL: Kernel = Kernel {
    shader: "g2-conv2d-3x3-small",
    bindings: 6,
    push_words: 18,
    local_size: [8, 4, 4],
};

/// [`CONV2D_DGRAD`] for a 4x4 kernel at stride 2, padding 1, no output
/// padding (g2-conv-transpose-4x4s2.glsl): the input patch in shared
/// memory. The same bindings, push block and result. Workgroups: x =
/// 32-column tiles, y = 8-row tiles, z = images * 32-channel tiles of the
/// written size.
pub const CONV_TRANSPOSE_4X4S2: Kernel = Kernel {
    shader: "g2-conv-transpose-4x4s2",
    bindings: 4,
    push_words: 17,
    local_size: [8, 8, 4],
};

/// [`CONV2D_TILED_K64N`] for 32-channel tiles.
pub const CONV2D_TILED_K32N: Kernel = conv2d_tiled("g2-conv2d-tiled-k32n", 32);

/// Convolution input gradient, and conv_transpose2d's forward
/// (g2-conv2d-dgrad.glsl). Bindings: gy, w, bias, dx. Push: [`CONV2D`]'s
/// first 17 words, the last being has_bias. One invocation per input
/// element.
pub const CONV2D_DGRAD: Kernel = Kernel {
    shader: "g2-conv2d-dgrad",
    bindings: 4,
    push_words: 17,
    local_size: [256, 1, 1],
};

const fn conv2d_dgrad_tiled(shader: &'static str, channels: u32) -> Kernel {
    Kernel {
        shader,
        bindings: 4,
        push_words: 19,
        local_size: [16, channels / 4, 1],
    }
}

/// [`CONV2D_DGRAD`] as an implicit GEMM per stride class
/// (g2-conv2d-dgrad-tiled.inc), dilation 1 only: the same bindings and
/// result. Push: [`CONV2D_DGRAD`]'s, then {py, px}, the class a launch
/// writes. Tiles of 64 written pixels by 64 written channels.
pub const CONV2D_DGRAD_TILED: Kernel = conv2d_dgrad_tiled("g2-conv2d-dgrad-tiled", 64);
/// [`CONV2D_DGRAD_TILED`] in tiles 32 channels wide.
pub const CONV2D_DGRAD_TILED_K32: Kernel = conv2d_dgrad_tiled("g2-conv2d-dgrad-tiled-k32", 32);
/// [`CONV2D_DGRAD_TILED`] in tiles 16 channels wide.
pub const CONV2D_DGRAD_TILED_K16: Kernel = conv2d_dgrad_tiled("g2-conv2d-dgrad-tiled-k16", 16);

/// Convolution weight gradient (g2-conv2d-wgrad.glsl). Bindings: x, gy, dw.
/// One workgroup of 64 per weight element, launched flat.
pub const CONV2D_WGRAD: Kernel = Kernel {
    shader: "g2-conv2d-wgrad",
    bindings: 3,
    push_words: 17,
    local_size: [64, 1, 1],
};

/// F.interpolate, nearest or bilinear, and its gradient (g2-resize.glsl).
/// Bindings: src, dst. Push: {planes, H, W, OH, OW, mode, align, pass,
/// scale_h, scale_w}. Pass 0: one invocation per output element; pass 1:
/// one per input element.
pub const RESIZE: Kernel = Kernel {
    shader: "g2-resize",
    bindings: 2,
    push_words: 10,
    local_size: [256, 1, 1],
};

/// F.grid_sample and its grid gradient (g2-grid-sample.glsl). Bindings:
/// input, grid, gy, dst. Push: {N, C, H, W, OH, OW, mode, padding, align,
/// pass}. Pass 0: one invocation per output element; pass 1: one per grid
/// point.
pub const GRID_SAMPLE: Kernel = Kernel {
    shader: "g2-grid-sample",
    bindings: 4,
    push_words: 10,
    local_size: [256, 1, 1],
};

pub const ALL: &[Kernel] = &[
    RELU,
    RELU_BACKWARD,
    LINEAR,
    GEMV,
    LINEAR_BACKWARD,
    CONV2D,
    CONV2D_TILED,
    CONV2D_TILED_K32,
    CONV2D_TILED_K16,
    CONV2D_TILED_K64N,
    CONV2D_TILED_K32N,
    CONV2D_3X3,
    CONV2D_3X3_SMALL,
    CONV_TRANSPOSE_4X4S2,
    CONV2D_DGRAD,
    CONV2D_DGRAD_TILED,
    CONV2D_DGRAD_TILED_K32,
    CONV2D_DGRAD_TILED_K16,
    CONV2D_WGRAD,
    RESIZE,
    GRID_SAMPLE,
];

/// Block-sparse attention forward (g2-flash-fwd.glsl). Bindings: q, k, v,
/// bits, kv_count, kv_list, out, lse. Push: {B, H, L, S, D, Dv, scale, mb,
/// mh, nq, nk, q_off, k_off, v_off}. One workgroup per (query tile, head,
/// batch).
pub const FLASH_FWD: Kernel = Kernel {
    shader: "g2-flash-fwd",
    bindings: 8,
    push_words: 14,
    local_size: [256, 1, 1],
};

/// Block-sparse attention backward, dK and dV (g2-flash-bwd-kv.glsl).
/// Bindings: q, k, v, dout, lse, drow, bits, q_count, q_list, dk, dv. Push:
/// {B, H, L, S, D, Dv, scale, mb, mh, nq, nk, q_off, k_off, v_off, do_off}.
/// One workgroup per (key tile, head, batch).
pub const FLASH_BWD_KV: Kernel = Kernel {
    shader: "g2-flash-bwd-kv",
    bindings: 11,
    push_words: 15,
    local_size: [256, 1, 1],
};

/// Block-sparse attention backward, dQ (g2-flash-bwd-q.glsl). Bindings: q,
/// k, v, dout, lse, drow, bits, kv_count, kv_list, dq. Push: as
/// FLASH_BWD_KV. One workgroup per (query tile, head, batch).
pub const FLASH_BWD_Q: Kernel = Kernel {
    shader: "g2-flash-bwd-q",
    bindings: 10,
    push_words: 15,
    local_size: [256, 1, 1],
};

/// Tile lists from a bool mask (g2-flash-tiles.glsl), in four stages.
/// Bindings: mask, bits, flags, kv_count, kv_list, q_count, q_list. Push:
/// {stage, planes, L, S, nq, nk, mask_off}.
pub const FLASH_TILES: Kernel = Kernel {
    shader: "g2-flash-tiles",
    bindings: 7,
    push_words: 7,
    local_size: [256, 1, 1],
};
