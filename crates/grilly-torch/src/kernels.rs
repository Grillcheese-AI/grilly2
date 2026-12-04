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

/// The most rows `g2-gemv` serves: its accumulator loop runs to this constant (the shader's `MAX_M`).
pub const GEMV_SHADER_ROWS: usize = 8;

static GEMV_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(GEMV_MAX_ROWS);

/// Rows at or below which `linear` takes [`GEMV`] (an option, [`GEMV_MAX_ROWS`] by default; docs/decode.md).
pub fn gemv_rows() -> usize {
    GEMV_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

static GEMV_BY_SHAPE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `linear` picks its kernel by rows *and* shape ([`gemv_fits`]) rather than by rows alone
/// ([`gemv_rows`]). Off by default; docs/decode.md.
pub fn gemv_by_shape() -> bool {
    GEMV_BY_SHAPE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set [`gemv_by_shape`]; returns the value it replaces.
pub fn set_gemv_by_shape(on: bool) -> bool {
    GEMV_BY_SHAPE.swap(on, std::sync::atomic::Ordering::Relaxed)
}

/// The by-shape rule: [`GEMV`] for `rows` rows of `in_features` inputs and `out_features` outputs.
///
/// - **Fewer than 512 inputs: never.** gemv gives one 64-thread workgroup to each output, so a
///   short input (a LoRA's B, whose input is its rank) leaves most threads idle. It loses at every
///   row count, one row included: (1024, 16) 0.36x, (1024, 64) 0.57x, (1024, 256) 0.6-1.1x of
///   the tiled kernel's speed (weights out of the cache, best of 3).
/// - **Up to [`GEMV_MAX_ROWS`] rows: yes,** as by default.
/// - **Fewer than 512 outputs: up to 8 rows.** The tiled kernel's grid is then out/16 x rows/16
///   workgroups, one for a LoRA's A (16 outputs): 39 us in a decode step at 4 rows, against 23
///   for gemv.
/// - **65,536 outputs or more: up to 4 rows.** A vocabulary head at 4 rows: 2.11 ms, against
///   2.95 for the tiled kernel, in the step.
/// - **Otherwise: the tiled kernel.** In isolation gemv still wins at 4 rows: (2048, 1024)
///   1.38x with the weights out of the card's cache, 48 us against the tiled kernel's 117 on a
///   real model weight. Inside a 450M model's decode step, the same launches ran 120-170 us
///   against the tiled kernel's 57-121, and the step got slower (34.9 to 38.4 ms of card time).
///   Why is not known; the rule follows the step.
///
/// In that step (CubbyLLM order 0099, its talk seat, card time a step): 1 row 21.0 to 19.3 ms,
/// 4 rows 34.9 to 30.3 ms, on an RX 6750 XT.
pub fn gemv_fits(rows: usize, in_features: usize, out_features: usize) -> bool {
    if in_features < 512 || rows > GEMV_SHADER_ROWS {
        return false;
    }
    rows <= GEMV_MAX_ROWS || out_features < 512 || (out_features >= 65_536 && rows <= 4)
}

/// Set [`gemv_rows`]: 0 (never) to [`GEMV_SHADER_ROWS`]; returns the value it replaces.
pub fn set_gemv_rows(rows: usize) -> grilly_core::Result<usize> {
    if rows > GEMV_SHADER_ROWS {
        return Err(grilly_core::Error::Shape(format!(
            "gemv rows: at most {GEMV_SHADER_ROWS} (the shader's MAX_M), got {rows}"
        )));
    }
    Ok(GEMV_ROWS.swap(rows, std::sync::atomic::Ordering::Relaxed))
}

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

/// [`GEMV`] with a low-rank term in its epilogue: `out = x @ W^T (+ b) + scale * (u @ Bl^T)`.
/// Bindings: x, W, b, u, Bl, out. Push: {rows, in, out, has_bias, rank, scale bits}.
pub const GEMV_LORA: Kernel = Kernel {
    shader: "g2-gemv-lora",
    bindings: 6,
    push_words: 6,
    local_size: [64, 1, 1],
};

/// [`LINEAR`] with the same low-rank epilogue as [`GEMV_LORA`].
pub const LINEAR_LORA: Kernel = Kernel {
    shader: "g2-linear-lora",
    bindings: 6,
    push_words: 6,
    local_size: [16, 16, 1],
};

/// Whether `linear` (and `linear_lora`) takes the gemv kernel for `rows` rows: the by-shape rule when
/// [`gemv_by_shape`] is on, rows alone ([`gemv_rows`]) when it is off.
pub fn use_gemv(rows: usize, in_features: usize, out_features: usize) -> bool {
    if gemv_by_shape() {
        gemv_fits(rows, in_features, out_features)
    } else {
        rows <= gemv_rows()
    }
}

pub const ALL: &[Kernel] = &[RELU, RELU_BACKWARD, LINEAR, GEMV, LINEAR_BACKWARD, GEMV_LORA, LINEAR_LORA];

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
