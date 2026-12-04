#version 450

// Tiled GEMM with a low-rank term: output = input @ W^T + bias + scale * (u @ Bl^T).
// `g2-linear`'s tiles and K loop word for word; the epilogue adds the bias and
// the low-rank dot (serial over `rank` with fma from zero, as this kernel sums
// a K of 16 or less), then scales and adds it with the unfused layer's
// roundings, so a LoRA layer whose `u = x @ A^T` is computed is one launch
// instead of four, bit-identical to the unfused one when its low-rank product
// runs this kernel. docs/decode.md, section 3.

layout (local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer Input {
    float input_data[];
};

layout(set = 0, binding = 1) readonly buffer Weights {
    float W[];
};

layout(set = 0, binding = 2) readonly buffer Bias {
    float b[];
};

layout(set = 0, binding = 3) readonly buffer LowRankIn {
    float u[];
};

layout(set = 0, binding = 4) readonly buffer LowRankB {
    float lb[];
};

layout(set = 0, binding = 5) buffer Output {
    float output_data[];
};

layout(push_constant) uniform PushConsts {
    uint batch_seq;
    uint input_dim;
    uint output_dim;
    uint has_bias;
    uint rank;
    float scale;
};

shared float tileA[16][17];  // +1 padding to avoid bank conflicts
shared float tileB[16][17];

void main() {
    uint row = gl_WorkGroupID.y * 16 + gl_LocalInvocationID.y;
    uint col = gl_WorkGroupID.x * 16 + gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tx = gl_LocalInvocationID.x;

    float acc = 0.0;
    uint numTiles = (input_dim + 15) / 16;
    uint row_base = row * input_dim;
    uint col_base = col * input_dim;

    for (uint t = 0; t < numTiles; t++) {
        uint k_base = t * 16;

        uint k_a = k_base + tx;
        tileA[ty][tx] = (row < batch_seq && k_a < input_dim)
            ? input_data[row_base + k_a] : 0.0;

        uint k_b = k_base + ty;
        tileB[ty][tx] = (col < output_dim && k_b < input_dim)
            ? W[col_base + k_b] : 0.0;

        barrier();

        for (uint k = 0; k < 16; k += 4) {
            acc = fma(tileA[ty][k],     tileB[k][tx],     acc);
            acc = fma(tileA[ty][k + 1], tileB[k + 1][tx], acc);
            acc = fma(tileA[ty][k + 2], tileB[k + 2][tx], acc);
            acc = fma(tileA[ty][k + 3], tileB[k + 3][tx], acc);
        }

        barrier();
    }

    if (row < batch_seq && col < output_dim) {
        if (has_bias == 1) acc += b[col];
        float low = 0.0;
        for (uint r = 0; r < rank; r++) {
            low = fma(u[row * rank + r], lb[col * rank + r], low);
        }
        precise float scaled = low * scale;   // the unfused layer's roundings: the product,
        precise float total = acc + scaled;   // then the add (no contraction into one fma)
        output_data[row * output_dim + col] = total;
    }
}
