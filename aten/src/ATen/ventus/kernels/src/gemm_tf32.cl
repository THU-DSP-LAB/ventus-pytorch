/* gemm_tf32.cl — tiled GEMM using TF32 MMA (m16n16k8)
 *
 * Reads raw FP32 tensors with arbitrary stride/offset directly from Ventus
 * storage and writes the FP32 result back to the destination tensor.
 */
static inline uint pack_a_reg_tf32(
    __global const float* a,
    int m,
    int k,
    int a_stride0,
    int a_stride1,
    int a_offset,
    int row_base,
    int k_base,
    int reg,
    int lane) {
  int idx = reg * 32 + lane;
  int row = idx / 8;
  int col = idx & 7;
  int global_row = row_base + row;
  int global_col = k_base + col;
  if (global_row >= m || global_col >= k) {
    return 0u;
  }
  return as_uint(a[a_offset + global_row * a_stride0 + global_col * a_stride1]);
}

static inline uint pack_b_reg_tf32(
    __global const float* b,
    int k,
    int n,
    int b_stride0,
    int b_stride1,
    int b_offset,
    int k_base,
    int col_base,
    int reg,
    int lane) {
  int idx = reg * 32 + lane;
  int row = idx >> 4;
  int col = idx & 15;
  int global_row = k_base + row;
  int global_col = col_base + col;
  if (global_row >= k || global_col >= n) {
    return 0u;
  }
  return as_uint(b[b_offset + global_row * b_stride0 + global_col * b_stride1]);
}

static inline void store_f32_value(
    __global float* out,
    int m,
    int n,
    int out_stride0,
    int out_stride1,
    int out_offset,
    int row_base,
    int col_base,
    int linear_index,
    float value) {
  int row = linear_index >> 4;
  int col = linear_index & 15;
  int global_row = row_base + row;
  int global_col = col_base + col;
  if (global_row < m && global_col < n) {
    int out_index =
        out_offset + global_row * out_stride0 + global_col * out_stride1;
    out[out_index] = value;
  }
}

__kernel void gemm_tf32(
    __global const float* a,
    __global const float* b,
    __global const float* bias,
    __global float* out,
    const int m,
    const int n,
    const int k,
    const int a_stride0,
    const int a_stride1,
    const int a_offset,
    const int b_stride0,
    const int b_stride1,
    const int b_offset,
    const int out_stride0,
    const int out_stride1,
    const int out_offset,
    const int bias_stride0,
    const int bias_offset,
    const int has_bias) {
  int tid = get_global_id(0);
  int lane = tid & 31;
  int tile_idx = tid >> 5;
  int n_tiles = (n + 15) / 16;
  int total_tiles = ((m + 15) / 16) * n_tiles;
  if (tile_idx >= total_tiles) {
    return;
  }

  int m_tile = tile_idx / n_tiles;
  int n_tile = tile_idx % n_tiles;
  int row_base = m_tile * 16;
  int col_base = n_tile * 16;

  float bias_value =
      (has_bias && col_base + (lane & 15) < n)
      ? bias[bias_offset + (col_base + (lane & 15)) * bias_stride0]
      : 0.0f;
  float8 acc = (float8)(bias_value);

  for (int k_base = 0; k_base < k; k_base += 8) {
    uint4 a_frag = (uint4)(
        pack_a_reg_tf32(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 0, lane),
        pack_a_reg_tf32(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 1, lane),
        pack_a_reg_tf32(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 2, lane),
        pack_a_reg_tf32(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 3, lane));
    uint4 b_frag = (uint4)(
        pack_b_reg_tf32(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 0, lane),
        pack_b_reg_tf32(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 1, lane),
        pack_b_reg_tf32(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 2, lane),
        pack_b_reg_tf32(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 3, lane));
    acc = __builtin_riscv_ventus_mma_m16n16k8_row_col_f32_tf32_tf32_f32(
        a_frag,
        b_frag,
        acc);
  }

  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 0 * 32 + lane, acc.s0);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 1 * 32 + lane, acc.s1);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 2 * 32 + lane, acc.s2);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 3 * 32 + lane, acc.s3);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 4 * 32 + lane, acc.s4);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 5 * 32 + lane, acc.s5);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 6 * 32 + lane, acc.s6);
  store_f32_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 7 * 32 + lane, acc.s7);
}
