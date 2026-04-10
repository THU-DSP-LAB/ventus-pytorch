/* addmm_mma_bf16.cl — BF16 MMA GEMM kernel (m16n16k16)
 * Reads raw BF16 elements with arbitrary stride/offset directly from Ventus
 * tensor storage and writes the final BF16 output back to device memory.
 */
static inline uint read_bf16_bits(__global const ushort* data, int index) {
  return ((uint)data[index]) & 0xffffu;
}

static inline uint pack_a_reg_bf16(
    __global const ushort* a,
    int m,
    int k,
    int a_stride0,
    int a_stride1,
    int a_offset,
    int row_base,
    int k_base,
    int reg,
    int lane) {
  int idx0 = reg * 64 + lane * 2;
  int idx1 = idx0 + 1;
  int row0 = idx0 >> 4;
  int col0 = idx0 & 15;
  int row1 = idx1 >> 4;
  int col1 = idx1 & 15;
  int global_row0 = row_base + row0;
  int global_col0 = k_base + col0;
  int global_row1 = row_base + row1;
  int global_col1 = k_base + col1;
  uint lo = 0u;
  uint hi = 0u;
  if (global_row0 < m && global_col0 < k) {
    lo = read_bf16_bits(
        a,
        a_offset + global_row0 * a_stride0 + global_col0 * a_stride1);
  }
  if (global_row1 < m && global_col1 < k) {
    hi = read_bf16_bits(
        a,
        a_offset + global_row1 * a_stride0 + global_col1 * a_stride1);
  }
  return lo | (hi << 16);
}

static inline uint pack_b_reg_bf16(
    __global const ushort* b,
    int k,
    int n,
    int b_stride0,
    int b_stride1,
    int b_offset,
    int k_base,
    int col_base,
    int reg,
    int lane) {
  int idx0 = reg * 64 + lane * 2;
  int idx1 = idx0 + 1;
  int row0 = idx0 >> 4;
  int col0 = idx0 & 15;
  int row1 = idx1 >> 4;
  int col1 = idx1 & 15;
  int global_row0 = k_base + row0;
  int global_col0 = col_base + col0;
  int global_row1 = k_base + row1;
  int global_col1 = col_base + col1;
  uint lo = 0u;
  uint hi = 0u;
  if (global_row0 < k && global_col0 < n) {
    lo = read_bf16_bits(
        b,
        b_offset + global_row0 * b_stride0 + global_col0 * b_stride1);
  }
  if (global_row1 < k && global_col1 < n) {
    hi = read_bf16_bits(
        b,
        b_offset + global_row1 * b_stride0 + global_col1 * b_stride1);
  }
  return lo | (hi << 16);
}

static inline float read_bias_bf16(
    __global const ushort* bias,
    int n,
    int bias_stride0,
    int bias_offset,
    int col) {
  if (col >= n) {
    return 0.0f;
  }
  return __builtin_riscv_ventus_vcvt_fp32_bf16(
      read_bf16_bits(bias, bias_offset + col * bias_stride0));
}

static inline ushort fp32_to_bf16_bits(float value) {
  return (ushort)(__builtin_riscv_ventus_vcvt_bf16_fp32(value) & 0xffffu);
}

static inline void store_bf16_value(
    __global ushort* out,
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
    out[out_index] = fp32_to_bf16_bits(value);
  }
}

__kernel void addmm_mma_bf16(
    __global const ushort* a,
    __global const ushort* b,
    __global const ushort* bias,
    __global ushort* out,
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
      has_bias ? read_bias_bf16(bias, n, bias_stride0, bias_offset, col_base + (lane & 15))
               : 0.0f;
  float8 acc = (float8)(bias_value);

  for (int k_base = 0; k_base < k; k_base += 16) {
    uint4 a_frag = (uint4)(
        pack_a_reg_bf16(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 0, lane),
        pack_a_reg_bf16(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 1, lane),
        pack_a_reg_bf16(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 2, lane),
        pack_a_reg_bf16(a, m, k, a_stride0, a_stride1, a_offset, row_base, k_base, 3, lane));
    uint4 b_frag = (uint4)(
        pack_b_reg_bf16(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 0, lane),
        pack_b_reg_bf16(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 1, lane),
        pack_b_reg_bf16(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 2, lane),
        pack_b_reg_bf16(b, k, n, b_stride0, b_stride1, b_offset, k_base, col_base, 3, lane));
    acc = __builtin_riscv_ventus_mma_m16n16k16_row_col_f32_bf16_bf16_f32(
        a_frag,
        b_frag,
        acc);
  }

  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 0 * 32 + lane, acc.s0);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 1 * 32 + lane, acc.s1);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 2 * 32 + lane, acc.s2);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 3 * 32 + lane, acc.s3);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 4 * 32 + lane, acc.s4);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 5 * 32 + lane, acc.s5);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 6 * 32 + lane, acc.s6);
  store_bf16_value(out, m, n, out_stride0, out_stride1, out_offset, row_base, col_base, 7 * 32 + lane, acc.s7);
}
