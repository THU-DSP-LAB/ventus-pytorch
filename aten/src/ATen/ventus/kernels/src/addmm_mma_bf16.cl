/* addmm_mma_bf16.cl — BF16 MMA GEMM kernel (m16n16k16)
 * Same structure as addmm_mma.cl but uses BF16 MMA intrinsic.
 * Input tiles are packed BF16x2 (uint32 per pair).
 * Output accumulator is FP32 (float8).
 */
__kernel void addmm_mma_bf16(
    __global const uint *a_tiles,
    __global const uint *b_tiles,
    __global const float *bias,
    __global float *out_tiles,
    const int total_tiles,
    const int n_tiles,
    const int k_tiles) {
  int tid = get_global_id(0);
  int lane = tid & 31;
  int tile_idx = tid >> 5;
  if (tile_idx >= total_tiles) {
    return;
  }
  int m_tile = tile_idx / n_tiles;
  int n_tile = tile_idx % n_tiles;

  float bias_value = bias[n_tile * 16 + (lane & 15)];
  float8 acc = (float8)(bias_value);

  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    int a_tile_idx = m_tile * k_tiles + k_tile;
    int b_tile_idx = n_tile * k_tiles + k_tile;

    int a_base = a_tile_idx * 128 + lane * 4;
    int b_base = b_tile_idx * 128 + lane * 4;

    uint4 a = (uint4)(a_tiles[a_base + 0], a_tiles[a_base + 1],
                      a_tiles[a_base + 2], a_tiles[a_base + 3]);
    uint4 b = (uint4)(b_tiles[b_base + 0], b_tiles[b_base + 1],
                      b_tiles[b_base + 2], b_tiles[b_base + 3]);
    acc = __builtin_riscv_ventus_mma_m16n16k16_row_col_f32_bf16_bf16_f32(a, b, acc);
  }

  ((__global float8 *)out_tiles)[tile_idx * 32 + lane] = acc;
}
