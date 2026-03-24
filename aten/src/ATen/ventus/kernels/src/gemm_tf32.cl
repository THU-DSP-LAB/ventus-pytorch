/* gemm_tf32.cl — tiled GEMM using TF32 MMA (m16n16k8)
 *
 * D = A @ B + bias  (when has_bias=1)
 * D = A @ B         (when has_bias=0)
 *
 * A tiles: row-major m16×k8, one TF32 per register
 * B tiles: col-major k8×n16, one TF32 per register
 * C/D tiles: m16×n16, fp32 accumulate
 *
 * Uses __builtin_riscv_ventus_mma_m16n16k8_row_col_f32_tf32_tf32_f32
 */
__kernel void gemm_tf32(
    __global const uint *a_tiles,
    __global const uint *b_tiles,
    __global const float *bias,
    __global float *out_tiles,
    const int total_tiles,
    const int n_tiles,
    const int k_tiles,
    const int has_bias) {
  int tid = get_global_id(0);
  int lane = tid & 31;
  int tile_idx = tid >> 5;
  if (tile_idx >= total_tiles) {
    return;
  }
  int m_tile = tile_idx / n_tiles;
  int n_tile = tile_idx % n_tiles;

  float bias_value = has_bias ? bias[n_tile * 16 + (lane & 15)] : 0.0f;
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
    acc = __builtin_riscv_ventus_mma_m16n16k8_row_col_f32_tf32_tf32_f32(a, b, acc);
  }

  ((__global float8 *)out_tiles)[tile_idx * 32 + lane] = acc;
}
