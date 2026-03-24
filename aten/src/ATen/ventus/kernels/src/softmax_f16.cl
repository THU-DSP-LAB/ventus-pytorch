/* softmax_f16.cl — row-wise softmax for 2-D tensors (float16)
 *
 * Data stored as packed f16x2 (uint32).  cols must be even.
 * One workgroup per row; thread 0 handles the entire row serially.
 *
 * exp(x) = exp2(x * log2(e))  via VEX2_APPROX_F32 SFU
 * 1/x                         via VRCP_APPROX_F32 SFU
 * FP16 ↔ FP32                 via vcvt custom instructions
 *
 * cols_pairs = cols / 2   (number of uint32 words per row)
 */
#define M_LOG2E_F 1.4426950408889634f

static inline float decode_lo(unsigned int w) {
  return __builtin_riscv_ventus_vcvt_fp32_fp16(w & 0xffffu);
}
static inline float decode_hi(unsigned int w) {
  return __builtin_riscv_ventus_vcvt_fp32_fp16(w >> 16);
}
static inline unsigned int encode_f16x2(float lo, float hi) {
  unsigned int lo_bits = __builtin_riscv_ventus_vcvt_fp16_fp32(lo) & 0xffffu;
  unsigned int hi_bits = __builtin_riscv_ventus_vcvt_fp16_fp32(hi) & 0xffffu;
  return lo_bits | (hi_bits << 16);
}

kernel void
vecsoftmax_f16(__global const unsigned int* self,
               __global unsigned int* out,
               unsigned int rows,
               unsigned int cols_pairs)
{
  unsigned int row = get_group_id(0);
  if (get_local_id(0) != 0) return;
  if (row >= rows) return;

  __global const unsigned int* row_in  = self + row * cols_pairs;
  __global unsigned int*       row_out = out  + row * cols_pairs;

  /* Pass 1: find row maximum (in FP32) */
  float row_max = decode_lo(row_in[0]);
  {
    float h = decode_hi(row_in[0]);
    if (h > row_max) row_max = h;
  }
  for (unsigned int c = 1u; c < cols_pairs; ++c) {
    float lo = decode_lo(row_in[c]);
    float hi = decode_hi(row_in[c]);
    if (lo > row_max) row_max = lo;
    if (hi > row_max) row_max = hi;
  }

  /* Pass 2: exp(x - max) in FP32 via SFU, accumulate sum */
  float row_sum = 0.0f;
  for (unsigned int c = 0u; c < cols_pairs; ++c) {
    float lo = decode_lo(row_in[c]);
    float hi = decode_hi(row_in[c]);
    float exp_lo = __builtin_riscv_ventus_vex2_approx_f32((lo - row_max) * M_LOG2E_F);
    float exp_hi = __builtin_riscv_ventus_vex2_approx_f32((hi - row_max) * M_LOG2E_F);
    row_out[c] = encode_f16x2(exp_lo, exp_hi);
    row_sum += exp_lo + exp_hi;
  }

  /* Pass 3: normalise */
  float inv_sum = __builtin_riscv_ventus_vrcp_approx_f32(row_sum);
  for (unsigned int c = 0u; c < cols_pairs; ++c) {
    float lo = decode_lo(row_out[c]) * inv_sum;
    float hi = decode_hi(row_out[c]) * inv_sum;
    row_out[c] = encode_f16x2(lo, hi);
  }
}
