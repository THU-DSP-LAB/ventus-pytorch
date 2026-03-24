/* layer_norm_f16.cl — LayerNorm (float16)
 *
 * One workgroup per row (token position).
 * Thread 0 handles the entire row serially.
 *
 * Input/output/weight/bias are packed f16x2 (uint32).  norm_size must be even.
 * Mean/variance computed in FP32 for accuracy.
 * FP16 ↔ FP32 via vcvt custom instructions.
 *
 * norm_pairs = norm_size / 2
 */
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
veclayernormf16(__global const unsigned int* input,
                __global const unsigned int* weight,
                __global const unsigned int* bias,
                __global unsigned int* output,
                __global float* mean_out,
                __global float* rstd_out,
                unsigned int num_rows,
                unsigned int norm_pairs,
                unsigned int eps_bits)
{
  unsigned int row = get_group_id(0);
  if (get_local_id(0) != 0) return;
  if (row >= num_rows) return;

  float eps = as_float(eps_bits);

  __global const unsigned int* row_in  = input  + row * norm_pairs;
  __global unsigned int*       row_out = output + row * norm_pairs;

  unsigned int norm_size = norm_pairs * 2u;

  /* Pass 1: mean (FP32 accumulation) */
  float sum = 0.0f;
  for (unsigned int i = 0u; i < norm_pairs; ++i) {
    sum += decode_lo(row_in[i]);
    sum += decode_hi(row_in[i]);
  }
  float mean = sum / (float)norm_size;

  /* Pass 2: variance (FP32 accumulation) */
  float var_sum = 0.0f;
  for (unsigned int i = 0u; i < norm_pairs; ++i) {
    float lo = decode_lo(row_in[i]) - mean;
    float hi = decode_hi(row_in[i]) - mean;
    var_sum += lo * lo + hi * hi;
  }
  float var = var_sum / (float)norm_size;
  float rstd = __builtin_riscv_ventus_vrsqrt_approx_f32(var + eps);

  /* Pass 3: normalize + scale + shift → FP16 output */
  for (unsigned int i = 0u; i < norm_pairs; ++i) {
    float x_lo = (decode_lo(row_in[i]) - mean) * rstd;
    float x_hi = (decode_hi(row_in[i]) - mean) * rstd;
    float w_lo = decode_lo(weight[i]);
    float w_hi = decode_hi(weight[i]);
    float b_lo = decode_lo(bias[i]);
    float b_hi = decode_hi(bias[i]);
    row_out[i] = encode_f16x2(x_lo * w_lo + b_lo, x_hi * w_hi + b_hi);
  }

  mean_out[row] = mean;
  rstd_out[row] = rstd;
}
