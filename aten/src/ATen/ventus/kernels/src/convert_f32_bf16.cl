/* convert_f32_bf16.cl — FP32 to BF16 conversion
 * Each thread converts 2 FP32 elements to 1 packed BF16x2 uint32.
 * Uses __builtin_riscv_ventus_vcvt_bf16_fp32
 */
kernel void
vec_f32_to_bf16(__global const float* in,
                __global uint* out,
                unsigned int n)
{
  unsigned int gid = get_global_id(0);
  unsigned int idx = gid * 2;
  if (idx >= n) return;
  uint lo = __builtin_riscv_ventus_vcvt_bf16_fp32(in[idx]);
  uint hi = (idx + 1 < n) ? __builtin_riscv_ventus_vcvt_bf16_fp32(in[idx + 1]) : 0u;
  out[gid] = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
}
