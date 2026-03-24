/* convert_bf16_f32.cl — BF16 to FP32 conversion
 * Each thread converts 1 packed BF16x2 uint32 to 2 FP32 elements.
 * Uses __builtin_riscv_ventus_vcvt_fp32_bf16
 */
kernel void
vec_bf16_to_f32(__global const uint* in,
                __global float* out,
                unsigned int n)
{
  unsigned int gid = get_global_id(0);
  unsigned int idx = gid * 2;
  if (idx >= n) return;
  uint packed = in[gid];
  out[idx] = __builtin_riscv_ventus_vcvt_fp32_bf16(packed & 0xffffu);
  if (idx + 1 < n) {
    out[idx + 1] = __builtin_riscv_ventus_vcvt_fp32_bf16((packed >> 16) & 0xffffu);
  }
}
