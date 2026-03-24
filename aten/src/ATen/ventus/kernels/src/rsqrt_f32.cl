/* rsqrt_f32.cl — reciprocal square root (float32)
 * out[i] = 1 / sqrt(self[i])
 * Uses VentusRSQRT SFU instruction via __builtin_riscv_ventus_vrsqrt_approx_f32
 */
kernel void
vecrsqrt_f32(__global const float* self,
             __global float* out,
             unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = __builtin_riscv_ventus_vrsqrt_approx_f32(self[gid]);
}
