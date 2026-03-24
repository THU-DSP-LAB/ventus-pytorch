/* gelu_f32.cl — GELU activation (float32)
 * out[i] = gelu(self[i])
 * Uses VentusGELU SFU instruction via __builtin_riscv_ventus_vgelu_approx_f32
 */
kernel void
vecgelu_f32(__global const float* self,
            __global float* out,
            unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = __builtin_riscv_ventus_vgelu_approx_f32(self[gid]);
}
