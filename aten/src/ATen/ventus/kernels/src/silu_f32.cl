/* silu_f32.cl — SiLU activation (float32)
 * out[i] = silu(self[i]) = self[i] * sigmoid(self[i])
 * Uses VentusSiLU SFU instruction via __builtin_riscv_ventus_vsilu_approx_f32
 */
kernel void
vecsilu_f32(__global const float* self,
            __global float* out,
            unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = __builtin_riscv_ventus_vsilu_approx_f32(self[gid]);
}
