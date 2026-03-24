/* gelu_f16.cl — packed FP16x2 GELU activation
 * Uses __builtin_riscv_ventus_vgelu_approx_f16x2
 */
kernel void
vecgelu_f16(__global const uint* self,
            __global uint* out,
            unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  out[gid] = __builtin_riscv_ventus_vgelu_approx_f16x2(self[gid]);
}
