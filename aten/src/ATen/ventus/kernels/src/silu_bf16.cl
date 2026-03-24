/* silu_bf16.cl — packed BF16x2 SiLU activation
 * Uses __builtin_riscv_ventus_vsilu_approx_bf16x2
 */
kernel void
vecsilu_bf16(__global const uint* self,
             __global uint* out,
             unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  out[gid] = __builtin_riscv_ventus_vsilu_approx_bf16x2(self[gid]);
}
