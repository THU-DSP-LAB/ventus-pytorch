/* vecdiv_bf16.cl — packed BF16x2 vector division
 * Uses SFU reciprocal approximation and packed BF16x2 multiply.
 */
kernel void
vecdiv_bf16(__global const uint* a,
            __global const uint* b,
            __global uint* c,
            unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  uint inv = __builtin_riscv_ventus_vrcp_approx_bf16x2(b[gid]);
  c[gid] = __builtin_riscv_ventus_vmul_bf16x2(a[gid], inv);
}
