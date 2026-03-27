/* vecdiv_f16.cl — packed FP16x2 vector division
 * Uses SFU reciprocal approximation and packed FP16x2 multiply.
 */
kernel void
vecdiv_f16(__global const uint* a,
           __global const uint* b,
           __global uint* c,
           unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  uint inv = __builtin_riscv_ventus_vrcp_approx_f16x2(b[gid]);
  c[gid] = __builtin_riscv_ventus_vmul_f16x2(a[gid], inv);
}
