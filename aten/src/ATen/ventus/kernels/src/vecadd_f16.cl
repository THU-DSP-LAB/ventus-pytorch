/* vecadd_f16.cl — packed FP16x2 vector addition
 * Operates on pairs of FP16 values packed as uint32.
 * Uses __builtin_riscv_ventus_vadd_f16x2
 */
kernel void
vecadd_f16(__global const uint* a,
           __global const uint* b,
           __global uint* c,
           unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  c[gid] = __builtin_riscv_ventus_vadd_f16x2(a[gid], b[gid]);
}
