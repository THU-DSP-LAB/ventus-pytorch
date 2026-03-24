/* vecmul_bf16.cl — packed BF16x2 vector multiplication
 * Operates on pairs of BF16 values packed as uint32.
 * Uses __builtin_riscv_ventus_vmul_bf16x2
 */
kernel void
vecmul_bf16(__global const uint* a,
            __global const uint* b,
            __global uint* c,
            unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  c[gid] = __builtin_riscv_ventus_vmul_bf16x2(a[gid], b[gid]);
}
