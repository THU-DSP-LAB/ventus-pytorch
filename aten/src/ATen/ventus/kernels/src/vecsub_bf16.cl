/* vecsub_bf16.cl — packed BF16x2 vector subtraction
 * a - b = a + (-b), negate b by flipping sign bits of both lanes.
 * Uses __builtin_riscv_ventus_vadd_bf16x2
 */
kernel void
vecsub_bf16(__global const uint* a,
            __global const uint* b,
            __global uint* c,
            unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  c[gid] = __builtin_riscv_ventus_vadd_bf16x2(a[gid], b[gid] ^ 0x80008000u);
}
