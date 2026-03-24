/* vecneg_bf16.cl — packed BF16x2 negation
 * Flip sign bits of both lanes via XOR 0x80008000.
 */
kernel void
vecneg_bf16(__global const uint* a,
            __global uint* out,
            unsigned int n_pairs)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n_pairs) return;
  out[gid] = a[gid] ^ 0x80008000u;
}
