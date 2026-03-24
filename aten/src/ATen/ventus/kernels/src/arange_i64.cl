/* arange_i64.cl — int64 sequence generation
 * out[i] = start + i * step  (int64, stored as 2 × uint32)
 */
kernel void
vecarange_i64(__global const long* args,   /* [start, step] */
              __global long* out,
              unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = args[0] + (long)gid * args[1];
}
