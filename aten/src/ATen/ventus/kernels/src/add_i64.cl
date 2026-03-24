kernel void
vecadd_i64(__global const long* a,
           __global const long* b,
           __global long* out,
           unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = a[gid] + b[gid];
}
