kernel void
vecrsubscalar_i64(__global const long* a,
                  __global const long* scalar,
                  __global const long* alpha,
                  __global long* out,
                  unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  out[gid] = scalar[0] - alpha[0] * a[gid];
}
