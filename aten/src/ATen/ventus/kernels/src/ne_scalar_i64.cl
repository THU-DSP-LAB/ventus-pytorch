kernel void
vecnescalar_i64(__global const long* a,
                __global const long* scalar,
                __global uchar* c,
                unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  c[gid] = (uchar)(a[gid] != scalar[0]);
}
