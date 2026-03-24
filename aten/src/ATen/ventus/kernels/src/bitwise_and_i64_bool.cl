kernel void
vecbitwiseandi64bool(__global const long* a,
                     __global const uchar* b,
                     __global long* c,
                     unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  c[gid] = a[gid] & (long)b[gid];
}
