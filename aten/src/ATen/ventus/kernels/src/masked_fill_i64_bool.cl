kernel void
vecmaskedfilli64bool(__global const long* a,
                     __global const uchar* mask,
                     __global const long* scalar,
                     __global long* out,
                     unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  out[gid] = mask[gid] ? scalar[0] : a[gid];
}
