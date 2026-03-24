kernel void
vecnetensor_i64(__global const long* a,
                __global const long* b,
                __global uchar* out,
                unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  out[gid] = (uchar)(a[gid] != b[gid]);
}
