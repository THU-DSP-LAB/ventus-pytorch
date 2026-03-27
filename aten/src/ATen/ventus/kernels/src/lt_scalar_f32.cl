kernel void
vecltscalar_f32(__global const float* a,
                __global const float* scalar,
                __global uchar* c,
                unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  c[gid] = (uchar)(a[gid] < scalar[0]);
}
