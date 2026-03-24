kernel void
vecbitwiseandbool(__global const uchar* a,
                  __global const uchar* b,
                  __global uchar* c,
                  unsigned int n,
                  unsigned int out_size0,
                  unsigned int out_size1,
                  unsigned int out_size2,
                  unsigned int out_size3,
                  unsigned int a_stride0,
                  unsigned int a_stride1,
                  unsigned int a_stride2,
                  unsigned int a_stride3,
                  unsigned int b_stride0,
                  unsigned int b_stride1,
                  unsigned int b_stride2,
                  unsigned int b_stride3) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  unsigned int rem = gid;
  unsigned int i3 = out_size3 == 0u ? 0u : rem % out_size3;
  rem = out_size3 == 0u ? 0u : rem / out_size3;
  unsigned int i2 = out_size2 == 0u ? 0u : rem % out_size2;
  rem = out_size2 == 0u ? 0u : rem / out_size2;
  unsigned int i1 = out_size1 == 0u ? 0u : rem % out_size1;
  rem = out_size1 == 0u ? 0u : rem / out_size1;
  unsigned int i0 = rem;
  unsigned int a_index = i0 * a_stride0 + i1 * a_stride1 + i2 * a_stride2 + i3 * a_stride3;
  unsigned int b_index = i0 * b_stride0 + i1 * b_stride1 + i2 * b_stride2 + i3 * b_stride3;
  c[gid] = (uchar)(a[a_index] & b[b_index]);
}
