kernel void
vecbitwisenotbool(__global const uchar* a,
                  __global uchar* c,
                  unsigned int n) {
  unsigned int gid = get_global_id(0);
  if (gid >= n) {
    return;
  }
  c[gid] = (uchar)(a[gid] == 0);
}
