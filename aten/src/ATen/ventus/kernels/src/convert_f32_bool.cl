/* convert_f32_bool.cl — FP32 to bool conversion */
kernel void
vec_f32_to_bool(__global const float* in,
                __global uchar* out,
                unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = (uchar)(in[gid] != 0.0f);
}
