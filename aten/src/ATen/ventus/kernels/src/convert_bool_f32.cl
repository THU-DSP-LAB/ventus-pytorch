/* convert_bool_f32.cl — bool to FP32 conversion */
kernel void
vec_bool_to_f32(__global const uchar* in,
                __global float* out,
                unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = in[gid] ? 1.0f : 0.0f;
}
