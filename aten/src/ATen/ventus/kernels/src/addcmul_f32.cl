/* addcmul_f32.cl
 * out[i] = self[i] + value * t1[i] * t2[i]  (float32)
 * value is a scalar stored in value_ptr[0].
 */
kernel void
vecaddcmul_f32(__global const float* self,
               __global const float* t1,
               __global const float* t2,
               __global const float* value_ptr,
               __global float* out,
               unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = self[gid] + value_ptr[0] * t1[gid] * t2[gid];
}
