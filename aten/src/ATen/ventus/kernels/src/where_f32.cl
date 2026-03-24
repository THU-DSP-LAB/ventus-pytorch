/* where_f32.cl
 * Conditional selection: out[i] = condition[i] ? self[i] : other[i]
 * condition is bool (uchar), self and other are float32.
 */
kernel void
vecwhere_f32(__global const uchar* condition,
             __global const float* self,
             __global const float* other,
             __global float* out,
             unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = condition[gid] ? self[gid] : other[gid];
}
