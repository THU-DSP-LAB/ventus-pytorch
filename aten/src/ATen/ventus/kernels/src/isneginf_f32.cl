/* isneginf_f32.cl
 * out[i] = isinf(self[i]) && self[i] < 0.0f  (float32 → bool)
 */
kernel void
vecisneginf_f32(__global const float* self,
                __global uchar* out,
                unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  float v = self[gid];
  out[gid] = (uchar)(as_uint(v) == 0xFF800000u);
}
