/* arange_f32.cl — sequence generation
 * out[i] = start + i * step  (float32)
 * start and step are passed via a 2-element float arg buffer.
 */
kernel void
vecarange_f32(__global const float* args,   /* [start, step] */
              __global float* out,
              unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  out[gid] = args[0] + (float)gid * args[1];
}
