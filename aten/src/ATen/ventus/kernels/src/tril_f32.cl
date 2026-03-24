/* tril_f32.cl
 * Lower-triangular fill: out[r][c] = (c <= r + diagonal) ? self[r][c] : 0
 * self and out are row-major 2-D matrices of shape [rows, cols].
 * Each thread handles one element.
 */
kernel void
vectril_f32(__global const float* self,
            __global float* out,
            unsigned int rows,
            unsigned int cols,
            int diagonal)
{
  unsigned int gid = get_global_id(0);
  unsigned int total = rows * cols;
  if (gid >= total) return;
  unsigned int r = gid / cols;
  unsigned int c = gid % cols;
  out[gid] = ((int)c <= (int)r + diagonal) ? self[gid] : 0.0f;
}
