/* index_select_f32.cl — gather along one dimension (float32)
 *
 * Selects slices of `self` along `dim` at positions given by `index`.
 * Conceptually:
 *   out[..., i, ...] = self[..., index[i], ...]  for each i in index
 *
 * We flatten the problem:
 *   Each output element out[g] corresponds to:
 *     outer = g / (index_len * inner)
 *     idx_i = (g / inner) % index_len
 *     inner_offset = g % inner
 *   And maps to:
 *     self[outer * (src_dim * inner) + index[idx_i] * inner + inner_offset]
 */
kernel void
vecindex_select_f32(__global const float* self,
                    __global const long* index,
                    __global float* out,
                    uint inner,       /* product of dims after `dim` */
                    uint src_dim,     /* size of self along `dim` */
                    uint index_len,   /* number of indices = output size along dim */
                    uint n)           /* total output elements */
{
  uint gid = get_global_id(0);
  if (gid >= n) return;

  uint outer = gid / (index_len * inner);
  uint idx_i = (gid / inner) % index_len;
  uint inner_off = gid % inner;

  long src_idx = index[idx_i];
  if (src_idx < 0) src_idx += (long)src_dim;

  uint src_pos = outer * (src_dim * inner) + (uint)src_idx * inner + inner_off;
  out[gid] = self[src_pos];
}
