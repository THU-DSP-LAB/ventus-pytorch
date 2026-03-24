/* all_bool.cl — logical AND reduction over bool tensors.
 *
 * Mirror of any_bool.cl but with AND semantics:
 *   all([outer, reduce, inner]) → out[outer * inner]
 *
 * One workgroup per output element; thread 0 does the serial loop.
 * Uses SHUFFLE_BFLY pattern via get_local_id early-exit (same as any_bool).
 */
kernel void
vecallbool(__global const uchar* a,
           __global uchar* out,
           uint outer_size,
           uint reduce_size,
           uint inner_size)
{
  uint group = get_group_id(0);
  if (get_local_id(0) != 0) return;

  uint output_size = outer_size * inner_size;
  if (group >= output_size) return;

  uint outer_index = inner_size == 0u ? 0u : group / inner_size;
  uint inner_index = inner_size == 0u ? 0u : group % inner_size;
  uint base = outer_index * reduce_size * inner_size + inner_index;

  uchar acc = 1u;
  for (uint r = 0u; r < reduce_size; ++r) {
    if (a[base + r * inner_size] == 0u) {
      acc = 0u;
      break;
    }
  }
  out[group] = acc;
}
