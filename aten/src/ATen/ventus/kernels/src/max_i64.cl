kernel void
vecmax_i64(__global const long* a,
           __global long* out,
           uint outer_size,
           uint reduce_size,
           uint inner_size) {
  uint group = get_group_id(0);
  if (get_local_id(0) != 0) {
    return;
  }
  uint output_size = outer_size * inner_size;
  if (group >= output_size) {
    return;
  }
  uint outer_index = inner_size == 0u ? 0u : group / inner_size;
  uint inner_index = inner_size == 0u ? 0u : group % inner_size;
  uint base = outer_index * reduce_size * inner_size + inner_index;
  long current = a[base];
  for (uint r = 1u; r < reduce_size; ++r) {
    long candidate = a[base + r * inner_size];
    if (candidate > current) {
      current = candidate;
    }
  }
  out[group] = current;
}
