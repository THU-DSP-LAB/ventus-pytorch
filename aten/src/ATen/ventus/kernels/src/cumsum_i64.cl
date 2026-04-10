kernel void
veccumsum_i64(__global const long *a,
          __global long *c,
          unsigned int outer_size,
          unsigned int reduce_size,
          unsigned int inner_size) {
  unsigned int group = get_group_id(0);
  if (get_local_id(0) != 0) {
    return;
  }
  unsigned int output_size = outer_size * reduce_size * inner_size;
  if (group >= output_size) {
    return;
  }
  unsigned int chunk = reduce_size * inner_size;
  unsigned int outer_index = chunk == 0u ? 0u : group / chunk;
  unsigned int remainder = chunk == 0u ? 0u : group % chunk;
  unsigned int reduce_index = inner_size == 0u ? 0u : remainder / inner_size;
  unsigned int inner_index = inner_size == 0u ? 0u : remainder % inner_size;
  unsigned int base = outer_index * chunk + inner_index;
  long acc = 0l;
  for (unsigned int r = 0u; r <= reduce_index; ++r) {
    acc += a[base + r * inner_size];
  }
  c[group] = acc;
}
