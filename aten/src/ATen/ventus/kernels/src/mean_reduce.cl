kernel void
vecmean_reduce(__global const float* a,
               __global float* out,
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
  float acc = 0.0f;
  for (uint r = 0u; r < reduce_size; ++r) {
    acc += a[base + r * inner_size];
  }
  out[group] = acc / (float)reduce_size;
}
