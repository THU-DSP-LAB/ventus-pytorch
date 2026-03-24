kernel void
vecargmax_f32(__global const float* a,
              __global long* out,
              uint outer_size,
              uint reduce_size) {
  uint group = get_group_id(0);
  if (get_local_id(0) != 0) {
    return;
  }
  if (group >= outer_size) {
    return;
  }
  uint base = group * reduce_size;
  float current = a[base];
  uint winner = 0u;
  for (uint r = 1u; r < reduce_size; ++r) {
    float candidate = a[base + r];
    if (candidate > current) {
      current = candidate;
      winner = r;
    }
  }
  out[group] = (long)winner;
}
