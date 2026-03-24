kernel void
vecisini64(__global const uint* self_words,
           __global const uint* test_words,
           __global uchar* out,
           uint self_numel,
           uint test_numel,
           uint invert) {
  uint gid = get_global_id(0);
  if (gid >= self_numel) {
    return;
  }
  uint self_lo = self_words[gid * 2u];
  uint self_hi = self_words[gid * 2u + 1u];
  uchar found = 0u;
  for (uint idx = 0u; idx < test_numel; ++idx) {
    uint test_lo = test_words[idx * 2u];
    uint test_hi = test_words[idx * 2u + 1u];
    if (test_lo == self_lo && test_hi == self_hi) {
      found = 1u;
      break;
    }
  }
  uchar result = invert == 1u ? (uchar)(found == 0u) : found;
  out[gid] = result;
}
