/* convert_i64_f32.cl — int64 to FP32 conversion without runtime libcalls
 *
 * Avoids `(float)long`, which lowers to `__floatdisf` on riscv32 and fails
 * to link in the flat-kernel toolchain. Build the float from two 32-bit parts:
 *   value = hi * 2^32 + lo
 */

static inline float u32_to_f32(uint x) {
  float result = (float)((int)(x & 0x7fffffffu));
  if (x & 0x80000000u) {
    result += 2147483648.0f;
  }
  return result;
}

kernel void
vec_i64_to_f32(__global const long* in,
               __global float* out,
               unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;

  long value = in[gid];
  int neg = value < 0;
  ulong bits = (ulong)value;
  ulong mag = neg ? (~bits + 1ul) : bits;
  uint lo = (uint)(mag & 0xfffffffful);
  uint hi = (uint)(mag >> 32);

  float result = u32_to_f32(hi) * 4294967296.0f + u32_to_f32(lo);
  out[gid] = neg ? -result : result;
}
