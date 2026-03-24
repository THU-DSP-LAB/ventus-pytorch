/* pow_scalar_f32.cl
 * out[i] = base[i] ^ exponent  (float32, scalar exponent)
 *
 * Implementation: pow(b, e) = exp2(e * log2(|b|))
 * __builtin_riscv_ventus_vlg2_approx_f32 → VLG2_APPROX_F32 SFU
 * __builtin_riscv_ventus_vex2_approx_f32 → VEX2_APPROX_F32 SFU
 *
 * Special cases handled inline:
 *   exponent == 0  → 1.0
 *   exponent == 1  → b
 *   exponent == 2  → b * b  (exact)
 *   b == 0         → 0
 */
kernel void
vecpow_scalar_f32(__global const float* base,
                  __global const float* exp_ptr,
                  __global float* out,
                  unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;

  float b = base[gid];
  float e = exp_ptr[0];

  /* Integer exponent fast-paths */
  if (e == 0.0f) { out[gid] = 1.0f; return; }
  if (e == 1.0f) { out[gid] = b;    return; }
  if (e == 2.0f) { out[gid] = b * b; return; }

  /* General case via SFU: exp2(e * log2(|b|)) with sign handling */
  if (b == 0.0f) { out[gid] = 0.0f; return; }
  float ab = b < 0.0f ? -b : b;
  float log2_ab = __builtin_riscv_ventus_vlg2_approx_f32(ab);

  float sign = (b < 0.0f && (e == (float)(int)e) && ((int)e % 2 != 0)) ? -1.0f : 1.0f;
  out[gid] = sign * __builtin_riscv_ventus_vex2_approx_f32(e * log2_ab);
}
