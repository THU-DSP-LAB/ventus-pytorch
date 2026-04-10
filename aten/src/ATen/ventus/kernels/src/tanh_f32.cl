/* tanh_f32.cl — tanh activation (float32)
 * out[i] = tanh(a[i])
 * Uses VentusTanh SFU instruction via __builtin_riscv_ventus_vtanh_approx_f32
 */
kernel void
vectanh_f32 (__global const float *a,
	 __global float *c,
	 unsigned int n)
{
  unsigned int gid = get_global_id(0);
  if (gid >= n) return;
  c[gid] = __builtin_riscv_ventus_vtanh_approx_f32(a[gid]);
}
