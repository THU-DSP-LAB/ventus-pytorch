/* layer_norm_f32.cl — LayerNorm (float32)
 *
 * One workgroup per row (token position).
 * Thread 0 handles the entire row serially.
 *
 * For each row:
 *   mean = sum(x) / norm_size
 *   var  = sum((x - mean)^2) / norm_size
 *   rstd = rsqrt(var + eps)          via VRSQRT SFU
 *   out  = (x - mean) * rstd * weight + bias
 */
kernel void
veclayernormf32(__global const float* input,
                __global const float* weight,
                __global const float* bias,
                __global float* output,
                __global float* mean_out,
                __global float* rstd_out,
                unsigned int num_rows,
                unsigned int norm_size,
                unsigned int eps_bits)
{
  uint row = get_group_id(0);
  if (get_local_id(0) != 0) return;
  if (row >= num_rows) return;

  float eps = as_float(eps_bits);

  __global const float* row_in  = input + row * norm_size;
  __global float*       row_out = output + row * norm_size;

  /* Pass 1: mean */
  float sum = 0.0f;
  for (uint i = 0u; i < norm_size; ++i)
    sum += row_in[i];
  float mean = sum / (float)norm_size;

  /* Pass 2: variance */
  float var_sum = 0.0f;
  for (uint i = 0u; i < norm_size; ++i) {
    float diff = row_in[i] - mean;
    var_sum += diff * diff;
  }
  float var = var_sum / (float)norm_size;
  float rstd = __builtin_riscv_ventus_vrsqrt_approx_f32(var + eps);

  /* Pass 3: normalize + scale + shift */
  for (uint i = 0u; i < norm_size; ++i)
    row_out[i] = (row_in[i] - mean) * rstd * weight[i] + bias[i];

  mean_out[row] = mean;
  rstd_out[row] = rstd;
}
