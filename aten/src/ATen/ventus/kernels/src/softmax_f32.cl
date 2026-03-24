/* softmax_f32.cl — row-wise softmax for 2-D tensors (float32)
 *
 * Computes softmax along the last dimension:
 *   out[r][c] = exp(self[r][c] - max_r) / sum_r(exp(self[r][c'] - max_r))
 *
 * One workgroup per row; thread 0 handles the entire row serially.
 * exp(x) = exp2(x * log2(e)) via VEX2_APPROX_F32 SFU
 * 1/x via VRCP_APPROX_F32 SFU
 */
#define M_LOG2E_F 1.4426950408889634f

kernel void
vecsoftmax_f32(__global const float* self,
               __global float* out,
               unsigned int rows,
               unsigned int cols)
{
  uint row = get_group_id(0);
  if (get_local_id(0) != 0) return;
  if (row >= rows) return;

  __global const float* row_in  = self + row * cols;
  __global float*       row_out = out  + row * cols;

  /* Pass 1: find row maximum */
  float row_max = row_in[0];
  for (uint c = 1u; c < cols; ++c)
    if (row_in[c] > row_max) row_max = row_in[c];

  /* Pass 2: exp(x - max) and accumulate sum */
  float row_sum = 0.0f;
  for (uint c = 0u; c < cols; ++c) {
    float v = __builtin_riscv_ventus_vex2_approx_f32((row_in[c] - row_max) * M_LOG2E_F);
    row_out[c] = v;
    row_sum += v;
  }

  /* Pass 3: normalise */
  float inv_sum = __builtin_riscv_ventus_vrcp_approx_f32(row_sum);
  for (uint c = 0u; c < cols; ++c)
    row_out[c] *= inv_sum;
}
