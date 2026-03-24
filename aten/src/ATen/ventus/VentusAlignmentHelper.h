#pragma once

#include <ATen/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>

namespace at::native::ventus {

// Returns `t` if already contiguous with storage_offset == 0, else a
// contiguous copy.  Works for any dtype; the result always has offset 0.
inline Tensor ensure_contiguous_offset0(const Tensor& t) {
  if (t.is_contiguous() && t.storage_offset() == 0)
    return t;
  // .contiguous() is a no-op on already-contiguous tensors even with offset != 0;
  // .clone() always creates a fresh allocation with offset 0.
  return t.contiguous().clone();
}

// Returns `t` contiguous and padded so that numel() is a multiple of
// `alignment` (default 64, matching Ventus wf_size * wg_size).  The
// padding elements are zero.  Pass the original numel in `original_numel`
// so the caller can narrow the output back after the kernel runs.
//
// Usage:
//   int64_t n = self.numel();
//   auto aligned = ensure_float_aligned(self);
//   // ... run kernel on aligned ...
//   auto result_trimmed = result.flatten().narrow(0, 0, n).reshape(self.sizes());
inline Tensor ensure_float_aligned(const Tensor& t, int64_t alignment = 64) {
  auto contig = ensure_contiguous_offset0(t);
  const int64_t n = contig.numel();
  if (n == 0) return contig;
  const int64_t aligned_n = ((n + alignment - 1) / alignment) * alignment;
  if (aligned_n == n) return contig;
  auto padded = at::zeros({aligned_n}, contig.options());
  padded.narrow(0, 0, n).copy_(contig.flatten());
  return padded;
}

} // namespace at::native::ventus
