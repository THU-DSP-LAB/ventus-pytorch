#include <ATen/Operators.h>
#include <ATen/Tensor.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/index.h>
#include <ATen/ops/tril.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

Tensor index_select_tensor(
    const Tensor& self,
    int64_t dim,
    const Tensor& index) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus index_select expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      index.device().type() == kVentus,
      "Ventus index_select expected index on Ventus but got ",
      index.device());
  const auto s = ensure_contiguous_offset0(self);
  const auto idx = ensure_contiguous_offset0(index);
  TORCH_CHECK(
      at::ventus::runtime::canUseIndexSelectKernel(s, dim, idx),
      "Ventus index_select kernel requirements are not satisfied");
  const int64_t normalized_dim = at::maybe_wrap_dim(dim, s.dim());
  std::vector<int64_t> out_sizes;
  for (int64_t d = 0; d < s.dim(); ++d) {
    out_sizes.push_back(d == normalized_dim ? idx.numel() : s.size(d));
  }
  auto result = at::empty(out_sizes, s.options());
  at::ventus::runtime::launchIndexSelect(s, normalized_dim, idx, result);
  return result;
}

Tensor& arange_out_tensor(
    const Scalar& end,
    Tensor& out) {
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus arange.out expected out on Ventus but got ",
      out.device());
  const Scalar zero(0);
  const Scalar one(1);
  TORCH_CHECK(
      at::ventus::runtime::canUseArangeKernel(zero, end, one, out),
      "Ventus arange.out kernel requirements are not satisfied");
  const int64_t n = static_cast<int64_t>(end.toDouble());
  out.resize_({n});
  at::ventus::runtime::launchArange(zero, end, one, out);
  return out;
}

Tensor& arange_start_out_tensor(
    const Scalar& start,
    const Scalar& end,
    const Scalar& step,
    Tensor& out) {
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus arange.start_out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseArangeKernel(start, end, step, out),
      "Ventus arange.start_out kernel requirements are not satisfied");
  const double start_d = start.toDouble();
  const double end_d = end.toDouble();
  const double step_d = step.toDouble();
  TORCH_CHECK(step_d != 0.0, "Ventus arange: step must be non-zero");
  const int64_t n = static_cast<int64_t>(std::ceil((end_d - start_d) / step_d));
  TORCH_CHECK(n >= 0, "Ventus arange: invalid range");
  out.resize_({n});
  at::ventus::runtime::launchArange(start, end, step, out);
  return out;
}

Tensor& tril_out(const Tensor& self, int64_t diagonal, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus tril.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus tril.out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      self.dim() >= 2,
      "Ventus tril requires at least a 2D tensor, got ", self.dim(), "D");

  const auto orig_dtype = self.scalar_type();
  const auto orig_sizes = self.sizes().vec();
  const int64_t rows = orig_sizes[orig_sizes.size() - 2];
  const int64_t cols = orig_sizes[orig_sizes.size() - 1];

  // Cast to float if needed (kernel only supports float).
  auto input = (orig_dtype != kFloat) ? self.to(kFloat) : self;

  if (input.dim() > 2) {
    // Flatten batch dims: [..., rows, cols] → loop over 2D slices.
    const int64_t batch = input.numel() / (rows * cols);
    auto flat = ensure_contiguous_offset0(input.reshape({batch, rows, cols}));
    auto out_flat = at::empty_like(flat);
    for (int64_t i = 0; i < batch; ++i) {
      auto slice_in = ensure_contiguous_offset0(flat[i]);
      auto slice_out = at::empty({rows, cols}, slice_in.options());
      at::ventus::runtime::launchTril(slice_in, diagonal, slice_out);
      out_flat[i].copy_(slice_out);
    }
    auto result = out_flat.reshape(orig_sizes);
    if (orig_dtype != kFloat) result = result.to(orig_dtype);
    out.resize_(result.sizes());
    out.copy_(result);
  } else {
    auto s = ensure_contiguous_offset0(input);
    auto result = at::empty(s.sizes(), s.options());
    at::ventus::runtime::launchTril(s, diagonal, result);
    if (orig_dtype != kFloat) result = result.to(orig_dtype);
    out.resize_(result.sizes());
    out.copy_(result);
  }
  return out;
}

// Stage a Ventus tensor to CPU (D2H copy).
Tensor stage_to_cpu(const Tensor& t) {
  auto cpu = at::empty_strided(t.sizes(), t.strides(), t.options().device(kCPU));
  at::ventus::runtime::copyD2H(
      cpu.storage().mutable_data(),
      at::ventus::runtime::bufferFromTensor(t),
      cpu.storage().nbytes());
  return cpu;
}

// index.Tensor: advanced tensor indexing via D2H → CPU at::index → H2D.
Tensor index_tensor(
    const Tensor& self,
    const c10::List<::std::optional<Tensor>>& indices) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus index.Tensor expected self on Ventus but got ",
      self.device());

  auto cpu_self = stage_to_cpu(self);

  c10::List<::std::optional<Tensor>> cpu_indices;
  cpu_indices.reserve(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    ::std::optional<Tensor> idx = indices[i];
    if (idx.has_value() && idx->defined()) {
      cpu_indices.push_back(
          idx->device().type() == kVentus ? stage_to_cpu(*idx) : *idx);
    } else {
      cpu_indices.push_back(::std::nullopt);
    }
  }

  auto cpu_result = at::index(cpu_self, cpu_indices);

  auto result = at::empty_strided(
      cpu_result.sizes(), cpu_result.strides(),
      cpu_result.options().device(kVentus));
  at::ventus::runtime::copyH2D(
      at::ventus::runtime::bufferFromTensor(result),
      cpu_result.storage().data(),
      cpu_result.storage().nbytes());
  return result;
}

Tensor& index_tensor_out(
    const Tensor& self,
    const c10::List<::std::optional<Tensor>>& indices,
    Tensor& out) {
  auto result = index_tensor(self, indices);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("aten::index_select"),
      TORCH_FN(index_select_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::arange.out"),
      TORCH_FN(arange_out_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::arange.start_out"),
      TORCH_FN(arange_start_out_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::tril.out"),
      TORCH_FN(tril_out));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::index.Tensor"),
      TORCH_FN(index_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::index.Tensor_out"),
      TORCH_FN(index_tensor_out));
}

} // namespace at::native::ventus
