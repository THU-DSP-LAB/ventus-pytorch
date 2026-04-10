#include <ATen/Tensor.h>
#include <ATen/TensorIterator.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/native/Copy.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

void check_supported_pair(const Tensor& dst, const Tensor& src) {
  const auto dst_type = dst.device().type();
  const auto src_type = src.device().type();
  TORCH_CHECK(
      dst_type == kVentus || dst_type == kCPU,
      "Ventus runtime copy only supports CPU or Ventus destinations, got ",
      dst.device());
  TORCH_CHECK(
      src_type == kVentus || src_type == kCPU,
      "Ventus runtime copy only supports CPU or Ventus sources, got ",
      src.device());
}

Tensor make_cpu_stage_like(const Tensor& reference) {
  return at::empty_strided(
      reference.sizes(),
      reference.strides(),
      reference.options().device(kCPU));
}

Tensor stage_from_ventus(const Tensor& src) {
  // Copy the ENTIRE Ventus storage to CPU, then create a view with the same
  // sizes, strides, and storage_offset.  This is necessary because
  // bufferFromTensor returns the storage base address — views produced by
  // split/select/etc. carry a non-zero storage_offset that the old code
  // silently dropped, causing silent data corruption.
  const size_t full_storage_bytes = src.storage().nbytes();
  const int64_t storage_numel =
      static_cast<int64_t>(full_storage_bytes / src.element_size());
  auto cpu_backing = at::empty(
      {storage_numel}, src.options().device(kCPU));
  at::ventus::runtime::copyD2H(
      cpu_backing.storage().mutable_data(),
      at::ventus::runtime::bufferFromTensor(src),
      full_storage_bytes);
  return cpu_backing.as_strided(
      src.sizes(), src.strides(), src.storage_offset());
}

Tensor& copy_runtime(Tensor& dst, const Tensor& src, bool non_blocking) {
  (void)non_blocking;
  check_supported_pair(dst, src);

  if (dst.is_same(src)) {
    return dst;
  }

  if (dst.device().type() == kVentus && src.device().type() == kVentus) {
    TORCH_CHECK(
        dst.sizes().equals(src.sizes()),
        "Ventus device copy requires matching shapes, got dst=",
        dst.sizes(),
        " src=",
        src.sizes());

    if (dst.scalar_type() == src.scalar_type()) {
      if (dst.strides().equals(src.strides()) &&
          dst.storage_offset() == 0 && src.storage_offset() == 0) {
        const size_t copy_bytes = std::min(dst.storage().nbytes(), src.storage().nbytes());
        at::ventus::runtime::copyD2D(
            at::ventus::runtime::bufferFromTensor(dst),
            at::ventus::runtime::bufferFromTensor(src),
            copy_bytes);
        return dst;
      }
      if (at::ventus::runtime::canUseStridedCopyKernel(src, dst)) {
        at::ventus::runtime::launchStridedCopy(src, dst);
        return dst;
      }
    }

    if (at::ventus::runtime::canUseConvertKernel(src, dst.scalar_type()) &&
        dst.is_contiguous() && src.is_contiguous() &&
        dst.storage_offset() == 0 && src.storage_offset() == 0) {
      at::ventus::runtime::launchConvert(src, dst);
      return dst;
    }

    TORCH_CHECK(
        false,
        "Ventus device copy requires a device-native path; implicit CPU staging is disabled for Ventus->Ventus copy_. "
        "dst(sizes=",
        dst.sizes(),
        ", strides=",
        dst.strides(),
        ", offset=",
        dst.storage_offset(),
        ", dtype=",
        dst.scalar_type(),
        ") src(sizes=",
        src.sizes(),
        ", strides=",
        src.strides(),
        ", offset=",
        src.storage_offset(),
        ", dtype=",
        src.scalar_type(),
        ")");
  }

  auto cpu_src = src.device().type() == kVentus ? stage_from_ventus(src) : src;

  if (dst.device().type() == kVentus) {
    if (dst.storage_offset() == 0 && dst.is_contiguous()) {
      // Fast path: dst is a plain contiguous tensor, direct H2D.
      auto cpu_stage = make_cpu_stage_like(dst);
      cpu_stage.copy_(cpu_src, false);
      const size_t h2d_bytes = std::min(
          cpu_stage.storage().nbytes(),
          at::ventus::runtime::bufferFromTensor(dst).nbytes);
      at::ventus::runtime::copyH2D(
          at::ventus::runtime::bufferFromTensor(dst),
          cpu_stage.storage().data(),
          h2d_bytes);
    } else {
      // Slow path: dst is a view (non-zero offset or non-contiguous).
      // Read the full Ventus storage → modify the relevant portion on CPU → write back.
      const size_t full_bytes = dst.storage().nbytes();
      const int64_t storage_numel =
          static_cast<int64_t>(full_bytes / dst.element_size());
      auto cpu_full = at::empty({storage_numel}, dst.options().device(kCPU));
      at::ventus::runtime::copyD2H(
          cpu_full.storage().mutable_data(),
          at::ventus::runtime::bufferFromTensor(dst),
          full_bytes);
      auto cpu_view = cpu_full.as_strided(
          dst.sizes(), dst.strides(), dst.storage_offset());
      cpu_view.copy_(cpu_src, false);
      at::ventus::runtime::copyH2D(
          at::ventus::runtime::bufferFromTensor(dst),
          cpu_full.storage().data(),
          full_bytes);
    }
    return dst;
  }

  dst.copy_(cpu_src, false);
  return dst;
}

Tensor& copy_(Tensor& self, const Tensor& src, bool non_blocking) {
  return copy_runtime(self, src, non_blocking);
}

Tensor _copy_from(const Tensor& self, const Tensor& dst, bool non_blocking) {
  Tensor& mutable_dst = const_cast<Tensor&>(dst);
  return copy_runtime(mutable_dst, self, non_blocking);
}

Tensor _copy_from_and_resize(const Tensor& self, const Tensor& dst) {
  Tensor& mutable_dst = const_cast<Tensor&>(dst);
  TORCH_CHECK(
      mutable_dst.device().type() == kCPU ||
          mutable_dst.device().type() == kVentus,
      "Ventus _copy_from_and_resize only supports CPU or Ventus destinations");
  if (mutable_dst.device().type() == kCPU) {
    mutable_dst.resize_as_(self);
  } else {
    mutable_dst = at::empty_strided(
        self.sizes(),
        self.strides(),
        mutable_dst.options());
  }
  return copy_runtime(mutable_dst, self, false);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::copy_"), TORCH_FN(copy_));
  m.impl(TORCH_SELECTIVE_NAME("aten::_copy_from"), TORCH_FN(_copy_from));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::_copy_from_and_resize"),
      TORCH_FN(_copy_from_and_resize));
}

} // namespace at::native::ventus
