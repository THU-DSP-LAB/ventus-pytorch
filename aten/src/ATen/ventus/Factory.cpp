#include <ATen/Context.h>
#include <ATen/EmptyTensor.h>
#include <ATen/InferSize.h>
#include <ATen/Tensor.h>
#include <ATen/TensorUtils.h>
#include <ATen/native/ResizeCommon.h>
#include <ATen/ventus/VentusAllocator.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/SymIntArrayRef.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/strides.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

Tensor alias_with_sizes_and_strides(
    const Tensor& self,
    IntArrayRef sizes,
    IntArrayRef strides,
    std::optional<int64_t> storage_offset = std::nullopt) {
  auto result = at::detail::make_tensor<TensorImpl>(
      c10::TensorImpl::VIEW,
      Storage(self.storage()),
      self.key_set(),
      self.dtype());
  auto* impl = result.unsafeGetTensorImpl();
  impl->set_storage_offset(storage_offset.value_or(self.storage_offset()));
  impl->set_sizes_and_strides(sizes, strides);
  return result;
}

Tensor empty_memory_format(
    const IntArrayRef sizes,
    const std::optional<ScalarType> dtype,
    const std::optional<c10::Layout> layout,
    const std::optional<Device> device,
    const std::optional<bool> pin_memory,
    const std::optional<MemoryFormat> memory_format) {
  TORCH_CHECK(
      !pin_memory.has_value() || !*pin_memory,
      "Only dense CPU tensors can be pinned");
  TORCH_CHECK(
      !layout.has_value() || *layout == Layout::Strided,
      "Ventus empty.memory_format only accepts strided layout");

  at::globalContext().lazyInitDevice(kVentus);
  const auto resolved_device = device_or_default(device);
  TORCH_INTERNAL_ASSERT(resolved_device.is_ventus());
  const c10::DeviceGuard device_guard(resolved_device);
  auto* allocator = at::ventus::getVentusAllocator();
  constexpr c10::DispatchKeySet ventus_dks(c10::DispatchKey::Ventus);
  return Tensor(at::detail::empty_generic(
      sizes,
      allocator,
      ventus_dks,
      dtype_or_default(dtype),
      memory_format));
}

Tensor empty_strided(
    const IntArrayRef sizes,
    const IntArrayRef strides,
    const std::optional<ScalarType> dtype,
    const std::optional<c10::Layout> layout,
    const std::optional<Device> device,
    const std::optional<bool> pin_memory) {
  TORCH_CHECK(
      !pin_memory.has_value() || !*pin_memory,
      "Only dense CPU tensors can be pinned");
  TORCH_CHECK(
      !layout.has_value() || *layout == Layout::Strided,
      "Ventus empty_strided only accepts strided layout");

  at::globalContext().lazyInitDevice(kVentus);
  const auto resolved_device = device_or_default(device);
  TORCH_INTERNAL_ASSERT(resolved_device.is_ventus());
  const c10::DeviceGuard device_guard(resolved_device);
  auto* allocator = at::ventus::getVentusAllocator();
  constexpr c10::DispatchKeySet ventus_dks(c10::DispatchKey::Ventus);
  return Tensor(at::detail::empty_strided_generic(
      sizes,
      strides,
      allocator,
      ventus_dks,
      dtype_or_default(dtype)));
}

Tensor as_strided_tensor(
    const Tensor& self,
    c10::SymIntArrayRef sym_size,
    c10::SymIntArrayRef sym_stride,
    std::optional<c10::SymInt> sym_storage_offset) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus as_strided expected self on Ventus but got ",
      self.device());
  auto size = C10_AS_INTARRAYREF_SLOW(sym_size);
  auto stride = C10_AS_INTARRAYREF_SLOW(sym_stride);
  std::optional<int64_t> storage_offset = sym_storage_offset.has_value()
      ? std::make_optional(sym_storage_offset->guard_int(__FILE__, __LINE__))
      : std::nullopt;
  return alias_with_sizes_and_strides(self, size, stride, storage_offset);
}

Tensor view_tensor(const Tensor& self, c10::SymIntArrayRef sym_size) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus view expected self on Ventus but got ",
      self.device());
  auto size = C10_AS_INTARRAYREF_SLOW(sym_size);
  auto inferred_size = at::infer_size_dv(size, self.numel());
  auto stride =
      at::detail::computeStride(self.sizes(), self.strides(), inferred_size);
  TORCH_CHECK(
      stride.has_value(),
      "view size is "
      "not compatible with input tensor's size and stride (at least one dimension"
      " spans across two contiguous subspaces). Use .reshape(...) instead.");
  return alias_with_sizes_and_strides(self, inferred_size, *stride);
}

Tensor reshape_alias_tensor(
    const Tensor& self,
    c10::SymIntArrayRef sym_size,
    c10::SymIntArrayRef sym_stride) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus _reshape_alias expected self on Ventus but got ",
      self.device());
  auto size = C10_AS_INTARRAYREF_SLOW(sym_size);
  auto stride = C10_AS_INTARRAYREF_SLOW(sym_stride);
  return alias_with_sizes_and_strides(self, size, stride);
}

Tensor contiguous_tensor(const Tensor& self, MemoryFormat memory_format) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus contiguous expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      memory_format == MemoryFormat::Contiguous,
      "Ventus contiguous currently only supports contiguous memory format");
  if (self.is_contiguous(memory_format) && self.storage_offset() == 0) {
    return self;
  }
  auto result = at::empty_strided(
      self.sizes(),
      c10::contiguous_strides(self.sizes()),
      self.options());
  result.copy_(self);
  return result;
}

void resize_bytes_ventus(StorageImpl* storage, size_t size_bytes) {
  TORCH_CHECK(storage->resizable(), "Trying to resize storage that is not resizable");
  auto* allocator = storage->allocator();
  TORCH_CHECK(allocator != nullptr, "Trying to resize storage without an allocator");

  if (size_bytes == 0) {
    storage->set_data_ptr_noswap(at::DataPtr(nullptr, storage->device()));
    storage->set_nbytes(0);
    return;
  }

  at::DataPtr new_data = allocator->allocate(size_bytes);
  if (storage->data_ptr()) {
    size_t copy_bytes = std::min(storage->nbytes(), size_bytes);
    if (copy_bytes > 0) {
      const auto& dst_buf = at::ventus::runtime::bufferFromDataPtr(new_data);
      const auto& src_buf = at::ventus::runtime::bufferFromDataPtr(storage->data_ptr());
      at::ventus::runtime::copyD2D(dst_buf, src_buf, copy_bytes);
    }
  }
  storage->set_data_ptr_noswap(std::move(new_data));
  storage->set_nbytes(size_bytes);
}

const Tensor& resize_ventus_(
    const Tensor& self,
    IntArrayRef size,
    std::optional<MemoryFormat> optional_memory_format) {
  if (self.has_names()) {
    return at::native::resize_named_tensor_(self, size, optional_memory_format);
  }
  auto* self_ = self.unsafeGetTensorImpl();
  // Early exit if nothing changed
  if (self_->sizes() == size && !optional_memory_format.has_value()) {
    return self;
  }

  const auto itemsize = self_->dtype().itemsize();
  const auto storage_offset = self_->storage_offset();
  self_->set_sizes_contiguous(size);
  size_t storage_size = at::detail::computeStorageNbytesContiguous(
      size, itemsize, storage_offset);

  // Only grow storage, never shrink
  if (self_->numel() != 0) {
    const Storage& storage = self_->unsafe_storage();
    TORCH_CHECK(storage, "Tensor: invalid null storage");
    if (storage_size > storage.nbytes()) {
      resize_bytes_ventus(storage.unsafeGetStorageImpl(), storage_size);
    }
  }

  if (optional_memory_format.has_value()) {
    auto memory_format = optional_memory_format.value();
    TORCH_CHECK(
        memory_format != MemoryFormat::Preserve,
        "Unsupported memory format ", memory_format);
    self_->empty_tensor_restride(memory_format);
  }
  return self;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("aten::empty.memory_format"),
      TORCH_FN(empty_memory_format));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::empty_strided"),
      TORCH_FN(empty_strided));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::as_strided"),
      TORCH_FN(as_strided_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::view"),
      TORCH_FN(view_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::_reshape_alias"),
      TORCH_FN(reshape_alias_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::contiguous"),
      TORCH_FN(contiguous_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::resize_"),
      TORCH_FN(resize_ventus_));
}

} // namespace at::native::ventus
