#include <ATen/ventus/VentusAllocator.h>
#include <ATen/ventus/VentusRuntime.h>
#include <c10/util/Exception.h>

namespace at::ventus {
namespace {

struct VentusAllocator final : c10::Allocator {
  VentusAllocator() = default;

  c10::DataPtr allocate(size_t nbytes) override {
    return at::ventus::runtime::allocateDataPtr(nbytes, 0);
  }

  void copy_data(void* dest, const void* src, std::size_t count) const final {
    TORCH_CHECK(false, "Ventus allocator does not support raw host copy_data; use Ventus runtime copy helpers instead");
  }
};

VentusAllocator allocator;

struct VentusAllocatorInitializer {
  VentusAllocatorInitializer() {
    c10::SetAllocator(c10::kVentus, &allocator, 0);
  }
};

VentusAllocatorInitializer allocator_initializer;

} // namespace

c10::Allocator* getVentusAllocator() {
  return &allocator;
}

} // namespace at::ventus
