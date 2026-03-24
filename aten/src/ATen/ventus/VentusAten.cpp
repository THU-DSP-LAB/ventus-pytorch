#include <ATen/ventus/VentusAten.h>

#include <torch/library.h>

namespace at::ventus {

bool is_available() {
  return false;
}

} // namespace at::ventus

TORCH_LIBRARY_IMPL(aten, Ventus, m) {}
