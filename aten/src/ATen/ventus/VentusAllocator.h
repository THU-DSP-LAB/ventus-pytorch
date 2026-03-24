#pragma once

#include <c10/core/Allocator.h>

namespace at::ventus {

TORCH_API c10::Allocator* getVentusAllocator();

} // namespace at::ventus
