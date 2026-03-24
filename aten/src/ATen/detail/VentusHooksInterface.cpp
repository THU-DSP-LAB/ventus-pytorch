#include <ATen/detail/VentusHooksInterface.h>

namespace at {
namespace detail {

const VentusHooksInterface& getVentusHooks() {
  auto create_impl = [] {
    auto hooks = VentusHooksRegistry()->Create("VentusHooks", VentusHooksArgs{});
    if (hooks) {
      return hooks;
    }
    return std::make_unique<VentusHooksInterface>();
  };
  static auto hooks = create_impl();
  return *hooks;
}

} // namespace detail

C10_DEFINE_REGISTRY(VentusHooksRegistry, VentusHooksInterface, VentusHooksArgs)

} // namespace at
