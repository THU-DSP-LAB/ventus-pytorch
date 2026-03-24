#pragma once

#include <ATen/detail/AcceleratorHooksInterface.h>
#include <ATen/ventus/VentusRuntime.h>

#include <c10/core/Allocator.h>
#include <c10/core/Device.h>
#include <c10/util/Exception.h>
#include <c10/util/Registry.h>

C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wunused-parameter")

namespace at {

struct TORCH_API VentusHooksInterface : AcceleratorHooksInterface {
  ~VentusHooksInterface() override = default;

  bool isBuilt() const override {
    return false;
  }

  bool isAvailable() const override {
    return false;
  }

  void init() const override {
    at::ventus::runtime::initialize();
  }

  virtual bool hasVentus() const {
    return false;
  }

  DeviceIndex deviceCount() const override {
    return 0;
  }

  bool hasPrimaryContext(DeviceIndex /*device_index*/) const override {
    return false;
  }

  const Generator& getDefaultGenerator(
      [[maybe_unused]] DeviceIndex device_index = -1) const override {
    TORCH_CHECK(false, "Cannot get default Ventus generator without ATen_ventus library.");
  }

  Generator getNewGenerator(
      [[maybe_unused]] DeviceIndex device_index = -1) const override {
    TORCH_CHECK(false, "Cannot get Ventus generator without ATen_ventus library.");
  }

  Device getDeviceFromPtr(void* data) const override {
    TORCH_CHECK(false, "Cannot get device of pointer on Ventus without ATen_ventus library.");
  }

  Allocator* getPinnedMemoryAllocator() const override {
    TORCH_CHECK(false, "Cannot get Ventus pinned memory allocator without ATen_ventus library.");
  }

  bool isPinnedPtr(const void* data) const override {
    return false;
  }
};

struct TORCH_API VentusHooksArgs {};

TORCH_DECLARE_REGISTRY(VentusHooksRegistry, VentusHooksInterface, VentusHooksArgs);
#define REGISTER_VENTUS_HOOKS(clsname) \
  C10_REGISTER_CLASS(VentusHooksRegistry, clsname, clsname)

namespace detail {
TORCH_API const VentusHooksInterface& getVentusHooks();
} // namespace detail

} // namespace at

C10_DIAGNOSTIC_POP()
