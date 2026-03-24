#pragma once

#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/macros/Export.h>

namespace c10::impl {

struct C10_API VentusGuardImpl final : DeviceGuardImplInterface {
  static constexpr DeviceType static_type = DeviceType::Ventus;

  VentusGuardImpl() = default;

  explicit VentusGuardImpl(DeviceType t) {
    TORCH_INTERNAL_ASSERT(t == DeviceType::Ventus);
  }

  DeviceType type() const override {
    return DeviceType::Ventus;
  }

  Device exchangeDevice(Device d) const override {
    TORCH_CHECK(d.is_ventus(), "Expected a Ventus device, but got ", d);
    return Device(DeviceType::Ventus, -1);
  }

  Device getDevice() const override {
    return Device(DeviceType::Ventus, -1);
  }

  void setDevice(Device d) const override {
    TORCH_CHECK(d.is_ventus(), "Expected a Ventus device, but got ", d);
  }

  void uncheckedSetDevice(Device /*d*/) const noexcept override {}

  Stream getStream(Device d) const noexcept override {
    return Stream(Stream::DEFAULT, Device(DeviceType::Ventus, d.index()));
  }

  Stream getDefaultStream(Device d) const override {
    return Stream(Stream::DEFAULT, Device(DeviceType::Ventus, d.index()));
  }

  Stream getNewStream(Device d, int priority = 0) const override {
    (void)priority;
    return Stream(Stream::DEFAULT, Device(DeviceType::Ventus, d.index()));
  }

  Stream exchangeStream(Stream s) const noexcept override {
    return Stream(Stream::DEFAULT, Device(DeviceType::Ventus, s.device_index()));
  }

  DeviceIndex deviceCount() const noexcept override {
    return 0;
  }

  bool queryStream(const Stream& /*stream*/) const override {
    return true;
  }

  void synchronizeStream(const Stream& /*stream*/) const override {}

  void synchronizeDevice(const DeviceIndex /*device_index*/) const override {}
};

} // namespace c10::impl
