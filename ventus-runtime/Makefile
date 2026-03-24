RUNTIME_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
VM_IMAGE ?= $(RUNTIME_DIR)/ventus-runtime.qcow2
QEMU_BIN ?= qemu-system-x86_64
VM_MEMORY ?= 16G
VM_CPUS ?= 20
QEMU_CPU ?= $(if $(wildcard /dev/kvm),host,max)
QEMU_ACCEL := $(if $(wildcard /dev/kvm),-enable-kvm,)

.DEFAULT_GOAL := qemu

.PHONY: qemu

qemu:
	@command -v "$(QEMU_BIN)" >/dev/null 2>&1 || { echo "missing qemu binary: $(QEMU_BIN)" >&2; exit 1; }
	@test -f "$(VM_IMAGE)" || { echo "missing VM image: $(VM_IMAGE)" >&2; exit 1; }
	@"$(QEMU_BIN)" \
		$(QEMU_ACCEL) \
		-cpu "$(QEMU_CPU)" \
		-smp "$(VM_CPUS)" \
		-m "$(VM_MEMORY)" \
		-drive "file=$(VM_IMAGE),if=virtio,format=qcow2,discard=unmap,detect-zeroes=unmap" \
		-nographic
