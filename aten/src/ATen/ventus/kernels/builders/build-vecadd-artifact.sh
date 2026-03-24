#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KERNELS_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
VENTUS_PYTORCH_DIR=${VENTUS_PYTORCH_DIR:-$(cd "${KERNELS_DIR}/../../../../.." && pwd)}
VENTUS_INSTALL_PREFIX=${VENTUS_INSTALL_PREFIX:-${VENTUS_PYTORCH_DIR}/../install}
LLVM_DIR=${LLVM_DIR:-${VENTUS_PYTORCH_DIR}/../llvm}
VENTUS_BACKEND=${VENTUS_BACKEND:-rtlsim}
NUM_WARP=${NUM_WARP:-}
NUM_THREAD=${NUM_THREAD:-}
VENTUS_KERNEL_PROFILE=${VENTUS_KERNEL_PROFILE:-}
VENTUS_KERNEL_BUILD_STRICT=${VENTUS_KERNEL_BUILD_STRICT:-0}
VENTUS_KERNEL_COMPILE_OBJECT=${VENTUS_KERNEL_COMPILE_OBJECT:-1}
VENTUS_KERNEL_INSTALL_DIR=${VENTUS_KERNEL_INSTALL_DIR:-${VENTUS_PYTORCH_DIR}/torch/share/ventus/kernels}
VENTUS_KERNEL_BUILD_DIR=${VENTUS_KERNEL_BUILD_DIR:-${VENTUS_PYTORCH_DIR}/build/ventus-kernels}
VENTUS_KERNEL_GENERATOR=${VENTUS_KERNEL_GENERATOR:-${KERNELS_DIR}/generators/generate-vecadd-artifact.py}

canonical_backend() {
  case "$1" in
    rtl|rtlsim|gpgpu) echo "rtlsim" ;;
    cycle|cyclesim|systemc|simulator) echo "cyclesim" ;;
    spike|isa) echo "spike" ;;
    *) echo "$1" ;;
  esac
}

fail_or_warn() {
  local message="$1"
  if [[ "${VENTUS_KERNEL_BUILD_STRICT}" == "1" ]]; then
    echo "[ventus-kernels] ERROR: ${message}" >&2
    exit 1
  fi
  echo "[ventus-kernels] WARNING: ${message}" >&2
}

derive_profile() {
  if [[ -n "${VENTUS_KERNEL_PROFILE}" ]]; then
    echo "${VENTUS_KERNEL_PROFILE}"
    return
  fi
  if [[ -n "${NUM_WARP}" && -n "${NUM_THREAD}" ]]; then
    echo "${NUM_WARP}w${NUM_THREAD}t"
    return
  fi
  echo "default"
}

BACKEND=$(canonical_backend "${VENTUS_BACKEND}")
PROFILE=$(derive_profile)
KERNEL_SRC="${KERNELS_DIR}/src/vecadd.cl"
PROFILE_SEED_DIR="${KERNELS_DIR}/vecadd/${BACKEND}/${PROFILE}"
BUILD_OUTPUT_DIR="${VENTUS_KERNEL_BUILD_DIR}/vecadd/${BACKEND}/${PROFILE}"
INSTALL_OUTPUT_DIR="${VENTUS_KERNEL_INSTALL_DIR}/vecadd/${BACKEND}/${PROFILE}"
CLANG_BIN=${VENTUS_CLANG_BIN:-${VENTUS_INSTALL_PREFIX}/bin/clang}
OBJDUMP_BIN=${VENTUS_LLVM_OBJDUMP_BIN:-${VENTUS_INSTALL_PREFIX}/bin/llvm-objdump}
CRT0_OBJ=${VENTUS_INSTALL_PREFIX}/lib/crt0.o
WORKITEM_SRC=${LLVM_DIR}/libclc/riscv32/lib/workitem/get_global_id.cl
LIBCLC_INCLUDE=${LLVM_DIR}/libclc/generic/include
LDSCRIPT=${LLVM_DIR}/utils/ldscripts/ventus/elf32lriscv.ld

mkdir -p "${BUILD_OUTPUT_DIR}" "${INSTALL_OUTPUT_DIR}"

if [[ ! -f "${KERNEL_SRC}" ]]; then
  echo "[ventus-kernels] ERROR: kernel source not found: ${KERNEL_SRC}" >&2
  exit 1
fi

if [[ -z "${NUM_WARP}" || -z "${NUM_THREAD}" ]]; then
  if [[ "${PROFILE}" =~ ^([0-9]+)w([0-9]+)t$ ]]; then
    NUM_WARP="${BASH_REMATCH[1]}"
    NUM_THREAD="${BASH_REMATCH[2]}"
  else
    fail_or_warn "NUM_WARP and NUM_THREAD must be set to generate vecadd metadata/data"
    exit 0
  fi
fi

if [[ "${VENTUS_KERNEL_COMPILE_OBJECT}" == "1" ]]; then
  if [[ ! -x "${CLANG_BIN}" ]]; then
    fail_or_warn "clang not found at ${CLANG_BIN}; skipping object.riscv compilation"
  elif [[ ! -f "${CRT0_OBJ}" || ! -f "${WORKITEM_SRC}" || ! -f "${LDSCRIPT}" ]]; then
    fail_or_warn "toolchain support files are incomplete; expected ${CRT0_OBJ}, ${WORKITEM_SRC}, and ${LDSCRIPT}"
  else
    "${CLANG_BIN}" \
      -cl-std=CL2.0 \
      -target riscv32 \
      -mcpu=ventus-gpgpu \
      "${KERNEL_SRC}" \
      "${CRT0_OBJ}" \
      -L"${VENTUS_INSTALL_PREFIX}/lib" \
      -lworkitem \
      -I"${LIBCLC_INCLUDE}" \
      -nodefaultlibs \
      "${WORKITEM_SRC}" \
      -O1 \
      -Wl,-T,"${LDSCRIPT}" \
      -o "${BUILD_OUTPUT_DIR}/object.riscv"

    if [[ -x "${OBJDUMP_BIN}" ]]; then
      "${OBJDUMP_BIN}" -d --mattr=+v,+zfinx "${BUILD_OUTPUT_DIR}/object.riscv" > "${BUILD_OUTPUT_DIR}/object.dump" || true
    fi
  fi
fi

if [[ ! -f "${BUILD_OUTPUT_DIR}/object.riscv" ]]; then
  if [[ -f "${PROFILE_SEED_DIR}/object.riscv" ]]; then
    cp "${PROFILE_SEED_DIR}/object.riscv" "${BUILD_OUTPUT_DIR}/object.riscv"
  else
    fallback_object=$(find "${SCRIPT_DIR}/vecadd/${BACKEND}" -mindepth 2 -maxdepth 2 -name object.riscv | sort | head -n 1 || true)
    if [[ -n "${fallback_object}" ]]; then
      cp "${fallback_object}" "${BUILD_OUTPUT_DIR}/object.riscv"
      fail_or_warn "using bootstrap object seed ${fallback_object} for ${BACKEND}/${PROFILE}; rebuild artifacts with LLVM when available"
    else
      fail_or_warn "no compiled object.riscv or bootstrap seed is available for ${BACKEND}/${PROFILE}"
      exit 0
    fi
  fi
fi

if [[ ! -f "${BUILD_OUTPUT_DIR}/object.cl" ]]; then
  cp "${KERNEL_SRC}" "${BUILD_OUTPUT_DIR}/object.cl"
fi

if [[ ! -x "${VENTUS_KERNEL_GENERATOR}" ]]; then
  chmod +x "${VENTUS_KERNEL_GENERATOR}"
fi

python3 "${VENTUS_KERNEL_GENERATOR}" \
  --backend "${BACKEND}" \
  --profile "${PROFILE}" \
  --num-warp "${NUM_WARP}" \
  --num-thread "${NUM_THREAD}" \
  --object "${BUILD_OUTPUT_DIR}/object.riscv" \
  --output-dir "${BUILD_OUTPUT_DIR}" \
  --source "${KERNEL_SRC}"

for file_name in object.cl object.riscv object.dump vecadd_0.metadata vecadd_0.data; do
  if [[ -f "${BUILD_OUTPUT_DIR}/${file_name}" ]]; then
    cp "${BUILD_OUTPUT_DIR}/${file_name}" "${INSTALL_OUTPUT_DIR}/${file_name}"
  fi
done

echo "[ventus-kernels] backend=${BACKEND} profile=${PROFILE}"
echo "[ventus-kernels] source=${KERNEL_SRC}"
echo "[ventus-kernels] build=${BUILD_OUTPUT_DIR}"
echo "[ventus-kernels] install=${INSTALL_OUTPUT_DIR}"
