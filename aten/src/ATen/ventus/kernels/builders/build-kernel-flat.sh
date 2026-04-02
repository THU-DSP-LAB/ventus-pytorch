#!/usr/bin/env bash
set -euo pipefail

OP_NAME="${1:?Usage: build-kernel-flat.sh <op_name>}"
shift || true

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KERNELS_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
VENTUS_PYTORCH_DIR=${VENTUS_PYTORCH_DIR:-$(cd "${KERNELS_DIR}/../../../../.." && pwd)}
VENTUS_INSTALL_PREFIX=${VENTUS_INSTALL_PREFIX:-${VENTUS_PYTORCH_DIR}/../install}
LLVM_DIR=${LLVM_DIR:-${VENTUS_PYTORCH_DIR}/../llvm}
VENTUS_KERNEL_BUILD_STRICT=${VENTUS_KERNEL_BUILD_STRICT:-0}
VENTUS_KERNEL_COMPILE_OBJECT=${VENTUS_KERNEL_COMPILE_OBJECT:-1}
VENTUS_KERNEL_INSTALL_DIR=${VENTUS_KERNEL_INSTALL_DIR:-${VENTUS_PYTORCH_DIR}/torch/share/ventus/kernels}
VENTUS_KERNEL_BUILD_DIR=${VENTUS_KERNEL_BUILD_DIR:-${VENTUS_PYTORCH_DIR}/build/ventus-kernels}

FLAT_WG_SIZE=1
FLAT_WF_SIZE=32

source_basename="${OP_NAME}"
generator_basename="${OP_NAME//_/-}"
case "${OP_NAME}" in
  sum)
    source_basename="sum_reduce"
    generator_basename="sum"
    ;;
  mean)
    source_basename="mean_reduce"
    generator_basename="mean"
    ;;
  eq_scalar)
    source_basename="eq_scalar_i64"
    generator_basename="eq-scalar"
    ;;
  ne_scalar)
    source_basename="ne_scalar_i64"
    generator_basename="ne-scalar"
    ;;
  ne_tensor)
    source_basename="ne_tensor_i64"
    generator_basename="ne-tensor-i64"
    ;;
  lt_scalar)
    source_basename="lt_scalar_i64"
    generator_basename="lt-scalar"
    ;;
  rsub_scalar)
    source_basename="rsub_scalar_i64"
    generator_basename="rsub-scalar"
    ;;
esac

KERNEL_SRC="${KERNELS_DIR}/src/${source_basename}.cl"
VENTUS_KERNEL_GENERATOR="${KERNELS_DIR}/generators/generate-${generator_basename}-artifact.py"
BUILD_OUTPUT_DIR="${VENTUS_KERNEL_BUILD_DIR}/${OP_NAME}"
INSTALL_OUTPUT_DIR="${VENTUS_KERNEL_INSTALL_DIR}/${OP_NAME}"
CLANG_BIN=${VENTUS_CLANG_BIN:-${VENTUS_INSTALL_PREFIX}/bin/clang}
OBJDUMP_BIN=${VENTUS_LLVM_OBJDUMP_BIN:-${VENTUS_INSTALL_PREFIX}/bin/llvm-objdump}
CRT0_OBJ=${VENTUS_INSTALL_PREFIX}/lib/crt0.o
LIBCLC_WORKITEM_DIR=${LLVM_DIR}/libclc/riscv32/lib/workitem
LIBCLC_INCLUDE=${LLVM_DIR}/libclc/generic/include
LDSCRIPT=${LLVM_DIR}/utils/ldscripts/ventus/elf32lriscv.ld

fail_or_warn() {
  local message="$1"
  if [[ "${VENTUS_KERNEL_BUILD_STRICT}" == "1" ]]; then
    echo "[ventus-kernels] ERROR: ${message}" >&2
    exit 1
  fi
  echo "[ventus-kernels] WARNING: ${message}" >&2
}

warn() {
  echo "[ventus-kernels] WARNING: $1" >&2
}

rm -rf "${BUILD_OUTPUT_DIR}" "${INSTALL_OUTPUT_DIR}"
mkdir -p "${BUILD_OUTPUT_DIR}" "${INSTALL_OUTPUT_DIR}"

if [[ ! -f "${KERNEL_SRC}" ]]; then
  echo "[ventus-kernels] ERROR: kernel source not found: ${KERNEL_SRC}" >&2
  exit 1
fi

if [[ ! -x "${VENTUS_KERNEL_GENERATOR}" ]]; then
  echo "[ventus-kernels] ERROR: kernel generator not found: ${VENTUS_KERNEL_GENERATOR}" >&2
  exit 1
fi

if [[ "${VENTUS_KERNEL_COMPILE_OBJECT}" == "1" ]]; then
  if [[ ! -x "${CLANG_BIN}" ]]; then
    fail_or_warn "clang not found at ${CLANG_BIN}; skipping object.riscv compilation"
  elif [[ ! -f "${CRT0_OBJ}" || ! -d "${LIBCLC_WORKITEM_DIR}" || ! -f "${LDSCRIPT}" ]]; then
    fail_or_warn "toolchain support files incomplete; expected ${CRT0_OBJ}, ${LIBCLC_WORKITEM_DIR}, ${LDSCRIPT}"
  else
    mapfile -t WORKITEM_SRCS < <(find "${LIBCLC_WORKITEM_DIR}" -maxdepth 1 -type f -name '*.cl' | sort)
    if [[ ${#WORKITEM_SRCS[@]} -eq 0 ]]; then
      fail_or_warn "no libclc workitem helper sources found under ${LIBCLC_WORKITEM_DIR}"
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
        "${WORKITEM_SRCS[@]}" \
        -O1 \
        -Wl,-T,"${LDSCRIPT}" \
        -o "${BUILD_OUTPUT_DIR}/object.riscv"

      if [[ -x "${OBJDUMP_BIN}" ]]; then
        "${OBJDUMP_BIN}" -d --mattr=+v,+zfinx "${BUILD_OUTPUT_DIR}/object.riscv" > "${BUILD_OUTPUT_DIR}/object.dump" || true
      fi
    fi
  fi
fi

if [[ ! -f "${BUILD_OUTPUT_DIR}/object.riscv" ]]; then
  seed=$(
    {
      find "${KERNELS_DIR}/${OP_NAME}" -maxdepth 1 -type f -name object.riscv 2>/dev/null
      find "${VENTUS_PYTORCH_DIR}/torch/share/ventus/kernels/${OP_NAME}" -maxdepth 1 -type f -name object.riscv 2>/dev/null
      find "${VENTUS_PYTORCH_DIR}/build/ventus-kernels/${OP_NAME}" -maxdepth 1 -type f -name object.riscv 2>/dev/null
    } | sort | head -n 1 || true
  )
  if [[ -n "${seed}" ]]; then
    cp "${seed}" "${BUILD_OUTPUT_DIR}/object.riscv"
    warn "using bootstrap seed ${seed}; rebuild with LLVM when available"
  else
    fail_or_warn "no compiled object.riscv or seed for ${OP_NAME}"
    exit 1
  fi
fi

if [[ ! -f "${BUILD_OUTPUT_DIR}/object.cl" ]]; then
  cp "${KERNEL_SRC}" "${BUILD_OUTPUT_DIR}/object.cl"
fi

python3 "${VENTUS_KERNEL_GENERATOR}" \
  --num-warp "${FLAT_WG_SIZE}" \
  --num-thread "${FLAT_WF_SIZE}" \
  --object "${BUILD_OUTPUT_DIR}/object.riscv" \
  --output-dir "${BUILD_OUTPUT_DIR}" \
  --source "${KERNEL_SRC}" \
  "$@"

cp -r "${BUILD_OUTPUT_DIR}/." "${INSTALL_OUTPUT_DIR}/"

echo "[ventus-kernels] flat op=${OP_NAME} install=${INSTALL_OUTPUT_DIR}"
