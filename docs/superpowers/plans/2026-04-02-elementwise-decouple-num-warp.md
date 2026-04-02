# Elementwise Decouple NUM_WARP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decouple all pure elementwise kernels from NUM_WARP/backend profiles by compiling once as `1w32t` and storing under a flat `{op}/` directory, eliminating RTL sim PMEM errors and removing redundant per-backend/per-profile kernel variants.

**Architecture:** Add a `kElementwiseOps` set and a `resolveElementwiseArtifacts()` flat-path resolver in `ventus_artifacts.cpp`. Add `launchFlatElementwiseKernelCommon()` that reads `wf_size`/`wg_size` directly from the artifact metadata (always 32/1) instead of querying env vars or hardware caps. Update build scripts to output to `{op}/` without backend/profile subdirs.

**Tech Stack:** C++17 (`ventus_artifacts.cpp`, `VentusRuntime.cpp`), Bash (build scripts), Python (artifact generators — no changes needed).

---

## File Map

| File | Change |
|---|---|
| `aten/src/ATen/ventus/ventus_runtime_internal.h` | Replace `kDefaultElementwiseWfSize/WgSize` with `kElementwiseWfSize=32, kElementwiseWgSize=1`; declare `resolveElementwiseArtifacts`, `launchFlatElementwiseKernelCommon` |
| `aten/src/ATen/ventus/ventus_artifacts.cpp` | Add `kElementwiseOps` set, `resolveElementwiseArtifacts()`; update routing in `resolveKernelArtifacts()`, `prepareKernelArtifactsReadyLocked()`, `resolveVecAddArtifacts()` |
| `aten/src/ATen/ventus/VentusRuntime.cpp` | Add `launchFlatElementwiseKernelCommon()`; update `effectiveElementwiseConfig()` to return `{32,1}` |
| `aten/src/ATen/ventus/ventus_elementwise_kernels.cpp` | Replace all `launchFlatKernelCommon` calls with `launchFlatElementwiseKernelCommon` |
| `aten/src/ATen/ventus/ventus_compare_kernels.cpp` | Replace all `launchFlatKernelCommon` calls with `launchFlatElementwiseKernelCommon` |
| `aten/src/ATen/ventus/kernels/builders/build-elementwise-flat.sh` | New master build script for all elementwise ops (flat output, fixed 1w32t) |
| `torch/share/ventus/kernels/{op}/` | New flat artifact dirs (after rebuild); old `{backend}/{profile}/` dirs deleted |

---

### Task 1: Update constants in `ventus_runtime_internal.h`

**Files:**
- Modify: `aten/src/ATen/ventus/ventus_runtime_internal.h:26-27`

- [ ] **Step 1: Replace default elementwise constants with fixed values**

In `ventus_runtime_internal.h`, replace lines 26–27:

```cpp
// Before:
constexpr uint64_t kDefaultElementwiseWfSize = 16;
constexpr uint64_t kDefaultElementwiseWgSize = 4;

// After:
constexpr uint64_t kElementwiseWfSize = 32;
constexpr uint64_t kElementwiseWgSize = 1;
```

- [ ] **Step 2: Declare new functions after line 98 (after `launchFlatKernelCommon`)**

Add declarations:

```cpp
// Returns true for pure per-element ops that use the flat 1w32t kernel path.
bool isElementwiseOp(const std::string& op_name);

ResolvedKernelArtifacts resolveElementwiseArtifacts(const std::string& op_name);

void launchFlatElementwiseKernelCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t global_threads,
    const char* missing_metadata_msg,
    const char* kernel_name);
```

- [ ] **Step 3: Verify build compiles (errors expected — symbols not yet defined)**

```bash
cd /home/whywhy/cs/gpgpu-ai-accelerator/experiments/ventus-env-experiments/ventus-pytorch
pip install -e . -v --no-build-isolation 2>&1 | grep -E "error:|warning:" | head -20
```

Expected: compile errors about missing `kDefaultElementwiseWfSize` usages — these are fixed in Task 4.

---

### Task 2: Add `kElementwiseOps` and `resolveElementwiseArtifacts()` to `ventus_artifacts.cpp`

**Files:**
- Modify: `aten/src/ATen/ventus/ventus_artifacts.cpp`

- [ ] **Step 1: Add `<unordered_set>` include and `kElementwiseOps` set**

After the existing includes (line 13, before `namespace at::ventus::runtime {`):

```cpp
#include <unordered_set>
```

Inside the anonymous `namespace {` (after line 15), add:

```cpp
const std::unordered_set<std::string> kElementwiseOps = {
    "vecadd",    "mul",       "sub",       "div",
    "relu",      "tanh",      "neg",
    "eq_scalar", "ne_scalar", "ne_tensor",
    "lt_scalar", "lt_scalar_f32", "rsub_scalar",
    "bitwise_not_bool", "bitwise_or_bool",
    "bitwise_and_bool", "bitwise_and_i64_bool",
    "masked_fill_i64_bool",
    "pow_scalar_f32", "addcmul_f32", "tril_f32", "where_f32",
    "arange_f32", "arange_i64", "isin_i64",
    "isneginf_f32", "rsqrt_f32",
    "add_i64", "sub_i64", "mul_i64",
    "gelu_f32",  "gelu_f16",  "gelu_bf16",
    "silu_f32",  "silu_f16",  "silu_bf16",
    "convert_f32_f16",  "convert_f16_f32",
    "convert_f32_bf16", "convert_bf16_f32",
    "vecadd_f16",  "vecadd_bf16",
    "vecmul_f16",  "vecmul_bf16",
    "vecsub_f16",  "vecsub_bf16",
    "vecneg_f16",  "vecneg_bf16",
    "vecdiv_f16",  "vecdiv_bf16",
};
```

- [ ] **Step 2: Add `isElementwiseOp()` and `resolveElementwiseArtifacts()` after `resolveProfiledArtifactsForRequest()`**

`isElementwiseOp` must be defined in the same translation unit as `kElementwiseOps` (anonymous namespace), but declared in the header so `VentusRuntime.cpp` can call it:

```cpp
bool isElementwiseOp(const std::string& op_name) {
  return kElementwiseOps.count(op_name) > 0;
}
```

- [ ] **Step 3: Add `resolveElementwiseArtifacts()` after `isElementwiseOp()`**

After the closing `}` of `resolveProfiledArtifactsForRequest` (around line 223):

```cpp
ResolvedKernelArtifacts resolveElementwiseArtifacts(const std::string& op_name) {
  namespace fs = std::filesystem;
  const fs::path install_root = installedKernelRoot() / op_name;
  const fs::path source_root = sourceKernelRoot(op_name.c_str());
  const auto artifact_stem = artifactStemForOp(op_name);

  for (const auto& dir : {install_root, source_root}) {
    const fs::path kernel = dir / "object.riscv";
    const fs::path metadata = dir / (artifact_stem + ".metadata");
    const fs::path data = dir / (artifact_stem + ".data");
    if (fs::exists(kernel) && fs::exists(metadata) && fs::exists(data)) {
      return {op_name, "", "", kernel.string(), metadata.string(), data.string()};
    }
  }

  TORCH_CHECK(
      false,
      "Ventus elementwise op '",
      op_name,
      "' artifacts not found. Checked: ",
      install_root.string(),
      ", ",
      source_root.string());
}
```

- [ ] **Step 3: Update `resolveVecAddArtifacts()` to use flat path**

Replace the body of `resolveVecAddArtifacts` (currently calls `resolveProfiledArtifactsForRequest`):

```cpp
ResolvedKernelArtifacts resolveVecAddArtifacts(const KernelArtifactRequest& request) {
  ResolvedKernelArtifacts artifacts = resolveElementwiseArtifacts(request.op_name);
  const char* override_kernel = std::getenv("VENTUS_VECADD_KERNEL");
  const char* override_metadata = std::getenv("VENTUS_VECADD_METADATA");
  const char* override_data = std::getenv("VENTUS_VECADD_DATA");
  const bool has_override =
      (override_kernel && override_kernel[0] != '\0') ||
      (override_metadata && override_metadata[0] != '\0') ||
      (override_data && override_data[0] != '\0');
  if (has_override) {
    TORCH_CHECK(
        override_kernel && override_kernel[0] != '\0' &&
            override_metadata && override_metadata[0] != '\0' &&
            override_data && override_data[0] != '\0',
        "VENTUS_VECADD override requires all of kernel, metadata, and data paths together");
    artifacts.kernel_path = override_kernel;
    artifacts.metadata_path = override_metadata;
    artifacts.data_path = override_data;
    artifacts.profile_name = kOverrideProfileName;
  }
  return artifacts;
}
```

- [ ] **Step 5: Update `resolveKernelArtifacts(const KernelArtifactRequest&)` routing**

Replace the body (lines 263–275):

```cpp
ResolvedKernelArtifacts resolveKernelArtifacts(const KernelArtifactRequest& request) {
  auto& state = driverState();
  if (state.kernels.count(request.op_name)) {
    auto& slot = state.kernels.at(request.op_name);
    std::lock_guard<std::mutex> lock(slot.mtx);
    if (slot.configured_artifacts) {
      return *slot.configured_artifacts;
    }
  }
  if (request.op_name == "vecadd") {
    return resolveVecAddArtifacts(request);
  }
  if (isElementwiseOp(request.op_name)) {
    return resolveElementwiseArtifacts(request.op_name);
  }
  return resolveProfiledArtifactsForRequest(request);
}
```

- [ ] **Step 6: Update `prepareKernelArtifactsReadyLocked()` routing**

Replace the `if (!slot.configured_artifacts)` block (lines 496–502):

```cpp
  if (!slot.configured_artifacts) {
    if (std::string(op_name) == "vecadd") {
      const auto request = buildKernelArtifactRequest(op_name);
      slot.configured_artifacts = resolveVecAddArtifacts(request);
    } else if (isElementwiseOp(std::string(op_name))) {
      slot.configured_artifacts = resolveElementwiseArtifacts(op_name);
    } else {
      const auto request = buildKernelArtifactRequest(op_name);
      slot.configured_artifacts = resolveProfiledArtifactsForRequest(request);
    }
  }
```

---

### Task 3: Add `launchFlatElementwiseKernelCommon()` to `VentusRuntime.cpp`

**Files:**
- Modify: `aten/src/ATen/ventus/VentusRuntime.cpp`

- [ ] **Step 1: Add `launchFlatElementwiseKernelCommon` after `launchFlatKernelCommon`**

Insert after the closing `}` of `launchFlatKernelCommon` (around line 577):

```cpp
void launchFlatElementwiseKernelCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t global_threads,
    const char* missing_metadata_msg,
    const char* kernel_name) {
  // Use wf_size/wg_size from artifact metadata directly (always 32/1 for elementwise).
  // Do NOT read NUM_WARP/NUM_THREAD env vars — elementwise kernels are always 1w32t.
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  const uint64_t local_threads = wf_size * wg_size;

  auto arg_data_ptr = allocateDataPtr(arg_words.size() * sizeof(uint32_t), 0);
  auto metadata_data_ptr =
      allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr =
      allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);
  copyH2D(
      bufferFromDataPtr(arg_data_ptr),
      arg_words.data(),
      arg_words.size() * sizeof(uint32_t));

  auto metadata_words =
      extractMetadataWordsOrThrow(artifact, artifact_words, missing_metadata_msg);
  patchLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      global_threads,
      local_threads);
  copyH2D(
      bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(),
      metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {
      (global_threads + local_threads - 1) / local_threads,
      1,
      1,
  };
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = kernel_name;
  launchKernel(desc);
  wait();
}
```

- [ ] **Step 2: Update `effectiveElementwiseConfig()` to return fixed values**

Replace the body of `effectiveElementwiseConfig` (around lines 472–475):

```cpp
std::pair<uint64_t, uint64_t> effectiveElementwiseConfig() {
  return {kElementwiseWfSize, kElementwiseWgSize};
}
```

---

### Task 4: Replace `launchFlatKernelCommon` with `launchFlatElementwiseKernelCommon` in call sites

**Files:**
- Modify: `aten/src/ATen/ventus/ventus_elementwise_kernels.cpp`
- Modify: `aten/src/ATen/ventus/ventus_compare_kernels.cpp`

- [ ] **Step 1: Replace in `ventus_elementwise_kernels.cpp`**

There are 7 calls. Replace every occurrence of `launchFlatKernelCommon(` with `launchFlatElementwiseKernelCommon(` in this file:

```bash
sed -i 's/launchFlatKernelCommon(/launchFlatElementwiseKernelCommon(/g' \
  aten/src/ATen/ventus/ventus_elementwise_kernels.cpp
```

Verify the replacement:

```bash
grep -n "launchFlat" aten/src/ATen/ventus/ventus_elementwise_kernels.cpp
```

Expected: all 7 occurrences now say `launchFlatElementwiseKernelCommon`.

- [ ] **Step 2: Replace in `ventus_compare_kernels.cpp`**

There are 8 calls in this file (compare ops are also pure elementwise):

```bash
sed -i 's/launchFlatKernelCommon(/launchFlatElementwiseKernelCommon(/g' \
  aten/src/ATen/ventus/ventus_compare_kernels.cpp
```

Verify:

```bash
grep -n "launchFlat" aten/src/ATen/ventus/ventus_compare_kernels.cpp
```

Expected: all 8 occurrences now say `launchFlatElementwiseKernelCommon`.

- [ ] **Step 3: Also remove `validateRequestedProfileAgainstHardware()` calls in `ventus_compare_kernels.cpp`**

These calls validate the profile against hardware caps — not needed for elementwise ops. Remove all occurrences (there are several at the top of each launch function):

```bash
grep -n "validateRequestedProfileAgainstHardware" aten/src/ATen/ventus/ventus_compare_kernels.cpp
```

For each line found, delete it using Edit tool (they are standalone statement lines).

- [ ] **Step 4: Verify build succeeds**

```bash
pip install -e . -v --no-build-isolation 2>&1 | tail -20
```

Expected: successful build with no errors.

---

### Task 5: Create master elementwise flat build script

**Files:**
- Create: `aten/src/ATen/ventus/kernels/builders/build-elementwise-flat.sh`

- [ ] **Step 1: Write the master script**

```bash
#!/usr/bin/env bash
# Usage: build-elementwise-flat.sh <OP_NAME> [options passed to generator]
# Builds an elementwise kernel with fixed 1w32t (NUM_WARP=1 NUM_THREAD=32)
# and installs to a flat directory: {INSTALL_DIR}/{op_name}/  (no backend/profile subdir).

set -euo pipefail

OP_NAME="${1:?Usage: build-elementwise-flat.sh <OP_NAME>}"
shift

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KERNELS_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
VENTUS_PYTORCH_DIR=${VENTUS_PYTORCH_DIR:-$(cd "${KERNELS_DIR}/../../../../.." && pwd)}
VENTUS_INSTALL_PREFIX=${VENTUS_INSTALL_PREFIX:-${VENTUS_PYTORCH_DIR}/../install}
LLVM_DIR=${LLVM_DIR:-${VENTUS_PYTORCH_DIR}/../llvm}
VENTUS_KERNEL_BUILD_STRICT=${VENTUS_KERNEL_BUILD_STRICT:-0}
VENTUS_KERNEL_COMPILE_OBJECT=${VENTUS_KERNEL_COMPILE_OBJECT:-1}
VENTUS_KERNEL_INSTALL_DIR=${VENTUS_KERNEL_INSTALL_DIR:-${VENTUS_PYTORCH_DIR}/torch/share/ventus/kernels}
VENTUS_KERNEL_BUILD_DIR=${VENTUS_KERNEL_BUILD_DIR:-${VENTUS_PYTORCH_DIR}/build/ventus-kernels}

# Fixed config: elementwise kernels are always 1w32t.
NUM_WARP=1
NUM_THREAD=32

KERNEL_SRC="${KERNELS_DIR}/src/${OP_NAME}.cl"
BUILD_OUTPUT_DIR="${VENTUS_KERNEL_BUILD_DIR}/${OP_NAME}"
INSTALL_OUTPUT_DIR="${VENTUS_KERNEL_INSTALL_DIR}/${OP_NAME}"
VENTUS_KERNEL_GENERATOR="${KERNELS_DIR}/generators/generate-${OP_NAME}-artifact.py"
CLANG_BIN=${VENTUS_CLANG_BIN:-${VENTUS_INSTALL_PREFIX}/bin/clang}
OBJDUMP_BIN=${VENTUS_LLVM_OBJDUMP_BIN:-${VENTUS_INSTALL_PREFIX}/bin/llvm-objdump}
CRT0_OBJ=${VENTUS_INSTALL_PREFIX}/lib/crt0.o
WORKITEM_SRC=${LLVM_DIR}/libclc/riscv32/lib/workitem/get_global_id.cl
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

mkdir -p "${BUILD_OUTPUT_DIR}" "${INSTALL_OUTPUT_DIR}"

if [[ ! -f "${KERNEL_SRC}" ]]; then
  echo "[ventus-kernels] ERROR: kernel source not found: ${KERNEL_SRC}" >&2
  exit 1
fi

if [[ "${VENTUS_KERNEL_COMPILE_OBJECT}" == "1" ]]; then
  if [[ ! -x "${CLANG_BIN}" ]]; then
    fail_or_warn "clang not found at ${CLANG_BIN}; skipping object.riscv compilation"
  elif [[ ! -f "${CRT0_OBJ}" || ! -f "${WORKITEM_SRC}" || ! -f "${LDSCRIPT}" ]]; then
    fail_or_warn "toolchain support files incomplete; expected ${CRT0_OBJ}, ${WORKITEM_SRC}, ${LDSCRIPT}"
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
  # Bootstrap: copy from any existing profile seed in source tree.
  seed=$(find "${KERNELS_DIR}/${OP_NAME}" -mindepth 3 -maxdepth 3 -name object.riscv 2>/dev/null | sort | head -n 1 || true)
  if [[ -n "${seed}" ]]; then
    cp "${seed}" "${BUILD_OUTPUT_DIR}/object.riscv"
    fail_or_warn "using bootstrap seed ${seed}; rebuild with LLVM when available"
  else
    fail_or_warn "no compiled object.riscv or seed for ${OP_NAME}"
    exit 0
  fi
fi

[[ ! -f "${BUILD_OUTPUT_DIR}/object.cl" ]] && cp "${KERNEL_SRC}" "${BUILD_OUTPUT_DIR}/object.cl"

[[ ! -x "${VENTUS_KERNEL_GENERATOR}" ]] && chmod +x "${VENTUS_KERNEL_GENERATOR}"

python3 "${VENTUS_KERNEL_GENERATOR}" \
  --backend "elementwise" \
  --profile "1w32t" \
  --num-warp "${NUM_WARP}" \
  --num-thread "${NUM_THREAD}" \
  --object "${BUILD_OUTPUT_DIR}/object.riscv" \
  --output-dir "${BUILD_OUTPUT_DIR}" \
  --source "${KERNEL_SRC}" \
  "$@"

cp -r "${BUILD_OUTPUT_DIR}/." "${INSTALL_OUTPUT_DIR}/"

echo "[ventus-kernels] elementwise op=${OP_NAME} profile=1w32t (flat)"
```

- [ ] **Step 2: Make it executable**

```bash
chmod +x aten/src/ATen/ventus/kernels/builders/build-elementwise-flat.sh
```

---

### Task 6: Rebuild all elementwise kernel artifacts

**Files:**
- Rebuild: `torch/share/ventus/kernels/{op}/` for all elementwise ops

This task requires the Ventus LLVM toolchain (`VENTUS_INSTALL_PREFIX`, `LLVM_DIR`). If the toolchain is unavailable, use the bootstrap mode (copies existing `2w32t` seed binary; metadata is regenerated for `1w32t`).

- [ ] **Step 1: Run the master script for every elementwise op**

Op names match the `.cl` source filenames under `kernels/src/` (underscores).

```bash
cd /home/whywhy/cs/gpgpu-ai-accelerator/experiments/ventus-env-experiments/ventus-pytorch

ELEMENTWISE_OPS=(
  vecadd mul sub div relu tanh neg
  eq_scalar ne_scalar ne_tensor_i64 lt_scalar lt_scalar_f32 rsub_scalar
  bitwise_and_bool bitwise_and_i64_bool bitwise_not_bool bitwise_or_bool
  masked_fill_i64_bool
  pow_scalar_f32 addcmul_f32 tril_f32 where_f32
  arange_f32 arange_i64 isin_i64
  isneginf_f32 rsqrt_f32
  add_i64 sub_i64 mul_i64
  gelu_f32 gelu_f16 gelu_bf16
  silu_f32 silu_f16 silu_bf16
  convert_f32_f16 convert_f16_f32 convert_f32_bf16 convert_bf16_f32
  vecadd_f16 vecadd_bf16 vecmul_f16 vecmul_bf16
  vecsub_f16 vecsub_bf16 vecneg_f16 vecneg_bf16
  vecdiv_f16 vecdiv_bf16
)

for op in "${ELEMENTWISE_OPS[@]}"; do
  echo "=== Building ${op} ==="
  bash aten/src/ATen/ventus/kernels/builders/build-elementwise-flat.sh "${op}"
done
```

- [ ] **Step 2: Verify artifacts exist for spot-check ops**

```bash
for op in vecadd mul gelu_f32 convert_f16_f32; do
  echo -n "${op}: "
  ls torch/share/ventus/kernels/${op}/ 2>/dev/null && echo OK || echo MISSING
done
```

Expected output:
```
vecadd: object.riscv  vecadd_0.metadata  vecadd_0.data  object.cl  OK
mul: object.riscv  vecmul_0.metadata  vecmul_0.data  object.cl  OK
gelu_f32: object.riscv  vecgelu_f32_0.metadata  vecgelu_f32_0.data  object.cl  OK
convert_f16_f32: object.riscv  vec_f16_to_f32_0.metadata  vec_f16_to_f32_0.data  object.cl  OK
```

---

### Task 7: Delete old profile subdirs for elementwise ops

- [ ] **Step 1: Remove `spike/`, `rtlsim/`, `cyclesim/` subdirs from all elementwise op dirs**

```bash
cd /home/whywhy/cs/gpgpu-ai-accelerator/experiments/ventus-env-experiments/ventus-pytorch/torch/share/ventus/kernels

ELEMENTWISE_OPS=(
  vecadd mul sub div relu tanh neg
  eq_scalar ne_scalar ne_tensor lt_scalar lt_scalar_f32 rsub_scalar
  bitwise_and_bool bitwise_and_i64_bool bitwise_not_bool bitwise_or_bool
  masked_fill_i64_bool
  pow_scalar_f32 addcmul_f32 tril_f32 where_f32
  arange_f32 arange_i64 isin_i64
  isneginf_f32 rsqrt_f32
  add_i64 sub_i64 mul_i64
  gelu_f32 gelu_f16 gelu_bf16
  silu_f32 silu_f16 silu_bf16
  convert_f32_f16 convert_f16_f32 convert_f32_bf16 convert_bf16_f32
  vecadd_f16 vecadd_bf16 vecmul_f16 vecmul_bf16
  vecsub_f16 vecsub_bf16 vecneg_f16 vecneg_bf16
  vecdiv_f16 vecdiv_bf16
)

for op in "${ELEMENTWISE_OPS[@]}"; do
  for backend in spike rtlsim cyclesim; do
    if [[ -d "${op}/${backend}" ]]; then
      echo "Removing ${op}/${backend}"
      rm -rf "${op}/${backend}"
    fi
  done
done
```

- [ ] **Step 2: Verify no `spike/`/`rtlsim/`/`cyclesim/` remain under elementwise ops**

```bash
find torch/share/ventus/kernels \
  -maxdepth 2 \
  \( -name spike -o -name rtlsim -o -name cyclesim \) \
  -type d | grep -v "addmm\|gemm\|cumsum\|sum\|mean\|softmax\|layer_norm\|argmax\|any_bool\|all_bool\|max_i64\|index_select"
```

Expected: no output (all backend subdirs under elementwise ops are gone).

---

### Task 8: Smoke test

- [ ] **Step 1: Run `debug_numerics.py` with RTL backend (no `VENTUS_BACKEND` set)**

```bash
cd /home/whywhy/cs/gpgpu-ai-accelerator/experiments/ventus-env-experiments/ventus-pytorch/checkpoints/gpt2
python debug_numerics.py 2>/dev/null
```

Expected: no `[RTL error] PMEM page not allocated` messages for `ln_1`, `c_attn` sections (the ops that previously showed PMEM errors).

- [ ] **Step 2: Run with spike backend to confirm spike still works**

```bash
VENTUS_BACKEND=spike python debug_numerics.py 2>/dev/null
```

Expected: same output as before (spike was already working).

- [ ] **Step 3: Commit**

```bash
cd /home/whywhy/cs/gpgpu-ai-accelerator/experiments/ventus-env-experiments/ventus-pytorch
git add \
  aten/src/ATen/ventus/ventus_runtime_internal.h \
  aten/src/ATen/ventus/ventus_artifacts.cpp \
  aten/src/ATen/ventus/VentusRuntime.cpp \
  aten/src/ATen/ventus/ventus_elementwise_kernels.cpp \
  aten/src/ATen/ventus/ventus_compare_kernels.cpp \
  aten/src/ATen/ventus/kernels/builders/build-elementwise-flat.sh \
  torch/share/ventus/kernels/
git commit -m "$(cat <<'EOF'
[ventus] decouple elementwise kernels from NUM_WARP/backend profile

Elementwise kernels are now compiled once as 1w32t and stored under a flat
{op}/ directory (no backend/profile subdirs). The runtime resolves them via
a new resolveElementwiseArtifacts() path that bypasses backend/profile lookup,
and dispatches with wf_size/wg_size read directly from artifact metadata.

This fixes RTL sim PMEM allocation errors caused by 8w32t kernels requiring
more private memory than the simulator pre-allocates.

Authored with Claude.
EOF
)"
```
