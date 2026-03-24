#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/core/stack.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

// Copy Ventus tensor to CPU preserving strides (no dispatch, avoids recursion).
Tensor ventus_to_cpu(const Tensor& t) {
  if (!t.defined() || t.device().type() != kVentus) return t;
  auto cpu = at::empty_strided(t.sizes(), t.strides(), t.options().device(kCPU));
  if (t.numel() > 0) {
    at::ventus::runtime::copyD2H(
        cpu.storage().mutable_data(),
        at::ventus::runtime::bufferFromTensor(t),
        cpu.storage().nbytes());
  }
  return cpu;
}

// Copy CPU tensor to Ventus preserving strides (no dispatch, avoids recursion).
Tensor cpu_to_ventus(const Tensor& t) {
  if (!t.defined() || t.device().type() == kVentus) return t;
  auto v = at::empty_strided(t.sizes(), t.strides(), t.options().device(kVentus));
  if (t.numel() > 0) {
    at::ventus::runtime::copyH2D(
        at::ventus::runtime::bufferFromTensor(v),
        t.storage().data(),
        v.storage().nbytes());
  }
  return v;
}

// Copy CPU result back into an existing Ventus tensor (in-place for .out ops).
void copy_cpu_to_ventus_inplace(const Tensor& cpu_src, const Tensor& ventus_dst) {
  if (!cpu_src.defined() || cpu_src.numel() == 0) return;
  // cpu_src should already be contiguous (output of a CPU kernel).
  at::ventus::runtime::copyH2D(
      at::ventus::runtime::bufferFromTensor(ventus_dst),
      cpu_src.storage().data(),
      ventus_dst.storage().nbytes());
}

// Move an IValue's tensors from Ventus to CPU (shallow: lists, optionals).
c10::IValue to_cpu(const c10::IValue& iv) {
  if (iv.isTensor()) {
    return ventus_to_cpu(iv.toTensor());
  }
  if (iv.isTensorList()) {
    auto list = iv.toTensorList();
    c10::List<Tensor> cpu_list;
    cpu_list.reserve(list.size());
    for (const auto& t : list) cpu_list.push_back(ventus_to_cpu(t));
    return cpu_list;
  }
  if (iv.isOptionalTensorList()) {
    auto list = iv.toOptionalTensorList();
    c10::List<::std::optional<Tensor>> cpu_list;
    cpu_list.reserve(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      ::std::optional<Tensor> opt = list[i];
      if (opt.has_value() && opt->defined())
        cpu_list.push_back(ventus_to_cpu(*opt));
      else
        cpu_list.push_back(opt);
    }
    return cpu_list;
  }
  return iv;
}

// Move an IValue's tensors from CPU back to Ventus.
c10::IValue to_ventus(const c10::IValue& iv) {
  if (iv.isTensor()) {
    return cpu_to_ventus(iv.toTensor());
  }
  if (iv.isTensorList()) {
    auto list = iv.toTensorList();
    c10::List<Tensor> v_list;
    v_list.reserve(list.size());
    for (const auto& t : list) v_list.push_back(cpu_to_ventus(t));
    return v_list;
  }
  return iv;
}

bool try_handle_cat_out(torch::jit::Stack* stack) {
  if (stack->size() != 3 || !stack->at(0).isTensorList() || !stack->at(1).isInt() ||
      !stack->at(2).isTensor()) {
    return false;
  }

  const auto tensor_list = stack->at(0).toTensorList();
  const auto dim = stack->at(1).toInt();
  auto out = stack->at(2).toTensor();

  if (tensor_list.empty() || out.device().type() != kVentus) return false;

  std::vector<Tensor> tensors;
  tensors.reserve(tensor_list.size());
  for (const auto& t_ref : tensor_list) {
    Tensor t = t_ref;
    if (t.device().type() != kVentus) return false;
    if (t.numel() == 0) continue;
    tensors.push_back(ensure_contiguous_offset0(t));
  }

  if (tensors.empty()) {
    stack->clear();
    torch::jit::push(stack, out);
    return true;
  }

  const int64_t ndim = tensors[0].dim();
  if (ndim == 0) return false;
  const int64_t normalized_dim = at::maybe_wrap_dim(dim, ndim);
  const auto dtype = tensors[0].scalar_type();
  const int64_t elem_size = tensors[0].element_size();

  for (const auto& t : tensors) {
    if (t.scalar_type() != dtype || t.dim() != ndim) return false;
    for (int64_t d = 0; d < ndim; ++d) {
      if (d != normalized_dim && t.size(d) != tensors[0].size(d)) return false;
    }
  }

  std::vector<int64_t> out_sizes;
  out_sizes.reserve(ndim);
  int64_t total_cat_dim = 0;
  for (const auto& t : tensors) total_cat_dim += t.size(normalized_dim);
  for (int64_t d = 0; d < ndim; ++d) {
    out_sizes.push_back(d == normalized_dim ? total_cat_dim : tensors[0].size(d));
  }
  if (!out.sizes().equals(out_sizes) || !out.is_contiguous() ||
      out.scalar_type() != dtype || out.storage_offset() != 0) {
    out = at::empty(out_sizes, tensors[0].options());
    stack->at(2) = out;
  }

  int64_t outer_size = 1;
  for (int64_t d = 0; d < normalized_dim; ++d) outer_size *= tensors[0].size(d);
  int64_t inner_size = 1;
  for (int64_t d = normalized_dim + 1; d < ndim; ++d) inner_size *= tensors[0].size(d);

  int64_t dim_offset = 0;
  const auto out_buf = at::ventus::runtime::bufferFromTensor(out);
  for (const auto& t : tensors) {
    const int64_t t_dim = t.size(normalized_dim);
    const int64_t t_slice_bytes = t_dim * inner_size * elem_size;
    const int64_t out_stride_bytes = total_cat_dim * inner_size * elem_size;
    const auto t_buf = at::ventus::runtime::bufferFromTensor(t);

    for (int64_t outer = 0; outer < outer_size; ++outer) {
      const size_t src_byte_offset = static_cast<size_t>(outer * t_slice_bytes);
      const size_t dst_byte_offset = static_cast<size_t>(
          outer * out_stride_bytes + dim_offset * inner_size * elem_size);

      at::ventus::runtime::VentusBuffer src_sub = t_buf;
      src_sub.device_address += src_byte_offset;
      src_sub.nbytes = static_cast<size_t>(t_slice_bytes);

      at::ventus::runtime::VentusBuffer dst_sub = out_buf;
      dst_sub.device_address += dst_byte_offset;
      dst_sub.nbytes = static_cast<size_t>(t_slice_bytes);

      at::ventus::runtime::copyD2D(dst_sub, src_sub, static_cast<size_t>(t_slice_bytes));
    }
    dim_offset += t_dim;
  }

  stack->clear();
  torch::jit::push(stack, out);
  return true;
}

// Generic CPU fallback following the pattern from at::native::cpu_fallback
// (see ATen/native/CPUFallback.cpp).
//
// Key difference from a naive fallback: for mutable alias args (.out tensors),
// we must copy the CPU result back into the ORIGINAL Ventus tensor, because
// structured kernel wrappers hold a reference to the original and expect it
// to be modified in-place.
void ventus_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  const auto& schema = op.schema();
  const auto& schema_args = schema.arguments();
  const auto num_args = schema_args.size();
  const auto arguments_begin = stack->size() - num_args;

  TORCH_WARN_ONCE(
      "Ventus CPU fallback: '", schema.operator_name(),
      "' is not natively implemented — running on CPU. "
      "This may be slow for large tensors.");

  // Step 1: Save original Ventus tensors and convert all args to CPU.
  std::vector<Tensor> tensor_args;       // original Ventus tensors
  std::vector<size_t> tensor_args_indices;

  for (size_t idx = 0; idx < num_args; ++idx) {
    auto& iv = (*stack)[arguments_begin + idx];
    if (iv.isTensor()) {
      tensor_args.push_back(iv.toTensor());
      tensor_args_indices.push_back(idx);
      iv = ventus_to_cpu(iv.toTensor());
    } else if (iv.isTensorList()) {
      iv = to_cpu(iv);
    } else if (iv.isOptionalTensorList()) {
      iv = to_cpu(iv);
    }
  }

  // Keep references to the CPU copies of mutable args (for copy-back later).
  std::vector<Tensor> cpu_copies;
  cpu_copies.reserve(tensor_args.size());
  for (size_t i = 0; i < tensor_args_indices.size(); ++i) {
    auto& iv = (*stack)[arguments_begin + tensor_args_indices[i]];
    cpu_copies.push_back(iv.toTensor());
  }

  // Step 2: Redispatch to CPU.
  op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::CPU), stack);

  // Step 3: Copy results back into original Ventus tensors for mutable aliases.
  // This is critical for .out ops: the structured kernel wrapper holds a
  // reference to the original Ventus tensor and expects in-place modification.
  for (size_t i = 0; i < tensor_args_indices.size(); ++i) {
    auto tensor_idx = tensor_args_indices[i];
    const auto* alias_info = schema_args[tensor_idx].alias_info();
    if (alias_info != nullptr && alias_info->isWrite()) {
      if (!tensor_args[i].defined()) continue;
      copy_cpu_to_ventus_inplace(cpu_copies[i], tensor_args[i]);
    }
  }

  // Step 4: Process return values.
  const auto& schema_returns = schema.returns();
  const auto num_returns = schema_returns.size();
  const auto returns_begin = stack->size() - num_returns;

  for (size_t idx = 0; idx < num_returns; ++idx) {
    const auto* alias_info = schema_returns[idx].alias_info();

    if (alias_info != nullptr && alias_info->isWrite()) {
      // Mutable alias return: put the ORIGINAL Ventus tensor back on the stack.
      // The data has already been copied back in Step 3.
      auto& ret = (*stack)[returns_begin + idx];
      if (ret.isTensor() && ret.toTensor().defined()) {
        for (size_t i = 0; i < tensor_args_indices.size(); ++i) {
          auto input_idx = tensor_args_indices[i];
          const auto* input_alias = schema_args[input_idx].alias_info();
          if (input_alias != nullptr && *alias_info == *input_alias &&
              tensor_args[i].defined()) {
            (*stack)[returns_begin + idx] = c10::IValue(tensor_args[i]);
            break;
          }
        }
      }
    } else {
      // Non-alias return: copy CPU result tensor to Ventus.
      (*stack)[returns_begin + idx] = to_ventus((*stack)[returns_begin + idx]);
    }
  }
}

void ventus_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  const auto& op_name = op.schema().operator_name().name;
  if ((op_name == "aten::cat" || op_name == "cat") &&
      op.schema().overload_name() == "out" &&
      try_handle_cat_out(stack)) {
    return;
  }
  ventus_cpu_fallback(op, stack);
}

} // namespace
} // namespace at::native::ventus

TORCH_LIBRARY_IMPL(_, Ventus, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<
             &at::native::ventus::ventus_fallback>());
}
