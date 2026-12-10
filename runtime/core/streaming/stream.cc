// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/core/streaming/stream.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @abseil-cpp
#include "absl/container/flat_hash_map.h"  // from @abseil-cpp
#include "absl/container/flat_hash_set.h"  // from @abseil-cpp
#include "absl/functional/any_invocable.h"  // from @abseil-cpp
#include "absl/log/check.h"  // from @abseil-cpp
#include "absl/log/log.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/str_format.h"  // from @abseil-cpp
#include "absl/strings/str_split.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/synchronization/mutex.h"  // from @abseil-cpp
#include "absl/time/clock.h"  // from @abseil-cpp
#include "absl/time/time.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"  // from @llvm-project
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/streaming/utils.h"  // from @xla_serving
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "xla/executable_run_options.h"  // from @xla
#include "xla/ffi/ffi.h"  // from @xla
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_dtype.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/tsl/platform/threadpool_interface.h"  // from @xla
#include "tsl/profiler/lib/traceme.h"  // from @tsl

namespace ffi = xla::ffi;

namespace xla_serving {

namespace {

constexpr int64_t kInvalidStepId = -1;
constexpr absl::string_view kXlaServingStreamOpName = "xla_serving_stream";
constexpr absl::string_view kBackendConfigAttr = "mhlo.backend_config";
constexpr absl::string_view kControllerAddressAttr = "controller_address";
constexpr absl::string_view kCallbackIdAttr = "callback_id";
constexpr absl::string_view kOutputNamesAttr = "output_names";

// A validated, non-owning view of one user output argument of the
// `xla_serving_stream` FFI call, together with its IFRT dtype.
//
// `buffer` refers to memory owned by the XLA runtime: it neither owns nor
// shares ownership of the data, so it is only valid for the duration of the
// FFI handler call and a `UserArgInfo` must not outlive that call.
struct UserArgInfo {
  ffi::AnyBuffer buffer;
  xla::ifrt::DType dtype;
};

// Slices a set of combined (batched) FFI buffers into individual responses
// grouped by request ID, allocating and copying only active (non-padding)
// request slices.
//
// Assumes that elements belonging to the same request ID are contiguous in the
// batch.
//
// Arguments:
//   step_ids: A span of request/step IDs for each element in the batch.
//   user_args: The validated batched input FFI buffers and their IFRT dtypes.
//
// Returns:
//   A vector of pairs, where each pair contains:
//     - The unique request ID (int64_t).
//     - A vector of sliced HostBuffers corresponding to that request.
absl::StatusOr<std::vector<std::pair<int64_t, std::vector<xla_serving::HostBuffer>>>>
SliceBuffersByRequestId(absl::Span<const int32_t> step_ids,
                        absl::Span<const UserArgInfo> user_args) {
  std::vector<std::pair<int64_t, std::vector<xla_serving::HostBuffer>>> responses;

  int64_t batch_size = step_ids.size();
  int64_t start_idx = 0;
  while (start_idx < batch_size) {
    int64_t current_request_id = step_ids[start_idx];
    // Find the end of the contiguous block of identical request IDs.
    int64_t end_idx = start_idx + 1;
    while (end_idx < batch_size && step_ids[end_idx] == current_request_id) {
      end_idx++;
    }

    // TODO: Make kInvalidStepId a global constant so that we can
    // reuse the same constant at step ID creation and batching padding.
    if (current_request_id == kInvalidStepId) {
      start_idx = end_idx;
      continue;
    }

    // Allocate and copy only the current request's range [start_idx, end_idx).
    std::vector<xla_serving::HostBuffer> sliced_user_buffers;
    sliced_user_buffers.reserve(user_args.size());
    for (const UserArgInfo& user_arg : user_args) {
      const absl::Span<const int64_t> full_dims = user_arg.buffer.dimensions();
      llvm::SmallVector<int64_t, xla::ifrt::Shape::kInlineDimensionSize>
          slice_dims(full_dims.begin(), full_dims.end());
      slice_dims[0] = end_idx - start_idx;
      TF_ASSIGN_OR_RETURN(xla_serving::HostBuffer sliced_buffer,
                          xla_serving::HostBuffer::Create(
                              user_arg.dtype, xla::ifrt::Shape(slice_dims)));
      const size_t row_bytes =
          static_cast<size_t>(sliced_buffer.byte_strides()->at(0));
      const size_t slice_bytes =
          static_cast<size_t>(sliced_buffer.total_storage_bytes());
      if (slice_bytes > 0) {
        const size_t byte_offset = static_cast<size_t>(start_idx) * row_bytes;
        std::memcpy(sliced_buffer.base(),
                    static_cast<const char*>(user_arg.buffer.untyped_data()) +
                        byte_offset,
                    slice_bytes);
      }
      sliced_user_buffers.push_back(std::move(sliced_buffer));
    }

    if (!sliced_user_buffers.empty()) {
      responses.push_back({current_request_id, std::move(sliced_user_buffers)});
    }
    start_idx = end_idx;
  }

  return responses;
}

}  // namespace

absl::StatusOr<std::optional<int64_t>> SetStreamCallbackId(
    mlir::ModuleOp module, int64_t callback_id) {
  mlir::Builder builder(module.getContext());

  std::vector<mlir::stablehlo::CustomCallOp> ops;
  module->walk([&](mlir::stablehlo::CustomCallOp op) {
    if (op.getCallTargetName().str() != kXlaServingStreamOpName) {
      return;
    }
    ops.push_back(op);
  });

  if (ops.empty()) {
    return std::nullopt;
  }

  TF_ASSIGN_OR_RETURN(StreamCallbackRegistry * stream_callback_registry,
                      GetGlobalStreamCallbackRegistry());
  StreamControllerInterface& stream_interface =
      stream_callback_registry->stream_interface();

  absl::string_view controller_address = stream_interface.controller_address();

  for (mlir::stablehlo::CustomCallOp op : ops) {
    mlir::DictionaryAttr backend_config =
        op->getAttrOfType<mlir::DictionaryAttr>(kBackendConfigAttr);

    llvm::SmallVector<mlir::NamedAttribute, 4> new_attrs;
    if (backend_config) {
      for (mlir::NamedAttribute attr : backend_config) {
        if (attr.getName().str() == kControllerAddressAttr ||
            attr.getName().str() == kCallbackIdAttr) {
          continue;
        }
        new_attrs.push_back(attr);
      }
    }

    new_attrs.push_back({builder.getStringAttr(kControllerAddressAttr),
                         builder.getStringAttr(controller_address)});
    new_attrs.push_back({builder.getStringAttr(kCallbackIdAttr),
                         builder.getI64IntegerAttr(callback_id)});

    op->setAttr(kBackendConfigAttr, builder.getDictionaryAttr(new_attrs));
  }

  return callback_id;
}

absl::Status StreamCallbackRegistry::CallbackState::Invoke(
    tsl::thread::ThreadPoolInterface* thread_pool, StreamedResult result) {
  absl::MutexLock lock(mu_);
  if (closed_) {
    return absl::InternalError(
        "Failed to invoke the callback that is closed.");
  }

  pending_results_.push(std::move(result));
  ++num_outstanding_;

  if (is_processing_) {
    return absl::OkStatus();
  }

  is_processing_ = true;

  thread_pool->Schedule([this]() {
    ProcessQueue();
  });

  return absl::OkStatus();
}

void StreamCallbackRegistry::CallbackState::ProcessQueue() {
  while (true) {
    StreamedResult result;
    {
      absl::MutexLock lock(mu_);
      if (pending_results_.empty()) {
        is_processing_ = false;
        return;
      }
      result = std::move(pending_results_.front());
      pending_results_.pop();
    }

    InvokeCallback(std::move(result));

    {
      absl::MutexLock lock(mu_);
      --num_outstanding_;
    }
  }
}

void StreamCallbackRegistry::CallbackState::Close() {
  {
    absl::MutexLock lock(mu_);
    closed_ = true;

    auto not_running = [this]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return num_outstanding_ == 0;
    };
    mu_.Await(absl::Condition(&not_running));
  }
}

void StreamCallbackRegistry::CallbackState::InvokeCallback(
    StreamedResult result) {
  absl::Duration dequeue_latency = absl::Now() - result.enqueued_time;
  interface().RecordDequeueLatency(model_name_, dequeue_latency);

  tsl::profiler::TraceMe trace_me("StreamCallbackInvocation");
  trace_me.AppendMetadata([&]() {
    return tsl::profiler::TraceMeEncode({
        {"callback_id", callback_id_},
        {"step_id", step_id_},
    });
  });

  absl::Time start_time = absl::Now();
  callback_(std::move(result.host_buffers));
  interface().RecordCallbackLatency(model_name_, absl::Now() - start_time);
}

absl::StatusOr<ScopedStreamCallback> StreamCallbackRegistry::Register(
    absl::string_view model_name, int64_t callback_id, int64_t step_id,
    absl::AnyInvocable<void(absl::flat_hash_map<std::string, xla_serving::HostBuffer>)>
        callback) {
  absl::MutexLock l(mu_);

  const auto [it, inserted] =
      stream_callbacks_.insert({std::make_pair(callback_id, step_id), nullptr});
  if (!inserted) {
    return absl::AlreadyExistsError(absl::StrCat(
        "Stream callback ", callback_id, " @ ", step_id, " already exists"));
  }
  it->second = std::make_unique<CallbackState>(this, model_name, callback_id,
                                               step_id, std::move(callback));
  return ScopedStreamCallback(this, callback_id, step_id);
}

absl::Status StreamCallbackRegistry::Invoke(
    tsl::thread::ThreadPoolInterface* thread_pool, int64_t callback_id,
    int64_t step_id, StreamedResult result) {
  absl::MutexLock lock(mu_);
  auto iter = stream_callbacks_.find({callback_id, step_id});
  if (iter == stream_callbacks_.end()) {
    return absl::NotFoundError(absl::StrCat(
        "Stream callback ", callback_id, " @ ", step_id,
        " does not exist; this usually indicates that a streaming signature "
        "was called by a non-streaming request"));
  }

  StreamCallbackRegistry::CallbackState* state = iter->second.get();
  DCHECK(state);
  return state->Invoke(thread_pool, std::move(result));
}

std::unique_ptr<StreamCallbackRegistry::CallbackState>
StreamCallbackRegistry::Unregister(int64_t callback_id, int64_t step_id) {
  absl::MutexLock l(mu_);
  const auto it = stream_callbacks_.find({callback_id, step_id});
  if (it == stream_callbacks_.end()) {
    return nullptr;
  }
  std::unique_ptr<CallbackState> state = std::move(it->second);
  stream_callbacks_.erase(it);
  return state;
}

ScopedStreamCallback::ScopedStreamCallback(ScopedStreamCallback&& other)
    : registry_(other.registry_),
      callback_id_(other.callback_id_),
      step_id_(other.step_id_) {
  other.callback_id_ = std::nullopt;
  other.step_id_ = kInvalidStepId;
}

ScopedStreamCallback& ScopedStreamCallback::operator=(
    ScopedStreamCallback&& other) {
  Unregister();

  registry_ = other.registry_;
  callback_id_ = other.callback_id_;
  step_id_ = other.step_id_;
  other.callback_id_ = std::nullopt;
  other.step_id_ = kInvalidStepId;

  return *this;
}

void ScopedStreamCallback::Unregister() {
  if (!callback_id_.has_value()) {
    return;
  }

  tsl::profiler::TraceMe trace_me("ScopedStreamCallback::Unregister");
  trace_me.AppendMetadata([&]() {
    return tsl::profiler::TraceMeEncode({
        {"callback_id", *callback_id_},
        {"step_id", step_id_},
    });
  });

  DCHECK(registry_);
  std::unique_ptr<StreamCallbackRegistry::CallbackState> state =
      registry_->Unregister(*callback_id_, step_id_);
  DCHECK(state);

  state->Close();

  callback_id_.reset();
}

StreamInterfaceFactory& GetGlobalStreamInterfaceFactory() {
  static auto* stream_interface_factory = new StreamInterfaceFactory;
  return *stream_interface_factory;
}

absl::StatusOr<StreamCallbackRegistry*> GetGlobalStreamCallbackRegistry() {
  static absl::StatusOr<StreamCallbackRegistry*> res =
      []() -> absl::StatusOr<StreamCallbackRegistry*> {
    TF_ASSIGN_OR_RETURN(
        std::unique_ptr<StreamControllerInterface> interface,
        GetGlobalStreamInterfaceFactory().CreateControllerStreamInterface());
    return new StreamCallbackRegistry(std::move(interface));
  }();
  return res;
}

struct StreamState {
  std::string controller_address;
  std::unique_ptr<StreamWorkerInterface> stream;

  static absl::StatusOr<std::unique_ptr<StreamState>> Instantiate(
      ffi::Dictionary attrs) {
    TF_ASSIGN_OR_RETURN(auto controller_address,
                        attrs.get<absl::string_view>("controller_address"));

    auto state = std::make_unique<StreamState>();
    state->controller_address = std::string(controller_address);
    TF_ASSIGN_OR_RETURN(
        state->stream,
        GetGlobalStreamInterfaceFactory().CreateWorkerStreamInterface()(
            controller_address));
    return state;
  }
};

XLA_FFI_DEFINE_HANDLER(kInstantiateStream, StreamState::Instantiate,
                       ffi::Ffi::BindInstantiate().Attrs());

absl::Status Stream(xla::RunId run_id, ffi::Dictionary attrs,
                    ffi::RemainingArgs args, ffi::RemainingRets rets,
                    StreamState* state) {
  if (rets.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected 1 output (token), got %d", rets.size()));
  }

  TF_ASSIGN_OR_RETURN(int64_t cb_id, attrs.get<int64_t>("callback_id"));

  auto output_names_attr = attrs.get<absl::string_view>(kOutputNamesAttr);
  std::vector<std::string> names;
  if (output_names_attr.ok()) {
    names = absl::StrSplit(*output_names_attr, ',');
  } else {
    for (size_t i = 0; i < args.size(); ++i) {
      names.push_back(absl::StrCat("output_", i));
    }
  }

  if (names.size() != args.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected %d names, got %d", args.size(), names.size()));
  }

  if (names.empty() || names.back() != kStreamedResultBatchedStepIdName) {
    return absl::InternalError(absl::StrCat(
        "Expected step ID argument '", kStreamedResultBatchedStepIdName,
        "' missing in stream FFI call. Please ensure the model is compiled "
        "with the PropagateStreamingStepId pass."));
  }
  size_t num_user_args = args.size() - 1;
  names.pop_back();

  auto step_id_arg = args.get<ffi::AnyBuffer>(num_user_args);
  if (!step_id_arg.ok()) return step_id_arg.status();

  if (step_id_arg->element_type() != xla::PrimitiveType::S32) {
    return absl::InternalError(
        absl::StrFormat("Expected step ID argument to be S32, but got %d",
                        static_cast<int>(step_id_arg->element_type())));
  }
  if (step_id_arg->dimensions().size() > 1) {
    return absl::InternalError(absl::StrFormat(
        "Expected step ID argument to be a 0D or 1D tensor, but got rank %d",
        step_id_arg->dimensions().size()));
  }

  const bool is_batched = !step_id_arg->dimensions().empty();
  const int64_t batch_size = is_batched ? step_id_arg->dimensions()[0] : 1;
  if (batch_size < 0) {
    return absl::InternalError(absl::StrFormat(
        "Invalid negative batch size in step ID argument: %d", batch_size));
  }

  // Output dtypes and shapes come from the compiled model rather than from the
  // request, so validation failures below are reported as internal errors.
  llvm::SmallVector<UserArgInfo, 4> user_args;
  user_args.reserve(num_user_args);
  for (size_t i = 0; i < num_user_args; ++i) {
    auto arg = args.get<ffi::AnyBuffer>(i);
    if (!arg.ok()) return arg.status();

    TF_ASSIGN_OR_RETURN(xla::ifrt::DType dtype,
                        xla::ifrt::ToDType(arg->element_type()));
    if (absl::Status status = xla_serving::HostBuffer::ValidateShape(
            dtype, xla::ifrt::Shape(arg->dimensions()));
        !status.ok()) {
      return absl::InternalError(absl::StrCat(
          "Streamed output '", names[i],
          "' from the compiled model is invalid: ", status.message()));
    }
    if (is_batched) {
      if (arg->dimensions().empty()) {
        return absl::InternalError(absl::StrCat(
            "Streamed output '", names[i],
            "' must have at least one dimension for batched slicing."));
      }
      if (arg->dimensions()[0] != batch_size) {
        return absl::InternalError(absl::StrFormat(
            "Expected streamed output '%s' batch dimension %d to match step "
            "ID batch size %d",
            names[i], arg->dimensions()[0], batch_size));
      }
    }
    user_args.push_back({*arg, dtype});
  }

  using ResponseType =
      std::vector<std::pair<int64_t, std::vector<xla_serving::HostBuffer>>>;

  if (!is_batched) {
    // Unbatched single-request inference: step_id is a rank-0 scalar tensor.
    int32_t step_id =
        *reinterpret_cast<const int32_t*>(step_id_arg->untyped_data());
    if (step_id == kInvalidStepId) {
      return absl::OkStatus();
    }
    std::vector<xla_serving::HostBuffer> host_buffers;
    host_buffers.reserve(num_user_args);
    for (const UserArgInfo& user_arg : user_args) {
      TF_ASSIGN_OR_RETURN(
          xla_serving::HostBuffer host_buffer,
          xla_serving::HostBuffer::Create(
              user_arg.dtype, xla::ifrt::Shape(user_arg.buffer.dimensions())));
      const size_t size_bytes =
          static_cast<size_t>(host_buffer.total_storage_bytes());
      if (size_bytes > 0) {
        std::memcpy(host_buffer.base(), user_arg.buffer.untyped_data(),
                    size_bytes);
      }
      host_buffers.push_back(std::move(host_buffer));
    }
    ResponseType responses;
    responses.push_back({step_id, std::move(host_buffers)});
    return state->stream->InvokeStreamCallback(cb_id, names, responses);
  }

  const int32_t* step_id_data =
      reinterpret_cast<const int32_t*>(step_id_arg->untyped_data());

  TF_ASSIGN_OR_RETURN(
      ResponseType responses,
      SliceBuffersByRequestId(absl::MakeConstSpan(step_id_data, batch_size),
                              user_args));
  if (responses.empty()) {
    return absl::OkStatus();
  }

  return state->stream->InvokeStreamCallback(cb_id, names, responses);
}

XLA_FFI_DEFINE_HANDLER(kStream, Stream,
                       ffi::Ffi::Bind()
                           .Ctx<xla::RunId>()
                           .Attrs<ffi::Dictionary>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Ctx<xla::ffi::State<StreamState>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kXlaServingStreamOpName, "Host",
                         {
                             /*instantiate=*/kInstantiateStream,
                             /*prepare=*/nullptr,
                             /*initialize=*/nullptr,
                             /*execute=*/kStream,
                         });
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kXlaServingStreamOpName, "CUDA",
                         {
                             /*instantiate=*/kInstantiateStream,
                             /*prepare=*/nullptr,
                             /*initialize=*/nullptr,
                             /*execute=*/kStream,
                         });
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kXlaServingStreamOpName, "ROCM",
                         {
                             /*instantiate=*/kInstantiateStream,
                             /*prepare=*/nullptr,
                             /*initialize=*/nullptr,
                             /*execute=*/kStream,
                         });

}  // namespace xla_serving
