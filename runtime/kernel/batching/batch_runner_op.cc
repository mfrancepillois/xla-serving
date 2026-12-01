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

#include "runtime/kernel/batching/batch_runner_op.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @abseil-cpp
#include "absl/functional/any_invocable.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/strings/string_view.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/batching/shared_batch_scheduler.h"  // from @xla_serving
#include "runtime/core/flat_signature.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/value.h"  // from @xla_serving
#include "runtime/core/value_utils.h"  // from @xla_serving
#include "runtime/interpreter/context.h"  // from @xla_serving
#include "runtime/interpreter/linear_graph_execute.h"  // from @xla_serving
#include "runtime/kernel/batching/batch_resource_base.h"  // from @xla_serving
#include "runtime/kernel/batching/warmup.h"  // from @xla_serving
#include "runtime/kernel/kernel.h"  // from @xla_serving
#include "runtime/kernel/kernel_builder_context.h"  // from @xla_serving
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/tsl/concurrency/future.h"  // from @xla
#include "xla/tsl/platform/errors.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "tsl/platform/random.h"  // from @tsl
#include "tsl/platform/refcount.h"  // from @tsl
#include "tsl/profiler/lib/connected_traceme.h"  // from @tsl
#include "tsl/profiler/lib/context_types.h"  // from @tsl
#include "tsl/profiler/lib/traceme.h"  // from @tsl
#include "tsl/profiler/lib/traceme_encode.h"  // from @tsl

namespace xla_serving {

void XlaServingBatchResource::ProcessFuncBatchImpl(
    const BatchResourceBase::BatchTask& propagated_task,
    std::vector<int32_t> batch_request_ids, absl::Span<const HostBuffer> inputs,
    std::vector<HostBuffer>* combined_outputs,
    std::function<void(const absl::Status&)> done) const {
  Kernel::ExecuteContext context;

  context.metadata = propagated_task.context->metadata;
  tsl::profiler::TraceMeConsumer trace_me(
      [&]() {
        return tsl::profiler::TraceMeEncode(
            "OrbaxServing::ProcessFuncBatchImpl",
            {{"model_id", absl::StrCat(context.metadata.model_name, ":",
                                       context.metadata.model_version)}});
      },
      tsl::profiler::ContextType::kJaxServingExecutor,
      context.metadata.trace_id);
  // `PackAsValues` takes `std::vector`, so we need to make a copy of the
  // inputs. Here copying HostBuffer is cheap because it only copy the reference
  // of the underlying buffer.
  // TODO: Consider make `PackAsValues` also take `absl::Span`.
  std::vector<HostBuffer> inputs_copy(inputs.begin(), inputs.end());
  std::vector<Value> inputs_copy_values =
      internal::PackAsValues(std::move(inputs_copy));
  // Here we assume that all input in `inputs` have batch dimension, which means
  // that we currently don't support captured inputs. If we want to support
  // captured inputs, it will need to be a separate field than `inputs`.
  context.inputs = inputs_copy_values;
  absl::StatusOr<std::vector<Value>> outputs = absl::InvalidArgumentError(
      "No batched kernel found. batched_graph_ is empty.");

  absl::Cleanup cleanup = [&]() { done(outputs.status()); };
  // Returns early if there is no batched kernel. The execution status will be
  // error because of the above error status.
  if (batched_graph_.empty()) return;

  RunContext run_context = propagated_task.context->run_context;
  if (!batch_request_ids.empty()) {
    run_context.request_ids = std::move(batch_request_ids);
  }

  outputs = ExecuteLinearGraph(
      run_context, context.inputs, batched_graph_,
      context.metadata.model_name, context.metadata.model_version);
  if (!outputs.ok()) {
    return;
  }
  combined_outputs->reserve(outputs->size());
  for (const auto& output : *outputs) {
    combined_outputs->push_back(output.Get<HostBuffer>());
  }
}

absl::StatusOr<absl::Span<const Value>>
XlaServingBatchResource::GetInputsToBatch(
    Kernel::ExecuteContext* context) const {
  absl::Span<const Value> positional_inputs = context->inputs;
  if (positional_inputs.empty()) {
    return absl::InvalidArgumentError("Batching inputs cannot be empty.");
  }
  if (!batched_graph_.empty()) {
    const int expected_num_inputs = batched_graph_.front()->GetNumInputs();
    if (positional_inputs.size() != static_cast<size_t>(expected_num_inputs)) {
      return absl::InvalidArgumentError(
          absl::StrCat("BatchRunnerOp expected ", expected_num_inputs,
                       " inputs, but got ", positional_inputs.size(), "."));
    }
  }
  return positional_inputs;
}

std::string BatchRunnerOp::Name() const { return "BatchRunnerOp"; }

absl::StatusOr<std::unique_ptr<Kernel>> BatchRunnerOp::Create(
    const KernelBuilderContext& context) {
  // TODO: Implement this once we understand how the batching
  // config will be passed to here.
  return absl::UnimplementedError(
      "Not implemented yet. Use `CreateBatchRunnerOp` instead.");
}

tsl::Future<> BatchRunnerOp::RunAsyncInternal(ExecuteContext& context) {
  tsl::profiler::TraceMeProducer trace_me(
      [&]() {
        return tsl::profiler::TraceMeEncode(
            "OrbaxServing::BatchRunnerOp",
            {{"model_id", absl::StrCat(context.metadata.model_name, ":",
                                       context.metadata.model_version)}});
      },
      tsl::profiler::ContextType::kJaxServingExecutor);
  context.metadata.trace_id = trace_me.GetContextId();

  const FlatSignature* input_sig = input_signature();
  const absl::Span<const xla::ifrt::DType> kernel_input_dtypes =
      GetInputDTypes();
  const bool check_sig_dtypes =
      input_sig != nullptr &&
      input_sig->specs().size() == context.inputs.size();
  const bool check_kernel_dtypes =
      !check_sig_dtypes && kernel_input_dtypes.size() == context.inputs.size();
  for (size_t i = 0; i < context.inputs.size(); ++i) {
    auto label_fn = [i] { return absl::StrCat("Batching input ", i); };
    absl::Status input_status;
    if (check_sig_dtypes) {
      input_status = ValidateBufferValueDType(
          context.inputs[i], input_sig->specs()[i].spec.dtype, label_fn);
    } else if (check_kernel_dtypes) {
      input_status = ValidateBufferValueDType(
          context.inputs[i], kernel_input_dtypes[i], label_fn);
    } else {
      input_status =
          ValidateBufferValueInitialized(context.inputs[i], label_fn);
    }
    if (!input_status.ok()) {
      return tsl::Future<>(std::move(input_status));
    }
  }

  auto [promise, future] = tsl::MakePromise<>();
  auto create_batch_task_fn = []() {
    auto batch_task = std::make_unique<BatchResourceBase::BatchTask>();
    return batch_task;
  };
  absl::AnyInvocable<void(absl::Status)> done_callback =
      [promise = std::move(promise)](absl::Status status) mutable {
        promise.Set(status);
      };

  uint64_t guid = tsl::random::New64();
  // We pass the `batcher_queue_name` because the underlying scheduler use this
  // name to fine a batching queue. Since we are using one scheduler per batch
  // kernel, this may not be necessary.
  // TODO: Revisit this to see if we should just have single batch
  // queue per batch scheduler.
  absl::Status status;
  if (ShouldWarmupAllBatchSizes(context.metadata.model_name,
                                context.metadata.model_version)) {
    status = batch_resource_->RegisterInputsForAllBatchSizes(
        guid, &context, GetNumOutputs(), /*batcher_queue_name=*/"batch_queue",
        create_batch_task_fn, std::move(done_callback));
  } else {
    status = batch_resource_->RegisterInput(
        guid, &context, GetNumOutputs(), /*batcher_queue_name=*/"batch_queue",
        create_batch_task_fn, std::move(done_callback));
  }
  if (!status.ok()) {
    future = tsl::Future<>(status);
  }
  return future;
}

absl::Status BatchRunnerOp::MarkFullyInitialized() {
  for (auto& kernel : batch_resource_->batched_graph()) {
    TF_RETURN_IF_ERROR(kernel->MarkFullyInitialized());
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Kernel>> CreateBatchRunnerOp(
    std::vector<std::unique_ptr<Kernel>> kernels,
    const BatchRunnerOpOptions& options, tsl::thread::ThreadPool* thread_pool) {
  if (kernels.empty()) {
    return absl::InvalidArgumentError("At least one kernel is required.");
  }
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options scheduler_options;

  scheduler_options.num_batch_threads = options.num_batch_threads;
  scheduler_options.scheduler_scope = options.scheduler_config.scheduler_scope;
  scheduler_options.queue_selection_policy =
      options.scheduler_config.queue_selection_policy;

  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_RETURN_IF_ERROR(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      scheduler_options, &batcher));
  BatchResourceBase::QueueOptions queue_options =
      XlaServingBatchResource::GetBatcherQueueOptions(
          scheduler_options.num_batch_threads, options.max_batch_size,
          options.batch_timeout_micros, options.max_enqueued_batches,
          options.allowed_batch_sizes, options.enable_large_batch_splitting,
          options.disable_padding, options.pad_variable_length_inputs,
          options.batch_padding_policy,
          options.low_priority_max_batch_size,
          options.low_priority_batch_timeout_micros,
          options.low_priority_max_enqueued_batches,
          options.low_priority_allowed_batch_sizes,
          options.mixed_priority_batching_policy,
          options.priority_batching_policy,
          options.priority_aware_batching_options, thread_pool,
          options.allocator, options.ragged_inputs);

  tsl::core::RefCountPtr<XlaServingBatchResource> batch_resource(
      new XlaServingBatchResource(std::move(kernels), batcher, queue_options,
                                  options.allowed_batch_sizes, thread_pool,
                                  options.ragged_inputs));
  std::unique_ptr<FlatSignature> input_signature;

  if (!options.input_signature.empty()) {
    input_signature = std::make_unique<FlatSignature>(options.input_signature);
  }
  std::unique_ptr<FlatSignature> output_signature;
  if (!options.output_signature.empty()) {
    output_signature =
        std::make_unique<FlatSignature>(options.output_signature);
  }
  return std::make_unique<BatchRunnerOp>(std::move(batch_resource),
                                         std::move(input_signature),
                                         std::move(output_signature));
}

}  // namespace xla_serving
