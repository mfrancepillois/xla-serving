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

#ifndef XLA_SERVING_RUNTIME_CORE_ARENA_H2D_TRANSFER_EXECUTOR_H_
#define XLA_SERVING_RUNTIME_CORE_ARENA_H2D_TRANSFER_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/h2d_transfer_executor.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "xla/pjrt/common_pjrt_client.h"  // from @xla
#include "xla/pjrt/host_memory_allocator.h"  // from @xla
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_client.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla

namespace xla_serving {

// Executor that performs explicit arena-based host-to-device transfers using
// OpenXLA's CommonPjRtClient and PjRtRawBuffer APIs across TPU and GPU.
//
// Per target device, allocates a single device arena, coalesces eligible
// tensors through a host arena into a single H2D transfer by default, and
// transfers tensors above a configured byte threshold individually into
// aligned slices of the device arena.
class ArenaH2DTransferExecutor : public H2DTransferExecutor {
 public:
  struct Options {
    // On-device size cutoff (in bytes) above which tensors are transferred
    // individually into their slices of the device arena rather than coalesced
    // through the shared host arena. Must be > 0. Defaults to
    // `std::numeric_limits<int64_t>::max()` (coalescing all eligible tensors),
    // as the optimal cutoff depends on backend and workload benchmarks.
    int64_t individual_transfer_threshold_in_bytes =
        std::numeric_limits<int64_t>::max();
  };

  // Creates an ArenaH2DTransferExecutor if `client` supports arena-based
  // transfers, or returns a non-OK status if `client`, `thread_pool`, or
  // `options` is invalid or `client` is unsupported (e.g. CPU).
  static absl::StatusOr<std::unique_ptr<H2DTransferExecutor>> Create(
      xla::ifrt::Client* client, tsl::thread::ThreadPool* thread_pool,
      Options options);

  ~ArenaH2DTransferExecutor() override = default;

  absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> ExecuteTransfer(
      absl::Span<const HostBuffer> inputs,
      absl::Span<const xla::ifrt::ShardingRef> input_shardings) const override;

 private:
  ArenaH2DTransferExecutor(
      xla::ifrt::PjRtCompatibleClient* absl_nonnull client,
      xla::CommonPjRtClient* absl_nonnull common_pjrt_client,
      xla::HostMemoryAllocator* absl_nonnull host_memory_allocator,
      size_t arena_alignment,
      tsl::thread::ThreadPool* absl_nonnull thread_pool, Options options);

  // IFRT client used for device lookup, array assembly, and fallback
  // transfers. Not owned.
  xla::ifrt::PjRtCompatibleClient* absl_nonnull client_;
  // Underlying PJRT client, cached to avoid repeated dynamic casts during
  // arena allocation and tensor linearization. Not owned.
  xla::CommonPjRtClient* absl_nonnull common_pjrt_client_;
  // Allocator for host arenas and per-tensor host buffers. Not owned.
  xla::HostMemoryAllocator* absl_nonnull host_memory_allocator_;
  // Required byte alignment for slice offsets within a device arena.
  const size_t arena_alignment_;
  // Thread pool used for fallback transfers. Not owned.
  tsl::thread::ThreadPool* absl_nonnull thread_pool_;
  Options options_;
};

class ArenaH2DTransferExecutorFactory : public H2DTransferExecutorFactory {
 public:
  explicit ArenaH2DTransferExecutorFactory(
      ArenaH2DTransferExecutor::Options options = {})
      : options_(std::move(options)) {}

  ~ArenaH2DTransferExecutorFactory() override = default;

  absl::StatusOr<std::unique_ptr<H2DTransferExecutor>> Create(
      xla::ifrt::Client* client, xla::ifrt::DeviceListRef device_list,
      tsl::thread::ThreadPool* thread_pool) override;

 private:
  ArenaH2DTransferExecutor::Options options_;
};

}  // namespace xla_serving

#endif  // XLA_SERVING_RUNTIME_CORE_ARENA_H2D_TRANSFER_EXECUTOR_H_
