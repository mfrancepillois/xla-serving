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

#include "runtime/core/sharding_utils.h"  // from @xla_serving

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/inlined_vector.h"  // from @abseil-cpp
#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/status/status_matchers.h"  // from @abseil-cpp
#include "absl/status/statusor.h"  // from @abseil-cpp
#include "absl/strings/str_cat.h"  // from @abseil-cpp
#include "absl/synchronization/notification.h"  // from @abseil-cpp
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/device_buffer.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/host_buffer_matcher.h"  // from @xla_serving
#include "runtime/core/host_buffer_test_utils.h"  // from @xla_serving
#include "xla/array.h"  // from @xla
#include "xla/hlo/ir/hlo_sharding.h"  // from @xla
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/basic_device_list.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/memory.h"  // from @xla
#include "xla/python/ifrt/mock.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/python/ifrt/test_util.h"  // from @xla
#include "xla/python/pjrt_ifrt/xla_sharding.h"  // from @xla
#include "xla/tsl/concurrency/ref_count.h"  // from @xla
#include "xla/tsl/lib/core/status_test_util.h"  // from @xla
#include "xla/tsl/platform/env.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "xla/xla_data.pb.h"  // from @xla
#include "tsl/platform/ml_dtypes.h"  // from @tsl

namespace xla_serving::sharding_internal {
namespace {

struct ReshardToHostBufferTestParam {
  // split host buffers in natural device order.
  std::vector<HostBuffer> split_buffers;
  HostBuffer expected_out_buffer;
  std::vector<int> device_indices;
  xla::HloSharding sharding;
};

struct HostBufferToArrayTestParam {
  HostBuffer in_buffer;
  std::vector<HostBuffer> expected_out_buffers;
  std::vector<int> device_ids;
  xla::HloSharding sharding;
};

struct HostBuffersDisassembleParam {
  HostBuffer in_buffer;
  std::vector<int> split_partitions;
  absl::StatusOr<std::vector<HostBuffer>> expected_out_buffer;
};

struct HostBuffersAssembleParam {
  std::vector<HostBuffer> in_buffers;
  std::vector<int> concat_nums;
  absl::StatusOr<HostBuffer> expected_out_buffer;
};

using ReshardToHostBufferTest =
    ::testing::TestWithParam<ReshardToHostBufferTestParam>;
using HostBufferToArrayTest =
    ::testing::TestWithParam<HostBufferToArrayTestParam>;

using HostBuffersDisassembleTest =
    ::testing::TestWithParam<HostBuffersDisassembleParam>;

using HostBuffersAssembleTest =
    ::testing::TestWithParam<HostBuffersAssembleParam>;

// Wrapper functions for building sharding specs for a given shape with a
// natural device order.
xla::HloSharding Tile(absl::Span<const int64_t> dims) {
  return xla::HloSharding::IotaTile(dims);
}
xla::HloSharding PartialTile(absl::Span<const int64_t> dims) {
  return xla::HloSharding::PartialTile(xla::TileAssignment(dims));
}
xla::HloSharding Replicate() { return xla::HloSharding::Replicate(); }
xla::HloSharding Maximal(int64_t device_index = 0) {
  return xla::HloSharding::SingleDevice(device_index);
}

TEST_P(HostBuffersDisassembleTest, DisassembledBuffers) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "SplitHostBuffer", kMaxParallelism);
  absl::StatusOr<std::vector<HostBuffer>> out_buffers = DisassembleHostBuffer(
      GetParam().in_buffer, GetParam().split_partitions, thread_pool);
  ASSERT_THAT(out_buffers, absl_testing::StatusIs(
                               GetParam().expected_out_buffer.status().code()));
  if (out_buffers.ok()) {
    for (int i = 0; i < out_buffers->size(); ++i) {
      EXPECT_THAT((*out_buffers)[i],
                  HostBufferEq((*GetParam().expected_out_buffer)[i]));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    HostBuffersManipulationTests, HostBuffersDisassembleTest,
    ::testing::ValuesIn<HostBuffersDisassembleParam>({
        {
            .in_buffer = AsHostBuffer<int32_t>(3),
            .split_partitions = {2},
            .expected_out_buffer = absl::InvalidArgumentError("out of range"),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>(3),
            .split_partitions = {1},
            .expected_out_buffer =
                std::vector<HostBuffer>{
                    AsHostBuffer<int32_t>(3),
                },
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                               xla::ifrt::Shape({4, 2})),
            // Split on first (batching) dimension.
            .split_partitions = {2, 1},
            .expected_out_buffer =
                std::vector<HostBuffer>{
                    AsHostBuffer<int32_t>({1, 2, 3, 4},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({5, 6, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                },
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                               xla::ifrt::Shape({4, 2})),
            // Split on multiple dimension.
            .split_partitions = {2, 2},
            .expected_out_buffer =
                std::vector<HostBuffer>{
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({5, 7}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({6, 8}, xla::ifrt::Shape({2, 1})),
                },
        },
    }));

TEST_P(HostBuffersAssembleTest, AssembledBuffers) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "SplitHostBuffer", kMaxParallelism);
  absl::StatusOr<HostBuffer> out_buffer = MakeHostBufferFromDisassembledBuffers(
      GetParam().in_buffers, GetParam().concat_nums,
      GetParam().in_buffers[0].dtype(), GetParam().expected_out_buffer->shape(),
      thread_pool);
  ASSERT_THAT(out_buffer, absl_testing::StatusIs(
                              GetParam().expected_out_buffer.status().code()));
  if (out_buffer.ok()) {
    EXPECT_THAT((*out_buffer), HostBufferEq((*GetParam().expected_out_buffer)));
  }
}

INSTANTIATE_TEST_SUITE_P(
    HostBuffersManipulationTests, HostBuffersAssembleTest,
    ::testing::ValuesIn<HostBuffersAssembleParam>({
        {
            .in_buffers =
                std::vector<HostBuffer>{
                    AsHostBuffer<int32_t>({1, 2, 3, 4},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({5, 6, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                },
            .concat_nums = {2, 1},
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8}, xla::ifrt::Shape({4, 2})),
        },
    }));

TEST_P(ReshardToHostBufferTest, MakeHostBufferFromDeviceArrays) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  // Create contexts required for the compiler execution.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(auto device_list,
                          xla::ifrt::test_util::GetDevices(
                              client.get(), GetParam().device_indices));

  std::vector<xla::ifrt::ArrayRef> split_arrays;
  for (int i = 0; i < GetParam().split_buffers.size(); ++i) {
    const auto& split_buffer = GetParam().split_buffers[i];
    auto single_device_sharding = xla::ifrt::SingleDeviceSharding::Create(
        device_list->devices()[i], xla::ifrt::MemoryKind());
    TF_ASSERT_OK_AND_ASSIGN(
        auto array,
        client->MakeArrayFromHostBuffer(
            split_buffer.base(), split_buffer.dtype(),
            std::move(split_buffer.shape()), std::nullopt,
            std::move(single_device_sharding),
            /*layout=*/nullptr,
            xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/{}));
    split_arrays.push_back(std::move(array));
  }

  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), GetParam().sharding);
  xla::ifrt::ArrayRef assembled_array;

  TF_ASSERT_OK_AND_ASSIGN(
      assembled_array,
      client->AssembleArrayFromSingleDeviceArrays(
          split_arrays[0]->dtype(), GetParam().expected_out_buffer.shape(),
          ifrt_sharding, absl::MakeSpan(split_arrays),
          xla::ifrt::ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));

  TF_ASSERT_OK_AND_ASSIGN(auto output_buffer,
                          MakeHostBufferFromArray(*client, *assembled_array,
                                                  std::move(ifrt_sharding),
                                                  device_list, thread_pool)
                              .Await());

  EXPECT_THAT(GetParam().expected_out_buffer, HostBufferEq(output_buffer));
}

INSTANTIATE_TEST_SUITE_P(
    HloShardingTests, ReshardToHostBufferTest,
    ::testing::ValuesIn<ReshardToHostBufferTestParam>({
        // Maximal
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>(3),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(3),
            .device_indices = {0},
            .sharding = Maximal(0),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>(3),
                    AsHostBuffer<int32_t>(4),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>({4},
                                                         xla::ifrt::Shape({})),
            .device_indices = {0, 1},
            .sharding = Maximal(1),
        },

        // Full replication.
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>(1),
                    AsHostBuffer<int32_t>(1),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>({1},
                                                         xla::ifrt::Shape({})),
            .device_indices = {0, 1},
            .sharding = Replicate(),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3, 1})),
                    AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3, 1})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3, 1})),
            .device_indices = {0, 1},
            .sharding = Replicate(),
        },

        // 1-D sharding
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                                         xla::ifrt::Shape({4})),
            .device_indices = {0, 1},
            .sharding = Tile({2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<tsl::int4, int>({1, 2}, xla::ifrt::Shape({2})),
                    AsHostBuffer<tsl::int4, int>({3, 4}, xla::ifrt::Shape({2})),
                },
            .expected_out_buffer = AsHostBuffer<tsl::int4, int>(
                {1, 2, 3, 4}, xla::ifrt::Shape({4})),
            .device_indices = {0, 1},
            .sharding = Tile({2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2})),
            .device_indices = {0, 1},
            .sharding = Tile({2, 1}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({1, 2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({1, 2, 1})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4}, xla::ifrt::Shape({1, 2, 2})),
            .device_indices = {0, 1},
            .sharding = Tile({1, 1, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({5, 6}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({7, 8}, xla::ifrt::Shape({1, 2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8}, xla::ifrt::Shape({4, 2})),
            .device_indices = {0, 1, 2, 3},
            .sharding = Tile({4, 1}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3, 5, 7},
                                          xla::ifrt::Shape({4, 1})),
                    AsHostBuffer<int32_t>({2, 4, 6, 8},
                                          xla::ifrt::Shape({4, 1})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},

                                      xla::ifrt::Shape({4, 2})),
            .device_indices = {0, 1},
            .sharding = Tile({1, 2}),
        },
        // 2-D sharding
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 5, 6},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({3, 4, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({9, 10, 13, 14},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({11, 12, 15, 16},
                                          xla::ifrt::Shape({2, 2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},

                xla::ifrt::Shape({4, 4})),
            .device_indices = {0, 1, 2, 3},
            .sharding = Tile({2, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 5, 6},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({3, 4, 7, 8},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({9, 10, 13, 14},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({11, 12, 15, 16},
                                          xla::ifrt::Shape({2, 1, 2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},

                xla::ifrt::Shape({4, 1, 4})),
            .device_indices = {0, 1, 2, 3},
            .sharding = Tile({2, 1, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 5, 6},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({3, 4, 7, 8},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({9, 10, 13, 14},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({11, 12, 15, 16},
                                          xla::ifrt::Shape({2, 1, 2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},

                xla::ifrt::Shape({4, 1, 4})),
            .device_indices = {3, 2, 1, 0},
            .sharding = Tile({2, 1, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({3, 4, 9, 10},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({5, 6, 11, 12},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({13, 14, 19, 20},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({15, 16, 21, 22},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({17, 18, 23, 24},
                                          xla::ifrt::Shape({2, 2})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24},
                xla::ifrt::Shape({4, 6})),
            .device_indices = {0, 1, 2, 3, 4, 5},
            .sharding = Tile({2, 3}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({2}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({3}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({4}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({5}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({6}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({7}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({8}, xla::ifrt::Shape({1, 1})),
                },
            .expected_out_buffer = AsHostBuffer<int32_t>(
                {1, 2, 3, 4, 5, 6, 7, 8}, xla::ifrt::Shape({2, 4})),
            .device_indices = {0, 1, 2, 3, 4, 5, 6, 7},
            .sharding = Tile({2, 4}),
        },
        // Partial replication
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({2, 1})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2})),
            .device_indices = {0, 1, 2, 3},
            .sharding = PartialTile({1, 2, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2})),
            .device_indices = {0, 1, 2, 3},
            .sharding = PartialTile({2, 1, 2}),
        },
        {
            .split_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .expected_out_buffer =
                AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2})),
            .device_indices = {3, 2, 1, 0},
            .sharding = PartialTile({2, 1, 2}),
        },
    }));

TEST_P(HostBufferToArrayTest, MakeArrayFromHostBuffer) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  auto input_buffer = GetParam().in_buffer;

  // Create contexts required for the compiler execution.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client.get(),
                                       absl::MakeSpan(GetParam().device_ids)));

  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), GetParam().sharding);

  TF_ASSERT_OK_AND_ASSIGN(
      auto assembled_array,
      MakeArrayFromHostBuffer(*client, input_buffer, device_list,
                              std::move(ifrt_sharding), thread_pool));

  TF_ASSERT_OK_AND_ASSIGN(
      auto disassembled_arrays,
      assembled_array->DisassembleIntoSingleDeviceArrays(
          xla::ifrt::ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_EQ(disassembled_arrays.size(), GetParam().expected_out_buffers.size());

  for (int i = 0; i < disassembled_arrays.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("Array ", i, " of ", disassembled_arrays.size()));
    auto disassembled_array = disassembled_arrays[i];
    auto expected_out_buffer = GetParam().expected_out_buffers[i];
    ASSERT_EQ(disassembled_array->shape(), expected_out_buffer.shape());
    HostBuffer out_buffer(expected_out_buffer.dtype(),
                          expected_out_buffer.shape());
    TF_ASSERT_OK(
        disassembled_array
            ->CopyToHostBuffer(out_buffer.base(), std::nullopt,
                               xla::ifrt::ArrayCopySemantics::kAlwaysCopy)
            .Await());
    EXPECT_THAT(expected_out_buffer, HostBufferEq(out_buffer));
  }
}

INSTANTIATE_TEST_SUITE_P(
    HostBufferToArrayTests, HostBufferToArrayTest,
    ::testing::ValuesIn<HostBufferToArrayTestParam>({
        // Single device
        {
            .in_buffer = AsHostBuffer<int32_t>(1),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>(1),
                },
            .device_ids = {0},
            .sharding = Replicate(),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>(2),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>(2),
                },
            .device_ids = {0},
            .sharding = Maximal(0),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>(3),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>(3),
                },
            .device_ids = {0, 1},
            .sharding = Maximal(1),
        },
        // Full replication.
        {
            .in_buffer = AsHostBuffer<int32_t>(1),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>(1),
                    AsHostBuffer<int32_t>(1),
                },
            .device_ids = {0, 1},
            .sharding = Replicate(),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3},
                                               xla::ifrt::Shape({3, 1})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3, 1})),
                    AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3, 1})),
                },
            .device_ids = {0, 1},
            .sharding = Replicate(),
        },
        // 1-D sharding
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                               xla::ifrt::Shape({4})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({2})),
                },
            .device_ids = {0, 1},
            .sharding = Tile({2}),
        },
        {
            .in_buffer = AsHostBuffer<tsl::uint4, int>({1, 2, 3, 4},
                                                       xla::ifrt::Shape({4})),
            .expected_out_buffers =
                {
                    AsHostBuffer<tsl::uint4, int>({1, 2},
                                                  xla::ifrt::Shape({2})),
                    AsHostBuffer<tsl::uint4, int>({3, 4},
                                                  xla::ifrt::Shape({2})),
                },
            .device_ids = {0, 1},
            .sharding = Tile({2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                               xla::ifrt::Shape({2, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .device_ids = {0, 1},
            .sharding = Tile({2, 1}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                               xla::ifrt::Shape({1, 2, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({1, 2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({1, 2, 1})),
                },
            .device_ids = {0, 1},
            .sharding = Tile({1, 1, 2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                               xla::ifrt::Shape({4, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({5, 6}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({7, 8}, xla::ifrt::Shape({1, 2})),
                },
            .device_ids = {0, 1, 2, 3},
            .sharding = Tile({4, 1}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                               xla::ifrt::Shape({4, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3, 5, 7},
                                          xla::ifrt::Shape({4, 1})),
                    AsHostBuffer<int32_t>({2, 4, 6, 8},
                                          xla::ifrt::Shape({4, 1})),
                },
            .device_ids = {0, 1},
            .sharding = Tile({1, 2}),
        },
        // 2-D sharding
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                                11, 12, 13, 14, 15, 16},
                                               xla::ifrt::Shape({4, 4})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 5, 6},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({3, 4, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({9, 10, 13, 14},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({11, 12, 15, 16},
                                          xla::ifrt::Shape({2, 2})),
                },
            .device_ids = {0, 1, 2, 3},
            .sharding = Tile({2, 2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                                11, 12, 13, 14, 15, 16},
                                               xla::ifrt::Shape({4, 1, 4})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 5, 6},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({3, 4, 7, 8},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({9, 10, 13, 14},
                                          xla::ifrt::Shape({2, 1, 2})),
                    AsHostBuffer<int32_t>({11, 12, 15, 16},
                                          xla::ifrt::Shape({2, 1, 2})),
                },
            .device_ids = {0, 1, 2, 3},
            .sharding = Tile({2, 1, 2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>(
                {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24},
                xla::ifrt::Shape({4, 6})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2, 7, 8},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({3, 4, 9, 10},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({5, 6, 11, 12},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({13, 14, 19, 20},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({15, 16, 21, 22},
                                          xla::ifrt::Shape({2, 2})),
                    AsHostBuffer<int32_t>({17, 18, 23, 24},
                                          xla::ifrt::Shape({2, 2})),
                },
            .device_ids = {0, 1, 2, 3, 4, 5},
            .sharding = Tile({2, 3}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                               xla::ifrt::Shape({2, 4})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({2}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({3}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({4}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({5}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({6}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({7}, xla::ifrt::Shape({1, 1})),
                    AsHostBuffer<int32_t>({8}, xla::ifrt::Shape({1, 1})),
                },
            .device_ids = {0, 1, 2, 3, 4, 5, 6, 7},
            .sharding = Tile({2, 4}),
        },
        // Partial replication
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                               xla::ifrt::Shape({2, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({1, 3}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({2, 1})),
                    AsHostBuffer<int32_t>({2, 4}, xla::ifrt::Shape({2, 1})),
                },
            .device_ids = {0, 1, 2, 3},
            .sharding = PartialTile({1, 2, 2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},
                                               xla::ifrt::Shape({2, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .device_ids = {0, 1, 2, 3},
            .sharding = PartialTile({2, 1, 2}),
        },
        {
            .in_buffer = AsHostBuffer<int32_t>({1, 2, 3, 4},

                                               xla::ifrt::Shape({2, 2})),
            .expected_out_buffers =
                {
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({1, 2}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                    AsHostBuffer<int32_t>({3, 4}, xla::ifrt::Shape({1, 2})),
                },
            .device_ids = {3, 2, 1, 0},
            .sharding = PartialTile({2, 1, 2}),
        },
    }));

TEST(ShardingUtilsTest, MismatchRank) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  HostBuffer input_buffer =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 1, 2}));

  // Create contexts required for the compiler execution.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(
      auto device_list, xla::ifrt::test_util::GetDevices(client.get(), {0, 1}));

  xla::HloSharding sharding = Tile({2, 1});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), sharding);

  EXPECT_THAT(MakeArrayFromHostBuffer(*client, input_buffer, device_list,
                                      std::move(ifrt_sharding), thread_pool),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  "shape must have 2 dimensions, but has 3 dimensions: "
                  "shape=[2,1,2], sharding={devices=[2,1]<=[2]}"));
}

TEST(ShardingUtilsTest, HostDramReclamation) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", kMaxParallelism);

  absl::Notification memory_freed;
  constexpr size_t kSize = 1024 * 1024;
  float* raw_data = new float[kSize];
  std::fill(raw_data, raw_data + kSize, 1.0f);

  xla::ifrt::Shape shape({static_cast<int64_t>(kSize)});

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::DeviceListRef device_list,
                          xla::ifrt::test_util::GetDevices(client.get(), {0}));

  xla::HloSharding sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), sharding);

  absl::StatusOr<xla::ifrt::ArrayRef> assembled_array;
  {
    auto owner =
        std::shared_ptr<void>(raw_data, [&memory_freed, raw_data](void*) {
          delete[] raw_data;
          memory_freed.Notify();
        });

    HostBuffer host_buffer(
        raw_data, xla::ifrt::DType(xla::ifrt::DType::Kind::kF32), shape, owner);
    ASSERT_FALSE(memory_freed.HasBeenNotified());

    assembled_array =
        MakeArrayFromHostBuffer(*client, host_buffer, device_list,
                                std::move(ifrt_sharding), thread_pool);
  }

  // At this point, local host_buffer and local owner are destroyed.
  // Memory should only be kept alive by PJRT.
  ASSERT_OK(assembled_array);

  // Verify array ready, which should trigger callback and free memory.
  ASSERT_OK((*assembled_array)->GetReadyFuture().Await());

  memory_freed.WaitForNotification();
}

TEST(ShardingUtilsTest, MakeHostBufferFromSingleDeviceArrayOnDevice1) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", kMaxParallelism);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client.get(), {0, 1}));

  HostBuffer input_buffer =
      AsHostBuffer<int32_t>({10, 20}, xla::ifrt::Shape({2}));

  xla::HloSharding sharding = xla::HloSharding::SingleDevice(1);
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), sharding);

  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::ArrayRef array,
      MakeArrayFromHostBuffer(*client, input_buffer, device_list, ifrt_sharding,
                              thread_pool));

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer output_buffer,
      MakeHostBufferFromArray(*client, *array, ifrt_sharding, device_list,
                              thread_pool)
          .Await());

  EXPECT_THAT(output_buffer, HostBufferEq(input_buffer));
}

TEST(ShardingUtilsTest, MakeArrayFromHostBufferExplicitDeviceTarget) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      auto device_list, xla::ifrt::test_util::GetDevices(client.get(), {0, 1}));
  ASSERT_GE(device_list->devices().size(), 2);

  auto target_device = device_list->devices()[1];

  xla::ifrt::ShardingRef ifrt_sharding =
      xla::ifrt::SingleDeviceSharding::Create(target_device,
                                              xla::ifrt::MemoryKind());

  HostBuffer input_buffer = AsHostBuffer<int32_t>(42);

  TF_ASSERT_OK_AND_ASSIGN(
      auto assembled_array,
      MakeArrayFromHostBuffer(*client, input_buffer, device_list,
                              std::move(ifrt_sharding), thread_pool));

  TF_ASSERT_OK_AND_ASSIGN(
      auto disassembled_arrays,
      assembled_array->DisassembleIntoSingleDeviceArrays(
          xla::ifrt::ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_EQ(disassembled_arrays.size(), 1);
  EXPECT_EQ(disassembled_arrays[0]->sharding().devices()->devices().size(), 1);
  EXPECT_EQ(disassembled_arrays[0]->sharding().devices()->devices()[0],
            target_device);
}

TEST(ShardingUtilsTest, MakeHostBufferFromNativeSingleDeviceArray) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      auto device_list, xla::ifrt::test_util::GetDevices(client.get(), {0, 1}));
  ASSERT_GE(device_list->devices().size(), 2);

  auto target_device = device_list->devices()[1];

  xla::HloSharding sharding =
      xla::HloSharding::SingleDevice(target_device->Id().value());
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), sharding);

  HostBuffer input_buffer = AsHostBuffer<int32_t>(42);

  auto single_device_sharding = xla::ifrt::SingleDeviceSharding::Create(
      target_device, xla::ifrt::MemoryKind());

  TF_ASSERT_OK_AND_ASSIGN(
      auto single_device_array,
      client->MakeArrayFromHostBuffer(
          input_buffer.base(), input_buffer.dtype(), input_buffer.shape(),
          std::nullopt, std::move(single_device_sharding),
          /*layout=*/nullptr,
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/{}));

  TF_ASSERT_OK_AND_ASSIGN(auto output_buffer,
                          MakeHostBufferFromArray(*client, *single_device_array,
                                                  std::move(ifrt_sharding),
                                                  device_list, thread_pool)
                              .Await());

  EXPECT_THAT(input_buffer, HostBufferEq(output_buffer));
}

TEST(ShardingUtilsTest, MakeDeviceBufferFromPinnedHost) {
  constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", kMaxParallelism);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::DeviceListRef device_list,
                          xla::ifrt::test_util::GetDevices(client.get(), {0}));

  xla::ifrt::ShardingRef ifrt_sharding =
      xla::ifrt::SingleDeviceSharding::Create(device_list->devices()[0],
                                              xla::ifrt::MemoryKind());

  auto storage = std::make_shared<std::vector<int32_t>>(
      std::initializer_list<int32_t>{10, 20, 30, 40});
  HostBuffer host_buffer(storage->data(),
                         xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({4}), storage);

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceBuffer device_buffer,
      MakeDeviceBufferFromPinnedHost(client, host_buffer, device_list,
                                     ifrt_sharding, thread_pool));

  EXPECT_EQ(device_buffer.memory_kind, BufferMemoryKind::kPinnedHost);
  EXPECT_EQ(device_buffer.ifrt_array->shape(), xla::ifrt::Shape({4}));
  EXPECT_EQ(device_buffer.ifrt_array->sharding().memory_kind(),
            xla::ifrt::MemoryKind("pinned_host"));
  EXPECT_EQ(device_buffer.owner, storage);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer readback_buffer,
      MakeHostBufferFromArray(*client, *device_buffer.ifrt_array, ifrt_sharding,
                              device_list, thread_pool)
          .Await());
  EXPECT_THAT(readback_buffer, HostBufferEq(host_buffer));
}

TEST(ShardingUtilsTest, MakeArrayFromHostBufferStrided) {
  constexpr int kMaxParallelism = 4;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "Resharding", kMaxParallelism);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(
      auto device_list, xla::ifrt::test_util::GetDevices(client.get(), {0, 1}));

  auto storage = std::make_shared<std::vector<int32_t>>(
      std::initializer_list<int32_t>{10, 20, 30, 40});
  absl::InlinedVector<int64_t, 4> byte_strides = {8};
  HostBuffer strided_buffer(
      storage->data(), xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
      xla::ifrt::Shape({2}), byte_strides, storage);

  HostBuffer expected_dense =
      AsHostBuffer<int32_t>({10, 30}, xla::ifrt::Shape({2}));

  // SingleDeviceSharding
  xla::ifrt::ShardingRef single_device_sharding =
      xla::ifrt::SingleDeviceSharding::Create(device_list->devices()[0],
                                              xla::ifrt::MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::ArrayRef single_arr,
      MakeArrayFromHostBuffer(*client, strided_buffer, device_list,
                              single_device_sharding, thread_pool));
  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer single_out,
      MakeHostBufferFromArray(*client, *single_arr, single_device_sharding,
                              device_list, thread_pool)
          .Await());
  EXPECT_THAT(single_out, HostBufferEq(expected_dense));

  // Replicated HloSharding
  xla::HloSharding replicated_sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef ifrt_replicated = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), replicated_sharding);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::ArrayRef rep_arr,
      MakeArrayFromHostBuffer(*client, strided_buffer, device_list,
                              ifrt_replicated, thread_pool));
  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer rep_out,
      MakeHostBufferFromArray(*client, *rep_arr, ifrt_replicated, device_list,
                              thread_pool)
          .Await());
  EXPECT_THAT(rep_out, HostBufferEq(expected_dense));
}

class CopyArrayToHostBufferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(client_, xla::ifrt::test_util::GetClient());
    TF_ASSERT_OK_AND_ASSIGN(
        device_list_, xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
  }

  absl::StatusOr<xla::ifrt::ArrayRef> MakeArray(
      const HostBuffer& source, const xla::ifrt::ShardingRef& sharding) {
    return MakeArrayFromHostBuffer(*client_, source, device_list_, sharding,
                                   thread_pool_);
  }

  static constexpr int kMaxParallelism = 16;
  tsl::thread::ThreadPool thread_pool_{
      tsl::Env::Default(), tsl::ThreadOptions(), "CopyTest", kMaxParallelism};
  std::shared_ptr<xla::ifrt::Client> client_;
  xla::ifrt::DeviceListRef device_list_;
};

// The copy must land in the caller's memory itself, so check the bytes at the
// address the caller passed in, for each sharding that keeps the whole value on
// one device.
TEST_F(CopyArrayToHostBufferTest, CopiesIntoCallerMemory) {
  const HostBuffer source =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2}));
  const std::vector<xla::ifrt::ShardingRef> shardings = {
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[0],
                                              xla::ifrt::MemoryKind()),
      xla::ifrt::HloSharding::Create(device_list_, xla::ifrt::MemoryKind(),
                                     xla::HloSharding::Replicate()),
  };
  for (const xla::ifrt::ShardingRef& sharding : shardings) {
    SCOPED_TRACE(absl::StrCat(*sharding));
    TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::ArrayRef array,
                            MakeArray(source, sharding));
    HostBuffer destination =
        AsHostBuffer<int32_t>({0, 0, 0, 0}, xla::ifrt::Shape({2, 2}));
    ASSERT_OK(
        CopyArrayToHostBuffer(*client_, *array, sharding, destination).Await());
    EXPECT_THAT(destination, HostBufferEq(source));
  }
}

// Only the element count has to match: a destination of another shape but the
// same size receives the data in row-major order.
TEST_F(CopyArrayToHostBufferTest, AcceptsDestinationOfSameSize) {
  const HostBuffer source =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::ArrayRef array,
                          MakeArray(source, sharding));
  HostBuffer destination =
      AsHostBuffer<int32_t>({0, 0, 0, 0}, xla::ifrt::Shape({4}));
  ASSERT_OK(
      CopyArrayToHostBuffer(*client_, *array, sharding, destination).Await());
  EXPECT_THAT(destination, HostBufferEq(AsHostBuffer<int32_t>(
                               {1, 2, 3, 4}, xla::ifrt::Shape({4}))));
}

TEST_F(CopyArrayToHostBufferTest, RejectsMismatchedDtype) {
  const HostBuffer source =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::ArrayRef array,
                          MakeArray(source, sharding));
  HostBuffer destination =
      AsHostBuffer<float>({0, 0, 0, 0}, xla::ifrt::Shape({2, 2}));
  EXPECT_THAT(
      CopyArrayToHostBuffer(*client_, *array, sharding, destination).Await(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("dtype")));
}

TEST_F(CopyArrayToHostBufferTest, RejectsMismatchedElementCount) {
  const HostBuffer source =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::ArrayRef array,
                          MakeArray(source, sharding));
  HostBuffer destination = AsHostBuffer<int32_t>({0, 0}, xla::ifrt::Shape({2}));
  EXPECT_THAT(
      CopyArrayToHostBuffer(*client_, *array, sharding, destination).Await(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("same number of elements")));
}

// A tiled array's data is split across devices, so no single device-to-host
// copy can fill one buffer with it.
TEST_F(CopyArrayToHostBufferTest, RejectsTiledArray) {
  const HostBuffer source =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({4}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), xla::HloSharding::IotaTile({2}));
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::ArrayRef array,
                          MakeArray(source, sharding));
  HostBuffer destination =
      AsHostBuffer<int32_t>({0, 0, 0, 0}, xla::ifrt::Shape({4}));
  EXPECT_THAT(
      CopyArrayToHostBuffer(*client_, *array, sharding, destination).Await(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             ::testing::HasSubstr("split across devices")));
}

template <typename T>
std::vector<T> ReadStridedValues(const HostBuffer& buffer) {
  absl::Span<const int64_t> dims = buffer.shape().dims();
  if (!buffer.byte_strides().has_value() ||
      buffer.byte_strides()->size() != dims.size()) {
    ADD_FAILURE() << "Expected byte_strides matching rank " << dims.size();
    return {};
  }
  absl::Span<const int64_t> strides = *buffer.byte_strides();
  std::vector<T> values;
  values.reserve(buffer.shape().num_elements());
  const auto* base = static_cast<const uint8_t*>(buffer.base());
  std::function<void(size_t, int64_t)> collect = [&](size_t dim,
                                                     int64_t offset) {
    if (dim == dims.size()) {
      T value;
      std::memcpy(&value, base + offset, sizeof(T));
      values.push_back(value);
      return;
    }
    for (int64_t i = 0; i < dims[dim]; ++i) {
      collect(dim + 1, offset + i * strides[dim]);
    }
  };
  collect(0, 0);
  return values;
}

class CreateTiledHostBufferViewsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(client_, xla::ifrt::test_util::GetClient());
  }

  std::shared_ptr<xla::ifrt::Client> client_;
};

TEST_F(CreateTiledHostBufferViewsTest, Tiles1DZeroCopyAndSharesOwner) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2}));

  HostBuffer input =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({4}));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 2);

  const auto* input_base = static_cast<const uint8_t*>(input.base());
  EXPECT_EQ(views[0].base(), input_base);
  EXPECT_EQ(views[1].base(), input_base + 2 * sizeof(int32_t));
  for (const HostBuffer& view : views) {
    EXPECT_EQ(view.dtype(), input.dtype());
    EXPECT_EQ(view.shape(), xla::ifrt::Shape({2}));
    EXPECT_THAT(view.byte_strides(),
                ::testing::Optional(::testing::ElementsAre(
                    static_cast<int64_t>(sizeof(int32_t)))));
    EXPECT_EQ(view.owner(), input.owner());
  }
  EXPECT_THAT(ReadStridedValues<int32_t>(views[0]),
              ::testing::ElementsAre(10, 20));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[1]),
              ::testing::ElementsAre(30, 40));

  // Mutating `input` is immediately visible through the zero-copy view.
  static_cast<int32_t*>(input.base())[2] = 99;
  EXPECT_THAT(ReadStridedValues<int32_t>(views[1]),
              ::testing::ElementsAre(99, 40));
}

TEST_F(CreateTiledHostBufferViewsTest, Tiles2DWithNonContiguousParentStrides) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1, 2, 3, 4, 5}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2, 3}));

  std::vector<int32_t> data(24);
  std::iota(data.begin(), data.end(), 1);
  HostBuffer input = AsHostBuffer<int32_t>(data, xla::ifrt::Shape({4, 6}));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 6);

  const auto* input_base = static_cast<const uint8_t*>(input.base());
  constexpr int64_t kRowStride = 6 * sizeof(int32_t);
  constexpr int64_t kColStride = sizeof(int32_t);
  for (int row_tile = 0; row_tile < 2; ++row_tile) {
    for (int col_tile = 0; col_tile < 3; ++col_tile) {
      int idx = row_tile * 3 + col_tile;
      SCOPED_TRACE(absl::StrCat("Tile ", idx));
      int64_t expected_offset =
          (row_tile * 2) * kRowStride + (col_tile * 2) * kColStride;
      EXPECT_EQ(views[idx].base(), input_base + expected_offset);
      EXPECT_EQ(views[idx].shape(), xla::ifrt::Shape({2, 2}));
      EXPECT_THAT(
          views[idx].byte_strides(),
          ::testing::Optional(::testing::ElementsAre(kRowStride, kColStride)));
      EXPECT_EQ(views[idx].owner(), input.owner());

      std::vector<int32_t> expected;
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
          expected.push_back((row_tile * 2 + r) * 6 + (col_tile * 2 + c) + 1);
        }
      }
      EXPECT_THAT(ReadStridedValues<int32_t>(views[idx]),
                  ::testing::ElementsAreArray(expected));
    }
  }
}

TEST_F(CreateTiledHostBufferViewsTest, Tiles3DMultiAxisWrapAround) {
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::DeviceListRef device_list,
                          xla::ifrt::test_util::GetDevices(
                              client_.get(), {0, 1, 2, 3, 4, 5, 6, 7}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2, 2, 2}));

  std::vector<int32_t> data(64);
  std::iota(data.begin(), data.end(), 0);
  HostBuffer input = AsHostBuffer<int32_t>(data, xla::ifrt::Shape({4, 4, 4}));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 8);

  for (int t0 = 0; t0 < 2; ++t0) {
    for (int t1 = 0; t1 < 2; ++t1) {
      for (int t2 = 0; t2 < 2; ++t2) {
        int idx = t0 * 4 + t1 * 2 + t2;
        EXPECT_EQ(views[idx].shape(), xla::ifrt::Shape({2, 2, 2}));
        std::vector<int32_t> expected;
        for (int d0 = 0; d0 < 2; ++d0) {
          for (int d1 = 0; d1 < 2; ++d1) {
            for (int d2 = 0; d2 < 2; ++d2) {
              expected.push_back((t0 * 2 + d0) * 16 + (t1 * 2 + d1) * 4 +
                                 (t2 * 2 + d2));
            }
          }
        }
        EXPECT_THAT(ReadStridedValues<int32_t>(views[idx]),
                    ::testing::ElementsAreArray(expected));
      }
    }
  }
}

TEST_F(CreateTiledHostBufferViewsTest, PartialReplicationSharesSameOffset) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1, 2, 3}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), PartialTile({1, 2, 2}));

  HostBuffer input =
      AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8}, xla::ifrt::Shape({2, 4}));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 4);

  EXPECT_EQ(views[0].base(), views[1].base());
  EXPECT_EQ(views[2].base(), views[3].base());
  EXPECT_NE(views[0].base(), views[2].base());
  EXPECT_THAT(ReadStridedValues<int32_t>(views[0]),
              ::testing::ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[1]),
              ::testing::ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[2]),
              ::testing::ElementsAre(3, 4, 7, 8));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[3]),
              ::testing::ElementsAre(3, 4, 7, 8));
}

TEST_F(CreateTiledHostBufferViewsTest, ReversedDeviceOrderMatchesDevices) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
  // Assign tile 0 (origin [0]) to device 1 and tile 1 (origin [2]) to device 0.
  xla::HloSharding reversed =
      xla::HloSharding::Tile(xla::Array<int64_t>({2}, {1, 0}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), reversed);

  HostBuffer input =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({4}));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 2);

  EXPECT_THAT(ReadStridedValues<int32_t>(views[0]),
              ::testing::ElementsAre(30, 40));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[1]),
              ::testing::ElementsAre(10, 20));
}

TEST_F(CreateTiledHostBufferViewsTest, CustomColumnMajorAndNulloptStrides) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));

  // Column-major layout for logical shape [2, 4]:
  //   [[1, 2, 3, 4],
  //    [5, 6, 7, 8]]
  auto col_major_storage = std::make_shared<std::vector<int32_t>>(
      std::initializer_list<int32_t>{1, 5, 2, 6, 3, 7, 4, 8});
  absl::InlinedVector<int64_t, 4> col_major_strides = {
      static_cast<int64_t>(sizeof(int32_t)),
      static_cast<int64_t>(2 * sizeof(int32_t))};
  HostBuffer col_major_input(
      col_major_storage->data(), xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
      xla::ifrt::Shape({2, 4}), col_major_strides, col_major_storage);
  xla::ifrt::ShardingRef sharding_2d = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({1, 2}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<HostBuffer> col_views,
      CreateTiledHostBufferViews(col_major_input, sharding_2d));
  ASSERT_EQ(col_views.size(), 2);
  EXPECT_THAT(col_views[0].byte_strides(),
              ::testing::Optional(::testing::ElementsAre(4, 8)));
  EXPECT_THAT(col_views[1].byte_strides(),
              ::testing::Optional(::testing::ElementsAre(4, 8)));
  EXPECT_THAT(ReadStridedValues<int32_t>(col_views[0]),
              ::testing::ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(ReadStridedValues<int32_t>(col_views[1]),
              ::testing::ElementsAre(3, 4, 7, 8));

  // Explicit std::nullopt byte_strides and null owner fall back to default
  // row-major strides while preserving null ownership.
  int32_t raw_data[4] = {10, 20, 30, 40};
  HostBuffer unowned_input(raw_data,
                           xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                           xla::ifrt::Shape({4}), /*byte_strides=*/std::nullopt,
                           /*owner=*/nullptr);
  xla::ifrt::ShardingRef sharding_1d = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2}));
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<HostBuffer> unowned_views,
      CreateTiledHostBufferViews(unowned_input, sharding_1d));
  ASSERT_EQ(unowned_views.size(), 2);
  EXPECT_EQ(unowned_views[0].owner(), nullptr);
  EXPECT_EQ(unowned_views[1].owner(), nullptr);
  EXPECT_THAT(ReadStridedValues<int32_t>(unowned_views[0]),
              ::testing::ElementsAre(10, 20));
  EXPECT_THAT(ReadStridedValues<int32_t>(unowned_views[1]),
              ::testing::ElementsAre(30, 40));
}

TEST_F(CreateTiledHostBufferViewsTest, FiltersNonAddressableDevices) {
  std::vector<std::unique_ptr<::testing::NiceMock<xla::ifrt::MockDevice>>>
      mock_devices;
  std::vector<xla::ifrt::Device*> raw_devices;
  // Devices 0 and 2 are non-addressable; devices 1 and 3 are addressable.
  for (int i = 0; i < 4; ++i) {
    auto dev = std::make_unique<::testing::NiceMock<xla::ifrt::MockDevice>>();
    ON_CALL(*dev, IsAddressable()).WillByDefault(::testing::Return(i % 2 == 1));
    raw_devices.push_back(dev.get());
    mock_devices.push_back(std::move(dev));
  }
  xla::ifrt::DeviceListRef device_list =
      xla::ifrt::BasicDeviceList::Create(raw_devices);
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2, 2}));

  std::vector<int32_t> data(16);
  std::iota(data.begin(), data.end(), 1);
  HostBuffer input = AsHostBuffer<int32_t>(data, xla::ifrt::Shape({4, 4}));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(input, sharding));
  ASSERT_EQ(views.size(), 2);
  // Device 1 owns top-right tile [0..2, 2..4]; device 3 owns bottom-right
  // tile [2..4, 2..4].
  EXPECT_THAT(ReadStridedValues<int32_t>(views[0]),
              ::testing::ElementsAre(3, 4, 7, 8));
  EXPECT_THAT(ReadStridedValues<int32_t>(views[1]),
              ::testing::ElementsAre(11, 12, 15, 16));
}

TEST_F(CreateTiledHostBufferViewsTest, ZeroElementShapeWithNullBase) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({1, 2}));

  HostBuffer empty_input(/*base=*/nullptr,
                         xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                         xla::ifrt::Shape({0, 4}));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<HostBuffer> views,
                          CreateTiledHostBufferViews(empty_input, sharding));
  ASSERT_EQ(views.size(), 2);
  for (const HostBuffer& view : views) {
    EXPECT_EQ(view.base(), nullptr);
    EXPECT_EQ(view.shape(), xla::ifrt::Shape({0, 2}));
  }
}

TEST_F(CreateTiledHostBufferViewsTest, RejectsInvalidInputs) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
  xla::ifrt::ShardingRef sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2}));
  HostBuffer valid_input =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({4}));

  EXPECT_THAT(CreateTiledHostBufferViews(HostBuffer(), sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("no data")));

  EXPECT_THAT(CreateTiledHostBufferViews(valid_input, nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("null")));

  HostBuffer null_base_input(/*base=*/nullptr,
                             xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
                             xla::ifrt::Shape({4}));
  EXPECT_THAT(CreateTiledHostBufferViews(null_base_input, sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("null base")));

  auto storage = std::make_shared<std::vector<int32_t>>(
      std::initializer_list<int32_t>{1, 2, 3, 4});
  HostBuffer bad_stride_input(
      storage->data(), xla::ifrt::DType(xla::ifrt::DType::Kind::kS32),
      xla::ifrt::Shape({2, 2}), absl::InlinedVector<int64_t, 4>{4}, storage);
  xla::ifrt::ShardingRef sharding_2d = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2, 1}));
  EXPECT_THAT(
      CreateTiledHostBufferViews(bad_stride_input, sharding_2d),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("Byte strides rank")));
}

TEST_F(CreateTiledHostBufferViewsTest,
       RejectsNonTiledUnevenAndIncompatibleShardings) {
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef device_list,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));

  HostBuffer input_4 =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({4}));

  // Non-HloSharding inputs (SingleDeviceSharding and ConcreteSharding).
  xla::ifrt::ShardingRef single_device_sharding =
      xla::ifrt::SingleDeviceSharding::Create(device_list->devices()[0],
                                              xla::ifrt::MemoryKind());
  EXPECT_THAT(CreateTiledHostBufferViews(input_4, single_device_sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("HloSharding")));

  xla::ifrt::ShardingRef concrete_sharding =
      xla::ifrt::ConcreteSharding::Create(
          device_list, xla::ifrt::MemoryKind(), xla::ifrt::Shape({4}),
          {xla::ifrt::Shape({2}), xla::ifrt::Shape({2})});
  EXPECT_THAT(CreateTiledHostBufferViews(input_4, concrete_sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("HloSharding")));

  // Maximal HloSharding over multiple devices.
  xla::ifrt::ShardingRef maximal_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Maximal(0));
  EXPECT_THAT(CreateTiledHostBufferViews(input_4, maximal_sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("tiled")));

  // Fully replicated HloSharding.
  xla::ifrt::ShardingRef replicated_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Replicate());
  EXPECT_THAT(CreateTiledHostBufferViews(input_4, replicated_sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("tiled")));

  // Manual HloSharding.
  xla::ifrt::ShardingRef manual_sharding = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), xla::HloSharding::Manual());
  EXPECT_THAT(CreateTiledHostBufferViews(input_4, manual_sharding),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("tiled")));

  // Tiled HloSharding with non-replicated subgroups (manual / maximal).
  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef four_devices,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1, 2, 3}));
  HostBuffer input_2x2 =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 2}));
  xla::ifrt::ShardingRef manual_subgroup_sharding =
      xla::ifrt::HloSharding::Create(
          four_devices, xla::ifrt::MemoryKind(),
          xla::HloSharding::Subgroup(xla::TileAssignment({2, 1, 2}),
                                     {xla::OpSharding::MANUAL}));
  EXPECT_THAT(
      CreateTiledHostBufferViews(input_2x2, manual_subgroup_sharding),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("non-replicated subgroups")));

  xla::ifrt::ShardingRef maximal_subgroup_sharding =
      xla::ifrt::HloSharding::Create(
          four_devices, xla::ifrt::MemoryKind(),
          xla::HloSharding::Subgroup(xla::TileAssignment({2, 1, 2}),
                                     {xla::OpSharding::MAXIMAL}));
  EXPECT_THAT(
      CreateTiledHostBufferViews(input_2x2, maximal_subgroup_sharding),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("non-replicated subgroups")));

  // Rank mismatch between input shape and sharding.
  xla::ifrt::ShardingRef sharding_2d = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2, 1}));
  HostBuffer input_3d =
      AsHostBuffer<int32_t>({1, 2, 3, 4}, xla::ifrt::Shape({2, 1, 2}));
  EXPECT_THAT(CreateTiledHostBufferViews(input_3d, sharding_2d),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Uneven tiling (3 elements across 2 tiles -> unequal shard shapes).
  xla::ifrt::ShardingRef sharding_1d = xla::ifrt::HloSharding::Create(
      device_list, xla::ifrt::MemoryKind(), Tile({2}));
  HostBuffer input_3 = AsHostBuffer<int32_t>({1, 2, 3}, xla::ifrt::Shape({3}));
  EXPECT_THAT(CreateTiledHostBufferViews(input_3, sharding_1d),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace xla_serving::sharding_internal
