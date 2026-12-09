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
#include "runtime/core/arena_h2d_transfer_executor.h"  // from @xla_serving

#include <cstddef>
#include <cstdint>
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
#include "absl/types/span.h"  // from @abseil-cpp
#include "runtime/core/h2d_transfer_executor.h"  // from @xla_serving
#include "runtime/core/host_buffer.h"  // from @xla_serving
#include "runtime/core/host_buffer_matcher.h"  // from @xla_serving
#include "runtime/core/host_buffer_test_utils.h"  // from @xla_serving
#include "runtime/core/sharding_utils.h"  // from @xla_serving
#include "xla/array.h"  // from @xla
#include "xla/hlo/ir/hlo_sharding.h"  // from @xla
#include "xla/hlo/ir/tile_assignment.h"  // from @xla
#include "xla/pjrt/common_pjrt_client.h"  // from @xla
#include "xla/pjrt/host_memory_allocator.h"  // from @xla
#include "xla/pjrt/pjrt_compiler.h"  // from @xla
#include "xla/pjrt/raw_pjrt_client.h"  // from @xla
#include "xla/python/ifrt/array.h"  // from @xla
#include "xla/python/ifrt/client.h"  // from @xla
#include "xla/python/ifrt/device.h"  // from @xla
#include "xla/python/ifrt/device_list.h"  // from @xla
#include "xla/python/ifrt/dtype.h"  // from @xla
#include "xla/python/ifrt/memory.h"  // from @xla
#include "xla/python/ifrt/mock.h"  // from @xla
#include "xla/python/ifrt/rtti.h"  // from @xla
#include "xla/python/ifrt/shape.h"  // from @xla
#include "xla/python/ifrt/sharding.h"  // from @xla
#include "xla/python/ifrt/test_util.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_client.h"  // from @xla
#include "xla/python/pjrt_ifrt/pjrt_device.h"  // from @xla
#include "xla/python/pjrt_ifrt/xla_sharding.h"  // from @xla
#include "xla/tsl/platform/env.h"  // from @xla
#include "xla/tsl/platform/statusor.h"  // from @xla
#include "xla/tsl/platform/threadpool.h"  // from @xla
#include "tsl/platform/bfloat16.h"  // from @tsl
#include "tsl/platform/ml_dtypes.h"  // from @tsl
#include "tsl/platform/tstring.h"  // from @tsl

namespace xla_serving {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::NiceMock;
using ::testing::Return;

// Disassembles `array` into single-device shards and verifies that every
// addressable shard resides on the matching device in `expected_devices` and
// matches the corresponding buffer in `expected_shards`.
void ExpectShardsEq(xla::ifrt::Array& array,
                    absl::Span<const HostBuffer> expected_shards,
                    absl::Span<xla::ifrt::Device* const> expected_devices) {
  ASSERT_EQ(expected_shards.size(), expected_devices.size());
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<xla::ifrt::ArrayRef> shards,
      array.DisassembleIntoSingleDeviceArrays(
          xla::ifrt::ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(shards.size(), expected_devices.size());
  for (size_t k = 0; k < shards.size(); ++k) {
    SCOPED_TRACE(::testing::Message()
                 << "Shard " << k << " of " << shards.size());
    EXPECT_THAT(shards[k]->sharding().devices()->devices(),
                ElementsAre(expected_devices[k]));
    ASSERT_EQ(shards[k]->shape(), expected_shards[k].shape());
    HostBuffer out(expected_shards[k].dtype(), expected_shards[k].shape());
    ASSERT_THAT(
        shards[k]
            ->CopyToHostBuffer(out.base(), std::nullopt,
                               xla::ifrt::ArrayCopySemantics::kAlwaysCopy)
            .Await(),
        IsOk());
    EXPECT_THAT(out, HostBufferEq(expected_shards[k]));
  }
}

// Disassembles `array` into single-device shards and verifies that every
// addressable shard resides on the matching device in `expected_devices` and
// matches `expected`.
void ExpectAllShardsEq(xla::ifrt::Array& array, const HostBuffer& expected,
                       absl::Span<xla::ifrt::Device* const> expected_devices) {
  std::vector<HostBuffer> expected_shards(expected_devices.size(), expected);
  ExpectShardsEq(array, expected_shards, expected_devices);
}

bool IsBackedByCommonPjRtClient(xla::ifrt::Client* client) {
  xla::ifrt::PjRtCompatibleClient* pjrt_client =
      xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleClient>(client);
  return pjrt_client != nullptr && dynamic_cast<xla::CommonPjRtClient*>(
                                       pjrt_client->pjrt_client()) != nullptr;
}

bool SupportsArenaTransfer(xla::ifrt::Client* client) {
  if (client == nullptr || client->platform_id() == xla::CpuId()) {
    return false;
  }
  xla::ifrt::PjRtCompatibleClient* pjrt_client =
      xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleClient>(client);
  if (pjrt_client == nullptr) {
    return false;
  }
  xla::CommonPjRtClient* common_client =
      dynamic_cast<xla::CommonPjRtClient*>(pjrt_client->pjrt_client());
  return common_client != nullptr && common_client->raw_client() != nullptr &&
         !absl::IsUnimplemented(common_client->raw_client()
                                    ->GetDeviceAddressAlignment()
                                    .status());
}

class ArenaH2DTransferExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TF_ASSERT_OK_AND_ASSIGN(client_, xla::ifrt::test_util::GetClient());
    if (!SupportsArenaTransfer(client_.get())) {
      GTEST_SKIP()
          << "ArenaH2DTransferExecutor is not active on this test backend.";
    }
    TF_ASSERT_OK_AND_ASSIGN(
        device_list_, xla::ifrt::test_util::GetDevices(client_.get(), {0, 1}));
    thread_pool_ = std::make_unique<tsl::thread::ThreadPool>(
        tsl::Env::Default(), tsl::ThreadOptions(), "TestThreadPool",
        /*num_threads=*/4);
  }

  std::shared_ptr<xla::ifrt::Client> client_;
  xla::ifrt::DeviceListRef device_list_;
  std::unique_ptr<tsl::thread::ThreadPool> thread_pool_;
};

TEST(ArenaH2DTransferExecutorCreateTest, NullClientReturnsInvalidArgument) {
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", /*num_threads=*/2);
  ArenaH2DTransferExecutor::Options options;
  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(/*client=*/nullptr, &thread_pool,
                                       options),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArenaH2DTransferExecutorCreateTest, NullThreadPoolReturnsInvalidArgument) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  ArenaH2DTransferExecutor::Options options;
  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(client.get(), /*thread_pool=*/nullptr,
                                       options),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArenaH2DTransferExecutorCreateTest,
     NonPositiveThresholdReturnsInvalidArgument) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", /*num_threads=*/2);
  ArenaH2DTransferExecutor::Options zero_options;
  zero_options.individual_transfer_threshold_in_bytes = 0;
  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(client.get(), &thread_pool,
                                       zero_options),
      StatusIs(absl::StatusCode::kInvalidArgument));

  ArenaH2DTransferExecutor::Options negative_options;
  negative_options.individual_transfer_threshold_in_bytes = -1;
  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(client.get(), &thread_pool,
                                       negative_options),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArenaH2DTransferExecutorCreateTest, CpuClientReturnsUnimplemented) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  if (client->platform_id() != xla::CpuId()) {
    GTEST_SKIP() << "Client is not a CPU backend.";
  }
  TF_ASSERT_OK_AND_ASSIGN(xla::ifrt::DeviceListRef device_list,
                          xla::ifrt::test_util::GetDevices(client.get(), {0}));
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", /*num_threads=*/2);
  ArenaH2DTransferExecutor::Options options;
  ArenaH2DTransferExecutorFactory factory(options);

  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(client.get(), &thread_pool, options),
      StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(factory.Create(client.get(), device_list, &thread_pool),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(ArenaH2DTransferExecutorCreateTest,
     NonCommonPjRtClientReturnsUnimplemented) {
  NiceMock<xla::ifrt::MockClient> mock_client;
  ON_CALL(mock_client, platform_id()).WillByDefault(Return(xla::TpuId()));
  ON_CALL(mock_client, platform_name()).WillByDefault(Return("tpu"));

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", /*num_threads=*/2);
  ArenaH2DTransferExecutor::Options options;

  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(&mock_client, &thread_pool, options),
      StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(ArenaH2DTransferExecutorCreateTest,
     UnimplementedDeviceAddressAlignmentReturnsUnimplemented) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  if (client->platform_id() == xla::CpuId() ||
      !IsBackedByCommonPjRtClient(client.get()) ||
      SupportsArenaTransfer(client.get())) {
    GTEST_SKIP() << "Requires a non-CPU CommonPjRtClient without "
                    "GetDeviceAddressAlignment support.";
  }
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                      "TestThreadPool", /*num_threads=*/2);
  ArenaH2DTransferExecutor::Options options;

  EXPECT_THAT(
      ArenaH2DTransferExecutor::Create(client.get(), &thread_pool, options),
      StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(ArenaH2DTransferExecutorTest, SizeMismatchReturnsInvalidArgument) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));
  ASSERT_NE(executor, nullptr);

  HostBuffer input0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer input1 = AsHostBuffer<float>({3.0f, 4.0f}, xla::ifrt::Shape({2}));
  std::vector<HostBuffer> inputs = {input0, input1};

  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding};  // size 1 vs 2

  EXPECT_THAT(executor->ExecuteTransfer(inputs, shardings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ArenaH2DTransferExecutorTest, EmptyInputsSucceeds) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  std::vector<HostBuffer> inputs = {};
  std::vector<xla::ifrt::ShardingRef> shardings = {};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  EXPECT_TRUE(results.empty());
}

TEST_F(ArenaH2DTransferExecutorTest,
       ByteStridesRankMismatchReturnsInvalidArgument) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());

  auto owner =
      std::make_shared<std::vector<int32_t>>(std::vector<int32_t>{10, 20});
  absl::InlinedVector<int64_t, 4> mismatched_strides = {4, 4};
  HostBuffer bad_in(owner->data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                    xla::ifrt::Shape({2}), mismatched_strides, owner);

  EXPECT_THAT(executor->ExecuteTransfer({bad_in}, {sharding}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ArenaH2DTransferExecutorTest, SmallTensorsCoalescedSingleDevice) {
  // Default individual_transfer_threshold_in_bytes (INT64_MAX) coalesces all
  // eligible tensors into the arena.
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  HostBuffer in0 =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f}, xla::ifrt::Shape({3}));
  HostBuffer in1 =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({2, 2}));
  HostBuffer in2 =
      AsHostBuffer<tsl::bfloat16, float>({5.0f, 6.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {in0, in1, in2};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding,
                                                   sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 3);

  for (int i = 0; i < 3; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        xla::ifrt::ArrayRef old_array,
        sharding_internal::MakeArrayFromHostBuffer(
            *client_, inputs[i], device_list_, shardings[i], *thread_pool_));
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer old_out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *old_array, shardings[i], device_list_, *thread_pool_)
            .Await());

    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer new_out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());

    EXPECT_THAT(new_out, HostBufferEq(old_out));
    EXPECT_THAT(new_out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, LargeTensorsIndividualSingleDevice) {
  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 64 * 1024;  // 64 KB
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  // 20,000 floats = 80,000 bytes (> 64 KB)
  std::vector<float> large_data0(20000);
  std::iota(large_data0.begin(), large_data0.end(), 1.0f);
  HostBuffer in0 = AsHostBuffer<float>(large_data0, xla::ifrt::Shape({20000}));

  // 25,000 int32s = 100,000 bytes (> 64 KB)
  std::vector<int32_t> large_data1(25000);
  std::iota(large_data1.begin(), large_data1.end(), 100);
  HostBuffer in1 =
      AsHostBuffer<int32_t>(large_data1, xla::ifrt::Shape({250, 100}));

  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest,
       ZeroCopyLargeTensorIndividualSingleDevice) {
  xla::ifrt::PjRtCompatibleClient* pjrt_client =
      xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleClient>(
          client_.get());
  ASSERT_NE(pjrt_client, nullptr);
  xla::CommonPjRtClient* common_client =
      dynamic_cast<xla::CommonPjRtClient*>(pjrt_client->pjrt_client());
  ASSERT_NE(common_client, nullptr);
  xla::HostMemoryAllocator* host_allocator =
      common_client->GetHostMemoryAllocator();
  ASSERT_NE(host_allocator, nullptr);

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::PjRtCompatibleDevice* pjrt_device =
      xla::ifrt::dyn_cast_or_null<xla::ifrt::PjRtCompatibleDevice>(device);
  ASSERT_NE(pjrt_device, nullptr);
  xla::HostMemoryAllocator::AllocateOptions alloc_options = {
      .numa_node = common_client->raw_client()->GetNumaNode(
          pjrt_device->pjrt_device()->local_device_id()),
      .local_device_id = pjrt_device->pjrt_device()->local_device_id(),
  };

  auto make_pinned_float_buffer = [&](int64_t num_elements, float start) {
    const size_t byte_size = static_cast<size_t>(num_elements) * sizeof(float);
    xla::HostMemoryAllocator::OwnedPtr pinned =
        host_allocator->Allocate(byte_size, alloc_options);
    std::shared_ptr<void> owner(std::move(pinned));
    float* data = static_cast<float*>(owner.get());
    for (int64_t i = 0; i < num_elements; ++i) {
      data[i] = start + static_cast<float>(i);
    }
    return HostBuffer(owner.get(), xla::ifrt::DType(xla::ifrt::DType::kF32),
                      xla::ifrt::Shape({num_elements}),
                      /*byte_strides=*/std::nullopt, owner);
  };

  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 512;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  // Mix two coalesced small tensors (<= 512B) with a DMA-mapped large tensor
  // (2048B > 512B).
  HostBuffer small0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer pinned_large = make_pinned_float_buffer(512, 10.0f);
  HostBuffer small1 = AsHostBuffer<float>({3.0f, 4.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {small0, pinned_large, small1};
  std::vector<xla::ifrt::ShardingRef> shardings(inputs.size(), sharding);
  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }

  // Also test a 16-float DMA-mapped 1D tensor with coalescing disabled so it
  // exercises zero-copy when on_device_bytes (512B tiled on TPU) exceeds the
  // host byte size (64B).
  ArenaH2DTransferExecutor::Options no_coalesce_options;
  no_coalesce_options.individual_transfer_threshold_in_bytes = 1;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> no_coalesce_executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       no_coalesce_options));
  HostBuffer pinned_short = make_pinned_float_buffer(16, 100.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<xla::ifrt::ArrayRef> short_results,
      no_coalesce_executor->ExecuteTransfer({pinned_short}, {sharding}));
  ASSERT_EQ(short_results.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer short_out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *short_results[0], sharding, device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(short_out, HostBufferEq(pinned_short));
}

TEST_F(ArenaH2DTransferExecutorTest, MixedSmallAndLargeTensorsSingleDevice) {
  ArenaH2DTransferExecutor::Options options;
  // Set threshold to 1 KB so 1D small tensors (<= 512B even with TPU tiling)
  // are coalesced while 2D large tensors (>= 4 KB) are transferred
  // individually, verifying the "Small then Large" arena layout and output slot
  // mapping on both GPU and TPU.
  options.individual_transfer_threshold_in_bytes = 1024;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  // Small (8B on host / <= 512B on device)
  HostBuffer small0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  // Large (4 KB = 1024 * 4B > 1 KB)
  std::vector<int32_t> large_vec0(1024);
  std::iota(large_vec0.begin(), large_vec0.end(), 10);
  HostBuffer large0 =
      AsHostBuffer<int32_t>(large_vec0, xla::ifrt::Shape({4, 256}));
  // Small (16B on host / <= 512B on device)
  HostBuffer small1 =
      AsHostBuffer<int32_t>({100, 200, 300, 400}, xla::ifrt::Shape({4}));
  // Large (8 KB = 2048 * 4B > 1 KB)
  std::vector<float> large_vec1(2048);
  std::iota(large_vec1.begin(), large_vec1.end(), 0.5f);
  HostBuffer large1 =
      AsHostBuffer<float>(large_vec1, xla::ifrt::Shape({8, 256}));
  // Small (4B on host / <= 512B on device)
  HostBuffer small2 =
      AsHostBuffer<tsl::bfloat16, float>({7.0f, 8.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {small0, large0, small1, large1, small2};
  std::vector<xla::ifrt::ShardingRef> shardings(inputs.size(), sharding);

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), inputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest,
       SmallThresholdTransfersAllTensorsIndividually) {
  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 1;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  HostBuffer in0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer in1 = AsHostBuffer<int32_t>({10, 20, 30}, xla::ifrt::Shape({3}));

  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest,
       SingleSmallTensorAlongsideLargeTensorSingleDevice) {
  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 64 * 1024;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  // One small tensor (8 bytes <= 64 KB) coalesced in the host arena alongside
  // one large tensor (80 KB > 64 KB) transferred individually.
  HostBuffer small0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  std::vector<float> large_vec(20000);
  std::iota(large_vec.begin(), large_vec.end(), 10.0f);
  HostBuffer large0 = AsHostBuffer<float>(large_vec, xla::ifrt::Shape({20000}));

  std::vector<HostBuffer> inputs = {small0, large0};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, StringTensorsRouteToDefaultPath) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  tsl::tstring str_data[2] = {"hello", "world"};
  HostBuffer str_in(str_data, xla::ifrt::DType(xla::ifrt::DType::Kind::kString),
                    xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {str_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], sharding, device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(out, HostBufferEq(str_in));
}

TEST_F(ArenaH2DTransferExecutorTest, PackedSubByteDtypeRoutesToDefaultPath) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  HostBuffer float_in =
      AsHostBuffer<float>({10.0f, 20.0f}, xla::ifrt::Shape({2}));
  HostBuffer int4_in =
      AsHostBuffer<tsl::int4, int>({1, 2}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {float_in, int4_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferStridedSingleDevice) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  auto owner = std::make_shared<std::vector<int32_t>>(
      std::vector<int32_t>{10, 20, 30, 40});
  absl::InlinedVector<int64_t, 4> byte_strides = {8};
  HostBuffer strided_in(owner->data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({2}), byte_strides, owner);

  std::vector<HostBuffer> inputs = {strided_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], shardings[0], device_list_, *thread_pool_)
          .Await());
  HostBuffer expected = AsHostBuffer<int32_t>({10, 30}, xla::ifrt::Shape({2}));
  EXPECT_THAT(out, HostBufferEq(expected));
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferStridedReplicated) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding replicated_sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), replicated_sharding);

  auto owner = std::make_shared<std::vector<int32_t>>(
      std::vector<int32_t>{10, 20, 30, 40});
  absl::InlinedVector<int64_t, 4> byte_strides = {8};
  HostBuffer strided_in(owner->data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({2}), byte_strides, owner);

  std::vector<HostBuffer> inputs = {strided_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  HostBuffer expected = AsHostBuffer<int32_t>({10, 30}, xla::ifrt::Shape({2}));
  ExpectAllShardsEq(*results[0], expected, device_list_->devices());
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferStridedTiled) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({2});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  auto owner = std::make_shared<std::vector<int32_t>>(
      std::vector<int32_t>{10, 999, 20, 999, 30, 999, 40, 999});
  absl::InlinedVector<int64_t, 4> byte_strides = {8};
  HostBuffer strided_in(owner->data(), xla::ifrt::DType(xla::ifrt::DType::kS32),
                        xla::ifrt::Shape({4}), byte_strides, owner);

  std::vector<HostBuffer> inputs = {strided_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], shardings[0], device_list_, *thread_pool_)
          .Await());
  HostBuffer expected =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({4}));
  EXPECT_THAT(out, HostBufferEq(expected));
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTransposedTiled2D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({1, 2});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  // Logical 2x4 matrix [[1, 2, 3, 4], [5, 6, 7, 8]] stored column-major.
  auto owner = std::make_shared<std::vector<int32_t>>(
      std::vector<int32_t>{1, 5, 2, 6, 3, 7, 4, 8});
  absl::InlinedVector<int64_t, 4> byte_strides = {4, 8};
  HostBuffer transposed_in(owner->data(),
                           xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({2, 4}), byte_strides, owner);

  std::vector<HostBuffer> inputs = {transposed_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  std::vector<HostBuffer> expected_shards = {
      AsHostBuffer<int32_t>({1, 2, 5, 6}, xla::ifrt::Shape({2, 2})),
      AsHostBuffer<int32_t>({3, 4, 7, 8}, xla::ifrt::Shape({2, 2})),
  };
  ExpectShardsEq(*results[0], expected_shards, device_list_->devices());
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTransposed2D) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  auto owner = std::make_shared<std::vector<int32_t>>(
      std::vector<int32_t>{1, 4, 2, 5, 3, 6});
  absl::InlinedVector<int64_t, 4> byte_strides = {4, 8};
  HostBuffer transposed_in(owner->data(),
                           xla::ifrt::DType(xla::ifrt::DType::kS32),
                           xla::ifrt::Shape({2, 3}), byte_strides, owner);

  std::vector<HostBuffer> inputs = {transposed_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], shardings[0], device_list_, *thread_pool_)
          .Await());
  HostBuffer expected =
      AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6}, xla::ifrt::Shape({2, 3}));
  EXPECT_THAT(out, HostBufferEq(expected));
}

TEST_F(ArenaH2DTransferExecutorTest, ZeroElementTensorSupport) {
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* device = device_list_->devices()[0];
  xla::ifrt::ShardingRef sharding =
      xla::ifrt::SingleDeviceSharding::Create(device, xla::ifrt::MemoryKind());

  HostBuffer empty_in = AsHostBuffer<float>({}, xla::ifrt::Shape({0}));
  HostBuffer non_empty_in =
      AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {empty_in, non_empty_in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding, sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);
  EXPECT_EQ(results[0]->shape(), xla::ifrt::Shape({0}));

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out1,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[1], shardings[1], device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(out1, HostBufferEq(non_empty_in));
}

TEST_F(ArenaH2DTransferExecutorTest, HloShardingSingleDeviceSupport) {
  ASSERT_GE(device_list_->devices().size(), 2);
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::Device* dev0 = device_list_->devices()[0];
  xla::ifrt::Device* dev1 = device_list_->devices()[1];

  xla::ifrt::ShardingRef sharding_dev0 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(),
      xla::HloSharding::SingleDevice(dev0->Id().value()));
  xla::ifrt::ShardingRef sharding_dev1 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(),
      xla::HloSharding::SingleDevice(dev1->Id().value()));

  HostBuffer in0 = AsHostBuffer<int32_t>({100, 200}, xla::ifrt::Shape({2}));
  HostBuffer in1 = AsHostBuffer<float>({1.5f, 2.5f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding_dev0,
                                                   sharding_dev1};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  EXPECT_THAT(results[0]->sharding().devices()->devices(), ElementsAre(dev0));
  EXPECT_THAT(results[1]->sharding().devices()->devices(), ElementsAre(dev1));

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, MultiDeviceSingleDeviceSharding) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::ShardingRef sharding0 = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  xla::ifrt::ShardingRef sharding1 = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[1], xla::ifrt::MemoryKind());

  HostBuffer in0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer in1 = AsHostBuffer<int32_t>({10, 20}, xla::ifrt::Shape({2}));
  HostBuffer in2 = AsHostBuffer<float>({3.0f, 4.0f}, xla::ifrt::Shape({2}));
  HostBuffer in3 = AsHostBuffer<int32_t>({30, 40}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {in0, in1, in2, in3};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding0, sharding1,
                                                   sharding0, sharding1};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 4);

  for (int i = 0; i < 4; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferReplicated) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding replicated_sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), replicated_sharding);

  HostBuffer in0 =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f}, xla::ifrt::Shape({3}));
  HostBuffer in1 =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({2, 2}));
  HostBuffer in2 =
      AsHostBuffer<tsl::bfloat16, float>({5.0f, 6.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {in0, in1, in2};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding, ifrt_sharding,
                                                   ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 3);

  for (int i = 0; i < 3; ++i) {
    ExpectAllShardsEq(*results[i], inputs[i], device_list_->devices());
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferMixedSingleAndReplicated) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::ShardingRef sharding_dev0 =
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[0],
                                              xla::ifrt::MemoryKind());
  xla::ifrt::ShardingRef sharding_dev1 =
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[1],
                                              xla::ifrt::MemoryKind());
  xla::HloSharding replicated_sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef sharding_replicated = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), replicated_sharding);

  HostBuffer in0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer in1 =
      AsHostBuffer<int32_t>({100, 200, 300, 400}, xla::ifrt::Shape({4}));
  HostBuffer in2 = AsHostBuffer<float>({3.0f, 4.0f}, xla::ifrt::Shape({2}));
  HostBuffer in3 =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({2, 2}));

  std::vector<HostBuffer> inputs = {in0, in1, in2, in3};
  std::vector<xla::ifrt::ShardingRef> shardings = {
      sharding_dev0, sharding_replicated, sharding_dev1, sharding_replicated};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 4);

  for (int i = 0; i < 4; ++i) {
    ExpectAllShardsEq(*results[i], inputs[i],
                      shardings[i]->devices()->devices());
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiled1D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({2});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  HostBuffer in0 =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f}, xla::ifrt::Shape({4}));
  HostBuffer in1 =
      AsHostBuffer<int32_t>({10, 20, 30, 40, 50, 60}, xla::ifrt::Shape({6}));
  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding,
                                                   ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiled2D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding_axis0 = xla::HloSharding::IotaTile({2, 1});
  xla::ifrt::ShardingRef sharding_axis0 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_axis0);

  xla::HloSharding tiled_sharding_axis1 = xla::HloSharding::IotaTile({1, 2});
  xla::ifrt::ShardingRef sharding_axis1 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_axis1);

  HostBuffer in0 =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
                          xla::ifrt::Shape({4, 2}));
  HostBuffer in1 = AsHostBuffer<int32_t>({10, 20, 30, 40, 50, 60, 70, 80},
                                         xla::ifrt::Shape({2, 4}));

  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding_axis0,
                                                   sharding_axis1};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferLargeTiled2D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 1;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding_axis0 = xla::HloSharding::IotaTile({2, 1});
  xla::ifrt::ShardingRef sharding_axis0 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_axis0);

  xla::HloSharding tiled_sharding_axis1 = xla::HloSharding::IotaTile({1, 2});
  xla::ifrt::ShardingRef sharding_axis1 = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_axis1);

  HostBuffer in0 =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
                          xla::ifrt::Shape({4, 2}));
  HostBuffer in1 = AsHostBuffer<int32_t>({10, 20, 30, 40, 50, 60, 70, 80},
                                         xla::ifrt::Shape({2, 4}));

  std::vector<HostBuffer> inputs = {in0, in1};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding_axis0,
                                                   sharding_axis1};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 2);

  for (int i = 0; i < 2; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiled3D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({1, 2, 1});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  std::vector<float> data(16);
  for (int i = 0; i < 16; ++i) {
    data[i] = static_cast<float>(i * 1.5f);
  }
  HostBuffer in = AsHostBuffer<float>(data, xla::ifrt::Shape({2, 4, 2}));

  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], shardings[0], device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(out, HostBufferEq(inputs[0]));
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiled4D) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({1, 1, 2, 1});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  std::vector<int32_t> data(32);
  for (int i = 0; i < 32; ++i) {
    data[i] = i * 10;
  }
  HostBuffer in = AsHostBuffer<int32_t>(data, xla::ifrt::Shape({2, 2, 4, 2}));

  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], shardings[0], device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(out, HostBufferEq(inputs[0]));
}

TEST_F(ArenaH2DTransferExecutorTest,
       ArenaTransferMixedSingleReplicatedAndTiledSmallAndLarge) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  // <= 16B coalesced, > 16B individual
  options.individual_transfer_threshold_in_bytes = 16;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::ShardingRef sharding_dev0 =
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[0],
                                              xla::ifrt::MemoryKind());
  xla::ifrt::ShardingRef sharding_dev1 =
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[1],
                                              xla::ifrt::MemoryKind());
  xla::HloSharding replicated_sharding = xla::HloSharding::Replicate();
  xla::ifrt::ShardingRef sharding_replicated = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), replicated_sharding);
  xla::HloSharding tiled_sharding_2d = xla::HloSharding::IotaTile({2, 1});
  xla::ifrt::ShardingRef sharding_tiled_2d = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_2d);
  xla::HloSharding tiled_sharding_1d = xla::HloSharding::IotaTile({2});
  xla::ifrt::ShardingRef sharding_tiled_1d = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding_1d);

  // Small on dev0 (8B)
  HostBuffer in0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  // Large replicated across dev0 & dev1 (32B per device)
  HostBuffer in1 = AsHostBuffer<int32_t>(
      {100, 200, 300, 400, 500, 600, 700, 800}, xla::ifrt::Shape({8}));
  // Small per shard (24B total -> 12B per device)
  HostBuffer in2 = AsHostBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                                       xla::ifrt::Shape({2, 3}));
  // Large per shard (48B total -> 24B per device)
  HostBuffer in3 =
      AsHostBuffer<int32_t>({10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120},
                            xla::ifrt::Shape({12}));
  // Small on dev1 (8B)
  HostBuffer in4 = AsHostBuffer<float>({9.0f, 8.0f}, xla::ifrt::Shape({2}));

  std::vector<HostBuffer> inputs = {in0, in1, in2, in3, in4};
  std::vector<xla::ifrt::ShardingRef> shardings = {
      sharding_dev0, sharding_replicated, sharding_tiled_2d, sharding_tiled_1d,
      sharding_dev1};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 5);

  // Verify every replica of the replicated input directly.
  ExpectAllShardsEq(*results[1], inputs[1], device_list_->devices());
  for (int i : {0, 2, 3, 4}) {
    TF_ASSERT_OK_AND_ASSIGN(
        HostBuffer out,
        sharding_internal::MakeHostBufferFromArray(
            *client_, *results[i], shardings[i], device_list_, *thread_pool_)
            .Await());
    EXPECT_THAT(out, HostBufferEq(inputs[i]));
  }
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiledReversedDeviceOrder) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  // Assign tile 0 (origin [0]) to device 1 and tile 1 (origin [2]) to device 0
  // so IndexDomain origins are reversed relative to sharding->devices().
  xla::HloSharding reversed_tile_sharding =
      xla::HloSharding::Tile(xla::Array<int64_t>({2}, {1, 0}));
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), reversed_tile_sharding);

  HostBuffer in =
      AsHostBuffer<int32_t>({10, 20, 30, 40}, xla::ifrt::Shape({4}));
  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  std::vector<HostBuffer> expected_shards = {
      AsHostBuffer<int32_t>({30, 40}, xla::ifrt::Shape({2})),
      AsHostBuffer<int32_t>({10, 20}, xla::ifrt::Shape({2})),
  };
  ExpectShardsEq(*results[0], expected_shards, device_list_->devices());
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferPartiallyReplicatedTiled) {
  if (client_->addressable_device_count() < 4) {
    GTEST_SKIP() << "Requires at least 4 addressable devices.";
  }

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef four_devices,
      xla::ifrt::test_util::GetDevices(client_.get(), {0, 1, 2, 3}));
  // Split columns into 2 tiles and replicate each tile across 2 devices:
  // dev0 & dev1 receive the left half, dev2 & dev3 receive the right half.
  xla::HloSharding sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({1, 2, 2}));
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      four_devices, xla::ifrt::MemoryKind(), sharding);

  HostBuffer in = AsHostBuffer<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                                        xla::ifrt::Shape({2, 4}));
  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  HostBuffer expected_left =
      AsHostBuffer<int32_t>({1, 2, 5, 6}, xla::ifrt::Shape({2, 2}));
  HostBuffer expected_right =
      AsHostBuffer<int32_t>({3, 4, 7, 8}, xla::ifrt::Shape({2, 2}));
  ExpectShardsEq(
      *results[0],
      {expected_left, expected_left, expected_right, expected_right},
      four_devices->devices());
}

TEST_F(ArenaH2DTransferExecutorTest, ArenaTransferTiled2DMultiTile) {
  if (client_->addressable_device_count() < 8) {
    GTEST_SKIP() << "Requires at least 8 addressable devices.";
  }

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  TF_ASSERT_OK_AND_ASSIGN(
      xla::ifrt::DeviceListRef eight_devices,
      xla::ifrt::test_util::GetDevices(client_.get(),
                                       {0, 1, 2, 3, 4, 5, 6, 7}));
  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({2, 4});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      eight_devices, xla::ifrt::MemoryKind(), tiled_sharding);

  std::vector<int32_t> data(32);
  std::iota(data.begin(), data.end(), 0);
  HostBuffer in = AsHostBuffer<int32_t>(data, xla::ifrt::Shape({4, 8}));
  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  std::vector<HostBuffer> expected_shards;
  expected_shards.reserve(8);
  for (int row_tile = 0; row_tile < 2; ++row_tile) {
    for (int col_tile = 0; col_tile < 4; ++col_tile) {
      std::vector<int32_t> tile_data;
      tile_data.reserve(4);
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
          tile_data.push_back((row_tile * 2 + r) * 8 + (col_tile * 2 + c));
        }
      }
      expected_shards.push_back(
          AsHostBuffer<int32_t>(tile_data, xla::ifrt::Shape({2, 2})));
    }
  }
  ExpectShardsEq(*results[0], expected_shards, eight_devices->devices());
}

TEST_F(ArenaH2DTransferExecutorTest, UnevenTiledInputReturnsError) {
  ASSERT_GE(device_list_->devices().size(), 2);

  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::HloSharding tiled_sharding = xla::HloSharding::IotaTile({2});
  xla::ifrt::ShardingRef ifrt_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), tiled_sharding);

  HostBuffer in =
      AsHostBuffer<float>({1.0f, 2.0f, 3.0f}, xla::ifrt::Shape({3}));
  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {ifrt_sharding};

  EXPECT_THAT(executor->ExecuteTransfer(inputs, shardings),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(ArenaH2DTransferExecutorTest,
       UnsupportedShardingFailsFastWithUnimplemented) {
  ASSERT_GE(device_list_->devices().size(), 2);
  ArenaH2DTransferExecutor::Options options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      ArenaH2DTransferExecutor::Create(client_.get(), thread_pool_.get(),
                                       options));

  xla::ifrt::ShardingRef single_device_sharding =
      xla::ifrt::SingleDeviceSharding::Create(device_list_->devices()[0],
                                              xla::ifrt::MemoryKind());
  xla::ifrt::ShardingRef manual_sharding = xla::ifrt::HloSharding::Create(
      device_list_, xla::ifrt::MemoryKind(), xla::HloSharding::Manual());
  xla::ifrt::ShardingRef opaque_sharding = xla::ifrt::OpaqueSharding::Create(
      device_list_, xla::ifrt::MemoryKind());

  HostBuffer in0 = AsHostBuffer<float>({1.0f, 2.0f}, xla::ifrt::Shape({2}));
  HostBuffer in1 = AsHostBuffer<float>({3.0f, 4.0f}, xla::ifrt::Shape({2}));

  EXPECT_THAT(executor->ExecuteTransfer({in0, in1},
                                        {single_device_sharding,
                                         manual_sharding}),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(executor->ExecuteTransfer({in0, in1},
                                        {single_device_sharding,
                                         opaque_sharding}),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(ArenaH2DTransferExecutorTest, FactoryCreate) {
  ArenaH2DTransferExecutor::Options options;
  options.individual_transfer_threshold_in_bytes = 32 * 1024;
  ArenaH2DTransferExecutorFactory factory(options);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<H2DTransferExecutor> executor,
      factory.Create(client_.get(), device_list_, thread_pool_.get()));
  ASSERT_NE(executor, nullptr);

  xla::ifrt::ShardingRef sharding = xla::ifrt::SingleDeviceSharding::Create(
      device_list_->devices()[0], xla::ifrt::MemoryKind());
  HostBuffer in = AsHostBuffer<float>({42.0f}, xla::ifrt::Shape({1}));

  std::vector<HostBuffer> inputs = {in};
  std::vector<xla::ifrt::ShardingRef> shardings = {sharding};

  TF_ASSERT_OK_AND_ASSIGN(std::vector<xla::ifrt::ArrayRef> results,
                          executor->ExecuteTransfer(inputs, shardings));
  ASSERT_EQ(results.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(
      HostBuffer out,
      sharding_internal::MakeHostBufferFromArray(
          *client_, *results[0], sharding, device_list_, *thread_pool_)
          .Await());
  EXPECT_THAT(out, HostBufferEq(in));
}

}  // namespace
}  // namespace xla_serving
