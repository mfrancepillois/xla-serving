load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "cpu_embedding",
    srcs = ["cpu_embedding.py"],
    visibility = ["//visibility:public"],
    deps = [
        "@xla_serving//data/kernels/cpu_embedding:cpu_embedding_lookup_transform_pybind",
        "@xla_serving//data/kernels/cpu_embedding:cpu_embedding_module",
        "@xla_serving//data/kernels/cpu_embedding:dense_cpu_embedding_lookup_transform_pybind",
        "@xla_serving//data/processor/python:composite_processor_pybind",
        "@xla_serving//data/processor/python:shape_dtype_struct",
        "@xla_serving//data/processor/python:transform",
        "@xla_serving_pypi//jax",
        "@xla_serving_pypi//numpy",
    ],
)

py_test(
    name = "cpu_embedding_test",
    srcs = ["cpu_embedding_test.py"],
    deps = [
        ":cpu_embedding",
        "@absl_py//absl/testing:absltest",
        "@com_google_protobuf//:protobuf",
        "@xla_serving//data/kernels/cpu_embedding:cpu_embedding_lookup_transform_pybind",
        "@xla_serving//data/kernels/cpu_embedding:cpu_embedding_py_pb2",
        "@xla_serving//data/kernels/cpu_embedding:cpu_embedding_serializer_pybind",
        "@xla_serving//data/kernels/cpu_embedding:unpack_host_buffer_vector_module",
        "@xla_serving//data/processor/python:composite_processor_pybind",
        "@xla_serving//data/processor/python:shape_dtype_struct",
        "@xla_serving_pypi//jax",
        "@xla_serving_pypi//numpy",
    ],
)

py_library(
    name = "packing",
    srcs = ["packing.py"],
    visibility = ["//visibility:public"],
    deps = [
        "@xla_serving//data/kernels/cpu_embedding:pack_host_buffer_vector_module",
        "@xla_serving//data/kernels/cpu_embedding:unpack_host_buffer_vector_module",
    ],
)

py_library(
    name = "bucket_pad",
    srcs = ["bucket_pad.py"],
    visibility = ["//visibility:public"],
    deps = [
        "@xla_serving//data/kernels/bucket_pad:bucket_pad_transform_pybind",
        "@xla_serving//data/processor/cc/utils:default_value_py_pb2",
        "@xla_serving//data/processor/python:transform",
    ],
)

py_test(
    name = "bucket_pad_test",
    srcs = ["bucket_pad_test.py"],
    deps = [
        ":bucket_pad",
        "@absl_py//absl/testing:absltest",
        "@xla_serving//data/processor/python:composite_processor_pybind",
        "@xla_serving_pypi//numpy",
    ],
)

py_library(
    name = "reduction_ops",
    srcs = ["reduction_ops.py"],
    deps = [
        "@xla_serving//data/kernels:numerical_transforms_module",
        "@xla_serving_pypi//numpy",
    ],
)

py_library(
    name = "scan_ops",
    srcs = ["scan_ops.py"],
    deps = [
        "@xla_serving//data/kernels:numerical_transforms_module",
        "@xla_serving//data/processor/python:composite_processor_pybind",
        "@xla_serving_pypi//numpy",
    ],
)

py_library(
    name = "math",
    srcs = ["math.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":reduction_ops",
        ":scan_ops",
        "@xla_serving//data/kernels:numerical_transforms_module",
    ],
)

py_test(
    name = "math_test",
    srcs = ["math_test.py"],
    deps = [
        ":bitwise",
        ":math",
        "@absl_py//absl/testing:parameterized",
        "@xla_serving//data/kernels/math:reduction_transform_config_py_pb2",
        "@xla_serving//data/processor/proto:transform_config_py_pb2",
        "@xla_serving//data/processor/python:composite_processor_pybind",
        "@xla_serving//data/processor/python:transform",
        "@xla_serving_pypi//jax",
        "@xla_serving_pypi//ml_dtypes",
        "@xla_serving_pypi//numpy",
    ],
)

py_library(
    name = "bitwise",
    srcs = ["bitwise.py"],
    deps = [
        "@xla_serving//data/kernels:numerical_transforms_module",
    ],
)
