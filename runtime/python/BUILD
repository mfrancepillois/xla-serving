load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:packaging.bzl", "py_wheel")
load("//:version.bzl", "VERSION")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package_group(
    name = "friends",
    packages = [],
)

package_group(
    name = "internal",
    packages = [],
)

package(default_visibility = [
    ":internal",
])

pybind_extension(
    name = "model_runner",
    srcs = ["model_runner.cc"],
    deps = [
        ":ifrt_client_factory",
        ":numpy_utils",
        "//examples/composite_processor:composite_processor_example_support",
        "//runtime/xla_serving_data:interpreter_composite_processor_support",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@nanobind_bazel//:nanobind",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/python:nb_numpy",
        "@xla//xla/python/ifrt",
        "@xla//xla/python/pjrt_ifrt",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/python/lib/core:numpy",
        "@xla_serving//runtime/core:device_buffer",
        "@xla_serving//runtime/core:host_buffer",
        "@xla_serving//runtime/core:value",
        "@xla_serving//runtime/interpreter",
        "@xla_serving//runtime/interpreter:run_options",
        "@xla_serving//runtime/kernel:kernel_io_data_type",
        "@xla_serving//runtime/tensorflow:interpreter_tensorflow_support",  # buildcleaner: keep
        "@xla_serving//runtime/tensorflow:tf_compatible_interpreter_create_options",
    ],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
    ],
)

config_setting(
    name = "linux_aarch64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:aarch64",
    ],
)

genrule(
    name = "stage_xla_saved_model_runner_pkg",
    srcs = [
        "__init__.py",
        ":model_runner.so",
    ],
    outs = [
        "xla_saved_model_runner/__init__.py",
        "xla_saved_model_runner/model_runner.so",
    ],
    cmd = """
  mkdir -p $(@D)/xla_saved_model_runner
  cp $(location __init__.py) $(@D)/xla_saved_model_runner/__init__.py
  cp $(location model_runner.so) $(@D)/xla_saved_model_runner/model_runner.so
  """,
)

py_library(
    name = "xla_saved_model_runner_pkg",
    srcs = [
        "xla_saved_model_runner/__init__.py",
    ],
    data = ["xla_saved_model_runner/model_runner.so"],
)

py_wheel(
    name = "xla_saved_model_runner",
    abi = select({
        "@rules_python//python/config_settings:is_python_3.12": "cp312",
        "@rules_python//python/config_settings:is_python_3.13": "cp313",
        "@rules_python//python/config_settings:is_python_3.14": "cp314",
    }),
    distribution = "xla_saved_model_runner",
    platform = select({
        ":linux_x86_64": "manylinux_2_28_x86_64",
        ":linux_aarch64": "manylinux_2_28_aarch64",
    }),
    python_tag = select({
        "@rules_python//python/config_settings:is_python_3.12": "cp312",
        "@rules_python//python/config_settings:is_python_3.13": "cp313",
        "@rules_python//python/config_settings:is_python_3.14": "cp314",
    }),
    strip_path_prefixes = ["runtime/python"],
    version = VERSION,
    deps = [
        ":stage_xla_saved_model_runner_pkg",
        ":xla_saved_model_runner_pkg",
    ],
)

cc_library(
    name = "numpy_utils",
    srcs = ["numpy_utils.cc"],
    hdrs = ["numpy_utils.h"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Required for -fexceptions.
    deps = [
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@nanobind_bazel//:nanobind",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
        "@org_tensorflow//third_party/py/numpy:headers",
        "@tsl//tsl/platform:tstring",
        "@xla//third_party/python_runtime:headers",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/python:nb_numpy",
        "@xla//xla/python:types",
        "@xla//xla/python/ifrt",
        "@xla//xla/tsl/platform:errors",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/python/lib/core:numpy",
        "@xla_serving//runtime/core:allocator",
        "@xla_serving//runtime/core:default_allocator",
        "@xla_serving//runtime/core:host_buffer",
        "@xla_serving//runtime/tensorflow/utils:ifrt_tensor_utils",
    ],
)

cc_library(
    name = "ifrt_client_factory",
    srcs = ["ifrt_client_factory.cc"],
    hdrs = ["ifrt_client_factory.h"],
    visibility = [":internal"],
    deps = [
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/python/ifrt",
        "@xla//xla/python/pjrt_ifrt",
        "@xla//xla/tsl/platform:statusor",
    ],
)
