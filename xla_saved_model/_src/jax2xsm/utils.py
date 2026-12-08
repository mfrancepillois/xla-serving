# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Common utils shared between jax_to_polymorphic_function.py and main_lib.py."""

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import itertools
from typing import Any

from absl import logging
import jax
from jax import export as jax_export  # pylint: disable=unused-import
from jax.experimental import layout as jax_layout
from jax.extend import sharding as jex_sharding
import jax.numpy as jnp
import jaxtyping
import numpy as np

from xla_saved_model.protos import manifest_pb2  # pylint: disable=unused-import
from xla_saved_model.protos import type_pb2
from xla_saved_model._src.core import shlo_type
from xla_saved_model._src.export import constants
from xla_saved_model._src.jax2xsm import typing  # pylint: disable=unused-import
from xla_saved_model.protos.xla import xla_data_pb2  # pylint: disable=g-direct-tensorflow-import


def sharding_to_placement(
    sharding: jax.sharding.Sharding | None,
) -> type_pb2.Placement:
  """Converts a JAX sharding to an XSE Placement."""
  if sharding is not None and sharding.memory_kind == "pinned_host":
    return type_pb2.HOST
  return type_pb2.PLACEMENT_UNSPECIFIED


def get_physical_dtype(dtype) -> shlo_type.ShloDType | None:  # pylint: disable=missing-function-docstring
  try:
    if dtype == jax.numpy.int4:
      return shlo_type.ShloDType.i4
    if dtype == jax.numpy.uint4:
      return shlo_type.ShloDType.ui4
    if dtype == jax.numpy.bfloat16:
      return shlo_type.ShloDType.bf16
    if dtype == jax.float0:
      return shlo_type.ShloDType.bool
    return shlo_type.np_dtype_to_shlo_dtype(_jax_physical_dtype(dtype))
  except TypeError:
    return None


def assert_not_in_jax_transformation():
  """Raises an error if executed within a JAX transformation."""
  with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())):
    arr = jax.lax.iota("int32", 0)
  if isinstance(arr, jax.core.Tracer):
    raise ValueError("convert must be used outside all JAX transformations.")


JaxDType = np.dtype[Any]
JaxArrayPyTree = jaxtyping.PyTree[Any]


def aval_dtype(a) -> JaxDType:
  assert isinstance(a, jax.core.ShapedArray)
  return a.dtype


def _jax_physical_aval(aval: jax.core.ShapedArray) -> jax.core.ShapedArray:
  """Converts JAX avals from logical to physical, if relevant.

  JAX might have avals whose logical vs physical shape/dtype may
  differ, and only the physical view is expected to possibly
  relate to EM. EM impl rules should operate on the physical form.

  A JAX logical aval might even correspond, in principle, to several
  physical avals, but we don't support those here. Instead we assert
  there is only one and return it.

  Args:
    aval: The JAX abstract value to be converted.

  Returns:
    The physical representation of the input aval. If the logical and physical
    representations are the same, the original `aval` is returned.
  """
  # TODO: jax.core doesn't publish physical_aval. Figure out how to
  # access it (or alike). physical_aval = jax.core.physical_aval(aval)
  physical_aval = aval
  assert (
      len(physical_aval.shape) >= len(aval.shape)
      and physical_aval.shape[: len(aval.shape)] == aval.shape
  ), (physical_aval, aval)
  return physical_aval


def _jax_physical_dtype(dtype) -> JaxDType:
  # assuming () is a fine stand-in shape
  return _jax_physical_aval(jax.core.ShapedArray((), dtype)).dtype


def hlo_sharding_to_op_sharding(
    hlo_sharding: Any | None,
) -> xla_data_pb2.OpSharding | None:
  """Converts `HloSharding` to proto `OpSharding`.

  Args:
    hlo_sharding: an `HloSharding`.

  Returns:
    An xla `OpSharding` proto.
  """
  if hlo_sharding is None:
    return None
  output = xla_data_pb2.OpSharding()
  # Note: `to_proto(self) -> xla_extension.OpSharding` so we need to serialize
  # and then parse.
  # TODO: See if the generated proto Python module can share
  # message types with C++ directly, and avoid this round trip.
  output.ParseFromString(
      jex_sharding.get_serialized_proto_from_hlo_sharding(hlo_sharding)
  )
  return output


def unzip2[T1, T2](
    xys: Iterable[tuple[T1, T2]],
) -> tuple[tuple[T1, ...], tuple[T2, ...]]:
  """Unzip a sequence of tuples into two separate tuples."""
  xs: list[T1] = []
  ys: list[T2] = []
  for x, y in xys:
    xs.append(x)
    ys.append(y)
  return tuple(xs), tuple(ys)


# This function is adapted from the non-public
# `jax._src.layout.Layout._to_xla_layout`. Since there are no plans to make the
# original API public, the logic is replicated here.
def _to_xla_layout_proto(
    layout: jax_layout.Layout,
    dtype: jnp.dtype,
) -> xla_data_pb2.LayoutProto:
  """Converts a `jax.layout.Layout` to an `xla_data_pb2.LayoutProto`."""
  if layout.tiling is None:
    layout_proto = xla_data_pb2.LayoutProto()
    layout_proto.minor_to_major.extend(layout.major_to_minor[::-1])
  else:
    if layout.sub_byte_element_size_in_bits != 0:
      sub_byte_size = layout.sub_byte_element_size_in_bits
    elif jnp.issubdtype(dtype, np.integer):
      sub_byte_size = jnp.iinfo(dtype).bits if jnp.iinfo(dtype).bits < 8 else 0
    else:
      sub_byte_size = 0
    layout_proto = xla_data_pb2.LayoutProto()
    layout_proto.minor_to_major.extend(layout.major_to_minor[::-1])
    layout_proto.tiles.extend(
        xla_data_pb2.TileProto(dimensions=tile) for tile in layout.tiling
    )
    layout_proto.element_size_in_bits = sub_byte_size
  return layout_proto


def _name_leaf(
    path: jax.tree_util.KeyPath, leaf: shlo_type.ShloTensorSpec
) -> shlo_type.ShloTensorSpec:
  """Assigns a name to a leaf node in-place based on its PyTree path.

  The name is a dot-separated string representation of the path keys, extracted
  from dictionary keys, sequence indices, or attribute names. This function is
  designed to be used as the transform function in
  `jax.tree_util.tree_map_with_path`.

  The `leaf` argument's `name` attribute is modified in-place.

  Args:
    path: A tuple of path elements (e.g., DictKey, SequenceKey, GetAttrKey)
      provided by `tree_map_with_path`, representing the path to the leaf in a
      PyTree.
    leaf: The leaf node to be named. It must have a `name` attribute that can be
      set.

  Returns:
    The leaf node with its `name` attribute set to the dot-separated path
    string.

  Raises:
    TypeError: If an unknown key type is encountered in the path.
  """
  path_str_parts = []
  for key in path:
    if isinstance(key, jax.tree_util.DictKey):
      path_str_parts.append(str(key.key))
    elif isinstance(key, jax.tree_util.SequenceKey):
      path_str_parts.append(str(key.idx))
    elif isinstance(key, jax.tree_util.GetAttrKey):
      path_str_parts.append(str(key.name))
    elif isinstance(key, jax.tree_util.FlattenedIndexKey):
      path_str_parts.append(str(key.key))
    else:
      raise TypeError(f"Unknown key type: {type(key)}")
  leaf.name = ".".join(path_str_parts)
  return leaf


def _to_shlo_shape(
    jax_shape: Sequence[Any],
) -> shlo_type.ShloShape:
  """Gets a `ShloShape` from a JAX shape."""
  shlo_dim_sizes: list[shlo_type.ShloDimSize] = []
  for dim in jax_shape:
    if dim is None:
      shlo_dim = None
    else:
      try:
        shlo_dim = int(dim)
      except Exception:  # pylint: disable=broad-exception-caught
        shlo_dim = None
    shlo_dim_sizes.append(shlo_dim)
  return shlo_dim_sizes


# The StableHLO type to represent float0 (the value will always be zero).
#
# We picked bool because this is what JAX uses when it lowers float0
# to StableHLO.
_shlo_dtype_for_float0 = shlo_type.ShloDType.bool


def _to_shlo_dtype(  # pylint: disable=missing-function-docstring
    jax_dtype: np.dtype[Any],
) -> shlo_type.ShloDType:
  if jax_dtype == jax.numpy.int4:
    return shlo_type.ShloDType.i4
  if jax_dtype == jax.numpy.uint4:
    return shlo_type.ShloDType.ui4
  if jax_dtype == jax.float0:
    return _shlo_dtype_for_float0
  if jax_dtype == jax.numpy.bfloat16:
    return shlo_type.ShloDType.bf16
  if not isinstance(jax_dtype, np.dtype):
    raise TypeError(
        f"jax_dtype must be an instance of np.dtype, but got {jax_dtype} of"
        f" type {type(jax_dtype)}"
    )
  return shlo_type.np_dtype_to_shlo_dtype(jax_dtype)


def _to_shlo_tensor_spec(
    aval: jax.core.AbstractValue,
    sharding: Any,
    layout: jax_layout.Layout | None = None,
    placement: type_pb2.Placement = type_pb2.PLACEMENT_UNSPECIFIED,
) -> shlo_type.ShloTensorSpec:
  """Gets a `ShloTensorSpec` from a `ShapedArray`.

  Args:
    aval: a JAX `ShapedArray`.
    sharding: the sharding of the `ShapedArray`.
    layout: the layout of the tensor.
    placement: the placement of the tensor.

  Returns:
    A `ShloTensorSpec`.
  """
  assert isinstance(aval, jax.core.ShapedArray)
  shlo_shape = _to_shlo_shape(aval.shape)  # pytype: disable=attribute-error  # pylint: disable=g-blanket-type-suppression
  shlo_dtype = _to_shlo_dtype(aval.dtype)  # pytype: disable=attribute-error  # pylint: disable=g-blanket-type-suppression
  xla_layout_proto = (
      _to_xla_layout_proto(layout, aval.dtype) if layout is not None else None  # pytype: disable=attribute-error  # pylint: disable=g-blanket-type-suppression
  )
  spec = shlo_type.ShloTensorSpec(
      shape=shlo_shape,
      dtype=shlo_dtype,
      sharding=sharding,
      layout=xla_layout_proto,
      placement=(
          placement if placement != type_pb2.PLACEMENT_UNSPECIFIED else None
      ),
  )
  return spec


def _to_flat_shlo_specs(
    avals: Sequence[jax.core.AbstractValue],
    shardings: Sequence[Any],
    layouts: Sequence[jax_layout.Layout] | None = None,
    placements: Sequence[type_pb2.Placement] | None = None,
) -> tuple[shlo_type.ShloTensorSpec, ...]:
  """Converts a sequence of avals to a tuple of ShloTensorSpecs."""
  effective_placements = (
      placements
      if placements
      else (type_pb2.PLACEMENT_UNSPECIFIED,) * len(avals)
  )
  specs = tuple(
      map(
          _to_shlo_tensor_spec,
          avals,
          shardings,
          layouts if layouts is not None else [None] * len(avals),
          effective_placements,
      )
  )
  return specs


def to_shlo_spec_tree(
    avals: Sequence[jax.core.AbstractValue],
    shardings: Sequence[Any],
    layouts: Sequence[jax_layout.Layout] | None = None,
    tree_def: jax.tree_util.PyTreeDef | None = None,
    placements: Sequence[type_pb2.Placement] | None = None,
    name_leaves: bool = False,
) -> jaxtyping.PyTree[shlo_type.ShloTensorSpec]:
  """Converts a sequence of avals to a tree of ShloTensorSpecs."""
  flat = _to_flat_shlo_specs(avals, shardings, layouts, placements)
  if tree_def is None:
    flat: jaxtyping.PyTree[shlo_type.ShloTensorSpec]  # a tuple is also a tree
    jax_tree = flat
  else:
    jax_tree = jax.tree_util.tree_unflatten(tree_def, flat)

  if name_leaves:
    jax_tree = jax.tree_util.tree_map_with_path(_name_leaf, jax_tree)
  return jax_tree


def to_jax_spec(tree: jaxtyping.PyTree) -> jaxtyping.PyTree:
  """Converts a PyTree with tensor-like leaves to one with ShapeDtypeStruct leaves.

  Args:
    tree: A PyTree where leaves have `shape` and `dtype` attributes.

  Returns:
    A PyTree with the same structure as the input, but with leaves replaced by
    jax.ShapeDtypeStruct instances.

  Raises:
    ValueError: If any leaf node in the tree lacks `shape` or `dtype`
    attributes.
  """

  def _convert_leaf(x: Any) -> jax.ShapeDtypeStruct:
    try:
      if isinstance(x, shlo_type.ShloTensorSpec):
        dtype = shlo_type.shlo_dtype_to_np_dtype(x.dtype)
      else:
        dtype = x.dtype
      sharding = getattr(x, "sharding", None)
      shape_dims = []
      for s in x.shape:
        if s is None:
          shape_dims.append(str(s))
        else:
          shape_dims.append(s)
      shape = tuple(shape_dims)
      return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
    except Exception as err:
      raise ValueError(
          f"Failed to convert {x!r} to jax.ShapeDtypeStruct"
      ) from err

  return jax.tree.map(_convert_leaf, tree)


def mark_upper_bound_inputs(
    input_signature: jaxtyping.PyTree[shlo_type.ShloTensorSpec],
    upper_bound_inputs: jaxtyping.PyTree[bool] | None,
) -> jaxtyping.PyTree[shlo_type.ShloTensorSpec]:
  """Marks dimension 0 of the selected inputs of a function as an upper bound.

  `convert()` builds the input signature of the exported function from JAX
  avals, which cannot tell an upper bound from an exact size. This sets
  `ShloTensorSpec.upper_bound_dims` on the selected inputs, so that the mark
  reaches the manifest.

  Args:
    input_signature: The specs of the inputs of an exported function.
    upper_bound_inputs: The inputs to mark: a pytree of bools with the structure
      of `input_signature` or a prefix of it, where a bool applies to all the
      inputs under it. `None` marks no input.

  Returns:
    `input_signature` with `upper_bound_dims=(0,)` on the selected inputs.

  Raises:
    ValueError: If `upper_bound_inputs` is not a pytree of bools with the
      structure of `input_signature` or a prefix of it, or if dimension 0 of a
      selected input has no concrete size.
  """
  if upper_bound_inputs is None:
    return input_signature
  try:
    is_upper_bound = jax.tree.broadcast(upper_bound_inputs, input_signature)
  except ValueError as e:
    raise ValueError(
        "`upper_bound_inputs` must have the structure of the inputs or be a"
        f" prefix of it: {e}"
    ) from e

  def _mark(
      spec: shlo_type.ShloTensorSpec, selected: Any
  ) -> shlo_type.ShloTensorSpec:
    if not isinstance(selected, bool):
      raise ValueError(
          f"The leaves of `upper_bound_inputs` must be bools, got {selected!r}."
      )
    if not selected:
      return spec
    if not spec.shape or spec.shape[0] is None:
      raise ValueError(
          "`upper_bound_inputs` selects an input without a concrete size for"
          f" dimension 0: {spec}. The size of dimension 0 is the upper bound,"
          " so it must be known at export."
      )
    return dataclasses.replace(spec, upper_bound_dims=(0,))

  return jax.tree.map(
      _mark,
      input_signature,
      is_upper_bound,
      is_leaf=lambda x: isinstance(x, shlo_type.ShloTensorSpec),
  )


def _concretize_polymorphic_shapes(
    symbolic_specs: (
        Mapping[Any, jaxtyping.PyTree[jax.ShapeDtypeStruct]]
        | Sequence[jaxtyping.PyTree[jax.ShapeDtypeStruct]]
    ),
    symbol_to_values: Mapping[str, Sequence[int]],
) -> Sequence[jaxtyping.PyTree[jax.ShapeDtypeStruct]]:
  """Concretizes a symbolic polymorphic shape to a list of concrete shapes."""
  symbol_names = list(symbol_to_values.keys())
  symbol_value_combos = list(
      itertools.product(*(symbol_to_values[name] for name in symbol_names))
  )

  def _concretize_shapes(symbol_to_value: Mapping[str, int]):
    return jax.tree_util.tree_map(
        lambda spec: _concretize_spec(spec, symbol_to_value),
        symbolic_specs,
    )

  logging.info(
      "%s Concretizing polymorphic shapes for symbols %s with values %s.",
      constants.LOG_PREFIX,
      symbol_names,
      symbol_value_combos,
  )
  return [
      _concretize_shapes(dict(zip(symbol_names, symbol_value_combo)))
      for symbol_value_combo in symbol_value_combos
  ]


def _concretize_spec(
    symbolic_spec: jax.ShapeDtypeStruct,
    symbol_to_value: Mapping[str, int],
) -> jax.ShapeDtypeStruct:
  """Concretizes a symbolic spec with polymorphic shapes to a concrete one."""
  concrete_shape = []
  for d in symbolic_spec.shape:
    if isinstance(d, int):
      concrete_shape.append(d)
    else:
      d_str = str(d)
      if d_str not in symbol_to_value:
        raise ValueError(
            f"Symbol {d_str!r} not found in symbol_to_value map:"
            f" {symbol_to_value}"
        )
      concrete_shape.append(symbol_to_value[d_str])
  return jax.ShapeDtypeStruct(tuple(concrete_shape), symbolic_spec.dtype)
