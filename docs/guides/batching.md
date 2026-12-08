# Batching

Accelerators are efficient when they process many examples per program
launch, and gRPC clients send one example at a time. The server bridges the
two with a batch scheduler: requests arriving within a short window are
concatenated along the batch dimension, run as one call, and the results are
split back out. Clients never know.

Batching is configured in the bundle, not on the server. You declare it in
`ServingConfig.batch_options` at export, and you can change the numbers
afterwards with `xsm-cli update` without re-exporting. A server loads whatever
the bundle says.

## Turning it on

```python
import xla_saved_model
from xla_saved_model.protos import orchestration_pb2

batch_options = orchestration_pb2.BatchOptions(
    batch_component=orchestration_pb2.BatchOptions.MODEL_FUNCTION,
    allowed_batch_sizes=[8, 32],
    batch_timeout_micros=2000,
    num_batch_threads=2,
    max_enqueued_batches=16,
)

xla_saved_model.save(
    jax_model,
    export_path='/tmp/classifier',
    serving_configs=[
        xla_saved_model.ServingConfig(
            input_signature=input_signature,
            batch_options=batch_options,
        )
    ],
)
```

With this, a request carrying 5 rows is padded to 8 and run; a burst of
twenty single-row requests arriving within 2 ms becomes one batch of 32 with
12 rows of padding. A request carrying more rows than `max_batch_size` is
rejected with `INVALID_ARGUMENT: Task size 40 is larger than maximum input
batch size 32`, so size your client batches accordingly.

`xsm-cli show <dir> --details orchestration` prints the options a bundle
carries.

## The fields that matter

`batch_component`
: Which stages of the pipeline run inside the batch. `MODEL_FUNCTION` batches
  only the accelerator call and runs pre- and post-processing per request.
  `WHOLE_PIPELINE` batches everything. `PRE_PROCESSOR_AND_MODEL_FUNCTION` and
  `MODEL_FUNCTION_AND_POST_PROCESSOR` are the two halves. Setting this is
  what enables batching; `NO_BATCHING` or leaving it unset disables it.

`allowed_batch_sizes` and `max_batch_size`
: The shapes the model will actually be run with. Batches are padded up to
  the next allowed size, so each entry is one compiled executable on the
  device. A short list like `[8, 32, 128]` is typical. If you give
  `allowed_batch_sizes`, `max_batch_size` defaults to the last entry; if you
  omit it, every size up to `max_batch_size` is allowed and you will compile
  a new executable the first time each size appears.

`batch_timeout_micros`
: How long the scheduler waits for more requests before running an
  incomplete batch. This is a direct trade of tail latency for throughput.
  Values from a few hundred microseconds to a few milliseconds are common;
  zero means "run whatever is queued as soon as a thread is free".

`num_batch_threads`
: How many batches can be in flight at once. Match it to the number of
  device cores you want busy. Zero is treated as one.

`max_enqueued_batches`
: Back-pressure. Once this many batches are waiting, new requests fail fast
  instead of queueing. Set it low enough that a stalled device turns into
  errors your load balancer can see, rather than a growing queue.

`batch_padding_policy`
: What to do with 18 requests when the allowed sizes are 16 and 32. `PAD_UP`
  (the default) runs a batch of 32. `BATCH_DOWN` runs 16 now and leaves 2
  waiting. `MINIMIZE_TPU_COST_PER_REQUEST` picks whichever gives the lower
  device cost per real request, using per-size costs it measures at runtime.

`disable_large_batch_splitting`
: By default (`False`), a request larger than the remaining space in an open
  batch (or larger than the largest entry in `allowed_batch_sizes`, up to
  `max_batch_size`) is split into subtasks across batches and its outputs are
  reassembled. When `True`, each request stays intact in a single batch, and
  `max_batch_size` must equal the largest entry in `allowed_batch_sizes` if
  that list is set.

`pad_variable_length_inputs`
: Dynamically pads non-batch dimensions (dimensions 1 and up) of dense inputs
  to the maximum size across requests in each batch. Requires
  `disable_large_batch_splitting=True`. See
  [Variable-length inputs](#variable-length-inputs).

The remaining fields (`low_priority_batch_options`,
`priority_batching_policy`, `mixed_priority_batching_policy`,
`scheduler_config`) implement two-tier priority queues for mixing latency
sensitive and sheddable traffic on one model. They are documented in
`protos/orchestration.proto` and are not needed to get started.

## Which stages to batch

Host-side stages are not free to batch. A TF tokenizer batched across 32
requests has to pad every string to the longest one; a per-request
tokenizer does not. On the other hand, a C++ bucketizer that is cheap per
row benefits from running once per batch. The rule of thumb:

- Start with `MODEL_FUNCTION`. The accelerator call is what you are
  amortizing.
- Move to `PRE_PROCESSOR_AND_MODEL_FUNCTION` when the preprocessor is cheap
  per row and its output is what you would otherwise be padding anyway
  (embedding lookups, feature crosses).
- Use `WHOLE_PIPELINE` for pipelines that are shape-stable end to end, like
  the LLM exporter's tokenizer–model–detokenizer chain with a fixed prompt
  length.

Batched stages have to be adjacent in the pipeline. The exporter checks
this and refuses an orchestration where a non-batched call sits between two
batched ones.

## Batching and symbolic shapes

A function exported with a symbolic batch dimension compiles lazily, once
per distinct batch size the scheduler produces. With `allowed_batch_sizes`
set, that is a handful of compilations and then steady state.

If you also set `input_polymorphic_shape_symbol_values={'b': [8, 32]}` on
the `ApplyFnBundle`, the exporter emits one concrete StableHLO module per
value instead of one polymorphic module. Keep the two lists identical. You
want this when you plan to [compile ahead of time](aot.md), since the AOT
compiler needs concrete shapes, and it costs nothing otherwise. Without
batching, a concrete-shape export rejects any request whose batch size is
not in the list.

## Variable-length inputs

By default, requests sharing a batch must have identical non-batch dimensions.
If dense inputs vary in shape across requests—such as sequence length or image
dimensions—enable `pad_variable_length_inputs` along with
`disable_large_batch_splitting`:

```python
batch_options = orchestration_pb2.BatchOptions(
    batch_component=orchestration_pb2.BatchOptions.MODEL_FUNCTION,
    allowed_batch_sizes=[8, 32],
    batch_timeout_micros=2000,
    num_batch_threads=2,
    max_enqueued_batches=16,
    disable_large_batch_splitting=True,
    pad_variable_length_inputs=True,
)
```

Before concatenating a batch along dimension 0, the batcher grows every
non-batch dimension (dimensions 1 and up) of each dense input to the maximum
value observed across the requests in that batch. For example, three requests
with shapes `[1, 2, 3]`, `[2, 3, 1]`, and `[1, 1, 4]` are padded to `[1, 3, 4]`,
`[2, 3, 4]`, and `[1, 3, 4]`, and then concatenated to `[4, 3, 4]` (before any
batch-dimension padding up to the next allowed batch size).

Things to keep in mind:

- **Padding values and fast path**: Numeric tensors are zero-padded; string
  tensors are padded with empty strings. Inputs that already match the batch's
  common shape are shallow-copied without reallocation. All requests for a
  given input must still have the same rank and dtype.
- **Requires `disable_large_batch_splitting=True`**: `ServingConfig` validation
  rejects `pad_variable_length_inputs=True` when large batch splitting is
  enabled. With splitting disabled, `max_batch_size` must equal the largest
  entry in `allowed_batch_sizes` (or be omitted so it is inferred).
- **Outputs are not unpadded**: The batcher only splits outputs along the batch
  dimension (dimension 0). The model (for example, via a length or attention
  mask input) or the caller is responsible for ignoring padded positions.
- **Symbolic shapes and compilation**: Declare variable non-batch dimensions
  symbolically in `input_polymorphic_shapes` (for example, `'b, s'`). Because
  each distinct `(batch_size, max_dim_1, ...)` shape compiles a separate
  executable lazily, bucket or cap variable dimensions if you need to bound
  compilation count.

## Ragged inputs

When a pipeline takes `tf.RaggedTensor` inputs (typically feeding a
`TensorflowModel` preprocessor; see [Pre- and post-processing](processing.md)),
the batcher can batch them directly without densifying or padding the ragged
dimension.

Declare `tf.RaggedTensorSpec` with `ragged_rank=1` in
`ServingConfig.input_signature`, and set `batch_component` so that the TF
preprocessor runs inside the batch (`WHOLE_PIPELINE` or
`PRE_PROCESSOR_AND_MODEL_FUNCTION`):

```python
import tensorflow as tf
import xla_saved_model
from xla_saved_model import serving_config
from xla_saved_model.protos import orchestration_pb2

batch_options = orchestration_pb2.BatchOptions(
    batch_component=orchestration_pb2.BatchOptions.WHOLE_PIPELINE,
    allowed_batch_sizes=[2, 4, 8],
    batch_timeout_micros=1000,
    num_batch_threads=2,
    max_enqueued_batches=10,
)

cfg = xla_saved_model.ServingConfig(
    input_signature={
        'ragged_input': tf.RaggedTensorSpec(
            shape=(None, None), dtype=tf.int32, ragged_rank=1
        ),
        'dense_input': tf.TensorSpec(shape=(None, 1), dtype=tf.int32),
    },
    orchestration=serving_config.Orchestration(
        model_calls=[
            serving_config.ModelCall(
                'tf_model',
                'preprocessing',
                role=orchestration_pb2.ROLE_PREPROCESSOR,
            ),
            serving_config.ModelCall('jax_model', 'serving_default'),
        ]
    ),
    batch_options=batch_options,
)
```

At export time, `xla_saved_model.save()` automatically detects
`tf.RaggedTensorSpec` entries in `input_signature` and records their flattened
`(flat_values_index, row_splits_index)` pairs in
`metadata_for_batching.ragged_inputs` inside `orchestration.pb`. No extra
`BatchOptions` fields are required.

At serving time, the batcher handles ragged inputs as follows:

- **Batch size inference**: Each request's batch size is inferred from
  `row_splits` (`len(row_splits) - 1`), which must match dimension 0 of any
  dense inputs in the same request.
- **Concatenation and padding**: `flat_values` are concatenated directly with
  no padding. `row_splits` are concatenated with shifted cumulative offsets,
  and batch-size padding appends empty rows by repeating the final offset (for
  example, `[0, 2, 3]` and `[0, 1, 3]` with 2 padding rows become
  `[0, 2, 3, 4, 6, 6, 6]`).
- **Large batch splitting and warmup**: Both are supported. Splitting slices
  `row_splits` and `flat_values` per subtask and re-zeroes each subtask's
  offsets; warmup replicates the first row to each allowed batch size.

Current requirements and limitations:

- **Server flag**: Pass `--xla_serving_support_batching_for_ragged_inputs=true`
  to the server (disabled by default).
- **Rank**: Only `ragged_rank=1` is supported (`flat_values` plus a single
  `int32` or `int64` `row_splits` tensor).
- **Wire representation**: On the wire and in `ModelRunner`, each ragged input
  is flattened into two dense tensors (`<name>` for `flat_values` and
  `<name>_1` for `row_splits`). See `examples/nnx_tf_ragged` for a full
  example.

## Changing the numbers later

`xsm-cli update` rewrites `orchestration.pb` in place or into a copy, and
records the change in `history.txtpb`:

```bash
xsm-cli update /tmp/classifier \
  --max_batch_size 64

xsm-cli update /tmp/classifier \
  --max_batch_size 64 \
  --allowed_batch_sizes 8,32,64 \
  --disable_large_batch_splitting \
  --pad_variable_length_inputs \
  --output_dir /tmp/classifier_b64
```

The in-place form keeps `.orig` and `.bak` copies next to the file, and
`xsm-cli rollback` restores either one; `xsm-cli history` shows what was
changed and when. `xsm-cli update` exposes `max_batch_size`,
`batch_timeout_micros`, `allowed_batch_sizes`, `num_batch_threads`,
`max_enqueued_batches`, `disable_large_batch_splitting`, and
`pad_variable_length_inputs`; for other fields, edit the proto with a short
Python script against `orchestration_pb2.Pipelines`. Details in
[xsm-cli](xsm_cli.md).

## Observing it

The server logs the batch options it loaded at startup:

```text
interpreter.cc:446] Batch options:
batch_component: MODEL_FUNCTION
max_batch_size: 32
batch_timeout_micros: 2000
allowed_batch_sizes: 8
allowed_batch_sizes: 32
```

The server also runs a profiler endpoint on `--xprof_port` (default 8888).
Capturing a trace with [XProf](https://github.com/openxla/xprof) while
under load shows the executable launches and their shapes, which is the
most direct way to see whether `batch_timeout_micros` is filling batches or
just adding latency.
