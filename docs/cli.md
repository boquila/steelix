# Inspect an ONNX model

**`steelix summary model.onnx`** shows declared inputs, outputs and operations. `summary`, `weights` and `plot` work without external weights or operator support.

![One number goes from input x through Identity to output y unchanged](assets/identity.svg)

[Download the CLI](releases.md) or build with `cargo build --locked --release --no-default-features --bin steelix`. Use full paths for tools outside `PATH`.

[Which models should I test?](https://github.com/boquila/steelix/blob/main/docs/model-coverage.md)

| Goal | Command |
| --- | --- |
| [Example](../tests/fixtures/identity.onnx) | `target/release/steelix summary tests/fixtures/identity.onnx` |
| All filenames and metadata | `steelix summary model.onnx --full` |
| Count stored values | `steelix weights model.onnx` |
| Load trusted model on CPU | `steelix check model.onnx` |
| Batch of four | `steelix check model.onnx --batch 4` |
| Resolve dimensions | `steelix check model.onnx --shape input_ids=2,128 --shape attention_mask=2,128` |
| Export Graphviz DOT | `steelix plot model.onnx -o graph.dot` |
| Trace [weight W](../tests/fixtures/linear.onnx) | `steelix plot tests/fixtures/linear.onnx --focus W -o graph.dot` |
| Render with [Graphviz](https://graphviz.org/download/) | `dot -Tsvg graph.dot -o graph.svg` |

`plot` writes to stdout or a **new** `.dot` file. `--focus` shows a tensor’s producer and consumers, or one uniquely named node. Tensor names take priority. Each operation shows up to three settings.

The [original CLI](https://github.com/FL33TW00D/steelix) flags `--model-path` and `--output-path` still work.

## Read the summary

`weights` counts main-graph initializer entries, including fixed constants. It excludes sparse indices, `Constant` nodes and nested graphs. The linear example’s six weights and three biases print `9`.

| Field | Meaning |
| --- | --- |
| `images  float32 [batch, 3, 224, 224]` | Variable batch of three-channel 224×224 images |
| `?` · `[]` | Unknown or unsupported · scalar |
| Opset | Operator set version |
| Operators | Counts each node once, including all branches and loop bodies. `vendor::` marks custom sets. |
| Initializers · stored values | Saved arrays · their entry count |
| Initializer data | [Raw ONNX bytes](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto), including external arrays and sparse indices. Runtime memory can differ. |
| Largest initializers | Up to five arrays by known byte size. Sparse shapes include unstored positions. |
| ONNX file · external tensors | Graph file size · separately stored arrays, including sparse indices |
| Declared files | Up to five distinct main-graph filenames by default |

## Will it load?

**Use trusted files only.** `check` opens a CPU session, reads external weights and resolves shapes without inference. It can consume substantial memory and exits nonzero on failure. [Operator support](runtime.md#onnx-operators) varies by backend.

Use a zero dimension for an empty cache. With `--batch`, start every supplied shape with that size. The execution batch shows how many samples run together. See [measured performance](performance-comparison.md).
