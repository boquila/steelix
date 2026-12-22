# Inspect an ONNX model

**`steelix summary model.onnx`** shows what goes in, what comes out and which operations connect them. Steelix reads the declared shapes without inferring missing dimensions, running the model or opening external weight files.

![One number goes from input x through Identity to output y unchanged](assets/identity.svg)

| Goal | Command |
| --- | --- |
| Get a prebuilt CLI | [Windows, Linux and macOS downloads](releases.md) |
| Build from this checkout | `cargo build --locked --release --no-default-features --bin steelix` |
| Try the [model shown above](../tests/fixtures/identity.onnx) | `target/release/steelix summary tests/fixtures/identity.onnx` |
| Print just the number of stored values | `steelix weights model.onnx` |
| See all weight filenames and full metadata | `steelix summary model.onnx --full` |
| Check whether a trusted model loads on CPU | `steelix check model.onnx` |
| Check a batch of four | `steelix check model.onnx --batch 4` |
| Fill in two inputs with unknown dimensions | `steelix check model.onnx --shape input_ids=2,128 --shape attention_mask=2,128` |
| Trace one value in the [linear example](../tests/fixtures/linear.onnx) | `steelix plot tests/fixtures/linear.onnx --focus W -o graph.dot` |
| Save the graph as text | `steelix plot model.onnx -o graph.dot` |
| Render the graph with [Graphviz](https://graphviz.org/download/) | `dot -Tsvg graph.dot -o graph.svg` |

Use the full path to each tool if it is outside your PATH. Without `-o`, `plot` prints Graphviz DOT. A file destination must be a new `.dot` file.

**For a large graph**, copy a name from the summary into `--focus`. Steelix outlines that value and draws its producer, consumers and up to three short settings per operation. A unique node name selects just that operation. Tensor names take priority.

## Read the summary

`weights` prints **Stored values** as one integer. The [linear example](../tests/fixtures/linear.onnx) has six weights and three biases, so it prints `9`.

This estimates the parameter count. It counts all main-graph initializers, even fixed constants. It skips values embedded in `Constant` nodes and nested graphs.

| Field | Meaning |
| --- | --- |
| `images  float32 [batch, 3, 224, 224]` | An input named `images` holds 32-bit numbers. Each image has three 224 × 224 channels. The model leaves the batch size open. |
| `?` · `[]` | Unknown or unsupported declaration · a single value |
| Opset | The version of each set of operations the model uses |
| Operators | Bars count operations in the main graph only. A prefix like `vendor::` identifies a custom set. |
| Initializers · stored values | Saved arrays such as weights · the number of entries they store, excluding sparse index positions |
| Initializer data | Size of all saved arrays in [ONNX raw format](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto), including external arrays and sparse indices. `?` means the size is unknown, for example with strings. Runtime RAM and VRAM use can differ. |
| Largest initializers | Up to five saved arrays with known sizes, sorted by bytes. A sparse array shows its full shape and the bytes used by its stored values and indices. |
| ONNX file · external tensors | Size of the graph file alone · number of initializer arrays stored separately, including sparse indices |
| Declared files | Up to five distinct filenames from main-graph initializers. Use `--full` for all names. The summary reads only the names. |

## Will it load?

`summary`, `weights` and `plot` can inspect models with missing weights or unsupported operations. **`check` loads a real Steelix CPU session** and may use substantial memory. Use trusted files only. It reads external weights, resolves the shapes and exits with a nonzero status on failure. No predictions are made. [Operator support](runtime.md#onnx-operators) can vary by backend.

With `--batch`, compare the requested batch with the execution batch. A request for four and an execution batch of one means the CPU processes each sample separately. Include the same batch size in every supplied shape.

The [original Steelix CLI](https://github.com/FL33TW00D/steelix) flags `--model-path` and `--output-path` still work. SVG rendering now runs separately. For speed and memory use, see [measured results](performance-comparison.md).
