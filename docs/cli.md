# Inspect an ONNX model

**`steelix summary model.onnx`** shows what goes in, what comes out and which operations connect them. Steelix reads the declared shapes without inferring missing dimensions, running the model or opening external weight files.

![One number goes from input x through Identity to output y unchanged](assets/identity.svg)

| Goal | Command |
| --- | --- |
| Get a prebuilt CLI | [Windows, Linux and macOS downloads](releases.md) |
| Build from this checkout | `cargo build --locked --release --no-default-features --bin steelix` |
| Try the [model shown above](../tests/fixtures/identity.onnx) | `target/release/steelix summary tests/fixtures/identity.onnx` |
| Print just the number of stored values | `steelix weights model.onnx` |
| See full metadata, including long class lists | `steelix summary model.onnx --full` |
| Save the graph as text | `steelix plot model.onnx -o graph.dot` |
| Render the graph with [Graphviz](https://graphviz.org/download/) | `dot -Tsvg graph.dot -o graph.svg` |

Use the full path to each tool if it is outside your PATH. Without `-o`, `plot` prints Graphviz DOT. A file destination must be a new `.dot` file.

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
| ONNX file · external tensors | Size of the graph file alone · number of initializer arrays stored separately, including sparse indices |

Inspection also works with operations Steelix cannot execute. Check [runtime support](runtime.md#onnx-operators) before running inference.

The [original Steelix CLI](https://github.com/FL33TW00D/steelix) flags `--model-path` and `--output-path` still work. SVG rendering now runs separately. For speed and memory use, see [measured results](performance-comparison.md).
