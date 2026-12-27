# BoquilaHub · Switching ONNX runtimes for ForPT

**The study covers 18 standalone ForPT graphs.** Paired performance results are pending. The separate kNN graph requires external weights.

Both runtimes open the same verified ONNX file. Each call processes one tree or forest sample. The first input dimension counts points in that sample. Splitting those points into independent calls changes the result.

The [study manifest](../tools/study.json) pins the graph, sample file and input coordinates for each model. The species sample also appeared in training. This study compares how the runtimes execute each graph and checks their outputs against ONNX Runtime CPU. It does not evaluate prediction quality.

## Reproduce

Use the [benchmark dependencies](performance-comparison.md#reproduce) and [Vulkan build of Dawn](../tools/ultralytics/README.md#build-dawn). Replace `PATH_TO_DEMO` with the local ForPT `onnx-demo` directory.

```sh
python tools/point_clouds.py --source PATH_TO_DEMO --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll --windows-control
python tools/point_cloud_report.py --collect target/clouds/measurements.json
python tools/performance_gate.py
```

[Other BoquilaHub models](hub.md)
