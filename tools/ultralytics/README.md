# Ultralytics ONNX study

| Step | Run from the Steelix root |
| --- | --- |
| Download and export | `python tools/ultralytics/prepare.py` |
| Build Dawn for Vulkan | `python tools/ultralytics/dawn.py` |

For a quick check, add `--models yolo26n-seg --batches 1` to the export command. All generated files stay in `target/ultralytics/`.

### Reproduce the exports

Use Python 3.11 with Ultralytics 8.4.208, PyTorch 2.11.0, ONNX 1.24.0 and onnxslim 0.1.101. Each batch size gets its own static FP32 ONNX file. The exporter checks the output shapes against the [released graphs](https://github.com/ultralytics/assets/releases/tag/v8.4.0). RT-DETR ships as weights only. [File hashes](models.sha256) pin the inputs. Each export also records its own hash because the ONNX metadata includes a timestamp.

### Match the graphics API

Use an x64 MSVC developer shell with CMake, Ninja, Git and Jinja2. The Windows ONNX Runtime package uses Dawn with Direct3D 12. The script builds a separate Vulkan DLL from [ONNX Runtime’s pinned Dawn source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt). It leaves the packaged DLL intact.
