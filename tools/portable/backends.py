"""Resolve requested timing workers without selecting the CPU accuracy reference."""
import os
from types import SimpleNamespace

import runner


def configure(args, parser):
    api = runner.API.lower()
    requested = args.backend or ["cpu" if args.cpu_isa == "avx2" else "auto"]
    args.backend = requested[0] if len(requested) == 1 else requested
    args.sides = None
    if "auto" in requested:
        if len(requested) != 1:
            parser.error("--backend auto must be used alone")
        if args.d3d12 and os.name != "nt":
            parser.error("--d3d12 requires Windows")
        if args.vulkan_only and api != "vulkan":
            parser.error("Vulkan is unavailable on macOS")
        return

    aliases = {"cpu", "gpu", "both"}
    if api == "vulkan":
        aliases.update(("all", "cuda", "vulkan"))
    else:
        aliases.add("metal")
    individual = {f"{runtime}-{device}" for runtime in ("steelix", "ort")
                  for device in ("cpu", api, "cuda") if device != "cuda" or api == "vulkan"}
    if os.name == "nt":
        individual.add("ort-d3d12")
    sides = []
    for name in requested:
        if name in aliases:
            alias = "gpu" if name == "metal" else name
            sides.extend(runner.routes({}, SimpleNamespace(backend=alias, d3d12=False)))
        elif name in individual:
            sides.append(name)
        else:
            parser.error(f"unknown or unavailable backend {name!r}. Choose from auto, "
                         + ", ".join(sorted(aliases | individual)))
    if args.d3d12:
        if os.name != "nt" or not any(s.endswith("-vulkan") for s in sides):
            parser.error("--d3d12 requires Windows and Vulkan measurements")
        sides.append("ort-d3d12")
    if args.vulkan_only and (api != "vulkan" or any(s.endswith(("-cuda", "-d3d12")) for s in sides)):
        parser.error("--vulkan-only conflicts with the selected backends")
    if args.cpu_isa == "avx2" and "steelix-cpu" not in sides:
        parser.error("--cpu-isa avx2 requires Steelix CPU measurements")
    if args.expect_gpu and all(s.endswith("-cpu") for s in sides):
        parser.error("--expect-gpu requires GPU measurements")
    if len(requested) > 1 or args.backend in individual or args.backend == "metal":
        args.sides = list(dict.fromkeys(sides))


def package_options(args, build):
    """Check capabilities before planning or starting a download."""
    args.compact = build.get("compact", False)
    if not args.compact:
        return
    args.skip_app = True
    if args.backend == "auto":
        return
    unavailable = {"ort-cuda"}
    if os.name == "nt":
        unavailable.add("ort-vulkan")
    missing = unavailable.intersection(runner.routes({}, args))
    if missing:
        raise ValueError(f"{', '.join(sorted(missing))} requires the full download. "
                         "Choose an individual Steelix backend for this compact build.")


def resolve(args, report):
    hardware = args.hardware
    graphics = any(a["type"] != "cpu" or args.allow_software for a in hardware["adapters"])
    device = hardware.get("cuda")
    automatic = args.backend == "auto"
    requested = [] if automatic else runner.routes({}, args)
    driver = 13 if (automatic and not args.compact) or "ort-cuda" in requested else 12
    reason = None
    if not device:
        reason = "No CUDA device 0"
    elif device["driver_api"] < driver * 1000 or device["compute_capability"] < [7, 5]:
        reason = f"Selected CUDA backends need a CUDA {driver} driver and compute capability 7.5 or newer"
    if automatic:
        if not graphics:
            report["gpu_skipped"] = f"No eligible {runner.API} adapter"
        if reason and runner.API == "Vulkan":
            report["cuda_skipped"] = reason
        if not graphics and args.d3d12:
            raise RuntimeError("The D3D12 control requires a Vulkan adapter")
        if args.compact:
            args.sides = ["ort-cpu", "steelix-cpu"]
            if graphics:
                args.sides.append("steelix-" + runner.API.lower())
                if os.name != "nt":
                    args.sides.append("ort-" + runner.API.lower())
                elif args.d3d12:
                    args.sides.append("ort-d3d12")
            if not reason and not args.vulkan_only:
                args.sides.append("steelix-cuda")
        elif not reason and not args.vulkan_only:
            args.backend = "all" if graphics else "cpu-cuda"
        else:
            args.backend = "both" if graphics else "cpu"
        requested = runner.routes({}, args)
    if args.expect_gpu and all(s.endswith("-cpu") for s in requested):
        raise RuntimeError("No matching GPU")
    if reason and any(s.endswith("-cuda") for s in requested):
        raise RuntimeError(reason)
    if not graphics and any(s.endswith(("-vulkan", "-metal", "-d3d12")) for s in requested):
        raise RuntimeError(f"No {runner.API} GPU. Check graphics drivers or use --backend cpu.")
    return requested
