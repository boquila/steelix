"""Resolve timing workers separately from the required CPU accuracy reference."""
import os
import sys

import runner


def configure(args, parser):
    requested = args.backend or ["cpu" if args.cpu_isa == "avx2" else "auto"]
    args.backend = requested[0] if len(requested) == 1 else requested
    args.sides = None
    if "auto" in requested:
        if len(requested) != 1:
            parser.error("--backend auto must be used alone")
        if args.d3d12 and os.name != "nt":
            parser.error("--d3d12 requires Windows")
        if args.vulkan_only and runner.API != "Vulkan":
            parser.error("Vulkan is unavailable on macOS")
        return

    aliases = {"cpu", "gpu", "both", "all", "cuda", "vulkan", "metal"}
    individual = {f"{runtime}-{device}" for runtime in ("steelix", "ort")
                  for device in ("cpu", "vulkan", "metal", "cuda")} | {"ort-d3d12"}
    sides = []
    for name in requested:
        if name in aliases:
            sides.extend(runner.expand_backend(name))
        elif name in individual:
            sides.append(name)
        else:
            parser.error(f"unknown backend {name!r}. Choose from auto, "
                         + ", ".join(sorted(aliases | individual)))
    if args.d3d12:
        if os.name != "nt" or not any(s.endswith("-vulkan") for s in sides):
            parser.error("--d3d12 requires Windows and Vulkan measurements")
        sides.append("ort-d3d12")
    if args.vulkan_only and (runner.API != "Vulkan" or any(
            s.endswith(("-cuda", "-metal", "-d3d12")) for s in sides)):
        parser.error("--vulkan-only conflicts with the selected backends")
    if args.cpu_isa == "avx2" and "steelix-cpu" not in sides:
        parser.error("--cpu-isa avx2 requires Steelix CPU measurements")
    if args.expect_gpu and all(s.endswith("-cpu") for s in sides):
        parser.error("--expect-gpu requires GPU measurements")
    if len(requested) > 1 or args.backend in individual:
        args.sides = list(dict.fromkeys(sides))


def exclude(args, report, unavailable, failures=None):
    """Apply one stage of selection. Keep the requested order and never add a fallback."""
    failures = failures or {}
    if unavailable or failures:
        problems = unavailable | failures
        if not args.skip_unavailable:
            report["backend_errors"] = problems
            details = " | ".join(f"{side}: {reason}" for side, reason in problems.items())
            raise ValueError(f"{details}. Use --skip-unavailable to run other requested backends.")
        report["skipped_backends"].update(unavailable)
        if failures:
            # An inconclusive probe must never produce a successful study.
            report.setdefault("backend_errors", {}).update(failures)
        for side, reason in problems.items():
            action = "Skipping" if side in unavailable else "Failed to check"
            print(f"{action} {side}: {reason}", file=sys.stderr)
        args.sides = report["backends"] = [s for s in report["backends"] if s not in problems]
    if not report["backends"]:
        raise ValueError("No requested backend is available. Include cpu in --backend to allow CPU timing.")
    if args.expect_gpu and all(s.endswith("-cpu") for s in report["backends"]):
        raise ValueError("No matching GPU remains for --expect-gpu.")


def _package_issue(side, compact):
    if side.endswith("-metal") and runner.API != "Metal":
        return "Metal requires macOS on Apple Silicon"
    if side.endswith(("-cuda", "-vulkan")) and runner.API == "Metal":
        return "CUDA and Vulkan workers are available on Windows and Linux only"
    if side == "ort-d3d12" and os.name != "nt":
        return "Direct3D 12 requires Windows"
    if compact and (side == "ort-cuda" or side == "ort-vulkan" and os.name == "nt"):
        return "This worker requires the full download. The compact build includes the Steelix worker"
    return None


def package_options(args, build, report):
    """Resolve platform and packaging constraints even for an offline plan."""
    args.compact = build.get("compact", False)
    args.skip_app |= args.compact
    sides = ["auto"] if args.backend == "auto" else runner.routes({}, args)
    report.update(requested_backends=sides, backends=sides, skipped_backends={})
    if args.backend != "auto":
        exclude(args, report, {s: problem for s in sides if (problem := _package_issue(s, args.compact))})


def _device_issue(side, args):
    hardware = args.hardware
    if side.endswith("-cpu"):
        return None
    api = "CUDA" if side.endswith("-cuda") else runner.API
    detail = next((w for w in hardware.get("warnings", []) if w.startswith(f"{api} unavailable:")), "")
    if api == "CUDA":
        device = hardware.get("cuda")
        driver = 13 if side == "ort-cuda" else 12
        if not device:
            return f"No CUDA device 0. {detail or 'Check the NVIDIA driver and CUDA_VISIBLE_DEVICES'}"
        if device["driver_api"] < driver * 1000 or device["compute_capability"] < [7, 5]:
            major, minor = device["compute_capability"]
            return (f"Requires a CUDA {driver} driver and compute capability 7.5 or newer "
                    f"(found driver API {device['driver_api']}, compute capability {major}.{minor})")
    elif not any(args.allow_software or not runner.software_adapter(a) for a in hardware["adapters"]):
        if side == "ort-d3d12":
            return "The Direct3D 12 control requires a matching Vulkan adapter for verification"
        return f"No {api} GPU. {detail or 'Check the graphics driver or use --backend cpu'}"
    return None


def _automatic(args, report):
    """Auto requests only detected, packaged workers. Preserve the default matched CUDA pair."""
    # A probe that failed cannot establish absence. Let resolve() report those failures.
    errors = args.hardware.get("probe_errors", {})
    graphics = runner.expand_backend("gpu")
    if runner.API.lower() not in errors and (reason := _device_issue(graphics[0], args)):
        report["gpu_skipped"] = reason
        graphics = []
    cuda = []
    if runner.API == "Vulkan" and not args.vulkan_only:
        for side in runner.expand_backend("cuda"):
            if _package_issue(side, args.compact):
                continue
            if "cuda" not in errors and (reason := _device_issue(side, args)):
                report["cuda_skipped"] = reason
            else:
                cuda.append(side)
        if not (args.compact or args.skip_unavailable) and len(cuda) != 2:
            cuda = []
    if not args.compact and not args.skip_unavailable:
        # Keep settings compatible with earlier v3 checkpoints.
        args.backend = ("all" if graphics else "cpu-cuda") if cuda else ("both" if graphics else "cpu")
    if args.d3d12:
        graphics.append("ort-d3d12")
    return [s for s in runner.expand_backend("cpu") + graphics + cuda if not _package_issue(s, args.compact)]


def resolve(args, report):
    if args.backend == "auto":
        args.sides = _automatic(args, report)
        report.update(requested_backends=args.sides, backends=args.sides)
    unavailable, failures = {}, {}
    for side in report["backends"]:
        if side.endswith("-cpu"):
            continue
        api = "cuda" if side.endswith("-cuda") else runner.API.lower()
        if error := args.hardware.get("probe_errors", {}).get(api):
            failures[side] = error
        elif reason := _device_issue(side, args):
            unavailable[side] = reason
    exclude(args, report, unavailable, failures)
