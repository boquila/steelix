"""Read the host without recording serials, hostnames, system IDs or account names."""

import ctypes as c
import hmac
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile

import psutil


def _state_path():
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
        return root / "steelix-bench-state/install.key"
    if sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        if not root.is_absolute():
            root = Path.home() / ".local/state"
    return root / "steelix-bench/install.key"


def _install_key():
    # A concurrent probe must see either the entire key or no key at all.
    path = _state_path()
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(os.urandom(32))
                stream.flush()
                os.fsync(stream.fileno())
            if os.name == "nt":
                tmp.rename(path)
            else:
                os.link(tmp, path)
        except FileExistsError:
            pass  # Another process published its key first.
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    with path.open("rb") as stream:
        key = stream.read(33)
    if len(key) != 32:
        raise OSError("damaged installation key")
    return key


def _private_id(value):
    # Neither the local key nor the raw identifier is included in the report.
    try:
        return hmac.digest(_install_key(), value, "sha256").hex()
    except (OSError, RuntimeError, UnicodeError):
        raise RuntimeError("Cannot verify benchmark host. Check the per-user "
                           "steelix-bench installation key and permissions.") from None


def _host_id():
    return _private_id(b"host:" + socket.gethostname().encode())


def _text(raw):
    return bytes(raw).split(b"\0", 1)[0].decode("utf-8", "replace")


def _version(number):
    return f"{(number >> 22) & 127}.{(number >> 12) & 1023}.{number & 4095}"


class _ProbeError(OSError):
    """A stable, public diagnostic, without loader paths or driver output."""


class _Unavailable(_ProbeError):
    """No eligible device or compatible driver was present."""


def _driver(windows, linux):
    name = windows if os.name == "nt" else linux
    try:
        return c.WinDLL(name, winmode=0x800) if os.name == "nt" else c.CDLL(name)
    except OSError as exc:
        # PyInstaller wraps the system loader's exception in PyInstallerImportError.
        if isinstance(exc.__cause__, OSError):
            exc = exc.__cause__
        # Preserve common loader diagnostics that are already in saved inventories.
        missing = {f"{name}: cannot open shared object file: No such file or directory",
                   f"Could not find module '{name}' (or one of its dependencies). "
                   "Try using the full path with constructor syntax."}
        if str(exc) in missing:
            raise _Unavailable(str(exc)) from None
        if isinstance(exc, FileNotFoundError):
            raise _Unavailable(f"{name} not found") from None
        raise _ProbeError(f"cannot load {name}") from None


def vulkan():
    """Query the system loader without requiring a Vulkan SDK or vulkaninfo (64-bit ABI)."""
    if c.sizeof(c.c_void_p) != 8:
        raise OSError("requires a 64-bit OS")
    ptr, u32 = c.c_void_p, c.c_uint32

    class CreateInfo(c.Structure):
        _fields_ = [("type", u32), ("next", ptr), ("flags", u32), ("application", ptr),
                    ("layer_count", u32), ("layers", ptr), ("extension_count", u32), ("extensions", ptr)]

    class Heap(c.Structure):
        _fields_ = [("size", c.c_uint64), ("flags", u32)]

    class Memory(c.Structure):
        _fields_ = [("types", u32), ("type_data", u32 * 64), ("count", u32), ("heaps", Heap * 16)]

    class Properties(c.Structure):
        # The v1.0 header through deviceName, with aligned space for the UUID, limits and sparse properties.
        _fields_ = [("api", u32), ("driver", u32), ("vendor", u32), ("device", u32),
                    ("kind", u32), ("name", c.c_char * 256), ("rest", c.c_uint64 * 512)]

    vk = _driver("vulkan-1.dll", "libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [ptr, ptr, ptr]
    vk.vkDestroyInstance.argtypes = [ptr, ptr]
    vk.vkEnumeratePhysicalDevices.argtypes = [ptr, ptr, ptr]
    vk.vkGetPhysicalDeviceProperties.argtypes = [ptr, ptr]
    vk.vkGetPhysicalDeviceMemoryProperties.argtypes = [ptr, ptr]
    instance = ptr()
    if err := vk.vkCreateInstance(c.byref(CreateInfo(type=1)), None, c.byref(instance)):
        # VK_ERROR_INCOMPATIBLE_DRIVER includes hosts without an installed ICD.
        error = _Unavailable if err == -9 else _ProbeError
        raise error(f"vkCreateInstance failed ({err})")
    try:
        count = u32()
        if err := vk.vkEnumeratePhysicalDevices(instance, c.byref(count), None):
            raise _ProbeError(f"vkEnumeratePhysicalDevices failed ({err})")
        if not count.value:
            raise _Unavailable("no Vulkan adapters")
        handles = (ptr * count.value)()
        if vk.vkEnumeratePhysicalDevices(instance, c.byref(count), handles):
            raise _ProbeError("Vulkan adapter list changed")
        adapters = []
        for handle in handles[:count.value]:
            info, memory = Properties(), Memory()
            vk.vkGetPhysicalDeviceProperties(handle, c.byref(info))
            vk.vkGetPhysicalDeviceMemoryProperties(handle, c.byref(memory))
            kinds = {1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}
            adapters.append(dict(name=_text(info.name), type=kinds.get(info.kind, "other"),
                                 vendor_id=hex(info.vendor), device_id=hex(info.device),
                                 vulkan_api=_version(info.api), driver_version_raw=info.driver,
                                 device_local_heap_bytes=sum(h.size for h in memory.heaps[:memory.count]
                                                             if h.flags & 1)))
        return adapters
    finally:
        vk.vkDestroyInstance(instance, None)


def _windows():
    import winreg

    hive = winreg.HKEY_LOCAL_MACHINE
    with winreg.OpenKey(hive, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    drivers = []
    with winreg.OpenKey(hive, path) as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            sub = winreg.EnumKey(root, i)
            if sub.isdecimal():
                try:
                    with winreg.OpenKey(root, sub) as key:
                        drivers.append({k: winreg.QueryValueEx(key, k)[0] for k in ("DriverDesc", "DriverVersion")})
                except OSError:
                    continue
    return cpu, drivers


def _linux():
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    drivers = []
    for path in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/driver")):
        version = path / "module/version"
        drivers.append(dict(module=path.resolve().name,
                            version=version.read_text().strip() if version.exists() else platform.release()))
    # CUDA compute nodes can have no DRM card. The driver API number alone
    # does not distinguish NVIDIA driver updates within a CUDA release.
    nvidia = Path("/sys/module/nvidia/version")
    if nvidia.is_file():
        module = dict(module="nvidia", version=nvidia.read_text().strip())
        if module not in drivers:
            drivers.append(module)
    return cpu, drivers


def metal():
    """Names from MTLDevice.name, the same property that WGPU and Dawn read."""
    frameworks = "/System/Library/Frameworks/"
    api = c.CDLL(frameworks + "Metal.framework/Metal")
    core = c.CDLL(frameworks + "CoreFoundation.framework/CoreFoundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = c.c_void_p
    api.MTLCopyAllDevices.restype = ptr
    core.CFArrayGetCount.argtypes, core.CFArrayGetCount.restype = [ptr], c.c_long
    core.CFArrayGetValueAtIndex.argtypes, core.CFArrayGetValueAtIndex.restype = [ptr, c.c_long], ptr
    core.CFRelease.argtypes, core.CFRelease.restype = [ptr], None
    objc.sel_registerName.argtypes, objc.sel_registerName.restype = [c.c_char_p], ptr

    def get(obj, name, result=ptr):
        send = c.CFUNCTYPE(result, ptr, ptr)(("objc_msgSend", objc))
        return send(obj, objc.sel_registerName(name))

    devices = api.MTLCopyAllDevices()
    if not devices:
        return []
    try:
        found = []
        for i in range(core.CFArrayGetCount(devices)):
            dev = core.CFArrayGetValueAtIndex(devices, i)
            name = get(get(dev, b"name"), b"UTF8String", c.c_char_p).decode()
            unified = get(dev, b"hasUnifiedMemory", c.c_bool)
            kind = "integrated" if unified else "discrete"
            if "paravirtual" in name.casefold():
                kind = "virtual"
            found.append(dict(name=name, api="Metal", unified_memory=unified, type=kind,
                              recommended_working_set_bytes=get(dev, b"recommendedMaxWorkingSetSize", c.c_uint64)))
        return found
    finally:
        core.CFRelease(devices)


def cuda():
    """Identify the same visible device 0 used by both native CUDA workers."""
    driver = _driver("nvcuda.dll", "libcuda.so.1")

    def call(name, *args):
        if code := getattr(driver, name)(*args):
            # Driver incompatibility or no visible device during discovery.
            absent = code in (35, 100, 101, 803) and name in ("cuInit", "cuDeviceGet")
            error = _Unavailable if absent else _ProbeError
            raise error(f"{name} failed ({code})")

    device, version = c.c_int(), c.c_int()
    name = c.create_string_buffer(256)
    call("cuInit", 0)
    call("cuDeviceGet", c.byref(device), 0)
    call("cuDeviceGetName", name, len(name), device)
    call("cuDriverGetVersion", c.byref(version))
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
    major, minor = c.c_int(), c.c_int()
    call("cuDeviceGetAttribute", c.byref(major), 75, device)
    call("cuDeviceGetAttribute", c.byref(minor), 76, device)
    bus = c.create_string_buffer(32)
    call("cuDeviceGetPCIBusId", bus, len(bus), device)
    if not bus.value:
        raise _ProbeError("cannot identify the PCI location of CUDA device 0")
    # Several CUDA partitions can have the same model name and PCI location.
    logical = c.create_string_buffer(16)
    call("cuDeviceGetUuid_v2", logical, device)
    if not any(logical.raw):
        raise _ProbeError("cannot distinguish CUDA device 0 from other partitions")
    return dict(name=_text(name), type="discrete", ordinal=0, driver_api=version.value,
                logical_device_id=_private_id(b"cuda:" + logical.raw),
                compute_capability=[major.value, minor.value], pci_bus_id=_text(bus))


def probe_main(name):
    """Internal child process, entered before any config or report handling."""
    probe = {"cuda": cuda, "vulkan": vulkan, "metal": metal}.get(name)
    if probe is None:
        return 2
    try:
        reply = {"result": probe()}
    except _ProbeError as exc:
        reply = {"error": str(exc), "unavailable": isinstance(exc, _Unavailable)}
    except (OSError, AttributeError, RuntimeError, ValueError):
        reply = {"error": "cannot verify device inventory"}
    print(json.dumps(reply, ensure_ascii=True))
    return 0


def _probe(name):
    # A bad driver can segfault or hang the interpreter. Reuse PyInstaller's
    # existing extraction when invoking the same binary as a worker.
    cmd = [sys.executable]
    if not getattr(sys, "frozen", False):
        cmd.append(str(Path(__file__).resolve().with_name("cli.py")))
    env = os.environ.copy()
    env.pop("PYINSTALLER_RESET_ENVIRONMENT", None)
    try:
        proc = subprocess.run([*cmd, "--_probe", name], env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
    except subprocess.TimeoutExpired:
        raise _ProbeError("inventory probe timed out after 20 seconds") from None
    except OSError:
        raise _ProbeError("cannot start inventory probe") from None
    if proc.returncode:
        raise _ProbeError(f"inventory probe exited with code {proc.returncode}")
    try:
        reply = json.loads(proc.stdout)
    except ValueError:
        reply = None
    if isinstance(reply, dict):
        if isinstance(reply.get("error"), str):
            error = _Unavailable if reply.get("unavailable") is True else _ProbeError
            raise error(reply["error"])
        result = reply.get("result")
        if name == "cuda" and isinstance(result, dict):
            capability = result.get("compute_capability")
            if (result.get("logical_device_id") and result.get("pci_bus_id") and result.get("name")
                    and result.get("type") == "discrete" and result.get("ordinal") == 0
                    and type(result.get("driver_api")) is int and result["driver_api"] > 0
                    and isinstance(capability, list) and len(capability) == 2
                    and all(type(value) is int for value in capability)):
                return result
        elif name != "cuda" and isinstance(result, list) and all(
                isinstance(a, dict) and a.get("name") and a.get("type") for a in result):
            return result
    raise _ProbeError("invalid inventory probe response")


def _inventory(data, api):
    name = api.lower()
    try:
        data["cuda" if name == "cuda" else "adapters"] = _probe(name)
    except _ProbeError as exc:
        data["warnings"].append(f"{api} unavailable: {exc}")
        if not isinstance(exc, _Unavailable):
            data.setdefault("probe_errors", {})[name] = str(exc)


def snapshot():
    data = dict(host_id=_host_id(), os=platform.system(), os_version=platform.version(), architecture=platform.machine(),
                platform=platform.platform(), cpu=platform.processor(), physical_cores=psutil.cpu_count(False),
                logical_cpus=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                adapters=[], display_drivers=[], warnings=[])
    if sys.platform == "darwin":
        data["os"] = "macOS"
        data["os_version"] = platform.mac_ver()[0]
        data["available_cpus"] = os.cpu_count()
        data["display_drivers"] = [{"api": "Metal", "os_build": platform.version()}]
        try:
            data["cpu"] = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            data["warnings"].append(str(exc))
        _inventory(data, "Metal")
        return data
    _inventory(data, "CUDA")
    if sys.platform == "linux":
        try:
            data["distribution"] = platform.freedesktop_os_release().get("PRETTY_NAME")
        except OSError as exc:
            data["warnings"].append(str(exc))
    try:
        data["cpu"], data["display_drivers"] = _windows() if os.name == "nt" else _linux()
    except OSError as exc:
        data["warnings"].append(str(exc))
    try:
        data["cpu_affinity"] = sorted(psutil.Process().cpu_affinity())
        data["available_cpus"] = len(data["cpu_affinity"])
    except (OSError, psutil.Error, AttributeError) as exc:
        data["warnings"].append(str(exc))
    _inventory(data, "Vulkan")
    return data
