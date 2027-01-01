//! Run each pass in a fresh process. Cache hits go through the same metadata checks.
use crate::{Context, Unavailable, Unsupported, V, digest, trace};
use anyhow::{Context as _, Result, bail, ensure};
use regex::Regex;
use serde_json::json;
use std::{
    env, fs,
    io::{Read, Seek},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Output, Stdio},
    time::Duration,
};
use wait_timeout::ChildExt;

pub fn binary(bundle: &Path, side: &str, mode: &str) -> PathBuf {
    let variant = match mode {
        "heap" | "allocations" => mode,
        _ => "timing",
    };
    let folder = match side {
        "ort-cuda" => "cuda",
        "ort-vulkan" if cfg!(windows) => "dawn",
        _ => "runners",
    };
    let runtime = if side.starts_with("ort-") {
        "ort"
    } else {
        "steelix"
    };
    bundle
        .join(folder)
        .join(format!("{runtime}-{variant}{}", env::consts::EXE_SUFFIX))
}

fn prepend(cmd: &mut Command, key: &str, paths: &[PathBuf]) -> Result<()> {
    let prior = cmd
        .get_envs()
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v.map(|value| value.to_owned()))
        .unwrap_or_else(|| env::var_os(key));
    let mut list = paths.to_vec();
    if let Some(value) = prior.filter(|v| !v.is_empty()) {
        list.extend(env::split_paths(&value));
    }
    cmd.env(key, env::join_paths(list)?);
    Ok(())
}

pub fn child_env(cmd: &mut Command, folder: &Path, side: &str, cpu_isa: &str) -> Result<()> {
    // Keep diagnostics, provider options and explicit ISA choices local to their pass.
    for key in [
        "STEELIX_BENCH_CPU_ISA",
        "SAVE_OUTPUTS",
        "ORT_PROFILE_PATH",
        "ORT_WEBGPU_DEFAULTS",
        "ORT_CPU_NO_OPT",
        "NVIDIA_TF32_OVERRIDE",
        "CUDA_LAUNCH_BLOCKING",
        "ORT_SEQUENTIAL",
        "ORT_WEBGPU_API",
        "ASAN_OPTIONS",
        "ASAN_WIN_CONTINUE_ON_INTERCEPTION_FAILURE",
        "VK_LOADER_DEBUG",
        "BENCH_VERIFY_VULKAN_LOADER",
    ] {
        cmd.env_remove(key);
    }
    if side == "steelix-cpu" && cpu_isa == "avx2" {
        cmd.env("STEELIX_BENCH_CPU_ISA", "avx2");
    }
    let cuda = folder.parent().unwrap_or(folder).join("cuda");
    if side.ends_with("-cuda") {
        cmd.env_remove("WGPU_BACKEND");
        if cfg!(windows) {
            prepend(cmd, "PATH", std::slice::from_ref(&cuda))?;
        }
    } else {
        cmd.env(
            "WGPU_BACKEND",
            if cfg!(target_os = "macos") {
                "metal"
            } else {
                "vulkan"
            },
        );
    }
    if cfg!(target_os = "macos") {
        cmd.env("DYLD_LIBRARY_PATH", folder);
    } else if !cfg!(windows) {
        let mut paths = vec![folder.to_owned()];
        if side == "steelix-cuda" {
            paths.push(cuda);
        }
        prepend(cmd, "LD_LIBRARY_PATH", &paths)?;
    }
    Ok(())
}

#[cfg(not(windows))]
fn sample_memory(child: &mut Child, timeout: Duration) -> Result<(ExitStatus, Option<u64>)> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    let start = std::time::Instant::now();
    let mut system = System::new();
    let pid = Pid::from_u32(child.id());
    let kind = ProcessRefreshKind::nothing().with_memory().without_tasks();
    let mut peak = 0;
    loop {
        system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, kind);
        if let Some(p) = system.process(pid) {
            peak = peak.max(p.memory());
        }
        if let Some(status) = child.wait_timeout(Duration::from_millis(5))? {
            return Ok((status, Some(peak)));
        }
        ensure!(
            start.elapsed() < timeout,
            "worker timed out after {timeout:?}"
        );
    }
}

fn wait(child: &mut Child, timeout: Duration, sample: bool) -> Result<(ExitStatus, Option<u64>)> {
    #[cfg(not(windows))]
    if sample {
        return sample_memory(child, timeout);
    }
    // Windows workers sample their own process and GPU memory.
    #[cfg(windows)]
    let _ = sample;
    let status = child
        .wait_timeout(timeout)?
        .with_context(|| format!("worker timed out after {timeout:?}"))?;
    Ok((status, None))
}

// Put the launcher in its own job before spawning. Workers join at creation,
// removing the gap between starting a process and assigning it to the job.
// The job handle is not inheritable. If the launcher dies during a long pass,
// Windows closes the last handle and stops the entire worker tree.
#[cfg(windows)]
fn guard_workers() {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::sync::OnceLock;
    use windows_sys::Win32::System::{JobObjects::*, Threading::GetCurrentProcess};
    fn create() -> std::io::Result<OwnedHandle> {
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: null attributes select a private noninherited handle.
        // OwnedHandle closes it on any error. The OS consumes the limits
        // synchronously and the current-process pseudo handle is borrowed.
        unsafe {
            let raw = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if raw.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let job = OwnedHandle::from_raw_handle(raw);
            if SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                size_of_val(&limits) as u32,
            ) == 0
                || AssignProcessToJobObject(job.as_raw_handle(), GetCurrentProcess()) == 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(job)
        }
    }
    // Keep a single job for the process lifetime. Some CI sandboxes disallow
    // nested jobs. In that case the normal wait, timeout and reap still apply.
    static JOB: OnceLock<Option<OwnedHandle>> = OnceLock::new();
    JOB.get_or_init(|| create().map_err(|e| {
        eprintln!("Windows worker job unavailable ({e}). Check for running workers after a forced exit.");
    }).ok());
}

#[cfg(target_os = "linux")]
fn guard_worker(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    let parent = std::process::id();
    // SAFETY: only async-signal-safe system calls run between fork and exec.
    // If the parent already died before registration, don't start the worker.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() as u32 != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

fn capture(cmd: &mut Command, timeout: Duration, sample: bool) -> Result<(Output, Option<u64>)> {
    #[cfg(windows)]
    guard_workers();
    #[cfg(target_os = "linux")]
    guard_worker(cmd);
    // File handles keep verbose provider logs from filling a pipe while we wait.
    let mut out = tempfile::tempfile()?;
    let mut err = tempfile::tempfile()?;
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(out.try_clone()?)
        .stderr(err.try_clone()?)
        .spawn()
        .with_context(|| format!("could not launch {}", cmd.get_program().to_string_lossy()))?;
    let (status, peak) = match wait(&mut child, timeout, sample) {
        Ok(done) => done,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };
    out.rewind()?;
    err.rewind()?;
    let mut output = Output {
        status,
        stdout: vec![],
        stderr: vec![],
    };
    out.read_to_end(&mut output.stdout)?;
    err.read_to_end(&mut output.stderr)?;
    Ok((output, peak))
}

pub fn child_output(cmd: &mut Command, timeout: Duration) -> Result<Output> {
    Ok(capture(cmd, timeout, false)?.0)
}

fn clear_outputs(work: &Path) -> Result<()> {
    // Never let an incomplete output set borrow a tensor from the previous worker.
    for entry in fs::read_dir(work)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "outputs.json"
            || name
                .strip_prefix("out")
                .and_then(|s| s.strip_suffix(".bin"))
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

fn fallback(case: &V, side: &str) -> bool {
    side == "ort-cuda"
        || (matches!(side, "ort-metal" | "ort-vulkan" | "ort-d3d12")
            && matches!(
                case["study"].as_str(),
                Some("five" | "other" | "ultralytics")
            ))
}

fn startup_issue(side: &str, stderr: &str) -> Option<&'static str> {
    let markers: &[&str] = match side {
        "steelix-cuda" => &[
            "CUDA driver not found",
            "CUDA_ERROR_NO_DEVICE",
            "CUDA_ERROR_INSUFFICIENT_DRIVER",
            "Steelix requires a CUDA 12 or newer driver",
            "Steelix requires CUDA compute capability 7.5 or newer",
        ],
        "ort-cuda" => &[
            "CUDA driver version is insufficient for CUDA runtime version",
            "no CUDA-capable device is detected",
        ],
        "steelix-metal" | "steelix-vulkan" if stderr.contains("requesting a WGPU adapter") => {
            return Some(if side == "steelix-metal" {
                "Steelix could not acquire a Metal adapter"
            } else {
                "Steelix could not acquire a Vulkan adapter"
            });
        }
        _ => &[],
    };
    markers.iter().copied().find(|s| stderr.contains(s))
}

/// Only a recognized Hub broadcasting error can request a sequential retry.
fn failure(
    case: &V,
    side: &str,
    mode: &str,
    code: Option<i32>,
    stderr: &str,
    retry: bool,
) -> Result<String> {
    let end = stderr.char_indices().rev().nth(1799).map_or(0, |(p, _)| p);
    let detail = stderr[end..].trim();
    if code == Some(1) && mode == "verify" {
        if matches!(side, "ort-vulkan" | "ort-metal" | "ort-d3d12") {
            if stderr.contains("fallback to CPU EP has been explicitly disabled") {
                return Err(Unsupported("GPU-only unsupported".into()).into());
            }
            if stderr.contains("no input or output assigned to a GPU") {
                return Err(Unsupported("No input or output assigned to a GPU".into()).into());
            }
        }
        if side.starts_with("steelix-")
            && [
                "CUDA does not support ",
                "backend does not support data-dependent shapes",
                "unsupported dynamic CUDA operation ",
                "unsupported CUDA operation ",
                "unsupported CUDA loop operation ",
                "unsupported operator ",
                "tensor exceeds storage limit",
            ]
            .iter()
            .any(|marker| stderr.contains(marker))
        {
            return Err(Unsupported(detail.into()).into());
        }
        if case["study"] == "smoke"
            && let Some(reason) = startup_issue(side, stderr)
        {
            return Err(Unavailable(reason.into()).into());
        }
        if retry
            && side.starts_with("ort-")
            && case["study"] == "hub"
            && case["batch"].as_u64().unwrap_or_default() > 1
        {
            let broadcast = Regex::new(
                r#"(?:Attempting to broadcast an axis by a dimension other than 1\.|(?:left|right) operand cannot broadcast on dim )[^"\n\x1b]+"#,
            )?;
            if let Some(m) = broadcast.find(stderr) {
                return Ok(m.as_str().trim().to_owned());
            }
        }
    }
    let exit = code.map_or_else(|| "by signal".into(), |n| n.to_string());
    bail!("{side} {mode} exited {exit}: {detail}")
}

fn field<'a>(stderr: &'a str, prefix: &str) -> Result<&'a str> {
    let mut values = stderr
        .lines()
        .filter_map(|line| line.strip_prefix(prefix))
        .map(str::trim);
    let value = values
        .next()
        .with_context(|| format!("missing worker field {prefix}"))?;
    ensure!(
        !value.is_empty() && values.next().is_none(),
        "invalid worker field {prefix}"
    );
    Ok(value)
}

fn vulkan_device(data: &mut V, stderr: &str) -> Result<()> {
    let pattern = Regex::new(r#"Using "([^"]+)" with driver:"#)?;
    let names = pattern
        .captures_iter(stderr)
        .map(|row| row[1].to_owned())
        .collect::<std::collections::BTreeSet<_>>();
    ensure!(
        data["device"] == "Vulkan (verify loader)" && names.len() == 1,
        "Vulkan loader did not identify one ORT device: {names:?}"
    );
    data["device"] = json!(names.first());
    data["device_source"] = json!("Vulkan loader device creation");
    Ok(())
}

pub(crate) fn heap_counts(heap: &V, runs: usize) -> Result<()> {
    let controls = json!({"empty":[0,0,0], "rust":[1,1,1597], "crt":[2,2,2146],
        "process":[2,2,2146], "private":[2,2,2146]});
    ensure!(
        heap["collector"] == "MSVC AddressSanitizer"
            && heap["controls"] == controls
            && heap["runs"] == runs,
        "invalid Windows heap calibration"
    );
    let count = |k: &str| {
        heap[k]
            .as_u64()
            .with_context(|| format!("invalid heap counter {k}"))
    };
    let requests = count("requests")?;
    let bytes = count("bytes")?;
    ensure!(
        requests >= count("rust_requests")?
            && count("frees")? >= count("rust_frees")?
            && (requests != 0 || bytes == 0),
        "invalid Windows heap totals"
    );
    Ok(())
}

fn timing(data: &V, runs: usize) -> bool {
    let Some(samples) = data["latency_ns"].as_array() else {
        return false;
    };
    let Some(sum) = samples.iter().try_fold(0u64, |sum, s| {
        sum.checked_add(s.as_u64().filter(|n| *n > 0)?)
    }) else {
        return false;
    };
    runs > 0
        && samples.len() == runs
        && data["elapsed_ns"].as_u64().is_some_and(|n| n >= sum)
        && data["load_ns"]
            .as_u64()
            .is_some_and(|n| n > 0 && Some(n) <= data["load_first_ns"].as_u64())
}

fn device(side: &str, data: &V, hardware: &V, cpu_isa: &str) -> Result<()> {
    let name = data["device"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("missing device")?;
    if side == "steelix-cpu" {
        let isa = data["cpu_isa"]
            .as_str()
            .context("missing CPU instructions")?;
        ensure!(
            matches!(isa, "avx512" | "avx2" | "neon" | "generic")
                && (cpu_isa != "avx2" || isa == "avx2"),
            "unexpected Steelix CPU instructions {isa}"
        );
    }
    let matches = match side {
        "steelix-cpu" | "ort-cpu" => name == "CPU",
        "ort-cuda" => name == "CUDA device 0",
        "steelix-cuda" => hardware["cuda"]["name"]
            .as_str()
            .is_some_and(|gpu| name == format!("{gpu} (CUDA)")),
        "steelix-vulkan" => name.ends_with(" (Vulkan)") || name.ends_with(" (Vulkan HAL)"),
        "ort-metal" | "steelix-metal" => name.ends_with(" (Metal)"),
        "ort-vulkan" | "ort-d3d12" => name != "CPU" && name != "Vulkan (verify loader)",
        _ => false,
    };
    ensure!(matches, "unexpected {side} device {name}");
    Ok(())
}

pub fn validate(
    ctx: &Context,
    case: &V,
    side: &str,
    mode: &str,
    runs: usize,
    data: &V,
) -> Result<()> {
    device(side, data, ctx.hardware, &ctx.args.cpu_isa)?;
    ensure!(timing(data, runs), "invalid timing from {side}");
    let batch = case["batch"].as_u64().context("missing batch")?;
    let size = data["execution_batch"]
        .as_u64()
        .context("missing execution batch")?;
    ensure!(
        batch > 0 && size > 0 && batch.is_multiple_of(size),
        "invalid {side} batch size"
    );
    if side.starts_with("ort-") {
        ensure!(
            (size == batch || size == 1)
                && data["cpu_fallback_allowed"] == fallback(case, side)
                && data["ort_build"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("ORT Build Info:")),
            "invalid ONNX Runtime metadata"
        );
        if mode == "verify" && side != "ort-cpu" {
            trace::validate(data, side)?;
        }
    } else {
        ensure!(
            case["native"] == false || size == batch,
            "Steelix did not execute the requested batch jointly"
        );
    }
    if mode == "memory" {
        ensure!(data["memory"].is_object(), "missing memory pass");
    }
    if matches!(mode, "allocations" | "heap") {
        let counters = &data["allocation_counters"];
        for key in [
            "allocations",
            "deallocations",
            "reallocations",
            "bytes_allocated",
        ] {
            ensure!(counters[key].is_u64(), "invalid allocation counter {key}");
        }
        if mode == "heap" {
            let heap = &counters["heap"];
            let asan = ctx.args.asan.as_deref().context("missing heap collector")?;
            ensure!(
                heap["runtime_sha256"] == digest(asan)?,
                "unexpected heap collector"
            );
            heap_counts(heap, runs)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    ctx: &Context,
    case: &V,
    side: &str,
    mode: &str,
    runs: usize,
    warmup: usize,
    work: &Path,
    policy: &mut V,
    control: bool,
    shader: Option<&Path>,
) -> Result<V> {
    let (runtime, api) = side.split_once('-').context("invalid backend")?;
    let backend = if matches!(api, "cpu" | "cuda") {
        api
    } else {
        "wgpu"
    };
    let ort = runtime == "ort";
    let verify = mode == "verify";
    let probe = verify && case["study"] == "smoke" && backend != "cpu";
    let sequential = policy["sequential"] == true;
    let exe = binary(ctx.bundle, side, mode);
    let mut cmd = Command::new(&exe);
    child_env(
        &mut cmd,
        exe.parent().context("missing worker directory")?,
        side,
        &ctx.args.cpu_isa,
    )?;
    let worker_mode = match mode {
        "heap" => "allocations",
        "verify" => "timing",
        _ => mode,
    };
    cmd.current_dir(work)
        .arg(work)
        .arg(backend)
        .arg(ctx.args.threads.to_string())
        .arg(runs.to_string())
        .arg(worker_mode)
        .env("BENCH_WARMUP", warmup.to_string())
        .env(
            "__GL_SHADER_DISK_CACHE_PATH",
            shader.unwrap_or(&ctx.shaders),
        );
    if mode == "heap" {
        let folder = ctx
            .args
            .asan
            .as_deref()
            .and_then(Path::parent)
            .context("missing heap collector")?;
        prepend(&mut cmd, "PATH", &[folder.to_owned()])?;
        cmd.env("ASAN_OPTIONS", "malloc_context_size=1");
    }
    if verify {
        clear_outputs(work)?;
        cmd.env(
            "SAVE_OUTPUTS",
            if ort && case["study"] == "local" {
                "local-fp32"
            } else {
                "1"
            },
        );
    }
    if control {
        ensure!(side == "ort-cpu" && verify, "invalid optimizer control");
        cmd.env("ORT_CPU_NO_OPT", "1");
    }
    if ort && sequential {
        cmd.env("ORT_SEQUENTIAL", "1");
    }
    if ort && backend == "wgpu" {
        if api != "metal" {
            cmd.env("ORT_WEBGPU_API", api);
        }
        if cfg!(target_os = "linux") {
            cmd.env("VK_LOADER_DEBUG", "driver")
                .env("BENCH_VERIFY_VULKAN_LOADER", "1");
        }
        if fallback(case, side) {
            cmd.env("ORT_WEBGPU_DEFAULTS", "1");
        }
    }
    if ort && verify && backend != "cpu" {
        cmd.env("ORT_PROFILE_PATH", "trace");
    }
    let timeout = Duration::from_secs(if probe { 90 } else { 600 });
    let (output, peak) =
        capture(&mut cmd, timeout, mode == "memory").with_context(|| format!("{side} {mode}"))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let reason = failure(
            case,
            side,
            mode,
            output.status.code(),
            &stderr,
            !sequential && !control,
        )?;
        policy["sequential"] = json!(true);
        policy["native_error"] = json!(reason);
        return run(
            ctx, case, side, mode, runs, warmup, work, policy, control, shader,
        );
    }
    let mut data: V = serde_json::from_slice(&output.stdout)
        .with_context(|| format!("invalid JSON from {side} {mode}"))?;
    ensure!(data.is_object(), "invalid worker result from {side}");
    if let Some(bytes) = peak {
        data["memory"] = json!({"peak_rss_bytes": (bytes > 0).then_some(bytes), "method": "sampled_5ms",
            "peak_dedicated_vram_bytes": null});
    }
    if ort {
        if api == "metal" {
            data["device_source"] = json!("Dawn wgpuDeviceGetAdapterInfo");
        } else if cfg!(target_os = "linux") && backend == "wgpu" {
            vulkan_device(&mut data, &stderr)?;
        }
        let build = field(&stderr, "ORT Build Info:")?;
        data["ort_build"] = json!(format!("ORT Build Info: {build}"));
        data["execution_batch"] = if sequential {
            json!(1)
        } else {
            case["batch"].clone()
        };
        data["cpu_fallback_allowed"] = json!(fallback(case, side));
        if verify && backend != "cpu" {
            let name = Path::new(field(&stderr, "profile=")?)
                .file_name()
                .context("invalid trace path")?;
            trace::consume(&work.join(name), &mut data, side)?;
        }
    } else {
        data["execution_batch"] = json!(field(&stderr, "execution_batch=")?.parse::<u64>()?);
    }
    if mode == "heap" {
        let heap = data
            .get_mut("allocation_counters")
            .and_then(|a| a.get_mut("heap"))
            .and_then(V::as_object_mut)
            .context("missing Windows heap counters")?;
        let module = heap
            .remove("module")
            .context("missing Windows heap module")?;
        heap.insert(
            "runtime_sha256".into(),
            json!(digest(Path::new(
                module.as_str().context("invalid heap module")?
            ))?),
        );
        heap.insert("collector".into(), json!("MSVC AddressSanitizer"));
    }
    validate(ctx, case, side, mode, runs, &data)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_workers_and_environments() -> Result<()> {
        let bundle = Path::new("bench");
        let cuda = binary(bundle, "ort-cuda", "verify");
        assert_eq!(cuda.parent(), Some(bundle.join("cuda").as_path()));
        assert_eq!(cuda.file_stem().unwrap(), "ort-timing");
        let gpu = binary(bundle, "steelix-cuda", "heap");
        assert_eq!(gpu.parent(), Some(bundle.join("runners").as_path()));
        assert_eq!(gpu.file_stem().unwrap(), "steelix-heap");
        let dawn = binary(bundle, "ort-vulkan", "memory");
        assert_eq!(dawn.parent().unwrap().ends_with("dawn"), cfg!(windows));
        for side in ["steelix-cpu", "ort-cpu", "steelix-cuda", "ort-vulkan"] {
            let mut cmd = Command::new("example");
            child_env(&mut cmd, gpu.parent().unwrap(), side, "avx2")?;
            let vars = cmd.get_envs().collect::<std::collections::BTreeMap<_, _>>();
            let var = |k: &str| vars[std::ffi::OsStr::new(k)].and_then(|v| v.to_str());
            assert_eq!(
                var("STEELIX_BENCH_CPU_ISA"),
                (side == "steelix-cpu").then_some("avx2")
            );
            assert!(var("SAVE_OUTPUTS").is_none());
            assert!(var("ORT_CPU_NO_OPT").is_none());
            assert!(var("ORT_PROFILE_PATH").is_none());
            assert_eq!(var("WGPU_BACKEND").is_none(), side == "steelix-cuda");
        }
        Ok(())
    }

    #[test]
    fn probe_must_confirm_unavailability() {
        let case = json!({"study":"smoke"});
        for (side, message) in [
            ("steelix-cuda", "CUDA driver not found"),
            ("ort-cuda", "no CUDA-capable device is detected"),
            ("steelix-vulkan", "requesting a WGPU adapter"),
            ("steelix-metal", "requesting a WGPU adapter"),
        ] {
            let result =
                |case, mode, code| failure(case, side, mode, code, message, false).unwrap_err();
            assert!(result(&case, "verify", Some(1)).is::<Unavailable>());
            assert!(!result(&case, "verify", None).is::<Unavailable>());
            assert!(!result(&case, "verify", Some(101)).is::<Unavailable>());
            assert!(!result(&case, "timing", Some(1)).is::<Unavailable>());
            assert!(!result(&json!({"study":"hub"}), "verify", Some(1)).is::<Unavailable>());
        }
        for (message, unsupported) in [
            ("CUDA_ERROR_OUT_OF_MEMORY", false),
            ("unsupported CUDA operation Test", true),
        ] {
            let error =
                failure(&case, "steelix-cuda", "verify", Some(1), message, false).unwrap_err();
            assert_eq!(error.is::<Unsupported>(), unsupported);
            assert!(!error.is::<Unavailable>());
        }
    }

    #[test]
    fn only_retry_a_known_hub_error_once() {
        let case = json!({"study":"hub","batch":4});
        let message = "error: left operand cannot broadcast on dim 5\nmore context";
        assert_eq!(
            failure(&case, "ort-cpu", "verify", Some(1), message, true).unwrap(),
            "left operand cannot broadcast on dim 5"
        );
        assert!(failure(&case, "ort-cpu", "verify", Some(1), message, false).is_err());
        assert!(failure(&case, "ort-cpu", "timing", Some(1), message, true).is_err());
        assert!(failure(&case, "steelix-cpu", "verify", Some(1), message, true).is_err());
        assert!(failure(&case, "ort-cpu", "verify", Some(1), "matmul failed", true).is_err());
    }

    #[test]
    fn stale_tensors_cannot_pass_verification() -> Result<()> {
        let work = tempfile::tempdir()?;
        for name in ["outputs.json", "out0.bin", "out11.bin", "input.bin"] {
            fs::write(work.path().join(name), [])?;
        }
        clear_outputs(work.path())?;
        assert!(work.path().join("input.bin").is_file());
        assert_eq!(fs::read_dir(work.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn device_and_timing_checks() -> Result<()> {
        let hw = json!({"cuda":{"name":"RTX"}});
        device("steelix-cuda", &json!({"device":"RTX (CUDA)"}), &hw, "auto")?;
        assert!(device("ort-cuda", &json!({"device":"CUDA device 1"}), &hw, "auto").is_err());
        assert!(
            device(
                "steelix-cpu",
                &json!({"device":"CPU","cpu_isa":"avx512"}),
                &hw,
                "avx2"
            )
            .is_err()
        );
        let mut row = json!({"device":"Vulkan (verify loader)","latency_ns":[2,3],"load_ns":1,
            "load_first_ns":2,"elapsed_ns":5});
        vulkan_device(&mut row, "Using \"Card\" with driver: Test")?;
        assert_eq!(row["device"], "Card");
        assert!(timing(&row, 2));
        assert!(!timing(&row, 3));
        row["elapsed_ns"] = json!(4);
        assert!(!timing(&row, 2));
        row["latency_ns"] = json!([u64::MAX, 1]);
        assert!(!timing(&row, 2));
        Ok(())
    }

    #[test]
    fn calibrated_heap_and_rust_counts() {
        let mut heap = json!({"collector":"MSVC AddressSanitizer","runs":2,
            "requests":3,"frees":2,"bytes":4096,"rust_requests":2,"rust_frees":2,
            "controls":{"empty":[0,0,0],"rust":[1,1,1597],"crt":[2,2,2146],
                "process":[2,2,2146],"private":[2,2,2146]}});
        assert!(heap_counts(&heap, 2).is_ok());
        assert!(heap_counts(&heap, 3).is_err());
        heap["rust_requests"] = json!(4);
        assert!(heap_counts(&heap, 2).is_err());
        heap["rust_requests"] = json!(2);
        heap["controls"]["process"] = json!([0, 0, 0]);
        assert!(heap_counts(&heap, 2).is_err());
    }

    #[test]
    fn capture_child() {
        match env::var("STEELIX_TEST_CAPTURE").as_deref() {
            Ok("sleep") => std::thread::sleep(Duration::from_secs(30)),
            Ok("write") => {
                println!("worker stdout");
                eprintln!("worker stderr");
            }
            _ => {}
        }
    }

    #[test]
    fn capture_and_reap_worker() -> Result<()> {
        let mut cmd = Command::new(env::current_exe()?);
        cmd.args(["--exact", "worker::tests::capture_child", "--nocapture"]);
        cmd.env("STEELIX_TEST_CAPTURE", "write");
        let output = child_output(&mut cmd, Duration::from_secs(10))?;
        assert!(output.status.success());
        assert!(String::from_utf8_lossy(&output.stdout).contains("worker stdout"));
        assert!(String::from_utf8_lossy(&output.stderr).contains("worker stderr"));
        cmd.env("STEELIX_TEST_CAPTURE", "sleep");
        let error = child_output(&mut cmd, Duration::from_millis(100)).unwrap_err();
        assert!(error.to_string().contains("timed out"));
        Ok(())
    }
}
