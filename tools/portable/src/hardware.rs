//! Collect stable resume identity. Only the probe subprocess loads GPU drivers.
use crate::{Unavailable, V, graphics};
use anyhow::{Result, anyhow, bail, ensure};
use hmac::{Hmac, Mac};
use serde_json::json;
use sha2::Sha256;
use std::{
    env, fs,
    io::{ErrorKind, Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};
use sysinfo::{CpuRefreshKind, System};
use wait_timeout::ChildExt;

const KEY_ERROR: &str = "Cannot verify benchmark host. Check the per-user steelix-bench installation key and permissions.";

fn state_path() -> Result<PathBuf> {
    let home = || env::home_dir().ok_or_else(|| anyhow!(KEY_ERROR));
    #[cfg(windows)]
    let path = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|root| root.is_absolute())
        .unwrap_or(home()?.join("AppData/Local"))
        .join("steelix-bench-state");
    #[cfg(target_os = "linux")]
    let path = env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|root| root.is_absolute())
        .unwrap_or(home()?.join(".local/state"))
        .join("steelix-bench");
    #[cfg(target_os = "macos")]
    let path = home()?.join("Library/Application Support/steelix-bench");
    Ok(path.join("install.key"))
}

fn install_key(path: &Path) -> Result<[u8; 32]> {
    if !path.try_exists()? {
        let parent = path.parent().ok_or_else(|| anyhow!(KEY_ERROR))?;
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir.mode(0o700);
        }
        dir.recursive(true).create(parent)?;
        let mut key = [0; 32];
        getrandom::fill(&mut key).map_err(|_| anyhow!(KEY_ERROR))?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.write_all(&key)?;
        tmp.as_file().sync_all()?;
        // A racing process either sees a complete file or publishes its own key.
        if let Err(e) = tmp.persist_noclobber(path)
            && e.error.kind() != ErrorKind::AlreadyExists
        {
            return Err(e.error.into());
        }
    }
    let mut key = [0; 32];
    let mut f = fs::File::open(path)?;
    f.read_exact(&mut key)?;
    ensure!(f.read(&mut [0])? == 0, KEY_ERROR);
    Ok(key)
}

fn private_id(path: &Path, label: &[u8], raw: &[u8]) -> Result<String> {
    let key = install_key(path).map_err(|_| anyhow!(KEY_ERROR))?;
    let mut mac = Hmac::<Sha256>::new_from_slice(&key).map_err(|_| anyhow!(KEY_ERROR))?;
    mac.update(label);
    mac.update(raw);
    Ok(hex::encode(mac.finalize().into_bytes()))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn driver(windows: &str, linux: &str) -> Result<libloading::Library> {
    let name = if cfg!(windows) { windows } else { linux };
    #[cfg(windows)]
    let loaded = {
        use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library};
        // SAFETY: callers supply constant driver names. Ignore the working directory and PATH.
        unsafe { Library::load_with_flags(name, LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map(libloading::Library::from)
    };
    #[cfg(target_os = "linux")]
    // SAFETY: only called in the isolated probe, using the GPU driver's system soname.
    let loaded = unsafe { libloading::Library::new(name) };
    loaded.map_err(|e| {
        #[cfg(windows)]
        let missing = std::error::Error::source(&e)
            .and_then(|e| e.downcast_ref::<std::io::Error>())
            .is_some_and(|e| matches!(e.raw_os_error(), Some(2 | 126)));
        #[cfg(target_os = "linux")]
        let missing = e.to_string()
            == format!("{name}: cannot open shared object file: No such file or directory");
        if missing {
            Unavailable(format!("{name} not found")).into()
        } else {
            anyhow!("cannot load {name}")
        }
    })
}

#[cfg(not(target_os = "macos"))]
fn check_cuda(name: &str, status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let reason = format!("{name} failed ({status})");
    if matches!(name, "cuInit" | "cuDeviceGet") && matches!(status, 35 | 100 | 101 | 803) {
        return Err(Unavailable(reason).into());
    }
    bail!(reason)
}

#[cfg(not(target_os = "macos"))]
fn cuda() -> Result<V> {
    let lib = driver("nvcuda.dll", "libcuda.so.1")?;
    macro_rules! call {
        ($name:literal, ($($ty:ty),*), $($arg:expr),*) => {{
            // SAFETY: types below mirror the CUDA driver ABI. All out-parameters are
            // backed by initialized storage, and the library outlives each symbol.
            let f = unsafe { lib.get::<unsafe extern "system" fn($($ty),*) -> i32>($name.as_bytes()) }
                .map_err(|_| anyhow!(concat!("missing CUDA driver symbol ", $name)))?;
            check_cuda($name, unsafe { f($($arg),*) })?;
        }};
    }
    let (mut device, mut version, mut major, mut minor) = (0, 0, 0, 0);
    let mut name = [0u8; 256];
    let mut bus = [0u8; 32];
    let mut uuid = [0u8; 16];
    call!("cuInit", (u32), 0);
    call!("cuDeviceGet", (*mut i32, i32), &mut device, 0);
    call!(
        "cuDeviceGetName",
        (*mut u8, i32, i32),
        name.as_mut_ptr(),
        name.len() as i32,
        device
    );
    call!("cuDriverGetVersion", (*mut i32), &mut version);
    call!(
        "cuDeviceGetAttribute",
        (*mut i32, i32, i32),
        &mut major,
        75,
        device
    );
    call!(
        "cuDeviceGetAttribute",
        (*mut i32, i32, i32),
        &mut minor,
        76,
        device
    );
    call!(
        "cuDeviceGetPCIBusId",
        (*mut u8, i32, i32),
        bus.as_mut_ptr(),
        bus.len() as i32,
        device
    );
    ensure!(
        bus[0] != 0,
        "cannot identify the PCI location of CUDA device 0"
    );
    // UUID v2 identifies logical partitions even when they share the same PCI address.
    call!(
        "cuDeviceGetUuid_v2",
        (*mut u8, i32),
        uuid.as_mut_ptr(),
        device
    );
    ensure!(
        uuid != [0; 16],
        "cannot distinguish CUDA device 0 from other partitions"
    );
    let text = |b: &[u8]| {
        String::from_utf8_lossy(b.split(|&v| v == 0).next().unwrap_or_default()).into_owned()
    };
    Ok(json!({
        "name":text(&name), "type":"discrete", "ordinal":0, "driver_api":version,
        "logical_device_id":private_id(&state_path()?, b"cuda:", &uuid)?,
        "compute_capability":[major,minor], "pci_bus_id":text(&bus)
    }))
}

/// This entry point runs before argument parsing, cache locking or payload extraction.
pub fn probe_main(name: &str) -> Result<()> {
    let result = match name {
        #[cfg(not(target_os = "macos"))]
        "cuda" => cuda(),
        "vulkan" => graphics::vulkan(),
        "metal" => graphics::metal(),
        _ => bail!("unknown hardware probe"),
    };
    let reply = match result {
        Ok(v) => json!({"result":v}),
        Err(e) => json!({"error":e.to_string(), "unavailable":e.is::<Unavailable>()}),
    };
    println!("{reply}");
    Ok(())
}

fn decode(name: &str, bytes: &[u8]) -> Result<V> {
    let reply: V =
        serde_json::from_slice(bytes).map_err(|_| anyhow!("invalid inventory probe response"))?;
    if let Some(reason) = reply["error"].as_str() {
        if reply["unavailable"] == true {
            return Err(Unavailable(reason.to_owned()).into());
        }
        bail!("{reason}");
    }
    let result = &reply["result"];
    let has = |v: &V, key: &str| v[key].as_str().is_some_and(|s| !s.trim().is_empty());
    let valid = if name == "cuda" {
        has(result, "name")
            && has(result, "pci_bus_id")
            && result["logical_device_id"]
                .as_str()
                .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            && result["type"] == "discrete"
            && result["ordinal"] == 0
            && result["driver_api"].as_u64().is_some_and(|v| v > 0)
            && result["compute_capability"]
                .as_array()
                .is_some_and(|v| v.len() == 2 && v.iter().all(V::is_u64))
    } else {
        result
            .as_array()
            .is_some_and(|v| v.iter().all(|a| has(a, "name") && has(a, "type")))
    };
    ensure!(valid, "invalid inventory probe response");
    Ok(result.clone())
}

fn probe(name: &str) -> Result<V> {
    // A scratch file avoids blocking a worker on a full stdout pipe. Never echo
    // driver stderr or malformed output into the user's report.
    let mut stdout = tempfile::tempfile()?;
    let mut child = Command::new(env::current_exe()?)
        .args(["--_probe", name])
        .stdin(Stdio::null())
        .stdout(stdout.try_clone()?)
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| anyhow!("cannot start inventory probe"))?;
    let status = match child.wait_timeout(Duration::from_secs(20)) {
        Ok(Some(status)) => status,
        other => {
            let _ = child.kill();
            let _ = child.wait();
            if other.is_err() {
                bail!("cannot wait for inventory probe")
            }
            bail!("inventory probe timed out after 20 seconds")
        }
    };
    ensure!(
        status.success(),
        "inventory probe exited with code {}",
        status.code().unwrap_or(-1)
    );
    stdout.rewind()?;
    let mut raw = vec![];
    stdout.take(1 << 20).read_to_end(&mut raw)?;
    decode(name, &raw)
}

fn inventory(data: &mut V, api: &str, response: Result<V>) {
    match response {
        Ok(devices) => data[if api == "CUDA" { "cuda" } else { "adapters" }] = devices,
        Err(e) => {
            data["warnings"]
                .as_array_mut()
                .unwrap()
                .push(json!(format!("{api} unavailable: {e}")));
            if !e.is::<Unavailable>() {
                data["probe_errors"][api.to_ascii_lowercase()] = json!(e.to_string());
            }
        }
    }
}

#[cfg(windows)]
fn platform(data: &mut V) -> Result<()> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    use winreg::{RegKey, enums::HKEY_LOCAL_MACHINE};
    let (mut mask, mut system) = (0usize, 0usize);
    // SAFETY: pseudo-handle for this process and two live output pointers.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut mask, &mut system) } != 0
        && mask != 0
    {
        let cores: Vec<_> = (0..usize::BITS)
            .filter(|i| mask & (1usize << i) != 0)
            .collect();
        data["available_cpus"] = json!(cores.len());
        data["cpu_affinity"] = json!(cores);
    }
    let local = RegKey::predef(HKEY_LOCAL_MACHINE);
    let os = local.open_subkey(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion")?;
    let major: u32 = os.get_value("CurrentMajorVersionNumber")?;
    let minor: u32 = os.get_value("CurrentMinorVersionNumber")?;
    let build: String = os.get_value("CurrentBuildNumber")?;
    data["os_version"] = json!(format!("{major}.{minor}.{build}"));
    let cpu = local.open_subkey(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")?;
    data["cpu"] = json!(cpu.get_value::<String, _>("ProcessorNameString")?.trim());
    let adapters = local.open_subkey(
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
    )?;
    let mut keys: Vec<_> = adapters
        .enum_keys()
        .flatten()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .collect();
    keys.sort();
    for sub in keys {
        if let Ok(key) = adapters.open_subkey(sub)
            && let (Ok(name), Ok(version)) = (
                key.get_value::<String, _>("DriverDesc"),
                key.get_value::<String, _>("DriverVersion"),
            )
        {
            data["display_drivers"]
                .as_array_mut()
                .unwrap()
                .push(json!({"DriverDesc":name,"DriverVersion":version}));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn platform(data: &mut V) -> Result<()> {
    data["distribution"] = json!(System::long_os_version());
    if let Ok(status) = fs::read_to_string("/proc/self/status")
        && let Some(mask) = status
            .lines()
            .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
    {
        let mut cores = Vec::new();
        for item in mask.trim().split(',') {
            let (a, b) = item.split_once('-').unwrap_or((item, item));
            cores.extend(a.parse::<usize>()?..=b.parse::<usize>()?);
        }
        data["available_cpus"] = json!(cores.len());
        data["cpu_affinity"] = json!(cores);
    }
    let mut versions = std::collections::BTreeMap::new();
    if let Ok(cards) = fs::read_dir("/sys/class/drm") {
        for card in cards.flatten() {
            if !card
                .file_name()
                .to_string_lossy()
                .strip_prefix("card")
                .is_some_and(|suffix| suffix.bytes().all(|c| c.is_ascii_digit()))
            {
                continue;
            }
            let Ok(path) = card.path().join("device/driver").canonicalize() else {
                continue;
            };
            if let Some(module) = path.file_name().and_then(|s| s.to_str()) {
                let version = fs::read_to_string(path.join("module/version"))
                    .unwrap_or_else(|_| System::kernel_version().unwrap_or_default());
                versions.insert(module.to_owned(), version.trim().to_owned());
            }
        }
    }
    // A machine used only for CUDA computing may not expose an NVIDIA DRM card.
    if let Ok(version) = fs::read_to_string("/sys/module/nvidia/version") {
        versions.insert("nvidia".into(), version.trim().to_owned());
    }
    for (module, version) in versions {
        data["display_drivers"]
            .as_array_mut()
            .unwrap()
            .push(json!({"module":module,"version":version}));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn platform(data: &mut V) -> Result<()> {
    data["display_drivers"] = json!([{"api":"Metal","os_build":System::kernel_version()}]);
    Ok(())
}

pub fn snapshot() -> Result<V> {
    let machine = System::host_name()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!(KEY_ERROR))?;
    let host = private_id(&state_path()?, b"host:", machine.as_bytes())?;
    let mut system = System::new();
    system.refresh_memory();
    system.refresh_cpu_list(CpuRefreshKind::nothing());
    let os = if cfg!(windows) {
        "Windows"
    } else if cfg!(target_os = "macos") {
        "macOS"
    } else {
        "Linux"
    };
    let mut data = json!({
        "host_id":host,"os":os,"os_version":System::os_version(),"architecture":env::consts::ARCH,
        "platform":System::long_os_version(),"kernel":System::kernel_version(),
        "cpu":system.cpus().first().map(|c| c.brand().trim()),
        "physical_cores":System::physical_core_count(), "logical_cpus":system.cpus().len(),
        "available_cpus":std::thread::available_parallelism().ok().map(|n| n.get()),
        "ram_bytes":system.total_memory(),"adapters":[],"display_drivers":[],"warnings":[]
    });
    if platform(&mut data).is_err() {
        data["warnings"]
            .as_array_mut()
            .unwrap()
            .push(json!("Incomplete platform inventory"));
    }
    #[cfg(target_os = "macos")]
    inventory(&mut data, "Metal", probe("metal"));
    #[cfg(not(target_os = "macos"))]
    {
        inventory(&mut data, "CUDA", probe("cuda"));
        inventory(&mut data, "Vulkan", probe("vulkan"));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identities_use_one_stable_key_and_separate_host_and_device() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("private/install.key");
        let ids = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..6)
                .map(|_| scope.spawn(|| private_id(&path, b"host:", b"node")))
                .collect();
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        assert!(ids.iter().all(|id| id == &ids[0] && id.len() == 64));
        assert_eq!(fs::metadata(&path)?.len(), 32);
        assert_ne!(ids[0], private_id(&path, b"cuda:", b"node")?);
        assert_ne!(ids[0], private_id(&path, b"host:", b"another")?);
        fs::write(&path, b"damaged")?;
        assert_eq!(
            private_id(&path, b"host:", b"node")
                .unwrap_err()
                .to_string(),
            KEY_ERROR
        );
        assert_eq!(fs::read(path)?, b"damaged");
        Ok(())
    }

    #[test]
    fn only_a_known_absence_is_skippable() {
        let mut data = json!({"warnings":[]});
        inventory(
            &mut data,
            "CUDA",
            decode("cuda", br#"{"error":"missing","unavailable":true}"#),
        );
        assert_eq!(data["warnings"][0], "CUDA unavailable: missing");
        assert!(data.get("probe_errors").is_none());
        inventory(&mut data, "Vulkan", decode("vulkan", b"private path"));
        assert_eq!(
            data["probe_errors"]["vulkan"],
            "invalid inventory probe response"
        );
        assert!(!data.to_string().contains("private"));
        #[cfg(not(target_os = "macos"))]
        {
            assert!(check_cuda("cuInit", 100).unwrap_err().is::<Unavailable>());
            assert!(
                !check_cuda("cuDeviceGetUuid_v2", 100)
                    .unwrap_err()
                    .is::<Unavailable>()
            );
            assert!(!check_cuda("cuInit", 999).unwrap_err().is::<Unavailable>());
        }
    }

    #[test]
    fn check_cuda_partition_identity() {
        let mut reply = json!({"result":{"name":"GPU","type":"discrete","ordinal":0,
            "driver_api":12000,"logical_device_id":"a".repeat(64),"compute_capability":[8,0],
            "pci_bus_id":"0000:03:00.0"}});
        assert!(decode("cuda", reply.to_string().as_bytes()).is_ok());
        for key in [
            "name",
            "logical_device_id",
            "pci_bus_id",
            "compute_capability",
            "driver_api",
        ] {
            let value = reply["result"][key].take();
            assert!(decode("cuda", reply.to_string().as_bytes()).is_err());
            reply["result"][key] = value;
        }
    }
}
