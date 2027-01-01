#[cfg(feature = "ort-webgpu")]
use ort::ep::{WebGPU, webgpu::DawnBackendType};
use ort::{
    session::{Session, SessionInputValue},
    value::TensorRef,
};
use std::{hint::black_box, time::Instant};
use steelix_benchmark::{Backend, Case, Input, Result, Values, check_order};

fn feeds<'a, 'b>(
    input: &'a [Input],
    views: &'b mut Vec<SessionInputValue<'a>>,
    sample: usize,
    count: usize,
) -> Result<&'b [SessionInputValue<'a>]> {
    fn part<T>(v: &[T], i: usize, n: usize) -> &[T] {
        let len = v.len() / n;
        &v[i * len..(i + 1) * len]
    }
    views.clear();
    for x in input {
        let dims = x.shape.as_slice();
        views.push(match &x.values {
            Values::Float(v) => TensorRef::from_array_view((dims, part(v, sample, count)))?.into(),
            Values::Int32(v) => TensorRef::from_array_view((dims, part(v, sample, count)))?.into(),
            Values::Int64(v) => TensorRef::from_array_view((dims, part(v, sample, count)))?.into(),
            Values::Bool(v) => TensorRef::from_array_view((dims, part(v, sample, count)))?.into(),
        });
    }
    Ok(views)
}

// Inspect the devices assigned to the graph boundaries.
#[cfg(all(feature = "ort-webgpu", not(target_os = "macos")))]
fn gpu_name(session: &Session) -> Result<String> {
    use ort::{AsPointer, sys::OrtHardwareDeviceType};
    use std::{ffi::CStr, ptr};
    let api = ort::api();
    let outputs = session.outputs().len();
    let inputs = session.inputs().len();
    let mut devices = vec![ptr::null(); outputs + inputs];
    // SAFETY: the slices have space for each port. All returned pointers
    // are borrowed from the live session and checked before dereferencing.
    unsafe {
        ort::Error::result_from_status((api.SessionGetEpDeviceForOutputs)(
            session.ptr(),
            devices.as_mut_ptr(),
            outputs,
        ))?;
        ort::Error::result_from_status((api.SessionGetEpDeviceForInputs)(
            session.ptr(),
            devices[outputs..].as_mut_ptr(),
            inputs,
        ))?;
        let mut names = Vec::new();
        for device in devices {
            if device.is_null() {
                return Err("missing graph device".into());
            }
            let hw = (api.EpDevice_Device)(device);
            if hw.is_null() {
                return Err("missing hardware device".into());
            }
            if (api.HardwareDevice_Type)(hw) != OrtHardwareDeviceType::OrtHardwareDeviceType_GPU {
                continue;
            }
            // Linux ORT can omit Description. The portable supervisor checks the
            // Vulkan loader's actual device creation in this same process.
            if cfg!(target_os = "linux") && std::env::var_os("BENCH_VERIFY_VULKAN_LOADER").is_some()
            {
                names.push("Vulkan (verify loader)".to_owned());
                continue;
            }
            let metadata = (api.HardwareDevice_Metadata)(hw);
            if metadata.is_null() {
                return Err("missing GPU metadata".into());
            }
            let description = (api.GetKeyValue)(metadata, c"Description".as_ptr());
            if description.is_null() {
                return Err("missing GPU description".into());
            }
            names.push(
                CStr::from_ptr(description)
                    .to_string_lossy()
                    .trim()
                    .to_owned(),
            );
        }
        if names.is_empty() {
            return Err("no input or output assigned to a GPU".into());
        }
        names.sort();
        names.dedup();
        Ok(names.join(", "))
    }
}

// On Apple Silicon ORT chooses Dawn's backend automatically. Read the actual
// device of the live session after timing instead of assuming it chose Metal.
#[cfg(all(feature = "ort-webgpu", target_os = "macos"))]
fn gpu_name(_session: &Session) -> Result<String> {
    use std::ffi::c_void;

    // Pinned ABI: ORT 1.31.0 webgpu_context.cc and Dawn v20260916.214021
    // webgpu.h. Recheck both declarations when upgrading the worker.
    #[repr(C)]
    #[derive(Default)]
    struct StringView {
        data: *const u8,
        length: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct AdapterInfo {
        next: *mut c_void,
        vendor: StringView,
        architecture: StringView,
        device: StringView,
        description: StringView,
        backend: u32,
        adapter: u32,
        vendor_id: u32,
        device_id: u32,
        subgroup_min_size: u32,
        subgroup_max_size: u32,
    }

    unsafe extern "C" {
        #[link_name = "_ZN11onnxruntime6webgpu9GetDeviceEi"]
        fn ort_webgpu_device(context: i32) -> *mut c_void;
        fn wgpuDeviceGetAdapterInfo(device: *mut c_void, info: *mut AdapterInfo) -> u32;
        fn wgpuAdapterInfoFreeMembers(info: AdapterInfo);
    }

    let mut info = AdapterInfo::default();
    // SAFETY: this worker owns one live WebGPU session using ORT's default
    // context 0. Dawn owns the returned strings until FreeMembers below.
    unsafe {
        let device = ort_webgpu_device(0);
        if device.is_null() || wgpuDeviceGetAdapterInfo(device, &mut info) != 1 {
            return Err("cannot inspect ORT WebGPU device".into());
        }
        let name = if info.backend == 5 // WGPUBackendType_Metal
            && !info.device.data.is_null()
            && (1..=4096).contains(&info.device.length)
        {
            let bytes = std::slice::from_raw_parts(info.device.data, info.device.length);
            Some(String::from_utf8_lossy(bytes).into_owned())
        } else {
            None
        };
        wgpuAdapterInfoFreeMembers(info);
        Ok(format!(
            "{} (Metal)",
            name.ok_or("expected a named Metal adapter")?
        ))
    }
}

#[cfg(feature = "allocations")]
fn arena_counters(session: &Session, backend: Backend) -> impl Fn() -> serde_json::Value + use<> {
    use ort::{
        AsPointer,
        memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    };
    use std::{ffi::CStr, ptr};

    fn allocator(session: &Session, device: AllocationDevice) -> Option<Allocator> {
        let info = MemoryInfo::new(device, 0, AllocatorType::Arena, MemoryType::Default).ok()?;
        Allocator::new(session, info).ok()
    }
    fn stats(allocator: &Allocator) -> Option<serde_json::Value> {
        let api = ort::api();
        let mut pairs = ptr::null_mut();
        // SAFETY: allocator belongs to the live session. ORT owns the returned
        // strings until ReleaseKeyValuePairs. Copy each string before release.
        unsafe {
            ort::Error::result_from_status((api.AllocatorGetStats)(allocator.ptr(), &mut pairs))
                .ok()?;
            if pairs.is_null() {
                return None;
            }
            let (mut keys, mut values, mut len) = (ptr::null(), ptr::null(), 0);
            (api.GetKeyValuePairs)(pairs, &mut keys, &mut values, &mut len);
            let mut stats = serde_json::Map::new();
            for i in 0..len {
                let key = CStr::from_ptr(*keys.add(i)).to_string_lossy().into_owned();
                let val = CStr::from_ptr(*values.add(i))
                    .to_string_lossy()
                    .into_owned();
                stats.insert(key, val.into());
            }
            (api.ReleaseKeyValuePairs)(pairs);
            Some(stats.into())
        }
    }
    let cpu = allocator(session, AllocationDevice::CPU);
    let (key, device) = match backend {
        Backend::Cpu => ("webgpu", None),
        Backend::Wgpu => (
            "webgpu",
            allocator(session, AllocationDevice::WEBGPU_BUFFER),
        ),
        Backend::Cuda => ("cuda", allocator(session, AllocationDevice::CUDA)),
    };
    move || serde_json::json!({"cpu":cpu.as_ref().and_then(stats), (key):device.as_ref().and_then(stats)})
}
fn main() -> Result<()> {
    let (mut case, mut input) = Case::read(
        #[cfg(msvc_heap)]
        // SAFETY: first action on the main thread, before starting workers.
        unsafe {
            steelix_benchmark::heap::install()?
        },
    )?;
    let mut views = Vec::with_capacity(input.len());
    let sequential = std::env::var_os("ORT_SEQUENTIAL").is_some();
    let mut count = 1;
    if sequential {
        count = *input[0].shape.first().ok_or("expected batched inputs")?;
        if count == 0 || !input.iter().all(|i| i.shape.first() == Some(&count)) {
            return Err("inconsistent batch".into());
        }
        for i in &mut input {
            i.shape[0] = 1;
        }
    }
    let profile = std::env::var_os("ORT_PROFILE_PATH");
    let baseline = std::env::var_os("ORT_CPU_NO_OPT").is_some();
    if (profile.is_some() || baseline) && std::env::var_os("SAVE_OUTPUTS").is_none() {
        return Err("profiling and optimizer controls require the accuracy pass".into());
    }
    #[cfg(feature = "ort-webgpu")]
    let api = match std::env::var("ORT_WEBGPU_API").as_deref() {
        Err(_) => None,
        Ok("vulkan") => Some(DawnBackendType::Vulkan),
        Ok("d3d12") => Some(DawnBackendType::D3D12),
        _ => return Err("expected vulkan or d3d12".into()),
    };
    let start = Instant::now();
    let env = ort::init().build()?;
    let mut builder = Session::builder(&env)?.with_intra_threads(case.threads)?;
    match case.backend {
        Backend::Cpu => {}
        #[cfg(feature = "ort-webgpu")]
        Backend::Wgpu => {
            let mut provider = WebGPU::default();
            if let Some(api) = api {
                provider = provider.with_dawn_backend_type(api);
            }
            builder = builder.with_execution_providers([provider.build().error_on_failure()])?;
            if std::env::var_os("ORT_WEBGPU_DEFAULTS").is_none() {
                builder = builder.with_disable_cpu_fallback()?;
            }
        }
        #[cfg(not(feature = "ort-webgpu"))]
        Backend::Wgpu => return Err("WebGPU requires the default ORT build".into()),
        #[cfg(feature = "ort-cuda")]
        Backend::Cuda => {
            // Like selecting CUDAExecutionProvider with an empty options map.
            // A separate trace checks placement without affecting the timings.
            let provider = ort::ep::CUDA::default();
            builder = builder.with_execution_providers([provider.build().error_on_failure()])?;
        }
        #[cfg(not(feature = "ort-cuda"))]
        Backend::Cuda => {
            return Err("CUDA requires --no-default-features --features ort-cuda".into());
        }
    }
    if baseline {
        if case.backend != Backend::Cpu {
            return Err("optimizer control requires CPU".into());
        }
        builder = builder
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Disable)?;
    }
    if let Some(path) = &profile {
        builder = builder.with_profiling(path)?;
    }
    let mut session = builder.commit_from_file(case.dir.join("model.onnx"))?;
    check_order(&input, session.inputs().iter().map(|input| input.name()))?;
    let load_ns = start.elapsed().as_nanos();
    #[cfg(feature = "allocations")]
    let counters = arena_counters(&session, case.backend);
    #[cfg(not(feature = "allocations"))]
    let counters = || serde_json::Value::Null;
    let measurement = case.measure(
        start,
        load_ns,
        || {
            for sample in 0..count {
                let out = session.run(feeds(&input, &mut views, sample, count)?)?;
                black_box(&out);
            }
            Ok(())
        },
        counters,
    )?;
    if profile.is_some() {
        eprintln!("profile={}", session.end_profiling()?);
    }
    let device = match case.backend {
        Backend::Cpu => "CPU".to_string(),
        #[cfg(feature = "ort-webgpu")]
        Backend::Wgpu => gpu_name(&session)?,
        #[cfg(feature = "ort-cuda")]
        Backend::Cuda => {
            let mut id = -1;
            // SAFETY: ORT writes one integer during this call.
            unsafe {
                ort::Error::result_from_status((ort::api().GetCurrentGpuDeviceId)(&mut id))?;
            }
            if id != 0 {
                return Err("unexpected CUDA device".into());
            }
            format!("CUDA device {id}")
        }
        #[cfg(not(all(feature = "ort-webgpu", feature = "ort-cuda")))]
        _ => unreachable!("unsupported backend rejected before session creation"),
    };
    measurement.print(&device);
    eprintln!("{}", ort::info());
    if let Some(output_mode) = std::env::var_os("SAVE_OUTPUTS") {
        // Repeat the measured workload after all timers and counters stop.
        // Keep every sample in order, even when ORT runs them one at a time.
        let mut metadata: Vec<(String, Vec<i64>)> = Vec::new();
        let mut outputs = vec![Vec::new(); session.outputs().len()];
        for sample in 0..count {
            let out = session.run(feeds(&input, &mut views, sample, count)?)?;
            for (i, (name, t)) in out.iter().enumerate() {
                // Save labels and masks in the same float storage that Steelix
                // exposes. Reject lossy integer conversions after timing.
                use ort::value::TensorElementType;
                if output_mode == "local-fp32"
                    && t.dtype().tensor_type() != Some(TensorElementType::Float32)
                {
                    return Err(format!("local ONNX output {name} must be float32").into());
                }
                let dims = match t.dtype().tensor_type() {
                    Some(TensorElementType::Int64) => {
                        let (dims, labels) = t.try_extract_tensor::<i64>()?;
                        for &value in labels {
                            let f = value as f32;
                            if f as i128 != i128::from(value) {
                                return Err(
                                    "integer output cannot be saved losslessly as f32".into()
                                );
                            }
                            outputs[i].push(f);
                        }
                        dims
                    }
                    Some(TensorElementType::Uint8) => {
                        let (dims, mask) = t.try_extract_tensor::<u8>()?;
                        outputs[i].extend(mask.iter().map(|&v| f32::from(v)));
                        dims
                    }
                    Some(TensorElementType::Bool) => {
                        let (dims, mask) = t.try_extract_tensor::<bool>()?;
                        outputs[i].extend(mask.iter().map(|&v| u8::from(v) as f32));
                        dims
                    }
                    _ => {
                        let (dims, data) = t.try_extract_tensor::<f32>()?;
                        outputs[i].extend_from_slice(data);
                        dims
                    }
                };
                if sequential && dims.first() != Some(&1) {
                    return Err("expected one sample per sequential output".into());
                }
                if sample == 0 {
                    metadata.push((name.to_owned(), dims.to_vec()));
                } else if metadata[i].0 != name || metadata[i].1 != dims[..] {
                    return Err("output changed between samples".into());
                }
            }
        }
        for (i, (_, dims)) in metadata.iter_mut().enumerate() {
            if sequential {
                dims[0] = count.try_into()?;
            }
            case.save(i, &outputs[i])?;
        }
        std::fs::write(
            case.dir.join("outputs.json"),
            serde_json::to_vec(&metadata)?,
        )?;
    }
    Ok(())
}
