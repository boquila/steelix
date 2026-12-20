use ort::{ep::WebGPU, session::Session, value::TensorRef};
use std::{hint::black_box, time::Instant};
use steelix_benchmark::{Case, Result};

// Inspect the device assigned to the graph outputs, as in BoquilaHub's GPU probe.
fn gpu_name(session: &Session) -> Result<String> {
    use ort::{AsPointer, sys::OrtHardwareDeviceType};
    use std::{ffi::CStr, ptr};
    let api = ort::api();
    let mut devices = vec![ptr::null(); session.outputs().len()];
    // SAFETY: the array has space for every output. All returned pointers
    // are borrowed from the live session and checked before dereferencing.
    unsafe {
        ort::Error::result_from_status((api.SessionGetEpDeviceForOutputs)(
            session.ptr(),
            devices.as_mut_ptr(),
            devices.len(),
        ))?;
        let mut names = Vec::new();
        for device in devices {
            if device.is_null() {
                return Err("missing output device".into());
            }
            let hw = (api.EpDevice_Device)(device);
            if hw.is_null()
                || (api.HardwareDevice_Type)(hw) != OrtHardwareDeviceType::OrtHardwareDeviceType_GPU
            {
                return Err("ORT output is not assigned to a GPU".into());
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
        names.dedup();
        Ok(names.join(", "))
    }
}

#[cfg(feature = "allocations")]
fn arena_counters(session: &Session, gpu: bool) -> impl Fn() -> serde_json::Value + use<> {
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
    let webgpu = gpu
        .then(|| allocator(session, AllocationDevice::WEBGPU_BUFFER))
        .flatten();
    move || serde_json::json!({"cpu":cpu.as_ref().and_then(stats),"webgpu":webgpu.as_ref().and_then(stats)})
}
fn main() -> Result<()> {
    let mut case = Case::read()?;
    let shape = case.shape.clone();
    let start = Instant::now();
    let env = ort::init().build()?;
    let mut builder = Session::builder(&env)?.with_intra_threads(case.threads)?;
    if case.gpu {
        builder =
            builder.with_execution_providers([WebGPU::default().build().error_on_failure()])?;
        // Match BoquilaHub's provider policy only when explicitly requested.
        if std::env::var_os("ORT_ALLOW_CPU_FALLBACK").is_none() {
            builder = builder.with_disable_cpu_fallback()?;
        }
    }
    let mut session = builder.commit_from_file(case.dir.join("model.onnx"))?;
    let load_ns = start.elapsed().as_nanos();
    #[cfg(feature = "allocations")]
    let counters = arena_counters(&session, case.gpu);
    #[cfg(not(feature = "allocations"))]
    let counters = || serde_json::Value::Null;
    let device = if case.gpu {
        gpu_name(&session)?
    } else {
        "CPU".to_string()
    };
    case.measure(
        &device,
        start,
        load_ns,
        |input| {
            let tensor = TensorRef::from_array_view((shape.as_slice(), input))?;
            let out = session.run(ort::inputs![tensor])?;
            black_box(&out);
            Ok(())
        },
        counters,
    )?;
    eprintln!("{}", ort::info());
    if std::env::var_os("SAVE_OUTPUTS").is_some() {
        let out = session.run(ort::inputs![TensorRef::from_array_view((
            shape,
            case.input.as_slice()
        ))?])?;
        let mut metadata = Vec::new();
        for (i, (name, t)) in out.iter().enumerate() {
            let (shape, data) = t.try_extract_tensor::<f32>()?;
            metadata.push(serde_json::json!([name, shape.to_vec()]));
            case.save(i, data)?;
        }
        std::fs::write(
            case.dir.join("outputs.json"),
            serde_json::to_vec(&metadata)?,
        )?;
    }
    Ok(())
}
