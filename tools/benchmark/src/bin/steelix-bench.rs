use std::{hint::black_box, time::Instant};
use steelix::{Session, cpu::Cpu, value::TensorRef};
use steelix_benchmark::{Backend, Case, Input, Result, Values, check_order};

type View<'a> = (Option<&'a str>, TensorRef<'a>);

fn feeds<'a, 'b>(input: &'a [Input], views: &'b mut Vec<View<'a>>) -> Result<&'b [View<'a>]> {
    views.clear();
    for x in input {
        let view = match &x.values {
            Values::Float(v) => TensorRef::from_slice(&x.shape, v)?,
            Values::Int32(v) => TensorRef::from_i32_slice(&x.shape, v)?,
            Values::Int64(v) => TensorRef::from_i64_slice(&x.shape, v)?,
            Values::Bool(v) => TensorRef::from_bool_slice(&x.shape, v)?,
        };
        views.push((None, view));
    }
    Ok(views)
}

fn main() -> Result<()> {
    let (mut case, input) = Case::read(
        #[cfg(msvc_heap)]
        // SAFETY: first action on the main thread, before starting workers.
        unsafe {
            steelix_benchmark::heap::install()?
        },
    )?;
    let mut views = Vec::with_capacity(input.len());
    // Some inputs describe one sample with a variable number of rows.
    let unbatched = case.dir.join("unbatched").try_exists()?;
    let isa = (case.backend == Backend::Cpu)
        .then(steelix::cpu::benchmark::selected)
        .transpose()?;
    let start = Instant::now();
    let builder = Session::builder();
    let builder = match case.backend {
        Backend::Cpu => builder.with_backend(Cpu {
            threads: case.threads,
        }),
        Backend::Wgpu => builder.with_backend(steelix::gpu::Wgpu),
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        Backend::Cuda => builder.with_backend(steelix::cuda::Cuda),
        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        Backend::Cuda => return Err("CUDA requires --features cuda on Linux or Windows".into()),
    };
    let builder = if input.len() > 1 || !matches!(input[0].values, Values::Float(_)) {
        builder.with_input_shapes(input.iter().map(|i| (i.name.as_str(), i.shape.clone())))
    } else if unbatched || input[0].shape.is_empty() {
        builder.with_input_shape(input[0].shape.clone())
    } else {
        builder
            .with_input_shape(input[0].shape.clone())
            .with_batch_size(input[0].shape[0])
    };
    let mut session = builder.commit_from_file(case.dir.join("model.onnx"))?;
    check_order(&input, session.inputs().iter().map(|input| input.name()))?;
    let load_ns = start.elapsed().as_nanos();
    let measurement = case.measure(
        start,
        load_ns,
        || {
            let out = session.run(feeds(&input, &mut views)?)?;
            black_box(&out);
            Ok(())
        },
        || serde_json::Value::Null,
    )?;
    eprintln!("execution_batch={}", session.execution_batch_size());
    match isa {
        Some(isa) => measurement.cpu_isa(isa),
        None => measurement,
    }
    .print(session.device_name());
    if std::env::var_os("SAVE_OUTPUTS").is_some() {
        let out = session.run(feeds(&input, &mut views)?)?;
        let mut metadata = Vec::new();
        for (i, (name, t)) in out.iter().enumerate() {
            metadata.push(serde_json::json!([name, t.shape()]));
            case.save(i, t.as_slice())?;
        }
        std::fs::write(
            case.dir.join("outputs.json"),
            serde_json::to_vec(&metadata)?,
        )?;
    }
    Ok(())
}
