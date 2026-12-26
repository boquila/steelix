use std::{hint::black_box, time::Instant};
use steelix::{Session, cpu::Cpu, inputs, session::SessionInputs, value::TensorRef};
use steelix_benchmark::{Case, Input, Result};

fn main() -> Result<()> {
    let (case, input) = Case::read(
        #[cfg(msvc_heap)]
        // SAFETY: first action on the main thread, before starting workers.
        unsafe {
            steelix_benchmark::heap::install()?
        },
    )?;
    let shape = case.shape.clone();
    match &input {
        Input::Float(data) => benchmark(case, false, || {
            let view = ndarray::ArrayViewD::from_shape(shape.as_slice(), data.as_slice())?;
            Ok(inputs![TensorRef::from_array_view(view)?])
        }),
        Input::Tokens { ids, mask } => benchmark(case, true, || {
            Ok(inputs![
                TensorRef::from_i64_slice(&shape, ids)?,
                TensorRef::from_i64_slice(&shape, mask)?,
            ])
        }),
    }
}

fn benchmark<'a, T: SessionInputs<'a>>(
    mut case: Case,
    tokens: bool,
    feeds: impl Fn() -> Result<T>,
) -> Result<()> {
    let isa = if case.gpu {
        None
    } else {
        Some(steelix::cpu::benchmark::selected()?)
    };
    let start = Instant::now();
    let builder = Session::builder();
    let builder = if case.gpu {
        #[cfg(not(feature = "gpu"))]
        return Err("CPU-only worker".into());
        #[cfg(feature = "gpu")]
        {
            builder.with_backend(steelix::gpu::Wgpu)
        }
    } else {
        builder.with_backend(Cpu {
            threads: case.threads,
        })
    };
    let builder = if tokens {
        builder.with_input_shapes([
            ("input_ids", case.shape.clone()),
            ("attention_mask", case.shape.clone()),
        ])
    } else {
        builder
            .with_input_shape(case.shape.clone())
            .with_batch_size(case.shape[0])
    };
    let mut session = builder.commit_from_file(case.dir.join("model.onnx"))?;
    if tokens
        && session
            .inputs()
            .iter()
            .map(|input| input.name())
            .ne(["input_ids", "attention_mask"])
    {
        return Err("expected input_ids followed by attention_mask".into());
    }
    let load_ns = start.elapsed().as_nanos();
    let measurement = case.measure(
        start,
        load_ns,
        || {
            let out = session.run(feeds()?)?;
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
        let out = session.run(feeds()?)?;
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
