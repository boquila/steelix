use std::{hint::black_box, time::Instant};
use steelix::{Session, cpu::Cpu, inputs, value::TensorRef};
use steelix_benchmark::{Case, Result};

fn main() -> Result<()> {
    let mut case = Case::read()?;
    let shape = case.shape.clone();
    let start = Instant::now();
    let builder = Session::builder();
    let builder = if case.gpu {
        builder.with_backend(steelix::gpu::Wgpu)
    } else {
        builder.with_backend(Cpu {
            threads: case.threads,
        })
    };
    let mut session = builder
        .with_input_shape(shape.clone())
        .with_batch_size(shape[0])
        .commit_from_file(
            std::env::var_os("STEELIX_BQ_MODEL")
                .map_or_else(|| case.dir.join("model.onnx"), Into::into),
        )?;
    eprintln!("execution_batch={}", session.execution_batch_size());
    let load_ns = start.elapsed().as_nanos();
    let device = session.device_name().to_owned();
    case.measure(
        &device,
        start,
        load_ns,
        |input| {
            let view = ndarray::ArrayViewD::from_shape(shape.as_slice(), input)?;
            let out = session.run(inputs![TensorRef::from_array_view(view)?])?;
            black_box(&out);
            Ok(())
        },
        || serde_json::Value::Null,
    )?;
    if std::env::var_os("SAVE_OUTPUTS").is_some() {
        let view = ndarray::ArrayViewD::from_shape(shape.as_slice(), &case.input)?;
        let out = session.run(inputs![TensorRef::from_array_view(view)?])?;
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
