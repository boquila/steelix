//! Separate reference executable so the runtime never links against ORT.
use ort::{ep::WebGPU, session::Session, value::TensorRef};
use std::{fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: ort-bench <directory> <runs>".into());
    }
    let dir = Path::new(&args[0]);
    let runs: usize = args[1].parse()?;
    if runs == 0 {
        return Err("runs must be positive".into());
    }
    let env = ort::init().build()?;
    let mut session = Session::builder(&env)?
        .with_execution_providers([WebGPU::default().build().error_on_failure()])?
        .with_disable_cpu_fallback()?
        .commit_from_file(dir.join("model.onnx"))?;
    let input: Vec<_> = fs::read(dir.join("input.bin"))?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&p| f32::from_le_bytes(p))
        .collect();
    let mut times = Vec::new();
    for i in 0..runs + 5 {
        let now = Instant::now();
        let tensor = TensorRef::from_array_view(([1usize, 3, 640, 640], input.as_slice()))?;
        let out = session.run(ort::inputs![tensor])?;
        std::hint::black_box(out[0].try_extract_tensor::<f32>()?);
        std::hint::black_box(out[1].try_extract_tensor::<f32>()?);
        if i >= 5 {
            times.push(now.elapsed());
        }
    }
    times.sort();
    println!(
        "ORT WebGPU median {:.3?}, min {:.3?}, p95 {:.3?}",
        times[runs / 2],
        times[0],
        times[runs * 95 / 100]
    );
    Ok(())
}
