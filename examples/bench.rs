//! Run a prepared model on raw little-endian f32 input and save every output.
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, fs, path::Path, time::Instant};
use steelix::{Result, Session, cpu::Cpu, inputs, value::TensorRef};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.len() == 4,
        "bench <directory> <cpu|wgpu> <threads> <runs>"
    );
    let dir = Path::new(&args[0]);
    let runs: usize = args[3].parse()?;
    anyhow::ensure!(runs > 0, "runs must be positive");
    let start = Instant::now();
    let builder = match args[1].as_str() {
        "cpu" => Session::builder().with_backend(Cpu {
            threads: args[2].parse()?,
        }),
        #[cfg(feature = "wgpu")]
        "wgpu" => Session::builder().with_backend(steelix::gpu::Wgpu),
        _ => anyhow::bail!("unknown or disabled backend"),
    };
    let mut session = builder.commit_from_file(dir.join("model.onnx"))?;
    let load = start.elapsed();
    let values = fs::read(dir.join("input.bin"))?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&p| f32::from_le_bytes(p))
        .collect();
    let input = ndarray::ArrayD::from_shape_vec(session.inputs()[0].shape(), values)?;
    let mut times = Vec::with_capacity(runs);
    for _ in 0..5 {
        session.run(inputs![TensorRef::from_array_view(input.view())?])?;
    }
    let region = Region::new(ALLOC);
    for _ in 0..runs {
        let now = Instant::now();
        let out = session.run(inputs![TensorRef::from_array_view(input.view())?])?;
        std::hint::black_box(out);
        times.push(now.elapsed());
    }
    let stats = region.change();
    times.sort();
    println!(
        "{} load {load:.2?}, median {:.3?}, min {:.3?}, p95 {:.3?}, Rust allocations + reallocations over {runs} runs {} + {}, bytes/run {:.1}",
        session.device_name(),
        times[runs / 2],
        times[0],
        times[runs * 95 / 100],
        stats.allocations,
        stats.reallocations,
        stats.bytes_allocated as f64 / runs as f64
    );
    let out = session.run(inputs![TensorRef::from_array_view(input.view())?])?;
    let metadata: Vec<_> = out.iter().map(|(name, t)| (name, t.shape())).collect();
    fs::write(dir.join("outputs.json"), serde_json::to_vec(&metadata)?)?;
    for (i, (name, t)) in out.iter().enumerate() {
        println!("{name} {:?}", t.shape());
        let bytes: Vec<_> = t.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(dir.join(format!("out{i}.bin")), bytes)?;
    }
    Ok(())
}
