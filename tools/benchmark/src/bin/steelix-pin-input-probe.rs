//! Measure a ready input, a ready pinned input and a copy on each call.
//! Send per-call CSV to stdout and verification and medians to stderr.

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() -> steelix_benchmark::Result<()> {
    Err("CUDA requires Linux or Windows".into())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> steelix_benchmark::Result<()> {
    use std::{env, hint::black_box, path::Path, time::Instant};
    use steelix::{
        Session,
        cuda::{Cuda, PinnedInput},
        session::SessionOutputs,
    };
    use steelix_benchmark::{Input, Values, check_order, read_inputs};

    const MODES: [&str; 3] = ["vec", "pinned_prefilled", "vec_to_pinned"];
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [0, 2, 1],
        [1, 0, 2],
    ];

    fn compare(out: &SessionOutputs<'_>, expected: &[Vec<f32>]) {
        assert_eq!(out.len(), expected.len());
        for ((name, tensor), reference) in out.iter().zip(expected) {
            assert!(
                tensor
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(reference.iter().map(|x| x.to_bits())),
                "CUDA output {name} changed"
            );
        }
    }

    fn median_ns(values: &mut [u128]) -> f64 {
        values.sort_unstable();
        let n = values.len();
        (values[(n - 1) / 2] + values[n / 2]) as f64 / 2.0
    }

    let args: Vec<_> = env::args_os().collect();
    if !(2..=3).contains(&args.len()) {
        return Err("expected STUDY_DIR [calls_per_block]".into());
    }
    let calls = args
        .get(2)
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(25);
    if !(1..=10000).contains(&calls) || cfg!(feature = "allocations") {
        return Err("use a timing build with 1 to 10000 calls per block".into());
    }
    let dir = Path::new(&args[1]);
    let inputs = read_inputs(dir)?;
    let [
        Input {
            shape,
            values: Values::Float(ordinary),
            ..
        },
    ] = inputs.as_slice()
    else {
        return Err("expected one FP32 input".into());
    };
    let batch = *shape.first().ok_or("expected a batch dimension")?;
    if ordinary.is_empty() || dir.join("unbatched").try_exists()? {
        return Err("expected a nonempty batched input".into());
    }
    let mut session = Session::builder()
        .with_backend(Cuda)
        .with_input_shape(shape.clone())
        .with_batch_size(batch)
        .commit_from_file(dir.join("model.onnx"))?;
    check_order(&inputs, session.inputs().iter().map(|i| i.name()))?;
    assert_eq!(session.execution_batch_size(), batch);
    let mut pages = PinnedInput::new(ordinary.len())?;
    let pinned = pages.as_mut_slice();
    pinned.copy_from_slice(ordinary);
    let expected: Vec<_> = session
        .infer(ordinary)?
        .values()
        .map(|v| v.as_slice().to_vec())
        .collect();
    assert!(!expected.is_empty());
    compare(&session.infer(pinned)?, &expected);
    eprintln!(
        "{} batch={batch} input_bytes={} outputs={} calls_per_block={calls}",
        session.device_name(),
        ordinary.len() * 4,
        expected.len(),
    );
    let mut records = Vec::with_capacity(ORDERS.len() * MODES.len() * calls);
    let mut medians = [[0f64; 6]; 3];
    for (round, order) in ORDERS.into_iter().enumerate() {
        for (position, mode) in order.into_iter().enumerate() {
            let mut timings = Vec::with_capacity(calls);
            // Warm each path independently. Copy time is included only for
            // vec_to_pinned. Never hash, print or compare inside the timer.
            for i in 0..calls + 3 {
                let start = Instant::now();
                let feed = match mode {
                    0 => ordinary.as_slice(),
                    1 => &*pinned,
                    2 => {
                        pinned.copy_from_slice(black_box(ordinary));
                        &*pinned
                    }
                    _ => unreachable!(),
                };
                let out = session.infer(black_box(feed))?;
                black_box(&out);
                let ns = start.elapsed().as_nanos();
                if i >= 3 {
                    timings.push(ns);
                    records.push((round + 1, position + 1, mode, i - 2, ns));
                }
                // Check every output after the last timed call in each block.
                // Reading large results between calls would perturb the cache.
                if i == calls + 2 {
                    compare(&out, &expected);
                }
            }
            medians[mode][round] = median_ns(&mut timings);
        }
    }
    println!("batch,round,position,mode,call,latency_ns");
    for (round, position, mode, call, ns) in records {
        println!("{batch},{round},{position},{},{call},{ns}", MODES[mode]);
    }
    for (name, mut blocks) in MODES.into_iter().zip(medians) {
        eprintln!("{name} block_median_ns={blocks:?}");
        blocks.sort_unstable_by(f64::total_cmp);
        eprintln!(
            "{name} median_of_medians_ms={:.6}",
            (blocks[2] + blocks[3]) / 2e6
        );
    }
    eprintln!("Verified byte-identical CUDA outputs for all 18 blocks.");
    Ok(())
}
