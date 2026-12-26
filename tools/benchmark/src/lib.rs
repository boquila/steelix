//! Shared benchmark harness. The allocator counter exists only in a dedicated
//! build. Memory observation is a separate, untimed process invocation.
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[cfg(msvc_heap)]
pub mod heap;
#[cfg(windows)]
mod memory;
#[cfg(feature = "allocations")]
#[global_allocator]
static ALLOC: &stats_alloc::StatsAlloc<std::alloc::System> = &stats_alloc::INSTRUMENTED_SYSTEM;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Attach device diagnostics only after all timers and counters stop.
pub struct Measurement(Value);

impl Measurement {
    pub fn cpu_isa(mut self, isa: &str) -> Self {
        self.0["cpu_isa"] = json!(isa);
        self
    }

    pub fn print(mut self, device: &str) {
        self.0["device"] = json!(device);
        println!("{}", self.0);
    }
}

pub enum Input {
    Float(Vec<f32>),
    Tokens { ids: Vec<i64>, mask: Vec<i64> },
}

// Decode before starting either timer or the memory monitor. Both integer
// feeds have the same [batch, sequence] shape and are stored little-endian.
fn read_input(dir: &Path) -> Result<(Vec<usize>, Input)> {
    let shape_path = dir.join("input-shape.json");
    let path = dir.join("input.bin");
    if !path.try_exists()? {
        let shape: [usize; 2] = serde_json::from_slice(&fs::read(shape_path)?)?;
        let bytes = shape
            .iter()
            .try_fold(8usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0)
            .ok_or("invalid INT64 input shape")?;
        let read = |file: &str| -> Result<Vec<i64>> {
            let raw = fs::read(dir.join(file))?;
            if raw.len() != bytes {
                return Err(format!("input shape and {file} size differ").into());
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&v| i64::from_le_bytes(v))
                .collect())
        };
        let ids = read("input-ids.bin")?;
        let mask = read("attention-mask.bin")?;
        return Ok((shape.to_vec(), Input::Tokens { ids, mask }));
    }

    let raw = fs::read(path)?;
    let stride = 3 * 640 * 640;
    let shape = if shape_path.try_exists()? {
        serde_json::from_slice::<Vec<usize>>(&fs::read(shape_path)?)?
    } else {
        vec![raw.len() / (4 * stride), 3, 640, 640]
    };
    if raw.is_empty()
        || shape.is_empty()
        || shape.iter().try_fold(4usize, |x, &v| x.checked_mul(v)) != Some(raw.len())
    {
        return Err("input shape and FP32 file size differ".into());
    }
    let data = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&v| f32::from_le_bytes(v))
        .collect();
    Ok((shape, Input::Float(data)))
}

pub struct Case {
    #[cfg(msvc_heap)]
    heap: heap::Probe,
    pub dir: PathBuf,
    pub gpu: bool,
    pub threads: usize,
    pub shape: Vec<usize>,
    pub warmup: usize,
    pub runs: usize,
    #[cfg(windows)]
    memory: Option<memory::Monitor>,
}
impl Case {
    pub fn save(&self, i: usize, data: &[f32]) -> Result<()> {
        let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(self.dir.join(format!("out{i}.bin")), bytes)?;
        Ok(())
    }
    pub fn read(#[cfg(msvc_heap)] heap: heap::Probe) -> Result<(Self, Input)> {
        let a: Vec<_> = std::env::args().skip(1).collect();
        if a.len() != 5 {
            return Err(
                "expected directory cpu|wgpu threads runs timing|memory|allocations".into(),
            );
        }
        let dir = PathBuf::from(&a[0]);
        let gpu = match a[1].as_str() {
            "wgpu" => true,
            "cpu" => false,
            _ => return Err("unknown backend".into()),
        };
        let threads = a[2].parse()?;
        let runs = a[3].parse()?;
        if threads == 0 || runs == 0 {
            return Err("expected positive threads and runs".into());
        }
        if (a[4] == "allocations") != cfg!(feature = "allocations") {
            return Err("wrong allocation build".into());
        }
        let (shape, input) = read_input(&dir)?;
        #[cfg(windows)]
        let memory = (a[4] == "memory").then(|| memory::Monitor::start(gpu));
        let case = Self {
            #[cfg(msvc_heap)]
            heap,
            dir,
            gpu,
            threads,
            shape,
            warmup: std::env::var("BENCH_WARMUP").map_or(Ok(10), |s| s.parse())?,
            runs,
            #[cfg(windows)]
            memory,
        };
        Ok((case, input))
    }
    pub fn measure(
        &mut self,
        start: Instant,
        load_ns: u128,
        mut infer: impl FnMut() -> Result<()>,
        _native: impl Fn() -> Value,
    ) -> Result<Measurement> {
        infer()?;
        let load_first = start.elapsed().as_nanos();
        for _ in 1..self.warmup {
            infer()?;
        }
        let mut times = Vec::with_capacity(self.runs);
        #[cfg(feature = "allocations")]
        let before = _native();
        #[cfg(feature = "allocations")]
        let region = stats_alloc::Region::new(ALLOC);
        #[cfg(msvc_heap)]
        let heap_base = heap::snapshot();
        let begin = Instant::now();
        for _ in 0..self.runs {
            let now = Instant::now();
            infer()?;
            times.push(now.elapsed().as_nanos() as u64);
        }
        let elapsed = begin.elapsed().as_nanos();
        #[cfg(msvc_heap)]
        let observed = heap::delta(heap_base);
        #[cfg(feature = "allocations")]
        let stats = region.change();
        #[cfg(windows)]
        let memory = self.memory.take().map(memory::Monitor::finish);
        #[cfg(not(windows))]
        let memory: Option<Value> = None;
        #[cfg(feature = "allocations")]
        let allocations = json!({"allocations":stats.allocations,"reallocations":stats.reallocations,
          "deallocations":stats.deallocations,"bytes_allocated":stats.bytes_allocated,
          "native_before":before,"native_after":_native()});
        #[cfg(not(feature = "allocations"))]
        let allocations = Value::Null;
        #[cfg(msvc_heap)]
        let allocations = {
            let mut counters = allocations;
            counters["heap"] = json!({
                "controls": self.heap.controls, "module": self.heap.module, "requests": observed[0],
                "frees": observed[1], "bytes": observed[2], "runs": self.runs,
                "rust_requests": stats.allocations + stats.reallocations,
                "rust_frees": stats.deallocations + stats.reallocations
            });
            counters
        };
        Ok(Measurement(json!({
            "load_ns": load_ns,
            "load_first_ns": load_first,
            "elapsed_ns": elapsed,
            "latency_ns": times,
            "memory": memory,
            "allocation_counters": allocations
        })))
    }
}
