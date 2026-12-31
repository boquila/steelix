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

pub struct Input {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Values,
}

pub enum Values {
    Float(Vec<f32>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Bool(Vec<bool>),
}

impl Input {
    fn decode(name: String, shape: Vec<usize>, kind: &str, raw: &[u8]) -> Result<Self> {
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or("invalid shape")?;
        let values = match kind {
            "f32" if raw.len().is_multiple_of(4) && raw.len() / 4 == n => Values::Float(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&v| f32::from_le_bytes(v))
                    .collect(),
            ),
            "i32" if raw.len().is_multiple_of(4) && raw.len() / 4 == n => Values::Int32(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&v| i32::from_le_bytes(v))
                    .collect(),
            ),
            "i64" if raw.len().is_multiple_of(8) && raw.len() / 8 == n => Values::Int64(
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&v| i64::from_le_bytes(v))
                    .collect(),
            ),
            "bool" if raw.len() == n && raw.iter().all(|&b| b <= 1) => {
                Values::Bool(raw.iter().map(|&b| b != 0).collect())
            }
            _ => return Err(format!("invalid {kind} input {name:?} {shape:?}").into()),
        };
        Ok(Self {
            name,
            shape,
            values,
        })
    }
}

pub fn check_order<'a>(inputs: &[Input], names: impl Iterator<Item = &'a str>) -> Result<()> {
    if !inputs[0].name.is_empty() && names.ne(inputs.iter().map(|i| i.name.as_str())) {
        return Err("input names or order differ from graph".into());
    }
    Ok(())
}

/// Decode the same input buffers for every runner before measurement.
pub fn read_inputs(dir: &Path) -> Result<Vec<Input>> {
    let list = dir.join("inputs.json");
    if list.try_exists()? {
        let entries: Vec<(String, String, Vec<usize>)> = serde_json::from_slice(&fs::read(list)?)?;
        if entries.is_empty() || entries.iter().any(|e| e.0.is_empty()) {
            return Err("expected named inputs".into());
        }
        return entries
            .into_iter()
            .enumerate()
            .map(|(i, (name, kind, shape))| {
                Input::decode(
                    name,
                    shape,
                    &kind,
                    &fs::read(dir.join(format!("in{i}.bin")))?,
                )
            })
            .collect();
    }
    let shape_path = dir.join("input-shape.json");
    let path = dir.join("input.bin");
    if !path.try_exists()? {
        let shape: [usize; 2] = serde_json::from_slice(&fs::read(shape_path)?)?;
        return [
            ("input_ids", "input-ids.bin"),
            ("attention_mask", "attention-mask.bin"),
        ]
        .into_iter()
        .map(|(name, file)| {
            Input::decode(
                name.into(),
                shape.to_vec(),
                "i64",
                &fs::read(dir.join(file))?,
            )
        })
        .collect();
    }
    let raw = fs::read(path)?;
    let stride = 3 * 640 * 640;
    let shape = if shape_path.try_exists()? {
        serde_json::from_slice::<Vec<usize>>(&fs::read(shape_path)?)?
    } else {
        vec![raw.len() / (4 * stride), 3, 640, 640]
    };
    if raw.is_empty() || shape.is_empty() {
        return Err("expected a nonempty FP32 input".into());
    }
    Ok(vec![Input::decode(String::new(), shape, "f32", &raw)?])
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Wgpu,
    Cuda,
}

pub struct Case {
    #[cfg(msvc_heap)]
    heap: heap::Probe,
    pub dir: PathBuf,
    pub backend: Backend,
    pub threads: usize,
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
    pub fn read(#[cfg(msvc_heap)] heap: heap::Probe) -> Result<(Self, Vec<Input>)> {
        let a: Vec<_> = std::env::args().skip(1).collect();
        if a.len() != 5 {
            return Err(
                "expected directory cpu|wgpu|cuda threads runs timing|memory|allocations".into(),
            );
        }
        let dir = PathBuf::from(&a[0]);
        let backend = match a[1].as_str() {
            "wgpu" => Backend::Wgpu,
            "cpu" => Backend::Cpu,
            "cuda" => Backend::Cuda,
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
        let input = read_inputs(&dir)?;
        #[cfg(windows)]
        let memory = (a[4] == "memory").then(|| memory::Monitor::start(backend != Backend::Cpu));
        let case = Self {
            #[cfg(msvc_heap)]
            heap,
            dir,
            backend,
            threads,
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
