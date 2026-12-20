//! Shared benchmark harness. The allocator counter exists only in a dedicated
//! build. Memory observation is a separate, untimed process invocation.
use serde_json::{Value, json};
use std::{fs, path::PathBuf, time::Instant};

#[cfg(windows)]
mod memory;
#[cfg(feature = "allocations")]
#[global_allocator]
static ALLOC: &stats_alloc::StatsAlloc<std::alloc::System> = &stats_alloc::INSTRUMENTED_SYSTEM;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Case {
    pub dir: PathBuf,
    pub gpu: bool,
    pub threads: usize,
    pub shape: Vec<usize>,
    pub warmup: usize,
    pub runs: usize,
    pub input: Vec<f32>,
    #[cfg(windows)]
    memory: Option<memory::Monitor>,
}
impl Case {
    pub fn save(&self, i: usize, data: &[f32]) -> Result<()> {
        let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(self.dir.join(format!("out{i}.bin")), bytes)?;
        Ok(())
    }
    pub fn read() -> Result<Self> {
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
        let raw = fs::read(dir.join("input.bin"))?;
        let stride = 3 * 640 * 640;
        let shape = if dir.join("input-shape.json").exists() {
            serde_json::from_slice::<Vec<usize>>(&fs::read(dir.join("input-shape.json"))?)?
        } else {
            vec![raw.len() / (4 * stride), 3, 640, 640]
        };
        if raw.is_empty()
            || shape.is_empty()
            || shape.iter().try_fold(4usize, |x, &v| x.checked_mul(v)) != Some(raw.len())
        {
            return Err("input shape and FP32 file size differ".into());
        }

        let input = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        drop(raw);
        #[cfg(windows)]
        let memory = (a[4] == "memory").then(|| memory::Monitor::start(gpu));
        Ok(Self {
            dir,
            gpu,
            threads,
            shape,
            warmup: std::env::var("BENCH_WARMUP").map_or(Ok(10), |s| s.parse())?,
            runs,
            input,
            #[cfg(windows)]
            memory,
        })
    }
    pub fn measure(
        &mut self,
        device: &str,
        start: Instant,
        load_ns: u128,
        mut infer: impl FnMut(&[f32]) -> Result<()>,
        _native: impl Fn() -> Value,
    ) -> Result<()> {
        infer(&self.input)?;
        let load_first = start.elapsed().as_nanos();
        for _ in 1..self.warmup {
            infer(&self.input)?;
        }
        let mut times = Vec::with_capacity(self.runs);
        #[cfg(feature = "allocations")]
        let before = _native();
        #[cfg(feature = "allocations")]
        let region = stats_alloc::Region::new(ALLOC);
        let begin = Instant::now();
        for _ in 0..self.runs {
            let now = Instant::now();
            infer(&self.input)?;
            times.push(now.elapsed().as_nanos() as u64);
        }
        let elapsed = begin.elapsed().as_nanos();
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
        println!(
            "{}",
            json!({"device":device,"load_ns":load_ns,"load_first_ns":load_first,
            "elapsed_ns":elapsed,"latency_ns":times,"memory":memory,"allocation_counters":allocations})
        );
        Ok(())
    }
}
