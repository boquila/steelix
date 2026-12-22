//! Windows per-process working set and local GPU memory. Run outside timing.
use serde_json::{Value, json};
use std::{sync::mpsc, thread, time::Duration};
use windows::{
    Win32::{
        Graphics::Dxgi::*,
        System::{
            ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
            Threading::GetCurrentProcess,
        },
    },
    core::Interface,
};

type Sampler = (mpsc::Sender<()>, thread::JoinHandle<(u64, usize)>);
pub struct Monitor(Option<Sampler>);
impl Monitor {
    pub fn start(gpu: bool) -> Self {
        if !gpu {
            return Self(None);
        }
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            // SAFETY: DXGI returns owned interfaces. The adapter handles stay
            // on this thread. All out pointers refer to initialized structs.
            let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
                return (0, 0);
            };
            let adapters: Vec<IDXGIAdapter3> = (0..)
                .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
                .filter_map(|adapter| adapter.cast().ok())
                .collect();
            let (mut peak, mut samples) = (0, 0);
            let mut finished = false;
            loop {
                let mut total = 0;
                for adapter in &adapters {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    if unsafe {
                        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                    }
                    .is_ok()
                    {
                        total += info.CurrentUsage;
                    }
                }
                samples += 1;
                peak = peak.max(total);
                // One last query while the session is still live. Small
                // graphs can finish every call between periodic samples.
                if finished {
                    break;
                }
                finished = !matches!(
                    rx.recv_timeout(Duration::from_millis(5)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
            }
            (peak, samples)
        });
        Self(Some((tx, handle)))
    }
    pub fn finish(self) -> Value {
        let (peak, samples) = self.0.map_or((0, 0), |(tx, h)| {
            let _ = tx.send(());
            h.join().unwrap()
        });
        let mut mem = PROCESS_MEMORY_COUNTERS::default();
        // SAFETY: the pseudo-handle refers to this process, and the struct
        // and size are the pair expected by GetProcessMemoryInfo.
        let ram = unsafe {
            GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut mem,
                size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            )
        }
        .ok();
        json!({"peak_rss_bytes":ram.map(|_|mem.PeakWorkingSetSize),
            "rss_bytes":ram.map(|_|mem.WorkingSetSize),
            "peak_dedicated_vram_bytes":(peak>0).then_some(peak),"gpu_samples":samples})
    }
}
