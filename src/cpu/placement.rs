//! On machines with multiple L3 caches, prefer one physical core per worker
//! sharing the same cache. Leave placement to Windows when the pool doesn't fit.
use windows_sys::Win32::System::{
    SystemInformation::{
        GetLogicalProcessorInformation, RelationCache, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION as Info,
    },
    Threading::{
        GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask,
        SetThreadAffinityMask,
    },
};

pub(super) fn prefer(cpu: u32) {
    // SAFETY: only set affinity for this pool's worker, never the caller or
    // process. An affinity change is best-effort if the process mask changed.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) };
}

pub(super) fn shared_cache(threads: usize) -> Vec<u32> {
    let (mut bytes, mut allowed, mut system) = (0, 0, 0);
    // SAFETY: querying the required size takes a null buffer. The affinity
    // masks point to distinct, writable words. Only handle one group.
    unsafe {
        if threads <= 1
            || std::env::var_os("STEELIX_NO_AFFINITY").is_some()
            || GetActiveProcessorGroupCount() != 1
            || GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) == 0
        {
            return vec![];
        }
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes);
    }
    let mut info = vec![Info::default(); bytes as usize / size_of::<Info>()];
    if info.is_empty() || size_of_val(info.as_slice()) != bytes as usize {
        return vec![];
    }
    // SAFETY: the aligned buffer holds exactly the advertised number of bytes.
    if unsafe { GetLogicalProcessorInformation(info.as_mut_ptr(), &mut bytes) } == 0 {
        return vec![];
    }
    info.truncate(bytes as usize / size_of::<Info>());
    let caches = info.iter().filter(|x| {
        // SAFETY: the relationship tag selects the cache union variant.
        x.Relationship == RelationCache && unsafe { x.Anonymous.Cache.Level == 3 }
    });
    if caches.clone().count() < 2 {
        return vec![];
    }
    caches
        .filter_map(|cache| {
            let cpus: Vec<_> = info
                .iter()
                .filter(|x| x.Relationship == RelationProcessorCore)
                .map(|x| x.ProcessorMask & cache.ProcessorMask & allowed)
                .filter(|&mask| mask != 0)
                .map(usize::trailing_zeros)
                .collect();
            // SAFETY: the iterator only yields cache descriptors.
            (cpus.len() >= threads).then_some((unsafe { cache.Anonymous.Cache.Size }, cpus))
        })
        .max_by_key(|(size, _)| *size)
        .map_or_else(Vec::new, |(_, cpus)| cpus)
}
