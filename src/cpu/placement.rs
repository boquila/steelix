//! On machines with multiple L3 caches, prefer one physical core per worker.
//! Keep the whole pool on one cache when possible.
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

pub(super) fn preferred_cores(threads: usize) -> Vec<u32> {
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
    let groups = caches
        .map(|cache| {
            let cpus = info
                .iter()
                .filter(|x| x.Relationship == RelationProcessorCore)
                .map(|x| x.ProcessorMask & cache.ProcessorMask & allowed)
                .filter(|&mask| mask != 0)
                .map(usize::trailing_zeros)
                .collect();
            // SAFETY: the iterator only yields cache descriptors.
            (unsafe { cache.Anonymous.Cache.Size }, cpus)
        })
        .collect();
    select(threads, groups)
}

fn select(threads: usize, mut groups: Vec<(u32, Vec<u32>)>) -> Vec<u32> {
    if groups.len() < 2 {
        return vec![];
    }
    if let Some((i, _)) = groups
        .iter()
        .enumerate()
        .filter(|(_, (_, cpus))| cpus.len() >= threads)
        .max_by_key(|(_, (bytes, _))| *bytes)
    {
        return groups.swap_remove(i).1;
    }
    // A larger pool can span disjoint caches of equal core count. Fill the
    // largest cache first. Leave asymmetric or oversubscribed pools to Windows.
    let width = groups[0].1.len();
    if groups.iter().any(|(_, cpus)| cpus.len() != width) || groups.len() * width < threads {
        return vec![];
    }
    groups.sort_by_key(|(bytes, _)| std::cmp::Reverse(*bytes));
    let mut seen = 0usize;
    let mut selected = Vec::with_capacity(threads);
    for (_, cpus) in groups {
        for cpu in cpus {
            let mask = 1usize << cpu;
            if seen & mask != 0 {
                return vec![];
            }
            seen |= mask;
            if selected.len() < threads {
                selected.push(cpu);
            }
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefer_one_cache_then_disjoint_cores_for_large_pools() {
        let groups = vec![(32, vec![0, 2]), (96, vec![4, 6])];
        assert_eq!(select(2, groups.clone()), [4, 6]);
        assert_eq!(select(3, groups.clone()), [4, 6, 0]);
        assert_eq!(select(4, groups.clone()), [4, 6, 0, 2]);
        assert!(select(5, groups).is_empty());
        assert!(select(2, vec![(32, vec![0, 2])]).is_empty());
        assert!(select(3, vec![(32, vec![0, 2]), (32, vec![2, 4])]).is_empty());
        assert!(select(3, vec![(32, vec![0, 2]), (32, vec![4])]).is_empty());
    }
}
