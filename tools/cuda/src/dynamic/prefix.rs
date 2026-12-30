//! Reuse task counts and arena offsets while shapes match. Tensor contents
//! are recomputed by the original kernels, even when a plan is reused.
use super::*;

pub(super) const PREFIX: u32 = 1 << 30;
const EXTRA: u32 = 1 << 29;

impl Context {
    // Following the descriptors and free list there are eight words per slot.
    // The first two words identify the captured arena and last instruction.
    // Then come per-command task counts and bounded allocator snapshots.
    #[inline(always)]
    fn checkpoint(self, i: u32) -> *mut u32 {
        if i >= self.slots() * 8 {
            self.fail();
            // The error flag must survive any subsequent store.
            return unsafe { self.state.add(3) };
        }
        let offset = 4 + (META + 4) * self.slots();
        unsafe { self.state.add((offset + i) as usize) }
    }
}

// Unique and NonZero execute normally between two replayable sequences.
// Earlier shape decisions still hold until an actual output count changes.
// From that point, the rest of the graph builds fresh descriptors.
#[inline(always)]
pub(super) fn check_count(c: Context, count: u32) {
    // SAFETY: word 0 is zero until a complete plan has been saved. When
    // valid, the old output descriptor is still in place before allocation.
    let captured = c.checkpoint(0);
    if unsafe { *captured == c.data_len && c.pc < *c.checkpoint(1) }
        && c.dst(0).dim((c.op == op::NONZERO) as u32) != count
    {
        unsafe {
            *captured = 0;
        }
    }
}

// One thread saves or restores the free list and active headers. Aliases
// refer to the same header and are handled in sequence.
#[device]
fn boundary(c: Context, at: u32, entry: u32, replay: bool) {
    let live = c.word(at + 3);
    let offset = entry & 0x7fff_ffff;
    let count = c.checkpoint(offset);
    let spans = if replay { unsafe { *count } } else { c.spans() };
    if live >= c.slots() || spans > live + 1 {
        c.fail();
        return;
    }
    if replay {
        c.set_spans(spans);
    } else {
        unsafe { *count = spans };
    }
    for i in 0..spans {
        let start = c.checkpoint(offset + 1 + 2 * i);
        let end = c.checkpoint(offset + 2 + 2 * i);
        // SAFETY: at most live+1 pairs follow the stored span count.
        unsafe {
            if replay {
                c.set_span(i, *start, *end);
            } else {
                (*start, *end) = c.span(i);
            }
        }
    }
    let headers = offset + 3 + 2 * live;
    for i in 0..live {
        let base = c.tensor(c.word(at + 4 + i)).base;
        if base > c.heap() {
            let size = c.checkpoint(headers + 2 * i);
            let refs = c.checkpoint(headers + 2 * i + 1);
            // SAFETY: one size and reference count per live slot.
            unsafe {
                if replay {
                    c.put(base - 2, *size);
                    c.put(base - 1, *refs);
                } else {
                    *size = c.load(base - 2);
                    *refs = c.load(base - 1);
                }
            }
        }
    }
    if !replay && entry >> 31 != 0 && c.error() == 0 {
        // Publish only the complete plan. Arena growth forces a fresh plan.
        unsafe {
            *c.checkpoint(1) = c.pc;
            *c.checkpoint(0) = c.data_len;
        }
    }
}

#[device]
pub(super) fn prepare_prefix(c: Context) {
    let at = c.stage & (EXTRA - 1);
    let indirect = c.stage & EXTRA != 0;
    let ordinal = if indirect { c.word(at) } else { at };
    // SAFETY: the encoder reserves one command slot per produced value.
    let replay = unsafe { *c.checkpoint(0) == c.data_len };
    if replay {
        if c.prev == 0 {
            unsafe { DeviceAtomicU32::from_ptr(c.state) }.store(0, Relaxed);
        }
        if c.error() != 0 {
            return;
        }
        c.dispatch(unsafe { *c.checkpoint(ordinal) });
        if c.op == op::SHAPE {
            ops::shape(c, c.arg(0), c.dst(0));
        }
    } else {
        let stage = if indirect { c.word(at + 1) } else { 0 };
        prepare_step(Context { stage, ..c });
        if c.error() != 0 {
            return;
        }
        unsafe {
            *c.checkpoint(ordinal) = c.tasks();
        }
    }
    if indirect {
        let entry = c.word(at + 2);
        if entry != 0 && c.error() == 0 {
            boundary(c, at, entry, replay);
        }
    }
}
