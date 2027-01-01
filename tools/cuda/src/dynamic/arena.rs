//! First-fit arena with reference-counted views and adjacent span coalescing.
use super::*;

impl Context {
    // The free spans follow the tensor descriptors. Unlike links between
    // distant data buffers, each lookup has an independent address.
    #[inline(always)]
    pub(super) fn spans(self) -> u32 {
        let n = unsafe { *self.state.add(2) };
        if n > 2 * self.slots() {
            self.fail();
            return 0;
        }
        n
    }

    #[inline(always)]
    pub(super) fn set_spans(self, n: u32) {
        unsafe { *self.state.add(2) = n };
    }

    #[inline(always)]
    pub(super) fn span(self, i: u32) -> (u32, u32) {
        // Every reader uses an index below spans(), at most two per slot.
        let at = 4 + META * self.slots() + 2 * i;
        unsafe {
            (
                *self.state.add(at as usize),
                *self.state.add(at as usize + 1),
            )
        }
    }

    #[inline(always)]
    pub(super) fn set_span(self, i: u32, start: u32, end: u32) {
        if i >= 2 * self.slots() {
            self.fail();
            return;
        }
        let at = 4 + META * self.slots() + 2 * i;
        unsafe {
            *self.state.add(at as usize) = start;
            *self.state.add(at as usize + 1) = end;
        }
    }

    #[inline(always)]
    fn remove_span(self, n: u32, i: u32) {
        if i + 1 < n {
            let (lo, hi) = self.span(n - 1);
            self.set_span(i, lo, hi);
        }
        self.set_spans(n - 1);
    }

    pub(super) fn release(self, t: Tensor) {
        if t.base <= self.heap() {
            return;
        }
        let p = t.base - 2;
        let refs = self.load(p + 1);
        if refs == 0 {
            self.fail();
            return;
        }
        if refs != 1 {
            self.put(p + 1, refs - 1);
            return;
        }
        let n = self.spans();
        let q = p + self.load(p);
        let (mut start, mut end) = (p, q);
        let (mut left, mut right) = (n, n);
        for i in 0..n {
            let (lo, hi) = self.span(i);
            if hi == p {
                start = lo;
                left = i;
            }
            if lo == q {
                end = hi;
                right = i;
            }
        }
        // Replace either neighbor, removing the second if both touch.
        // Removal swaps the final entry into the higher of the two indices.
        let at = left.min(right);
        if at == n {
            self.set_spans(n + 1);
        } else if left.max(right) != n {
            self.remove_span(n, left.max(right));
        }
        self.set_span(at, start, end);
    }

    #[inline(always)]
    pub(super) fn view(self, j: u32, t: Tensor) {
        if t.base > self.heap() {
            self.put(t.base - 1, self.load(t.base - 1) + 1);
        }
        self.save(j, t);
    }

    pub(super) fn reserve(self, mut t: Tensor) -> Tensor {
        if t.rank > 8 {
            self.fail();
            return Tensor::empty();
        }
        // Empty axes do not exempt the other dimensions from the stride limit.
        let mut n = 1u32;
        let mut empty = false;
        for i in 0..t.rank {
            let d = t.dim(i);
            if (n as u64) * (d as u64) > LIMIT as u64 {
                self.fail();
                return Tensor::empty();
            }
            n *= d.max(1);
            empty |= d == 0;
        }
        t.len = if empty { 0 } else { n };
        t.base = 0;
        if empty {
            return t;
        }
        let words = n << (t.wide() as u32);
        let need = (words + 5) & !3;
        let count = self.spans();
        // Keep the original lowest-address first-fit allocation policy.
        let (mut chosen, mut p, mut end) = (count, self.data_len, 0);
        for i in 0..count {
            let (lo, hi) = self.span(i);
            if lo < p && hi - lo >= need {
                chosen = i;
                p = lo;
                end = hi;
            }
        }
        if chosen == count {
            self.signal(0x4000_0000 | need);
            return Tensor::empty();
        }
        if p + need == end {
            self.remove_span(count, chosen);
        } else {
            self.set_span(chosen, p + need, end);
        }
        self.put(p, need);
        self.put(p + 1, 1);
        t.base = p + 2;
        t
    }

    #[inline(always)]
    pub(super) fn alloc(self, j: u32, t: Tensor) -> Tensor {
        let v = self.reserve(t);
        self.save(j, v);
        v
    }

    pub(super) fn finish(self, pc: u32) -> u32 {
        let first = pc + HEADER + self.word(pc + 1) + self.word(pc + 2);
        let end = first + self.word(pc + 3);
        for id in first..end {
            self.release(self.tensor(self.word(id)));
        }
        end
    }

    pub(super) fn begin(self) {
        if self.prev == 0 {
            unsafe { DeviceAtomicU32::from_ptr(self.state) }.store(0, Relaxed);
            self.set_spans(1);
            self.set_span(0, self.heap(), self.data_len);
        } else if self.prev != 1 << 31 && self.error() == 0 {
            // Inline releases skip the dependent reads of the previous
            // instruction's arities and slot list. Preserve release order.
            if self.prev & (1 << 31) == 0 {
                self.finish(self.prev - 1);
            } else {
                self.release(self.tensor(self.prev & 0x7fff));
                let second = (self.prev >> 15) & 0x7fff;
                if second != 0 {
                    self.release(self.tensor(second));
                }
            }
        }
    }
}
