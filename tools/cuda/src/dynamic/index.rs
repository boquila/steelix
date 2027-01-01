//! Dynamic index operations. Shapes, permutations and validation stay on device.
use super::*;

const TILE: u32 = 512;
const END: u32 = u32::MAX;
const HEAD: u32 = 1 << 31;
const LIMIT: u32 = 1 << 28;

// Bound suffix products too, including shapes with an empty leading axis.
#[inline(always)]
pub(super) fn valid(x: Tensor) -> bool {
    if x.rank > 8 || !matches!(x.kind, F32 | F64 | I64 | BOOL) {
        return false;
    }
    let mut size = 1u32;
    let mut empty = false;
    for d in 0..x.rank {
        let dim = x.dim(d);
        if (size as u64) * (dim as u64) > LIMIT as u64 {
            return false;
        }
        size *= dim.max(1);
        empty |= dim == 0;
    }
    x.len == if empty { 0 } else { size }
}

#[inline(always)]
fn rounds(width: u32) -> u32 {
    32 - (width.saturating_sub(1) / TILE).leading_zeros()
}

#[inline(always)]
fn scatter_shape(c: Context, x: Tensor, idx: Tensor, updates: Tensor) -> bool {
    if !valid(idx)
        || !valid(updates)
        || idx.kind != I64
        || updates.kind != x.kind
        || c.attr(3) as u32 > 4
        || (x.kind == BOOL && c.attr(3) != 0)
    {
        return false;
    }
    if c.op == op::SCATTERND {
        if idx.rank == 0 {
            return false;
        }
        let prefix = idx.rank - 1;
        let k = idx.dim(prefix);
        if k == 0 || k > x.rank || updates.rank != prefix + x.rank - k {
            return false;
        }
        for d in 0..updates.rank {
            let expected = if d < prefix {
                idx.dim(d)
            } else {
                x.dim(d - prefix + k)
            };
            if expected != updates.dim(d) {
                return false;
            }
        }
    } else {
        if x.rank == 0 || idx.rank != x.rank || updates.rank != x.rank {
            return false;
        }
        let axis = c.axis(c.attr(0), x.rank);
        if c.error() != 0 {
            return false;
        }
        for d in 0..x.rank {
            if idx.dim(d) != updates.dim(d) || (d != axis && idx.dim(d) > x.dim(d)) {
                return false;
            }
        }
    }
    true
}

#[device]
pub(super) fn prepare_index(c: Context) {
    let x = c.arg(0);
    let n = x.len;
    let outputs = c.outputs();
    if !valid(x) || outputs == 0 {
        c.fail();
        return;
    }
    if c.op == op::CUMSUM {
        let dim = c.arg(1);
        if c.inputs() != 2
            || outputs != 1
            || x.kind == BOOL
            || !valid(dim)
            || dim.kind != I64
            || dim.len != 1
        {
            c.fail();
            return;
        }
        // Check before narrowing. A malformed i64 axis must not wrap to a valid i32.
        let a = c.read_i(dim, 0);
        if a < -(x.rank as i64) || a >= x.rank as i64 {
            c.fail();
            return;
        }
        let axis = c.axis(a as i32, x.rank);
        c.alloc(0, x);
        c.dispatch(n / x.dim(axis).max(1));
        return;
    }
    if c.op == op::SCATTERELEMENTS || c.op == op::SCATTERND {
        let idx = c.arg(1);
        let updates = c.arg(2);
        if c.inputs() != 3
            || outputs != 1
            || !scatter_shape(c, x, idx, updates)
            || (n == 0 && updates.len != 0)
        {
            c.fail();
            return;
        }
        let (_, rows, count) = scatter_size(c, x, idx);
        if c.scratch(rows + if c.attr(3) == 0 { 0 } else { count }) {
            c.alloc(0, x);
            c.dispatch(n);
        }
        return;
    }
    if c.in_loop() {
        c.fail();
        return;
    }
    if c.op == op::TOPK {
        let k = c.arg(1);
        if c.inputs() != 2
            || outputs != 2
            || x.rank == 0
            || c.attr(4) as u32 > 1
            || !valid(k)
            || k.kind != I64
            || k.len != 1
        {
            c.fail();
            return;
        }
        let axis = c.axis(c.attr(0), x.rank);
        let width = x.dim(axis);
        let count = c.read_i(k, 0);
        if c.error() != 0 || count < 0 || count > width as i64 {
            c.fail();
            return;
        }
        if count != 0 && width > 1 && !c.scratch(if width <= TILE { n } else { n * 2 }) {
            return;
        }
        let mut y = x;
        y.set(axis, count as u32);
        c.alloc(0, y);
        if c.error() != 0 {
            return;
        }
        y.kind = I64;
        c.alloc(1, y);
    } else {
        let valid_outputs = match c.op {
            op::UNIQUE => {
                outputs <= 4
                    && (c.attr(7) & 256 == 0 || (x.rank == 1 && matches!(c.attr(0), -1 | 0)))
            }
            op::NONZERO => outputs == 1,
            _ => false,
        };
        if c.inputs() != 1 || !valid_outputs {
            c.fail();
            return;
        }
        // Allocate actual outputs in stage 15 once the compacted length is known.
        let ids = if c.op == op::UNIQUE { n } else { 0 };
        if !c.scratch(ids + n + n.div_ceil(128)) {
            return;
        }
    }
    c.dispatch(n);
}

// Preserve full integer precision. The sign of a floating-point zero is
// ignored for comparison only. NaNs sort last and each starts a new group.
#[inline(always)]
pub(super) fn key(c: Context, x: Tensor, i: u32) -> i64 {
    let bits = match x.kind {
        F32 => (c.read_f(x, i) as f64).to_bits(),
        F64 => c.read_d(x, i).to_bits(),
        _ => return c.read_i(x, i),
    };
    let mag = (bits & i64::MAX as u64) as i64;
    if mag > 0x7ff0_0000_0000_0000 {
        i64::MAX
    } else if bits >> 63 != 0 {
        -mag
    } else {
        mag
    }
}

#[inline(always)]
fn before(a: i64, i: u32, b: i64, j: u32, desc: bool) -> bool {
    if i == END || j == END || a == b {
        i < j
    } else {
        (a < b) != desc
    }
}

// At every stage the two halves of tmp have disjoint readers and writers.
// Each offset's rank in its sibling run completes its destination rank.
#[device]
fn merge(c: Context, x: Tensor, width: u32, desc: bool, stage: u32, i: u32) {
    let to = ((rounds(width) - stage) & 1) * x.len;
    let src = x.len - to;
    let span = TILE << (stage - 1);
    let col = i % width.max(1);
    let row = i - col;
    let run = col & !(span - 1);
    let at = c.tmp(src + i);
    let value = key(c, x, at);
    let other = row + (run ^ span);
    let mut lo = other;
    let mut hi = (row + width).min(other + span);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let j = c.tmp(src + mid);
        if before(key(c, x, j), j, value, at, desc) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let dest = row + (run & !span) + (col & (span - 1)) + (lo - other);
    c.set_tmp(to + dest, at);
}

#[device]
fn sort(c: Context, x: Tensor, width: u32, stride: u32, desc: bool) {
    static mut KEYS: SharedArray<i64, 512> = SharedArray::UNINIT;
    static mut IDS: SharedArray<u32, 512> = SharedArray::UNINIT;
    let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let ids = unsafe { SharedArray::as_raw_mut_ptr(&raw mut IDS) };
    let depth = rounds(width);
    let offset = (depth & 1) * x.len;
    // The host schedules twelve merge passes. For wider rows, one block
    // owns several adjacent tiles and performs their first merges locally.
    let extra = depth.saturating_sub(12);
    let span = TILE << extra;
    let groups = width.div_ceil(span.max(1)).max(1);
    let mut group = block();
    while group < (x.len / width.max(1)) * groups {
        let row = group / groups;
        let first = group % groups * span;
        let end = (first + span).min(width);
        let base = row / stride.max(1) * width * stride + row % stride.max(1);
        let mut col = first;
        while col < end {
            let valid = (end - col).min(TILE);
            let padded = 1u32 << (32 - (valid - 1).leading_zeros());
            let mut j = lane();
            // SAFETY: padded is a power of two in 1..=512. Every lane
            // initializes disjoint pairs, including the padding sentinels.
            while j < padded {
                let at = if j < valid {
                    base + (col + j) * stride
                } else {
                    END
                };
                unsafe {
                    *ids.add(j as usize) = at;
                    *keys.add(j as usize) = if at == END { 0 } else { key(c, x, at) };
                }
                j += 128;
            }
            thread::sync_threads();
            let mut size = 2;
            while size <= padded {
                let mut gap = size / 2;
                while gap != 0 {
                    let mut pair = lane();
                    while pair < padded / 2 {
                        let p = (pair + (pair & !(gap - 1))) as usize;
                        let q = p + gap as usize;
                        // SAFETY: gap is a power of two below padded. The
                        // inserted low bit makes these pairs disjoint.
                        unsafe {
                            let (a, b) = (*keys.add(p), *keys.add(q));
                            let (i, j) = (*ids.add(p), *ids.add(q));
                            if before(b, j, a, i, desc) != ((p as u32 & size) != 0) {
                                *keys.add(p) = b;
                                *keys.add(q) = a;
                                *ids.add(p) = j;
                                *ids.add(q) = i;
                            }
                        }
                        pair += 128;
                    }
                    thread::sync_threads();
                    gap /= 2;
                }
                size *= 2;
            }
            let mut j = lane();
            while j < valid {
                c.set_tmp(offset + row * width + col + j, unsafe {
                    *ids.add(j as usize)
                });
                j += 128;
            }
            thread::sync_threads();
            col += TILE;
        }
        let mut stage = 1;
        while stage <= extra {
            let mut j = first + lane();
            while j < end {
                merge(c, x, width, desc, stage, row * width + j);
                j += 128;
            }
            thread::sync_threads();
            stage += 1;
        }
        group += blocks();
    }
}

// Inclusive scan across exactly four warps. The final barrier also protects
// the shared counts when a physical block moves to its next logical chunk.
#[inline(always)]
fn prefix(value: u32) -> u32 {
    static mut COUNTS: SharedArray<u32, 4> = SharedArray::UNINIT;
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let mut sum = value;
    let local = lane() & 31;
    for i in 0..5 {
        let prev = warp::shuffle_up(sum, 1 << i);
        if local >= 1 << i {
            sum += prev;
        }
    }
    // SAFETY: warp IDs are 0..4 and one lane per warp writes its total.
    let warp = lane() / 32;
    if local == 31 {
        unsafe { *counts.add(warp as usize) = sum };
    }
    thread::sync_threads();
    for i in 0..3 {
        if i < warp {
            sum += unsafe { *counts.add(i as usize) };
        }
    }
    thread::sync_threads();
    sum
}

#[device]
fn scan(c: Context, flags: u32, n: u32) {
    let mut group = block();
    while group < n.div_ceil(128) {
        let i = group * 128 + lane();
        let flag = if i < n { c.tmp(flags + i) } else { 0 };
        let sum = prefix(flag);
        if i < n {
            c.set_tmp(flags + i, sum | (flag << 31));
        }
        if lane() == 127 {
            c.set_tmp(flags + n + group, sum);
        }
        group += blocks();
    }
}

// One cooperative block, including for n == 0. Only its last lane touches
// the arena, after the total number of selected entries becomes available.
#[device]
fn offsets(c: Context, x: Tensor, flags: u32) {
    let count = x.len.div_ceil(128);
    let chunk = count.div_ceil(128);
    let start = flags + x.len + lane() * chunk;
    let end = (start + chunk).min(flags + x.len + count);
    let mut total = 0;
    for i in start..end {
        total += c.tmp(i);
    }
    let sum = prefix(total);
    let mut offset = sum - total;
    for i in start..end {
        offset += c.swap_tmp(i, offset);
    }
    if lane() != 127 {
        return;
    }
    prefix::check_count(c, sum);
    if c.op == op::NONZERO {
        let mut y = Tensor::scalar(I64);
        y.rank = 2;
        y.set(0, x.rank);
        y.set(1, sum);
        c.alloc(0, y);
    } else {
        let mut y = Tensor::scalar(x.kind);
        y.rank = 1;
        for j in 0..c.outputs() {
            y.set(0, if j == 2 { x.len } else { sum });
            c.alloc(j, y);
            if c.error() != 0 {
                return;
            }
            y.kind = I64;
        }
    }
}

#[inline(always)]
fn rank(c: Context, n: u32, flags: u32, pos: u32) -> u32 {
    let accum = c.tmp(flags + n + pos / 128) + (c.tmp(flags + pos) & !HEAD);
    if accum == 0 {
        c.fail();
        return 0;
    }
    accum - 1
}

#[inline(always)]
fn mark(c: Context, x: Tensor, i: u32) {
    if c.op == op::NONZERO {
        c.set_tmp(i, (key(c, x, i) != 0) as u32);
    } else {
        let at = c.tmp(i);
        let v = key(c, x, at);
        let head = i == 0
            || (v == i64::MAX && matches!(x.kind, F32 | F64))
            || key(c, x, c.tmp(i - 1)) != v;
        let pos = if c.attr(7) & 128 == 0 { at } else { i };
        c.set_tmp(x.len + pos, head as u32);
    }
}

#[device]
fn unique(c: Context, x: Tensor, i: u32) {
    let at = c.tmp(i);
    let sorted = c.attr(7) & 128 != 0;
    let mut pos = if sorted { i } else { at };
    let head = c.tmp(x.len + pos) & HEAD != 0;
    let outputs = c.outputs();
    if !head {
        if outputs < 3 {
            return;
        }
        if !sorted {
            // The first occurrence supplies the group number in input order.
            let v = key(c, x, at);
            let mut lo = 0;
            let mut hi = i;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if key(c, x, c.tmp(mid)) < v {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            pos = c.tmp(lo);
        }
    }
    let group = rank(c, x.len, x.len, pos);
    if outputs >= 3 {
        c.put_i(c.dst(2), at, group as i64);
    }
    if head {
        c.copy_elem(c.dst(0), group, x, at);
        if outputs >= 2 {
            c.put_i(c.dst(1), group, at as i64);
        }
        if outputs == 4 {
            // Binary-search the end of long runs instead of scanning them
            // serially. A NaN is always its own group.
            let v = key(c, x, at);
            let mut lo = i + 1;
            if !(v == i64::MAX && matches!(x.kind, F32 | F64))
                && lo < x.len
                && key(c, x, c.tmp(lo)) == v
            {
                let mut hi = x.len;
                lo += 1;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if key(c, x, c.tmp(mid)) == v {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            c.put_i(c.dst(3), group, (lo - i) as i64);
        }
    }
}

#[inline(always)]
fn nonzero(c: Context, x: Tensor, i: u32) {
    if c.tmp(i) & HEAD != 0 {
        let y = c.dst(0);
        let col = rank(c, x.len, 0, i);
        let mut pos = i;
        let mut d = x.rank;
        while d > 0 {
            d -= 1;
            let dim = x.dim(d).max(1);
            c.put_i(y, d * y.dim(1) + col, (pos % dim) as i64);
            pos /= dim;
        }
    }
}

// ScatterND updates a contiguous slice per tuple. Share one chain per
// slice, rather than repeating the tuple lookup for every channel.
#[inline(always)]
fn scatter_size(c: Context, x: Tensor, idx: Tensor) -> (u32, u32, u32) {
    if c.op == op::SCATTERND {
        let k = idx.dim(idx.rank.saturating_sub(1)).max(1);
        let inner = c.product(x, k, x.rank);
        (inner, x.len / inner.max(1), idx.len / k)
    } else {
        (1, x.len, idx.len)
    }
}

#[inline(always)]
fn bound(c: Context, v: i64, size: u32) -> u32 {
    let width = size as i64;
    if v < -width || v >= width {
        c.fail();
        return END;
    }
    if v < 0 { (v + width) as u32 } else { v as u32 }
}

#[device]
fn destination(c: Context, x: Tensor, idx: Tensor, i: u32) -> u32 {
    if c.op == op::SCATTERND {
        let k = idx.dim(idx.rank.saturating_sub(1));
        let mut row = 0;
        for d in 0..k {
            let j = bound(c, c.read_i(idx, i * k + d), x.dim(d));
            if j == END {
                return END;
            }
            row = row * x.dim(d) + j;
        }
        return row;
    }
    let axis = c.axis(c.attr(0), x.rank);
    let index = bound(c, c.read_i(idx, i), x.dim(axis));
    if index == END {
        return END;
    }
    let mut rem = i;
    let mut stride = 1;
    let mut dest = 0;
    let mut d = x.rank;
    while d != 0 {
        d -= 1;
        let dim = idx.dim(d).max(1);
        dest += stride * if d == axis { index } else { rem % dim };
        rem /= dim;
        stride *= x.dim(d);
    }
    dest
}

// Each old list head either stays first or moves one link forward.
// The final increasing order exactly matches serial floating-point updates.
#[inline(always)]
fn insert(c: Context, rows: u32, count: u32, dest: u32, index: u32) {
    if dest >= rows {
        c.fail();
        return;
    }
    if c.attr(3) == 0 {
        // Last write wins. No link storage or chain walk is required.
        c.min_tmp(dest, count - 1 - index);
        return;
    }
    let mut p = dest;
    let mut j = index;
    for _ in 0..count {
        let old = c.min_tmp(p, j);
        if old == END {
            return;
        }
        if old == j || old >= count {
            break;
        }
        p = rows + j.min(old);
        j = j.max(old);
    }
    c.fail();
}

#[device]
fn apply_updates(
    c: Context,
    x: Tensor,
    updates: Tensor,
    inner: u32,
    rows: u32,
    count: u32,
    i: u32,
) {
    let y = c.dst(0);
    let mode = c.attr(3);
    let col = i % inner.max(1);
    let mut j = c.tmp(i / inner.max(1));
    if j == END {
        c.copy_elem(y, i, x, i);
        return;
    }
    if j >= count {
        c.fail();
        return;
    }
    if mode == 0 {
        c.copy_elem(y, i, updates, (count - 1 - j) * inner + col);
        return;
    }
    let mut f = 0.0;
    let mut d = 0.0;
    let mut v = 0;
    match x.kind {
        F32 => f = c.read_f(x, i),
        F64 => d = c.read_d(x, i),
        _ => v = c.read_i(x, i),
    }
    while j < count {
        let at = j * inner + col;
        // Preserve the newer value on a tie, including signed zeros and NaNs.
        match x.kind {
            F32 => {
                let b = c.read_f(updates, at);
                f = match mode {
                    1 if f < b => f,
                    2 if f > b => f,
                    3 => f + b,
                    4 => f * b,
                    _ => b,
                };
            }
            F64 => {
                let b = c.read_d(updates, at);
                d = match mode {
                    1 if d < b => d,
                    2 if d > b => d,
                    3 => d + b,
                    4 => d * b,
                    _ => b,
                };
            }
            _ => {
                let b = c.read_i(updates, at);
                v = match mode {
                    1 => v.min(b),
                    2 => v.max(b),
                    3 => v.wrapping_add(b),
                    _ => v.wrapping_mul(b),
                };
            }
        }
        let next = c.tmp(rows + j);
        if next <= j || (next != END && next >= count) {
            c.fail();
            return;
        }
        j = next;
    }
    match x.kind {
        F32 => c.put_f(y, i, f),
        F64 => c.put_d(y, i, d),
        _ => c.put_i(y, i, v),
    }
}

#[device]
fn scatter(c: Context, x: Tensor) {
    let idx = c.arg(1);
    let (inner, rows, count) = scatter_size(c, x, idx);
    let step = blocks() * 128;
    if c.in_loop() || c.stage == 1 {
        let end = rows + if c.attr(3) == 0 { 0 } else { count };
        let mut i = global();
        while i < end {
            c.set_tmp(i, END);
            i += step;
        }
    }
    // Loop bodies run in exactly one block. Outside loops the three passes
    // are distinct launches on the same stream.
    if c.in_loop() {
        thread::sync_threads();
    }
    if c.in_loop() || c.stage == 2 {
        let mut i = global();
        while i < count {
            let dest = destination(c, x, idx, i);
            // Validate tuples even when all referenced slices are empty.
            if dest != END && inner != 0 {
                insert(c, rows, count, dest, i);
            }
            i += step;
        }
    }
    if c.in_loop() {
        thread::sync_threads();
    }
    if c.in_loop() || c.stage == 3 {
        let updates = c.arg(2);
        let mut i = global();
        while i < x.len {
            apply_updates(c, x, updates, inner, rows, count, i);
            i += step;
        }
    }
}

#[device]
fn cumsum(c: Context, x: Tensor) {
    let y = c.dst(0);
    let axis = c.axis(c.read_i(c.arg(1), 0) as i32, x.rank);
    let width = x.dim(axis);
    let stride = c.product(x, axis + 1, x.rank).max(1);
    let exclusive = c.attr(7) & 1 != 0;
    let reverse = c.attr(7) & 2 != 0;
    let mut row = global();
    while row < c.tasks() {
        let base = row / stride * width * stride + row % stride;
        let mut f = 0.0;
        let mut d = 0.0;
        let mut v = 0i64;
        for j in 0..width {
            let col = if reverse { width - 1 - j } else { j };
            let p = base + col * stride;
            match x.kind {
                F32 => {
                    let next = f + c.read_f(x, p);
                    c.put_f(y, p, if exclusive { f } else { next });
                    f = next;
                }
                F64 => {
                    let next = d + c.read_d(x, p);
                    c.put_d(y, p, if exclusive { d } else { next });
                    d = next;
                }
                _ => {
                    let next = v.wrapping_add(c.read_i(x, p));
                    c.put_i(y, p, if exclusive { v } else { next });
                    v = next;
                }
            }
        }
        row += blocks() * 128;
    }
}

#[device]
pub(super) fn run_index(c: Context) {
    let x = c.arg(0);
    if thread::blockDim_x() != 128
        || blocks() == 0
        || blocks() > 1 << 20
        || ((c.stage == 15 || c.in_loop()) && blocks() != 1)
        || x.len > LIMIT
        || x.rank > 8
    {
        c.fail();
        return;
    }
    if c.op == op::CUMSUM {
        cumsum(c, x);
        return;
    }
    if c.op == op::SCATTERELEMENTS || c.op == op::SCATTERND {
        scatter(c, x);
        return;
    }
    let n = x.len;
    let flags = if c.op == op::UNIQUE { n } else { 0 };
    if c.stage == 15 {
        offsets(c, x, flags);
        return;
    }
    if n == 0 {
        return;
    }
    if c.stage == 14 {
        scan(c, flags, n);
        return;
    }
    let mut width = n;
    let mut stride = 1;
    let mut count = 0;
    if c.op == op::TOPK {
        let axis = c.axis(c.attr(0), x.rank);
        width = x.dim(axis).max(1);
        stride = c.product(x, axis + 1, x.rank).max(1);
        count = c.dst(0).dim(axis);
        if count == 0 || (width == 1 && c.stage < 13) {
            return;
        }
    }
    let desc = c.op == op::TOPK && c.attr(4) != 0;
    if c.stage == 0 {
        sort(c, x, width, stride, desc);
        return;
    }
    let step = blocks() * 128;
    let mut i = global();
    if c.stage <= 12 {
        let depth = rounds(width);
        let stage = c.stage + depth.saturating_sub(12);
        if stage <= depth {
            while i < n {
                merge(c, x, width, desc, stage, i);
                i += step;
            }
        }
    } else if c.op == op::TOPK {
        // Walk only the requested columns, even for small k in wide rows.
        let values = c.dst(0);
        let indices = c.dst(1);
        while i < values.len {
            let row = i / count.max(1);
            let col = i % count.max(1);
            let at = if width == 1 {
                i
            } else {
                c.tmp(row * width + col)
            };
            let p = row / stride * count * stride + row % stride + col * stride;
            c.copy_elem(values, p, x, at);
            c.put_i(indices, p, (at / stride % width.max(1)) as i64);
            i += step;
        }
    } else {
        while i < n {
            if c.stage == 13 {
                mark(c, x, i);
            } else if c.op == op::NONZERO {
                nonzero(c, x, i);
            } else {
                unique(c, x, i);
            }
            i += step;
        }
    }
}
