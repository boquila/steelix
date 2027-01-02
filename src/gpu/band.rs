//! Pack a narrow column span per output of a constant matrix. This
//! preserves K order and the full precision of every nonzero weight.
use super::{Command, Kernel};
use crate::backend::{Op, Plan, Slot};

pub(super) fn columns(k: usize, n: usize, weights: &[f32]) -> Option<Vec<f32>> {
    if !(128..=2048).contains(&k) || !(16..256).contains(&n) || weights.len() != k * n {
        return None;
    }
    // Keep signed zeros, infinities and NaNs inside each span.
    let mut bounds = [0; 256];
    let mut width = 1;
    for (col, start) in bounds[..n].iter_mut().enumerate() {
        let v = |p: &usize| weights[p * n + col].to_bits() != 0;
        let Some(first) = (0..k).find(v) else {
            continue;
        };
        let last = (first..k).rfind(v)?;
        *start = first;
        width = width.max(last - first + 1);
        if width > 64 || width > k / 8 {
            return None;
        }
    }
    // Clamp late columns into the last legal span, filling out the
    // left edge with the original zeros from that column.
    let mut w = vec![0.; n * (width + 1)];
    for j in 0..n {
        let offset = bounds[j].min(k - width);
        w[j] = offset as f32;
        for q in 0..width {
            w[(q + 1) * n + j] = weights[(offset + q) * n + j];
        }
    }
    Some(w)
}

// Match only complete matrices with one private constant. Wider products
// may already have a compact row map or a fused projection store.
pub(super) fn pack(p: &mut Plan, uses: &[usize]) -> Vec<usize> {
    let mut selected = Vec::new();
    for (i, s) in p.steps.iter().enumerate() {
        if let Op::MatMul { m, k, n } = s.op
            && let [x, id] = s.src[..]
            && m >= 32
            && n < 256
            && m.checked_mul(n) == Some(s.len)
            && p.slots[s.dst].size == s.len
            && m.checked_mul(k) == Some(p.slots[x].size)
            && uses[id] == 1
            && let Some(data) = p.slots[id].initial.as_deref()
            && let Some(packed) = columns(k, n, data)
        {
            p.slots[id] = Slot {
                size: packed.len(),
                initial: Some(packed),
            };
            selected.push(i);
        }
    }
    selected
}

pub(super) fn bind(c: &mut Command<'_>, slots: &[Slot]) {
    let Kernel::Standard(s) = c.kernel else {
        unreachable!()
    };
    let Op::MatMul { m, k, n } = s.op else {
        unreachable!()
    };
    // The first row contains the offset of each column.
    let width = slots[c.src[1]].size / n - 1;
    c.kernel = Kernel::Banded([m, k, n, width]);
}

pub(super) fn shader([m, k, n, width]: [usize; 4]) -> (String, [u32; 2]) {
    let lanes = n.next_power_of_two().max(128);
    let groups = m.min(65535);
    // The entire input row fits in at most 8 KiB of workgroup memory.
    // Multiplying a non-finite value by any discarded zero would have
    // produced NaN. Track both ends of that range once per input row.
    (
        format!(
            r#"
        @group(0) @binding(0) var<storage, read> a:array<f32>;
        @group(0) @binding(1) var<storage, read> w:array<f32>;
        @group(0) @binding(2) var<storage, read_write> dst:array<f32>;
        var<workgroup> samples:array<f32,{k}>;
        var<workgroup> low:atomic<u32>;
        var<workgroup> high:atomic<u32>;
        @compute @workgroup_size({lanes}) fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) j:u32){{
            let i=g.x+g.y*{groups}u;
            if(i>={m}u){{return;}}
            if(j==0u){{
                atomicStore(&low,{k}u);
                atomicStore(&high,0u);
            }}
            workgroupBarrier();
            for(var p=j;p<{k}u;p+={lanes}u){{
                let x=a[i*{k}u+p];
                samples[p]=x;
                if((bitcast<u32>(x)&0x7f800000u)==0x7f800000u){{
                    atomicMin(&low,p);
                    atomicMax(&high,p+1u);
                }}
            }}
            workgroupBarrier();
            if(j>={n}u){{return;}}
            let base=u32(w[j]);
            var sum=0.0;
            for(var q=0u;q<{width}u;q++){{
                sum=fma(samples[base+q],w[(q+1u)*{n}u+j],sum);
            }}
            // Adding +0 to a tiny negative result rounded to -0 can
            // change its sign. All omitted coefficients are positive zero.
            if(bitcast<u32>(sum)==0x80000000u){{
                for(var t=base+{width}u;t<{k}u;t++){{
                    if(bitcast<u32>(samples[t])<0x80000000u){{sum=0.0;break;}}
                }}
            }}
            let invalid=atomicLoad(&low)<base || atomicLoad(&high)>base+{width}u;
            let bits=0x7fc00000u;
            dst[i*{n}u+j]=select(sum,bitcast<f32>(bits),invalid);
        }}"#
        ),
        [groups as u32, m.div_ceil(groups) as u32],
    )
}

#[cfg(test)]
mod tests;
