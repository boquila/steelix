//! A real short-time Fourier transform. Power-of-two frames use radix 2.
//! For any other length, Bluestein's algorithm turns each frame into one
//! convolution. Its filter spectrum and phase factors are graph constants.
use super::*;
use rayon::prelude::*;

type Complex = [f32; 2];
const MAX_FRAME: usize = 1024;

fn phase(angle: f32) -> Complex {
    let (sin, cos) = angle.sin_cos();
    [cos, sin]
}

fn mul([a, b]: Complex, [c, d]: Complex) -> Complex {
    [a * c - b * d, a * d + b * c]
}

fn fft(x: &mut [Complex], roots: &[Complex]) {
    let m = roots.len();
    if m == 1 {
        return;
    }
    for i in 0..m {
        let j = i.reverse_bits() >> (usize::BITS - m.ilog2());
        if j > i {
            x.swap(i, j);
        }
    }
    let mut width = 2;
    while width <= m {
        for block in x.chunks_exact_mut(width) {
            let (lo, hi) = block.split_at_mut(width / 2);
            for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                let t = j * (m / width);
                let u = mul(roots[t], *b);
                let v = mul(roots[t + m / 2], *b);
                *b = [a[0] + v[0], a[1] + v[1]];
                *a = [a[0] + u[0], a[1] + u[1]];
            }
        }
        width *= 2;
    }
}

pub(super) fn prepare(ids: &mut Vec<usize>, slots: &mut Slots) -> Result<()> {
    ensure!((2..=4).contains(&ids.len()), "invalid STFT inputs");
    let n = if let Some(&id) = ids.get(3) {
        usize::try_from(slots.values[id].int()?)?
    } else {
        ids.get(2).map_or(0, |&i| slots.values[i].len())
    };
    ensure!(
        (1..=MAX_FRAME).contains(&n),
        "expected a constant STFT frame length in 1..=1024"
    );
    let m = if n.is_power_of_two() {
        n
    } else {
        (2 * n - 1).next_power_of_two()
    };
    let roots = (0..m)
        .map(|k| phase(-std::f32::consts::TAU * k as f32 / m as f32))
        .collect::<Vec<_>>();
    ids.resize(3, 0);
    let mut push = |data: Vec<Complex>| {
        ids.push(slots.add(Some(Value::new(vec![data.len(), 2], data.into_flattened()))));
    };
    if m != n {
        let mut chirp = Vec::with_capacity(n);
        let mut filter = vec![[0.; 2]; m];
        for i in 0..n {
            let t = i as f32;
            let [a, b] = phase(-std::f32::consts::PI * t * t / n as f32);
            chirp.push([a, b]);
            filter[i] = [a, -b];
            if i != 0 {
                filter[m - i] = [a, -b];
            }
        }
        fft(&mut filter, &roots);
        push(chirp);
        push(filter);
    }
    push(roots);
    Ok(())
}

pub(super) fn run(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    let (&[batch, samples] | &[batch, samples, 1]) = x[0].shape.as_slice() else {
        bail!("expected a real STFT signal")
    };
    let src = x[0].floats()?;
    let hop = usize::try_from(x[1].int()?)?;
    let n = x[3].shape[0];
    ensure!(hop > 0 && n <= samples, "invalid STFT frame");
    let window = optional(x, 2)
        .map(|v| {
            ensure!(v.shape.as_slice() == [n], "invalid STFT window");
            v.floats()
        })
        .transpose()?;
    let bins = if attr(node, "onesided", 1) != 0 {
        n / 2 + 1
    } else {
        n
    };
    let frames = (samples - n) / hop + 1;
    let shape: Shape = smallvec![batch, frames, bins, 2];
    let mut out = scratch.buffer(size(&shape)?);
    let roots = x.last().unwrap().floats()?.as_chunks::<2>().0;
    let m = roots.len();
    let chirp = x[3].floats()?.as_chunks::<2>().0;
    let filter = optional(x, 4)
        .map(Value::floats)
        .transpose()?
        .unwrap_or(&[])
        .as_chunks::<2>()
        .0;
    out.par_chunks_mut(2 * bins).enumerate().for_each_init(
        || [[0.; 2]; 2 * MAX_FRAME],
        |storage, (frame, row)| {
            let start = frame / frames * samples + frame % frames * hop;
            let buf = &mut storage[..m];
            for (i, &sample) in src[start..][..n].iter().enumerate() {
                let v = sample * window.map_or(1., |w| w[i]);
                buf[i] = if m == n {
                    [v, 0.]
                } else {
                    [v * chirp[i][0], v * chirp[i][1]]
                };
            }
            buf[n..].fill([0.; 2]);
            fft(buf, roots);
            if m == n {
                row.copy_from_slice(buf[..bins].as_flattened());
            } else {
                for (a, &b) in buf.iter_mut().zip(filter) {
                    *a = mul(*a, b);
                }
                // Inverse FFT via frequency reversal and scaling.
                fft(buf, roots);
                for (i, v) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *v = mul(buf[(m - i) % m], chirp[i]).map(|x| x / m as f32);
                }
            }
        },
    );
    Ok(scratch.value(shape, out))
}
