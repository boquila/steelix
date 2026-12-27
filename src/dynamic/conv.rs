//! One-dimensional convolutions share the matrix kernels. A transposed
//! filter has one output row per stride phase, so no zeros are inserted
//! between samples and overlapping windows need no atomics.
use super::*;
use crate::backend::Op;
use rayon::prelude::*;

pub(super) struct Plan {
    pub groups: usize,
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub pad: usize,
    pub pitch: usize,
    pub crop: usize,
    pub delta: i64,
}

pub(super) fn prepare(n: &Node, inputs: &mut [usize], slots: &mut Slots) -> Result<Plan> {
    ensure!(
        (2..=3).contains(&inputs.len())
            && n.output.len() == 1
            && matches!(n.string("auto_pad", b"NOTSET"), b"NOTSET" | b"VALID")
            && n.attr("output_shape").is_none(),
        "expected 1D convolution with explicit pads"
    );
    let w = &slots.values[inputs[1]];
    let list = |key| n.attr(key).map(|a| a.ints.as_slice());
    let one = |key, default| -> Result<usize> {
        match list(key) {
            Some(&[x]) => Ok(usize::try_from(x)?),
            None => Ok(default),
            _ => bail!("expected a single {key} value"),
        }
    };
    let kernel = one("kernel_shape", w.shape.last().copied().unwrap_or(0))?;
    let groups = usize::try_from(attr(n, "group", 1))?;
    let stride = one("strides", 1)?;
    let dilation = one("dilations", 1)?;
    let &[left, right] = list("pads").unwrap_or(&[0, 0]) else {
        bail!("expected two pads")
    };
    ensure!(
        [kernel, groups, stride, dilation]
            .iter()
            .all(|v| (1..=MAX_ELEMENTS).contains(v))
            && (0..=MAX_ELEMENTS as i64).contains(&left)
            && (0..=MAX_ELEMENTS as i64).contains(&right),
        "invalid convolution dimensions"
    );
    let extent = size(&[kernel, dilation])? - dilation + 1;
    if n.op == "Conv" {
        return Ok(Plan {
            groups,
            kernel,
            stride,
            dilation,
            pad: left as usize,
            pitch: 1,
            crop: 0,
            delta: left + right + stride as i64 - extent as i64,
        });
    }

    let tail = one("output_padding", 0)?;
    let &[channels, filters, width] = w.shape.as_slice() else {
        bail!("expected constant ConvTranspose filter")
    };
    ensure!(
        channels > 0
            && filters > 0
            && channels.is_multiple_of(groups)
            && width == kernel
            && tail < stride.max(dilation),
        "invalid transposed convolution"
    );
    let depth = channels / groups;
    let taps = extent.div_ceil(stride);
    let shape: Shape = smallvec![size(&[groups, filters, stride])?, depth, taps];
    let mut packed = vec![0.; size(&shape)?];
    let src = w.floats()?;
    for c in 0..channels {
        for f in 0..filters {
            for j in 0..kernel {
                let t = j * dilation;
                let row = (c / depth * filters + f) * stride + t % stride;
                packed[(row * depth + c % depth) * taps + taps - 1 - t / stride] =
                    src[(c * filters + f) * kernel + j];
            }
        }
    }
    inputs[1] = slots.add(Some(Value::new(shape, packed)));
    Ok(Plan {
        groups,
        kernel: taps,
        stride: 1,
        dilation: 1,
        pad: taps - 1,
        pitch: stride,
        crop: left as usize,
        delta: (extent + tail) as i64 - left - right - stride as i64,
    })
}

impl Plan {
    pub(super) fn run(&self, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
        let (&[batch, channels, width], &[rows, depth, kernel]) =
            (x[0].shape.as_slice(), x[1].shape.as_slice())
        else {
            bail!("expected 1D data and filters")
        };
        let filters = rows / self.pitch;
        ensure!(
            width > 0
                && depth > 0
                && kernel == self.kernel
                && size(&[depth, self.groups])? == channels
                && rows.is_multiple_of(self.pitch)
                && filters > 0
                && filters.is_multiple_of(self.groups),
            "incompatible convolution shapes"
        );
        let length =
            usize::try_from((width as i64 * self.pitch as i64 + self.delta) / self.stride as i64)?;
        ensure!(length > 0, "empty convolution");
        let shape: Shape = smallvec![batch, filters, length];
        let mut out = scratch.buffer(size(&shape)?);
        let data = x[0].floats()?;
        let weights = x[1].floats()?;
        let bias = optional(x, 2)
            .map(|v| {
                ensure!(v.shape.as_slice() == [filters], "invalid convolution bias");
                v.floats()
            })
            .transpose()?;

        // Contiguous output runs can read the original channels directly.
        // Only pad the signal once instead of copying each overlapping tap.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.stride == 1
            && self.pitch == 1
            && self.crop == 0
            && length >= 48
            && depth * kernel >= 32
            && filters / self.groups >= 8
            && (self.groups == 1 || (filters / self.groups).is_multiple_of(8))
        {
            let stride = length.next_multiple_of(48) + (kernel - 1) * self.dilation;
            if self.pad + width <= stride
                && let Ok(len) = size(&[channels, stride])
            {
                let mut padded = scratch.buffer::<f32>(len);
                let dims = [length, filters / self.groups, depth, kernel, self.dilation];
                let done = data
                    .chunks_exact(channels * width)
                    .zip(out.chunks_exact_mut(filters * length))
                    .all(|(src, dst)| {
                        padded
                            .par_chunks_exact_mut(stride)
                            .zip(src.par_chunks_exact(width))
                            .for_each(|(row, x)| row[self.pad..][..width].copy_from_slice(x));
                        crate::cpu::convolve_rows(dims, &padded, weights, bias, dst)
                    });
                scratch.recycle(padded);
                if done {
                    return Ok(scratch.value(shape, out));
                }
            }
        }

        // Bound the sliding window matrix even for a long sequence. Align
        // panels to pairs of 16 lanes and reuse them across all filters.
        let columns = (length + self.crop).div_ceil(self.pitch);
        let tile = columns.min(256).next_multiple_of(32);
        let product = Op::MatMul {
            m: rows / self.groups,
            k: depth * kernel,
            n: tile,
        };
        let mut panel = scratch.buffer(size(&[channels, kernel, tile])?);
        let mut result = scratch.buffer(size(&[rows, tile])?);
        for (src, dst) in data
            .chunks_exact(channels * width)
            .zip(out.chunks_exact_mut(filters * length))
        {
            for first in (0..columns).step_by(tile) {
                panel
                    .par_chunks_mut(tile)
                    .enumerate()
                    .with_min_len(16)
                    .for_each(|(i, row)| {
                        let channel = &src[i / kernel * width..][..width];
                        let pos = first * self.stride + i % kernel * self.dilation;
                        if self.stride == 1 {
                            let shift = self.pad.saturating_sub(pos).min(tile);
                            let start = pos.saturating_sub(self.pad).min(width);
                            let n = (tile - shift).min(width - start);
                            row[..shift].fill(0.);
                            row[shift..][..n].copy_from_slice(&channel[start..start + n]);
                            row[shift + n..].fill(0.);
                        } else {
                            for (j, v) in row.iter_mut().enumerate() {
                                let at = (pos + j * self.stride).wrapping_sub(self.pad);
                                *v = channel.get(at).copied().unwrap_or_default();
                            }
                        }
                    });
                crate::cpu::execute(
                    &product,
                    |i| if i == 0 { weights } else { &panel },
                    &mut result,
                );
                dst.par_chunks_mut(length)
                    .enumerate()
                    .with_min_len(8)
                    .for_each(|(f, row)| {
                        let b = bias.map_or(0., |v| v[f]);
                        let src = &result[f * self.pitch * tile..];
                        if self.pitch == 1 && self.crop == 0 {
                            for (to, &v) in row[first..].iter_mut().zip(&src[..tile]) {
                                *to = v + b;
                            }
                        } else {
                            for phase in 0..self.pitch {
                                for (j, &v) in src[phase * tile..][..tile].iter().enumerate() {
                                    let at =
                                        ((first + j) * self.pitch + phase).wrapping_sub(self.crop);
                                    if at < length {
                                        row[at] = v + b;
                                    }
                                }
                            }
                        }
                    });
            }
        }
        scratch.recycle(panel);
        scratch.recycle(result);
        Ok(scratch.value(shape, out))
    }
}
