use crate::{
    Result,
    backend::{Backend, Executable},
    cpu::Cpu,
    import,
    value::{Outlet, Tensor, TensorRef},
};
use anyhow::ensure;
use prost::bytes::Bytes;
use std::{ops::Index, path::Path};

pub struct Session {
    inputs: [Outlet; 1],
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    exec: Box<dyn Executable>,
    execution_batch: usize,
}
pub struct SessionBuilder {
    backend: Box<dyn Backend>,
    shape: Option<Vec<usize>>,
    batch: Option<usize>,
}
impl SessionBuilder {
    pub fn with_backend(mut self, backend: impl Backend + 'static) -> Self {
        self.backend = Box::new(backend);
        self
    }
    pub fn with_input_shape(mut self, shape: impl Into<Vec<usize>>) -> Self {
        self.shape = Some(shape.into());
        self
    }
    /// Specialize an independent-sample model to a concrete batch at load time.
    pub fn with_batch_size(mut self, batch: usize) -> Self {
        self.batch = Some(batch);
        self
    }
    pub fn commit_from_file(self, path: impl AsRef<Path>) -> Result<Session> {
        // Retain the file handle for a possible single-sample retry, but
        // release its bytes before the device starts packing weights.
        use std::io::{Read, Seek};
        let mut file = std::fs::File::open(path)?;
        self.commit(|| {
            file.rewind()?;
            let mut data = Vec::new();
            data.try_reserve_exact(usize::try_from(file.metadata()?.len())?)?;
            file.read_to_end(&mut data)?;
            Ok(Bytes::from(data))
        })
    }
    pub fn commit_from_memory(self, bytes: &[u8]) -> Result<Session> {
        self.commit(|| Ok(Bytes::copy_from_slice(bytes)))
    }
    fn commit(self, mut read: impl FnMut() -> Result<Bytes>) -> Result<Session> {
        let batch = self.batch.unwrap_or(1);
        match self.compile(read()?, self.batch) {
            Ok(session) => Ok(session),
            Err(error) if batch > 1 => {
                // Some exports hard-code an intermediate batch or flatten
                // sample indices. Keep one compiled session and reuse its I/O.
                let Ok(single) = self.compile(read()?, Some(1)) else {
                    return Err(error);
                };
                let expand = |o: &Outlet| -> Result<Outlet> {
                    let mut shape = o.shape().to_vec();
                    ensure!(
                        shape.first() == Some(&1),
                        "requires a leading batch dimension"
                    );
                    shape[0] = batch;
                    ensure!(
                        shape
                            .iter()
                            .try_fold(1usize, |x, &v| x.checked_mul(v))
                            .is_some_and(|x| x <= 1 << 28),
                        "batch too large"
                    );
                    Ok(Outlet::new(o.name.clone(), shape))
                };
                let input = expand(&single.inputs[0])?;
                let outputs = single
                    .outputs
                    .iter()
                    .map(expand)
                    .collect::<Result<Vec<_>>>()?;
                let values = outputs
                    .iter()
                    .map(|o| Tensor {
                        name: o.name.clone(),
                        shape: o.shape().to_vec(),
                        data: vec![0.; o.shape().iter().product()],
                    })
                    .collect();
                Ok(Session {
                    inputs: [input],
                    outputs,
                    values,
                    execution_batch: 1,
                    exec: Box::new(Independent(single)),
                })
            }
            Err(error) => Err(error),
        }
    }
    fn compile(&self, bytes: Bytes, batch: Option<usize>) -> Result<Session> {
        let (plan, input, outputs) = import::load_batch(bytes, self.shape.clone(), batch)?;
        if let Some(b) = batch {
            ensure!(
                outputs.iter().all(|o| o.shape().first() == Some(&b)),
                "batch dimension lost"
            );
        }
        let execution_batch = input.shape().first().copied().unwrap_or(1);
        let exec = self.backend.compile_owned(plan)?;
        let values = outputs
            .iter()
            .map(|o| Tensor {
                name: o.name.clone(),
                shape: o.shape().to_vec(),
                data: vec![0.; o.shape().iter().product()],
            })
            .collect();
        Ok(Session {
            inputs: [input],
            execution_batch,
            outputs,
            values,
            exec,
        })
    }
}
impl Session {
    pub fn builder() -> SessionBuilder {
        SessionBuilder {
            backend: Box::new(Cpu::default()),
            shape: None,
            batch: None,
        }
    }
    pub fn inputs(&self) -> &[Outlet] {
        &self.inputs
    }
    /// Samples per backend invocation. May be smaller than the input batch.
    pub fn execution_batch_size(&self) -> usize {
        self.execution_batch
    }
    pub fn device_name(&self) -> &str {
        self.exec.device_name()
    }
    pub fn outputs(&self) -> &[Outlet] {
        &self.outputs
    }
    pub fn run(&mut self, (name, x): (Option<&str>, TensorRef<'_>)) -> Result<SessionOutputs<'_>> {
        let input = &self.inputs[0];
        ensure!(
            name.is_none_or(|n| n == input.name()),
            "expected input {}",
            input.name()
        );
        ensure!(
            input.shape() == x.shape(),
            "expected {:?}, got {:?}",
            input.shape(),
            x.shape()
        );
        self.exec.run(x.data, &mut self.values)?;
        Ok(SessionOutputs(&self.values))
    }
}
pub struct SessionOutputs<'a>(&'a [Tensor]);
impl SessionOutputs<'_> {
    pub fn get(&self, key: &str) -> Option<&Tensor> {
        self.0.iter().find(|t| t.name == key)
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.0.iter().map(|t| (t.name.as_str(), t))
    }
}
impl Index<usize> for SessionOutputs<'_> {
    type Output = Tensor;
    fn index(&self, i: usize) -> &Tensor {
        &self.0[i]
    }
}
impl Index<&str> for SessionOutputs<'_> {
    type Output = Tensor;
    fn index(&self, key: &str) -> &Tensor {
        self.get(key).expect("unknown output")
    }
}

struct Independent(Session);
impl Executable for Independent {
    fn device_name(&self) -> &str {
        self.0.device_name()
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        let width = self.0.inputs[0].shape().iter().product();
        for (i, sample) in input.chunks_exact(width).enumerate() {
            self.0.exec.run(sample, &mut self.0.values)?;
            for (dst, src) in outputs.iter_mut().zip(&self.0.values) {
                let n = src.data.len();
                dst.data[i * n..(i + 1) * n].copy_from_slice(&src.data);
            }
        }
        Ok(())
    }
}
