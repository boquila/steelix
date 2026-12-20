use crate::{
    Result,
    backend::{Backend, Executable},
    cpu::Cpu,
    import,
    value::{Outlet, Tensor, TensorRef},
};
use anyhow::ensure;
use std::{ops::Index, path::Path};

pub struct Session {
    inputs: [Outlet; 1],
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    exec: Box<dyn Executable>,
}
pub struct SessionBuilder {
    backend: Box<dyn Backend>,
    shape: Option<Vec<usize>>,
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
    pub fn commit_from_file(self, path: impl AsRef<Path>) -> Result<Session> {
        self.commit_from_memory(&std::fs::read(path)?)
    }
    pub fn commit_from_memory(self, bytes: &[u8]) -> Result<Session> {
        let (plan, input, outputs) = import::load(bytes, self.shape)?;
        let exec = self.backend.compile(&plan)?;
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
            exec,
        })
    }
}
impl Session {
    pub fn builder() -> SessionBuilder {
        SessionBuilder {
            backend: Box::new(Cpu::default()),
            shape: None,
        }
    }
    pub fn inputs(&self) -> &[Outlet] {
        &self.inputs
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
