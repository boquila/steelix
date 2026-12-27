//! Compile a CPU session using only the public Rust API.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::Path;
use steelix::Session;

#[derive(Default)]
pub struct Options {
    batch: Option<usize>,
    shapes: BTreeMap<String, Vec<usize>>,
}

impl Options {
    pub fn set(&mut self, flag: &str, value: &str) -> Result<()> {
        let number = |text: &str| {
            text.parse::<usize>()
                .ok()
                .filter(|n| flag == "--shape" || *n > 0)
                .with_context(|| format!("invalid dimension in {flag}, got {text:?}"))
        };
        if flag == "--batch" {
            ensure!(self.batch.is_none(), "specify --batch only once");
            self.batch = Some(number(value)?);
        } else {
            let (name, dims) = value
                .rsplit_once('=')
                .filter(|(name, _)| !name.is_empty())
                .context("expected --shape NAME=DIMS, e.g. --shape images=1,3,224,224")?;
            let shape = dims.split(',').map(number).collect::<Result<Vec<_>>>()?;
            ensure!(
                shape.len() <= 8,
                "expected at most eight dimensions for {name:?}"
            );
            ensure!(
                self.shapes.insert(name.into(), shape).is_none(),
                "duplicate shape for {name:?}"
            );
        }
        Ok(())
    }

    pub fn load(self, path: &Path) -> Result<()> {
        let mut builder = Session::builder();
        if let Some(batch) = self.batch {
            for (name, shape) in &self.shapes {
                ensure!(
                    shape[0] == batch,
                    "shape of {name:?} must start with batch size {batch}"
                );
            }
            builder = builder.with_batch_size(batch);
        }
        let session = builder
            .with_input_shapes(self.shapes)
            .commit_from_file(path)
            .with_context(|| {
                format!(
                    "cannot load {} on CPU. Use steelix summary to see input shapes and external files",
                    path.display()
                )
            })?;

        let mut out = io::stdout().lock();
        writeln!(out, "Loaded on CPU (no inference)")?;
        if let Some(batch) = self.batch {
            writeln!(out, "Requested batch   {batch}")?;
            writeln!(out, "Execution batch   {}", session.execution_batch_size())?;
        }
        for (heading, ports) in [("Inputs", session.inputs()), ("Outputs", session.outputs())] {
            writeln!(out, "{heading} ({})", ports.len())?;
            for port in ports {
                writeln!(
                    out,
                    "  {:?}  {:?} {:?}",
                    port.name(),
                    port.element_type(),
                    port.shape()
                )?;
            }
        }
        Ok(())
    }
}
