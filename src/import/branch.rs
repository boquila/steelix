//! Compile input-controlled branches separately. Only the selected plan runs,
//! so intermediate tensors stay on the selected device.
use super::*;

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Condition {
    offset: usize,
    value: f32,
}

impl Condition {
    pub(crate) fn test(self, data: &[f32]) -> bool {
        data[self.offset] == self.value
    }
}

#[derive(Default)]
pub(crate) struct PathChoice {
    pub condition: Option<Condition>,
    pub taken: bool,
}

impl Builder {
    // An input Boolean or an equality between a scalar input and a
    // literal can be resolved before uploading the input buffers.
    pub(super) fn input_condition(&self, n: &Node, inputs: &[Outlet]) -> Result<Condition> {
        let mut id = self.get(n.arg(0)?)?.id;
        ensure!(self.plan.slots[id].size == 1, "If expects one condition");
        let mut value = 1.;
        if let Some(step) = self.plan.steps.iter().find(|s| s.dst == id)
            && matches!(
                step.op,
                Op::Binary {
                    kind: Binary::Equal,
                    ..
                }
            )
        {
            let (literal, source) = if self.plan.slots[step.src[0]].initial.is_some() {
                (step.src[0], step.src[1])
            } else {
                (step.src[1], step.src[0])
            };
            value = self.static_data(literal)?[0];
            id = source;
        }
        let mut offset = 0;
        for input in inputs {
            if self.get(input.name())?.id == id {
                return Ok(Condition { offset, value });
            }
            offset += input.shape().iter().product::<usize>();
        }
        bail!("If requires a constant or scalar input condition")
    }

    pub(super) fn branch(&mut self, n: &Node, taken: bool) -> Result<()> {
        let key = if taken { "then_branch" } else { "else_branch" };
        let g = n
            .attr(key)
            .and_then(|a| a.g.as_ref())
            .context("missing branch")?;
        ensure!(
            g.outputs.len() == n.output.len() && g.inputs.is_empty(),
            "invalid If signature"
        );
        for init in &g.initializers {
            self.constant(init.name(), init.clone().into_tensor())?;
        }
        for sub in &g.nodes {
            ensure!(
                !sub.output.is_empty() && (sub.domain.is_empty() || sub.domain == "ai.onnx"),
                "invalid branch node"
            );
            self.evaluate(sub, None)
                .with_context(|| format!("{key} {} {}", sub.op, sub.name))?;
        }
        for (out, name) in g.outputs.iter().zip(&n.output) {
            self.values.insert(name.clone(), self.get(&out.name)?);
            if self.integral.contains(&out.name) {
                self.integral.insert(name.clone());
            }
            if let Some(&signed) = self.bytes.get(&out.name) {
                self.bytes.insert(name.clone(), signed);
            }
            if let Some(v) = self.ints.get(&out.name) {
                self.ints.insert(name.clone(), v.clone());
            }
        }
        Ok(())
    }
}
