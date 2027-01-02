//! A scalar input can select a branch before dispatch. Ordinary sessions
//! keep their original executable, with no switch on the hot path.
use super::*;

pub(crate) struct Branches<T> {
    pub primary: T,
    pub other: Result<T>,
    condition: import::Condition,
    taken: bool,
}

impl<T> Branches<T> {
    pub(super) fn new(
        condition: import::Condition,
        first: Result<T>,
        second: Result<T>,
    ) -> Result<Self> {
        // A concrete input shape can be legal on just one path, e.g.
        // an empty cache. Report the other error only if that path runs.
        let (primary, other, taken) = match (first, second) {
            (Ok(first), other) => (first, other, false),
            (Err(error), Ok(second)) => (second, Err(error), true),
            (Err(a), Err(b)) => anyhow::bail!("If branches failed: else {a:#}, then {b:#}"),
        };
        Ok(Self {
            primary,
            other,
            condition,
            taken,
        })
    }

    pub(crate) fn select(&mut self, data: &[f32]) -> Result<&mut T> {
        if self.condition.test(data) != self.taken {
            let other = self
                .other
                .as_mut()
                .map_err(|e| anyhow::anyhow!("selected If branch: {e:#}"))?;
            std::mem::swap(&mut self.primary, other);
            self.taken = !self.taken;
        }
        Ok(&mut self.primary)
    }
}

// Use zero for dimensions that vary by branch, as for dynamic graphs.
// The returned tensors always have the exact dimensions for that run.
pub(crate) fn merge_shapes(outputs: &mut [Outlet], other: &[Outlet]) -> Result<()> {
    ensure!(outputs.len() == other.len(), "If output count differs");
    for (a, b) in outputs.iter_mut().zip(other) {
        ensure!(
            a.name() == b.name()
                && a.element_type() == b.element_type()
                && a.shape().len() == b.shape().len(),
            "incompatible If outputs"
        );
        if a.shape() != b.shape() {
            let shape = a
                .shape()
                .iter()
                .zip(b.shape())
                .map(|(&x, &y)| if x == y { x } else { 0 })
                .collect();
            *a = Outlet::typed(a.name.clone(), shape, a.element_type());
        }
    }
    Ok(())
}

impl<T> Branches<T> {
    pub(crate) fn ports(
        &mut self,
        get: impl Fn(&mut T) -> (&mut Inputs, &[Outlet]),
    ) -> Result<(Inputs, Vec<Outlet>)> {
        let (first, outputs) = get(&mut self.primary);
        let mut inputs = std::mem::take(first);
        first.checks = std::mem::take(&mut inputs.checks);
        let mut outputs = outputs.to_vec();
        if let Ok(other) = &mut self.other {
            let (second, other_outputs) = get(other);
            merge_shapes(&mut outputs, other_outputs)?;
            second.packed = Vec::new();
        }
        Ok((inputs, outputs))
    }
}

impl Inputs {
    pub(crate) fn validate(&self, data: &[f32]) -> Result<()> {
        for check in &self.checks {
            check.validate(data)?;
        }
        Ok(())
    }
}

impl Session {
    pub(super) fn switch(mut branches: Branches<Self>) -> Result<Self> {
        let (inputs, outputs) = branches.ports(|s| (&mut s.inputs, &s.outputs))?;
        let execution_batch = branches.primary.execution_batch;
        Ok(Self {
            inputs,
            outputs,
            execution_batch,
            exec: Box::new(branches),
            values: Vec::new(),
            metadata: ModelMetadata::default(),
            resize: None,
        })
    }
}

impl Branches<Session> {
    fn checked(&mut self, input: &[f32]) -> Result<&mut Session> {
        let session = self.select(input)?;
        session.inputs.validate(input)?;
        Ok(session)
    }
}

impl Executable for Branches<Session> {
    fn device_name(&self) -> &str {
        self.primary.device_name()
    }
    fn borrows_feeds(&self) -> bool {
        self.primary.exec.borrows_feeds()
            && self
                .other
                .as_ref()
                .ok()
                .is_none_or(|s| s.exec.borrows_feeds())
    }
    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        _: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        let selected = self.checked(input)?;
        selected.exec.run_feeds(input, feeds, &mut selected.values)
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.checked(input)?.exec.run(input, outputs)
    }
    fn run_borrowed<'a>(
        &'a mut self,
        input: &[f32],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        self.run_feeds(input, &[], outputs)
    }
}
