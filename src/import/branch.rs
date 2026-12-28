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

impl PathChoice {
    pub(super) fn set(&mut self, condition: Condition) -> Result<()> {
        ensure!(
            self.condition.is_none_or(|old| old == condition),
            "multiple independent If conditions"
        );
        self.condition = Some(condition);
        Ok(())
    }
}

// Only direct consumers can participate in a fusion. Keep captured
// intermediates live without inserting branch-local names into the map.
pub(super) fn count_captures(g: &Graph, uses: &mut HashMap<&String, usize>) {
    for branch in g
        .nodes
        .iter()
        .flat_map(|n| &n.attrs)
        .filter_map(|a| a.g.as_ref())
    {
        for key in reader_names(&branch.nodes, &branch.outputs) {
            if let Some(count) = uses.get_mut(key) {
                *count += 1;
            }
        }
        count_captures(branch, uses);
    }
}

// Both lowering paths use one symbol table. Rename colliding definitions,
// propagating captures down the graph but never to siblings.
fn scope(g: &mut Graph, used: &mut HashSet<String>, mut names: HashMap<String, String>) {
    for name in g
        .initializers
        .iter_mut()
        .map(Initializer::name_mut)
        .chain(g.nodes.iter_mut().flat_map(|n| &mut n.output))
        .filter(|s| !s.is_empty())
    {
        if !used.insert(name.clone()) {
            let fresh = (used.len()..)
                .map(|i| format!("@{i}"))
                .find(|s| used.insert(s.clone()))
                .unwrap();
            let old = std::mem::replace(name, fresh);
            names.insert(old, name.clone());
        }
    }
    // Older exports may also list initializers as inputs.
    used.extend(g.inputs.iter().map(|v| v.name.clone()));
    if !names.is_empty() {
        for name in g
            .nodes
            .iter_mut()
            .flat_map(|n| &mut n.input)
            .chain(g.outputs.iter_mut().map(|o| &mut o.name))
        {
            if let Some(local) = names.get(name) {
                name.clone_from(local);
            }
        }
    }
    for nested in g
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.attrs)
        .filter_map(|a| a.g.as_mut())
    {
        scope(nested, used, names.clone());
    }
}

// A branch selected directly by a Boolean feed can be spliced in before
// counting uses. The ordinary importer can then fold, fuse and pack it.
pub(super) fn inline(g: &mut Graph, taken: bool) -> Result<Option<String>> {
    let Some(pos) = g.nodes.iter().position(|n| n.op == "If") else {
        return Ok(None);
    };
    scope(g, &mut HashSet::new(), HashMap::new());
    let n = &g.nodes[pos];
    let flag = n.arg(0)?;
    if !g.inputs.iter().any(|i| {
        i.name == flag
            && i.ty
                .as_ref()
                .and_then(|t| t.tensor.as_ref())
                .is_some_and(|t| t.elem == 9)
    }) || g.initializers.iter().any(|t| t.name() == flag)
        || g.nodes[pos + 1..].iter().any(|n| n.op == "If")
    {
        return Ok(None);
    }
    ensure!(
        (n.domain.is_empty() || n.domain == "ai.onnx")
            && n.input.len() == 1
            && !n.output.is_empty(),
        "invalid If"
    );
    let key = if taken { "then_branch" } else { "else_branch" };
    let n = g.nodes.remove(pos);
    let branch = n
        .attrs
        .into_iter()
        .find(|a| a.name == key)
        .and_then(|a| a.g)
        .context("missing branch")?;
    ensure!(
        branch.inputs.is_empty() && branch.outputs.len() == n.output.len(),
        "invalid If signature"
    );
    let aliases = branch
        .outputs
        .into_iter()
        .zip(n.output)
        .filter_map(|(inner, outer)| {
            (inner.name != outer).then(|| Node {
                op: "Identity".into(),
                input: vec![inner.name],
                output: vec![outer],
                ..Default::default()
            })
        });
    g.initializers.extend(branch.initializers);
    g.nodes
        .splice(pos..pos, branch.nodes.into_iter().chain(aliases));
    Ok(n.input.into_iter().next())
}

impl Builder {
    // An input Boolean or an equality between a scalar input and a
    // literal can be resolved before uploading the input buffers.
    pub(super) fn input_condition(&self, name: &str, inputs: &[Outlet]) -> Result<Condition> {
        let mut id = self.get(name)?.id;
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
