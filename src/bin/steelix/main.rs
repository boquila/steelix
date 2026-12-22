//! Only the explicit check command loads a session.
use anyhow::{Context, Result, bail, ensure};
use std::{
    env,
    fs::File,
    io::{self, BufWriter, Write},
    path::PathBuf,
};

// Use the runtime's bounded reader and wire types without publishing internals.
#[path = "../../session/blocks.rs"]
mod blocks;
mod check;
#[path = "../../session/inspect/declaration.rs"]
mod declaration;
mod model;
mod plot;
mod summary;

#[cfg(test)]
mod tests;

const HELP: &str = "\
Steelix | Inspect ONNX models without running them

  steelix summary MODEL.onnx [--json] [--full]
  steelix weights MODEL.onnx          Print only the number of stored values
  steelix plot MODEL.onnx [--focus NAME] [-o graph.dot]

  steelix check MODEL.onnx [--batch N] [--shape NAME=DIMS]...
    Load a trusted model and its weights on CPU without running inference.

  -m, --model-path PATH   Alternative to the positional model path
      --json              Write a structured summary for scripts
      --full              Show all files and metadata. JSON adds nodes, settings and weights
      --batch N           Set the batch size when loading
      --shape NAME=DIMS   Resolve one input, e.g. --shape images=1,3,224,224
      --focus NAME        Plot a tensor's producer and consumers or a named node
  -o, --output-path PATH  Save Graphviz DOT to a new .dot file (default stdout)
  -h, --help              Show this help
  -V, --version           Show the Steelix version";

enum Command {
    Summary,
    Weights,
    Plot,
    Check,
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let command = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("summary") => Command::Summary,
        Some("check") => Command::Check,
        Some("weights") => Command::Weights,
        Some("plot") => Command::Plot,
        Some("-V" | "--version") => {
            return writeln!(io::stdout(), "steelix {}", env!("CARGO_PKG_VERSION"))
                .map_err(Into::into);
        }
        Some("-h" | "--help") | None => {
            return writeln!(io::stdout(), "{HELP}").map_err(Into::into);
        }
        _ => bail!("expected summary, weights, plot or check\n\n{HELP}"),
    };

    let mut input = None;
    let mut output = None;
    let mut full = false;
    let mut json = false;
    let mut focus = None;
    let mut check = check::Options::default();
    while let Some(arg) = args.next() {
        let path = match arg.to_str() {
            Some("-h" | "--help") => return writeln!(io::stdout(), "{HELP}").map_err(Into::into),
            Some("--full") if matches!(command, Command::Summary) => {
                full = true;
                continue;
            }
            Some("--json") if matches!(command, Command::Summary) => {
                json = true;
                continue;
            }
            Some(flag @ ("--batch" | "--shape")) if matches!(command, Command::Check) => {
                let value = args
                    .next()
                    .with_context(|| format!("missing value for {flag}"))?;
                check.set(flag, value.to_str().context("expected a UTF-8 argument")?)?;
                continue;
            }
            Some("--focus") if matches!(command, Command::Plot) => {
                ensure!(focus.is_none(), "expected one focus name");
                let name = args.next().context("missing tensor or node name")?;
                focus = Some(
                    name.into_string()
                        .map_err(|_| anyhow::anyhow!("expected a UTF-8 name"))?,
                );
                continue;
            }
            Some("-o" | "--output-path") if matches!(command, Command::Plot) => {
                ensure!(output.is_none(), "expected one output path");
                let path = PathBuf::from(args.next().context("missing .dot output path")?);
                ensure!(
                    path.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("dot")),
                    "plot writes Graphviz DOT only. Choose a .dot file"
                );
                output = Some(path);
                continue;
            }
            Some("-m" | "--model-path") => args.next().context("missing model path")?,
            Some(flag) if flag.starts_with('-') => bail!("unknown option {flag:?}\n\n{HELP}"),
            _ => arg,
        };
        ensure!(
            input.replace(PathBuf::from(path)).is_none(),
            "expected one model path"
        );
    }

    let path = input.context("missing model path. Run steelix --help for usage")?;
    if matches!(command, Command::Check) {
        return check.load(&path);
    }
    let mut file = File::open(&path).with_context(|| format!("cannot open {}", path.display()))?;
    let model: model::Model = blocks::decode(&mut file)
        .with_context(|| format!("cannot decode {} as ONNX", path.display()))?;
    let [graph] = model.graphs.as_slice() else {
        bail!("expected one ONNX graph");
    };

    let focus = focus
        .as_deref()
        .map(|name| plot::focus(graph, name))
        .transpose()?;
    let writer: Box<dyn Write> = match output {
        Some(path) => Box::new(
            File::create_new(&path).with_context(|| format!("cannot create {}", path.display()))?,
        ),
        None => Box::new(io::stdout().lock()),
    };
    let mut out = BufWriter::new(writer);
    match command {
        Command::Summary if json => {
            let report = summary::report(&model, graph, file.metadata()?.len(), full);
            writeln!(out, "{report}")?;
        }
        Command::Summary => summary::write(&mut out, &model, graph, file.metadata()?.len(), full)?,
        Command::Weights => {
            let count = graph
                .weight_count()
                .context("invalid initializer dimensions or weight count overflow")?;
            writeln!(out, "{count}")?;
        }
        Command::Check => unreachable!("check bypasses graph inspection"),
        Command::Plot => plot::write(&mut out, graph, focus.as_ref())?,
    }
    out.flush()?;
    Ok(())
}
