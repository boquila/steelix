//! Explore the declared ONNX graph without starting an inference session.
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
#[path = "../../session/inspect/declaration.rs"]
mod declaration;
mod model;
mod plot;
mod summary;

#[cfg(test)]
mod tests;

const HELP: &str = "\
Steelix | Inspect ONNX models without running them

  steelix summary MODEL.onnx [--full]
  steelix plot MODEL.onnx [-o graph.dot]

  -m, --model-path PATH   Alternative to the positional model path
      --full              Show complete metadata in the summary
  -o, --output-path PATH  Save Graphviz DOT to a new .dot file (default stdout)
  -h, --help              Show this help
  -V, --version           Show the Steelix version";

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let command = args.next();
    let plot = match command.as_deref().and_then(|s| s.to_str()) {
        Some("summary") => false,
        Some("plot") => true,
        Some("-V" | "--version") => {
            return writeln!(io::stdout(), "steelix {}", env!("CARGO_PKG_VERSION"))
                .map_err(Into::into);
        }
        Some("-h" | "--help") | None => {
            return writeln!(io::stdout(), "{HELP}").map_err(Into::into);
        }
        _ => bail!("expected summary or plot\n\n{HELP}"),
    };

    let mut input = None;
    let mut output = None;
    let mut full = false;
    while let Some(arg) = args.next() {
        let path = match arg.to_str() {
            Some("-h" | "--help") => return writeln!(io::stdout(), "{HELP}").map_err(Into::into),
            Some("--full") if !plot => {
                full = true;
                continue;
            }
            Some("-o" | "--output-path") if plot => {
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
    let mut file = File::open(&path).with_context(|| format!("cannot open {}", path.display()))?;
    let model: model::Model = blocks::decode(&mut file)
        .with_context(|| format!("cannot decode {} as ONNX", path.display()))?;
    let [graph] = model.graphs.as_slice() else {
        bail!("expected one ONNX graph");
    };

    let writer: Box<dyn Write> = match output {
        Some(path) => Box::new(
            File::create_new(&path).with_context(|| format!("cannot create {}", path.display()))?,
        ),
        None => Box::new(io::stdout().lock()),
    };
    let mut out = BufWriter::new(writer);
    if plot {
        plot::write(&mut out, graph)?;
    } else {
        summary::write(&mut out, &model, graph, file.metadata()?.len(), full)?;
    }
    out.flush()?;
    Ok(())
}
