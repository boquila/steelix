//! Resolve a study before touching the model cache or starting a worker.
use crate::V;
use anyhow::{Context, Result, bail, ensure};
use clap::{ArgAction, ArgMatches, CommandFactory, FromArgMatches, Parser, parser::ValueSource};
use serde::de::{self, MapAccess, Visitor};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::{env, fmt, fs};

const SIDECAR: &str = "steelix-bench.config.json";
const REPORT: &str = "steelix-bench.json";
const MODES: &[&str] = &[
    "check",
    "check_cache",
    "list",
    "list_models",
    "plan",
    "prepare_only",
];
const STUDY_FLAGS: &[&str] = &["five", "boquilahub", "clouds", "other", "ultralytics"];

fn positive(s: &str) -> Result<usize, &'static str> {
    s.parse()
        .ok()
        .filter(|n| (1..=1_000_000).contains(n))
        .ok_or("expected an integer between 1 and 1000000")
}

fn default_cache() -> PathBuf {
    ["LOCALAPPDATA", "XDG_CACHE_HOME"]
        .iter()
        .find_map(|k| env::var_os(k).filter(|s| !s.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| env::home_dir().unwrap_or_default().join(".cache"))
        .join("steelix-bench")
}

#[derive(Debug, Parser)]
#[command(name = "steelix-bench", about = "Compare Steelix and ONNX Runtime on this machine.",
    after_help = "Repeat the same command to resume. A bare launch uses steelix-bench.config.json beside the executable or runs the bundled CPU check.",
    group = clap::ArgGroup::new("mode").args(MODES),
    group = clap::ArgGroup::new("study_flags").args(STUDY_FLAGS).multiple(true)
        .conflicts_with_all(["study", "all"]))]
pub struct Args {
    /// Run the bundled graph to check the selected hardware and workers.
    #[arg(long)]
    pub check: bool,
    /// Verify cached files without downloading, writing or running models. Defaults to all studies.
    #[arg(long, conflicts_with_all = ["onnx", "import_matched"])]
    pub check_cache: bool,
    /// Show model names grouped by study.
    #[arg(long)]
    pub list_models: bool,
    /// Print the embedded catalog as JSON.
    #[arg(long)]
    pub list: bool,
    /// Show cases and required files without running or downloading models.
    #[arg(long)]
    pub plan: bool,
    /// Prepare and verify the selected files without benchmarking.
    #[arg(long)]
    pub prepare_only: bool,
    /// Read settings from a JSON file. Command-line options take precedence.
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Import verified Steelix CUDA measurements from a matched study directory.
    #[arg(long, value_name = "DIRECTORY")]
    pub import_matched: Option<PathBuf>,
    /// Choose studies and include all supported batch sizes unless models are named.
    #[arg(long, visible_alias = "group", num_args = 1..,
        value_parser = ["five", "hub", "clouds", "other", "ultralytics", "all", "smoke"])]
    pub study: Vec<String>,
    /// Select all five studies.
    #[arg(long, conflicts_with = "study")]
    all: bool,
    /// Select the five-model comparison.
    #[arg(long)]
    five: bool,
    /// Select the BoquilaHub study.
    #[arg(long)]
    boquilahub: bool,
    /// Select the point cloud study.
    #[arg(long)]
    clouds: bool,
    /// Select the other named-input graphs.
    #[arg(long)]
    other: bool,
    /// Select the Ultralytics study.
    #[arg(long)]
    ultralytics: bool,
    /// Select exact names. Defaults to Hub for overlapping names and batch 1.
    #[arg(long, num_args = 1..)]
    pub models: Vec<String>,
    /// Select batch sizes, or all.
    #[arg(long, num_args = 1..)]
    pub batches: Vec<String>,
    /// Standalone ONNX files, each with a single float32 input.
    #[arg(long, num_args = 1..)]
    pub onnx: Vec<PathBuf>,
    /// Shared input dimensions, batch first.
    #[arg(long, num_args = 1.., value_parser = positive)]
    pub shape: Vec<usize>,
    /// Little-endian float32 input file, in place of generated values.
    #[arg(long)]
    pub input: Option<PathBuf>,
    /// Workers (steelix-cuda, ort-cpu, etc.), pairs (cpu, cuda, vulkan, metal), all or auto.
    #[arg(long, num_args = 1.., value_name = "NAME")]
    pub backend: Vec<String>,
    /// Report unavailable workers and continue if a requested worker remains.
    #[arg(long)]
    pub skip_unavailable: bool,
    /// Add ONNX Runtime WebGPU on Direct3D 12 on Windows.
    #[arg(long, conflicts_with = "vulkan_only")]
    pub d3d12: bool,
    /// Exclude CUDA and Direct3D 12 in auto mode.
    #[arg(long)]
    pub vulkan_only: bool,
    /// CPU thread count.
    #[arg(long, default_value_t = 8, value_parser = positive)]
    pub threads: usize,
    /// Limit Steelix CPU instructions. ONNX Runtime selects its own.
    #[arg(long, default_value = "auto", value_parser = ["auto", "avx2"])]
    pub cpu_isa: String,
    /// Number of timing trials.
    #[arg(long, value_parser = positive)]
    pub trials: Option<usize>,
    /// Timed calls per trial.
    #[arg(long, value_parser = positive)]
    pub runs: Option<usize>,
    /// Warm-up calls per trial.
    #[arg(long, value_parser = positive)]
    pub warmup: Option<usize>,
    /// Keep accuracy checks and omit memory and allocation measurements.
    #[arg(long)]
    pub timing_only: bool,
    /// Omit photo and application checks.
    #[arg(long)]
    pub skip_app: bool,
    /// HTTPS mirror or local directory of files named by SHA-256.
    #[arg(long)]
    pub base_url: Option<String>,
    /// Directory for verified models and saved measurements.
    #[arg(long, default_value_os_t = default_cache())]
    pub cache: PathBuf,
    /// Reuse a matching report and saved work. This is the default for file reports.
    #[arg(long)]
    pub resume: bool,
    /// Report path, or - for standard output. Previews default to standard output.
    #[arg(long, short, default_value = REPORT)]
    pub output: PathBuf,
    /// Require the GPU name to contain this text.
    #[arg(long)]
    pub expect_gpu: Option<String>,
    /// Permit software Vulkan for testing.
    #[arg(long)]
    pub allow_software: bool,
    /// Matching local MSVC x64 AddressSanitizer library for Windows heap counts.
    #[arg(long)]
    pub asan: Option<PathBuf>,
    #[arg(skip)]
    pub automatic: bool,
}

/// Reject duplicate keys before a JSON object can silently discard a setting.
struct Settings;

impl<'de> Visitor<'de> for Settings {
    type Value = BTreeMap<String, V>;

    fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("a JSON object of benchmark settings")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut settings = BTreeMap::new();
        while let Some((name, value)) = map.next_entry::<String, V>()? {
            let key = if name == "group" {
                "study".to_owned()
            } else {
                name.replace('-', "_")
            };
            if settings.insert(key, value).is_some() {
                return Err(de::Error::custom(format!("duplicate option {name:?}")));
            }
        }
        Ok(settings)
    }
}

fn supplied(matches: &ArgMatches, id: &str) -> bool {
    matches.value_source(id) == Some(ValueSource::CommandLine)
}

fn overridden(matches: &ArgMatches, key: &str) -> bool {
    let study = matches!(key, "study" | "all") || STUDY_FLAGS.contains(&key);
    if supplied(matches, key)
        || study
            && (supplied(matches, "study")
                || supplied(matches, "all")
                || supplied(matches, "study_flags"))
    {
        return true;
    }
    // A preview must not inherit the study's report as a destination.
    if MODES.iter().any(|mode| supplied(matches, mode))
        && (MODES.contains(&key) || matches!(key, "resume" | "output" | "import_matched"))
    {
        return true;
    }
    if ["list", "list_models", "check"]
        .iter()
        .any(|id| supplied(matches, id))
        && (matches!(
            key,
            "models" | "batches" | "onnx" | "shape" | "input" | "base_url"
        ) || study && !supplied(matches, "list_models"))
    {
        return true;
    }
    match key {
        "resume" => matches
            .get_one::<PathBuf>("output")
            .is_some_and(|p| p == Path::new("-")),
        "d3d12" => supplied(matches, "vulkan_only"),
        "vulkan_only" => supplied(matches, "d3d12"),
        _ => false,
    }
}

/// Convert settings to arguments so both sources use exactly the same validators.
fn expand(
    argv: &mut Vec<OsString>,
    cli: &ArgMatches,
    path: &Path,
    bytes: &[u8],
    automatic: bool,
) -> Result<bool> {
    use serde::Deserializer;
    let mut json =
        serde_json::Deserializer::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes));
    let settings = (&mut json).deserialize_map(Settings)?;
    json.end()?;
    let command = Args::command();
    let mut resume = true;
    for (key, value) in settings {
        let id = key.as_str();
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == id)
            .filter(|_| !matches!(id, "help" | "config" | "asan"))
            .with_context(|| format!("unknown or command-line-only option {key:?}"))?;
        if overridden(cli, id) {
            continue;
        }
        let flag = format!("--{}", arg.get_long().context("missing option name")?);
        if !arg.get_action().takes_values() {
            let enabled = value
                .as_bool()
                .with_context(|| format!("{key} must be true or false"))?;
            ensure!(
                !enabled || !automatic || !MODES.contains(&id),
                "{flag} needs an explicit command-line launch"
            );
            if id == "resume" {
                resume = enabled;
            }
            if enabled {
                argv.push(flag.into());
            }
            continue;
        }
        let items = match value {
            V::Array(values) => {
                ensure!(
                    !values.is_empty() && matches!(arg.get_action(), ArgAction::Append),
                    "invalid list for {key}"
                );
                values
            }
            scalar => vec![scalar],
        };
        argv.push(flag.into());
        for item in items {
            let text = match item {
                V::String(text) if !text.trim().is_empty() => text,
                V::Number(n) if n.is_u64() || n.is_i64() => n.to_string(),
                _ => bail!("{key} needs a nonempty string or integer"),
            };
            ensure!(
                text == "-" || !text.starts_with('-'),
                "{key} cannot contain a command-line option"
            );
            if matches!(id, "onnx" | "input" | "cache" | "import_matched")
                || id == "output" && text != "-"
                || id == "base_url" && !text.contains("://")
            {
                argv.push(path.with_file_name(text).into_os_string());
            } else {
                argv.push(text.into());
            }
        }
    }
    Ok(resume)
}

fn path_key(path: &Path) -> Result<PathBuf> {
    let full = std::path::absolute(path)?;
    let mut resolved = PathBuf::new();
    // Resolve links in existing parents as well as aliases of not-yet-created files.
    for component in full.components() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                resolved.pop();
            }
            _ => {
                resolved.push(component);
                if let Ok(actual) = fs::canonicalize(&resolved) {
                    resolved = actual;
                }
            }
        }
    }
    #[cfg(windows)]
    let resolved = PathBuf::from(resolved.to_string_lossy().to_lowercase());
    Ok(resolved)
}

fn validate_paths(args: &Args) -> Result<()> {
    let mut seen = BTreeMap::new();
    for (field, path) in [
        ("config", args.config.as_ref()),
        ("input", args.input.as_ref()),
        ("asan", args.asan.as_ref()),
        ("cache", Some(&args.cache)),
        ("import-matched", args.import_matched.as_ref()),
        (
            "output",
            (args.output != Path::new("-")).then_some(&args.output),
        ),
    ]
    .into_iter()
    .chain(args.onnx.iter().map(|p| ("onnx", Some(p))))
    {
        if let Some(path) = path
            && let Some(previous) = seen.insert(path_key(path)?, field)
        {
            bail!(
                "duplicate path for --{previous} and --{field}: {}",
                path.display()
            );
        }
    }
    Ok(())
}

fn parse_at(mut argv: Vec<OsString>, sidecar: &Path) -> Result<Args> {
    let automatic = argv.is_empty() || argv.len() == 1 && argv[0] == "--resume";
    let bare_resume = automatic && !argv.is_empty();
    argv.insert(0, "steelix-bench".into());
    let cli = Args::command().try_get_matches_from(&argv)?;
    let mut config = cli.get_one::<PathBuf>("config").cloned();
    if automatic && sidecar.try_exists()? {
        config = Some(sidecar.into());
    }
    ensure!(
        !bare_resume || config.is_some() || Path::new(REPORT).is_file(),
        "No adjacent configuration or default report. Repeat the original command to resume."
    );
    let mut default_resume = true;
    let matches = if let Some(path) = &config {
        let path = std::path::absolute(path)?;
        let contents =
            fs::read(&path).with_context(|| format!("Cannot read {}", path.display()))?;
        default_resume = expand(&mut argv, &cli, &path, &contents, automatic)
            .with_context(|| format!("Invalid settings in {}", path.display()))?;
        Args::command().try_get_matches_from(argv)?
    } else {
        cli
    };
    let mut args = Args::from_arg_matches(&matches)?;
    args.config = config;
    args.automatic = automatic;
    args.list |= args.list_models;
    for (enabled, study) in [
        (args.all, "all"),
        (args.five, "five"),
        (args.boquilahub, "hub"),
        (args.clouds, "clouds"),
        (args.other, "other"),
        (args.ultralytics, "ultralytics"),
    ] {
        if enabled {
            args.study.push(study.into());
        }
    }
    let preview = MODES.iter().any(|mode| supplied(&matches, mode));
    if preview && !supplied(&matches, "output") {
        args.output = "-".into();
    }
    ensure!(
        !args.check_cache || args.output == Path::new("-"),
        "--check-cache is read-only and writes only to standard output"
    );
    if preview || args.output == Path::new("-") {
        ensure!(!args.resume, "--resume requires a benchmark output file");
    } else {
        args.resume |= default_resume;
    }
    if args.onnx.is_empty() {
        ensure!(
            args.shape.is_empty() && args.input.is_none(),
            "--shape and --input require --onnx"
        );
    } else {
        ensure!(
            args.study.is_empty()
                && args.models.is_empty()
                && args.batches.is_empty()
                && !args.list
                && !args.check,
            "--onnx cannot be combined with --models, --study, --batches, --check or --list"
        );
        ensure!(
            !args.shape.is_empty(),
            "--onnx needs a shape, for example --shape 1 3 224 224"
        );
    }
    ensure!(
        !args.check || args.models.is_empty() && args.study.is_empty() && args.batches.is_empty(),
        "--check only verifies the bundled graph. Use --backend to select devices."
    );
    ensure!(args.threads <= 1024, "too many threads");
    if let Some(dll) = &args.asan {
        ensure!(
            cfg!(windows)
                && dll.is_file()
                && dll
                    .file_name()
                    .unwrap_or_default()
                    .eq_ignore_ascii_case(std::ffi::OsStr::new("clang_rt.asan_dynamic-x86_64.dll")),
            "--asan requires a local clang_rt.asan_dynamic-x86_64.dll on Windows"
        );
    }
    if args.study.is_empty() && args.models.is_empty() && args.onnx.is_empty() && !args.list {
        args.study
            .push(if args.check_cache { "all" } else { "smoke" }.into());
    }
    if args.batches.is_empty() {
        args.batches
            .push(if args.models.is_empty() { "all" } else { "1" }.into());
    }
    if args.backend.is_empty() {
        let auto =
            args.cpu_isa != "avx2" && (args.expect_gpu.is_some() || args.d3d12 || args.vulkan_only);
        args.backend.push(if auto { "auto" } else { "cpu" }.into());
    }
    args.cache = std::path::absolute(&args.cache)?;
    validate_paths(&args)?;
    Ok(args)
}

pub fn parse() -> Result<Args> {
    let sidecar = env::current_exe()?.with_file_name(SIDECAR);
    match parse_at(env::args_os().skip(1).collect(), &sidecar) {
        Err(e)
            if e.downcast_ref::<clap::Error>().is_some_and(|e| {
                matches!(
                    e.kind(),
                    clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
                )
            }) =>
        {
            e.downcast::<clap::Error>().unwrap().exit()
        }
        result => result,
    }
}

#[cfg(test)]
pub fn parse_from(argv: &[&str]) -> Result<Args> {
    parse_at(
        argv.iter().map(OsString::from).collect(),
        &env::current_exe()?.with_file_name(SIDECAR),
    )
}

pub fn select(args: &Args, catalog: &[V]) -> Result<Vec<V>> {
    if args.list && args.study.is_empty() && args.models.is_empty() && args.batches == ["all"] {
        return Ok(catalog.to_vec());
    }
    let groups: BTreeSet<_> = args.study.iter().map(String::as_str).collect();
    let models: BTreeSet<_> = args.models.iter().map(String::as_str).collect();
    let mut batches = BTreeSet::new();
    if args.batches != ["all"] {
        for text in &args.batches {
            batches.insert(
                positive(text).map_err(|why| anyhow::anyhow!("--batches {text}: {why}, or all"))?,
            );
        }
    }
    let hub: BTreeSet<_> = catalog
        .iter()
        .filter(|v| v["study"] == "hub")
        .filter_map(|v| v["model"].as_str())
        .collect();
    let mut found = BTreeMap::<&str, BTreeSet<&str>>::new();
    let mut pairs = BTreeSet::new();
    let mut sizes = BTreeSet::new();
    let mut selected = Vec::new();
    for case in catalog {
        let study = case["study"].as_str().context("missing catalog study")?;
        let model = case["model"].as_str().context("missing catalog model")?;
        let batch = case["batch"].as_u64().context("missing catalog batch")? as usize;
        let in_study = if groups.is_empty() {
            args.models.is_empty() || !hub.contains(model) || study == "hub"
        } else {
            groups.contains(study) || groups.contains("all") && study != "smoke"
        };
        if in_study
            && (models.is_empty() || models.contains(model))
            && (batches.is_empty() || batches.contains(&batch))
        {
            found.entry(model).or_default().insert(study);
            pairs.insert((model, batch));
            sizes.insert(batch);
            selected.push(case.clone());
        }
    }
    for model in models {
        let studies = found
            .get(model)
            .with_context(|| format!("No matching model: {model}"))?;
        ensure!(
            !groups.is_empty() || studies.len() == 1,
            "Choose --study for {model}: {studies:?}"
        );
        for batch in &batches {
            ensure!(
                pairs.contains(&(model, *batch)),
                "No matching model and batch: {model} {batch}"
            );
        }
    }
    for batch in batches {
        ensure!(sizes.contains(&batch), "No matching batch: {batch}");
    }
    ensure!(!selected.is_empty(), "No matching cases");
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn with_sidecar(dir: &Path, contents: &str, argv: &[&str]) -> Result<Args> {
        let path = dir.join(SIDECAR);
        fs::write(&path, contents)?;
        parse_at(argv.iter().map(OsString::from).collect(), &path)
    }

    #[test]
    fn default_resume_and_bare_launch() {
        let dir = tempfile::tempdir().unwrap();
        let args = parse_at(vec![], &dir.path().join(SIDECAR)).unwrap();
        assert!(args.automatic && args.resume);
        assert!(!args.check_cache);
        assert_eq!(args.study, ["smoke"]);
        assert_eq!(args.backend, ["cpu"]);
        assert_eq!(args.batches, ["all"]);
        let args = parse_from(&["--study", "hub", "--backend", "steelix-cuda"]).unwrap();
        assert!(args.resume && !args.automatic);
        assert!(!parse_from(&["--output=-"]).unwrap().resume);
        assert!(parse_from(&["--resume", "--output=-"]).is_err());
        assert_eq!(
            parse_from(&["--expect-gpu", "5080"]).unwrap().backend,
            ["auto"]
        );
    }

    #[test]
    fn sidecar_discovery_overrides_and_previews() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SIDECAR);
        let config = format!("--config={}", path.display());
        let text = "\u{feff}".to_owned()
            + r#"{"study":"hub","models":["A","B"],"batches":[1,4],
            "backend":"steelix-cuda","output":"saved.json","cache":"cache","timing_only":true}"#;
        let args = with_sidecar(dir.path(), &text, &[]).unwrap();
        assert_eq!(args.models, ["A", "B"]);
        assert_eq!(args.batches, ["1", "4"]);
        assert_eq!(args.cache, dir.path().join("cache"));
        assert!(!args.cache.exists());
        assert!(args.automatic && args.timing_only && args.resume);
        let args = with_sidecar(dir.path(), &text, &["--resume"]).unwrap();
        assert_eq!(args.output, dir.path().join("saved.json"));
        let args = parse_from(&[
            &config,
            "--group",
            "five",
            "--models",
            "C",
            "-ohere.json",
            "--backend=cpu",
        ])
        .unwrap();
        assert_eq!(args.study, ["five"]);
        assert_eq!(args.backend, ["cpu"]);
        assert_eq!(args.models, ["C"]);
        assert_eq!(args.output, Path::new("here.json"));
        assert!(args.resume);
        for mode in [
            "--plan",
            "--list-models",
            "--list",
            "--check",
            "--check-cache",
            "--prepare-only",
        ] {
            let args = parse_from(&[&config, mode]).unwrap();
            assert!(!args.resume && args.output == Path::new("-"));
        }
        assert!(
            !with_sidecar(dir.path(), r#"{"resume":false}"#, &[])
                .unwrap()
                .resume
        );
        assert!(with_sidecar(dir.path(), r#"{"plan":true}"#, &[]).is_err());
    }

    #[test]
    fn study_shortcuts_share_defaults_and_override_config() {
        for (flag, study) in [
            ("--boquilahub", "hub"),
            ("--ultralytics", "ultralytics"),
            ("--five", "five"),
            ("--clouds", "clouds"),
            ("--other", "other"),
            ("--all", "all"),
        ] {
            let args = parse_from(&[flag]).unwrap();
            assert_eq!(args.study, [study]);
            assert_eq!(args.batches, ["all"]);
            let args = parse_from(&[flag, "--models", "A"]).unwrap();
            assert_eq!(args.batches, ["1"]);
        }
        let args = parse_from(&["--boquilahub", "--ultralytics"]).unwrap();
        assert_eq!(args.study, ["hub", "ultralytics"]);
        assert!(parse_from(&["--all", "--five"]).is_err());
        assert!(parse_from(&["--study", "hub", "--other"]).is_err());
        assert!(parse_from(&["--group", "five", "--all"]).is_err());
        assert!(parse_from(&["--check", "--clouds"]).is_err());
        assert!(parse_from(&["--onnx", "m.onnx", "--shape", "1", "--all"]).is_err());

        let dir = tempfile::tempdir().unwrap();
        let config = format!("--config={}", dir.path().join(SIDECAR).display());
        let args = with_sidecar(dir.path(), r#"{"boquilahub":true}"#, &[]).unwrap();
        assert_eq!(args.study, ["hub"]);
        let args = parse_from(&[&config, "--study", "five", "other"]).unwrap();
        assert_eq!(args.study, ["five", "other"]);
        let args = parse_from(&[&config, "--list-models", "--all"]).unwrap();
        assert_eq!(args.study, ["all"]);
    }

    #[test]
    fn check_cache_is_read_only_and_keeps_model_filters() {
        let args = parse_from(&["--check-cache"]).unwrap();
        assert!(args.check_cache && !args.resume);
        assert_eq!(args.output, Path::new("-"));
        assert_eq!(args.study, ["all"]);
        let dir = tempfile::tempdir().unwrap();
        let config = format!("--config={}", dir.path().join(SIDECAR).display());
        let settings = r#"{"group":"other","models":["A"],"batches":[4],"cache":"files",
            "output":"saved.json","resume":true,"import_matched":"previous"}"#;
        let args = with_sidecar(
            dir.path(),
            settings,
            &[&config, "--check-cache", "--boquilahub"],
        )
        .unwrap();
        assert!(args.check_cache && !args.resume && args.import_matched.is_none());
        assert_eq!(args.output, Path::new("-"));
        assert_eq!(args.cache, dir.path().join("files"));
        assert!(!args.cache.exists());
        let catalog = [
            json!({"study":"hub","model":"A","batch":1}),
            json!({"study":"hub","model":"A","batch":4}),
            json!({"study":"other","model":"A","batch":4}),
            json!({"study":"hub","model":"B","batch":4}),
        ];
        assert_eq!(select(&args, &catalog).unwrap(), catalog[1..2]);
        for option in [
            "--check",
            "--plan",
            "--list",
            "--list-models",
            "--prepare-only",
            "--resume",
            "--output=saved.json",
            "--import-matched=previous",
        ] {
            assert!(parse_from(&["--check-cache", option]).is_err(), "{option}");
        }
        assert!(parse_from(&["--check-cache", "--onnx", "m.onnx", "--shape", "1"]).is_err());
        assert!(with_sidecar(dir.path(), r#"{"check_cache":true}"#, &[]).is_err());
    }

    #[test]
    fn local_settings_resolve_beside_config_and_inspection_is_offline() {
        let dir = tempfile::tempdir().unwrap();
        let text = r#"{"onnx":"file with spaces.onnx","shape":[1,2],"input":"data.bin",
            "resume":true,"output":"report.json","base_url":"mirror"}"#;
        let args = with_sidecar(dir.path(), text, &[]).unwrap();
        assert_eq!(args.onnx, [dir.path().join("file with spaces.onnx")]);
        assert_eq!(args.input, Some(dir.path().join("data.bin")));
        assert_eq!(
            args.base_url,
            Some(dir.path().join("mirror").display().to_string())
        );
        for mode in ["--list-models", "--list", "--check"] {
            let args = parse_from(&[
                "--config",
                args.config.as_ref().unwrap().to_str().unwrap(),
                mode,
            ])
            .unwrap();
            assert!(args.onnx.is_empty() && args.shape.is_empty() && args.input.is_none());
            assert!(!args.resume && args.output == Path::new("-"));
        }
    }

    #[test]
    fn reject_invalid_settings_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        for text in [
            "[]",
            "{",
            r#"{"models":"A","models":"B"}"#,
            r#"{"study":"hub","group":"five"}"#,
            r#"{"skip-app":true,"skip_app":true}"#,
            r#"{"backend":null}"#,
            r#"{"models":[]}"#,
            r#"{"models":["A","--list"]}"#,
            r#"{"models":{"name":"A"}}"#,
            r#"{"runs":0}"#,
            r#"{"threads":1025}"#,
            r#"{"timing_only":"false"}"#,
            r#"{"config":"other.json"}"#,
            r#"{"asan":"other.dll"}"#,
            r#"{"typo":1}"#,
            r#"{"output":"steelix-bench.config.json"}"#,
            r#"{"output":"a","cache":"a"}"#,
        ] {
            assert!(with_sidecar(dir.path(), text, &[]).is_err(), "{text}");
            assert_eq!(fs::read_to_string(dir.path().join(SIDECAR)).unwrap(), text);
        }
        for argv in [
            &["--threads=1", "--threads", "2"][..],
            &["--output=one", "-otwo"],
            &["--output", "cache", "--cache", "./cache"],
            &["--onnx", "a.onnx", "./a.onnx", "--shape", "1", "2"],
            &[
                "--onnx",
                "a.onnx",
                "--shape",
                "1",
                "2",
                "-o",
                "dir/../a.onnx",
            ],
            &[
                "--input", "a.bin", "--onnx", "m.onnx", "--shape", "1", "2", "-o", "a.bin",
            ],
            &["--shape", "1", "2"],
            &["--check", "--models", "A"],
            &["--onnx", "a.onnx"],
        ] {
            assert!(parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn prefer_hub_and_validate_model_batch_pairs() {
        let catalog = [
            json!({"study":"smoke","model":"linear","batch":1}),
            json!({"study":"hub","model":"A","batch":1}),
            json!({"study":"hub","model":"A","batch":4}),
            json!({"study":"other","model":"A","batch":1}),
            json!({"study":"other","model":"B","batch":1}),
            json!({"study":"five","model":"B","batch":1}),
        ];
        let run = |argv: &[&str]| select(&parse_from(argv)?, &catalog);
        assert_eq!(run(&["--study", "all"]).unwrap(), catalog[1..]);
        assert_eq!(run(&["--models", "A"]).unwrap(), catalog[1..2]);
        assert_eq!(
            run(&["--models", "linear", "--models", "A"]).unwrap(),
            catalog[..2]
        );
        assert_eq!(
            run(&["--study", "other", "--models", "A"]).unwrap(),
            catalog[3..4]
        );
        assert!(run(&["--models", "A", "linear", "--batches", "1", "4"]).is_err());
        assert!(run(&["--models", "B"]).is_err());
        assert!(run(&["--models", "unknown"]).is_err());
    }
}
