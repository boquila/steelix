//! One native launcher owns case selection, checkpoints and worker lifetimes.
mod accuracy;
mod application;
mod args;
mod assets;
mod backends;
mod bundle;
#[cfg(test)]
#[path = "../catalog.rs"]
mod catalog;
mod detector;
mod download;
mod graphics;
mod hardware;
mod local;
mod matched;
mod measure;
mod passes;
mod store;
mod trace;
mod worker;

use anyhow::{Context as _, Result, ensure};
pub use args::Args;
use serde_json::{Value as V, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const SCHEMA: &str = "steelix-bench/v4";

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Unsupported(pub String);
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Unavailable(pub String);

pub struct Context<'a> {
    pub args: &'a Args,
    pub bundle: &'a Path,
    pub build: &'a V,
    pub hardware: &'a V,
    pub sides: Vec<String>,
    pub store: store::Store,
    pub shaders: PathBuf,
}

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn digest(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut file, &mut h)?;
    Ok(hex::encode(h.finalize()))
}
fn fingerprint(v: &V) -> String {
    hash(&serde_json::to_vec(v).expect("serializable JSON value"))
}
fn utc() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn any(v: &V) -> bool {
    v.as_object().is_some_and(|o| !o.is_empty())
}

fn selection(args: &Args, manifest: &mut V, report: &mut V, hardware: &V) -> Result<Vec<String>> {
    let compact = manifest["compact"] == true;
    let mut requested = backends::requested(args, compact)?;
    if requested == ["auto"] && !hardware.is_null() {
        requested = backends::automatic(args, compact, hardware);
    }
    report["requested_backends"] = json!(requested);
    let (sides, skipped, errors) = backends::resolve_detailed(args, &requested, compact, hardware)
        .inspect_err(|err| {
            if let Some(e) = err.downcast_ref::<backends::SelectionError>() {
                report["backends"] = json!(e.sides);
                report["skipped_backends"] = e.skipped.clone();
                report["backend_errors"] = e.errors.clone();
            }
        })?;
    report["backends"] = json!(sides);
    report["skipped_backends"] = skipped;
    report["backend_errors"] = errors;
    Ok(sides)
}

fn files(cases: &[V], mirror_smoke: bool) -> Vec<V> {
    cases
        .iter()
        .filter(|c| c["study"] != "local" && (mirror_smoke || c["study"] != "smoke"))
        .cloned()
        .collect()
}
fn plan_downloads(args: &Args, files: &[V], report: &mut V) {
    let sources = &assets::MIRROR.files;
    let needed = files
        .iter()
        .flat_map(assets::required)
        .filter(|k| !args.cache.join(k).is_file())
        .collect::<BTreeSet<_>>();
    let size: u64 = needed
        .iter()
        .filter_map(|k| sources.get(k).map(|s| s.length))
        .sum();
    let mirror: Vec<_> = needed
        .iter()
        .filter(|k| !sources.contains_key(k.as_str()))
        .collect();
    report["known_graph_bytes"] = json!(size);
    report["uncached_files"] = json!(needed);
    report["mirror_required"] = json!(mirror);
}

fn settings(args: &Args) -> Result<V> {
    let asan = args.asan.as_deref().map(digest).transpose()?;
    Ok(json!({
        "backend":args.backend,"cpu_isa":args.cpu_isa,"threads":args.threads,
        "trials":args.trials,"runs":args.runs,"warmup":args.warmup,"d3d12":args.d3d12,
        "vulkan_only":args.vulkan_only,"timing_only":args.timing_only,"skip_app":args.skip_app,
        "allow_software":args.allow_software,"expect_gpu":args.expect_gpu,
        "skip_unavailable":args.skip_unavailable,"asan_sha256":asan,
        "import_matched":args.import_matched.as_deref().map(|dir|digest(&dir.join("build-receipt.json"))).transpose()?
    }))
}

fn validate_prior(ctx: &Context, prior: &V, report: &V) -> Result<bool> {
    ensure!(
        prior["schema"] == SCHEMA,
        "Incompatible report format. Preserve the earlier report and choose another --output."
    );
    if prior["status"] == "error" && prior.get("results").is_none() {
        return Ok(false);
    }
    for field in ["hardware", "settings", "selected"] {
        ensure!(
            prior[field] == report[field],
            "Cannot resume: {field} changed. Choose a different --output."
        );
    }
    ctx.store.require(prior)?;
    let same_workers = prior["backends"] == report["backends"];
    ensure!(
        same_workers || ctx.args.skip_unavailable,
        "Cannot resume: backends changed. Choose a different --output."
    );
    Ok(same_workers && prior["build"] == report["build"] && ctx.store.confirmed(prior)?)
}

fn preflight(ctx: &mut Context, fixture: &V, report: &mut V) -> Result<()> {
    let start = Instant::now();
    let dir = tempfile::tempdir()?;
    let work = dir.path().join("probe");
    assets::stage(
        fixture,
        &ctx.args.cache,
        &work,
        Some(&ctx.bundle.join("linear.onnx")),
    )?;
    let probe = measure::measure(ctx, fixture, &work, 0, true, true)?;
    report["stages_seconds"]["preflight"] = json!(start.elapsed().as_secs_f64());
    ensure!(
        probe["different"] == false,
        "Bundled known-answer check failed"
    );
    let mut skipped = report["skipped_backends"].take();
    let mut errors = report["backend_errors"].take();
    let result = backends::exclude(
        ctx.args,
        &mut ctx.sides,
        &mut skipped,
        &mut errors,
        &probe["unavailable"],
        &probe["failures"],
    );
    report["backends"] = json!(ctx.sides);
    report["skipped_backends"] = skipped;
    report["backend_errors"] = errors;
    report["preflight"] = probe;
    result?;
    if let Some(name) = report["preflight"]["adapter"]["name"].as_str() {
        eprintln!("Verified GPU: {name}");
    }
    Ok(())
}

fn run_case(ctx: &Context, case: &V, i: usize, mirror_smoke: bool, adapter: &V) -> Result<V> {
    let temp = tempfile::tempdir()?;
    let work = temp.path().join("run");
    if case["study"] == "local" {
        local::stage(case, ctx.args, &work, i)?;
    } else {
        let smoke = ctx.bundle.join("linear.onnx");
        assets::stage(
            case,
            &ctx.args.cache,
            &work,
            (case["study"] == "smoke" && !mirror_smoke).then_some(smoke.as_path()),
        )?;
    }
    let mut data = match matched::load(ctx, case, &work)? {
        Some(imported) => imported,
        None => measure::measure(ctx, case, &work, i, false, false)?,
    };
    if !data["adapter"].is_null() && !adapter.is_null() {
        ensure!(
            data["adapter"]["name"] == adapter["name"],
            "GPU changed after preflight"
        );
    }
    if let Some(feed) = case.get("photo_feed") {
        let mut photo = case.clone();
        photo["feed"] = feed.clone();
        let folder = temp.path().join("photo");
        assets::stage(&photo, &ctx.args.cache, &folder, None)?;
        let check = measure::measure(ctx, &photo, &folder, i, true, false)?;
        if check["different"] == true {
            data["different"] = true.into();
        }
        data["photo_check"] = check;
    }
    if case.get("app").is_some() {
        let app = application::run(ctx, case, &work)?;
        if app
            .as_object()
            .is_some_and(|s| s.values().any(|r| r["different"] == true))
        {
            data["different"] = true.into();
        }
        data["application"] = app;
    }
    let failures = [&data["failures"], &data["photo_check"]["failures"]]
        .into_iter()
        .filter_map(V::as_object)
        .flat_map(|m| m.values().filter_map(V::as_str))
        .collect::<Vec<_>>()
        .join(" | ");
    if !failures.is_empty() {
        data["error"] = failures.into();
    }
    Ok(data)
}

fn unsupported(case: &V) -> bool {
    any(&case["unsupported"]) || any(&case["photo_check"]["unsupported"])
}

fn completed(row: &V) -> bool {
    row.get("error").is_none() && !unsupported(row) && any(&row["measurements"])
}

fn status(report: &mut V) -> u8 {
    let rows = report["results"].as_array().expect("results");
    let count = |test: fn(&V) -> bool| rows.iter().filter(|r| test(r)).count();
    let (done, failed, skips, different) = (
        count(completed),
        count(|r| r.get("error").is_some()),
        count(unsupported),
        count(|r| r["different"] == true),
    );
    report["completed_cases"] = done.into();
    report["failed_cases"] = failed.into();
    report["unsupported_cases"] = skips.into();
    report["different_cases"] = different.into();
    let (state, code) = if report["total_cases"] != done || any(&report["backend_errors"]) {
        ("incomplete", 2)
    } else if different > 0 {
        ("differences", 1)
    } else if any(&report["skipped_backends"]) {
        ("complete_with_skips", 0)
    } else {
        ("complete", 0)
    };
    report["status"] = state.into();
    code
}

fn print_result(row: &V) {
    if let Some(error) = row["error"].as_str() {
        eprintln!("Error: {error}");
    }
    if unsupported(row) {
        eprintln!("Unsupported: {}", row["unsupported"]);
    }
    if row["different"] == true {
        eprintln!("Output differences recorded");
    }
    if let Some(measurements) = row["measurements"].as_object() {
        let best = measurements
            .values()
            .filter_map(|r| r["summary"]["inputs_per_second"].as_f64())
            .fold(0., f64::max);
        for (side, r) in measurements {
            let rate = r["summary"]["inputs_per_second"]
                .as_f64()
                .unwrap_or_default();
            let warm = r["summary"]["warm_median_ms"].as_f64().unwrap_or_default();
            let bar = "#".repeat(((18. * rate / best).round() as usize).clamp(1, 18));
            let cpu = if any(&row["checks"][side]["cpu_ops"]) {
                " + CPU"
            } else {
                ""
            };
            eprintln!("{side}{cpu} {bar:18} {rate:9.2} inputs/s  {warm:9.3} ms warm");
        }
    }
}

fn checkpoint(ctx: &Context, output: &mut store::Output, report: &mut V) -> Result<()> {
    report["passes"] = ctx.store.stats();
    ctx.store.remember(report)?;
    output.write(report)
}

fn execute(
    args: &mut Args,
    output: &mut store::Output,
    old: Option<&V>,
    report: &mut V,
) -> Result<u8> {
    let mut build = bundle::manifest()?;
    let catalog = build
        .as_object_mut()
        .unwrap()
        .remove("cases")
        .context("Missing catalog")?;
    let catalog = catalog.as_array().context("Malformed catalog")?;
    let public = build
        .as_object_mut()
        .unwrap()
        .remove("public_mirror")
        .unwrap_or_default();
    let mirror_smoke = args.base_url.is_some();
    args.base_url = args
        .base_url
        .take()
        .or_else(|| std::env::var("STEELIX_BENCH_URL").ok())
        .or_else(|| public.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty());
    let compact = build["compact"] == true;
    args.skip_app |= compact;
    report["build"] = build.clone();

    let preview = args.plan || args.list || args.prepare_only || args.check_cache;
    let hardware = if preview {
        V::Null
    } else {
        hardware::snapshot()?
    };
    if !preview {
        report["hardware"] = hardware.clone();
    }
    let sides = selection(args, &mut build, report, &hardware)?;
    let mut cases = if args.check {
        Vec::new()
    } else if !args.onnx.is_empty() {
        local::cases(args)?
    } else {
        args::select(args, catalog)?
    };
    if args.list_models {
        let mut groups = BTreeMap::<&str, BTreeSet<&str>>::new();
        for case in &cases {
            groups
                .entry(case["study"].as_str().unwrap())
                .or_default()
                .insert(case["model"].as_str().unwrap());
        }
        report["models"] = json!(groups);
        report["status"] = "catalog".into();
        return Ok(0);
    }
    let app = application::enabled(&sides) || sides == ["auto"];
    for c in &mut cases {
        let map = c.as_object_mut().unwrap();
        if args.skip_app || !app {
            map.remove("app");
        }
        if args.skip_app {
            map.remove("photo_feed");
        }
    }
    if args.check_cache {
        let assets = assets::check_cache(&args.cache, &files(&cases, mirror_smoke))?;
        let ready = assets["ready"] == true;
        report["assets"] = assets;
        report["status"] = if ready { "ready" } else { "incomplete" }.into();
        return Ok(if ready { 0 } else { 2 });
    }
    if args.list || args.plan {
        let keys: BTreeSet<_> = cases.iter().flat_map(assets::required).collect();
        report["files"] = json!(keys);
        // Never leak a custom mirror URL or signed query into a saved plan.
        if args.base_url.is_none() {
            let mut sources = json!({});
            for key in &keys {
                if let Some(source) = assets::MIRROR.files.get(key) {
                    sources[key] = json!({"url": source.url(), "length": source.length});
                }
            }
            report["sources"] = sources;
        }
        if args.plan {
            plan_downloads(args, &files(&cases, mirror_smoke), report);
        }
        report["status"] = if args.plan { "plan" } else { "catalog" }.into();
        report["cases"] = V::Array(cases);
        return Ok(0);
    }
    if args.import_matched.is_some() {
        ensure!(
            sides == ["steelix-cuda"]
                && !args.timing_only
                && args.threads == 8
                && args.trials.is_none()
                && args.warmup.is_none()
                && args.runs.is_none(),
            "Matched checkpoints require Steelix CUDA and the original trial settings"
        );
    }
    let temporary = if args.check {
        Some(tempfile::tempdir()?)
    } else {
        None
    };
    if let Some(temp) = &temporary {
        args.cache = temp.path().to_owned();
    }
    let store = store::Store::open(&args.cache)?;
    if args.prepare_only {
        report["assets"] = assets::prepare(args, &files(&cases, mirror_smoke))?;
        report["status"] = "prepared".into();
        return Ok(0);
    }
    if args.asan.is_some() {
        ensure!(
            build["files_sha256"]
                .get("runners/steelix-heap.exe")
                .is_some(),
            "This build has no heap worker"
        );
    }
    let payload = bundle::extract()?;
    let shaders = args.cache.join("shaders").join(fingerprint(&hardware));
    std::fs::create_dir_all(&shaders)?;
    let mut ctx = Context {
        args,
        bundle: payload.path(),
        build: &build,
        hardware: &hardware,
        sides,
        store,
        shaders,
    };
    let fixture = catalog
        .iter()
        .find(|c| c["study"] == "smoke")
        .context("No smoke case")?;
    report["settings"] = settings(args)?;
    report["stages_seconds"] = json!({});
    report["results"] = json!([]);
    report["total_cases"] = cases.len().into();
    report["selected"] = json!(cases);
    let reuse = if let Some(previous) = old {
        validate_prior(&ctx, previous, report)?
    } else {
        false
    };
    preflight(&mut ctx, fixture, report)?;
    if args.check {
        let (s, code) = if any(&report["backend_errors"]) {
            ("incomplete", 2)
        } else if any(&report["skipped_backends"]) {
            ("checked_with_skips", 0)
        } else {
            ("checked", 0)
        };
        report["status"] = s.into();
        return Ok(code);
    }
    let mut pending = Vec::new();
    if let Some(previous) = old {
        let same = reuse && previous["backends"] == report["backends"];
        if same {
            for row in previous["results"]
                .as_array()
                .context("Invalid checkpoint")?
            {
                if completed(row) {
                    report["results"].as_array_mut().unwrap().push(row.clone());
                }
            }
        } else {
            // Save a distinct original before replacing a changed build or an
            // unauthenticated report. Replay still checks individual pass IDs.
            let name = format!(
                "{}-{}.json",
                args.output
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy(),
                &fingerprint(previous)[..16]
            );
            let mut archived = store::Output::open(&args.output.with_file_name(name))?;
            if let Some(copy) = archived.read()? {
                ensure!(&copy == previous, "Conflicting previous report");
            } else {
                archived.write(previous)?;
            }
        }
    }
    let saved = report["results"].as_array().unwrap();
    for (i, c) in cases.iter().enumerate() {
        if !saved.iter().any(|row| &row["case"] == c) {
            pending.push((i, c.clone()));
        }
    }
    report["resumed_cases"] = json!(saved.len());
    let mut inputs = files(
        &pending.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
        mirror_smoke,
    );
    if !application::enabled(&ctx.sides) {
        for c in &mut inputs {
            c.as_object_mut().unwrap().remove("app");
        }
    }
    let start = Instant::now();
    report["assets"] = assets::prepare(args, &inputs)?;
    report["stages_seconds"]["download"] = json!(start.elapsed().as_secs_f64());
    report["status"] = "running".into();
    if old.is_none() {
        checkpoint(&ctx, output, report)?;
    }
    let progress = Instant::now();
    let count = pending.len();
    eprintln!(
        "{} saved cases, {count} remaining. Repeat the command to resume.",
        report["resumed_cases"]
    );
    for (n, (i, case)) in pending.into_iter().enumerate() {
        let begin = Instant::now();
        let start = utc();
        eprintln!(
            "{}/{} {} {} batch {}",
            i + 1,
            cases.len(),
            case["study"],
            case["model"],
            case["batch"]
        );
        let mut row = run_case(
            &ctx,
            &case,
            i,
            mirror_smoke,
            &report["preflight"]["adapter"],
        )
        .unwrap_or_else(|e| json!({"error":format!("{e:#}")}));
        row["case"] = case;
        row["started_utc"] = start.into();
        row["duration_seconds"] = json!(begin.elapsed().as_secs_f64());
        print_result(&row);
        report["results"].as_array_mut().unwrap().push(row);
        let done = n + 1;
        let eta = progress.elapsed().as_secs_f64() * (count - done) as f64 / done as f64;
        eprintln!(
            "{done}/{count} attempted this run, about {:.1} min left",
            eta / 60.
        );
        // All passes have already committed in SQLite. Keep a readable snapshot
        // without serializing every preceding case on each worker launch.
        if done == 1 || done % 10 == 0 {
            checkpoint(&ctx, output, report)?;
        }
    }
    report["passes"] = ctx.store.stats();
    let code = status(report);
    report["finished_utc"] = utc().into();
    ctx.store.remember(report)?;
    Ok(code)
}

fn launch() -> Result<u8> {
    let mut argv = std::env::args_os().skip(1);
    if argv.next().as_deref() == Some(std::ffi::OsStr::new("--_probe")) {
        let name = argv.next().context("Missing probe")?;
        ensure!(argv.next().is_none(), "Invalid probe");
        hardware::probe_main(name.to_str().context("Invalid probe")?)?;
        return Ok(0);
    }
    let mut args = args::parse()?;
    let mut output = store::Output::open(&args.output)?;
    let old = output.read()?;
    ensure!(
        old.is_none() || args.resume,
        "Output already exists. Choose another --output."
    );
    let mut report = json!({"schema":SCHEMA,"started_utc":utc()});
    let code = match execute(&mut args, &mut output, old.as_ref(), &mut report) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error:#}");
            if old.is_some() || report["status"] == "running" {
                return Ok(2);
            }
            report["status"] = "error".into();
            report["error"] = format!("{error:#}").into();
            2
        }
    };
    if report["finished_utc"].is_null() {
        report["finished_utc"] = utc().into();
    }
    if args.list_models && args.output == Path::new("-") && code == 0 {
        for (group, names) in report["models"].as_object().unwrap() {
            println!(
                "{group}: {}",
                names
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(V::as_str)
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    } else {
        output.write(&report)?;
        if args.output != Path::new("-") {
            eprintln!("{}: {}", report["status"], args.output.display());
        }
    }
    Ok(code)
}

fn main() -> ExitCode {
    match launch() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("Benchmark failed: {e:#}");
            ExitCode::from(2)
        }
    }
}
