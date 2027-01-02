//! Verify content-addressed objects before staging the native workers' input files.
use crate::{Args, V, digest, download, local};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

const SMOKE_INPUT: [u8; 8] = [0, 0, 128, 63, 0, 0, 0, 64];
const RESERVE: u64 = 64 << 20;

#[derive(serde::Deserialize)]
pub struct Source {
    path: String,
    pub length: u64,
}

#[derive(serde::Deserialize)]
pub struct Mirror {
    base_url: String,
    pub files: BTreeMap<String, Source>,
}

// The binary can plan a study and check a cache without contacting the Hub.
pub static MIRROR: LazyLock<Mirror> = LazyLock::new(|| {
    serde_json::from_slice(include_bytes!("../mirror.json")).expect("invalid embedded mirror.json")
});

impl Source {
    pub fn url(&self) -> String {
        format!("{}/{}", MIRROR.base_url, self.path)
    }
}

pub fn required(case: &V) -> Vec<String> {
    // Hub generates its primary input locally, even when a photo check is requested.
    ["graph", "external", "app", "photo_feed", "feed"]
        .into_iter()
        .filter(|&key| key != "feed" || case["study"] != "hub")
        .filter_map(|key| case[key].as_str().map(str::to_owned))
        .collect()
}

fn object(cache: &Path, sha: &str) -> Result<PathBuf> {
    ensure!(
        sha.len() == 64
            && sha
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "Invalid catalog SHA-256"
    );
    Ok(cache.join(sha))
}

/// Check each object once, then identify every case that depends on a bad object.
pub fn check_cache(cache: &Path, cases: &[V]) -> Result<V> {
    let keys: BTreeSet<_> = cases.iter().flat_map(required).collect();
    let files = keys.len();
    let mut missing = BTreeSet::new();
    let mut corrupt = BTreeSet::new();
    for key in keys {
        let path = object(cache, &key)?;
        match fs::metadata(&path) {
            Ok(meta) => {
                if !meta.is_file() || digest(&path)? != key {
                    corrupt.insert(key);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                missing.insert(key);
            }
            Err(err) => return Err(err).with_context(|| format!("Checking {}", path.display())),
        }
    }

    let mut incomplete = Vec::new();
    for case in cases {
        let needed: BTreeSet<_> = required(case).into_iter().collect();
        let missing: Vec<_> = needed.intersection(&missing).collect();
        let corrupt: Vec<_> = needed.intersection(&corrupt).collect();
        if !missing.is_empty() || !corrupt.is_empty() {
            incomplete.push(json!({
                "study": case["study"], "model": case["model"], "batch": case["batch"],
                "missing": missing, "corrupt": corrupt,
            }));
        }
    }
    Ok(json!({
        "ready": missing.is_empty() && corrupt.is_empty(),
        "files": files, "verified": files - missing.len() - corrupt.len(),
        "missing_count": missing.len(), "corrupt_count": corrupt.len(),
        "missing": missing, "corrupt": corrupt, "incomplete_cases": incomplete,
    }))
}

fn fetch(cache: &Path, base: Option<&str>, sha: &str) -> Result<u64> {
    let dest = object(cache, sha)?;
    let cached = dest.is_file();
    if cached && digest(&dest)? == sha {
        return Ok(0);
    }
    let source = MIRROR.files.get(sha);
    if base.is_none() && source.is_none() {
        let issue = if cached {
            "SHA-256 mismatch"
        } else {
            "Missing file"
        };
        bail!(
            "{issue} in cache for {sha}. Set --base-url to a directory or HTTPS mirror, or run --study smoke offline."
        );
    }
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".steelix-download-{sha}-"))
        .suffix(".part")
        .tempfile_in(cache)?;
    let size = download::fetch(base, source, sha, &mut tmp)?;
    tmp.flush()?;
    ensure!(
        size > 0 && digest(tmp.path())? == sha,
        "SHA-256 mismatch for {sha}"
    );
    tmp.persist(dest)?;
    Ok(size)
}

pub fn prepare(args: &Args, cases: &[V]) -> Result<V> {
    prepare_objects(
        &args.cache,
        args.base_url.as_deref().filter(|s| !s.is_empty()),
        cases,
    )
}

fn prepare_objects(cache: &Path, base: Option<&str>, cases: &[V]) -> Result<V> {
    fs::create_dir_all(cache)?;
    // The launcher holds the cache lock. Remove only partial transfers that it owns.
    let stale = regex::Regex::new(r"^\.steelix-download-[0-9a-f]{64}-[A-Za-z0-9_]+\.part$")?;
    for entry in fs::read_dir(cache)? {
        let entry = entry?;
        if stale.is_match(&entry.file_name().to_string_lossy()) && entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
        }
    }
    let keys: Vec<_> = cases
        .iter()
        .flat_map(required)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut known = 0;
    for key in &keys {
        if !object(cache, key)?.is_file() {
            known += MIRROR.files.get(key).map_or(0, |source| source.length);
        }
    }
    ensure!(
        known == 0 || fs2::available_space(cache)? >= known + RESERVE,
        "Insufficient free space in cache for {known} bytes of downloads"
    );

    // Limit simultaneous transfers, and stop scheduling new ones on the first failure.
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let worker = || -> Result<u64> {
        let mut bytes = 0;
        while let Some(key) = keys.get(next.fetch_add(1, Ordering::Relaxed)) {
            bytes += fetch(cache, base, key).inspect_err(|_| {
                next.store(keys.len(), Ordering::Relaxed);
            })?;
            let count = done.fetch_add(1, Ordering::Relaxed) + 1;
            eprintln!("Verified {count}/{} files", keys.len());
        }
        Ok(bytes)
    };
    let bytes = std::thread::scope(|scope| -> Result<u64> {
        let workers: Vec<_> = (0..keys.len().min(4))
            .map(|_| scope.spawn(worker))
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("asset worker panicked"))
            .sum()
    })?;
    Ok(json!({"files":keys.len(), "downloaded_bytes":bytes}))
}

fn link(src: &Path, dst: &Path) -> Result<()> {
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst).with_context(|| format!("Cannot stage {}", src.display()))?;
    }
    Ok(())
}

fn elements(shape: &V) -> Result<usize> {
    shape
        .as_array()
        .context("Expected an input shape")?
        .iter()
        .try_fold(1usize, |n, dim| {
            let d = dim.as_u64().context("Invalid input dimension")?;
            n.checked_mul(usize::try_from(d)?)
                .context("Input shape overflow")
        })
}

// Named feeds start with the original manifest JSON, including spaces after commas.
fn header(value: &V) -> String {
    match value {
        V::Array(items) => format!(
            "[{}]",
            items.iter().map(header).collect::<Vec<_>>().join(", ")
        ),
        _ => value.to_string(),
    }
}

fn split_input(src: &mut impl Read, dest: &Path, size: usize) -> Result<()> {
    let copied = io::copy(&mut src.take(size as u64), &mut File::create(dest)?)?;
    ensure!(copied == size as u64, "Truncated input {}", dest.display());
    Ok(())
}

fn stage_named(feeds: &V, path: &Path, work: &Path) -> Result<()> {
    let mut src = BufReader::new(File::open(path)?);
    let expected = header(feeds);
    let mut bytes = vec![0; expected.len()];
    src.read_exact(&mut bytes)?;
    ensure!(
        bytes == expected.as_bytes(),
        "Named inputs do not match the catalog"
    );
    fs::write(work.join("inputs.json"), bytes)?;
    for (i, feed) in feeds
        .as_array()
        .context("Expected named inputs")?
        .iter()
        .enumerate()
    {
        let width = match feed[1].as_str() {
            Some("bool") => 1,
            Some("i32" | "f32") => 4,
            Some("i64") => 8,
            _ => bail!("Unknown named input type"),
        };
        let size = elements(&feed[2])?
            .checked_mul(width)
            .context("Input size overflow")?;
        split_input(&mut src, &work.join(format!("in{i}.bin")), size)?;
    }
    ensure!(src.read(&mut [0])? == 0, "Unexpected trailing input bytes");
    Ok(())
}

pub fn stage(case: &V, cache: &Path, work: &Path, bundled: Option<&Path>) -> Result<()> {
    fs::create_dir_all(work)?;
    ensure!(
        fs::read_dir(work)?.next().is_none(),
        "Input directory is not empty"
    );
    let path = |key: &str| object(cache, case[key].as_str().context("Missing catalog digest")?);
    let graph = work.join("model.onnx");
    if let Some(model) = bundled {
        link(model, &graph)?;
        ensure!(digest(&graph)? == case["graph"], "Damaged preflight graph");
    } else {
        link(&path("graph")?, &graph)?;
    }
    if let Some(feeds) = case.get("feeds") {
        return stage_named(feeds, &path("feed")?, work);
    }
    if case["study"] == "clouds" {
        File::create(work.join("unbatched"))?;
    }
    let shape = &case["shape"];
    let count = elements(shape)?;
    let size = count.checked_mul(4).context("Input size overflow")?;
    fs::write(work.join("input-shape.json"), serde_json::to_vec(shape)?)?;
    let data = work.join("input.bin");
    if bundled.is_some() {
        fs::write(&data, SMOKE_INPUT)?;
    } else if case["study"] == "hub" && case["feed"] != case["photo_feed"] {
        let mut output = BufWriter::new(File::create(&data)?);
        local::generate(
            &mut output,
            count,
            shape.as_array().is_some_and(|s| s.len() == 2),
        )?;
        output.flush()?;
    } else if case.get("external").is_some() {
        link(&path("external")?, &work.join("model.onnx_data"))?;
        let mut src = File::open(path("feed")?)?;
        let stride = count.checked_mul(8).context("Token size overflow")?;
        ensure!(
            src.metadata()?.len()
                == (stride as u64)
                    .checked_mul(2)
                    .context("Token size overflow")?,
            "Invalid token feed"
        );
        split_input(&mut src, &work.join("input-ids.bin"), stride)?;
        split_input(&mut src, &work.join("attention-mask.bin"), stride)?;
        return Ok(());
    } else {
        link(&path("feed")?, &data)?;
    }
    ensure!(
        data.metadata()?.len() == size as u64 && digest(&data)? == case["feed"],
        "FP32 feed does not match the catalog"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash;
    use tempfile::tempdir;

    fn save(dir: &Path, bytes: &[u8]) -> String {
        let key = hash(bytes);
        fs::write(dir.join(&key), bytes).unwrap();
        key
    }

    #[test]
    fn check_cache_does_not_create_an_absent_cache() -> Result<()> {
        let tmp = tempdir()?;
        let cache = tmp.path().join("absent");
        let graph = hash(b"graph");
        let case = json!({
            "study": "hub", "model": "sample", "batch": 1, "graph": graph, "feed": "generated",
        });
        let result = check_cache(&cache, &[case])?;
        assert_eq!(result["ready"], false);
        assert_eq!(result["files"], 1);
        assert_eq!(result["missing"], json!([graph]));
        assert_eq!(check_cache(&cache, &[])?["ready"], true);
        assert!(check_cache(&cache, &[json!({"graph":"../escape"})]).is_err());
        assert!(!cache.exists());
        Ok(())
    }

    #[test]
    fn check_cache_reports_shared_files_once_and_every_affected_case() -> Result<()> {
        let tmp = tempdir()?;
        let cache = tmp.path();
        let graph = save(cache, b"graph");
        let photo = hash(b"photo");
        let app = hash(b"app");
        fs::write(cache.join(&photo), b"damaged")?;
        let partial = cache.join(format!(".steelix-download-{app}-unfinished.part"));
        fs::write(&partial, b"pending")?;
        let cases = [
            json!({"study":"hub", "model":"a", "batch":1, "graph":graph}),
            json!({"study":"hub", "model":"a", "batch":4, "graph":graph, "photo_feed":photo}),
            json!({"study":"ultralytics", "model":"b", "batch":1, "graph":graph, "feed":photo, "app":app}),
        ];
        assert_eq!(
            check_cache(cache, &cases)?,
            json!({
                "ready": false, "files": 3, "verified": 1,
                "missing_count": 1, "corrupt_count": 1, "missing": [app], "corrupt": [photo],
                "incomplete_cases": [
                    {"study":"hub", "model":"a", "batch":4, "missing":[], "corrupt":[photo]},
                    {"study":"ultralytics", "model":"b", "batch":1, "missing":[app], "corrupt":[photo]},
                ],
            })
        );
        assert_eq!(fs::read(&partial)?, b"pending");
        assert_eq!(fs::read(cache.join(&photo))?, b"damaged");
        assert!(!cache.join(&app).exists());
        save(cache, b"photo");
        save(cache, b"app");
        let result = check_cache(cache, &cases)?;
        assert_eq!(result["ready"], true);
        assert_eq!(result["verified"], 3);
        assert_eq!(result["incomplete_cases"], json!([]));
        Ok(())
    }

    #[test]
    fn public_mirror_matches_every_study_object() -> Result<()> {
        let revision = MIRROR
            .base_url
            .strip_prefix("https://huggingface.co/boquila/steelix/resolve/")
            .unwrap();
        assert!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()));
        let manifest = crate::bundle::manifest()?;
        let cases = manifest["cases"].as_array().unwrap();
        let all: BTreeSet<_> = cases
            .iter()
            .filter(|c| c["study"] != "smoke")
            .flat_map(required)
            .collect();
        assert_eq!(all, MIRROR.files.keys().cloned().collect());
        let mut paths = BTreeSet::new();
        for source in MIRROR.files.values() {
            assert!(source.length > 0);
            assert!(!source.path.contains(".."));
            assert!(paths.insert(source.path.to_ascii_lowercase()));
        }
        for case in cases.iter().filter(|c| c["study"] != "smoke") {
            for key in ["graph", "app", "external", "feed", "photo_feed"] {
                if key == "feed" && case["study"] == "hub" {
                    continue;
                }
                if let Some(sha) = case[key].as_str() {
                    let path = &MIRROR.files[sha].path;
                    match key {
                        "graph" | "app" => assert!(path.ends_with(".onnx")),
                        "external" => {
                            let graph = &MIRROR.files[case["graph"].as_str().unwrap()].path;
                            assert_eq!(*path, format!("{graph}_data"));
                        }
                        _ => assert!(path.ends_with(".bin")),
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn source_by_digest_only() -> Result<()> {
        let tmp = tempdir()?;
        let key = hash(b"unlisted");
        let case = json!({"model":"yolov11n", "study":"hub", "graph":key, "feed":"generated"});
        assert_eq!(required(&case), [key]);
        let error = prepare_objects(tmp.path(), None, &[case]).unwrap_err();
        assert!(error.to_string().contains("--base-url"));
        assert!(object(tmp.path(), "../model").is_err());
        Ok(())
    }

    #[test]
    fn local_mirror_repairs_only_verified_objects() -> Result<()> {
        let tmp = tempdir()?;
        let cache = tmp.path().join("cache");
        fs::create_dir(&cache)?;
        let key = save(tmp.path(), b"graph");
        let feed = save(tmp.path(), &SMOKE_INPUT);
        let case = json!({"study":"clouds", "graph":key,"shape":[1,2],"feed":feed});
        let rows = [case.clone(), case.clone()];
        let mirror = tmp.path().to_str();
        let stale = cache.join(format!(".steelix-download-{key}-partial.part"));
        fs::write(&stale, b"incomplete")?;
        fs::write(cache.join("other.part"), b"keep")?;
        fs::write(cache.join(&key), b"bad")?;
        assert_eq!(
            prepare_objects(&cache, mirror, &rows)?,
            json!({"files":2,"downloaded_bytes":13})
        );
        assert!(!stale.exists());
        assert_eq!(fs::read(cache.join("other.part"))?, b"keep");
        assert_eq!(prepare_objects(&cache, None, &rows)?["downloaded_bytes"], 0);
        let work = tmp.path().join("run");
        stage(&case, &cache, &work, None)?;
        assert_eq!(fs::read(work.join("model.onnx"))?, b"graph");
        assert!(work.join("unbatched").is_file());
        assert_eq!(fs::read(work.join("input.bin"))?, SMOKE_INPUT);
        let broken = tmp.path().join("damaged");
        fs::write(tmp.path().join(&feed), b"wrong bytes")?;
        let error = prepare_objects(&broken, mirror, &rows).unwrap_err();
        assert!(error.to_string().contains("SHA-256 mismatch"));
        assert!(!broken.join(&feed).exists());
        Ok(())
    }

    #[test]
    fn bundled_preflight_checks_both_files() -> Result<()> {
        let tmp = tempdir()?;
        let root = tmp.path();
        let graph = save(root, b"linear");
        let bundled = root.join(&graph);
        let mut case =
            json!({"study":"smoke", "shape":[1,2], "graph":graph,"feed":hash(&SMOKE_INPUT)});
        stage(&case, root, &root.join("ok"), Some(&bundled))?;
        case["feed"] = json!(hash(b"incorrect"));
        assert!(stage(&case, root, &root.join("bad-feed"), Some(&bundled)).is_err());
        case["graph"] = json!(hash(b"incorrect"));
        let err = stage(&case, root, &root.join("bad-graph"), Some(&bundled)).unwrap_err();
        assert!(err.to_string().contains("preflight graph"));
        Ok(())
    }

    #[test]
    fn hub_generates_catalog_bytes_and_keeps_photo_inputs() -> Result<()> {
        let tmp = tempdir()?;
        let root = tmp.path();
        let graph = save(root, b"hub");
        let photo = save(root, &SMOKE_INPUT);
        for (shape, feed) in [
            (
                json!([1, 3, 224, 224]),
                "fa49ad92c6d74b2a5f7f937d045d35c5329802a668c1b7190ac8bf7687b6bbee",
            ),
            (
                json!([1, 160000]),
                "d25a9a625ac04bdb6983aa6dc38cb5dcbb3481b1e20743f2706546bde4635205",
            ),
        ] {
            let case =
                json!({"study":"hub","graph":graph,"feed":feed,"photo_feed":photo,"shape":shape});
            assert_eq!(required(&case), [graph.clone(), photo.clone()]);
            stage(&case, root, &root.join(feed), None)?;
        }
        let case =
            json!({"study":"hub","graph":graph,"shape":[1,2],"feed":photo,"photo_feed":photo});
        stage(&case, root, &root.join("photo"), None)?;
        Ok(())
    }

    #[test]
    fn named_inputs_validate_header_and_lengths() -> Result<()> {
        let tmp = tempdir()?;
        let root = tmp.path();
        let meta = br#"[["ids", "i64", [1, 2]], ["empty", "f32", [1, 0]], ["branch", "bool", []]]"#;
        let feeds: V = serde_json::from_slice(meta)?;
        let mut raw = meta.to_vec();
        raw.extend(0u8..16);
        raw.push(1);
        let mut case = json!({"study":"other","graph":save(root,b"graph"),"feed":save(root,&raw),"feeds":feeds});
        let work = root.join("run");
        stage(&case, root, &work, None)?;
        assert_eq!(fs::read(work.join("inputs.json"))?, meta);
        assert_eq!(
            fs::read(work.join("in0.bin"))?,
            &raw[meta.len()..meta.len() + 16]
        );
        assert!(fs::read(work.join("in1.bin"))?.is_empty());
        assert_eq!(fs::read(work.join("in2.bin"))?, [1]);
        for altered in [
            &raw[..raw.len() - 1],
            &[raw.as_slice(), b"!"].concat(),
            &[b"!".as_slice(), &raw].concat(),
        ] {
            let key = save(root, altered);
            case["feed"] = json!(key);
            assert!(stage(&case, root, &root.join(format!("bad-{key}")), None).is_err());
        }
        Ok(())
    }

    #[test]
    fn external_weights_and_token_pairs() -> Result<()> {
        let tmp = tempdir()?;
        let root = tmp.path();
        let tokens: Vec<u8> = (0..32).collect();
        let mut case = json!({"study":"five","graph":save(root,b"graph"), "external":save(root,b"weights"),
                              "shape":[1,2],"feed":save(root,&tokens)});
        let work = root.join("run");
        stage(&case, root, &work, None)?;
        assert_eq!(fs::read(work.join("model.onnx_data"))?, b"weights");
        assert_eq!(fs::read(work.join("input-ids.bin"))?, &tokens[..16]);
        assert_eq!(fs::read(work.join("attention-mask.bin"))?, &tokens[16..]);
        case["feed"] = json!(save(root, &tokens[..31]));
        assert!(stage(&case, root, &root.join("truncated"), None).is_err());
        Ok(())
    }
}
