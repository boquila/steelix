//! Build the catalog separately from the compressed native workers. Planning
//! a study never needs to decompress CUDA libraries or execute a worker.
mod catalog;

use anyhow::{Context, Result, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};

fn workers(dir: &Path, compact: bool, os: &str) -> Result<BTreeMap<String, PathBuf>> {
    let exe = if os == "windows" { ".exe" } else { "" };
    let mut groups = vec!["runners"];
    if !compact {
        groups.push("applications");
        if os != "macos" {
            groups.push("cuda");
        }
        if os == "windows" {
            groups.push("dawn");
        }
    }

    let mut files = BTreeMap::from([("linear.onnx".to_owned(), dir.join("linear.onnx"))]);
    for group in groups {
        let folder = dir.join(group);
        for item in
            fs::read_dir(&folder).with_context(|| format!("Reading {}", folder.display()))?
        {
            let item = item?;
            let file = item
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("Non-UTF8 filename"))?;
            ensure!(
                item.path().is_file(),
                "Unexpected directory in {group}: {file}"
            );
            files.insert(format!("{group}/{file}"), item.path());
        }
        let names: &[&str] = match group {
            "runners" => &[
                "steelix-timing",
                "steelix-allocations",
                "ort-timing",
                "ort-allocations",
            ],
            "applications" => &["stock", "adapter"],
            _ => &["ort-timing", "ort-allocations"],
        };
        for name in names {
            ensure!(
                files.contains_key(&format!("{group}/{name}{exe}")),
                "Missing {group}/{name}{exe}"
            );
        }
    }
    if !compact {
        for photo in ["bus.jpg", "zidane.jpg", "boats.jpg"] {
            ensure!(
                files.contains_key(&format!("applications/{photo}")),
                "Missing {photo}"
            );
        }
    }
    Ok(files)
}

fn package(dir: &Path, archive: &Path, compact: bool) -> Result<BTreeMap<String, String>> {
    let os = env::var("CARGO_CFG_TARGET_OS")?;
    let files = workers(dir, compact, &os)?;
    let out = BufWriter::new(File::create(archive)?);
    let mut tar = tar::Builder::new(zstd::Encoder::new(out, 3)?);
    let mut hashes = BTreeMap::new();
    for (name, path) in files {
        let mut file = File::open(&path).with_context(|| format!("Opening {}", path.display()))?;
        let mut header = tar::Header::new_gnu();
        header.set_mode(0o700);
        header.set_size(file.metadata()?.len());
        // Normalized tar metadata and sorted paths keep timestamps and host
        // user IDs out of the bundle. Materialize symlinked libraries as files.
        tar.append_data(&mut header, &name, &mut file)?;
        let mut hash = Sha256::new();
        io::copy(&mut File::open(&path)?, &mut hash)?;
        hashes.insert(name, hex::encode(hash.finalize()));
    }
    tar.into_inner()?.finish()?.into_inner()?.sync_all()?;
    if os == "windows" && !compact {
        let dawn = hashes
            .get("dawn/webgpu_dawn.dll")
            .context("Missing Vulkan Dawn")?;
        let stock = hashes
            .get("runners/webgpu_dawn.dll")
            .context("Missing stock Dawn")?;
        ensure!(stock != dawn, "Both Dawn libraries are identical");
    }
    Ok(hashes)
}

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=catalog.rs");
    for name in ["PAYLOAD", "REVISION", "COMPACT", "PUBLIC_URL"] {
        println!("cargo:rerun-if-env-changed=STEELIX_BENCH_{name}");
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cases = catalog::catalog(&root)?;
    let compact = env::var("STEELIX_BENCH_COMPACT").as_deref() == Ok("1");
    let mut size = 0;
    let mut revision = String::new();
    let mut hashes = BTreeMap::new();
    if let Some(dir) = env::var_os("STEELIX_BENCH_PAYLOAD") {
        let dir = PathBuf::from(dir);
        ensure!(
            dir.is_absolute(),
            "Expected an absolute native payload path"
        );
        println!("cargo:rerun-if-changed={}", dir.display());
        revision = env::var("STEELIX_BENCH_REVISION")?;
        ensure!(
            revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit()),
            "Invalid revision"
        );
        let archive = dir.with_file_name("payload.tar.zst");
        hashes = package(&dir, &archive, compact)?;
        size = archive.metadata()?.len();
        if env::var("CARGO_CFG_TARGET_OS")? == "macos" {
            println!("cargo:rustc-env=STEELIX_ARCHIVE={}", archive.display());
        }
    } else {
        // Unit tests exercise the catalog and decoder without staging workers.
        let empty = out.join("empty");
        fs::write(&empty, [])?;
        println!("cargo:rustc-env=STEELIX_ARCHIVE={}", empty.display());
    }
    let manifest = json!({
        "revision": revision, "compact": compact, "cases": cases, "files_sha256": hashes,
        "public_mirror": env::var("STEELIX_BENCH_PUBLIC_URL").unwrap_or_default(),
    });
    fs::write(out.join("build.json"), serde_json::to_vec(&manifest)?)?;
    println!("cargo:rustc-env=STEELIX_ARCHIVE_BYTES={size}");
    Ok(())
}
