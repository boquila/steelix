//! The embedded manifest is the only source of trusted paths and digests.
//! Unpack into a private directory, verifying every byte before any launch.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path};
use tempfile::TempDir;

const BUILD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/build.json"));

pub fn manifest() -> Result<Value> {
    Ok(serde_json::from_slice(BUILD)?)
}

pub fn extract() -> Result<TempDir> {
    let bytes = env!("STEELIX_ARCHIVE_BYTES").parse::<u64>()?;
    ensure!(bytes != 0, "No native workers in this development build");
    // macOS code signing covers the whole image. For larger CUDA packages,
    // build.ps1 appends a stream after linking to avoid compiler size limits.
    #[cfg(target_os = "macos")]
    let stream = &include_bytes!(env!("STEELIX_ARCHIVE"))[..];
    #[cfg(not(target_os = "macos"))]
    let stream = {
        use std::io::{Seek, SeekFrom};
        let mut file = File::open(std::env::current_exe()?)?;
        let start = file
            .metadata()?
            .len()
            .checked_sub(bytes)
            .context("Truncated executable")?;
        file.seek(SeekFrom::Start(start))?;
        file
    };
    let temp = tempfile::Builder::new()
        .prefix("steelix-bench-")
        .tempdir()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700))?;
    }
    let build = manifest()?;
    unpack(stream, temp.path(), &build["files_sha256"]).context("Extracting native workers")?;
    fs::write(temp.path().join("build.json"), BUILD)?;
    Ok(temp)
}

fn unpack(stream: impl Read, folder: &Path, hashes: &Value) -> Result<()> {
    let expected = hashes.as_object().context("Missing native file hashes")?;
    let mut archive = tar::Archive::new(zstd::Decoder::new(stream)?);
    let mut buffer = vec![0u8; 128 * 1024];
    let mut count = 0;
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        ensure!(
            entry.header().entry_type().is_file()
                && path.components().all(|c| matches!(c, Component::Normal(_))),
            "Invalid archive entry"
        );
        let name = path
            .to_str()
            .context("Invalid bundle path")?
            .replace('\\', "/");
        let sha = expected
            .get(&name)
            .and_then(Value::as_str)
            .with_context(|| format!("Unexpected file in bundle: {name}"))?;
        let dest = folder.join(&path);
        fs::create_dir_all(dest.parent().context("Missing file parent")?)?;
        // create_new also rejects duplicates and case-insensitive collisions.
        let mut file = File::create_new(&dest)?;
        let mut hash = Sha256::new();
        loop {
            let n = entry.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            file.write_all(&buffer[..n])?;
            hash.update(&buffer[..n]);
        }
        ensure!(
            hex::encode(hash.finalize()) == sha,
            "Packaged file changed: {name}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o700))?;
        }
        count += 1;
    }
    ensure!(count == expected.len(), "Missing packaged files");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn archive(names: &[&str]) -> Vec<u8> {
        let mut tar = tar::Builder::new(zstd::Encoder::new(vec![], 1).unwrap());
        for name in names {
            let mut header = tar::Header::new_gnu();
            header.set_size(4);
            tar.append_data(&mut header, name, &b"test"[..]).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap()
    }

    #[test]
    fn decoder_checks_each_file_and_the_complete_set() {
        let hashes = json!({"runners/worker": hex::encode(Sha256::digest(b"test"))});
        let dir = tempfile::tempdir().unwrap();
        let bytes = archive(&["runners/worker"]);
        unpack(&bytes[..], dir.path(), &hashes).unwrap();
        assert_eq!(
            fs::read(dir.path().join("runners/worker")).unwrap(),
            b"test"
        );
        for names in [
            vec![],
            vec!["other"],
            vec!["runners/worker", "runners/worker"],
        ] {
            let dir = tempfile::tempdir().unwrap();
            assert!(unpack(&archive(&names)[..], dir.path(), &hashes).is_err());
        }
        let dir = tempfile::tempdir().unwrap();
        assert!(unpack(&bytes[..], dir.path(), &json!({"runners/worker": "wrong"})).is_err());
    }
}
