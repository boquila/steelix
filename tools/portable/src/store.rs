//! Commit each finished worker pass independently of the human-readable report.
//! A crash can leave an older report. The pass cache still contains all commits.

use crate::{V, digest, fingerprint, hash};
use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use rusqlite::{Connection, params};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

pub struct Store {
    db: Connection,
    _lock: File,
    saved: Cell<usize>,
    reused: Cell<usize>,
}

fn checksum(id: &str, body: &[u8]) -> String {
    hex::encode(
        Sha256::new()
            .chain_update(id.as_bytes())
            .chain_update(body)
            .finalize(),
    )
}

impl Store {
    pub fn open(cache: &Path) -> Result<Self> {
        let dir = cache.join("measurements");
        fs::create_dir_all(&dir)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("active.lock"))?;
        FileExt::try_lock_exclusive(&lock).context("Another benchmark is using this cache")?;

        let path = dir.join("passes.sqlite");
        let db = Connection::open(&path)?;
        // SQLite rolls an interrupted transaction back on the next open. Keep the
        // record and its receipt in that same transaction, including CPU tensors.
        db.execute_batch("PRAGMA synchronous=FULL; PRAGMA fullfsync=ON;")?;
        let (version, app, tables): (i64, i64, i64) = db.query_row(
            "SELECT user_version, application_id, (SELECT count(*) FROM sqlite_schema)
             FROM pragma_user_version, pragma_application_id",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        if (version, app, tables) == (0, 0, 0) {
            let tx = db.unchecked_transaction()?;
            tx.execute_batch(
                "CREATE TABLE passes (id TEXT PRIMARY KEY, body BLOB NOT NULL, checksum TEXT NOT NULL);
                 CREATE TABLE recorded (id TEXT PRIMARY KEY);
                 CREATE TABLE reports (digest TEXT PRIMARY KEY);
                 PRAGMA application_id=0x53544231;
                 PRAGMA user_version=1;"
            )?;
            tx.commit()?;
        } else {
            ensure!(
                (version, app) == (1, 0x53544231),
                "Incompatible measurement cache at {}. Preserve it and its reports. Use the original launcher to resume.",
                path.display()
            );
        }
        Ok(Self {
            db,
            _lock: lock,
            saved: Cell::new(0),
            reused: Cell::new(0),
        })
    }

    fn checked(&self, key: &str, decode: bool) -> Result<Option<V>> {
        ensure!(!key.is_empty(), "Empty measurement ID");
        // Keep a receipt even if a row is lost. An absent, previously saved
        // measurement must stop the run before we repeat it.
        let mut query = self.db.prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM recorded WHERE id=?1), p.body, p.checksum
             FROM (SELECT ?1 AS id) AS k LEFT JOIN passes AS p ON p.id=k.id",
        )?;
        let mut rows = query.query([key])?;
        let row = rows.next()?.context("Missing cache query result")?;
        let recorded: bool = row.get(0)?;
        let body = row.get_ref(1)?;
        if !recorded && body == rusqlite::types::ValueRef::Null {
            return Ok(None);
        }
        let error =
            || format!("Missing or damaged measurement {key}. Restore the measurements cache.");
        let bytes = body.as_blob().with_context(error)?;
        let expected = row.get_ref(2)?.as_str().with_context(error)?;
        ensure!(recorded && checksum(key, bytes) == expected, "{}", error());
        // A report check need not deserialize potentially large reference tensors.
        Ok(Some(if decode {
            serde_json::from_slice(bytes).with_context(error)?
        } else {
            V::Null
        }))
    }

    pub fn get(&self, key: &str) -> Result<Option<V>> {
        let value = self.checked(key, true)?;
        if value.is_some() {
            self.reused.set(self.reused.get() + 1);
        }
        Ok(value)
    }

    pub fn save(&self, key: &str, value: &V) -> Result<()> {
        ensure!(!key.is_empty(), "Empty measurement ID");
        let body = serde_json::to_vec(value)?;
        let hash = checksum(key, &body);
        let tx = self.db.unchecked_transaction()?;
        tx.execute("INSERT INTO recorded VALUES (?1)", [key])?;
        tx.execute(
            "INSERT INTO passes VALUES (?1,?2,?3)",
            params![key, body, hash],
        )?;
        tx.commit()?;
        self.saved.set(self.saved.get() + 1);
        Ok(())
    }

    pub fn require(&self, report: &V) -> Result<()> {
        match report {
            V::Object(map) => {
                if let Some(id) = map.get("pass_id") {
                    let id = id.as_str().context("Invalid measurement ID in report")?;
                    ensure!(
                        self.checked(id, false)?.is_some(),
                        "Missing measurement {id}. Restore the measurements cache."
                    );
                }
                for child in map.values() {
                    self.require(child)?;
                }
            }
            V::Array(values) => {
                for child in values {
                    self.require(child)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn remember(&self, report: &V) -> Result<()> {
        self.db.execute(
            "INSERT OR IGNORE INTO reports VALUES (?1)",
            [fingerprint(report)],
        )?;
        Ok(())
    }

    pub fn confirmed(&self, report: &V) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM reports WHERE digest=?1)",
            [fingerprint(report)],
            |r| r.get(0),
        )?)
    }

    pub fn stats(&self) -> V {
        json!({"saved": self.saved.get(), "reused": self.reused.get()})
    }
}

// Hold the report independently of the cache. Two launches can use the same
// destination with different caches, including during a plan or a device check.
struct Reservation {
    _file: File,
    #[cfg(unix)]
    path: PathBuf,
}

#[cfg(windows)]
impl Reservation {
    fn acquire(path: PathBuf) -> Result<Self> {
        use std::os::windows::fs::OpenOptionsExt;
        // Delete on last handle close, even after forced process termination.
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(path)?;
        Ok(Self { _file: file })
    }
}

#[cfg(unix)]
impl Reservation {
    fn same_file(file: &File, path: &Path) -> Result<bool> {
        use std::os::unix::fs::MetadataExt;
        let held = file.metadata()?;
        let found = fs::symlink_metadata(path)?;
        Ok(held.dev() == found.dev() && held.ino() == found.ino())
    }

    fn acquire(path: PathBuf) -> Result<Self> {
        use std::io::Read;
        const MARKER: &[u8] = b"steelix-bench output lock v1\n";
        // Install a complete, already locked marker. If a previous process was
        // killed, take over its unlocked marker after checking the inode.
        let mut tmp = NamedTempFile::new_in(path.parent().unwrap())?;
        FileExt::try_lock_exclusive(tmp.as_file())?;
        tmp.write_all(MARKER)?;
        let file = match tmp.persist_noclobber(&path) {
            Ok(file) => file,
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                ensure!(
                    fs::symlink_metadata(&path)?.is_file(),
                    "Invalid report lock"
                );
                let mut file = File::open(&path)?;
                FileExt::try_lock_exclusive(&file)?;
                let mut marker = Vec::new();
                (&mut file)
                    .take((MARKER.len() + 1) as u64)
                    .read_to_end(&mut marker)?;
                ensure!(
                    marker == MARKER && Self::same_file(&file, &path)?,
                    "Unrecognized or replaced report lock"
                );
                file
            }
            Err(error) => return Err(error.into()),
        };
        Ok(Self { _file: file, path })
    }
}

#[cfg(unix)]
impl Drop for Reservation {
    fn drop(&mut self) {
        if Self::same_file(&self._file, &self.path).unwrap_or(false) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn signature(path: &Path) -> Result<Option<String>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    ensure!(
        meta.is_file() && !meta.permissions().readonly(),
        "Expected a writable regular report file at {}",
        path.display()
    );
    Ok(Some(digest(path)?))
}

pub struct Output {
    path: PathBuf,
    expected: Option<String>,
    _lock: Option<Reservation>,
}

impl Output {
    pub fn open(path: &Path) -> Result<Self> {
        if path == Path::new("-") {
            return Ok(Self {
                path: path.into(),
                expected: None,
                _lock: None,
            });
        }
        let path = std::path::absolute(path)?;
        let name = path.file_name().context("Expected an output filename")?;
        fs::create_dir_all(path.parent().unwrap())?;
        let key = hash(name.to_string_lossy().to_lowercase().as_bytes());
        let lock = Reservation::acquire(path.with_file_name(format!(".steelix-bench-{key}.lock")))
            .with_context(|| {
                format!(
                    "Cannot reserve {}. Check for another writer or a read-only folder.",
                    path.display()
                )
            })?;
        let expected = signature(&path)?;
        Ok(Self {
            path,
            expected,
            _lock: Some(lock),
        })
    }

    pub fn read(&self) -> Result<Option<V>> {
        let Some(expected) = &self.expected else {
            return Ok(None);
        };
        let bytes = fs::read(&self.path)?;
        ensure!(&hash(&bytes) == expected, "Report changed before reading");
        Ok(Some(serde_json::from_slice(&bytes).with_context(|| {
            format!("Cannot read report {}", self.path.display())
        })?))
    }

    pub fn write(&mut self, report: &V) -> Result<()> {
        if self.path == Path::new("-") {
            if report["status"] != "running" {
                let mut out = io::stdout().lock();
                serde_json::to_writer(&mut out, report)?;
                writeln!(out)?;
                out.flush()?;
            }
            return Ok(());
        }
        let dir = self.path.parent().unwrap();
        let mut tmp = NamedTempFile::new_in(dir)?;
        let mut bytes = serde_json::to_vec(report)?;
        bytes.push(b'\n');
        tmp.write_all(&bytes)?;
        tmp.as_file().sync_all()?;
        if self.expected.is_some() {
            ensure!(
                signature(&self.path)? == self.expected,
                "Report changed during the run: {}",
                self.path.display()
            );
            tmp.persist(&self.path)?;
        } else {
            tmp.persist_noclobber(&self.path)?;
        }
        self.expected = Some(hash(&bytes));
        #[cfg(unix)]
        File::open(dir)?.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn commits_before_a_report_exists_and_never_replaces_passes() -> Result<()> {
        let dir = tempdir()?;
        let store = Store::open(dir.path())?;
        assert!(Store::open(dir.path()).is_err());
        let value = json!({"elapsed_ns": 117, "source":{"pass_id":"a"}});
        assert!(store.get("a")?.is_none());
        store.save("a", &value)?;
        assert!(store.save("a", &json!({})).is_err());
        assert_eq!(store.stats(), json!({"saved":1,"reused":0}));
        drop(store);

        let store = Store::open(dir.path())?;
        let report = json!({"results":[{"partial_trials":{"steelix-cuda":[value]}}]});
        store.require(&report)?;
        assert!(!store.confirmed(&report)?);
        store.remember(&report)?;
        assert!(store.confirmed(&report)?);
        assert!(!store.confirmed(&json!({"results":[]}))?);
        assert_eq!(store.get("a")?, Some(value));
        assert_eq!(store.stats(), json!({"saved":0,"reused":1}));
        Ok(())
    }

    #[test]
    fn failed_insert_rolls_back_its_receipt() -> Result<()> {
        let dir = tempdir()?;
        let store = Store::open(dir.path())?;
        store.db.execute_batch(
            "CREATE TEMP TRIGGER fail BEFORE INSERT ON passes
             BEGIN SELECT RAISE(FAIL,'interrupted'); END;",
        )?;
        assert!(store.save("a", &json!(true)).is_err());
        drop(store);
        let store = Store::open(dir.path())?;
        assert!(store.get("a")?.is_none());
        store.save("a", &json!(true))?;
        Ok(())
    }

    #[test]
    fn damaged_swapped_or_missing_passes_stop_resume() -> Result<()> {
        let dir = tempdir()?;
        let store = Store::open(dir.path())?;
        for id in ["a", "b", "c"] {
            store.save(id, &json!({"value": id}))?;
        }
        store.db.execute_batch(
            "UPDATE passes SET (body, checksum)=(SELECT body,checksum FROM passes WHERE id='b') WHERE id='a';
             UPDATE passes SET checksum='damaged' WHERE id='b';
             DELETE FROM passes WHERE id='c';"
        )?;
        for id in ["a", "b", "c"] {
            assert!(store.get(id).is_err());
            assert!(
                store
                    .require(&json!({"results":[{"source":{"pass_id": id}}]}))
                    .is_err()
            );
        }
        assert!(store.require(&json!({"pass_id":"never-recorded"})).is_err());
        assert!(store.require(&json!({"pass_id":false})).is_err());
        Ok(())
    }

    #[test]
    fn preserves_legacy_cache() -> Result<()> {
        let dir = tempdir()?;
        let folder = dir.path().join("measurements");
        fs::create_dir(&folder)?;
        let path = folder.join("passes.sqlite");
        Connection::open(&path)?.execute_batch(
            "CREATE TABLE passes (id TEXT PRIMARY KEY, body BLOB, checksum TEXT);
             INSERT INTO passes VALUES ('a',x'30','x');",
        )?;
        let original = fs::read(&path)?;
        assert!(Store::open(dir.path()).is_err());
        assert_eq!(fs::read(path)?, original);
        Ok(())
    }

    #[test]
    fn report_has_one_writer_and_reopens_cleanly() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("report.json");
        let mut output = Output::open(&path)?;
        assert!(Output::open(&path).is_err());
        assert!(output.read()?.is_none());
        output.write(&json!({"status":"running"}))?;
        let report = json!({"status":"complete"});
        output.write(&report)?;
        drop(output);
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        assert_eq!(Output::open(&path)?.read()?, Some(report));
        Ok(())
    }

    #[test]
    fn unrelated_or_changed_output_survives() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("report.json");
        assert!(Output::open(dir.path()).is_err());
        let mut output = Output::open(&path)?;
        fs::write(&path, "123")?;
        assert!(output.write(&json!({})).is_err());
        assert_eq!(fs::read(&path)?, b"123");
        drop(output);
        let mut output = Output::open(&path)?;
        fs::write(&path, "456")?;
        assert!(output.read().is_err());
        assert!(output.write(&json!({})).is_err());
        assert_eq!(fs::read(&path)?, b"456");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn accepts_only_known_stale_locks() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("report.json");
        let output = Output::open(&path)?;
        let sidecar = fs::read_dir(dir.path())?.next().unwrap()?.path();
        let marker = fs::read(&sidecar)?;
        drop(output);
        fs::write(&sidecar, marker)?;
        drop(Output::open(&path)?);
        assert!(!sidecar.exists());
        fs::write(&sidecar, "unrelated")?;
        assert!(Output::open(&path).is_err());
        assert_eq!(fs::read(&sidecar)?, b"unrelated");
        Ok(())
    }
}
