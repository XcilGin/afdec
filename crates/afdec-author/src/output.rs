//! Stage complete output files beside their destinations before replacing them.
//! A workspace can prepare all movies first without retaining every SWF in RAM.

use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::BuildHasher;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const MAX_TEMP_ATTEMPTS: u64 = 8;

#[must_use = "dropping a prepared output discards the temporary file"]
pub struct PreparedOutput {
    destination: PathBuf,
    temporary: Option<PathBuf>,
}

impl PreparedOutput {
    pub fn prepare(path: &Path, bytes: &[u8]) -> io::Result<Self> {
        // Follow existing output symlinks as a direct file write would.
        let destination = resolve_destination_path(path)?;
        let base_id = RandomState::new().hash_one(&destination);
        Self::prepare_with_seed(destination, bytes, base_id)
    }

    fn prepare_with_seed(destination: PathBuf, bytes: &[u8], base_id: u64) -> io::Result<Self> {
        let parent = destination.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected an output file path")
        })?;
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
        let permissions = match fs::metadata(&destination) {
            Ok(meta) if meta.is_file() => {
                // Preserve the original write permission check without truncation.
                OpenOptions::new().write(true).open(&destination)?;
                Some(meta.permissions())
            }
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a regular file",
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        if permissions.is_some() {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }

        let mut opened = None;
        let mut last_exists_err = None;
        for salt in 0..MAX_TEMP_ATTEMPTS {
            let id = base_id.wrapping_add(salt);
            let candidate = parent.join(format!(".afdec-{id:016x}.tmp"));
            match options.open(&candidate) {
                Ok(file) => {
                    opened = Some((candidate, file));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    last_exists_err = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        let (temp, mut file) = match opened {
            Some(pair) => pair,
            None => return Err(last_exists_err.expect("MAX_TEMP_ATTEMPTS > 0")),
        };

        let staged = Self {
            destination,
            temporary: Some(temp),
        };
        file.write_all(bytes)?;
        if let Some(mode) = permissions {
            file.set_permissions(mode)?;
        }
        file.sync_all()?;
        Ok(staged)
    }

    pub fn publish(mut self) -> io::Result<()> {
        fs::rename(self.temporary.as_ref().unwrap(), &self.destination)?;
        self.temporary = None;
        Ok(())
    }
}

fn resolve_destination_path(path: &Path) -> io::Result<PathBuf> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_symlink() => path.canonicalize(),
        Ok(_) => Ok(path.to_owned()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(path.to_owned()),
        Err(e) => Err(e),
    }
}

impl Drop for PreparedOutput {
    fn drop(&mut self) {
        if let Some(path) = self.temporary.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Atomically replace one output after encoding and writing it successfully.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    PreparedOutput::prepare(path, bytes)?.publish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "afdec_output_{tag}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn prepare_retries_incremental_salt_on_already_exists_and_cleans_up() {
        let tmp = TempDir::new("salt_retry");
        let dest = tmp.0.join("out.swf");
        let seed: u64 = 0x0123_4567_89ab_cdef;

        // Simulate two leftover `.afdec-*.tmp` files from prior SIGKILL crashes at salt 0 and 1.
        let stale0 = tmp.0.join(format!(".afdec-{:016x}.tmp", seed));
        let stale1 = tmp.0.join(format!(".afdec-{:016x}.tmp", seed.wrapping_add(1)));
        fs::write(&stale0, b"stale0").unwrap();
        fs::write(&stale1, b"stale1").unwrap();

        let prepared =
            PreparedOutput::prepare_with_seed(dest.clone(), b"fresh-swf", seed).expect("retry salt 2");
        let expected_slot2 = tmp.0.join(format!(".afdec-{:016x}.tmp", seed.wrapping_add(2)));
        assert!(expected_slot2.is_file(), "expected salt=2 temp file staged");
        assert_eq!(fs::read(&stale0).unwrap(), b"stale0");
        assert_eq!(fs::read(&stale1).unwrap(), b"stale1");

        prepared.publish().expect("publish staged output");
        assert_eq!(fs::read(&dest).unwrap(), b"fresh-swf");
        assert!(!expected_slot2.exists(), "published temp file must be renamed away");

        // Exhausting all MAX_TEMP_ATTEMPTS slots returns AlreadyExists cleanly without clobbering.
        let exhausted_seed: u64 = 0xfedc_ba98_7654_3210;
        for salt in 0..MAX_TEMP_ATTEMPTS {
            let p = tmp
                .0
                .join(format!(".afdec-{:016x}.tmp", exhausted_seed.wrapping_add(salt)));
            fs::write(p, b"occupied").unwrap();
        }
        let err = match PreparedOutput::prepare_with_seed(dest.clone(), b"blocked", exhausted_seed) {
            Ok(_) => panic!("expected AlreadyExists when all 8 salt slots are occupied"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&dest).unwrap(), b"fresh-swf");
    }
}
