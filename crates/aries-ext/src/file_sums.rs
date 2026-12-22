// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `SHA256SUMS` beside a model: finds a damaged file whose values still look normal.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use crate::archive::{hex_encode, sha256_bytes};
use crate::{ExtRuntimeError, Result};

/// Name of the manifest, in the format of `sha256sum`.
pub const FILE_SUMS: &str = "SHA256SUMS";

/// The hashes of a model's files, by path.
pub struct FileSums {
    manifest: PathBuf,
    sums: BTreeMap<PathBuf, String>,
}

/// The folder resolved, the name kept: a Hugging Face cache links names to files elsewhere.
fn resolve(path: &Path) -> std::io::Result<PathBuf> {
    let path = std::path::absolute(path)?;
    match (path.parent(), path.file_name()) {
        (Some(dir), Some(name)) => Ok(dir.canonicalize()?.join(name)),
        _ => path.canonicalize(),
    }
}

impl FileSums {
    /// Read the manifest in the folder of `model`. `None` if there is none; a manifest that cannot
    /// be read or has a bad line is an error.
    pub fn beside(model: &Path) -> Result<Option<Self>> {
        let manifest = model.with_file_name(FILE_SUMS);
        // A broken link is a manifest that cannot be read, not a missing one.
        match manifest.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            _ => {}
        }
        let bad =
            |what: String| ExtRuntimeError::Validation(format!("{}: {what}", manifest.display()));
        let text = std::fs::read_to_string(&manifest).map_err(|e| bad(e.to_string()))?;
        let mut sums = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let entry = line.split_at_checked(64).and_then(|(hash, rest)| {
                let name = rest
                    .strip_prefix("  ")
                    .or_else(|| rest.strip_prefix(" *"))?;
                let path = Path::new(name.strip_prefix("./").unwrap_or(name));
                let inside = path.components().all(|c| matches!(c, Component::Normal(_)));
                (hash.bytes().all(|b| b.is_ascii_hexdigit()) && !name.is_empty() && inside)
                    .then(|| (path, hash.to_ascii_lowercase()))
            });
            let (path, hash) =
                entry.ok_or_else(|| bad(format!("line {} is not a hash and a path", i + 1)))?;
            // A listed file that is not here is no error; only files that are read count.
            let path = manifest.with_file_name(path);
            let path = resolve(&path).unwrap_or(path);
            if sums.insert(path, hash).is_some() {
                return Err(bad(format!("line {} repeats a path", i + 1)));
            }
        }
        if sums.is_empty() {
            return Err(bad("no hashes".into()));
        }
        Ok(Some(Self { manifest, sums }))
    }

    /// Whether the manifest has a hash for `path`.
    pub fn lists(&self, path: &Path) -> bool {
        resolve(path).is_ok_and(|p| self.sums.contains_key(&p))
    }

    /// Compare `bytes`, the content of `path` as the caller uses it, with the manifest.
    pub fn check(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        let bad = |what: &str| {
            Err(ExtRuntimeError::Validation(format!(
                "{} {what} {}",
                path.display(),
                self.manifest.display()
            )))
        };
        match resolve(path).ok().and_then(|p| self.sums.get(&p)) {
            Some(want) if *want == hex_encode(&sha256_bytes(bytes)) => Ok(()),
            Some(_) => bad("is damaged or was changed: its SHA-256 differs from"),
            None => bad("is not listed in"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("aries_sums_{name}_{}", std::process::id()));
            std::fs::create_dir_all(dir.join("sub")).unwrap();
            Self(dir)
        }

        fn sums(&self, text: impl AsRef<[u8]>) -> Result<Option<FileSums>> {
            std::fs::write(self.0.join(FILE_SUMS), text).unwrap();
            FileSums::beside(&self.0.join("m.mxqpack"))
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn hash(bytes: &[u8]) -> String {
        hex_encode(&sha256_bytes(bytes))
    }

    #[test]
    fn every_flipped_bit_and_every_missing_entry_is_found() {
        let dir = Dir::new("flip");
        let data = *b"weights";
        let sum = hash(&data);
        let text = format!("{sum}  m.mxqpack\n{} *./sub/host\n", sum.to_uppercase());
        let sums = dir.sums(text).unwrap().unwrap();
        for file in ["m.mxqpack", "sub/host", "sub/../m.mxqpack"] {
            let path = dir.0.join(file);
            assert!(sums.lists(&path), "{file}");
            sums.check(&path, &data).unwrap();
            for bit in 0..8 * data.len() {
                let mut other = data;
                other[bit / 8] ^= 1 << (bit % 8);
                let error = sums.check(&path, &other).unwrap_err().to_string();
                assert!(error.contains("SHA-256 differs"), "{error}");
            }
        }
        for file in ["other", "sub/m.mxqpack", "../m.mxqpack"] {
            let path = dir.0.join(file);
            assert!(!sums.lists(&path), "{file}");
            let error = sums.check(&path, &data).unwrap_err().to_string();
            assert!(error.contains("is not listed in"), "{error}");
        }
    }

    #[test]
    fn a_broken_manifest_is_not_a_missing_one() {
        let dir = Dir::new("broken");
        assert!(
            FileSums::beside(&dir.0.join("m.mxqpack"))
                .unwrap()
                .is_none()
        );
        let sum = hash(b"");
        for text in [
            String::new(),
            "\n".into(),
            format!("{sum}\n"),
            format!("{sum}  \n"),
            format!("{sum} m\n"),
            format!("{}  m\n", &sum[1..]),
            format!("g{}  m\n", &sum[1..]),
            format!("{sum}  ../m\n"),
            format!("{sum}  /m\n"),
            format!("{sum}  m\n\n"),
            format!("{sum}  m\n{sum}  ./m\n"),
            format!("é{}  m\n", &sum[2..]),
        ] {
            assert!(dir.sums(&text).is_err(), "{text:?}");
        }
        assert!(dir.sums(b"\xff\xfe").is_err());
        let manifest = dir.0.join(FILE_SUMS);
        std::fs::remove_file(&manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();
        assert!(FileSums::beside(&dir.0.join("m.mxqpack")).is_err());
        #[cfg(unix)]
        {
            std::fs::remove_dir(&manifest).unwrap();
            std::os::unix::fs::symlink("nowhere", &manifest).unwrap();
            assert!(FileSums::beside(&dir.0.join("m.mxqpack")).is_err());
        }
    }

    /// `hf download` without `--local-dir` leaves links to files in another folder.
    #[cfg(unix)]
    #[test]
    fn a_linked_file_counts_by_its_name() {
        let dir = Dir::new("link");
        std::fs::write(dir.0.join("sub/blob"), b"weights").unwrap();
        std::os::unix::fs::symlink("sub/blob", dir.0.join("m.mxqpack")).unwrap();
        let sums = dir
            .sums(format!("{}  m.mxqpack\n", hash(b"weights")))
            .unwrap()
            .unwrap();
        sums.check(&dir.0.join("m.mxqpack"), b"weights").unwrap();
        assert!(!sums.lists(&dir.0.join("sub/blob")));
    }
}
