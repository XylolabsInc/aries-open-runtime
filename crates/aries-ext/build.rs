// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::process::Command;

fn git_stdout(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Whether this crate lies in a git checkout of the runtime itself. A source archive unpacked inside
/// another repository does not, and must not report that repository's commit.
fn own_checkout() -> bool {
    let root = PathBuf::from("../..").canonicalize().ok();
    let top = git_stdout(&["rev-parse", "--show-toplevel"])
        .and_then(|p| PathBuf::from(p).canonicalize().ok());
    root.is_some() && root == top
}

fn main() {
    let own = own_checkout();
    println!("cargo:rerun-if-env-changed=ARIES_RUNTIME_GIT_SHA");
    let sha = std::env::var("ARIES_RUNTIME_GIT_SHA")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let head = git_stdout(&["rev-parse", "HEAD"]).filter(|c| own && c.len() >= 12)?;
            Some(head[..12].to_owned())
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=ARIES_RUNTIME_GIT_SHA={sha}");

    for git_rel in ["HEAD", "logs/HEAD"].into_iter().filter(|_| own) {
        if let Some(p) = git_stdout(&["rev-parse", "--git-path", git_rel]) {
            let path = PathBuf::from(&p);
            if let Ok(canon) = std::fs::canonicalize(&path) {
                println!("cargo:rerun-if-changed={}", canon.display());
            } else if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}
