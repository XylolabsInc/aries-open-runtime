// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `aries-rt selftest --mock` must not leave its bundle directory in `TMPDIR`.

use std::process::Command;

#[test]
fn selftest_mock_removes_its_temp_dir() {
    let tmp =
        std::env::temp_dir().join(format!("aries-cli-selftest-tmpdir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_aries-rt"))
        .args(["selftest", "--mock"])
        .env("TMPDIR", &tmp)
        .output()
        .unwrap();
    let left: Vec<String> = std::fs::read_dir(&tmp)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("aries_rt_selftest_"))
        .collect();
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "selftest --mock failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(left.is_empty(), "selftest --mock left {left:?} in TMPDIR");
}
