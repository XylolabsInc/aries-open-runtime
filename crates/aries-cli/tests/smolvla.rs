// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `aries-rt smolvla`: what stops a run, in which order, and what it leaves behind. No device.

use std::path::PathBuf;
use std::process::Command;

use aries_ext::{hex_encode, sha256_bytes};
use serde_json::json;

const FILES: [&str; 4] = [
    "tokenizer.json",
    "stats.json",
    "host.safetensors",
    "m.mxqpack",
];

struct Model(PathBuf);

impl Drop for Model {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Model {
    /// Files that are read in full but hold no weights: a run gets as far as parsing the pack.
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("aries_smolvla_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = Self(dir);
        let tokenizer = json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ċ": 2}, "merges": []},
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
            ]},
            "decoder": {"type": "ByteLevel"}
        });
        let pair = json!({"mean": [0.0, 0.0], "std": [1.0, 1.0]});
        let stats = json!({"observation.state": pair, "action": pair});
        model.write("tokenizer.json", tokenizer.to_string());
        model.write("stats.json", stats.to_string());
        model.write("host.safetensors", b"\x02\0\0\0\0\0\0\0{}");
        model.write("m.mxqpack", [7u8; 256]);
        model.write("a.ppm", b"P6 1 1 255\n\0\0\0");
        model.sums(&FILES);
        model
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        std::fs::write(self.path(name), data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.path(name)).unwrap()
    }

    fn sums(&self, files: &[&str]) {
        let line = |f: &&str| format!("{}  {f}\n", hex_encode(&sha256_bytes(&self.read(f))));
        self.write("SHA256SUMS", files.iter().map(line).collect::<String>());
    }

    /// Exit code and stderr. Nothing may reach stdout: none of these runs succeeds.
    fn run(&self, state: &str, more: &[&str]) -> (i32, String) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_aries-rt"));
        command.current_dir(&self.0).args(["smolvla", "m.mxqpack"]);
        command.args([
            "--host",
            "host.safetensors",
            "--tokenizer",
            "tokenizer.json",
        ]);
        command.args(["--stats", "stats.json", "--task", "ab", "--image", "a.ppm"]);
        command.args(["--state", state, "--device", "/nonexistent/aries0"]);
        let out = command.args(more).output().unwrap();
        assert!(out.stdout.is_empty());
        let error = String::from_utf8(out.stderr).unwrap();
        (out.status.code().unwrap(), error)
    }
}

/// The error of a pack that got past its hash check.
fn parsed(error: &str) -> bool {
    error.contains("m.mxqpack: ") && !error.contains("SHA256SUMS")
}

#[test]
fn a_flipped_bit_in_any_file_stops_the_run() {
    let model = Model::new("flip");
    let (code, error) = model.run("1,2", &[]);
    assert!(
        code == 1 && parsed(&error) && !error.contains("warning"),
        "{error}"
    );
    for file in FILES {
        let good = model.read(file);
        for at in [0, good.len() / 2, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            model.write(file, &bad);
            let (code, error) = model.run("1,2", &["--out", "o"]);
            // A damaged safetensors header can already fail as the file is opened.
            let named = error.contains("SHA-256 differs") || file == "host.safetensors";
            assert!(
                code == 1 && error.contains(file) && named,
                "{file} {at}: {error}"
            );
        }
        model.write(file, &good);
    }
    // One byte more at the end leaves a safetensors file readable; only the hash shows it.
    let good = model.read("host.safetensors");
    model.write("host.safetensors", [&good[..], b" "].concat());
    let (code, error) = model.run("1,2", &[]);
    assert!(
        code == 1 && error.contains("host.safetensors is damaged"),
        "{error}"
    );
}

#[test]
fn a_file_missing_from_the_manifest_is_an_error() {
    let model = Model::new("missing");
    for file in FILES {
        model.sums(&FILES.into_iter().filter(|f| *f != file).collect::<Vec<_>>());
        let (code, error) = model.run("1,2", &[]);
        if file == "stats.json" {
            // It belongs to the user's robot.
            let (note, error) = error.split_once('\n').unwrap();
            assert!(
                note.contains("stats.json is not in SHA256SUMS and was not checked"),
                "{note}"
            );
            assert!(code == 1 && parsed(error), "{error}");
        } else {
            let want = format!("{file} is not listed in");
            assert!(code == 1 && error.contains(&want), "{error}");
        }
    }
    model.write("SHA256SUMS", "not a manifest\n");
    let (code, error) = model.run("1,2", &[]);
    assert!(code == 1 && error.contains("SHA256SUMS: line 1"), "{error}");
}

#[test]
fn without_a_manifest_there_is_one_warning() {
    let model = Model::new("none");
    std::fs::remove_file(model.path("SHA256SUMS")).unwrap();
    let (code, error) = model.run("1,2", &[]);
    assert_eq!(
        error.matches("warning: no SHA256SUMS").count(),
        1,
        "{error}"
    );
    assert!(code == 1 && error.contains("error: m.mxqpack: "), "{error}");
}

#[test]
fn a_bad_request_is_found_before_the_weights_are_read() {
    let model = Model::new("order");
    for file in ["host.safetensors", "m.mxqpack"] {
        std::fs::remove_file(model.path(file)).unwrap();
    }
    let long = "a".repeat(48);
    let line = |images: &[&str], state: &[f32], task: &str| {
        json!({"task": task, "images": images, "state": state}).to_string() + "\n"
    };
    let good = line(&["a.ppm"], &[1.0, 2.0], "ab");
    for (bad, want) in [
        (
            line(&["a.ppm"], &[1.0], "ab"),
            "expected 2 joint positions, got 1",
        ),
        (line(&["none.png"], &[1.0, 2.0], "ab"), "none.png"),
        (
            line(&[], &[1.0, 2.0], "ab"),
            "expected 1 to 3 images, got 0",
        ),
        (
            line(&["a.ppm"; 4], &[1.0, 2.0], "ab"),
            "expected 1 to 3 images, got 4",
        ),
        (
            line(&["a.ppm"], &[1.0, 2.0], &long),
            "the task is 49 tokens long",
        ),
    ] {
        // The second request, so that every one has to be checked.
        model.write("r.jsonl", format!("{good}{bad}"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_aries-rt"));
        command
            .current_dir(&model.0)
            .args(["smolvla", "m.mxqpack", "--requests", "r.jsonl"]);
        command.args([
            "--host",
            "host.safetensors",
            "--tokenizer",
            "tokenizer.json",
        ]);
        let out = command.args(["--stats", "stats.json"]).output().unwrap();
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(
            error.contains("request 1: ") && error.contains(want),
            "{error}"
        );
    }
    for (state, more) in [("1,NaN", &[][..]), ("1,2", &["--steps", "0"])] {
        let (code, error) = model.run(state, more);
        assert!(code == 1 && error.contains("request 0: "), "{error}");
    }
    // With good requests the missing file is the error.
    let (code, error) = model.run("1,2", &[]);
    assert!(code == 1 && error.contains("host.safetensors"), "{error}");
}

#[test]
fn a_stopped_run_leaves_no_results() {
    let model = Model::new("results");
    let outputs = ["--out", "o.json", "--record", "r.bin"];
    let old = || {
        model.write("o.json", "old");
        model.write("r.bin", "old");
    };
    // The two results, and anything under a temporary name.
    let left = || {
        let names = std::fs::read_dir(&model.0)
            .unwrap()
            .map(|f| f.unwrap().file_name());
        let partial = names
            .filter(|n| n.to_string_lossy().ends_with(".partial"))
            .count();
        let results = ["o.json", "r.bin"].map(|f| model.path(f).exists());
        (results, partial)
    };
    for state in ["1,2", "1", "1,inf"] {
        old();
        let (code, error) = model.run(state, &outputs);
        assert!(code == 1 && left() == ([false; 2], 0), "{state}: {error}");
    }
    // A usage error comes before everything.
    old();
    assert_eq!(
        model.run("1,2", &["--out", "o.json", "--no-such-option"]).0,
        2
    );
    assert_eq!(left(), ([true; 2], 0));

    // A result never replaces an input or the other result.
    for path in [
        "a.ppm",
        "./stats.json",
        "m.mxqpack",
        "SHA256SUMS",
        "host.safetensors",
    ] {
        let before = model.read(path);
        let (code, error) = model.run("1,2", &["--out", path]);
        assert!(code == 1 && error.contains("is used twice"), "{error}");
        assert_eq!(model.read(path), before);
    }
    std::fs::remove_file(model.path("o.json")).unwrap();
    for other in ["o.json", "./o.json"] {
        let (code, error) = model.run("1,2", &["--out", "o.json", "--record", other]);
        assert!(code == 1 && error.contains("is used twice"), "{error}");
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("a.ppm", model.path("link")).unwrap();
        let (code, error) = model.run("1,2", &["--out", "link"]);
        assert!(code == 1 && error.contains("is used twice"), "{error}");
    }
    // A replay has no actions to write.
    old();
    let replay = ["--replay", "a.ppm", "--out", "o.json"];
    assert_eq!(model.run("1,2", &replay).0, 2);
    assert_eq!(model.read("o.json"), b"old");
    let (code, error) = model.run("1,2", &["--out", "."]);
    assert!(code == 1 && error.contains("is a folder"), "{error}");
    // A folder that does not exist is found at once.
    let (code, error) = model.run("1,2", &["--out", "none/o.json"]);
    assert!(code == 1 && error.contains("none/o.json: "), "{error}");
    assert_eq!(model.read("o.json"), b"old");
    // Only the result itself is an old result.
    let image = model.read("a.ppm");
    model.write("d.json.partial", &image);
    let more = ["--out", "d.json", "--image", "d.json.partial"];
    let (code, error) = model.run("1,2", &more);
    assert!(code == 1 && parsed(&error), "{error}");
    assert_eq!(model.read("d.json.partial"), image);
}

#[test]
fn an_unreadable_request_line_does_not_cost_an_image() {
    let model = Model::new("unread");
    let run = |text: String| {
        model.write("r.jsonl", text);
        model.write("o.json", "old");
        let mut command = Command::new(env!("CARGO_BIN_EXE_aries-rt"));
        command
            .current_dir(&model.0)
            .args(["smolvla", "m.mxqpack", "--requests", "r.jsonl"]);
        command.args([
            "--host",
            "host.safetensors",
            "--tokenizer",
            "tokenizer.json",
        ]);
        let out = command
            .args(["--stats", "stats.json", "--out", "o.json"])
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        let error = String::from_utf8(out.stderr).unwrap();
        (error, model.path("o.json").exists())
    };
    let line = |image: &str| {
        json!({"task": "a", "images": [image], "state": [1.0, 2.0]}).to_string() + "\n"
    };
    // Named in a good line, in a broken one, and possibly in one with escapes.
    let (error, kept) = run(line("o.json") + "{\n");
    assert!(kept && error.contains("is used twice"), "{error}");
    for broken in [
        "{\"images\": [\"./o.json\"",
        "{\"images\": [\"\\u006f.json\"",
    ] {
        let (error, kept) = run(line("a.ppm") + broken);
        assert!(
            kept && error.contains("line 2: ") && error.contains("left in place"),
            "{error}"
        );
    }
    // No line can name it: the old result goes.
    let (error, kept) = run(line("a.ppm") + "{\n");
    assert!(!kept && error.contains("r.jsonl line 2: "), "{error}");
}

/// `/dev/stdout` leads to the redirected file, which looks like an old result.
#[cfg(target_os = "linux")]
#[test]
fn a_stream_is_never_removed() {
    use std::os::unix::fs::symlink;
    let model = Model::new("stream");
    symlink("/proc/self/fd/1", model.path("stdout")).unwrap();
    symlink("stdout", model.path("stdout2")).unwrap();
    for out in ["stdout", "stdout2", "/proc/self/fd/1", "/dev/null"] {
        model.write("log", "earlier line\n");
        let log = std::fs::File::options()
            .append(true)
            .open(model.path("log"))
            .unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_aries-rt"));
        command
            .current_dir(&model.0)
            .args(["smolvla", "m.mxqpack", "--task", "ab"]);
        command.args([
            "--host",
            "host.safetensors",
            "--tokenizer",
            "tokenizer.json",
        ]);
        command.args([
            "--stats",
            "stats.json",
            "--image",
            "a.ppm",
            "--state",
            "1,2",
        ]);
        let status = command.args(["--out", out]).stdout(log).status().unwrap();
        assert!(!status.success());
        assert_eq!(model.read("log"), b"earlier line\n", "{out}");
        assert!(model.path("stdout").is_symlink() && model.path("stdout2").is_symlink());
    }
    // A link to a plain file stays too; the file it leads to is an old result.
    model.write("real", "old");
    symlink("real", model.path("link")).unwrap();
    assert_eq!(model.run("1,2", &["--out", "link"]).0, 1);
    assert!(model.path("link").is_symlink() && !model.path("real").exists());
}
