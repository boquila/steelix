use std::{fs, path::Path, process::Command};

const MODEL: &str = "tests/fixtures/identity.onnx";
const LINEAR: &str = "tests/fixtures/linear.onnx";

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_steelix"))
}

#[test]
fn summary_reads_a_real_onnx_file() {
    let output = cli().args(["summary", MODEL]).output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    for field in [
        "ai.onnx 17",
        "Inputs (1)",
        "x  float32 [1]",
        "Outputs (1)",
        "y  float32 [1]",
        "Identity",
    ] {
        assert!(text.contains(field), "{text}");
    }
}

#[test]
fn weights_prints_only_a_number_on_success() {
    // Gemm has a 2 × 3 weight matrix and three biases.
    for (model, expected) in [(MODEL, "0\n"), (LINEAR, "9\n")] {
        let output = cli().args(["weights", model]).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, expected.as_bytes());
        assert!(output.stderr.is_empty());
    }

    for args in [
        vec!["weights", "Cargo.toml"],
        vec!["weights", MODEL, "--full"],
    ] {
        let output = cli().args(args).output().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn check_loads_a_session_with_resolved_shapes() {
    let output = cli()
        .args(["check", LINEAR, "--shape", "x=4,2", "--batch", "4"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    for field in [
        "Loaded on CPU (no inference)",
        "Requested batch   4",
        "Execution batch   4",
        "\"x\"  Float32 [4, 2]",
        "\"y\"  Float32 [4, 3]",
    ] {
        assert!(text.contains(field), "{text}");
    }

    for flags in [
        &["--batch", "0"][..],
        &["--batch", "1", "--batch", "2"],
        &["--shape", "x=0,2"],
        &["--shape", "x=2,"],
        &["--shape", "x=1,2", "--shape", "x=1,2"],
        &["--batch", "4", "--shape", "x=2,2"],
        &["--shape", "x=1,3"],
        &["--shape", "missing=1,2"],
    ] {
        let output = cli().args(["check", LINEAR]).args(flags).output().unwrap();
        assert!(!output.status.success(), "{flags:?}");
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}

#[test]
fn json_summary_lists_names_usable_by_focus() {
    let report = |extra: &[&str]| {
        let output = cli()
            .args(["summary", LINEAR, "--json"])
            .args(extra)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let summary = report(&[]);
    assert_eq!(summary["schema_version"], 1);
    assert_eq!(summary["inputs"][0]["shape"], serde_json::json!([1, 2]));
    assert_eq!(summary["stored_values"], 9);
    assert_eq!(summary["initializer_bytes"], 36);
    assert_eq!(summary["largest_initializers"][0]["bytes"], 24);
    assert!(summary.get("nodes").is_none());
    assert!(summary.get("initializers").is_none());
    let full = report(&["--full"]);
    assert_eq!(
        full["nodes"][0]["inputs"],
        serde_json::json!(["x", "W", "b"])
    );
    let weight = full["initializers"][0]["name"].as_str().unwrap();
    let output = cli()
        .args(["plot", LINEAR, "--focus", weight])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let dot = String::from_utf8(output.stdout).unwrap();
    assert!(dot.contains("Gemm") && dot.contains(r"Weight W\nfloat32 [2, 3]"));
}

#[test]
fn invalid_focus_leaves_no_output_file() {
    let path =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("missing-{}.dot", std::process::id()));
    let output = cli()
        .args(["plot", MODEL, "--focus", "missing", "-o"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!path.exists());
}

#[test]
fn plot_accepts_legacy_flags_and_only_creates_new_dot_files() {
    let path =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("model-{}.dot", std::process::id()));
    let mut command = cli();
    command
        .args(["plot", "--model-path", MODEL, "--output-path"])
        .arg(&path);
    let output = command.output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let dot = fs::read_to_string(&path).unwrap();
    assert!(dot.contains("digraph steelix") && dot.contains(r"Input x\nfloat32 [1]"));
    assert!(dot.contains("v0 -> n0") && dot.contains("n0 -> v1"));
    assert!(!command.output().unwrap().status.success());
    assert_eq!(dot, fs::read_to_string(&path).unwrap());
    fs::remove_file(path).unwrap();

    let output = cli()
        .args(["plot", MODEL, "-o", "model.svg"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Graphviz DOT"));
}

#[test]
fn malformed_file_fails_before_printing_any_graph() {
    let output = cli().args(["plot", "Cargo.toml"]).output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot decode"));
}
