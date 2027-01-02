use super::*;
use w::naga::{
    self,
    valid::{Capabilities, ValidationFlags, Validator},
};

#[test]
fn validate_dynamic_shaders() {
    let warp = dispatch_cases(&OPS.iter().copied().collect());
    for (native, dispatch, caps) in [
        (false, None, Capabilities::empty()),
        (false, Some(warp.as_str()), Capabilities::empty()),
        (
            true,
            None,
            Capabilities::FLOAT64 | Capabilities::SHADER_INT64 | Capabilities::IMMEDIATES,
        ),
    ] {
        let source = shader(native, dispatch);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let _info = Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        #[cfg(target_os = "macos")]
        if !native && dispatch.is_none() {
            validate_metal(&module, &_info);
        }
    }
}

#[cfg(target_os = "macos")]
fn validate_metal(module: &naga::Module, info: &naga::valid::ModuleInfo) {
    use naga::back::msl;
    let mut options = msl::Options {
        lang_version: (2, 3),
        fake_missing_bindings: false,
        ..Default::default()
    };
    for entry in &module.entry_points {
        // Only direct dispatches bind the grid for writing. WGPU reserves
        // the next buffer slot for the lengths of runtime-sized arrays.
        let direct = matches!(
            entry.name.as_str(),
            "prepare" | "prepare_signal" | "iterate" | "publish"
        );
        let mut layout = msl::EntryPointResources {
            sizes_buffer: Some(if direct { 6 } else { 5 }),
            ..Default::default()
        };
        for (group, binding, slot, mutable) in [
            (0, 0, 0, true),  // data
            (0, 1, 1, true),  // state
            (0, 2, 2, false), // code
            (0, 3, 3, true),  // scratch
            (0, 4, 4, false), // command
            (1, 0, 5, true),  // grid
        ] {
            if group == 1 && !direct {
                continue;
            }
            layout.resources.insert(
                naga::ResourceBinding { group, binding },
                msl::BindTarget {
                    buffer: Some(slot),
                    mutable,
                    ..Default::default()
                },
            );
        }
        options
            .per_entry_point_map
            .insert(entry.name.clone(), layout);
    }
    let (source, translation) =
        msl::write_string(module, info, &options, &Default::default()).unwrap();
    for entry in translation.entry_point_names {
        entry.unwrap();
    }
    compile_metal(&source);
}

#[cfg(target_os = "macos")]
fn compile_metal(source: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // The Metal toolchain is an optional Xcode component. This check can
    // still compile every entry point on a runner without a GPU.
    let metal = || {
        let mut cmd = Command::new("xcrun");
        cmd.args(["--sdk", "macosx", "metal"]);
        cmd
    };
    if !metal()
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        eprintln!("No Metal compiler on this host");
        return;
    }
    let mut child = metal()
        .args([
            "-std=macos-metal2.3",
            "-x",
            "metal",
            "-c",
            "-",
            "-o",
            "/dev/null",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let sent = child.stdin.take().unwrap().write_all(source.as_bytes());
    assert!(child.wait().unwrap().success(), "Metal compilation failed");
    sent.unwrap();
}
