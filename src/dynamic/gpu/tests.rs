use super::*;
use w::naga::{
    self,
    valid::{Capabilities, ValidationFlags, Validator},
};

#[test]
fn validate_dynamic_shaders() {
    for (native, immediate, caps) in [
        (false, false, Capabilities::empty()),
        (
            true,
            true,
            Capabilities::FLOAT64 | Capabilities::SHADER_INT64 | Capabilities::IMMEDIATES,
        ),
        (
            true,
            false,
            Capabilities::FLOAT64 | Capabilities::SHADER_INT64,
        ),
    ] {
        let source = shader(native, immediate);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let _info = Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        #[cfg(target_os = "macos")]
        if !native {
            use naga::back::msl;
            let options = msl::Options {
                lang_version: (2, 3),
                ..Default::default()
            };
            let (_, translation) =
                msl::write_string(&module, &_info, &options, &Default::default()).unwrap();
            for entry in translation.entry_point_names {
                entry.unwrap();
            }
        }
    }
}
