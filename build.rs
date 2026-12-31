use naga::{back::spv, valid};
use std::{env, fmt::Write, fs, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-changed=src/encoder.wgsl");
    let dest = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut table = String::from("static PIPELINES:&[(&str,&std::ffi::CStr,&[u8])]=&[\n");
    // Non-security version tag for cache invalidation, computed on the actual SPIR-V.
    let mut shader_tag = 0xcbf29ce484222325u64;
    let text = include_str!("src/encoder.wgsl");
    let module =
        naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    let opts = spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };

    assert!(!module.entry_points.is_empty(), "no compute shaders");
    for ep in &module.entry_points {
        assert_eq!(ep.stage, naga::ShaderStage::Compute);
        let entry = &ep.name;
        let name = entry
            .strip_prefix("cs_")
            .expect("compute entry needs cs_ prefix");
        assert!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        let code = spv::write_vec(
            &module,
            &info,
            &opts,
            Some(&spv::PipelineOptions {
                shader_stage: naga::ShaderStage::Compute,
                entry_point: entry.clone(),
            }),
        )
        .unwrap();
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        for b in entry.bytes().chain([0]).chain(bytes.iter().copied()) {
            shader_tag = (shader_tag ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        fs::write(dest.join(format!("{name}.spv")), bytes).unwrap();
        writeln!(
            &mut table,
            r#"("{name}",c"{entry}",include_bytes!("{name}.spv")),"#
        )
        .unwrap();
    }
    table.push_str("];\n");
    writeln!(&mut table, "const SHADER_TAG:u64=0x{shader_tag:016x};").unwrap();
    fs::write(dest.join("pipelines.rs"), table).unwrap();
}
