use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(env::var("OUT_DIR")?);
    let source = "common/protobuf/grpc_service.proto";
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-changed=common/protobuf/model_config.proto");
    println!("cargo:rerun-if-changed=common/protobuf/health.proto");
    let schema = fs::read_to_string(source)?;
    let field = "repeated TensorMetadata outputs = 5;";
    assert_eq!(
        schema.matches(field).count(),
        1,
        "review KServe metadata overlay"
    );
    fs::write(
        dir.join("grpc_service.proto"),
        schema.replace(
            field,
            &format!("{field}\n  map<string, string> properties = 6;"),
        ),
    )?;
    tonic_prost_build::configure()
        .btree_map(".")
        .file_descriptor_set_path(dir.join("protocol.bin"))
        .compile_protos(
            &[
                dir.join("grpc_service.proto"),
                PathBuf::from("common/protobuf/health.proto"),
            ],
            &[dir, PathBuf::from("common/protobuf")],
        )?;
    Ok(())
}
