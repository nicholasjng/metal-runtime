use std::{env, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-env-changed=METAL_RUNTIME_DIR");
    let dir = PathBuf::from(
        env::var_os("METAL_RUNTIME_DIR")
            .expect("Set METAL_RUNTIME_DIR to the installed metal_runtime directory"),
    );
    let header = dir.join("include/c_api.h");
    println!("cargo:rerun-if-changed={}", header.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=metal_runtime");
    bindgen::Builder::default()
        .header(header.to_str().unwrap())
        .allowlist_function("mr_.*")
        .allowlist_type("MR.*")
        .allowlist_var("MR_.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .generate()
        .expect("generate Metal runtime bindings")
        .write_to_file(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ffi.rs"))
        .unwrap();
}
