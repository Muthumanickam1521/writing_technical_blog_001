use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let py_file = manifest_dir.join("../codontool/task.py");
    println!("cargo:rerun-if-changed={}", py_file.display());

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_raw = out_dir.join("task_raw.o");
    let obj_final = out_dir.join("task_codon.o");
    let archive = out_dir.join("libtask_codon.a");

    let home = env::var("HOME").unwrap_or_else(|_| "/home/ubuntu".to_string());
    let codon_bin = PathBuf::from(&home).join(".codon/bin/codon");
    let codon_lib = PathBuf::from(&home).join(".codon/lib/codon");

    let profile = env::var("PROFILE").unwrap_or_else(|_| "debug".to_string());

    let mut cmd = Command::new(&codon_bin);
    cmd.arg("build")
        .arg("--obj")
        .arg("--relocation-model=pic");
    if profile == "release" {
        cmd.arg("--release");
    }
    cmd.arg("-o").arg(&obj_raw).arg(&py_file);

    let status = cmd.status().expect("Failed to execute codon compiler");
    assert!(status.success(), "Codon compilation of task.py failed");

    // Rename Codon's generated C `main` symbol to `codon_task_entry` so it doesn't collide with Rust's `main`
    let status = Command::new("objcopy")
        .arg("--redefine-sym")
        .arg("main=codon_task_entry")
        .arg(&obj_raw)
        .arg(&obj_final)
        .status()
        .expect("Failed to run objcopy");
    assert!(status.success(), "objcopy symbol rename failed");

    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .arg(&obj_final)
        .status()
        .expect("Failed to run ar");
    assert!(status.success(), "ar archive creation failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=task_codon");

    println!("cargo:rustc-link-search=native={}", codon_lib.display());
    println!("cargo:rustc-link-lib=dylib=codonrt");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", codon_lib.display());
}
