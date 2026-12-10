//! Compiles each GPU kernel source in `kernels/` into a fat binary for the A40 and the RTX 2080 Ti.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Machine code for the A40 (sm_86) and the RTX 2080 Ti (sm_75), and PTX for newer GPUs.
const TARGETS: [&str; 3] = [
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_75,code=sm_75",
    "-gencode=arch=compute_86,code=compute_86",
];

fn main() {
    println!("cargo::rerun-if-env-changed=NVCC");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-changed=kernels");
    let cuda = env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from);
    let nvcc = env::var_os("NVCC").map_or_else(|| cuda.join("bin/nvcc"), PathBuf::from);
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let sources = fs::read_dir("kernels").expect("the kernels directory");
    for source in sources.map(|entry| entry.expect("a kernel source").path()) {
        println!("cargo::rerun-if-changed={}", source.display());
        if source.extension().is_none_or(|e| e != "cu") {
            continue;
        }
        let name = source.file_stem().expect("a named kernel source");
        let binary = out.join(name).with_extension("fatbin");
        let status = Command::new(&nvcc)
            .args(["--fatbin", "-O3", "-std=c++17", "-Werror=all-warnings"])
            .args(TARGETS)
            .arg("-o")
            .arg(&binary)
            .arg(&source)
            .status()
            .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
        assert!(status.success(), "nvcc failed on {}", source.display());
    }
}
