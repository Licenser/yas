//! Compiles each GPU kernel source in `kernels/<architecture>/` into a fat binary of that
//! architecture's targets.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Each architecture's directory of kernel sources, and the targets nvcc compiles them for.
const ARCHITECTURES: [(&str, &[&str]); 2] = [
    // Machine code for compute capability 8.6, and PTX for later GPUs.
    (
        "ampere",
        &[
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_86,code=compute_86",
        ],
    ),
    // Machine code for compute capability 7.5.
    ("turing", &["-gencode=arch=compute_75,code=sm_75"]),
];

fn main() {
    println!("cargo::rerun-if-env-changed=NVCC");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-changed=kernels");
    let cuda = env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from);
    let nvcc = env::var_os("NVCC").map_or_else(|| cuda.join("bin/nvcc"), PathBuf::from);
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    for (architecture, targets) in ARCHITECTURES {
        let binaries = out.join(architecture);
        fs::create_dir_all(&binaries).expect("a directory for the architecture's binaries");
        let sources = fs::read_dir(Path::new("kernels").join(architecture))
            .expect("a directory of the architecture's kernels");
        for source in sources.map(|entry| entry.expect("a kernel source").path()) {
            println!("cargo::rerun-if-changed={}", source.display());
            if source.extension().is_none_or(|e| e != "cu") {
                continue;
            }
            let name = source.file_stem().expect("a named kernel source");
            let binary = binaries.join(name).with_extension("fatbin");
            let status = Command::new(&nvcc)
                .args(["--fatbin", "-O3", "-std=c++20", "-Werror=all-warnings"])
                .args(targets)
                .arg("-o")
                .arg(&binary)
                .arg(&source)
                .status()
                .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
            assert!(status.success(), "nvcc failed on {}", source.display());
        }
    }
}
