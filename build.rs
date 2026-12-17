//! Compiles each GPU kernel source in `kernels/<architecture>/` into a fat binary of that
//! architecture's targets, and lists the kernels in each binary as constants for `src/kernels.rs`.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write;
use std::fs;
use std::panic;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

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
    let constants = thread::scope(|scope| {
        // Every source compiles at once; their constants are listed in the order of their names.
        let modules = ARCHITECTURES.map(|(architecture, targets)| {
            let binaries = out.join(architecture);
            fs::create_dir_all(&binaries).expect("a directory for the architecture's binaries");
            let compiled = sources(architecture).into_iter().map(|source| {
                let (nvcc, binaries) = (&nvcc, binaries.clone());
                scope.spawn(move || compile(&source, targets, &binaries, nvcc))
            });
            (architecture, compiled.collect::<Vec<_>>())
        });
        let mut constants = String::new();
        for (architecture, compiled) in modules {
            let modules: String = compiled
                .into_iter()
                .map(|module| module.join().unwrap_or_else(|e| panic::resume_unwind(e)))
                .collect();
            write!(
                constants,
                "/// The kernels in `kernels/{architecture}/`.\npub mod {architecture} {{\n{modules}}}\n"
            )
            .expect("a string takes any text");
        }
        constants
    });
    fs::write(out.join("kernels.rs"), constants).expect("a file for the kernels' constants");
}

/// The kernel sources in `kernels/<architecture>/`, sorted.
fn sources(architecture: &str) -> BTreeSet<PathBuf> {
    fs::read_dir(Path::new("kernels").join(architecture))
        .expect("a directory of the architecture's kernels")
        .map(|entry| entry.expect("a kernel source").path())
        .filter(|path| path.extension().is_some_and(|e| e == "cu"))
        .collect()
}

/// Compiles the kernel source at `source` for `targets` into `binaries`: the Rust module that lists
/// its kernels.
fn compile(source: &Path, targets: &[&str], binaries: &Path, nvcc: &Path) -> String {
    let name = source.file_stem().expect("a named kernel source");
    let binary = binaries.join(name).with_extension("fatbin");
    let status = Command::new(nvcc)
        .args(["--fatbin", "-O3", "-std=c++20", "-Werror=all-warnings"])
        .args(targets)
        .arg("-o")
        .arg(&binary)
        .arg(source)
        .status()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed on {}", source.display());
    let kernels = kernels_in(&binary, &nvcc.with_file_name("cuobjdump"));
    module(source, &binary, &kernels)
}

/// The names of the kernels in the fat binary at `binary`, as `cuobjdump` lists its symbols.
fn kernels_in(binary: &Path, cuobjdump: &Path) -> BTreeSet<String> {
    let listed = Command::new(cuobjdump)
        .arg("-symbols")
        .arg(binary)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", cuobjdump.display()));
    let symbols = String::from_utf8(listed.stdout).expect("symbols in UTF-8");
    let kernels: BTreeSet<String> = symbols
        .lines()
        .filter(|line| line.split_whitespace().any(|word| word == "STO_ENTRY"))
        .filter_map(|line| line.split_whitespace().last().map(str::to_owned))
        .collect();
    assert!(!kernels.is_empty(), "no kernels in {}", binary.display());
    kernels
}

/// A Rust module named as the kernel source at `source`, with its compiled `binary` and a constant
/// for each of `kernels` in it.
fn module(source: &Path, binary: &Path, kernels: &BTreeSet<String>) -> String {
    let name = source.file_stem().expect("a named kernel source").display();
    let mut module = format!(
        "/// The kernels of `{}`.\npub mod {name} {{\nuse crate::kernels::{{Entry, Module}};\n\
         static MODULE: Module = Module(include_bytes!({binary:?}));\n",
        source.display()
    );
    for kernel in kernels {
        let constant = kernel.to_uppercase();
        writeln!(
            module,
            "pub const {constant}: Entry = Entry {{ module: &MODULE, name: c\"{kernel}\" }};"
        )
        .expect("a string takes any text");
    }
    module + "}\n"
}
