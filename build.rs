//! Compiles each GPU kernel source in `kernels/<architecture>/` into a fat binary of that
//! architecture's targets, and lists the kernels in each binary as constants for `src/kernels.rs`.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;

/// The compiler, and what it says of its version.
struct Nvcc {
    path: PathBuf,
    version: Vec<u8>,
}

impl Nvcc {
    /// The compiler at `path`.
    fn at(path: PathBuf) -> Self {
        let told = Command::new(&path).arg("--version").output();
        let told = told.unwrap_or_else(|e| panic!("cannot run {}: {e}", path.display()));
        Self {
            path,
            version: told.stdout,
        }
    }

    /// A run on the kernel source at `source` for `targets`, what it makes still to be said.
    fn command(&self, source: &Path, targets: &[&str]) -> Command {
        let mut command = Command::new(&self.path);
        command
            .args(["-O3", "-std=c++20", "-Werror=all-warnings"])
            .args(targets)
            .arg(source);
        command
    }
}

/// Each architecture's directory of kernel sources, and the targets nvcc compiles them for, as its
/// arguments.
const ARCHITECTURES: [(&str, &[&str]); 2] = [
    // Machine code for compute capabilities 8.6 to 8.9 and 12.x, and its PTX for other later GPUs.
    (
        "ampere",
        &[
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_86,code=sm_120",
            "-gencode=arch=compute_86,code=compute_86",
            "--threads=0",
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
    let nvcc = Nvcc::at(nvcc);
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

/// Compiles the kernel source at `source` for `targets` into `binaries`, unless the binary there is
/// made of the same: the Rust module that lists its kernels.
fn compile(source: &Path, targets: &[&str], binaries: &Path, nvcc: &Nvcc) -> String {
    let name = source.file_stem().expect("a named kernel source");
    let binary = binaries.join(name).with_extension("fatbin");
    let made_of = binary.with_extension("inputs");
    let inputs = inputs(source, targets, nvcc);
    let made = fs::read_to_string(&made_of).is_ok_and(|made| made == inputs) && binary.exists();
    if !made {
        // Removed first, so a compile that stops halfway leaves no word of what the binary is of.
        let _ = fs::remove_file(&made_of);
        let status = nvcc
            .command(source, targets)
            .arg("--fatbin")
            .arg("-o")
            .arg(&binary)
            .status();
        assert!(
            status.is_ok_and(|s| s.success()),
            "nvcc failed on {}",
            source.display()
        );
        fs::write(&made_of, inputs).expect("a file for the binary's inputs");
    }
    let kernels = kernels_in(&binary, &nvcc.path.with_file_name("cuobjdump"));
    module(source, &binary, &kernels)
}

/// A hash of all that a binary is made of: nvcc's version, its arguments, and the text of `source`
/// and of each of our files it includes, which nvcc lists as a make rule.
fn inputs(source: &Path, targets: &[&str], nvcc: &Nvcc) -> String {
    let mut command = nvcc.command(source, targets);
    let mut hasher = DefaultHasher::new();
    (&nvcc.version, format!("{command:?}")).hash(&mut hasher);
    let listed = command.arg("-MM").stderr(Stdio::inherit()).output();
    let rule = String::from_utf8(listed.expect("nvcc runs").stdout).expect("file names in UTF-8");
    let (_, files) = rule
        .split_once(" : ")
        .expect("a rule of the source's files");
    for file in files.split_whitespace().filter(|&word| word != "\\") {
        let text = fs::read(file).unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
        (file, text).hash(&mut hasher);
    }
    hasher.finish().to_string()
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
