//! Compiles each GPU kernel source in `kernels/<architecture>/` into a fat binary of that
//! architecture's targets, or for AMD's cards into code objects of some of its kernels each,
//! preprocesses each OpenCL source in `kernels/opencl/` once a variant, and lists the kernels of
//! each as constants for `src/kernels.rs`.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::panic;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::thread;

#[path = "src/quant/grids.rs"]
mod grids;
#[path = "build/hip.rs"]
mod hip;

/// The compiler, and what it says of its version.
struct Nvcc {
    path: PathBuf,
    version: Vec<u8>,
}

impl Nvcc {
    /// The compiler that the environment names, or else that of CUDA's usual place.
    fn found() -> Self {
        let cuda = env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from);
        let nvcc = env::var_os("NVCC").map_or_else(|| cuda.join("bin/nvcc"), PathBuf::from);
        Self::at(nvcc)
    }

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
const ARCHITECTURES: [(&str, &[&str]); 4] = [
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
    // Machine code for compute capability 8.9 of what Ada has kernels of its own for, and for 8.6, on which the tests
    // run them.
    (
        "ada",
        &[
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_86,code=sm_86",
            "--threads=0",
        ],
    ),
    // Machine code and PTX for the family of compute capability 12.x, whose block-scaled products only its own targets
    // have, and machine code for 8.6, on which the tests run the kernels.
    (
        "blackwell",
        &[
            "-gencode=arch=compute_120f,code=[sm_120f,compute_120f]",
            // TODO: leave this and Ada's code for 8.6 out of release builds, which run no tests.
            "-gencode=arch=compute_86,code=sm_86",
            "--threads=0",
        ],
    ),
    // Machine code for compute capability 7.5.
    ("turing", &["-gencode=arch=compute_75,code=sm_75"]),
];

/// The builds of Blackwell's kernels with other sizes, for a run on a card to time beside those that yas runs, from
/// `SIZES` 1 on: the sources of kernels that go by a size which the build changes.
const RESIZED: [&[&str]; 3] = [
    &["delta", "exl3", "fp8", "index", "matrix", "stq"],
    &["exl3", "fp8", "index", "matrix", "stq"],
    &["exl3", "fp8", "stq"],
];

/// The variants of the OpenCL sources, and what the preprocessor defines for each.
const VARIANTS: [(&str, &[&str]); 2] = [
    // The portable forms, with warps of 32 as Intel's subgroups and NVIDIA's PTX give them.
    ("opencl", &[]),
    // Xe2's matrix engine on subgroups of 16 for the tiles of int8 products.
    ("xe2", &["-DXE2=1"]),
];

fn main() {
    println!("cargo::rerun-if-env-changed=CC");
    println!("cargo::rerun-if-env-changed=NVCC");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-changed=kernels");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let [cuda, amd, arc] = ["CUDA", "AMD", "ARC"]
        .map(|feature| env::var_os(format!("CARGO_FEATURE_{feature}")).is_some());
    if !cuda && !amd && !arc {
        println!(
            "cargo::error=yas runs on GPUs: build it with the features `cuda`, `amd` or `arc`, or several of them"
        );
        return;
    }
    let mut constants = String::new();
    if cuda {
        constants += &cuda_kernels(&out);
        if env::var_os("CARGO_FEATURE_RESIZED_KERNELS").is_some() {
            constants += &resized_kernels(&out);
        }
    }
    if amd {
        constants += &hip::kernels(&out);
    }
    if arc {
        constants += &opencl_variants(&out);
    }
    fs::write(out.join("kernels.rs"), constants).expect("a file for the kernels' constants");
}

/// Compiles the CUDA kernels into `out`: the Rust modules that list them, one an architecture.
fn cuda_kernels(out: &Path) -> String {
    let nvcc = Nvcc::found();
    thread::scope(|scope| {
        // Every source compiles at once; their constants are listed in the order of their names.
        let modules = ARCHITECTURES.map(|(architecture, targets)| {
            let binaries = out.join(architecture);
            fs::create_dir_all(&binaries).expect("a directory for the architecture's binaries");
            let compiled = sources(architecture, "cu").into_iter().map(|source| {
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
    })
}

/// Compiles the builds of [`RESIZED`] into `out`: the Rust list of their modules, each with the one of
/// `kernels/blackwell/` in whose place it goes.
fn resized_kernels(out: &Path) -> String {
    let nvcc = &Nvcc::found();
    let (_, targets) = ARCHITECTURES
        .into_iter()
        .find(|(architecture, _)| *architecture == "blackwell")
        .expect("Blackwell's targets");
    let modules: Vec<String> = thread::scope(|scope| {
        let builds = (1..).zip(RESIZED).flat_map(|(sizes, sources)| {
            let binaries = out.join(format!("blackwell_{sizes}"));
            fs::create_dir_all(&binaries).expect("a directory for the build's binaries");
            let of = sources
                .iter()
                .map(move |name| (sizes, *name, binaries.clone()));
            of.collect::<Vec<_>>()
        });
        let compiled: Vec<_> = builds
            .map(|(sizes, name, binaries)| {
                scope.spawn(move || {
                    let source = Path::new("kernels/blackwell").join(name).with_extension("cu");
                    let define = format!("-DSIZES={sizes}");
                    let targets: Vec<&str> = targets.iter().copied().chain([&*define]).collect();
                    let module = built(&source, &targets, &binaries, nvcc).module;
                    format!("Resized {{ sizes: {sizes}, of: &blackwell::{name}::MODULE, module: {module} }},\n")
                })
            })
            .collect();
        (compiled.into_iter())
            .map(|module| module.join().unwrap_or_else(|e| panic::resume_unwind(e)))
            .collect()
    });
    format!(
        "/// The modules of `kernels/blackwell/` built with other sizes.\n\
         pub(crate) static RESIZED: &[Resized] = &[\n{}];\n",
        modules.concat()
    )
}

/// Preprocesses the OpenCL kernels into `out`: the Rust modules that list them, one a variant.
fn opencl_variants(out: &Path) -> String {
    let generated = out.join("opencl");
    fs::create_dir_all(&generated).expect("a directory for the generated OpenCL headers");
    fs::write(generated.join("grids.h"), grids_header()).expect("a file for the grids");
    VARIANTS
        .into_iter()
        .fold(String::new(), |mut constants, (variant, defines)| {
            let sources = out.join(variant);
            fs::create_dir_all(&sources).expect("a directory for the variant's sources");
            let modules: String = opencl_sources()
                .iter()
                .map(|source| preprocessed(source, defines, &generated, &sources))
                .collect();
            write!(
                constants,
                "/// The kernels of `kernels/opencl/` as the variant `{variant}`.\n\
             pub mod {variant} {{\n{modules}}}\n"
            )
            .expect("a string takes any text");
            constants
        })
}

/// The OpenCL kernel sources in `kernels/opencl/`, sorted.
fn opencl_sources() -> BTreeSet<PathBuf> {
    fs::read_dir(Path::new("kernels/opencl"))
        .expect("a directory of the OpenCL kernels")
        .map(|entry| entry.expect("a kernel source").path())
        .filter(|path| path.extension().is_some_and(|e| e == "cl"))
        .collect()
}

/// The OpenCL source at `source` run through the C preprocessor with `defines` into `sources`, so
/// that the source a device builds is whole, and the Rust module that lists its kernels.
fn preprocessed(source: &Path, defines: &[&str], generated: &Path, sources: &Path) -> String {
    let cc = env::var_os("CC").unwrap_or_else(|| "cc".into());
    let output = Command::new(&cc)
        .args(["-x", "c", "-E", "-P", "-nostdinc", "-Ikernels/opencl"])
        .arg(format!("-I{}", generated.display()))
        .args(defines)
        .arg(source)
        .stderr(Stdio::inherit())
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", cc.display()));
    assert!(
        output.status.success(),
        "the preprocessor failed on {}",
        source.display()
    );
    let text = String::from_utf8(output.stdout).expect("a kernel source in UTF-8");
    // What depends on the device stays for its own compiler, ahead of the rest.
    let dialect = fs::read_to_string("kernels/opencl/dialect.h").expect("the kernels' dialect");
    let name = source.file_stem().expect("a named kernel source");
    let whole = sources.join(name).with_extension("cl");
    let code = dialect + "\n" + &text;
    let mut build = DefaultHasher::new();
    code.hash(&mut build);
    let build = format!("{:016x}", build.finish());
    fs::write(&whole, code).expect("a file for the preprocessed source");
    let kernels = opencl_kernels(&text);
    assert!(!kernels.is_empty(), "no kernels in {}", source.display());
    let module =
        format!("Module::OpenCl(Made {{ code: include_str!({whole:?}), build: {build:?} }})");
    listed(source, &[(module, kernels)])
}

/// The grids, signs and `IQ4_NL` levels as OpenCL constants, from the tables the host decodes with.
fn grids_header() -> String {
    fn table<T: std::fmt::LowerHex>(kind: &str, name: &str, values: &[T]) -> String {
        let values: Vec<String> = values.iter().map(|v| format!("0x{v:x}")).collect();
        format!(
            "__constant {kind} {name}[{}] = {{{}}};\n",
            values.len(),
            values.join(", ")
        )
    }
    let levels = grids::KVALUES_IQ4NL.map(i8::cast_unsigned);
    let words = levels
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(i, four)| {
            format!(
                "#define IQ4_NL_{} 0x{:08x}u\n",
                4 * i,
                u32::from_le_bytes(*four)
            )
        });
    [
        "// The tables of grids and signs, which `build.rs` writes from `src/quant/grids.rs`.\n#pragma once\n"
            .to_owned(),
    ]
    .into_iter()
    .chain([
        table("uchar", "ksigns_iq2xs", &grids::KSIGNS_IQ2XS),
        table("ulong", "iq2xxs_grid", &grids::IQ2XXS_GRID),
        table("ulong", "iq2xs_grid", &grids::IQ2XS_GRID),
        table("ulong", "iq1s_grid", &grids::IQ1S_GRID),
        table("uint", "iq3xxs_grid", &grids::IQ3XXS_GRID),
        table("uint", "iq3s_grid", &grids::IQ3S_GRID),
        table("ulong", "iq2s_grid", &grids::IQ2S_GRID),
        table("ulong", "e8p_grid", &grids::E8P_GRID),
    ])
    .chain(words)
    .collect()
}

/// The names of the kernels `text` declares, each after `__kernel` and its return type `void`.
fn opencl_kernels(text: &str) -> BTreeSet<String> {
    text.split("__kernel")
        .skip(1)
        .filter_map(|rest| {
            let (_, after) = rest.split_once("void")?;
            let name = after
                .trim_start()
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .next()?;
            (!name.is_empty()).then(|| name.to_owned())
        })
        .collect()
}

/// The kernel sources in `kernels/<architecture>/`, which end in `extension`, sorted.
fn sources(architecture: &str, extension: &str) -> BTreeSet<PathBuf> {
    fs::read_dir(Path::new("kernels").join(architecture))
        .expect("a directory of the architecture's kernels")
        .map(|entry| entry.expect("a kernel source").path())
        .filter(|path| path.extension().is_some_and(|e| e == extension))
        .collect()
}

/// Compiles the kernel source at `source` as [`built`] does: the Rust module that lists its kernels.
fn compile(source: &Path, targets: &[&str], binaries: &Path, nvcc: &Nvcc) -> String {
    let Built { binary, module } = built(source, targets, binaries, nvcc);
    let kernels = kernels_in(&binary, &nvcc.path.with_file_name("cuobjdump"));
    listed(source, &[(module, kernels)])
}

/// The fat binary made of a kernel source, and the Rust `Module` of it.
struct Built {
    binary: PathBuf,
    module: String,
}

/// Where every checkout and build profile of this user finds the kernels that another has compiled.
fn shared() -> Option<PathBuf> {
    let caches = env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
    let caches = caches.or_else(|| Some(PathBuf::from(env::var_os("HOME")?).join(".cache")))?;
    Some(caches.join("yas/kernels"))
}

/// Copies the kernel at `from` to `to` in one step, so that a build beside this one never reads half of it.
fn share(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to.parent().expect("a file in a directory"))?;
    let partial = to.with_extension(process::id().to_string());
    fs::copy(from, &partial)?;
    fs::rename(partial, to)
}

/// Compiles the kernel source at `source` for `targets` into `binaries`, unless the binary there or a [`shared`] one is
/// made of the same.
fn built(source: &Path, targets: &[&str], binaries: &Path, nvcc: &Nvcc) -> Built {
    let name = source.file_stem().expect("a named kernel source");
    let binary = binaries.join(name).with_extension("fatbin");
    let made_of = binary.with_extension("inputs");
    let Inputs { all, build } = inputs(source, targets, nvcc);
    let named = format!("{}-{all}.fatbin", name.display());
    let shared = shared().map(|kernels| kernels.join(named));
    let made = fs::read_to_string(&made_of).is_ok_and(|made| made == all) && binary.exists();
    if !made {
        // Removed first, so a compile that stops halfway leaves no word of what the binary is of.
        let _ = fs::remove_file(&made_of);
        let found = shared.as_ref().map(|shared| fs::copy(shared, &binary));
        if !found.is_some_and(|copied| copied.is_ok()) {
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
        }
        fs::write(&made_of, all).expect("a file for the binary's inputs");
    }
    if let Some(shared) = shared.filter(|shared| !shared.exists())
        && let Err(e) = share(&binary, &shared)
    {
        println!("cargo::warning=cannot share {}: {e}", shared.display());
    }
    let module =
        format!("Module::Cuda(Made {{ code: include_bytes!({binary:?}), build: {build:?} }})");
    Built { binary, module }
}

/// Hashes of what a binary is made of: nvcc's version, its arguments, and the text of its source and of each
/// of our files it includes.
struct Inputs {
    /// Of these with the files' names.
    all: String,
    /// Of what the kernels come from alone, the same wherever the files lie.
    build: String,
}

/// What a binary of `source` for `targets` is made of; nvcc lists the files as a make rule.
fn inputs(source: &Path, targets: &[&str], nvcc: &Nvcc) -> Inputs {
    let mut command = nvcc.command(source, targets);
    let [mut all, mut build] = [(); 2].map(|()| DefaultHasher::new());
    (&nvcc.version, format!("{command:?}")).hash(&mut all);
    (&nvcc.version, targets).hash(&mut build);
    let listed = command.arg("-MM").stderr(Stdio::inherit()).output();
    let rule = String::from_utf8(listed.expect("nvcc runs").stdout).expect("file names in UTF-8");
    let (_, files) = rule
        .split_once(" : ")
        .expect("a rule of the source's files");
    for file in files.split_whitespace().filter(|&word| word != "\\") {
        let text = fs::read(file).unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
        text.hash(&mut build);
        (file, text).hash(&mut all);
    }
    Inputs {
        all: all.finish().to_string(),
        build: format!("{:016x}", build.finish()),
    }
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

/// A Rust module named as the kernel source at `source`, with the modules made of it and a constant for
/// each of the kernels in each; one named `tests` is there for the tests alone.
fn listed(source: &Path, modules: &[(String, BTreeSet<String>)]) -> String {
    let name = source.file_stem().expect("a named kernel source");
    let only = if name == "tests" {
        "#[cfg(test)]\n"
    } else {
        ""
    };
    let mut listed = format!(
        "/// The kernels of `{}`.\n{only}pub mod {} {{\nuse crate::kernels::{{Entry, Made, Module}};\n",
        source.display(),
        name.display()
    );
    for (i, (module, kernels)) in modules.iter().enumerate() {
        let at = match i {
            0 => "MODULE".to_owned(),
            i => format!("MODULE_{i}"),
        };
        writeln!(
            listed,
            "pub(in crate::kernels) static {at}: Module = {module};"
        )
        .expect("a string takes any text");
        for kernel in kernels {
            let constant = kernel.to_uppercase();
            writeln!(
                listed,
                "pub const {constant}: Entry = Entry {{ module: &{at}, name: c\"{kernel}\" }};"
            )
            .expect("a string takes any text");
        }
    }
    listed + "}\n"
}
