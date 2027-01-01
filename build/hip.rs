//! Compiles the kernel sources for AMD's cards: the front end reads each source once a target, then code objects of some
//! of its kernels each are made at the same time.

use super::{listed, share, shared, sources};
use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Each architecture's directory of kernel sources, and the targets that run them.
const ARCHITECTURES: [(&str, &[&str]); 2] = [
    // RDNA 4's cards run RDNA 3's kernels but for those they have of their own.
    (
        "rdna3",
        &["gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201"],
    ),
    ("rdna4", &["gfx1200", "gfx1201"]),
];

/// The most kernels of a code object: in larger ones each takes longer to compile.
const TOGETHER: usize = 70;

/// The variable that names the targets to build for, with commas between, in place of all.
const TARGETS: &str = "YAS_AMD_TARGETS";

/// A kernel source and a target to compile it for.
struct Job {
    source: PathBuf,
    target: &'static str,
    /// Where its code goes, each file's name before its number.
    at: PathBuf,
}

/// What became of a [`Job`].
struct Done {
    /// The kernels of each code object.
    parts: Vec<BTreeSet<String>>,
    /// The mark of what they are made of.
    build: String,
}

/// Compiles the kernels for AMD's cards into `out`: the Rust modules that list them, one an architecture.
pub(super) fn kernels(out: &Path) -> String {
    for name in ["ROCM_PATH", "HIP_CLANG_PATH", TARGETS] {
        println!("cargo::rerun-if-env-changed={name}");
    }
    let compiler = Compiler::found();
    let chosen = env::var(TARGETS).ok();
    let chosen: Option<Vec<&str>> = (chosen.as_deref()).map(|chosen| chosen.split(',').collect());
    for target in chosen.iter().flatten() {
        let known = ARCHITECTURES
            .iter()
            .any(|(_, targets)| targets.contains(target));
        assert!(
            known,
            "{TARGETS} names {target}, which yas has no kernels for"
        );
    }
    let wanted = |target: &str| (chosen.as_ref()).is_none_or(|chosen| chosen.contains(&target));
    let built: Vec<(&str, Vec<&'static str>)> = (ARCHITECTURES.into_iter())
        .map(|(architecture, targets)| {
            let targets = compiler.targets(targets).into_iter().filter(|t| wanted(t));
            (architecture, targets.collect())
        })
        .collect();
    let jobs: Vec<Job> = (built.iter().zip(ARCHITECTURES))
        .flat_map(|((architecture, targets), (_, all))| {
            let binaries = out.join(architecture);
            fs::create_dir_all(&binaries).expect("a directory for the architecture's binaries");
            // One target tells the kernels' names where none is built.
            let targets = if targets.is_empty() {
                &all[..1]
            } else {
                targets
            };
            sources(architecture, "hip")
                .into_iter()
                .flat_map(move |source| {
                    let name = source
                        .file_stem()
                        .expect("a named kernel source")
                        .to_owned();
                    let binaries = binaries.clone();
                    targets.iter().map(move |&target| Job {
                        at: binaries.join(format!("{}-{target}", name.display())),
                        source: source.clone(),
                        target,
                    })
                })
        })
        .collect();
    let mut done = compiler.compiled(&jobs).into_iter().zip(&jobs).peekable();
    let mut constants = String::new();
    for (architecture, targets) in &built {
        let mut modules = String::new();
        for source in sources(architecture, "hip") {
            let mut of_source = Vec::new();
            while let Some(one) = done.next_if(|(_, job)| job.source == source) {
                of_source.push(one);
            }
            modules += &module(&source, &of_source, targets);
        }
        write!(
            constants,
            "/// The kernels in `kernels/{architecture}/`.\npub mod {architecture} {{\n\
             /// The targets of AMD's compiler that they are built for.\n\
             pub const TARGETS: &[&str] = &{targets:?};\n{modules}}}\n"
        )
        .expect("a string takes any text");
    }
    constants
}

/// The Rust module of the kernels of `source`, which `done` has for a target each, with their code for `targets`.
fn module(source: &Path, done: &[(Done, &Job)], targets: &[&str]) -> String {
    let (first, _) = done.first().expect("a target of each source");
    let mut build = DefaultHasher::new();
    for (done, job) in done {
        assert!(
            done.parts == first.parts,
            "{} has other kernels for {} than for another target",
            source.display(),
            job.target
        );
        done.build.hash(&mut build);
    }
    let build = format!("{:016x}", build.finish());
    let modules = first.parts.iter().enumerate().map(|(part, kernels)| {
        let code =
            (done.iter().filter(|(_, job)| targets.contains(&job.target))).map(|(_, job)| {
                let at = part_at(&job.at, part);
                format!("({:?}, include_bytes!({at:?}) as &[u8]), ", job.target)
            });
        let code: String = code.collect();
        let module = format!("Module::Hip(Made {{ code: &[{code}], build: {build:?} }})");
        (module, kernels.clone())
    });
    listed(source, &modules.collect::<Vec<_>>())
}

/// The file of the code object `part` of those at `at`.
fn part_at(at: &Path, part: usize) -> PathBuf {
    let name = at.file_name().expect("a name before the number");
    at.with_file_name(format!("{}.{part}.hsaco", name.display()))
}

/// The file that lists the kernels of the code objects at `at`, a line each.
fn kernels_at(at: &Path) -> PathBuf {
    let name = at.file_name().expect("a name before the number");
    at.with_file_name(format!("{}.kernels", name.display()))
}

/// The compiler of the kernels, and what it says of its version.
struct Compiler {
    clang: PathBuf,
    version: Vec<u8>,
    /// Where CUDA lies, for the build that runs the kernels on NVIDIA's cards.
    cuda: Option<PathBuf>,
}

impl Compiler {
    /// The clang in the directory that the environment names, or else ROCm's.
    fn found() -> Self {
        let rocm = env::var_os("ROCM_PATH").map_or_else(|| "/opt/rocm".into(), PathBuf::from);
        let clang = match env::var_os("HIP_CLANG_PATH") {
            Some(path) => PathBuf::from(path).join("clang++"),
            None => ["llvm/bin/clang++", "lib/llvm/bin/clang++"]
                .map(|clang| rocm.join(clang))
                .into_iter()
                .find(|clang| clang.exists())
                .unwrap_or_else(|| {
                    panic!(
                        "no clang++ of ROCm's in {}: name ROCm's folder by ROCM_PATH, or clang's by HIP_CLANG_PATH",
                        rocm.display()
                    )
                }),
        };
        let told = Command::new(&clang).arg("--version").output();
        let told = told.unwrap_or_else(|e| panic!("cannot run {}: {e}", clang.display()));
        let on_cuda = env::var_os("CARGO_FEATURE_RDNA_ON_CUDA").is_some();
        Self {
            clang,
            version: told.stdout,
            cuda: on_cuda.then(|| {
                env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from)
            }),
        }
    }

    /// Those of `targets` it compiles for: on NVIDIA's cards one of each generation, as they differ there alone.
    fn targets(&self, targets: &[&'static str]) -> Vec<&'static str> {
        let stands_for_others = |target: &&str| matches!(*target, "gfx1100" | "gfx1201");
        let all = targets.iter().copied();
        match self.cuda {
            Some(_) => all.filter(stands_for_others).collect(),
            None => all.collect(),
        }
    }

    /// A run of the front end on the kernel source of `job`, what it makes still to be said.
    fn front(&self, job: &Job) -> Command {
        let mut command = Command::new(&self.clang);
        match &self.cuda {
            Some(cuda) => command
                .args(["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_86"])
                .arg(format!("--cuda-path={}", cuda.display()))
                .args(["-isystem", "kernels/hip_on_cuda"])
                .args(["-include", "kernels/hip_on_cuda/stand_in.h"])
                // glibc declares `rsqrt` without exceptions, CUDA's header with them.
                .arg("-D_NV_RSQRT_SPECIFIER=noexcept(true)")
                // Roots and their reciprocals round as on AMD's cards, where they would be estimates.
                .args(["-mllvm", "--nvvm-reflect-add=__CUDA_PREC_SQRT=1"])
                .args(["-mllvm", "--nvptx-rsqrt-approx-opt=false"])
                .arg(format!("-D__GFX{}__", &job.target[3..5]))
                .arg("-w"),
            None => command
                .args(["-x", "hip", "--offload-device-only", "-Ikernels/hip"])
                .arg(format!("--offload-arch={}", job.target)),
        };
        // Products join sums as the source is written, so that kernels with the same sums give the same bits.
        command.args(["-O3", "-std=c++20", "-ffp-contract=on"]);
        command.arg(&job.source);
        command
    }

    /// What each of `jobs` made, their code in files, unless that there or a [`shared`] one is made of the same.
    fn compiled(&self, jobs: &[Job]) -> Vec<Done> {
        let fronts = at_once(jobs, |job| self.read(job));
        let parts: Vec<(&Job, &Read, usize)> = (jobs.iter().zip(&fronts))
            .filter(|(_, read)| read.ir.is_some())
            .flat_map(|(job, read)| (0..read.parts.len()).map(move |part| (job, read, part)))
            .collect();
        at_once(&parts, |&(job, read, part)| self.made(job, read, part));
        let done = jobs.iter().zip(fronts).map(|(job, read)| {
            read.keep(job);
            Done {
                parts: read.parts,
                build: read.build,
            }
        });
        done.collect()
    }

    /// The kernels of `job`'s source, and their intermediate code where their machine code has yet to be made.
    fn read(&self, job: &Job) -> Read {
        let Inputs { all, build } = self.inputs(job);
        let name = job.at.file_name().expect("a name before the number");
        let shared = shared().map(|kernels| kernels.join(format!("{}-{all}", name.display())));
        let made_of = job.at.with_added_extension("inputs");
        let made = fs::read_to_string(&made_of).is_ok_and(|made| made == all);
        if !made {
            // Removed first, so a compile that stops halfway leaves no word of what the code is of.
            let _ = fs::remove_file(&made_of);
        }
        let found = if made { kept(&job.at) } else { None };
        let found = found.or_else(|| {
            let parts = kept(shared.as_ref()?)?;
            copied(shared.as_ref()?, &job.at, parts.len()).then_some(parts)
        });
        if let Some(parts) = found {
            fs::write(&made_of, all).expect("a file for the code's inputs");
            return Read {
                parts,
                build,
                ir: None,
                made_of: None,
                shared,
            };
        }
        let (parts, ir) = match self.cuda {
            Some(_) => {
                let at = part_at(&job.at, 0);
                let status = self.front(job).arg("-c").arg("-o").arg(&at).status();
                assert!(
                    status.is_ok_and(|s| s.success()),
                    "clang failed on {}",
                    job.source.display()
                );
                let cuobjdump = self
                    .cuda
                    .as_ref()
                    .expect("CUDA's place")
                    .join("bin/cuobjdump");
                (vec![super::kernels_in(&at, &cuobjdump)], None)
            }
            None => {
                let output = self
                    .front(job)
                    .args([
                        "-S",
                        "-emit-llvm",
                        "-Xclang",
                        "-disable-llvm-passes",
                        "-o",
                        "-",
                    ])
                    .stderr(Stdio::inherit())
                    .output()
                    .expect("clang runs");
                assert!(
                    output.status.success(),
                    "clang failed on {}",
                    job.source.display()
                );
                let ir = String::from_utf8(output.stdout).expect("intermediate code in UTF-8");
                (spread(kernels_of(&ir)), Some(ir))
            }
        };
        Read {
            parts,
            build,
            ir,
            made_of: Some((made_of, all)),
            shared,
        }
    }

    /// Makes the code object `part` of `job`: the kernels of that part, and what they use.
    fn made(&self, job: &Job, read: &Read, part: usize) {
        let ir = with_only(
            read.ir.as_ref().expect("intermediate code"),
            &read.parts[part],
        );
        let mut clang = Command::new(&self.clang)
            .args(["-x", "ir", "--target=amdgcn-amd-amdhsa", "-O3"])
            .arg(format!("-mcpu={}", job.target))
            .args(["-mllvm", "-amdgpu-internalize-symbols", "-o"])
            .arg(part_at(&job.at, part))
            .arg("-")
            .stdin(Stdio::piped())
            .spawn()
            .expect("clang runs");
        let sent = clang
            .stdin
            .take()
            .expect("a pipe to clang")
            .write_all(ir.as_bytes());
        let ended = clang.wait().expect("clang ends");
        assert!(
            sent.is_ok() && ended.success(),
            "clang failed on part {part} of {} for {}",
            job.source.display(),
            job.target
        );
    }

    /// What the code of `job` is made of: the compiler's version, its arguments, and the text of its source and of each
    /// of our files that includes.
    fn inputs(&self, job: &Job) -> Inputs {
        let mut command = self.front(job);
        let [mut all, mut build] = [(); 2].map(|()| DefaultHasher::new());
        (&self.version, format!("{command:?}"), TOGETHER).hash(&mut all);
        (&self.version, job.target).hash(&mut build);
        // The front end's own options, as clang's `-MM` writes nothing for HIP.
        command.args([
            "-fsyntax-only",
            "-Xclang",
            "-dependency-file",
            "-Xclang",
            "-",
        ]);
        command.args(["-Xclang", "-MT", "-Xclang", "kernels"]);
        let rule = command.stderr(Stdio::inherit()).output();
        let rule =
            String::from_utf8(rule.expect("clang runs").stdout).expect("file names in UTF-8");
        let (_, files) = rule.split_once(": ").unwrap_or_else(|| {
            panic!(
                "clang cannot tell which files {} includes",
                job.source.display()
            )
        });
        for file in files.split_whitespace().filter(|&word| word != "\\") {
            let text = fs::read(file).unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
            text.hash(&mut build);
            (file, text).hash(&mut all);
        }
        Inputs {
            all: format!("{:016x}", all.finish()),
            build: format!("{:016x}", build.finish()),
        }
    }
}

/// Hashes of what code is made of: of all with the files' names, and of what the kernels come from alone.
struct Inputs {
    all: String,
    build: String,
}

/// What the front end makes of a [`Job`].
struct Read {
    /// The kernels of each code object.
    parts: Vec<BTreeSet<String>>,
    build: String,
    /// The intermediate code, where the code objects have yet to be made of it.
    ir: Option<String>,
    /// The file that says what newly made code is of, and its text.
    made_of: Option<(PathBuf, String)>,
    /// Where other builds find the code.
    shared: Option<PathBuf>,
}

impl Read {
    /// Lists newly made code of `job`, for later builds of this checkout and of others.
    fn keep(&self, job: &Job) {
        let Some((made_of, all)) = &self.made_of else {
            return;
        };
        let lines = self.parts.iter().enumerate().flat_map(|(part, kernels)| {
            (kernels.iter()).map(move |kernel| format!("{part} {kernel}\n"))
        });
        let lines: String = lines.collect();
        fs::write(kernels_at(&job.at), lines).expect("a file for the kernels' names");
        fs::write(made_of, all).expect("a file for the code's inputs");
        if let Some(shared) = &self.shared
            && !copied(&job.at, shared, self.parts.len())
        {
            println!("cargo::warning=cannot share {}", shared.display());
        }
    }
}

/// The kernels of each of the code objects at `at`, where they are all there.
fn kept(at: &Path) -> Option<Vec<BTreeSet<String>>> {
    let mut parts: Vec<BTreeSet<String>> = Vec::new();
    for line in fs::read_to_string(kernels_at(at)).ok()?.lines() {
        let (part, kernel) = line.split_once(' ')?;
        let part: usize = part.parse().ok()?;
        parts.resize(parts.len().max(part + 1), BTreeSet::new());
        parts[part].insert(kernel.to_owned());
    }
    let there = (0..parts.len()).all(|part| part_at(at, part).exists());
    (there && !parts.is_empty()).then_some(parts)
}

/// Copies the `parts` code objects at `from` to `to`, then the list of their kernels; whether it could.
fn copied(from: &Path, to: &Path, parts: usize) -> bool {
    let objects = (0..parts).map(|part| (part_at(from, part), part_at(to, part)));
    let all = objects.chain([(kernels_at(from), kernels_at(to))]);
    all.into_iter().all(|(from, to)| share(&from, &to).is_ok())
}

/// The results of `run` on each of `jobs`, as many at once as the machine has threads.
fn at_once<Job: Sync, R: Send>(jobs: &[Job], run: impl Fn(&Job) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Option<R>>> = jobs.iter().map(|_| Mutex::new(None)).collect();
    let workers = thread::available_parallelism().map_or(1, |threads| threads.get());
    thread::scope(|scope| {
        for _ in 0..workers.min(jobs.len()) {
            scope.spawn(|| {
                while let Some((job, done)) = {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    jobs.get(at).zip(done.get(at))
                } {
                    *done.lock().expect("one worker a job") = Some(run(job));
                }
            });
        }
    });
    let results = done
        .into_iter()
        .map(|done| done.into_inner().expect("one worker a job"));
    results
        .map(|result| result.expect("each job ran"))
        .collect()
}

/// What stands before a kernel's name where the intermediate code defines it.
const KERNEL: &str = "amdgpu_kernel void @";

/// The kernel that `line` of the intermediate code begins to define.
fn defined(line: &str) -> Option<&str> {
    let (_, name) = line.strip_prefix("define ")?.split_once(KERNEL)?;
    name.split('(').next()
}

/// The kernels that `ir` defines.
fn kernels_of(ir: &str) -> BTreeSet<String> {
    let kernels: BTreeSet<String> = ir.lines().filter_map(defined).map(str::to_owned).collect();
    assert!(!kernels.is_empty(), "no kernels in the intermediate code");
    kernels
}

/// `kernels` in as few sets of at most [`TOGETHER`] as hold them, those with names alike apart, as they take alike long.
fn spread(kernels: BTreeSet<String>) -> Vec<BTreeSet<String>> {
    let mut parts = vec![BTreeSet::new(); kernels.len().div_ceil(TOGETHER)];
    let count = parts.len();
    for (i, kernel) in kernels.into_iter().enumerate() {
        parts[i % count].insert(kernel);
    }
    parts
}

/// `ir` without the definitions of the kernels beside `only`.
fn with_only(ir: &str, only: &BTreeSet<String>) -> String {
    let mut left = String::with_capacity(ir.len());
    let mut leaves_out = false;
    for line in ir.split_inclusive('\n') {
        leaves_out |= defined(line).is_some_and(|kernel| !only.contains(kernel));
        if !leaves_out {
            left.push_str(line);
        }
        leaves_out &= line.trim_end() != "}";
    }
    left
}
