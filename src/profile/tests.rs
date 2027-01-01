use super::decoding::Drafted;
use super::glados::setup;
use super::kernels::Part as PassPart;
use super::machine::{Machine, Words};
use super::reading::next;
use super::{Options, Part, Weights, text};
use crate::drafting::Pass;
use crate::engine::Slots;
use crate::experts::Lanes;
use crate::gpu::{Bytes, Ordinal, OwnKernels};
use crate::lora::Source;
use crate::model::asked::tests::nothing;
use crate::model::asked::{Asked, DraftSource, Drafts, Roundings, Steers};
use crate::model::load::Opened;
use crate::model::load::tests::split;
use crate::model_files;
use crate::model_files::fixture::{model, spec};
use crate::model_files::{ModelFiles, NumberFormat};
use crate::payoff::Phase;
use crate::qwen4;
use crate::replay::Step;
use crate::stats::{Board, Milliseconds};
use crate::tokens::TokenCount;
use proptest::collection::{btree_map, vec};
use proptest::prelude::*;
use serde_json::{Value, json};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// JSON of any shape, its numbers with few digits.
fn values() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::from),
        any::<i64>().prop_map(Value::from),
        (-999_i32..1000, -9..9_i32).prop_map(|(n, to)| Value::from(f64::from(n) * 10_f64.powi(to))),
        "\\PC{0,40}".prop_map(Value::from),
    ];
    leaf.prop_recursive(4, 64, 8, |of| {
        prop_oneof![
            vec(of.clone(), 0..8).prop_map(Value::from),
            btree_map("\\PC{0,20}", of, 0..8).prop_map(|of| of.into_iter().collect()),
        ]
    })
}

proptest! {
    /// The text reads back as what it is of, with each number as short as is told.
    #[test]
    fn the_text_reads_back(value in values()) {
        let read: Value = serde_json::from_str(&text::of(value.clone())).unwrap();
        prop_assert_eq!(read, text::rounded(value));
    }

    /// Whatever the system calls a thing, the file gets no path or long text of it.
    #[test]
    fn words_hold_no_paths(told in "\\PC{0,200}") {
        let words = serde_json::to_value(Words::of(&told)).unwrap();
        let words = words.as_str().unwrap();
        prop_assert!(words.len() <= 64 && !words.contains(['/', '\\', '"', '~', ':']), "{words}");
    }
}

/// A long list of numbers takes as few lines as fit them, not one for each.
#[test]
fn a_list_of_numbers_fills_its_lines() {
    let numbers: Vec<u32> = (1000..2000).collect();
    let text = text::of(json!({"numbers": numbers}));
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.iter().all(|line| line.len() <= 160), "{text}");
    // Of 1000 numbers, each five characters with its comma, 31 fit beside the four of the indent.
    assert_eq!(lines.len(), 1000_usize.div_ceil(31) + 4);
}

proptest! {
    /// Prompts grow while there is room and while the next read is to end in time, so that where reads take as long as
    /// their tokens, all of them together take at most twice as long as the last may.
    #[test]
    fn reads_grow_within_room_and_time(each in 1_u32..2_000_000, most in 16_u32..1 << 20) {
        let took = |tokens: TokenCount| Duration::from_nanos(u64::from(each)) * tokens.0;
        let (mut length, mut all) = (Some(TokenCount(16)), Duration::ZERO);
        while let Some(tokens) = length {
            prop_assert!(tokens.0 <= most);
            all += took(tokens);
            length = next(tokens, took(tokens), TokenCount(most));
        }
        prop_assert!(all <= Duration::from_secs(6), "{all:?}");
    }
}

/// Of a model whose steps were not timed the profile says what a setup lacks.
#[test]
fn a_setup_says_what_it_lacks() {
    let experts = Board::new().experts(None);
    let lack = setup(&Lanes::default(), None, None, &experts).unwrap_err();
    assert!(lack.to_string().contains("has not measured"), "{lack}");
}

/// Every option that names a file is told without its name.
#[test]
fn options_tell_no_paths() {
    let secret = "/home/me/secret.gguf";
    let asked = Asked {
        tables: vec![secret.into()],
        loras: vec![Source {
            path: secret.into(),
            scale: 1.0,
        }],
        cards: Vec::new(),
        expert_profile: Some(secret.into()),
        profiles: Some(secret.into()),
        expert_ram: Some(Bytes(1 << 30)),
        free_memory: None,
        free_vram: vec!["1=1GiB".parse().unwrap(), "300MB".parse().unwrap()],
        expert_bonus: None,
        steers: Steers::Named,
        drafts: Some(Drafts {
            from: DraftSource::File(secret.into()),
            full_precision: false,
            card: Some(Ordinal(1)),
        }),
        slots: Slots(NonZeroUsize::MIN),
        max_context: None,
        cache_ram: None,
        cache_precision: None,
        f16_products: true,
        own_kernels: OwnKernels {
            ada: true,
            blackwell: false,
            rdna4: true,
        },
        held: vec!["split_a_matrix_by_columns=off".parse().unwrap()],
        fp8_products: true,
        rounded_connections: false,
        roundings: Roundings::Listed,
        mmproj: Some(secret.into()),
        #[cfg(feature = "share-weights")]
        shared_weights: Some(secret.into()),
    };
    let told = serde_json::to_value(Options::of(&asked, asked.drafts.as_ref())).unwrap();
    assert!(!told.to_string().contains("secret"), "{told}");
    assert_eq!(told["tables"], 1);
    assert_eq!(told["loras"], 1);
    assert_eq!(told["expert_profile"], true);
    assert_eq!(told["mmproj"], true);
    assert_eq!(told["expert_ram_bytes"], 1 << 30);
    let left = json!([{"gpu": 1, "bytes": 1 << 30}, {"gpu": null, "bytes": 300_000_000}]);
    assert_eq!(told["free_vram"], left);
    assert_eq!(told["ada"], true);
    assert_eq!(told["blackwell"], false);
    let held = json!([{"setting": "split_a_matrix_by_columns", "at": "off"}]);
    assert_eq!(told["held_settings"], held);
    assert_eq!(told["fp8_products"], true);
    let drafts = json!({"from": "drafter", "full_precision": false, "gpu": 1});
    assert_eq!(told["drafts"], drafts);
}

/// The next-token layer in a model's file is told as what drafts though no option asks for it, and nothing is where the
/// file has none.
#[test]
fn options_tell_what_drafts_unasked() {
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let [trunk, _] = split(&whole);
    let told = |files: &ModelFiles| {
        let path = files.paths().next().unwrap();
        let (opened, _) = Opened::open(path, nothing(), &Arc::default()).unwrap();
        serde_json::to_value(Options::of(&nothing(), opened.drafts())).unwrap()["drafts"].take()
    };
    let own = json!({"from": "own_layer", "full_precision": false, "gpu": null});
    assert_eq!(told(&whole), own);
    assert_eq!(told(&trunk), Value::Null);
}

/// A machine with two fast cores of two threads that share a cache, and a slow one of one thread with its own, is
/// told as its system describes it, and what a system does not say is left out.
#[test]
fn a_machine_is_told_by_its_kinds_of_cores() {
    let root = tempfile::tempdir().unwrap();
    let write = |path: &str, text: &str| {
        let path = root.path().join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    };
    write(
        "etc/os-release",
        "NAME=\"My own\"\nID=ubuntu\nVERSION_ID=\"26.04\"\n",
    );
    write("proc/sys/kernel/osrelease", "7.0.0-48-built-by-me\n");
    write(
        "proc/cpuinfo",
        "processor\t: 0\nmodel name\t: A CPU @ 3 GHz\nflags\t\t: fpu avx2 f16c avx512vbmi avx512_vbmi2\n",
    );
    write("proc/meminfo", "MemTotal:       1024 kB\n");
    fs::create_dir_all(root.path().join("sys/devices/system/node/node0")).unwrap();
    for (cpu, threads, clock, shared) in [
        (0, "0,3", "5000", "0-1,3-4"),
        (1, "1,4", "5000", "0-1,3-4"),
        (2, "2", "3000", "2"),
        (3, "0,3", "5000", "0-1,3-4"),
        (4, "1,4", "5000", "0-1,3-4"),
    ] {
        let folder = format!("sys/devices/system/cpu/cpu{cpu}");
        write(&format!("{folder}/topology/thread_siblings_list"), threads);
        write(&format!("{folder}/cpufreq/cpuinfo_max_freq"), clock);
        write(&format!("{folder}/cache/index2/size"), "512K");
        write(&format!("{folder}/cache/index3/size"), "16384K\n");
        write(&format!("{folder}/cache/index3/shared_cpu_list"), shared);
    }
    let told = serde_json::to_value(Machine::under(root.path())).unwrap();
    assert_eq!(told["system"], "ubuntu");
    assert_eq!(told["system_version"], "26.04");
    assert_eq!(told["kernel"], "7.0.0");
    assert_eq!(told["cpu"], "A CPU @ 3 GHz");
    assert_eq!(
        told["instruction_sets"],
        json!(["avx2", "f16c", "avx512vbmi"])
    );
    assert_eq!(told["memory_nodes"], 1);
    assert_eq!(told["memory_bytes"], 1 << 20);
    let cores = |count, khz, threads, sharing| json!({"count": count, "most_khz": khz, "threads": threads, "cache_bytes": 16 << 20, "cores_a_cache": sharing});
    assert_eq!(
        told["cores"],
        json!([cores(2, 5000, 2, 2), cores(1, 3000, 1, 1)])
    );
    let nothing = Machine::under(Path::new("/nowhere"));
    assert_eq!(nothing, Machine::default());
}

/// Tensors are counted by what they are for and their type, and files alike in names, types and dimensions share a
/// layout whatever their weights are.
#[test]
fn weights_are_told_by_part_and_type() {
    let files = |byte: u8, rows: u64| {
        let tensor = |name: &str, kind: NumberFormat, dims: &[u64]| {
            let values: u64 = dims.iter().product();
            let layout = kind.layout();
            let bytes = usize::try_from(values).unwrap() / layout.block * layout.bytes;
            spec(name, kind, dims, vec![byte; bytes])
        };
        let metadata = (
            "general.architecture".to_owned(),
            model_files::Value::String("qwen4exp".to_owned()),
        );
        let tensors = [
            tensor("token_embd.weight", NumberFormat::F32, &[4, rows]),
            tensor("blk.0.ffn_up_exps.weight", NumberFormat::F32, &[4, 4, 2]),
            tensor("blk.1.ffn_up.0.weight", NumberFormat::F32, &[4, 4]),
            tensor("blk.1.ffn_up.1.weight", NumberFormat::F32, &[4, 4]),
            tensor("blk.0.attn_q.weight", NumberFormat::F16, &[4, 4]),
        ];
        Weights::of(&model(&[metadata], &tensors), |_| true).unwrap()
    };
    let told = files(1, 8);
    let alike: Vec<_> = (told.tensors.iter())
        .map(|of| (of.part, of.kind, of.count, of.bytes))
        .collect();
    assert_eq!(
        alike,
        [
            (Part::Experts, NumberFormat::F32, 3, Bytes(256)),
            (Part::Tables, NumberFormat::F32, 1, Bytes(128)),
            (Part::Dense, NumberFormat::F16, 1, Bytes(32)),
        ]
    );
    assert_eq!(told.layout.len(), 16);
    assert_eq!(told.layout, files(2, 8).layout);
    assert_ne!(told.layout, files(1, 9).layout);
}

/// The network that drafts is told apart from the model, whether it is a layer in the model's files or a file beside
/// them, and the model is told the same with and without it.
#[test]
fn a_drafter_is_told_apart_from_the_model() {
    let files = |names: &[&str]| {
        let metadata = (
            "general.architecture".to_owned(),
            model_files::Value::String("nemochonk".to_owned()),
        );
        let tensors: Vec<_> = (names.iter())
            .map(|name| spec(name, NumberFormat::F32, &[4], vec![0; 16]))
            .collect();
        model(&[metadata], &tensors)
    };
    let apart = |files: &ModelFiles, beside: Option<&ModelFiles>, next| {
        let (model, drafter) = Weights::apart((files, beside), next).unwrap();
        let count = |of: &Weights| of.tensors.iter().map(|alike| alike.count).sum::<usize>();
        let drafter = drafter.map(|of| (count(&of), of.layout));
        (count(&model), model.layout, drafter)
    };
    let trunk = [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.1.attn_q.weight",
    ];
    let layer = ["blk.2.attn_q.weight", "blk.2.ffn_up.0.weight"];
    let (alone, beside) = (files(&trunk), files(&layer));
    let whole = files(&[&trunk[..], &layer[..]].concat());
    let (count, layout, none) = apart(&alone, None, Some("blk.2."));
    assert_eq!((count, none), (3, None));
    let within = apart(&whole, None, Some("blk.2."));
    assert_eq!((within.0, &within.1), (3, &layout));
    assert_eq!(within.2.as_ref().map(|of| of.0), Some(2));
    assert_eq!(within, apart(&alone, Some(&beside), None));
}

/// A pass with drafts is told with the time of the step that it began, past the steps of the drafts kept before it.
#[test]
fn a_pass_has_the_time_of_its_own_step() {
    let steps = [10, 0, 0, 20, 30, 0].map(|time| Step {
        phase: Phase::Answer,
        time: Duration::from_millis(time),
    });
    let passes = [2, 0, 1].map(|kept| Pass {
        kept,
        ..Pass::default()
    });
    let told = Drafted::all(&passes, &steps);
    let told: Vec<_> = (told.iter())
        .map(|pass| (pass.milliseconds, pass.kept))
        .collect();
    let took = [(10.0, 2), (20.0, 0), (30.0, 1)];
    assert_eq!(told, took.map(|(time, kept)| (Milliseconds(time), kept)));
}

/// The passes of an answer of any length fall into the prompt's read, the first step and the rest, none left over.
#[test]
fn every_pass_is_of_a_part() {
    let ended = |answer| -> Vec<_> {
        (0..=answer)
            .filter_map(|fed| PassPart::ended(fed, answer))
            .collect()
    };
    let parts = [PassPart::Read, PassPart::FirstStep, PassPart::Steps];
    assert_eq!(ended(0), parts[..1]);
    assert_eq!(ended(1), parts[..2]);
    assert_eq!(ended(2), parts);
    assert_eq!(ended(128), parts);
}
