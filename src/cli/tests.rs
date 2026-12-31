use super::tuned::{self, Tuned};
use super::{
    Chosen, ChosenError, Cli, Command, LoraArg, Manage, ModelOptions, Scissors, Serving,
    data_folder,
};
use crate::attention::kept::Precision;
use crate::gpu::{Bytes, Ordinal, OwnKernels};
use crate::installed::{Entry, Installed};
use crate::lora::Source;
use crate::losses::{Nats, Steered};
use crate::model::asked::{DraftSource, Drafts, Named, Roundings, Steers};
use crate::tokens::TokenCount;
use clap::Parser;
use clap::error::ErrorKind;
use proptest::prelude::*;
use std::path::{Path, PathBuf};

/// How `cli` serves.
fn serving(cli: Cli) -> Serving {
    match cli.command {
        Command::Run(serving) => *serving,
        other => panic!("{other:?} serves nothing"),
    }
}

/// What `cli` serves a model with.
fn options(cli: Cli) -> ModelOptions {
    serving(cli).options
}

/// Without a host, only this machine reaches yas; others do once it is told to listen for them.
#[test]
fn only_this_machine_is_served_unless_asked() {
    let ip = |args: &[&str]| {
        let args = ["yas", "run"].iter().chain(args);
        serving(Cli::try_parse_from(args).unwrap()).addr().ip()
    };
    assert!(ip(&[]).is_loopback());
    assert!(ip(&["--host", "0.0.0.0"]).is_unspecified());
}

/// The user has to know nothing of the GPUs to have all of them used.
#[test]
fn every_gpu_is_used_unless_some_are_named() {
    let cards = |args: &[&str]| {
        let args = ["yas", "run"].iter().chain(args);
        options(Cli::try_parse_from(args).unwrap()).asked().cards
    };
    assert_eq!(cards(&[]), [Named::All]);
    assert_eq!(cards(&["--gpu", "1"]), [Named::One(Ordinal(1))]);
}

#[test]
fn an_expert_bonus_is_a_share() {
    let high = ["yas", "run", "--expert-bonus", "1.5"];
    let kind = Cli::try_parse_from(high).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::ValueValidation);
}

/// A model runs in the ways it was tuned in, unless the command line says which ways it may take; a bonus given there
/// goes before the one that tuning found.
#[test]
fn a_tuned_model_runs_as_it_was_tuned() {
    let bonus = |share: &str| Some(share.parse().unwrap());
    let asked = |args: &[&str], tuned: Option<&Tuned>, known: Option<Steered>| {
        let args = ["yas", "run"].iter().chain(args);
        let chosen = Chosen {
            name: None,
            path: "/models/tuned-00001-of-00002.gguf".into(),
            options: options(Cli::try_parse_from(args).unwrap()),
        };
        let asked = chosen.asked_as(tuned, || known);
        let steers = asked.steers == Steers::Known;
        (asked.f16_products, asked.expert_bonus, steers)
    };
    let known = Some(Steered {
        bonus: "0.2".parse().unwrap(),
        loss: Nats(0.03),
    });
    let mut found = Tuned {
        with_scissors: vec![Scissors::All],
        experts: Some(Steered {
            bonus: "0.1".parse().unwrap(),
            loss: Nats(0.02),
        }),
    };
    for (args, f16, share) in [
        (&[][..], true, bonus("0.1")),
        (&["--with-scissors"], true, bonus("0.1")),
        (&["--with-scissors=experts"], false, bonus("0.1")),
        (&["--with-scissors=f16"], true, None),
        (&["--f16-products"], true, None),
        (&["--with-scissors=none"], false, None),
        (&["--expert-bonus", "0.3"], true, bonus("0.3")),
        (
            &["--with-scissors=none", "--expert-bonus", "0.3"],
            false,
            bonus("0.3"),
        ),
    ] {
        let (got, by, _) = asked(args, Some(&found), known);
        assert_eq!((got, by), (f16, share), "{args:?}");
    }
    found.experts = None;
    assert_eq!(asked(&[], Some(&found), known), (true, None, false));
}

/// A model that was not tuned for it takes the bonus known for it where that way is allowed, and only there; without
/// one, picks are left to be told of.
#[test]
fn a_known_bonus_steers_where_it_is_allowed() {
    let known = Steered {
        bonus: "0.2".parse().unwrap(),
        loss: Nats(0.03),
    };
    let rounded = Tuned {
        with_scissors: vec![Scissors::F16],
        experts: None,
    };
    let asked = |args: &[&str], known| {
        let args = ["yas", "run"].iter().chain(args);
        let chosen = Chosen {
            name: None,
            path: "/models/known.gguf".into(),
            options: options(Cli::try_parse_from(args).unwrap()),
        };
        let of = |tuned| {
            let asked = chosen.asked_as(tuned, || known);
            (asked.expert_bonus, asked.steers == Steers::Known)
        };
        assert_eq!(
            of(None),
            of(Some(&rounded)),
            "{args:?}",
            args = chosen.options
        );
        of(None)
    };
    let steers = (Some(known.bonus), true);
    assert_eq!(asked(&["--with-scissors"], Some(known)), steers);
    assert_eq!(asked(&["--with-scissors=experts"], Some(known)), steers);
    assert_eq!(asked(&["--with-scissors"], None), (None, true));
    for args in [&[][..], &["--with-scissors=f16"], &["--with-scissors=none"]] {
        assert_eq!(asked(args, Some(known)), (None, false), "{args:?}");
    }
    let given = &["--with-scissors", "--expert-bonus=0.5"];
    assert_eq!(asked(given, Some(known)), ("0.5".parse().ok(), true));
}

/// What a model was tuned in is kept where a way was allowed, and forgotten once none may be; tuning without scissors
/// leaves it. While a bonus is looked for, the model starts without one.
#[test]
fn tuning_keeps_the_ways_that_it_was_allowed() {
    let dir = tempfile::tempdir().unwrap();
    let model = |args: &[&str]| {
        let args = ["yas", "tune", "/m/one.gguf"].iter().chain(args);
        let Command::Tune(tuning) = Cli::try_parse_from(args).unwrap().command else {
            panic!("a command to tune");
        };
        tuning.chosen(None).unwrap().remove(0)
    };
    let path = tuned::path(dir.path(), "one");
    let found = Steered {
        bonus: "0.2".parse().unwrap(),
        loss: Nats(0.03),
    };
    let kept = |args: &[&str], experts| {
        let at = model(args).keep_tuned_in(dir.path(), experts).unwrap();
        let tuned = Tuned::read(&path);
        assert!(
            at.is_none_or(|at| at == path && tuned.is_some()),
            "{args:?}"
        );
        tuned.map(|tuned| (tuned.with_scissors, tuned.experts))
    };
    assert_eq!(kept(&[], None), None);
    let all = Some((vec![Scissors::All], Some(found)));
    assert_eq!(kept(&["--with-scissors"], Some(found)), all);
    assert_eq!(kept(&[], None), all);
    let rounding = Some((vec![Scissors::F16], None));
    assert_eq!(kept(&["--f16-products"], None), rounding);
    assert_eq!(kept(&["--with-scissors=none"], None), None);
    for (args, starts, only) in [
        (&["--expert-bonus=0.2"][..], Some(found.bonus), None),
        (&["--with-scissors"], None, Some(None)),
        (
            &["--with-scissors", "--expert-bonus=0.2"],
            None,
            Some(Some(found.bonus)),
        ),
    ] {
        let model = model(args);
        assert_eq!(model.to_tune().expert_bonus, starts, "{args:?}");
        assert_eq!(model.steers(), only, "{args:?}");
    }
}

/// `yas tune` takes one model with the options of `yas run`, or else every installed one, each with its own drafter: an
/// option of one model needs that model.
#[test]
fn tuning_is_for_one_model_or_all_installed() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let file = dir.path().join("model.gguf");
    std::fs::write(&file, "").unwrap();
    let drafter = PathBuf::from("/d.gguf");
    for name in ["one", "two"] {
        let entry = Entry {
            model: file.clone(),
            drafter: (name == "two").then(|| drafter.clone()),
            ..Entry::default()
        };
        installed.add(&name.parse().unwrap(), entry).unwrap();
    }
    let chosen = |args: &[&str]| {
        let args = ["yas", "tune"].iter().chain(args);
        let Command::Tune(tuning) = Cli::try_parse_from(args).unwrap().command else {
            panic!("a command to tune");
        };
        let chosen = tuning.chosen(Some(&installed));
        chosen.map(|chosen| {
            let of = |chosen: Chosen| {
                let asked = chosen.options.asked();
                let name = chosen.name.map(|name| name.to_string());
                let from = asked.drafts.unwrap().from;
                (name, from, asked.f16_products)
            };
            chosen.into_iter().map(of).collect::<Vec<_>>()
        })
    };
    let [one, two] = ["one", "two"].map(|name| Some(name.to_owned()));
    assert_eq!(
        chosen(&["--with-scissors=f16"]).unwrap(),
        [
            (one.clone(), DraftSource::Own, true),
            (two, DraftSource::File(drafter.clone()), true)
        ]
    );
    assert_eq!(
        chosen(&["one", "--drafter", "/d.gguf"]).unwrap(),
        [(one, DraftSource::File(drafter), false)]
    );
    let alone = chosen(&["--drafter", "/d.gguf"]).unwrap_err();
    assert_eq!(alone.to_string(), "--drafter needs a model");
}

/// Data goes where the user's applications keep theirs, by a path that does not depend on where yas starts.
#[test]
fn data_is_kept_in_the_users_folder() {
    let folder = |named: Option<&str>, home: Option<&str>| {
        data_folder(named.map(Into::into), home.map(Into::into))
    };
    let own = Some("/home/me/.local/share/yas".into());
    assert_eq!(
        folder(Some("/data"), Some("/home/me")),
        Some("/data/yas".into())
    );
    assert_eq!(folder(None, Some("/home/me")), own);
    assert_eq!(folder(Some("data"), Some("/home/me")), own);
    assert_eq!(folder(None, Some("")), None);
    assert_eq!(folder(None, None), None);
}

/// A model drafts with its own next-token layer unless it is given a drafter, and no option asks for that.
#[test]
fn a_model_drafts_with_its_own_layer_without_a_drafter() {
    let from = |args: &[&str]| {
        let drafts = options(Cli::try_parse_from(args).unwrap()).asked().drafts;
        drafts.unwrap().from
    };
    assert_eq!(from(&["yas", "run"]), DraftSource::Own);
    let file = DraftSource::File("d.gguf".into());
    assert_eq!(from(&["yas", "run", "--drafter", "d.gguf"]), file);
    let kind = Cli::try_parse_from(["yas", "run", "--own-drafts"]).map_err(|err| err.kind());
    assert_eq!(kind.unwrap_err(), ErrorKind::UnknownArgument);
}

/// What `args` choose among `installed`.
fn choose(args: &[&str], installed: &Installed) -> Result<Chosen, String> {
    let serving = serving(Cli::try_parse_from(args).unwrap());
    let chosen = (serving.options).choose(&serving.model.unwrap(), Some(installed));
    chosen.map_err(|err| err.to_string())
}

/// The network that drafts, whichever it is, keeps its file's precision only when asked, and only a drafter has a GPU
/// of its own.
#[test]
fn a_drafters_gpu_needs_a_drafter() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf").display().to_string();
    let drafts = |args: &[&str]| {
        let args = [&["yas", "run", &model], args].concat();
        let chosen = choose(&args, &Installed(dir.path().to_owned()));
        chosen.map(|chosen| chosen.options.asked().drafts)
    };
    let full = "--full-drafter-precision";
    for source in [&[][..], &["--drafter", "d.gguf"]] {
        assert!(!drafts(source).unwrap().unwrap().full_precision);
        let asked = [source, &[full]].concat();
        assert!(drafts(&asked).unwrap().unwrap().full_precision);
    }
    let card = drafts(&["--draft-card", "1"]);
    assert!(card.unwrap_err().starts_with("--draft-card"));
}

/// A model starts by its name with the files it was installed with, but for those the command line gives.
#[test]
fn a_model_is_chosen_by_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let add = [
        "yas",
        "add",
        "tiny",
        "--model",
        "/m.gguf",
        "--drafter",
        "/d.gguf",
        "--mmproj",
        "/i.gguf",
        "--tables",
        "/t.gguf",
    ];
    let Command::Manage(Manage::Add {
        name,
        model: Some(model),
        parts,
        ..
    }) = Cli::try_parse_from(add).unwrap().command
    else {
        panic!("no model is added");
    };
    installed.add(&name, parts.entry(model)).unwrap();

    let by_name = |more: &[&str]| {
        let args = [&["yas", "run", "tiny"], more].concat();
        let chosen = choose(&args, &installed).unwrap();
        assert_eq!(chosen.name, Some(name.clone()));
        assert_eq!(chosen.path, Path::new("/m.gguf"));
        let asked = chosen.options.asked();
        (asked.drafts.unwrap().from, asked.mmproj, asked.tables)
    };
    let file = |path: &str| DraftSource::File(path.into());
    let (encoder, tables) = (Some(PathBuf::from("/i.gguf")), vec!["/t.gguf".into()]);
    let own = (file("/d.gguf"), encoder.clone(), tables.clone());
    assert_eq!(by_name(&[]), own);
    let other = (file("/e.gguf"), encoder, tables.clone());
    assert_eq!(by_name(&["--drafter", "/e.gguf"]), other);
    let other = (file("/d.gguf"), Some("/o.gguf".into()), tables);
    assert_eq!(by_name(&["--mmproj", "/o.gguf"]), other);
    let full = ["yas", "run", "tiny", "--full-drafter-precision"];
    assert!(choose(&full, &installed).is_ok());

    let error = choose(&["yas", "run", "small"], &installed).unwrap_err();
    assert!(error.contains("no model called small"), "{error}");
}

/// A LoRA is added by itself for the family it is for, and then goes by its name with its models.
#[test]
fn a_lora_is_chosen_by_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let add = |more: &[&str]| {
        let args = [&["yas", "add", "pi", "--for", "tiny"], more].concat();
        match Cli::try_parse_from(args).map(|cli| cli.command) {
            Ok(Command::Manage(Manage::Add {
                parts,
                lora_family: Some(family),
                ..
            })) => parts.lora_entry(family).map_err(|err| err.to_string()),
            Ok(_) => panic!("nothing is added"),
            Err(err) => Err(err.to_string()),
        }
    };
    for wrong in [
        &[][..],
        &["--lora", "/a.gguf,/b.gguf"],
        &["--lora", "/a.gguf", "--model", "/m.gguf"],
        &["--lora", "/a.gguf", "--drafter", "/d.gguf"],
    ] {
        assert!(add(wrong).is_err(), "{wrong:?}");
    }
    assert!(Cli::try_parse_from(["yas", "add", "pi", "--lora", "/a.gguf"]).is_err());
    let entry = add(&["--lora", "/a.gguf:0.5"]).unwrap();
    installed.add_lora(&"pi".parse().unwrap(), entry).unwrap();
    for name in ["tiny", "small"] {
        let entry = Entry {
            model: "/m.gguf".into(),
            ..Entry::default()
        };
        installed.add(&name.parse().unwrap(), entry).unwrap();
    }

    let chosen = choose(&["yas", "run", "tiny", "--lora", "pi"], &installed).unwrap();
    let lora = &chosen.options.asked().loras[0];
    assert_eq!(
        (lora.path.as_path(), lora.scale),
        (Path::new("/a.gguf"), 0.5)
    );
    let error = choose(&["yas", "run", "small", "--lora", "pi"], &installed).unwrap_err();
    assert!(error.contains("not for small"), "{error}");
}

/// Other LoRAs leave the rest of what a model was started with; an empty list leaves none, and
/// without a list it has those it was installed with.
#[test]
fn a_model_changes_its_loras_alone() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let source = |path: &str| Source {
        path: path.into(),
        scale: 0.5,
    };
    let entry = Entry {
        model: "/m.gguf".into(),
        lora: vec![source("/own.gguf")],
        ..Entry::default()
    };
    installed.add(&"tiny".parse().unwrap(), entry).unwrap();
    let args = [
        "yas",
        "run",
        "tiny",
        "--lora",
        "/x.gguf",
        "--drafter",
        "/d.gguf",
    ];
    let first = choose(&args, &installed).unwrap();
    let (own, pi) = (vec![source("/own.gguf")], vec![source("/pi.gguf")]);
    for (loras, want) in [(None, own), (Some(pi.clone()), pi), (Some(vec![]), vec![])] {
        let next = first.with_loras(loras, &installed).unwrap();
        assert_eq!(next.loras(), want);
        assert_eq!(next.options.asked().drafts, first.options.asked().drafts);
    }
}

/// A scale is what follows the last `:`, where that is a number; a path may hold one.
#[test]
fn a_lora_is_given_with_or_without_a_scale() {
    let cases = [
        ("/a/b.gguf", "/a/b.gguf", None),
        ("/a/b.gguf:0.5", "/a/b.gguf", Some(0.5)),
        ("b:-2", "b", Some(-2.0)),
        ("a:b.gguf", "a:b.gguf", None),
        ("a:2:3", "a:2", Some(3.0)),
        ("a:nan", "a:nan", None),
        (":2", ":2", None),
    ];
    for (text, path, scale) in cases {
        let path = path.into();
        assert_eq!(text.parse(), Ok(LoraArg { path, scale }), "{text}");
    }
}

/// The next model takes over what was asked of the machine, but no file of the model before, nor what only a drafter
/// it lacks could use; a file is no installed model.
#[test]
fn the_next_model_keeps_what_was_asked_of_the_machine() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let add = |name: &str, drafter: Option<PathBuf>| {
        let entry = Entry {
            model: "/m.gguf".into(),
            drafter,
            ..Entry::default()
        };
        installed.add(&name.parse().unwrap(), entry).unwrap();
    };
    add("plain", None);
    add("drafted", Some("/n.gguf".into()));
    let first = [
        "yas",
        "run",
        "/first.gguf",
        "--drafter",
        "/d.gguf",
        "--mmproj",
        "/i.gguf",
        "--tables",
        "/t.gguf",
        "--expert-profile",
        "/p.bin",
        "--full-drafter-precision",
        "--draft-card",
        "1",
        "--gpu",
        "2",
        "--max-context",
        "8192",
    ];
    let first = serving(Cli::try_parse_from(first).unwrap());
    let next = |name: &str| {
        let chosen = first.switched(&name.parse().unwrap(), &installed)?;
        Ok::<_, ChosenError>(chosen.options.asked())
    };
    let plain = next("plain").unwrap();
    assert_eq!(plain.cards, [Named::One(Ordinal(2))]);
    let own = Drafts {
        from: DraftSource::Own,
        full_precision: true,
        card: None,
    };
    assert_eq!(plain.drafts, Some(own));
    assert_eq!((plain.tables, plain.expert_profile), (vec![], None));
    assert_eq!(plain.mmproj, None);
    assert_eq!(
        plain.max_context.map(TokenCount::from),
        Some(TokenCount(8192))
    );
    let drafts = next("drafted").unwrap().drafts.unwrap();
    assert_eq!(drafts.from, DraftSource::File("/n.gguf".into()));
    assert_eq!(
        (drafts.full_precision, drafts.card),
        (true, Some(Ordinal(1)))
    );
    assert!(next("absent").is_err());
}

/// A profile goes to where `--output` names, by default to a file or a folder of yas's own name; a plain name is a
/// model.
#[test]
fn a_profile_names_its_file_by_an_option() {
    let output = |args: &[&str]| {
        let args = ["yas", "profile"].iter().chain(args);
        let command = Cli::try_parse_from(args).map_err(|err| err.kind())?.command;
        let Command::Profile(profiling) = command else {
            panic!("a command to profile");
        };
        Ok(profiling.output().to_owned())
    };
    assert_eq!(output(&["model"]), Ok("yas-profile.json".into()));
    let named = output(&["model", "--output", "file.json"]);
    assert_eq!(named, Ok("file.json".into()));
    assert_eq!(output(&["--thorough"]), Ok("yas-profile".into()));
    assert_eq!(output(&[]), Err(ErrorKind::MissingRequiredArgument));
}

/// Only a thorough profile takes several models, or none, and an option that belongs to one model only with one. It
/// measures one GPU.
#[test]
fn a_thorough_profile_takes_several_models() {
    let profiling = |args: &[&str]| {
        let args = ["yas", "profile"].iter().chain(args);
        let Command::Profile(profiling) = Cli::parse_from(args).command else {
            panic!("a command to profile");
        };
        profiling
    };
    let several = profiling(&["/a.gguf", "/b.gguf"]);
    assert!(matches!(several.chosen(None), Err(ChosenError::OneModel)));
    let part = profiling(&["/a.gguf", "--part", "card.json"]);
    assert!(matches!(part.chosen(None), Err(ChosenError::Alone { .. })));

    let paths = |args: &[&str]| {
        let chosen = profiling(args).all_chosen(None);
        chosen.map(|all| all.into_iter().map(|of| of.path).collect::<Vec<_>>())
    };
    let both = paths(&["--thorough", "/a.gguf", "/b.gguf"]).unwrap();
    assert_eq!(both, [Path::new("/a.gguf"), Path::new("/b.gguf")]);
    assert_eq!(paths(&["--thorough"]).unwrap(), [""; 0].map(PathBuf::from));
    let drafter = ["--thorough", "/a.gguf", "--drafter", "/d.gguf"];
    assert_eq!(paths(&drafter).unwrap().len(), 1);
    let of_both = [&drafter[..], &["/b.gguf"]].concat();
    assert!(matches!(paths(&of_both), Err(ChosenError::Alone { .. })));

    let gpu = |args: &[&str]| profiling(args).gpu();
    assert!(matches!(gpu(&["--thorough"]), Ok(None)));
    assert!(matches!(
        gpu(&["--thorough", "--gpu", "1"]),
        Ok(Some(Ordinal(1)))
    ));
    assert!(matches!(
        gpu(&["--thorough", "--gpu", "0,1"]),
        Err(ChosenError::OneGpu)
    ));
}

/// Memory is given in the option's unit; more than can be addressed is turned down.
#[test]
fn memory_is_given_in_units() {
    let asked = |args: &[&str]| Cli::try_parse_from(args).map(|cli| options(cli).asked());
    let saved = |args: &[&str]| asked(args).map(|asked| asked.cache_ram);
    assert_eq!(saved(&["yas", "run"]).unwrap(), None);
    let three = saved(&["yas", "run", "--cache-ram", "3"]).unwrap();
    assert_eq!(three, Some(Bytes::mib(3)));
    let ram = |args: &[&str]| asked(args).unwrap().expert_ram;
    assert_eq!(ram(&["yas", "run"]), None);
    assert_eq!(
        ram(&["yas", "run", "--expert-ram", "32"]),
        Some(Bytes::gib(32))
    );
    let free = |args: &[&str]| asked(args).unwrap().free_memory;
    assert_eq!(free(&["yas", "run"]), None);
    assert_eq!(
        free(&["yas", "run", "--free-memory", "5"]),
        Some(Bytes::gib(5))
    );
    for (option, most) in [
        ("--cache-ram", usize::MAX >> 20),
        ("--expert-ram", usize::MAX >> 30),
        ("--free-memory", usize::MAX >> 30),
    ] {
        assert!(saved(&["yas", "run", option, &most.to_string()]).is_ok());
        let error = saved(&["yas", "run", option, &(most + 1).to_string()]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation);
    }
}

/// Which ways to round `args` allow, in f16, in FP8 and in the hyper-connections, and whether all at once.
fn roundings(args: &[&str]) -> [bool; 4] {
    let args = ["yas", "run"].iter().chain(args);
    let asked = options(Cli::try_parse_from(args).unwrap()).asked();
    [
        asked.f16_products,
        asked.fp8_products,
        asked.rounded_connections,
        asked.roundings == Roundings::Any,
    ]
}

/// yas rounds only where it is asked to: in every way by the option alone, and in one by that way's own option.
#[test]
fn roundings_are_asked_for() {
    assert_eq!(roundings(&[]), [false; 4]);
    assert_eq!(roundings(&["--with-scissors=none"]), [false; 4]);
    for all in ["--with-scissors", "--with-scissors=all"] {
        assert_eq!(roundings(&[all]), [true; 4]);
    }
    assert_eq!(roundings(&["--with-scissors", "model"]), [true; 4]);
    assert_eq!(roundings(&["--f16-products"]), [true, false, false, false]);
    assert_eq!(roundings(&["--fp8-products"]), [false, true, false, false]);
    assert_eq!(
        roundings(&["--rounded-connections"]),
        [false, false, true, false]
    );
    let wrong = Cli::try_parse_from(["yas", "run", "--with-scissors=f32"]).unwrap_err();
    assert_eq!(wrong.kind(), ErrorKind::InvalidValue);
}

proptest! {
    /// The ways that `--with-scissors` lists are allowed, in any order, and no others.
    #[test]
    fn the_roundings_listed_are_allowed(
        listed in prop::sample::subsequence(vec![(0, "f16"), (1, "fp8"), (2, "connections")], 1..=3).prop_shuffle(),
    ) {
        let names: Vec<_> = listed.iter().map(|(_, name)| *name).collect();
        let mut allowed = [false; 4];
        for (way, _) in listed {
            allowed[way] = true;
        }
        prop_assert_eq!(roundings(&[&format!("--with-scissors={}", names.join(","))]), allowed);
    }
}

/// The kernels written for one architecture alone run unless they are turned off, and multiply in FP8 only where that is
/// asked for.
#[test]
fn own_kernels_run_unless_turned_off() {
    let asked = |args: &[&str]| {
        let args = ["yas", "run"].iter().chain(args);
        let asked = options(Cli::try_parse_from(args).unwrap()).asked();
        let OwnKernels { ada, blackwell } = asked.own_kernels;
        [ada, blackwell, asked.fp8_products]
    };
    assert_eq!(asked(&[]), [true, true, false]);
    assert_eq!(asked(&["--no-ada"]), [false, true, false]);
    assert_eq!(asked(&["--no-blackwell"]), [true, false, false]);
    assert_eq!(asked(&["--with-scissors=fp8"]), [true, true, true]);
}

/// Keys and values are kept as the model does by default unless a precision is named.
#[test]
fn a_cache_precision_is_named() {
    let asked =
        |args: &[&str]| Cli::try_parse_from(args).map(|cli| options(cli).asked().cache_precision);
    assert_eq!(asked(&["yas", "run"]).unwrap(), None);
    let named = |name| asked(&["yas", "run", "--cache-precision", name]);
    assert_eq!(named("f16").unwrap(), Some(Precision::Halves));
    assert_eq!(named("q8").unwrap(), Some(Precision::Bytes));
    assert_eq!(named("q4").unwrap_err().kind(), ErrorKind::InvalidValue);
}

/// LoRAs are given by file, each with a scale or applied once, and several at a time.
#[test]
fn loras_are_files_with_scales() {
    let asked = |args: &[&str]| -> Vec<(String, f32)> {
        let loras = options(Cli::try_parse_from(args).unwrap()).asked().loras;
        let each = loras
            .iter()
            .map(|lora| (lora.path.display().to_string(), lora.scale));
        each.collect()
    };
    assert_eq!(asked(&["yas", "run"]), []);
    let two = [("a.gguf".to_owned(), 1.0), ("b.gguf".to_owned(), 0.5)];
    assert_eq!(asked(&["yas", "run", "--lora", "a.gguf,b.gguf:0.5"]), two);
    assert_eq!(
        asked(&["yas", "run", "--lora", "a.gguf", "--lora", "b.gguf:0.5"]),
        two
    );
}

/// Shared weights are named by where `share-weights` says they are.
#[cfg(feature = "share-weights")]
#[test]
fn shared_weights_are_named_by_their_path() {
    let args = ["yas", "run", "--shared-weights", "/proc/7/fd/3"];
    let asked = options(Cli::try_parse_from(args).unwrap()).asked();
    assert_eq!(asked.shared_weights, Some("/proc/7/fd/3".into()));
}
