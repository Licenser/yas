use super::fixture::placement;
use super::scale::NAMES;
use super::{
    Board, BytesPerSecond, ConversationCount, Conversations, GpuMemory, Heat, Measured,
    Milliseconds, PartsPerMillion, Placement, RECENT, Speed, Stretch, Telling, Took, UnixMillis,
    Wanted, field,
};
use crate::drafting::DraftTook;
use crate::experts::{Contents, ExpertId, Lanes, PlaceId, Planning};
use crate::gpu::{Bytes, Ordinal};
use crate::openai::FinishReason;
use crate::progress::ReadSpeed;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::time::{Duration, Instant};

/// A stretch of `tokens` tokens over `millis` milliseconds.
fn stretch(tokens: u32, millis: u32) -> Stretch {
    Stretch {
        tokens: TokenCount(tokens),
        time: Duration::from_millis(u64::from(millis)),
    }
}

/// An answer to a prompt of 12 tokens, 8 of them kept and 4 read in 2 s, that sampled 9 tokens
/// and went on from 8 of them in 2 s, 3 of them drafts of the 5 read ahead.
fn answer() -> Measured {
    Measured {
        prompt: TokenCount(12),
        kept: TokenCount(8),
        read: Some(stretch(4, 2000)),
        decode: Some(stretch(8, 2000)),
        finish: Some((FinishReason::Stop, TokenCount(9))),
        drafted: TokenCount(5),
        drafts_kept: TokenCount(3),
        sampling: Some(Duration::from_millis(2)),
        drafting: None,
    }
}

/// What `board` holds as the JSON the page reads, without its times and the host.
fn said(board: &Board) -> Value {
    let mut stats = serde_json::to_value(board.stats()).unwrap();
    let fields = stats.as_object_mut().unwrap();
    assert!(fields.remove("uptime_seconds").unwrap().is_u64());
    fields.remove("host").unwrap();
    for sample in fields["recent"].as_array_mut().unwrap() {
        let sample = sample.as_object_mut().unwrap();
        assert!(sample.remove("ended_unix_ms").unwrap().is_u64());
    }
    if let Some(sampling) = fields["sampling"].as_object_mut() {
        assert!(sampling.remove("age_seconds").unwrap().is_number());
    }
    stats
}

/// An answer is counted with its tokens, and its speeds are its tokens over their time; the page
/// reads all of it under these names.
#[test]
fn an_answer_is_counted_with_its_tokens_and_speeds() {
    let board = Board::new();
    board.asked();
    board.record(answer());
    let expected = json!({
        "answers": {"asked": 1, "finished": 1, "cut": 0, "turned_away": 0, "in_flight": 0},
        "tokens": {
            "prompt": 12,
            "kept": 8,
            "read": 4,
            "answer": 9,
            "decoded": 8,
            "drafted": 5,
            "drafts_kept": 3,
        },
        "prompt_tokens_per_second": 2.0,
        "decode_ms_per_token": 250.0,
        "decode_tokens_per_second": 4.0,
        "recent": [{
            "prompt": 12,
            "kept": 8,
            "read": 4,
            "answer": 9,
            "decoded": 8,
            "drafted": 5,
            "drafts_kept": 3,
            "prompt_tokens_per_second": 2.0,
            "decode_ms_per_token": 250.0,
            "decode_tokens_per_second": 4.0,
            "finish": "stop",
        }],
        "sampling": {"milliseconds": 2.0},
        "drafting": null,
        "gpus": [],
        "conversations": {
            "on_gpu": 0,
            "gpu_bytes": 0,
            "saved": 0,
            "host_bytes": 0,
            "host_room_bytes": 0,
        },
        "disk_reads": [],
        "lanes": null,
        "plan": null,
        "experts_version": 0,
        "placement": null,
    });
    assert_eq!(said(&board), expected);
}

/// The time to sample a token is that of the latest answer long enough to know it.
#[test]
fn the_time_to_sample_a_token_is_the_latest_known() {
    let board = Board::new();
    assert_eq!(said(&board)["sampling"], Value::Null);
    for (millis, told) in [(Some(2), 2.0), (None, 2.0), (Some(1), 1.0)] {
        let sampling = millis.map(Duration::from_millis);
        board.record(Measured {
            sampling,
            ..answer()
        });
        assert_eq!(said(&board)["sampling"], json!({"milliseconds": told}));
    }
}

/// What drafting takes is that timed last, whichever answer tells it last.
#[test]
fn the_time_to_draft_is_the_latest_timed() {
    let board = Board::new();
    let now = Instant::now();
    let drafting = |ms: f64, after: u64| {
        let took = |ms| Took {
            milliseconds: Milliseconds(ms),
            timed: now + Duration::from_secs(after),
        };
        Some(DraftTook {
            first: took(ms),
            further: took(ms / 4.0),
        })
    };
    let answers = [
        (drafting(4.0, 1), 4.0),
        (drafting(8.0, 0), 4.0),
        (None, 4.0),
        (drafting(2.0, 2), 2.0),
    ];
    for (drafting, told) in answers {
        board.record(Measured {
            drafting,
            ..answer()
        });
        let said = &said(&board)["drafting"];
        assert_eq!(said["first"]["milliseconds"], json!(told));
        assert_eq!(said["further"]["milliseconds"], json!(told / 4.0));
    }
}

/// An answer ends at the wall clock's time when the board records it.
#[test]
fn an_answer_ends_when_it_is_recorded() {
    let board = Board::new();
    let before = UnixMillis::now();
    board.record(answer());
    let after = UnixMillis::now();
    let stats = serde_json::to_value(board.stats()).unwrap();
    let ended = stats["recent"][0]["ended_unix_ms"].as_u64().unwrap();
    assert!((before.0..=after.0).contains(&ended), "{ended}");
    // In milliseconds: the same time in seconds lies far below.
    assert!(ended > 1_700_000_000_000, "{ended}");
}

/// An answer cut short has no finish, and the tokens the model went on from count as its own.
#[test]
fn an_answer_cut_short_counts_the_tokens_it_went_on_from() {
    let board = Board::new();
    board.record(Measured {
        finish: None,
        ..answer()
    });
    let stats = said(&board);
    assert_eq!(stats["answers"]["finished"], 0);
    assert_eq!(stats["answers"]["cut"], 1);
    assert_eq!(stats["tokens"]["answer"], 8);
    assert_eq!(stats["recent"][0]["answer"], 8);
    assert_eq!(stats["recent"][0]["finish"], Value::Null);
}

/// A job is in flight from when the queue takes it until its answer is recorded, finished or cut
/// short; a job the queue turned away is counted apart.
#[test]
fn a_job_is_in_flight_until_its_answer_is_recorded() {
    let board = Board::new();
    let counts = |board: &Board| {
        let answers = &said(board)["answers"];
        ["asked", "turned_away", "in_flight"].map(|name| answers[name].as_u64().unwrap())
    };
    for _ in 0..3 {
        board.asked();
    }
    board.turned_away();
    assert_eq!(counts(&board), [3, 1, 3]);
    board.record(answer());
    assert_eq!(counts(&board), [3, 1, 2]);
    board.record(Measured {
        finish: None,
        ..answer()
    });
    assert_eq!(counts(&board), [3, 1, 1]);
}

/// A stretch without tokens or without time has no speed, so that no figure divides by zero.
#[test]
fn a_stretch_without_tokens_or_time_has_no_speed() {
    let stretches = [
        (None, None),
        (Some(stretch(0, 0)), Some(stretch(0, 5))),
        (Some(stretch(3, 0)), Some(stretch(4, 0))),
    ];
    for (read, decode) in stretches {
        let board = Board::new();
        board.record(Measured {
            read,
            decode,
            ..answer()
        });
        let stats = said(&board);
        for speeds in [&stats, &stats["recent"][0]] {
            assert_eq!(speeds["prompt_tokens_per_second"], Value::Null);
            assert_eq!(speeds["decode_ms_per_token"], Value::Null);
            assert_eq!(speeds["decode_tokens_per_second"], Value::Null);
        }
    }
}

/// The GPUs' memory is what the board was told last.
#[test]
fn the_gpus_memory_is_what_was_told_last() {
    let board = Board::new();
    let gpu = |used| GpuMemory {
        ordinal: Ordinal(1),
        name: "a GPU".into(),
        used: Bytes(used),
        total: Bytes(8),
    };
    board.gpus(vec![gpu(3)]);
    board.gpus(vec![gpu(5)]);
    let expected = json!([{"ordinal": 1, "name": "a GPU", "used_bytes": 5, "total_bytes": 8}]);
    assert_eq!(said(&board)["gpus"], expected);
}

/// The board wants to be told of all it shows after the load, so that the first to look finds it,
/// and then only of what somebody has looked at and an answer has changed since, in either order.
#[test]
fn the_board_wants_what_is_looked_at_and_has_changed() {
    let board = Board::new();
    assert_eq!(board.wanted(), Some(Wanted::Memory));
    board.gpus(Vec::new());
    assert_eq!(board.wanted(), Some(Wanted::Experts));
    board.placement(placement());
    assert_eq!(board.wanted(), Some(Wanted::Lanes));
    board.lanes(Lanes::default());
    assert_eq!(board.wanted(), Some(Wanted::Plan));
    board.plan(None);
    assert_eq!(board.wanted(), None);

    board.record(answer());
    assert_eq!(board.wanted(), None, "an answer nobody looks at");
    let _ = board.experts(None);
    assert_eq!(board.wanted(), Some(Wanted::Experts));
    board.placement(placement());
    let _ = board.stats();
    assert_eq!(board.wanted(), Some(Wanted::Memory));
    board.gpus(Vec::new());
    assert_eq!(board.wanted(), Some(Wanted::Lanes));
    board.lanes(Lanes::default());
    assert_eq!(board.wanted(), Some(Wanted::Plan));
    board.plan(None);

    let (_, _) = (board.stats(), board.experts(None));
    assert_eq!(board.wanted(), None, "nothing has changed");
    board.record(answer());
    assert_eq!(board.wanted(), Some(Wanted::Memory));
}

/// The conversations' memory is what the board was told last, under the names the page reads.
#[test]
fn the_conversations_memory_is_what_was_told_last() {
    let board = Board::new();
    let held = |gpu| Conversations {
        on_gpu: ConversationCount(2),
        gpu: Bytes(gpu),
        saved: ConversationCount(1),
        host: Bytes(5),
        room: Bytes(9),
    };
    board.conversations(held(3));
    board.conversations(held(4));
    let expected = json!({
        "on_gpu": 2,
        "gpu_bytes": 4,
        "saved": 1,
        "host_bytes": 5,
        "host_room_bytes": 9,
    });
    assert_eq!(said(&board)["conversations"], expected);
}

/// The speeds of the load's reads are what the board was told, by the number of readers, each with its
/// age at the time of asking.
#[test]
fn the_loads_reads_are_what_was_told() {
    let board = Board::new();
    let read = |readers, bytes, age| ReadSpeed {
        readers,
        speed: Speed {
            bytes_per_second: BytesPerSecond(bytes),
            timed: (Instant::now().checked_sub(Duration::from_secs(age))).unwrap(),
        },
    };
    board.disk_reads(vec![read(1, 2e9, 0), read(8, 6e9, 90)]);
    let said = said(&board);
    let reads = said["disk_reads"].as_array().unwrap();
    assert_eq!(reads.len(), 2);
    for (read, (readers, bytes, age)) in reads.iter().zip([(1, 2e9, 0.0), (8, 6e9, 90.0)]) {
        assert_eq!(
            (&read["readers"], &read["bytes_per_second"]),
            (&json!(readers), &json!(bytes))
        );
        let told = read["age_seconds"].as_f64().unwrap();
        assert!((age..age + 5.0).contains(&told), "{told} for {age}");
    }
}

/// The lanes are what the board was told last, none before it was told.
#[test]
fn the_lanes_are_what_was_told_last() {
    let board = Board::new();
    assert_eq!(said(&board)["lanes"], Value::Null);
    board.lanes(Lanes::default());
    let expected = json!({
        "cards": [],
        "host": {
            "room_bytes": 0,
            "places": [],
            "reads_at_once": 0,
            "times_over": 2,
            "one_from_disk": null,
            "from_disk": [],
            "passes": [],
            "steps": [],
            "trip": null,
        },
        "begins": [],
        "layers": [],
        "heads": [],
        "mib_copied_adds": null,
        "mib_on_host_adds": null,
        "experts": [],
    });
    assert_eq!(said(&board)["lanes"], expected);
}

/// The plan is what the board was told last, none where the last answer's steps went by none.
#[test]
fn the_plan_is_what_was_told_last() {
    let board = Board::new();
    assert_eq!(said(&board)["plan"], Value::Null);
    board.plan(Some(Planning::default()));
    let expected = json!({"steps": 0, "plans": 0, "every_step": [], "once": [], "waits": []});
    assert_eq!(said(&board)["plan"], expected);
    board.plan(None);
    assert_eq!(said(&board)["plan"], Value::Null);
}

/// A memory figure is read from its line of a `/proc` file, in bytes; a file without the line,
/// or with the figure in another form, gives none.
#[test]
fn a_memory_figure_is_read_from_its_line() {
    let status = "Name:\tyas\nVmHWM:\t     200 kB\nVmRSS:\t  123456 kB\nRssAnon:\t       5 kB\n";
    assert_eq!(field(status, "VmRSS"), Some(Bytes(123_456 << 10)));
    assert_eq!(field(status, "VmHWM"), Some(Bytes(200 << 10)));
    let meminfo = "MemTotal:       193000000 kB\nMemFree:        1000 kB\n";
    assert_eq!(field(meminfo, "MemTotal"), Some(Bytes(193_000_000 << 10)));
    assert_eq!(field(status, "Rss"), None);
    assert_eq!(field(status, "VmSwap"), None);
    assert_eq!(field("VmRSS:\t12 MB\n", "VmRSS"), None);
    assert_eq!(field("VmRSS:\tmany kB\n", "VmRSS"), None);
}

/// The host tells the memory the process holds, which is some of all it has.
#[test]
fn the_host_tells_the_memory_the_process_holds() {
    let stats = serde_json::to_value(Board::new().stats()).unwrap();
    let resident = stats["host"]["resident_bytes"].as_u64().unwrap();
    let total = stats["host"]["total_bytes"].as_u64().unwrap();
    assert!(0 < resident && resident <= total, "{resident} of {total}");
}

/// The experts of each layer lie in the section of the fastest place that holds them, the hottest by
/// the placing profile first: the cards, in their order, and the host's memory.
/// A section tells its place's kind and name, its experts, the copies beside them, the bytes of both and
/// the share of a layer's picks the experts take, a card's also what lies in its slots and in memory lent to it, and
/// a row which of its experts lie in such memory, all under these names.
#[test]
fn experts_lie_in_their_places_sections_hottest_first() {
    let told = placement().experts(Telling(7), None);
    let expected = json!({
        "version": 7,
        "heat": "profile",
        "heats": ["profile", "session", "steps", "passes"],
        "scale": NAMES,
        "places": [
            {"kind": "card", "name": "GPU 3", "experts": 4, "copies": 0, "bytes": 40, "share_ppm": 325_000,
             "fixed": {"slots": 3, "bytes": 36, "experts": 3}, "lent": {"experts": 1, "bytes": 10}},
            {"kind": "card", "name": "GPU 0", "experts": 1, "copies": 0, "bytes": 10, "share_ppm": 200_000,
             "fixed": {"slots": 2, "bytes": 24, "experts": 1}, "lent": {"experts": 0, "bytes": 0}},
            {"kind": "memory", "name": "Host", "experts": 3, "copies": 2, "bytes": 50, "share_ppm": 475_000},
            {"kind": "disk", "name": "Disk", "experts": 0, "copies": 0, "bytes": 0, "share_ppm": 0},
        ],
        "layers": [
            [
                {"experts": [2, 0], "shares_ppm": [300_000, 100_000], "steps": [4, 3], "share_ppm": 400_000, "lent": [0]},
                {"experts": [3], "shares_ppm": [400_000], "steps": [4], "share_ppm": 400_000, "lent": []},
                {"experts": [1], "shares_ppm": [200_000], "steps": [3], "share_ppm": 200_000, "lent": []},
                {"experts": [], "shares_ppm": [], "steps": [], "share_ppm": 0, "lent": []},
            ],
            [
                {"experts": [0, 3], "shares_ppm": [250_000, 0], "steps": [4, 0], "share_ppm": 250_000, "lent": []},
                {"experts": [], "shares_ppm": [], "steps": [], "share_ppm": 0, "lent": []},
                {"experts": [2, 1], "shares_ppm": [500_000, 250_000], "steps": [4, 4], "share_ppm": 750_000, "lent": []},
                {"experts": [], "shares_ppm": [], "steps": [], "share_ppm": 0, "lent": []},
            ],
        ],
    });
    assert_eq!(serde_json::to_value(told).unwrap(), expected);
}

/// By the session's heat the experts are ordered by their picks since the load, those as hot by
/// their ids, and a section's share is that of the layers that have picks.
#[test]
fn the_sessions_heat_orders_experts_by_their_picks_since_the_load() {
    let told = serde_json::to_value(placement().experts(Telling(1), Some(Heat::Session))).unwrap();
    assert_eq!(told["heat"], "session");
    let shares: Vec<&Value> = (told["places"].as_array().unwrap().iter())
        .map(|section| &section["share_ppm"])
        .collect();
    assert_eq!(shares, [1_000_000, 0, 0, 0]);
    let first = json!({"experts": [2, 0], "shares_ppm": [1_000_000, 0], "steps": [5, 0], "share_ppm": 1_000_000, "lent": [0]});
    assert_eq!(told["layers"][0][0], first);
    assert_eq!(told["layers"][1][2]["experts"], json!([1, 2]));
}

/// By the heat of steps or of longer passes the experts are ordered by their picks in those alone,
/// with or without a profile.
#[test]
fn the_heats_of_steps_and_passes_order_experts_by_their_own_picks() {
    let mut placement = placement();
    placement.passes = vec![vec![0.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.25, 0.75]];
    for profile in [true, false] {
        if !profile {
            placement.profile = None;
        }
        let told = |heat| serde_json::to_value(placement.experts(Telling(1), Some(heat))).unwrap();
        let steps = told(Heat::Steps);
        assert_eq!(steps["heat"], "steps");
        assert_eq!(steps["layers"][0][0]["experts"], json!([2, 0]));
        let passes = told(Heat::Passes);
        assert_eq!(passes["heat"], "passes");
        assert_eq!(passes["layers"][1][0]["experts"], json!([3, 0]));
        assert_eq!(passes["layers"][1][0]["shares_ppm"], json!([750_000, 0]));
    }
}

/// A model that no profile places tells the session's heat alone, whichever is asked for, and
/// one on the host has the host's section alone.
#[test]
fn a_model_without_a_profile_tells_the_sessions_heat() {
    let bare = Placement {
        cards: Vec::new(),
        places: vec![vec![PlaceId(0); 3]],
        contents: vec![
            Contents {
                bytes: Bytes(60),
                ..Contents::default()
            },
            Contents::default(),
        ],
        lent: vec![vec![false; 3]],
        profile: None,
        session: vec![vec![0.5, 0.0, 0.5]],
        steps: vec![vec![0.0; 3]],
        passes: vec![vec![0.0; 3]],
    };
    for asked in [None, Some(Heat::Profile), Some(Heat::Session)] {
        let told = serde_json::to_value(bare.experts(Telling(1), asked)).unwrap();
        assert_eq!(told["heat"], "session", "{asked:?}");
        assert_eq!(
            told["heats"],
            json!(["session", "steps", "passes"]),
            "{asked:?}"
        );
        let host = json!([
            {"kind": "memory", "name": "Host", "experts": 3, "copies": 0, "bytes": 60, "share_ppm": 1_000_000},
            {"kind": "disk", "name": "Disk", "experts": 0, "copies": 0, "bytes": 0, "share_ppm": 0},
        ]);
        assert_eq!(told["places"], host, "{asked:?}");
        assert_eq!(
            told["layers"][0][0]["experts"],
            json!([0, 2, 1]),
            "{asked:?}"
        );
    }
}

/// A disk place is not folded into the host: its experts and bytes are their own section and summary.
#[test]
fn experts_on_disk_are_not_counted_as_host_memory() {
    let mut placed = placement();
    placed.places[0][1] = PlaceId(3);
    placed.contents[2].bytes = Bytes(40);
    placed.contents[3].bytes = Bytes(8);
    let told = serde_json::to_value(placed.experts(Telling(1), None)).unwrap();
    let disk = &told["places"][3];
    assert_eq!(disk["kind"], "disk");
    assert_eq!(disk["experts"], 1);
    assert_eq!(disk["bytes"], 8);
    assert_eq!(told["places"][2]["experts"], 2);
    let board = Board::new();
    board.placement(placed);
    let summary = said(&board)["placement"].clone();
    assert_eq!(
        summary["disk"],
        json!({"experts": 1, "copies": 0, "bytes": 8})
    );
    assert_eq!(
        summary["memory"],
        json!({"experts": 2, "copies": 2, "bytes": 40})
    );
    assert_eq!(
        summary["gpus"][0],
        json!({"ordinal": 3, "experts": 4, "copies": 0, "bytes": 40})
    );
}

/// The board gives the experts it was told last, and counts its tellings for the stats, by
/// which the page knows when to ask for the experts anew; before the first it has none.
#[test]
fn the_board_gives_the_experts_it_was_told_last() {
    let board = Board::new();
    let untold = json!({"version": 0, "heat": "session", "heats": [], "scale": NAMES, "places": [], "layers": []});
    assert_eq!(serde_json::to_value(board.experts(None)).unwrap(), untold);
    assert_eq!(said(&board)["experts_version"], 0);
    let later = Placement {
        places: vec![vec![PlaceId(2); 4]; 2],
        ..placement()
    };
    board.placement(placement());
    board.placement(later.clone());
    assert_eq!(said(&board)["experts_version"], 2);
    assert_eq!(board.experts(None), later.experts(Telling(2), None));
}

/// Layers of as many experts on up to four cards, the host and the disk, each expert with a place and its
/// picks by a profile, in the session, in its steps and in its longer passes, a layer's picks given
/// as its experts' shares of them.
fn placements() -> impl Strategy<Value = Placement> {
    type Lying = (PlaceId, u32, u32, u32, u32, bool);
    let shares = |picks: &Vec<Lying>, of: fn(&Lying) -> u32| {
        let total: f64 = picks.iter().map(|expert| f64::from(of(expert))).sum();
        let share = |expert| {
            if total > 0.0 {
                f64::from(of(expert)) / total
            } else {
                0.0
            }
        };
        picks.iter().map(share).collect::<Vec<f64>>()
    };
    // Few values of picks, so experts are often as hot as others, and layers without picks.
    let picks = || 0..4u32;
    let lying = move |cards| {
        (
            (0..=cards + 1).prop_map(PlaceId),
            picks(),
            picks(),
            picks(),
            picks(),
            any::<bool>(),
        )
    };
    let layer = move |cards, experts| vec(lying(cards), experts);
    (0..5usize, 1..12usize)
        .prop_flat_map(move |(cards, experts)| (Just(cards), vec(layer(cards, experts), 1..5)))
        .prop_map(move |(cards, layers)| Placement {
            cards: (0..cards).rev().map(Ordinal).collect(),
            places: (layers.iter())
                .map(|layer| layer.iter().map(|expert| expert.0).collect())
                .collect(),
            contents: vec![Contents::default(); cards + 2],
            lent: (layers.iter())
                .map(|layer| layer.iter().map(|expert| expert.5).collect())
                .collect(),
            profile: Some(layers.iter().map(|layer| shares(layer, |e| e.1)).collect()),
            session: layers.iter().map(|layer| shares(layer, |e| e.2)).collect(),
            steps: layers.iter().map(|layer| shares(layer, |e| e.3)).collect(),
            passes: layers.iter().map(|layer| shares(layer, |e| e.4)).collect(),
        })
}

proptest! {
    /// The page draws the rows as they are given, so whatever the placement and the heat, every
    /// expert of a layer lies once in the row of its place's section, a row goes from its hottest
    /// expert down, and the sections count the experts and share out the picks between them.
    #[test]
    fn every_expert_lies_once_in_its_places_section(
        placement in placements(),
        heat in prop_oneof![
            Just(Heat::Profile),
            Just(Heat::Session),
            Just(Heat::Steps),
            Just(Heat::Passes),
        ],
    ) {
        let told = placement.experts(Telling(1), Some(heat));
        prop_assert_eq!(told.heat, heat);
        let sections = placement.cards.len() + 2;
        let shares = match heat {
            Heat::Profile => placement.profile.as_ref().unwrap(),
            Heat::Session => &placement.session,
            Heat::Steps => &placement.steps,
            Heat::Passes => &placement.passes,
        };
        let mut counts = vec![0; sections];
        let mut picked = 0;
        let layers = told.layers.iter().zip(&placement.places).zip(&placement.lent);
        for (((rows, places), lent), shares) in layers.zip(shares) {
            prop_assert_eq!(rows.len(), sections);
            let mut seen = vec![0; places.len()];
            let mut sum = 0;
            for ((row, place), count) in rows.iter().zip((0..).map(PlaceId)).zip(&mut counts) {
                prop_assert_eq!(row.experts.len(), row.shares.len());
                let on_loan = row.experts.iter().filter(|id| lent[id.0]);
                prop_assert!(on_loan.eq(&row.lent));
                *count += row.experts.len();
                for (id, share) in row.experts.iter().zip(&row.shares) {
                    seen[id.0] += 1;
                    prop_assert_eq!(places[id.0], place);
                    prop_assert_eq!(*share, PartsPerMillion::of(shares[id.0]));
                }
                let rank = |id: &ExpertId| (Reverse(shares[id.0]), id.0);
                let hotter = |pair: &[(&ExpertId, &PartsPerMillion)]| {
                    rank(pair[0].0) < rank(pair[1].0)
                };
                let cells: Vec<_> = row.experts.iter().zip(&row.shares).collect();
                prop_assert!(cells.windows(2).all(hotter), "{:?}", row);
                let exact: u32 = row.shares.iter().map(|share| share.0).sum();
                prop_assert!(row.share.0.abs_diff(exact) <= u32::try_from(places.len()).unwrap());
                sum += row.share.0;
            }
            prop_assert_eq!(seen, vec![1; places.len()]);
            let whole = shares.iter().any(|share| *share > 0.0);
            picked += usize::from(whole);
            let near = if whole { 1_000_000 } else { 0 };
            prop_assert!(sum.abs_diff(near) <= 5, "a layer's sections share {sum}");
        }
        let held: Vec<usize> = told.places.iter().map(|section| section.experts.0).collect();
        prop_assert_eq!(held, counts);
        let shared: u32 = told.places.iter().map(|section| section.share.0).sum();
        let near = if picked > 0 { 1_000_000 } else { 0 };
        prop_assert!(shared.abs_diff(near) <= 5, "the sections share {shared}");
    }

    /// The speeds over all answers are all their tokens over all their time, so an answer of
    /// many tokens weighs more than a short one: a mean of the answers' speeds would let a
    /// two-token answer count as much as one of a thousand.
    #[test]
    fn speeds_over_all_answers_are_all_tokens_over_all_time(
        answers in vec((1..5000u32, 1..60_000u32, 1..2000u32, 1..60_000u32), 1..40),
    ) {
        let board = Board::new();
        let (mut read, mut reading, mut decoded, mut decoding) = (0.0, 0.0, 0.0, 0.0);
        for &(tokens, millis, went_on, took) in &answers {
            board.record(Measured {
                read: Some(stretch(tokens, millis)),
                decode: Some(stretch(went_on, took)),
                ..answer()
            });
            read += f64::from(tokens);
            reading += f64::from(millis) / 1e3;
            decoded += f64::from(went_on);
            decoding += f64::from(took) / 1e3;
        }
        let stats = said(&board);
        let expected = [
            ("prompt_tokens_per_second", read / reading),
            ("decode_ms_per_token", decoding * 1e3 / decoded),
            ("decode_tokens_per_second", decoded / decoding),
        ];
        for (name, expected) in expected {
            let told = stats[name].as_f64().unwrap();
            prop_assert!((told - expected).abs() <= expected * 1e-9, "{name}: {told}");
        }
    }

    /// The board keeps the latest answers one by one, oldest first, and counts every answer:
    /// what it holds stays bounded however long the server runs, and its counts stay whole.
    #[test]
    fn the_latest_answers_are_kept_in_order(count in 0..3 * RECENT) {
        let board = Board::new();
        for prompt in 0..count {
            let prompt = TokenCount(u32::try_from(prompt).unwrap());
            board.record(Measured { prompt, ..answer() });
        }
        let stats = said(&board);
        let kept: Vec<u64> = (stats["recent"].as_array().unwrap().iter())
            .map(|sample| sample["prompt"].as_u64().unwrap())
            .collect();
        let latest: Vec<u64> = (count.saturating_sub(RECENT)..count)
            .map(|prompt| u64::try_from(prompt).unwrap())
            .collect();
        prop_assert_eq!(kept, latest);
        let all = u64::try_from(count).unwrap();
        prop_assert_eq!(stats["answers"]["finished"].as_u64(), Some(all));
        prop_assert_eq!(stats["tokens"]["answer"].as_u64(), Some(all * 9));
    }
}
