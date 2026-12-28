use super::{Discovered, Unused, discover, files, name_of, with_drafter, with_encoder};
use crate::catalog::Catalogs;
use crate::catalog::tests::catalogs;
use crate::installed::{Entry, Family, Installed, LoraEntry, ModelName};
use crate::model::load::tests::split;
use crate::model_files::ModelFiles;
use crate::model_files::fixture::{model, parts};
use crate::vision::fixture::tiny_for;
use crate::{lora, nemochonk, qwen4};
use proptest::prelude::*;
use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::slice;
use tempfile::TempDir;

/// A folder of models, and what is installed of them.
struct Place {
    dir: TempDir,
    installed: Installed,
}

impl Place {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let installed = Installed(dir.path().join(".data"));
        Self { dir, installed }
    }

    /// The path `name` here, in folders that are there.
    fn path(&self, name: &str) -> PathBuf {
        let path = self.dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        path
    }

    fn write(&self, name: &str, files: &ModelFiles) {
        fs::copy(files.paths().next().unwrap(), self.path(name)).unwrap();
    }

    /// A catalog of one model, its drafter and its tables, each the file here that is given for it.
    fn catalog(&self, files: [&str; 3]) -> String {
        let [model, drafter, tables] = files.map(|file| {
            let bytes = fs::metadata(self.path(file)).unwrap().len();
            let (commit, sum) = ("0a".repeat(20), "0b".repeat(32));
            format!(
                "made-by = \"me\"\nrepo = \"me/m\"\ncommit = \"{commit}\"\n\
                 files = [{{ path = \"{file}\", bytes = {bytes}, sha256 = \"{sum}\" }}]\n"
            )
        });
        format!(
            "[m]\nname = \"M\"\ntrained-by = \"M\"\nlicense = \"MIT\"\ncontext = 8\n\
             [m.model.small]\nname = \"S\"\nyas = {{ min = \"0.2.0\", tested = \"0.3.0\" }}\n\
             drafter = \"d\"\ntables = \"t\"\n{model}[m.drafter.d]\nname = \"D\"\n{drafter}\
             [m.tables.t]\nname = \"T\"\n{tables}"
        )
    }

    /// What is found in the folder `name` here, by the names of the models and of their drafters' files.
    fn drafters(&self, name: &str) -> Vec<(String, Option<OsString>)> {
        let none = Catalogs::default();
        let found = discover(&self.path(name), &self.installed, &none).unwrap();
        let drafter = |entry: Entry| Some(entry.drafter?.file_name()?.to_owned());
        let models = found.models.into_iter();
        let models = models.map(|model| (model.name.to_string(), drafter(model.entry)));
        models.collect()
    }

    /// What is found here with no catalog.
    fn found(&self) -> (Vec<String>, Vec<String>) {
        self.found_by(&Catalogs::default())
    }

    /// What is found here: each model as its name, file, drafter, tables and image encoder, and each other file with
    /// why.
    fn found_by(&self, catalogs: &Catalogs) -> (Vec<String>, Vec<String>) {
        let found = discover(self.dir.path(), &self.installed, catalogs).unwrap();
        let within = |path: &Path| {
            let path = path.strip_prefix(self.dir.path()).unwrap();
            path.display().to_string()
        };
        let Discovered { models, unused, .. } = found;
        let models = models.into_iter().map(|model| {
            let (entry, itself) = (model.entry, model.itself);
            let files = [entry.model]
                .into_iter()
                .chain(entry.drafter)
                .chain(entry.tables)
                .chain(entry.mmproj);
            let itself = itself.then(|| "itself".to_owned());
            let files: Vec<_> = files.map(|path| within(&path)).chain(itself).collect();
            format!("{}: {}", model.name, files.join(" + "))
        });
        let unused = unused.into_iter().map(|(path, why)| match why {
            Unused::Load(_) => format!("{}: unread", within(&path)),
            Unused::Lack(_) => format!("{}: lacks", within(&path)),
            why => format!("{}: {why}", within(&path)),
        });
        (models.collect(), unused.collect())
    }
}

/// A tiny Qwen4 without its next-token layer, that layer, and its table by itself.
fn qwen4() -> [ModelFiles; 3] {
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let [trunk, layer] = split(&whole);
    let (_, mut tensors) = parts(&whole);
    tensors.retain(|tensor| tensor.name == qwen4::model::TABLE);
    [trunk, layer, model(&[], &tensors)]
}

/// A file is known by what it holds: a model of any name is found, and what is none is left out with the reason.
#[test]
fn files_are_known_by_what_they_hold() {
    let place = Place::new();
    let [trunk, ..] = qwen4();
    let [_, others] = split(&nemochonk::fixture::LEVELLED_LOGIT);
    place.write("models/Some Model (v2).weights", &trunk);
    place.write("loose/mtp.gguf", &others);
    let lora = lora::fixture::settings("qwen4exp", None);
    place.write("lora.gguf", &model(&lora, &[]));
    place.write("eyes.gguf", &tiny_for(256));
    place.write("vision.gguf", &model(&[], &[]));
    fs::write(place.path("notes.gguf"), "no model").unwrap();
    place.write(".hidden/m.gguf", &trunk);
    let (models, unused) = place.found();
    assert_eq!(models, ["Some-Model--v2-: models/Some Model (v2).weights"]);
    let why = [
        "eyes.gguf: an image encoder that no model here was given, which `--mmproj` takes",
        "loose/mtp.gguf: a drafter that no model here was given, which `--drafter` takes",
        "lora.gguf: a LoRA, which `yas add <name> --lora <file> --for <family>` installs",
        "vision.gguf: unread",
    ];
    assert_eq!(unused, why);
}

/// A model gets the closest drafter that fits it, from its own folder, one around it or one within it.
#[test]
fn a_model_gets_the_drafter_beside_it() {
    let place = Place::new();
    let [trunk, layer, _] = qwen4();
    let [other, others] = split(&nemochonk::fixture::LEVELLED_LOGIT);
    place.write("a/q.gguf", &trunk);
    place.write("a/MTP/far.gguf", &layer);
    place.write("b/IQ2/n.gguf", &other);
    place.write("b/IQ2/of-qwen4.gguf", &layer);
    place.write("b/fits.gguf", &others);
    let (models, unused) = place.found();
    let want = [
        "q: a/q.gguf + a/MTP/far.gguf",
        "n: b/IQ2/n.gguf + b/fits.gguf",
    ];
    let sorted = |mut texts: Vec<String>| {
        texts.sort();
        texts
    };
    assert_eq!(sorted(models), sorted(want.map(String::from).into()));
    assert_eq!(unused.len(), 1, "{unused:?}");
    place.write("a/MTP/as-far.gguf", &layer);
    let (models, _) = place.found();
    assert!(models.contains(&"q: a/q.gguf".into()), "{models:?}");
}

/// Where no drafter around a model fits it, it gets the closest one from elsewhere that does, first of those a catalog
/// has, unless several are as good.
#[test]
fn a_model_gets_a_drafter_from_elsewhere() {
    let place = Place::new();
    let [trunk, layer, table] = qwen4();
    place.write("a/b/q.gguf", &trunk);
    place.write("a/b/t.gguf", &table);
    let found = |catalogs: &Catalogs| place.found_by(catalogs).0;
    let none = Catalogs::default();
    place.write("far/one/d.gguf", &layer);
    assert_eq!(found(&none), ["q: a/b/q.gguf + far/one/d.gguf"]);
    place.write("far/two/d.gguf", &layer);
    assert_eq!(found(&none), ["q: a/b/q.gguf"]);
    let [other, _] = split(&nemochonk::fixture::LEVELLED_LOGIT);
    place.write("known/n.gguf", &other);
    place.write("far/far/two/known.gguf", &layer);
    let text = place.catalog(["known/n.gguf", "far/far/two/known.gguf", "a/b/t.gguf"]);
    let known = found(&catalogs(&[(None, &text)]));
    assert!(
        known.contains(&"q: a/b/q.gguf + far/far/two/known.gguf".into()),
        "{known:?}"
    );
    place.write("a/c/d.gguf", &layer);
    assert!(found(&none).contains(&"q: a/b/q.gguf + a/c/d.gguf".into()));
}

/// A model with a next-token layer of its own drafts with that, unless a drafter around it fits it.
#[test]
fn a_model_drafts_by_itself_without_a_drafter_beside_it() {
    let place = Place::new();
    let [_, layer, _] = qwen4();
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    place.write("a/q.gguf", &whole);
    assert_eq!(place.found().0, ["q: a/q.gguf + itself"]);
    place.write("far/d.gguf", &layer);
    assert_eq!(place.found().0, ["q: a/q.gguf + itself"]);
    place.write("a/d.gguf", &layer);
    assert_eq!(place.found().0, ["q: a/q.gguf + a/d.gguf"]);
    place.write("a/e.gguf", &layer);
    assert_eq!(place.found().0, ["q: a/q.gguf + itself"], "as good");
}

/// A model that a catalog has without a drafter drafts with its own layer, whatever drafter is around it.
#[test]
fn a_model_of_a_catalog_drafts_by_itself_as_there() {
    let place = Place::new();
    let [_, layer, table] = qwen4();
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let (settings, mut tensors) = parts(&whole);
    tensors.retain(|tensor| tensor.name != qwen4::model::TABLE);
    place.write("a/q.gguf", &model(&settings, &tensors));
    place.write("a/d.gguf", &layer);
    place.write("a/t.gguf", &table);
    let text = place.catalog(["a/q.gguf", "a/d.gguf", "a/t.gguf"]);
    let found = |text: &str| place.found_by(&catalogs(&[(None, text)])).0;
    assert_eq!(found(&text), ["m.small: a/q.gguf + a/d.gguf + a/t.gguf"]);
    let without = text.replace("drafter = \"d\"\n", "");
    assert_eq!(found(&without), ["m.small: a/q.gguf + a/t.gguf + itself"]);
}

/// An installed model that drafts with its own layer stays as it is, whatever drafter is around it.
#[test]
fn an_installed_model_that_drafts_by_itself_stays() {
    let place = Place::new();
    let [_, layer, _] = qwen4();
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    place.write("a/q.gguf", &whole);
    place.write("a/d.gguf", &layer);
    let entry = Entry {
        model: place.path("a/q.gguf"),
        ..Entry::default()
    };
    place.installed.add(&"q".parse().unwrap(), entry).unwrap();
    let none = Catalogs::default();
    let found = discover(place.dir.path(), &place.installed, &none).unwrap();
    assert!(found.completed.is_empty() && found.there.len() == 1);
}

/// An installed model that nothing drafts for gets what does, by the path it has; one that has a drafter keeps it, and
/// one that is installed with a drafter too is left without.
#[test]
fn an_installed_model_gets_a_drafter() {
    let place = Place::new();
    let [trunk, layer, _] = qwen4();
    place.write("a/q.gguf", &trunk);
    symlink(place.path("a"), place.path("link")).unwrap();
    let entry = Entry {
        model: place.path("link/q.gguf"),
        ..Entry::default()
    };
    let install = |name: &str, entry: Entry| {
        place.installed.add(&name.parse().unwrap(), entry).unwrap();
    };
    let none = Catalogs::default();
    let found = || discover(place.dir.path(), &place.installed, &none).unwrap();
    install("bare", entry.clone());
    assert!(found().completed.is_empty() && found().there.len() == 1);

    place.write("a/d.gguf", &layer);
    let drafting = with_drafter(&entry, &place.path("a/d.gguf"));
    let gets = found();
    assert_eq!(
        gets.completed,
        [("bare".parse().unwrap(), drafting.clone())]
    );
    assert!(gets.models.is_empty() && gets.there.is_empty() && gets.unused.is_empty());

    install("drafting", drafting);
    let keeps = found();
    assert!(keeps.completed.is_empty() && keeps.there.len() == 2);
}

/// A model that can be shown pictures gets the closest image encoder for rows of its width around it, or one from
/// elsewhere that a catalog has; of several that are as good it gets none. What it drafts with has no part in that.
#[test]
fn a_model_gets_the_image_encoder_that_fits_it() {
    let place = Place::new();
    let [trunk, ..] = qwen4();
    place.write("a/q.gguf", &qwen4::fixture::seeing(&trunk));
    place.write("a/n.gguf", &split(&nemochonk::fixture::LEVELLED_LOGIT)[0]);
    place.write("a/narrow.gguf", &tiny_for(128));
    place.write("far/known.gguf", &tiny_for(256));
    let found = |catalogs: &Catalogs| {
        let (models, unused) = place.found_by(catalogs);
        let its = models.into_iter().find(|told| told.contains("a/q.gguf"));
        (its.unwrap(), unused.len())
    };
    let none = Catalogs::default();
    assert_eq!(found(&none), ("q: a/q.gguf".into(), 2));
    let text = place.catalog(["a/n.gguf", "far/known.gguf", "far/known.gguf"]);
    let known = catalogs(&[(None, &text)]);
    assert_eq!(found(&known), ("q: a/q.gguf + far/known.gguf".into(), 1));
    place.write("a/vision/i.gguf", &tiny_for(256));
    let near = "q: a/q.gguf + a/vision/i.gguf".to_owned();
    assert_eq!(found(&none), (near.clone(), 2));
    place.write("a/vision/as-far.gguf", &tiny_for(256));
    assert_eq!(found(&none), ("q: a/q.gguf".into(), 4));
    place.write("a/i.gguf", &tiny_for(256));
    assert_eq!(found(&none), ("q: a/q.gguf + a/i.gguf".into(), 4));
}

/// An installed model that lacks an image encoder gets one, also where it is to have no drafter.
#[test]
fn an_installed_model_gets_an_image_encoder() {
    let place = Place::new();
    let [trunk, layer, _] = qwen4();
    place.write("a/q.gguf", &qwen4::fixture::seeing(&trunk));
    place.write("a/d.gguf", &layer);
    place.write("a/i.gguf", &tiny_for(256));
    let bare = Entry {
        model: place.path("a/q.gguf"),
        ..Entry::default()
    };
    let drafting = with_drafter(&bare, &place.path("a/d.gguf"));
    let entries = [("bare", bare), ("drafting", drafting)];
    let encoder = place.path("a/i.gguf");
    let given = entries.map(|(name, entry)| {
        let name: ModelName = name.parse().unwrap();
        place.installed.add(&name, entry.clone()).unwrap();
        (name, with_encoder(&entry, &encoder))
    });
    let none = Catalogs::default();
    let found = discover(place.dir.path(), &place.installed, &none).unwrap();
    assert_eq!(found.completed, given);
    assert!(found.unused.is_empty());
}

/// A model that no catalog has gets the family whose shape it has, also once it is installed, unless it has one or a
/// LoRA of that family does not fit it.
#[test]
fn a_model_gets_the_family_of_its_shape() {
    let place = Place::new();
    let [trunk, ..] = qwen4();
    place.write("q.gguf", &trunk);
    for file in ["known.gguf", "d.gguf", "t.gguf"] {
        fs::write(place.path(&format!(".else/{file}")), "").unwrap();
    }
    let text = place.catalog([".else/known.gguf", ".else/d.gguf", ".else/t.gguf"]);
    let size = |key: &str| trunk.metadata().u64(&format!("qwen4exp.{key}")).unwrap();
    let (width, experts) = (size("embedding_length"), size("expert_count"));
    let shape = format!(
        "context = 8\nshape = {{ architecture = \"qwen4exp\", width = {width}, experts = {experts} }}\n"
    );
    let catalogs = catalogs(&[(None, &text.replace("context = 8\n", &shape))]);
    let found = || discover(place.dir.path(), &place.installed, &catalogs).unwrap();
    let family = |text: &str| Some(text.parse::<Family>().unwrap());
    assert_eq!(found().models[0].entry.family, family("M"));

    let entry = |family: Option<Family>| Entry {
        model: place.path("q.gguf"),
        family,
        ..Entry::default()
    };
    let name = "q".parse().unwrap();
    let install = |its| place.installed.add(&name, entry(its)).unwrap();
    install(family("mine"));
    assert!(found().joined.is_empty() && found().there.len() == 1);
    place.installed.remove(&name).unwrap();
    install(None);
    let joins = found();
    assert_eq!(joins.joined, [(name, entry(family("M")))]);
    assert_eq!(joins.there, []);

    let other = lora::fixture::settings("nemochonk", None);
    let unfit = lora::fixture::source(&other, &[], 1.0);
    let lora = LoraEntry {
        lora: unfit.path,
        scale: unfit.scale,
        family: "M".parse().unwrap(),
    };
    place
        .installed
        .add_lora(&"l".parse().unwrap(), lora)
        .unwrap();
    assert!(found().joined.is_empty() && found().there.len() == 1);
}

/// A model has the same drafter whether its own folder is looked through or one around it.
#[test]
fn a_drafter_is_found_from_any_folder() {
    let place = Place::new();
    let [trunk, layer, _] = qwen4();
    place.write("all/within/q.gguf", &trunk);
    place.write("all/within/MTP/d.gguf", &layer);
    place.write("all/above/IQ2/n.gguf", &trunk);
    place.write("all/above/d.gguf", &layer);
    for (folder, name) in [("all/within", "q"), ("all/above", "n")] {
        let want = (name.to_owned(), Some("d.gguf".into()));
        assert_eq!(place.drafters(folder), slice::from_ref(&want));
        assert!(place.drafters("all").contains(&want), "{folder}");
    }
}

/// A model without its table gets it from the closest folder that has it, and is left out where none does.
#[test]
fn a_model_gets_the_tables_it_lacks() {
    let place = Place::new();
    let [trunk, _, table] = qwen4();
    let (settings, mut tensors) = parts(&trunk);
    tensors.retain(|tensor| tensor.name != qwen4::model::TABLE);
    place.write("a/bare.gguf", &model(&settings, &tensors));
    assert_eq!(place.found(), (vec![], vec!["a/bare.gguf: lacks".into()]));
    place.write("tables/t.gguf", &table);
    let (models, _) = place.found();
    assert_eq!(models, ["bare: a/bare.gguf + tables/t.gguf"]);
}

/// A model that a catalog has goes by its name there, and gets the drafter and tables it names there, however far.
#[test]
fn a_model_of_a_catalog_is_as_told_there() {
    let place = Place::new();
    let [trunk, layer, table] = qwen4();
    let (settings, mut tensors) = parts(&trunk);
    tensors.retain(|tensor| tensor.name != qwen4::model::TABLE);
    place.write("a/q.gguf", &model(&settings, &tensors));
    place.write("a/near.gguf", &table);
    place.write("b/d.gguf", &layer);
    place.write("c/t.gguf", &table);
    let text = place.catalog(["a/q.gguf", "b/d.gguf", "c/t.gguf"]);
    let (models, _) = place.found_by(&catalogs(&[(None, &text)]));
    assert_eq!(models, ["m.small: a/q.gguf + b/d.gguf + c/t.gguf"]);
}

/// A later part of a split is told of where the first one is missing.
#[test]
fn a_part_without_its_first_is_told_of() {
    let place = Place::new();
    let [trunk, ..] = qwen4();
    place.write("m-00002-of-00002.gguf", &trunk);
    let why = "m-00002-of-00002.gguf: a part of a model whose first part is not beside it";
    assert_eq!(place.found(), (vec![], vec![why.into()]));
}

proptest! {
    /// Every file's name with a letter or digit in it gives a name, which keeps all that a name can hold.
    #[test]
    fn a_files_name_gives_a_name(text in "\\PC{0,12}", letter in "[a-zA-Z0-9]", rest in "\\PC{0,12}") {
        let name = name_of(&format!("{text}{letter}{rest}")).expect("a name").to_string();
        prop_assert!(name.contains(&letter));
        prop_assert_eq!(name_of(&name).expect("a name").to_string(), name);
    }
}

/// What is installed stays as it is, a copy of a model is left out, and models that share a file's name go by their
/// folders' too.
#[test]
fn each_model_is_found_once() {
    let place = Place::new();
    let [trunk, ..] = qwen4();
    let [other, _] = split(&nemochonk::fixture::LEVELLED_LOGIT);
    place.write("a/m.gguf", &trunk);
    place.write("b/m.gguf", &trunk);
    place.write("c/m.gguf", &other);
    symlink(place.path("a"), place.path("link")).unwrap();
    symlink(place.path("link"), place.path("a/round")).unwrap();
    let (models, unused) = place.found();
    assert_eq!(models, ["m: a/m.gguf", "c.m: c/m.gguf"]);
    assert_eq!(unused, ["b/m.gguf: a copy of m"]);
    let entry = Entry {
        model: place.path("link/m.gguf"),
        ..Entry::default()
    };
    let mine = "mine".parse().unwrap();
    place.installed.add(&mine, entry).unwrap();
    let (models, unused) = place.found();
    assert_eq!(models, ["m: c/m.gguf"]);
    assert_eq!(unused, ["b/m.gguf: a copy of mine"]);
}

/// Hugging Face's tools keep each file by its hash and link to it by its name, which it is found by.
#[test]
fn a_downloaded_file_goes_by_its_name() {
    let place = Place::new();
    fs::write(place.path("m/blobs/0a1b"), "").unwrap();
    symlink("../../blobs/0a1b", place.path("m/snapshots/1/m.gguf")).unwrap();
    let found = files(place.dir.path()).unwrap();
    assert_eq!(found, [place.path("m/snapshots/1/m.gguf")]);
    assert!(files(&place.path("nowhere")).is_err());
}

/// A split whose parts lie on several disks is found where links bring all of them together.
#[test]
fn a_split_is_found_where_it_is_whole() {
    let place = Place::new();
    let part = |folder: &str, no: usize| place.path(&format!("{folder}/m-0000{no}-of-00002.gguf"));
    fs::write(part("fast", 1), "").unwrap();
    fs::write(part("slow", 2), "").unwrap();
    symlink(part("fast", 1), part("all", 1)).unwrap();
    symlink(part("slow", 2), part("all", 2)).unwrap();
    let mut found = files(place.dir.path()).unwrap();
    found.sort();
    assert_eq!(found, [part("all", 1), part("all", 2)]);
}
