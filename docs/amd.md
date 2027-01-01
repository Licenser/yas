# yas on AMD cards

yas has kernels for AMD's RX 7000 (RDNA 3) and RX 9000 (RDNA 4) cards. **No such card has run them yet.** They compile
for both, and the same sources give the CPU's results on an NVIDIA card that emulates AMD's instructions. Whether they
are right and fast on yours is what this page asks you to find out.

## What you need

- Linux, and an RX 7600 or larger of the 7000 series, or a card of the 9000 series. Graphics inside a processor do not
  count.
- [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) 7.2 or newer. Older ones may do, as long as
  they support your card.
- Rust 1.101 or newer from [rustup](https://rustup.rs), and a C compiler.

```sh
# list what ROCm calls your graphics: one must be gfx1100, gfx1101, gfx1102, gfx1200 or gfx1201
/opt/rocm/bin/rocminfo | grep -o 'gfx[0-9a-f]*' | sort -u
# check ROCm's compiler
/opt/rocm/llvm/bin/clang++ --version
```

If ROCm is not in `/opt/rocm`, set `ROCM_PATH` to where it is.

## Build it

```sh
git clone https://github.com/Licenser/yas
cd yas
cargo build --release --locked --no-default-features --features amd --bin yas
```

This builds the kernels for all five kinds of cards. To build for yours alone, which is several times faster, name it
first, an RX 7900 XTX for example:

```sh
export YAS_AMD_TARGETS=gfx1100
```

A card of the 9000 series is `gfx1200` or `gfx1201`.

## Test it

The steps build on each other, so please stop at the first that fails and send what it printed.

**1. Does each kernel compute what the CPU does?** This takes some minutes, most of them for the build.

```sh
cargo test --release --locked --no-default-features --features amd --lib 2>&1 | tee yas-amd-tests.txt
```

**2. Does a model answer?** Any model that `yas models` lists will do. This one is a download of 39 GB:

```sh
target/release/yas install qwen4-35b.ud-q4-k-xl
target/release/yas run qwen4-35b.ud-q4-k-xl 2>&1 | tee yas-amd-run.txt
```

Open <http://localhost:4242>, and ask for something long, such as a story of a thousand words. Then paste a long text
and ask for a summary. Broken kernels show as words that make no sense.

On a card of the 9000 series, please try once more with `--no-rdna4`, which turns off the kernels made for these cards
alone.

## Profile it

yas takes its settings from NVIDIA's cards until it has timed yours, so a profile is what makes it faster on them.

**yas's own profiler** times each kernel, the card's basic speeds and whole answers. It measures for some hours and can
be stopped at any time: the parts that tell the most come first, and the same command goes on where it was stopped.

```sh
cp "$(cargo test --release --locked --no-default-features --features amd --lib --no-run 2>&1 \
  | sed -n 's/.*Executable.*(\(.*\))$/\1/p')" target/release/yas-tests
target/release/yas profile --thorough --output yas-profile qwen4-35b.ud-q4-k-xl
```

Please let nothing else use the card meanwhile. Without the name of a model it times the kernels alone, which helps too
if the download is too large.

**AMD's profiler**, `rocprofv3`, then shows why a kernel is slow, by the time of each of its instructions. This is
optional, and nobody has tried it with yas yet. `yas-profile/report.md` has a table of the kernels that take the most of a decoded
token: put the first three names of it in place of `FIRST`, `SECOND` and `THIRD`.

```sh
/opt/rocm/bin/rocprofv3 --att --kernel-include-regex '^(FIRST|SECOND|THIRD)$' --kernel-iteration-range '[500-502]' \
  -d yas-trace -- target/release/yas profile --output yas-traced.json qwen4-35b.ud-q4-k-xl
```

ROCm before 7.13 needs AMD's ROCprof Trace Decoder installed for this. If the files `stats_*.csv` in `yas-trace` are
empty, add `--att-shader-engine-mask 0x11111111` before `-d`.

## Send it back

Open an [issue](https://github.com/Licenser/yas/issues) with

- your card, and what `/opt/rocm/bin/rocminfo` and `uname -r` print,
- `yas-amd-tests.txt` and `yas-amd-run.txt`,
- the folder `yas-profile`, packed, and `yas-trace` if you made one,
- and how the answers read.

If yas does not find the card at all, `RUST_LOG=debug target/release/yas run <model>` tells more.
