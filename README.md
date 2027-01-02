# YAS

Yet Another Strata-style engine.

Why another one?

I just want an engine that works for me.

- Strata dropped DS41F support, my current favorite model
- llama.cpp is really slow
- Project Maya and RustingStrata started to have their own non-OSI licenses
- Basalt is Blackwell only

Dual card support in all of them is flaky, and worst of all, I'm really tired of
all the tuning, an engine should just work!

So here is yas. Built from the ground up with the idea of sharing VRAM and RAM from
Strata, plus in Rust because I might as well enjoy it.

## Core philosophy

Usability and speed.

The most important part of the design is that the engine is built from the ground up
to be self-tuning. This accomplishes both at the same time.

The whole 'select the right drafter, memory share ...' and 200 CLI options really
is tiring to me, especially since you got to pick the numbers AFTER running benchmarks
and then the results of the benchmarks don't match what your actual use case looks
like. This is how [GLADOS](#glados) was born.

So yas does tune itself, it moves experts, it adjusts drafting, it can update its
initial placement.

Usability is the second part, no manual tuning, no new weight format, no downloading
the same weights for the n-th time. `yas` reads weights in most formats, `.strata`,
`.aether`, `.basalt`, good old `.gguf` and with `yas discover` it picks up what it can
re-use instead of re-downloading.

Do you want MTP/drafting? No need to choose, if you have a drafter in the weights
`yas` picks it up and figures out if and how to best use it. You can still provide
your own if you're fancy.

Vision? Same story, if you have a vision encoder in the weights `yas` primes it
but leaves it on disk until it's needed so it doesn't take away from your VRAM, then
gracefully loads it and demotes it when unused.

If you have no local models `yas catalog` gives you a starting point to pick from
but you are not limited to them, any other version of these models works too: download
it and use `discover` to add it.

You don't need to remember the path either, `yas models` shows you the models you
have and then you can start them by name.

## Getting started

### Pre Flight Check

You need x86-64 Linux (Ubuntu 22.04, Debian 12 or newer) and an NVIDIA card (RTX 20 or newer). For AMD and Intel
cards there is [a build to try](#amd-and-intel-cards).

```sh
# check your card and its driver, should be 580 or higher
nvidia-smi --query-gpu=name,driver_version --format=csv
```

### Installation

```sh
curl -fsSL https://raw.githubusercontent.com/Licenser/yas/main/install.sh | sh
```

This installs the latest release to `~/.local/bin` without sudo, after checking it against its published SHA-256. To
put it somewhere else, pass a folder:

```sh
curl -fsSL https://raw.githubusercontent.com/Licenser/yas/main/install.sh | sh -s -- --dir ~/apps/yas
```

If the folder is not in your `PATH`, the script adds it in your shell's profile (`~/.bashrc`, `~/.zshrc`, fish's
`conf.d`, or `~/.profile`) and prints the line that adds it to the terminal you are in; new terminals have it already.
`--no-modify-path` leaves the profile alone, `--version 0.3.9` pins a release, and `--help` lists the options. To
install by hand instead, unpack the `.tar.gz` from the [latest release](https://github.com/Licenser/yas/releases/latest)
and copy its `yas` into a folder in your `PATH`.

```sh
# yas can use many model formats, you can let it discover what you already have
yas discover <your model folder>

# or download one of the tested models
yas catalog
yas install qwen4-35b.ud-q4-k-xl # for example, 39 GB

yas models # list the available models
yas run qwen4-35b.ud-q4-k-xl # or any other name from the list
```

Then open <http://localhost:4242>, or point any OpenAI client at `http://localhost:4242/v1`.

- **More than one card?** yas uses them all. To pick, name them: `--gpu 0` or `--gpu 0,1`.
- **Update yas?** Run the install line again. Your models and settings stay.
- **RTX 40 or 50?** yas has kernels made for these cards. They are experimental: if you encounter problems you can back
  out using `--no-ada` (40) or `--no-blackwell` (50), and please [report them](https://github.com/Licenser/yas/issues).

### Build it yourself

You need the CUDA toolkit (12.9 or newer) and Rust from [rustup](https://rustup.rs). If CUDA is not in
`/usr/local/cuda`, set `CUDA_PATH` to where it is.

```sh
# check if nvcc is installed (CUDA toolkit), should be 12.9 or higher
${CUDA_PATH:-/usr/local/cuda}/bin/nvcc --version
# check if rust is installed, should be 1.101 or higher, otherwise download it from rustup.rs
rustc --version

git clone https://github.com/Licenser/yas
cd yas
cargo install --locked --path . --bin yas # takes several minutes
```

To update, run `git pull` in its folder and the `cargo install` line again.

### AMD and Intel cards

yas has kernels for both, but **no such card has run them yet**: I don't have one. If you do, please try it and
[tell me how it went](https://github.com/Licenser/yas/issues). The download is for NVIDIA cards only, so you have to
build yas yourself.

- **AMD**, RX 7000 and RX 9000: [docs/amd.md](docs/amd.md) has what you need and how to test it.
- **Intel**, through OpenCL: you need Intel's OpenCL driver, a C compiler and Rust, but not CUDA.

```sh
# for Intel, in yas's folder
cargo install --locked --path . --bin yas --no-default-features --features arc
```

### Let an agent do it

Paste this into your coding agent (Claude Code, Codex, OpenCode, ...):

```text
Set up yas, an LLM inference server, from https://github.com/Licenser/yas on this machine.
Its README is the reference: take the commands from its Getting started section.

1. Run the README's Pre Flight Check, and tell me what is missing before you install anything.
2. Install yas with the commands under the README's Installation.
3. Look at the free VRAM, RAM and disk space, recommend one of these and let me choose:
   - qwen4-35b.ud-q4-k-xl, a 39 GB download
   - mistral-5-nano.maya-s, a 42 GB download
   - qwen38-flash-next.ud-iq2-xs, an 81 GB download
   - deepseek-v41-flash-1214.gsq-rco-iq2-xxs, a 309 GB download, best on an NVMe drive
   The weights should fit in VRAM and RAM together; what does not fit is read from disk, which is
   slow. 161 GB of the DeepSeek model are lookup tables that may stay on disk.
4. Download it with `yas install <name>` and start it with `yas run <name>`. Add no
   options for speed, yas tunes itself. It listens on this machine only: if I want to reach it from
   others, add --host 0.0.0.0 and --api-key.
5. Wait until http://localhost:4242/v1/models lists the model, then send a short question to
   http://localhost:4242/v1/chat/completions and show me the answer.
6. Tell me the command that starts yas again, and how to stop it.

Ask me before you use sudo, download a model or stop a running program. If a step fails, show me
the error instead of working around it.
```

## Speeeed

Currently supports Qwen4-35B, Mistral 5 Nano, Qwen3.8-Flash-Next, DS4.1-Flash and Hy4.1-Flash and outperforms both
Strata and Maya on my machine (obviously YMMV).

| tok/s on an A40                                                                                                            | generate | read 4K | read 16K |
| -------------------------------------------------------------------------------------------------------------------------- | -------: | ------: | -------: |
| [**DeepSeek**](https://www.myaibenchmark.com/compare?runs=0zn9zqxv3736,3i687npng5xd) ¹                                     |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/0zn9zqxv3736)                                                               |       75 |   2,191 |    3,079 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/3i687npng5xd)                                                             |       38 |     517 |    1,675 |
| [**Qwen4**](https://www.myaibenchmark.com/compare?runs=3fe1tfrxycva,a58iwhf6g6hy,5ib67y42bk3e,p9eucq92mbq7,5c0y8cpzz61p) ² |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/3fe1tfrxycva)                                                               |      212 |   7,409 |    8,343 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/a58iwhf6g6hy), .aether ⁶                                                    |      185 |   6,757 |    7,257 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/5ib67y42bk3e), .aether ⁷                                                    |      149 |   5,598 |    6,872 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/p9eucq92mbq7)                                                           |      163 |   4,919 |    5,548 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/5c0y8cpzz61p) ⁴                                                           |      128 |   3,927 |    4,295 |
| [**Flash-Next**](https://www.myaibenchmark.com/compare?runs=s5wmf4zn1z48,pzfn0g89z2xu,nmcahapiteh6) ³                      |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/s5wmf4zn1z48)                                                               |      161 |   3,779 |    4,157 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/pzfn0g89z2xu)                                                           |      104 |   2,639 |    3,284 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/nmcahapiteh6)                                                             |       74 |   2,168 |    2,643 |
| [**Mistral 5 Nano**](https://www.myaibenchmark.com/compare?runs=6u83zu5xcb12,wz15pg1b8uer,kr2ztda4x0jx,jsn5f69ftimw) ⁵     |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/6u83zu5xcb12), Maya-S                                                       |      157 |   5,000 |    5,636 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/wz15pg1b8uer), Maya-S ⁴                                                   |       91 |   2,992 |    2,934 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/kr2ztda4x0jx), Compact                                                      |      165 |   5,070 |    5,766 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/jsn5f69ftimw), Compact                                                  |      153 |   3,972 |    4,022 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/9q3xg7ptcxhq), .aether                                                      |      148 |   5,360 |    6,008 |

| tok/s on an RTX 2080 Ti                                                                        | generate | read 4K | read 16K |
| ---------------------------------------------------------------------------------------------- | -------: | ------: | -------: |
| [**Qwen4**](https://www.myaibenchmark.com/compare?runs=ysw53d7t9vyc,vbz9qp620ukd,uzyghjvm2634) |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/ysw53d7t9vyc) ²                                 |      135 |   4,322 |    4,662 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/vbz9qp620ukd), .aether ⁶                        |      136 |   4,627 |    4,650 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/uzyghjvm2634), .aether ⁷                        |      108 |   3,509 |    3,972 |
| [**Mistral 5 Nano**](https://www.myaibenchmark.com/compare?runs=6frghxfb3k3y,1pfbpsexa30f)     |          |         |          |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/6frghxfb3k3y), Maya-M ⁸                         |       86 |   2,198 |    2,477 |
| [yas 0.3.9](https://www.myaibenchmark.com/runs/1pfbpsexa30f), .aether ⁵                        |       87 |   2,122 |    2,440 |

¹ [DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main/IQ2_XXS),
[tables](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/main/Maya-XS),
[drafter](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)<br>
² [Qwen4-35B-A3B-UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL),
[drafter](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf)<br>
³ [Qwen3.8-Flash-Next-UD-IQ2_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ2_XS),
[drafter](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf)<br>
⁴ Maya's setup measures drafting on the machine and keeps it off where it changes an answer, as here<br>
⁵ Two files, each run by yas and by the engine it was made for:
[Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/tree/main/Maya-S) with its built-in drafter, and
[Compact](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) with its DMTP5 drafter; a third,
[.aether](https://huggingface.co/HadrianLabs/NemoChonk-Nano-95B-A7B-Aether), run by yas with its built-in drafter<br>
⁶ [Qwen4-35B-A3B-Single-GPU](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether), made for cards with
little memory, with the drafter of ²<br>
⁷ [Qwen4-35B-A3B](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether), its experts mostly in NVFP4, with the drafter of ²<br>
⁸ [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/tree/main/Maya-M) with its built-in drafter

Every row is a run of [myaibench](https://www.myaibenchmark.com) and links to it: the model thinks and the engine
keeps its own settings, Strata with the context of 128K tokens that its setup installs and Maya on Maya-S with 128K
in place of its 32K. `generate` is 512 tokens. A model's name leads to its runs side by side.

Run on a Threadripper 3960X with 192 GB of DDR4 and an NVIDIA A40 (Ampere, 48 GB @ 696 GB/s)
or an RTX 2080 Ti (Turing, 11 GB @ 616 GB/s), one card at a time. The A40 itself read
2% to 3% faster in the runs of yas 0.3.9 than in those of Strata and Maya.

## GLADOS

Not to be confused with GLaDOS, another evil AI, GLADOS is the Global Link Adjustment for
Density Optimisation System, the part of yas that is responsible for deciding where and when
experts go.

The brilliant observation behind [Strata](https://github.com/Niko1221/Strata) was that a MoE model does not use its
experts uniformly, so by moving the important ones into the GPU's VRAM and keeping the less
important ones in system RAM or even on an NVMe drive it is possible to run much larger models
than the VRAM alone could hold. This is a case of: Use the existing resources to their
best.

GLADOS builds on this observation and adds its own: knowing the most used experts is only
half of it. Which ones those are changes with every prompt, and moving them costs time too. So
it keeps asking what is worth moving, and when the move gets in nobody's way.

In performance engineering we chase 'the next bottleneck', in the case of an inference
engine this goes back and forth between VRAM speed, PCIe bandwidth, CPU, memory bandwidth,
GPU, NVMe reads.

GLADOS builds a virtual model of the system and measures each part's practical limits
and balances them against each other to reduce delays and slowdowns introduced by
each individual one.

yas shows it at work in the browser, here writing an answer with DS4.1-Flash on an A40 and an RTX 2080 Ti:

![GLADOS's live view: experts move from disk and RAM to two graphics cards while a model answers](docs/glados.gif)

## Using yas

### Models

yas has a [catalog](catalog.toml) of models that were tested with it. `yas install` downloads one
with its drafter and everything else it needs.

You can also do it all in the browser: start yas without a model, open <http://localhost:4242/#catalog> and press
Download. The Models page then loads it, and switches between the models you have.

```sh
yas run
```

Downloads go to Hugging Face's cache, so what is already there is not downloaded again, and one that was
interrupted goes on where it stopped.

`yas models` lists the models and LoRAs you have, and `yas remove <name>` forgets one without deleting its files.

### Use your own files

`yas discover` finds the models in a folder, each with the drafter and tables there that go with it. You can also name
the files yourself, in the format of GGUF, Strata, Aether or Basalt:

```sh
yas add my-model --model my-model.gguf --drafter my-drafter.gguf
yas run my-model
```

### Add a LoRA

A LoRA adapts a model to one kind of work. The catalog has Hugging Face's adapters of Qwen4-35B for the agents Pi,
OpenCode and Hermes, which are meant to solve the same tasks with fewer tokens:

```sh
yas install qwen4-35b.pi
yas run qwen4-35b.ud-q4-k-xl --lora qwen4-35b.pi
```

In the browser they have a tab of their own in the catalog, and are switched on and off on the Models page.

Your own LoRA works too, as a GGUF file. `--for` names the family of models it was trained for, as `yas models` lists
it:

```sh
yas add my-lora --lora my-lora.gguf --for "Qwen4 35B"
yas run qwen4-35b.ud-q4-k-xl --lora my-lora
```

### Pictures

Every model in the catalog can be shown pictures. Attach them to a message in the browser, or send them to the API as
`image_url` with a `data:` URL.

### Structured replies

Need JSON back? Send your schema as `response_format` and yas holds the answer to it, as long as it doesn't run into its
token limit. Tools marked `strict` are held to their schema too, and `tool_choice` can demand a call.

Say in your prompt what the fields mean. yas shows the schema to Mistral 5 and DeepSeek, but the other models have no
place for it: they stick to the form and guess the rest.

### Settings

Options you always want go into `~/.config/yas/config.toml` under their names, which `yas run --help` lists:

```toml
port = 8080
slots = 8
```

### Context length

You don't need to cap the context on the server: a conversation takes GPU memory only as it grows, and until then
experts use it. If you want shorter conversations, set the limit in your harness. `--max-context` is for clients that
can't do that, or for less than 32K tokens (DeepSeek: 10K).

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), whichever you prefer.
