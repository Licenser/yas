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

The most important part of the design is that the engine is built from the ground up
to be self-tuning.

The whole 'select the right drafter, memory share ...' and 200 CLI options really
is tiring to me, especially since you got to pick the numbers AFTER running benchmarks
and then the results of the benchmarks don't match what your actual use case looks
like. This is how [GLADOS](#glados) was born.

So yas does tune itself, it moves experts, it adjusts drafting, it can update its
initial placement.

The drafter is probably the most interesting part, it learns as tokens are generated
so it adapts to how well the drafting model can predict your **current** prompt instead
of forcing you to select those values upfront.

## Speeeed

Currently supports Qwen4-35B, Mistral 5 Nano, Qwen3.8-Flash-Next and DS4.1-Flash and outperforms both
Strata and Maya on my machine (obviously YMMV).

| tok/s on an A40                                                           | read 4K | read 16K | generate | 4 at once |
| ------------------------------------------------------------------------- | ------: | -------: | -------: | --------: |
| **DeepSeek** ¹                                                            |         |          |          |           |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/bvt5m1vdas80)              |   2,132 |    3,021 |       69 |        63 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/3i687npng5xd)            |     517 |    1,675 |       38 |        35 |
| **Qwen4** ²                                                               |         |          |          |           |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/1czw6qth7x5y)              |   7,202 |    8,097 |      221 |       201 |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/g7auhmq2gubz), .aether ⁶   |   6,625 |    7,092 |      181 |       160 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/p9eucq92mbq7)          |   4,919 |    5,548 |      163 |       157 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/5c0y8cpzz61p) ⁴          |   3,927 |    4,295 |      128 |       114 |
| **Flash-Next** ³                                                          |         |          |          |           |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/nynqtcygs62t)              |   3,713 |    4,068 |      178 |       151 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/pzfn0g89z2xu)          |   2,639 |    3,284 |      104 |       103 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/nmcahapiteh6)            |   2,168 |    2,643 |       74 |        76 |
| **Mistral 5 Nano** ⁵                                                      |         |          |          |           |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/70fk617gas7h), Maya-S      |   4,871 |    5,440 |      158 |       155 |
| [Maya 1.2.43](https://www.myaibenchmark.com/runs/wz15pg1b8uer), Maya-S ⁴  |   2,992 |    2,934 |       91 |        87 |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/r9fusx43vndf), Compact     |   4,904 |    5,489 |      153 |       147 |
| [Strata 0.2.44](https://www.myaibenchmark.com/runs/jsn5f69ftimw), Compact |   3,972 |    4,022 |      153 |       143 |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/uit2h5ejxtza), .aether     |   5,341 |    5,793 |      155 |       135 |

| tok/s on an RTX 2080 Ti                                                   | read 4K | read 16K | generate | 4 at once |
| ------------------------------------------------------------------------- | ------: | -------: | -------: | --------: |
| **Qwen4**                                                                 |         |          |          |           |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/wcy0r0uk3t10) ²            |   4,301 |    4,661 |      131 |       110 |
| [yas 0.3.8](https://www.myaibenchmark.com/runs/ejks80683v1i), .aether ⁶   |   4,660 |    4,657 |      137 |       111 |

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
little memory, with the drafter of ²

Every row is a run of [myaibench](https://www.myaibenchmark.com) and links to it: the model thinks and the engine
keeps its own settings, Strata with the context of 128K tokens that its setup installs and Maya on Maya-S with 128K
in place of its 32K. `generate` is 512 tokens, `4 at once` the sum over four requests.

Run on a Threadripper 3960X with 192 GB of DDR4 and an NVIDIA A40 (Ampere, 48 GB @ 696 GB/s)
or an RTX 2080 Ti (Turing, 11 GB @ 616 GB/s), one card at a time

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

## Installation

You need Linux, an NVIDIA card (RTX 20 or newer), the CUDA toolkit and Rust from [rustup](https://rustup.rs), as the
one your distribution packages may be too old (Debian 13's is).

```sh
git clone https://github.com/Licenser/yas
cd yas
cargo build --release
```

### Let an agent do it

Paste this into your coding agent (Claude Code, Codex, OpenCode, ...):

```text
Set up yas, an LLM inference server, from https://github.com/Licenser/yas on this machine.
Its README is the reference: take the download and start commands from its Installation section.

1. Check the machine, and tell me what is missing before you install anything:
   - Linux and an NVIDIA card, RTX 20 or newer (nvidia-smi)
   - the CUDA toolkit: nvcc in /usr/local/cuda/bin, or CUDA_PATH set to where the toolkit is
   - a current stable Rust from rustup (https://rustup.rs), not the distribution's package
2. Clone the repository and run: cargo build --release
3. Look at the free VRAM, RAM and disk space, recommend one of these and let me choose:
   - qwen4-35b.ud-q4-k-xl, a 38 GB download
   - mistral-5-nano.maya-s, a 39 GB download
   - qwen38-flash-next.ud-iq2-xs, an 80 GB download
   - deepseek-v41-flash-1214.gsq-rco-iq2-xxs, a 308 GB download, best on an NVMe drive
   The weights should fit in VRAM and RAM together; what does not fit is read from disk, which is
   slow. 160 GB of the DeepSeek model are lookup tables that may stay on disk.
4. Download it with `target/release/yas install <name>` and start it with
   `target/release/yas run <name>`. Add no options for speed, yas tunes itself. It listens on
   this machine only: if I want to reach it from others, add --host 0.0.0.0 and --api-key.
5. Wait until http://localhost:4242/v1/models lists the model, then send a short question to
   http://localhost:4242/v1/chat/completions and show me the answer.
6. Tell me the command that starts yas again, and how to stop it.

Ask me before you use sudo, download a model or stop a running program. If a step fails, show me
the error instead of working around it.
```

### Install a model

yas has a [catalog](catalog.toml) of models that were tested with it. Pick one, and yas downloads it with its
drafter and everything else it needs:

```sh
target/release/yas catalog
target/release/yas install qwen4-35b.ud-q4-k-xl
target/release/yas run qwen4-35b.ud-q4-k-xl
```

Then open <http://localhost:4242>, or point any OpenAI client at `http://localhost:4242/v1`.

You can also do it all in the browser: start yas without a model, open <http://localhost:4242/#catalog> and press
Download. The Models page then loads it, and switches between the models you have.

```sh
target/release/yas run
```

Downloads go to Hugging Face's cache, so what is already there is not downloaded again, and one that was
interrupted goes on where it stopped.

### Context length

You don't need to cap the context on the server: a conversation takes GPU memory only as it grows, and until then
experts use it. If you want shorter conversations, set the limit in your harness. `--max-context` is for clients that
can't do that, or for less than 32K tokens (DeepSeek: 10K).

### Add a LoRA

A LoRA adapts a model to one kind of work. The catalog has Hugging Face's adapters of Qwen4-35B for the agents Pi,
OpenCode and Hermes, which are meant to solve the same tasks with fewer tokens:

```sh
target/release/yas install qwen4-35b.pi
target/release/yas run qwen4-35b.ud-q4-k-xl --lora qwen4-35b.pi
```

In the browser they have a tab of their own in the catalog, and are switched on and off on the Models page.

Your own LoRA works too, as a GGUF file. `--for` names the family of models it was trained for, as `yas models` lists
it:

```sh
target/release/yas add my-lora --lora my-lora.gguf --for "Qwen4 35B"
target/release/yas run qwen4-35b.ud-q4-k-xl --lora my-lora
```

### Use your own files

yas also takes a model's files themselves, here Strata's version of Mistral 5 Nano and its drafter:

```sh
hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata --include "*Compact.strata" --include "*DMTP5.strata" --include "tokenizer/*" --local-dir models/nano-strata

target/release/yas run models/nano-strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --drafter models/nano-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata
```

`yas add` remembers them under a name, so you give them only once:

```sh
target/release/yas add nano \
  --model models/nano-strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --drafter models/nano-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata

target/release/yas run nano
```

`yas models` lists the models and LoRAs you have, and `yas remove nano` forgets one without deleting its files.
