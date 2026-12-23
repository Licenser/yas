# YAS

Yet Another Strata style engine.

Why another one?

I just want an engine that works for me.

- Strata dropped DS41F support, my currently favorite model
- llama.cpp is really slow
- Project Maya and RustingSTrata started to have their own non OSI licenses
- Basalt is 50x only

Dual card support in all of them is flaky, and worst of all, I'm really tired of
all the tuning, an engine should just work!

So here is yas. Built from the ground up with the idea of sharing VRAM and RAM from
Strata, plus in rust because if I might as well enjoy it.

## Core philosophy

The most important part of the design is tha the engine is build from the ground up
to be self tuning.

The whole 'select the right drafter, memory share ...' and 200 CLI options really
is tiring to me especially since you got to pick the numbers AFTER running benchmarks
and then the results of the benchmarks don't match what your actual usecase looks
like. This is how [GLADOS](#glados) was born.

So yas does tune itself, it moves experts, it adjusts drafting, it can update it's
initial placement. 

The drafter is probably the most imteresting part, it learns as tokens are generated
so it adopts to how well the drafting model can predit your **current** prompt instead
of forcing you to select those values upfront.

## Speeeed

Currently supports Qwen4-35B, Mistral 5 Nano, Qwen3.8-Flash-Next and DS4.1-Flash and outperforms both
Strata and Maya on my machine (obviously YMMV).

| tok/s on an A40, drafts on | read 3-4K | read 12-16K | answer a question | answer with thinking |
| -------------------------- | --------: | ----------: | ----------------: | -------------------: |
| **DeepSeek** ¹             |           |             |                   |                      |
| yas 0.2.0                  |     1,948 |       2,903 |                65 |                   65 |
| Maya 1.2.16                |       693 |       1,512 |                46 |                   49 |
| **Qwen4** ²                |           |             |                   |                      |
| yas 0.2.0                  |     6,298 |       6,747 |               251 |                  210 |
| Maya 1.2.16                |     3,597 |       3,877 |               216 |                  175 |
| Strata 0.2.26              |     3,652 |       4,018 |               214 |                  202 |
| **Flash-Next** ³           |           |             |                   |                      |
| yas 0.2.0                  |     3,509 |       3,571 |               170 |                  128 |
| yas 0.2.0, full drafter ⁴  |     3,479 |       3,560 |               164 |                  126 |
| Maya 1.2.16                |     2,168 |       2,627 |                69 |                   58 |
| Strata 0.2.26              |     2,608 |       3,250 |               152 |                  118 |
| **Mistral 5 Nano** ⁵       |           |             |                   |                      |
| yas 0.3.0, Maya-S          |     3,722 |       4,131 |                 – |                  140 |
| Maya 1.2.33, Maya-S        |     2,764 |       2,759 |                 – |                  109 |
| yas 0.3.0, Compact         |     3,453 |       3,642 |                 – |                  124 |
| Strata 0.2.35, Compact     |     3,174 |       3,063 |                 – |                  108 |

¹ [DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main/IQ2_XXS),
[tables](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/main/Maya-XS),
[drafter](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE)<br>
² [Qwen4-35B-A3B-UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL),
[drafter](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf),
conversations kept in 8 bits (`--cache-precision q8`) as in Maya and Strata, whose drafters are 8-bit<br>
³ [Qwen3.8-Flash-Next-UD-IQ2_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ2_XS),
[drafter](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf),
conversations kept in 8 bits (`--cache-precision q8`) as in Maya and Strata, whose drafters are 2-bit<br>
⁴ The 8-bit drafter as downloaded (`--full-drafter-precision`); without the flag yas rounds its experts to 2 bits
where the model's do not all fit on the GPU, as here<br>
⁵ Two files, each run by yas and by the engine it was made for:
[Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/tree/main/Maya-S) with its built-in drafter, and
[Compact](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) with its DMTP5 drafter; thinking at temperature 0,
first 512 tokens; answers without thinking were not compared

Run on a Threadripper 3960X with 192 GB of DDR4 and an NVIDIA A40 (Ampere, 48 GB @ 696 GB/s)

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

## Installation

You need Linux, an NVIDIA card (RTX 20 or newer), the CUDA toolkit and Rust.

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
   - a current stable Rust (rustup) and the Hugging Face CLI (hf)
2. Clone the repository and run: cargo build --release
3. Look at the free VRAM, RAM and disk space, recommend one of these and let me choose:
   - Qwen4-35B, a 38 GB download
   - Mistral 5 Nano, a 39 GB download
   - Qwen3.8-Flash-Next, an 80 GB download
   - DS4.1-Flash, a 300 GB download, best on an NVMe drive
   The weights should fit in VRAM and RAM together; what does not fit is read from disk, which is
   slow. 160 GB of DS4.1-Flash are lookup tables that may stay on disk.
4. Download the model and its drafter with the README's commands, and start yas with the README's
   options for it. Add no others, yas tunes itself. It listens on the whole network without a
   password: ask me whether to keep that, add --api-key, or use --host 127.0.0.1.
5. Wait until http://localhost:8080/v1/models lists the model, then send a short question to
   http://localhost:8080/v1/chat/completions and show me the answer.
6. Tell me the command that starts yas again, and how to stop it.

Ask me before you use sudo, download a model or stop a running program. If a step fails, show me
the error instead of working around it.
```

### Qwen4-35B

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models/qwen4

target/release/yas run models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter models/qwen4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

### Mistral 5 Nano

```sh
hf download peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF --include "Maya-S/*" --local-dir models/nano

target/release/yas run models/nano/Maya-S/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf \
  --own-drafts
```

Strata's files work too:

```sh
hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata --include "*Compact.strata" --include "*DMTP5.strata" --include "tokenizer/*" --local-dir models/nano-strata

target/release/yas run models/nano-strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --drafter models/nano-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata
```

### Qwen3.8-Flash-Next

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-IQ2_XS/*" --local-dir models/flash-next
hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --local-dir models/flash-next

target/release/yas run models/flash-next/UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf \
  --drafter models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
```

### DS4.1-Flash

```sh
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS/*" --exclude "*-00003-of-00007.gguf" --local-dir models/ds4.1
hf download peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF --include "Maya-XS/*-0000[45]-of-00005.gguf" --local-dir models/ds4.1
hf download MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf --local-dir models/ds4.1

T=models/ds4.1/Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S
target/release/yas run models/ds4.1/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
  --tables $T-00004-of-00005.gguf,$T-00005-of-00005.gguf \
  --drafter models/ds4.1/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf
```

Then open <http://localhost:8080>, or point any OpenAI client at `http://localhost:8080/v1`.

### Start a model by its name

`yas add` remembers a model's files under a name, so you give them only once:

```sh
target/release/yas add qwen4 \
  --model models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter models/qwen4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf

target/release/yas run qwen4
```

`yas models` lists the models you added, and `yas remove qwen4` forgets one without deleting its files.
