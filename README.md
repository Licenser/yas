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
like.

So yas does tune itself, it moves experts, it adjusts drafting, it can update it's
initial placement. 

The drafter is probably the most imteresting part, it learns as tokens are generated
so it adopts to how well the drafting model can predit your **current** prompt instead
of forcing you to select those values upfront.

## Speeeed

Currently supports Qwen4-35B and DS4.1-Flash and outperforms both Strata and Maya
on my machine (obviously YMMV).

| tok/s on an A40, drafts on | read 3-4K | read 12-16K | answer a question | answer with thinking |
| -------------------------- | --------: | ----------: | ----------------: | -------------------: |
| **DeepSeek** ¹             |           |             |                   |                      |
| yas 0.1.0                  |     1,815 |       2,846 |                63 |                   60 |
| Maya 1.2.16                |       693 |       1,512 |                43 |                   49 |
| **Qwen4** ²                |           |             |                   |                      |
| yas 0.1.0                  |     4,716 |       4,526 |               241 |                  211 |
| Maya 1.2.16                |     3,597 |       3,877 |               223 |                  176 |
| Strata 0.2.26              |     3,652 |       4,018 |               204 |                  206 |

¹ `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS`<br>
² `Qwen4-35B-A3B-UD-Q4_K_XL`

Run on a Threadripper 3960X with 192 GB of DDR4 and an NVIDIA A40 (Ampere, 48 GB @ 696 GB/s)

## Installation

You need Linux, an NVIDIA card (RTX 20 or newer), the CUDA toolkit and Rust.

```sh
git clone https://github.com/Licenser/yas
cd yas
cargo build --release
```

### Qwen4-35B

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models/qwen4

target/release/yas \
  --model models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter models/qwen4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

### DS4.1-Flash

About 300 GB to download, and it needs a 48 GB card and 128 GB of RAM.

```sh
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS/*" --exclude "*-00003-of-00007.gguf" --local-dir models/ds4.1
hf download peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF --include "Maya-XS/*-0000[45]-of-00005.gguf" --local-dir models/ds4.1
hf download MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf --local-dir models/ds4.1

T=models/ds4.1/Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S
target/release/yas \
  --model models/ds4.1/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf \
  --tables $T-00004-of-00005.gguf,$T-00005-of-00005.gguf \
  --drafter models/ds4.1/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf \
  --learned-profile models/ds4.1/profile.bin
```

Then open <http://localhost:8080>, or point any OpenAI client at `http://localhost:8080/v1`.
