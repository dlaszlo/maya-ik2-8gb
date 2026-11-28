# Inkling 2 Mini on one RTX 3090: the guide

`maya-ik2` runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with every weight in the VRAM of one 24 GB card. This page is how to build and run it, what speed to expect, and how it works. The engine's design notes, with the model's exact arithmetic, are in [INKLING2.md](INKLING2.md) (section 8 is Mini).

## Quick start

You need Linux or Windows (MSVC), an NVIDIA GPU (`sm_80` or newer; 24 GB for all experts in VRAM, or 8 GB+ with `ik2-mini-8gb.json`) with CUDA 12.8+ / 13.x and `nvcc` on the `PATH`, or an AMD GPU with ROCm/HIP, CMake 3.21 or newer, Ninja, and Python 3.10 or newer. The model takes 17.6 GB on disk and 23.6 GiB of VRAM at the full 344K context.

### 1. Build the engine

```bash
git clone https://github.com/alesha-pro/maya-inkling-mini && cd maya-inkling-mini
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j 24 --target maya-ik2
```

CMake downloads the pinned llama.cpp commit for ggml on its own. Set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU (`86` for RTX 3090, `89` for RTX 4090, `120` for RTX 5090 / 5070). If the system has more than one CUDA, point CMake at the right one: `-DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`.

On **Windows (MSVC + CUDA 13.x)**, run the same CMake command from a Developer Command Prompt (pass `-DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF` if you only want `maya-ik2`).

On **AMD GPUs (ROCm / HIP)**, enable the HIP build with `STRATA_HIP_IK2_SPIKE=ON` (tested on RX 9070 XT `gfx1201` with ROCm 10.2.0):

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_HIP_IK2_SPIKE=ON \
  -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j 24 --target maya-ik2
```

### 2. Build the image encoder (optional)

Images go through `maya-vision`, a small program built on llama.cpp's `mtmd` library. Upstream llama.cpp has the Inkling 2 image tower since tag `b12590`.

```bash
git clone --depth 1 -b b12590 https://github.com/ggml-org/llama.cpp third_party/llama.cpp-b12590
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp-b12590
cmake --build build-vision -j 24 --target maya-vision
```

This build runs the encoder on the CPU. For the GPU add `-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` and use the `ik2-mini-gpu-vision.json` config: the encoder then holds 1.3 GiB of VRAM and the context drops to 262,144.

### 3. Get the weights and the tokenizer

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check
```

The second command fetches the drafter, `mtp.safetensors` (0.6 GB) from Thinking Machines' own repository; skip it if you run the configs without the drafter. The third writes the tokenizer files the server reads to `ik2/tokenizer`. Only `UD-Q4_K_XL` works: `UD-Q8_K_XL` keeps the experts of the last 4 layers in BF16, which the engine doesn't load. Both files carry the same NVFP4 experts for layers 0 to 19, so `UD-Q8_K_XL` wouldn't be faster or much more exact anyway.

### 4. Run

```bash
python serve/server.py --engine maya --config docs/inkling2-mini/ik2-mini.json --host 127.0.0.1 --port 18000
```

The paths in the config are relative to the checkout, so start the server from there. It is ready in about 10 s.

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

The server speaks the OpenAI chat and responses APIs and the Anthropic messages API, with streaming, tool calls and images (`image_url` with a URL or base64 data). The model has no switch for its reasoning, only an effort level. `"reasoning_effort": "none"` makes the answer start at once: the server opens the answer's text segment for the model. Without it the model thinks first, and the thinking counts against `max_tokens`.

To pick the card, set `CUDA_VISIBLE_DEVICES` before the command.

## Configs

All 6 configs are in [`docs/inkling2-mini/`](inkling2-mini/). For details on the 8 GB card setup, see [An 8 GB card](#an-8-gb-card).

| Config | Context | Drafter | Image encoder | VRAM |
|---|---:|---|---|---:|
| `ik2-mini.json` | 262,144 | yes | CPU | 23.8 GiB |
| `ik2-mini-long.json` | 344,064 | no | CPU | 23.3 GiB at start, 23.6 at 340K tokens |
| `ik2-mini-text.json` | 344,064 | no | none | the same |
| `ik2-mini-gpu-vision.json` | 262,144 | no | GPU, 1.3 GiB | 23.7 GiB |
| `ik2-mini-8gb.json` | 131,072 | yes (16,384 positions) | none | the card's free VRAM less 512 MiB (experts in host RAM) |
| `ik2-mini-8gb-nodraft.json` | 131,072 | no | none | the same |

**Check that every expert stays in VRAM.** The VRAM column is with nothing else on the card. If another program
holds some of it, the configs above may not fit, and then the experts stay in host memory and decode runs at 50
to 80 tok/s instead of 125. The engine says so when it starts, and the server prints the line:

    [maya] maya-ik2: 22.3 GiB of VRAM free, 22.7 GiB needed: the experts stay in host memory and decode runs at about
    half speed. --max-context 200704 or lower keeps them all in VRAM

Set `--max-context` to that number, or free the VRAM. A start with every expert in VRAM prints `resident: every
expert in VRAM` in the engine's log, and `INFO ... resident=1`.

The context is the prompt, the image tokens and the answer together. A smaller `--max-context` frees VRAM: the FP8 KV cache of the 8 layer visits without a window takes 16 KB per token, 5.5 GiB at 344,064. The drafter holds 0.7 GiB of weights plus 4 KB per position of the context its global layer sees (`IK2_DRAFT_CTX`, 65,536 in the config).

The `env` block in the configs:

| Setting | What it does |
|---|---|
| `IK2_KV=fp8` | The KV cache in FP8 (E4M3). Half the bytes of FP16, and the faster one deep in a context |
| `IK2_GATE_BF16=1`, `IK2_GATE_TILE=64` | The loop's gate weights kept as the 16 bits they really are, a fixed block shape for their kernel |
| `IK2_Q8_UNROLL=1` | Dense Q8 kernels compiled for this model's widths |
| `IK2_BATCH_PREFILL=1` | Experts of a prompt chunk handled in batches: about 6% faster prefill |
| `IK2_DRAFT_CTX=65536` | The drafter's global layer sees the last 65,536 positions (default: the whole context, which needs 1 GiB more at 262K) |

With `--draft` the engine decides every step whether to draft. A window of B tokens is worth (1 - a^B) / (1 - a) tokens, where a is how often recent drafts were accepted; it drafts when that, over the window's measured time, beats a plain token's time, and after 8 plain tokens it drafts once to look again. `IK2_DRAFT_WIDTH` (default 5) sets the widest window, `IK2_DRAFT_ADAPT=0` always drafts at that width.

**Concurrent requests (`--parallel N`).** Passing `--parallel N` (`2` to `8`, single GPU, non-managed KV) in the config's `args` serves up to `N` requests at once (`READY ... multi=N`, `INFO ... parallel=N`). The 8 global-attention visits share one paged KV pool of `--max-context` tokens (256-token pages, reused across turns by prefix match and evicted LRU from idle slots when needed); waiting requests queue until a slot and pages are free. Each extra slot adds its own sliding-window KV ring (~240 MiB at `--chunk 2048` or ~120 MiB at `--chunk 512`, FP8) plus ~48 MiB for the multi-slot CUDA graphs. On a 24 GB card, `--parallel 4` at 262,144 tokens stays resident without a drafter; with `--draft`, use `--chunk 512` and `IK2_DRAFT_CTX=8192` (or lower `--max-context` as the startup note suggests). When only one slot is decoding, `--draft` still speculates on that slot; when 2 or more decode together, they share one batched CUDA graph per batch size.

**Keeping conversations in host RAM (`IK2_SLOT_KEEP`).** On the default `--parallel 1` path, `IK2_SLOT_KEEP` (default `8`, `0` to turn off) parks a displaced conversation of 2,048+ tokens in host RAM before another request (for example an agent's side summary, sub-agent, or image caption) overwrites VRAM. It saves the global KV rows, sliding windows, conv histories, and drafter context (`IK2_SLOT_RAM_GB` caps memory; default is half of free RAM above a 4 GiB reserve). When the original conversation comes back, its prefix is copied back instead of re-prefilled: on an RTX 4090, a 54.5K-token chat takes 1.15 GiB of RAM and restores in ~70 ms (turn in 0.5 to 0.7 s against 12.6 s to re-read the prompt) with identical greedy tokens and full drafter speed.

The tensor core expert kernels are on by default; `IK2_EXPERT_MMA=0` in `env` switches back to the scalar ones, which give the same logits bit for bit as the older builds. Every setting is listed in [SETTINGS.md](SETTINGS.md).

## Numbers

One RTX 3090 (GPU 3 of 4, the others idle) at a 300 W power limit, driver 610.43, the `gpu-unlock` kernel module loaded, AMD EPYC 7642, Ubuntu 22.04. Unsloth `UD-Q4_K_XL`, FP8 KV, context 344,064, greedy. Each row is a cold start: the prompt is read from scratch, then the engine generates.

| Prompt, tokens | Prefill, tok/s | Decode after it, tok/s |
|---:|---:|---:|
| 47 | 187 | 128.7 |
| 4,096 | 2,742 | 124.2 |
| 63,981 (a real document) | 2,361 | 105.6 |
| 127,910 (a real document) | 2,079 | 90.6 |
| 340,000 | 1,473 | 62.3 |

The command behind every row:

```bash
IK2_KV=fp8 IK2_GATE_TILE=64 IK2_GATE_BF16=1 IK2_Q8_UNROLL=1 IK2_BATCH_PREFILL=1 CUDA_VISIBLE_DEVICES=3 \
  build/maya-ik2 --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf --ctx 344064 --chunk 2048 --tokens @IDS.txt --gen 400
```

`IDS.txt` is a comma separated list of token ids. Run the CLI with `--ctx`: without it the engine doesn't keep every expert in VRAM and takes its slower general path.

Through the HTTP server, one client, no drafter: a new story 129.5 tok/s, new Python code at temperature 0.7 127.2 tok/s. A chat turn of 12 new tokens is read in 56 ms.

With the drafter (context 262,144, `IK2_DRAFT_CTX=65536`, the same card), against plain decode on the same build:

| Text | Prompt, tokens | Plain, tok/s | Drafter, tok/s | Tokens per window | Plain tokens left |
|---|---:|---:|---:|---:|---:|
| Prose | 42 | 126.0 | 131.1 | 2.63 | 241 of 383 |
| New code | 51 | 125.5 | 148.7 | 2.93 | 99 |
| Editing a document | 512 | 123.7 | 211.6 | 4.36 | 17 |
| Copying code | 512 | 124.0 | 188.1 | 3.71 | 1 |
| A real document | 63,981 | 103.6 | 124.8 | 3.27 | 49 |

```bash
IK2_KV=fp8 IK2_GATE_TILE=64 IK2_GATE_BF16=1 IK2_Q8_UNROLL=1 IK2_BATCH_PREFILL=1 IK2_DRAFT_CTX=65536 \
  build/maya-ik2 --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf --ctx 262144 --chunk 2048 --tokens @IDS.txt --gen 384 \
  --draft models/mtp.safetensors
```

Through the server new code runs at 182 to 207 tok/s greedy and about 205 at temperature 0.7. A coding agent (DeepSeek Harness) writing a 3-file landing page wrote its files at 150 to 167 tok/s.

With `--parallel 4` through the server (262,144 context, FP8 KV, no drafter), 4 concurrent 300-token prompts decode at ~205 tok/s aggregate against ~120 tok/s solo. On a batch of 96 GSM8K prompts end-to-end (including uncached prefills), 4 concurrent requests finish in 239.6 s (127.7 tok/s) against 393.1 s (78.2 tok/s) with `--parallel 1`.

llama.cpp `b12590` with the Inkling 2 pull requests, same card and file: 57.0 tok/s decode and 1,052 tok/s prefill of 4,096 tokens; 65,536 tokens deep 42.7 and 630.

Decode slows down with depth for a physical reason. 8 of the 48 layer visits attend over the full prefix, so every new token reads 16 KB of cache per token of context: 5.4 GB at 340K, on top of the 3.7 GB of weights.

## An 8 GB card

[`ik2-mini-8gb.json`](inkling2-mini/ik2-mini-8gb.json) is this fork's setting for a card with 8 GB: a 131,072-token context and the drafter, whose own context is limited to 16,384 positions (`IK2_DRAFT_CTX`). [`ik2-mini-8gb-nodraft.json`](inkling2-mini/ik2-mini-8gb-nodraft.json) is the same without the drafter. Both run the same GGUF on a card that holds only a part of the experts: the experts stay in pinned host memory (14.7 GiB of RAM), the GPU keeps a cache of them in the VRAM the rest leaves free (all of it but `IK2_ROOM_MIB`), and the CPU computes each missing expert from host memory while the GPU runs the cached ones. They read the GGUF in Unsloth's older layout (`Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`, renamed to `models/Inkling-2-Mini-UD-Q4_K_XL.gguf`); the commands are in the [README](../README.md#start-here).

The original project's 8 GB settings (a 16,384-token context, no drafter; the file of this name before the fork) were measured on a laptop with an RTX 5070 Laptop GPU (8 GB, PCIe 4.0 x8), a Ryzen 9 270 (AVX-512) and DDR5 that reads at 58 GB/s: 40 to 43 tok/s through the server on five chat prompts of 500 to 600 tokens, at a 16,384 token context. llama.cpp with its experts on the CPU gets 12.5 tok/s on the same laptop.

| Setting | What it does |
|---|---|
| `IK2_ROOM_MIB=512` | The VRAM left free beside the cache: 512 MiB instead of 2 GiB (the original file had 256; 512 leaves room for the desktop and a browser on a card that also drives them) |
| `IK2_DENSE=q8` | The dense weights as the GGUF's Q8_0 blocks: half the VRAM of the FP16 copy, which leaves more room for the cache |
| `IK2_UP_MS=5` | A copy over PCIe priced so high that the CPU computes every miss. A narrow link stalls the GPU on each copy |
| `IK2_CPU_Q8=1` | The CPU computes the Q8_0 experts of layers 20 to 23 too. Without it, a miss there waits for an 8 MB copy |
| `IK2_LAZY_CPU=1` | An expert still arriving from a background copy goes to the CPU, so the GPU does not wait for it |
| `IK2_LAZY_MAX=2`, `IK2_LAZY_PER=1` | At most 2 background copies in flight and 1 started per layer visit. The cache still follows the text: 84% hits against 49% with no copies |

The rest of the file is this fork's: `IK2_KV=fp8` (the KV cache in FP8) with `IK2_KV_LEND=1` (the K / V arrays' unused end lent to the expert cache), `IK2_CACHE_POLICY=schedule` (the cache's rule learnt from the routing), `IK2_DENSE4=head` (the LM head in 4 bits), `IK2_X_CACHE_BIAS=0.1` (routing that prefers the experts in VRAM, below), `IK2_SUFFIX=16` with `IK2_VERIFY_ONLY=1`, `IK2_GROUP_MMA=3` and `IK2_Q8_TILE=1` (verified copying in windows of up to 16 tokens, and the window's products on the tensor cores), and `--draft` with `IK2_DRAFT_CTX=16384` and `IK2_DRAFT_KV=fp8` (the drafter, its context limited, its cache in FP8). The file gives no `--threads` and no `--cache-gb`: the engine chooses both (below).

On the cache path a plain token's attention runs the resident path's fused launches (`IK2_TOK_MERGE`, on: a looped pass's messages in one launch, the convs as the products' epilogue, the MoE combine with its conv, the loop gates from their exact 16-bit copies - the same results bit for bit, +5% at an 8k context on an RTX 4060); `IK2_TOK_MMA` (on) moves its attention to the tensor cores too (+7% at 8k, +21% at 62k on plain tokens; a rounding-level change, `0` for the scalar kernels). A long prompt's layer-major passes keep each visit's dense matrices decoded across their sub-chunks (`IK2_W16_KEEP`, on: 4-5% of the prompt's time), and the slots the prompt borrowed come back filled with the experts it picked most (`IK2_REFILL`, on). docs/SETTINGS.md has the switches and their measurements.

The limits on that laptop, with the original settings: the CPU computes a miss at 37 to 41 GB/s of the 58 GB/s the RAM gives, and the GPU kernels of a token take about 15 ms. A longer context leaves less VRAM for the cache, so 32,768 tokens give about 36 tok/s and 65,536 about 32.

### What this fork adds on the 8 GB path

- The expert cache's rule learnt from the routing (`IK2_CACHE_POLICY=schedule`), and a cache bias that makes the router prefer the experts already in VRAM (`IK2_X_CACHE_BIAS`).
- The KV cache in FP8, its unused end lent to the expert cache (`IK2_KV=fp8`, `IK2_KV_LEND=1`).
- The LM head in 4 bits (`IK2_DENSE4=head`).
- Verified copying (`IK2_SUFFIX=16`, with a second copy source from the conversation's tool results and calls) and the drafter on the cache path, with drafting switched on and off from the model's own output (tool calls and code with it, prose without).
- Long prompts in layer-major passes that borrow cache slots, keep a visit's decoded matrices and fill the slots back with the experts the prompt picked most.
- A plain token's attention through the fused launches and the tensor cores (`IK2_TOK_MERGE`, `IK2_TOK_MMA`).
- Background copies chosen by how many of a call's tokens picked the expert (`IK2_LAZY_PICK`).
- A verify window's rows routed in order, each leaning towards the experts the earlier rows picked (`IK2_X_WIN_STEER`, off by default: see below).
- Values the engine now measures or reads on the machine it runs on: the number of threads, an expert's copy time (when `IK2_UP_MS` is not set), the CPU lane's kernels and their L1 blocking, the idle workers' wait, and the drafting controller's step times.

[SETTINGS.md](SETTINGS.md) has each switch, its default, its way back and its measurements.

### Measured on one machine

An RTX 4060 8 GB (PCIe 4.0 x8), an i5-12500 (6 cores, AVX2, no AVX-512) and 64 GB of DDR4. These are one machine's numbers. The fork's previous published state (commit c99ba3d with its own settings) against the current one (the settings of `ik2-mini-8gb.json`, measured with `--threads 7 --cache-gb 7` written out, which is what the engine chooses by itself on this machine); medians of one to five runs.

| Workload | before | now | change |
|---|---:|---:|---:|
| A 4,096-token prompt, with the drafter (s) | 21.86 | 3.98 | -81.8% |
| A 16,384-token prompt, with the drafter (s) | 87.60 | 11.87 | -86.4% |
| A 62,158-token prompt, with the drafter (s) | 338.98 | 52.92 | -84.4% |
| A 124,943-token prompt, with the drafter (s) | 701.32 | 163.07 | -76.7% |
| The replay of a recorded coding session (9 requests, 6,645 tokens forced), with the drafter (tok/s) | 70.93 | 79.46* | +12.0% |
| Generation after a 16,384-token prompt, with the drafter (tok/s) | 27.07 | 29.73* | +9.8% |
| A request that copies a function of a file it read into an edit call (1,051 tokens forced), with the drafter (tok/s) | 104.39 | 129.37* | +23.9% |
| The same request without the drafter (tok/s) | 68.90 | 125.89* | +82.7% |
| A recorded edit request (982 tokens forced), copy windows, without the drafter (tok/s) | 74.06 | 83.80* | +13.2% |
| A recorded request that writes a new program (4,448 tokens forced), copy windows, without the drafter (tok/s) | 45.18 | 51.06* | +13.0% |
| Plain tokens at a 7,785-token context (300 forced), without the drafter or windows (tok/s) | 40.92 | 46.63 | +14.0% |
| Plain tokens at a 62,158-token context (300 forced), without the drafter or windows (tok/s) | 30.92 | 39.60 | +28.1% |

Rows marked * were measured without the window steering (`IK2_X_WIN_STEER`, off by default), as the off side of a same-day alternating comparison, three runs each, with the program before the last review fixes; those do not touch these paths except the drafting controller's periodic plain-token check (about 0.1-0.2%). The two plain-token rows were measured with the build before its last two default changes (`IK2_SUP_ROOM`, `IK2_RNG_POS`) and without the steering, none of which acts on a plain token.

The whole way on the same machine, each state with its own settings (d79c829 had no drafter yet):

| Workload | the original project (27daec5, its 8 GB settings) | the fork at d79c829 | the fork at c99ba3d | now |
|---|---:|---:|---:|---:|
| The replay of the recorded coding session (tok/s) | cannot run it (no forced-token replay) | 42.87 | 70.93 | 79.46* |
| Plain tokens at an ~8k context (tok/s) | 22.18 | 41.22 | 41.23 | 47.20 |
| A 16,000-token prompt (s) | 86.75 | 86.50 | 86.86 | 11.74 |
| A 62,158-token prompt (s) | cannot run it (16K context) | 338.98 | 338.98 | 53.30 |

On this CPU (no AVX-512) the original project's CPU lane does not start, so its 8 GB settings run without it.

### Choosing the settings on another machine

The engine now chooses these itself, on the machine it runs on:

- The threads: one CPU-lane worker a physical core the process may use, plus the thread that drives the GPU (7 on the 6-core i5-12500, which measured best). `--threads N` still sets it.
- The cache's size: the free VRAM less `IK2_ROOM_MIB`. `--cache-gb` is not needed any more; on the RTX 4060 a value of 7 and no value gave the same 478 slots, and on a larger card a value only caps the cache.
- An expert's copy time, measured at load when `IK2_UP_MS` is not set.
- The CPU lane's kernels (AVX2 where it is there), their L1 blocking and the idle workers' wait; the drafting controller's step times; the refill after a prompt, the plain-token path, and how much a long prompt borrows from the cache and how much it keeps back.

These stay in the file, with how to choose them:

- `IK2_UP_MS=5` prices a copy so high that the CPU computes every miss. Keep it on a narrow link (x8, or PCIe 3.0): on the RTX 4060 (PCIe 4.0 x8) urgent copies in a window cost the GPU as much as they save the CPU lane (0.6 ms measured the same as 5, 0.4 ms 2.8% slower). On a x16 link try leaving it out (the measured copy time) and compare a recorded session's replay.
- `IK2_LAZY_MAX=2`, `IK2_LAZY_PER=1`: the background copies in flight and the copies started a layer visit. On the x8 link each copy in flight slowed the next visit's attention; on a x16 link try 0 (no limit) against these with a session replay.
- `IK2_ROOM_MIB=512`: the VRAM left after the cache for other programs and late allocations. Keep 512 or more on a card that also drives the desktop; 256 is enough on a card with no display.
- `--chunk 512`: a prompt's sub-chunk, and with it the size of the work areas. 512 keeps them small on 8 GB; on 16 GB 1024 to 2048 may shorten prompts (measure a 16k prompt).
- `IK2_X_CACHE_BIAS=0.1`: speed against exactness, below.
- `--draft`, `IK2_DRAFT_CTX=16384`, `IK2_DRAFT_KV=fp8`: the drafter (the default setting is the one with it). On a larger card the drafter's whole context (`IK2_DRAFT_CTX` left out) costs about 0.5 GB more and gives slightly better drafts at long contexts.
- The CUDA architecture is a build choice, not a setting: 86 for an RTX 30 card, 89 for an RTX 40, 120 for an RTX 50, `"86;89"` for both of the first two (no slower on the RTX 4060). Without `CMAKE_CUDA_ARCHITECTURES` the build targets 120, which does not run on an older card. `tools/local-optimization/build.sh` takes it from `IK2_CUDA_ARCH` (default `native`: only the build machine's kind of card).

### Not run on other hardware

All of the above was measured on the one machine named above. Not run:

- An RTX 30 card (sm_86). An `"86;89"` build compiles and runs its sm_89 code on the RTX 4060 at the same speed; on sm_86 itself nothing has run. There the FP8 conversions of the KV cache and of the tensor-core attention are done in software (from reading the code; not measured).
- A CPU with AVX-512: the AVX2 kernels are the default there too, and `IK2_CPU_ISA=avx512` has not been compared with them on such a CPU.
- A card with more than 8 GB: how much a long prompt borrows (`IK2_SUP_LEND`), the cache without `--cache-gb`, a longer `--chunk`, and the fallback from the resident path to the cache path are checked by reading the code only.
- 32 GB of RAM: the experts take 14.7 GiB of pinned memory, and about 17 to 19 GiB in use is expected (an estimate).
- A PCIe 3.0 link, a CPU without WAITPKG (before Alder Lake), a CPU with a 32 KB L1D, or one with 4 cores: the copy time, the idle wait, the L1 blocking and the thread count are chosen for them as described, but they have not run there (the idle wait without WAITPKG was emulated on this CPU).

### Speed against exactness

Two switches change which experts the model routes to, and so its output beyond rounding:

- `IK2_X_CACHE_BIAS=0.1` (in the file) makes the router prefer the experts in VRAM. `"IK2_X_CACHE_BIAS": "0"` (or leaving the line out) turns it off. Measured without the drafter, on forced tokens with copy windows, with the window steering off: the recorded edit request 82.64 -> 62.10 tok/s, the request that writes a new program 50.96 -> 42.53, Hungarian prose 47.54 -> 40.28. The KL against the deterministic mode falls with it from 0.0011 to 0.0003 on the edit request, from 0.0093 to 0.0043 on the new program and from 0.0297 to 0.0076 on prose.
- `IK2_X_WIN_STEER` leans a verify window's rows towards the experts its earlier rows picked. It is off by default; `"IK2_X_WIN_STEER": "0.1"` in `env` turns it on. With the cache bias 0.1, 0.1 gives +7% on the coding session's replay with a recorded schedule (74.93 -> 80.13 tok/s), 78.50 -> 85.73 on its adaptive replay with the drafter, 129.54 -> 143.41 on the request that copies a function into an edit call and 29.92 -> 32.98 on generation after a 16k prompt, and its KL against the deterministic mode stayed within the spread of runs without it (on the edit request 0.0011 with it, 0.0012 without). But on a real coding task through a coding agent (writing a small game, 26 runs each way) the task was not faster: the games worked in 23 of 26 runs both ways, the model changed its first version of the file 1.96 times a run against 1.19 (p = 0.04) and took 89.3 s of model time against 82.1 (p = 0.25), while its tokens came 8% faster. The replays feed a fixed token sequence and cannot show the extra repair steps.

## How it works

Inkling 2 Mini is a 26B MoE: 24 layers of weights, 128 experts each (8 per token), and layers 6 to 17 run 3 times, which makes 48 layer visits per token. 40 visits use a sliding window of 1,024 keys, 8 see everything.

**Everything in VRAM.** The experts are 14.7 GiB and the dense weights 1.1 GiB as the GGUF's Q8_0 blocks. On a 24 GB card that leaves room for the KV cache, so a token needs nothing from the host between its embedding and its logits. The router's picks are resolved on the device through a table of pointers, and the 781 kernel launches of a token replay as one CUDA graph.

**NVFP4 without FP4 hardware.** The experts of layers 0 to 19 are 4-bit codes with one scale per 16 values. The kernel loads the codes straight from VRAM, turns them into FP16 in registers (a code times its scale is exact in FP16) and hands them to the tensor cores, which sum in FP32. No decoded copy is ever stored. The input goes in as 2 FP16 parts in 2 of the 8 tensor core columns, which costs nothing and gives back the precision of an FP32 input.

**Weights in flight.** The first tensor core kernel was slower than the scalar one: 100 tok/s against 118. A warp waits for a block's bytes before it asks for the next ones, so the speed of a kernel here is set by how many bytes are requested at once. With 8 warps on the same 16 rows, each taking its own stride of the row, the same code runs at 745 GB/s.

**Attention at memory speed.** A token's attention runs on the tensor cores, a warp at a time straight from the cache into registers: 846 GB/s over an FP16 cache, 776 GB/s over FP8.

**Fewer launches.** Every kernel launch costs 2 µs or more whatever it does. Convs ride the products before them, a looped layer's q, k and v products are one launch, the loop's messages for all 12 core layers are one launch per pass: 1,404 launches per token became 781.

**The drafter's window.** Thinking Machines' drafter (3 layers, fed by the model's stream at visits 5, 23 and 41 and its final hidden) guesses the next tokens, and the model checks the anchor and the guesses in one pass. That pass has its own path: positions read from the device, the window's expert picks grouped on the GPU so an expert is read once for all the tokens that picked it (5 tokens read 2.7 times one token's experts, not 5), the attention reading each key once for the window's queries, the short convs' histories recorded and rolled back in one launch for the rejected tokens, one CUDA graph per window size. 5 tokens cost 15.6 ms against 7.8 ms for one, and 40.8 ms through the general prompt path. Sampled output stays exact: a guess is accepted with the model's probability of it, otherwise the model's distribution without it is sampled.

**Prefill** decodes the experts a chunk needs to FP16 and runs cuBLAS GEMMs, with a flash attention kernel that reads the FP8 cache. Short prompts up to 96 tokens take a path that reads each expert once for up to 8 of its tokens.

What I tried that didn't help:

* **The drafter through the general prompt path.** A window of 5 cost 41 ms there (the expert groups built on the host, a sync per layer): code 66 tok/s. It needed the window path above.
* **A drafter context cut to the last 16K positions.** Faster drafting on long contexts, but on a 64K document 2.24 tokens per window against 3.07 with the whole context.
* **A vocabulary shortlist in the drafter's Markov head.** The same time, fewer tokens accepted.
* **Skipping V reads for small attention weights.** The model's global attention is spread out: 0.0% of the steps could be skipped on a real 64K text.
* **Asking for more bytes ahead in the dense Q8 kernels.** They already run at 715 GB/s, the memory's limit.
* **Approximating the expert input with 2 int8 parts and DP4A.** 125 tok/s, but 71 of 96 on GSM8K against 73.

## Quality

* 96 GSM8K questions, greedy, reasoning off: 73 solved with the scalar expert kernels, 74 with the tensor core ones (3 lost, 4 gained).
* 399 forced tokens of real text with an FP16 cache, tensor core experts against scalar: median KL 5.7e-5, the same top token on 394. The model is sensitive on this text: the tensor core attention against its scalar kernel gives 1.7e-4 and 393.
* The drafter's window against the general prompt path on the same tokens, FP16 cache: KL about 5e-8 per row (up to 5e-4 at near router ties). 96 GSM8K questions, greedy: 77 solved with the drafter, 74 without.
* Batched `--parallel 4` decode against solo `forward()` on identical tokens, FP16 cache (`IK2_SLOTS_CHECK=32`, 125 token-rows across `B=2..4`): median KL ~3e-8 per row (up to 3.5e-4 at near router ties), 0 argmax disagreements. On 96 GSM8K questions, greedy, FP8 cache (no drafter): 90 solved with `--parallel 4` (4 concurrent) against 89 with `--parallel 1`.
* An FP8 cache against FP16: median KL 1.1e-3. Any 2 FP8 runs drift apart within a few tokens, because a difference of 1e-5 flips codes of a 3-bit mantissa. That is the cache format, not a bug.
* Tool calls: the model sometimes writes its call as `{"name":"read_file"args":{...}}`, with the comma and the quote
  before `args` left out. llama.cpp writes the same call on the same prompt (its chat endpoint hides it with a
  tool-call grammar), and an FP8 cache flips into it on a few more prompts. The server reads such a call as the call
  it is ([#2](https://github.com/alesha-pro/maya-inkling-mini/issues/2)).
* The float64 reference `ref/inkling2.py` agrees with llama.cpp on 47 of 47 top tokens, and the engine with the reference on 45 to 46 of 47.

## What else is in the tree

The branch also carries experimental code that the configs above leave off: a 1,048,576 token context with experts swapped between RAM and VRAM (about 9 tok/s at that depth), a CPU lane for expert products on AVX2 hosts and verified copying of text from the prompt for edits (`IK2_SUFFIX`, which the drafter replaces). They are described in [INKLING2.md](INKLING2.md), section 8.

## Credits

[Project Maya](https://github.com/mw00/project-maya) by Peasant Smith and the Maya contributors is the base, and `maya-ik2` began as the Inkling 2 Small engine of Maya's pull requests #981 and #1079. [Strata](https://github.com/Niko1221/Strata) by Niko1221 is where Maya came from. The model is by [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini), the GGUF by [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), ggml and `mtmd` by the llama.cpp authors. The Windows / CUDA 13 build and two-GPU expert parallel are by [@cobra91](https://github.com/cobra91), Windows MSVC hardening by [@PrasoonPratham](https://github.com/PrasoonPratham) (#3), the 8 GB card path by [@ImagineNotChetng](https://github.com/ImagineNotChetng) (#4), `--parallel` continuous batching by [@joeldeteves](https://github.com/joeldeteves) (#5), the AMD HIP build by [@DeseretSaint](https://github.com/DeseretSaint) (#7), and Windows `serve_multi` plus `IK2_SLOT_KEEP` conversation caching by [@mkultraware](https://github.com/mkultraware) (#10, #11).
