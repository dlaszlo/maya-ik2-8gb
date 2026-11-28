# This fork: Inkling 2 Mini on an 8 GB card

This repository is a fork of [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) that works on running Inkling 2 Mini on a card with 8 GB of VRAM, where most of the experts stay in host memory. It adds a learnt expert cache with routing that prefers the experts in VRAM, an FP8 KV cache lent to the experts, verified copying and the official drafter on that path with drafting switched by the model's own output, long prompts in layer-major passes, the fused and tensor-core attention for a plain token, and settings the engine measures on the machine it runs on. The original project's README follows below this section, unchanged except where it described the old `ik2-mini-8gb.json`; the guide's [An 8 GB card](docs/INKLING2-MINI.md#an-8-gb-card) has the details, the measurements and how to choose the settings on another machine.

Measured on one machine (an RTX 4060 8 GB, an i5-12500, 64 GB of DDR4), with the settings of [`ik2-mini-8gb.json`](docs/inkling2-mini/ik2-mini-8gb.json):

| Workload | the fork's previous published state (c99ba3d) | now |
|---|---:|---:|
| A 16,384-token prompt, with the drafter (s) | 87.60 | 11.87 |
| A 124,943-token prompt, with the drafter (s) | 701.32 | 163.07 |
| The replay of a recorded coding session, with the drafter (tok/s) | 70.93 | 79.46* |
| A request that copies a function of a file it read into an edit call, with the drafter (tok/s) | 104.39 | 129.37* |
| Plain tokens at a 7,785-token context, without the drafter (tok/s) | 40.92 | 46.63 |

Rows marked * were measured without the window steering (`IK2_X_WIN_STEER`, off by default), three alternating runs each, with the program before the last review fixes (which do not touch these paths except the drafting controller's periodic plain-token check, about 0.1-0.2%). On the same machine the original project's 8 GB settings decode plain tokens at an ~8k context at 22.18 tok/s, this fork's at 47.20 (a separate measurement of the same workload).

## Start here

What it needs: Linux, an NVIDIA card of the RTX 30 series or newer with at least 8 GB (run so far on an RTX 4060 8 GB only), CUDA 12.8 or newer, CMake 3.24 or newer, a C++ compiler and Python 3.10 or newer. The model file takes 17.6 GB on disk; the experts take 14.7 GiB of host memory while it runs, so plan for 32 GB of RAM.

**1. The source and the Python packages.**

```bash
git clone https://github.com/dlaszlo/maya-ik2-8gb.git
cd maya-ik2-8gb
python3 -m venv .venv && . .venv/bin/activate
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
```

**2. The build.** `CMAKE_CUDA_ARCHITECTURES` depends on the card's generation: 86 for the RTX 30 series, 89 for the RTX 40, 120 for the RTX 50. On its first run CMake also downloads a pinned llama.cpp version, whose helper library the engine uses.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target maya-ik2 -j 6
```

Or `IK2_CUDA_ARCH=89 IK2_BUILD_DIR=build tools/local-optimization/build.sh` (the script's header lists its other variables). With several CUDA toolkits or compilers on the machine, tell CMake which to use: `-DCUDAToolkit_ROOT=...`, `-DCMAKE_CUDA_COMPILER=.../bin/nvcc`, `-DCMAKE_CXX_COMPILER=g++-13`, `-DCMAKE_CUDA_HOST_COMPILER=g++-13`. On Ubuntu 26.04 (glibc 2.43) one CUDA 13.0 header clashed with glibc: in `targets/x86_64-linux/include/crt/math_functions.h` the declarations of `rsqrt` and `rsqrtf` needed `noexcept (true)` at their end.

**3. The model, the drafter and the tokenizer.** Unsloth's repository holds the model files in two layouts. maya-ik2 reads the older one, which is in the `Old_Support` folder with the extension `.gguf_file`; download it and rename it. The third command downloads the drafter from the model maker's own repository (0.6 GB); the setting without the drafter does not need it. The fourth writes the tokenizer files the server reads from the model file.

```bash
hf download unsloth/Inkling-2-Mini-GGUF Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file --local-dir models
mv models/Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file models/Inkling-2-Mini-UD-Q4_K_XL.gguf
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check
```

**4. The settings.** [`docs/inkling2-mini/ik2-mini-8gb.json`](docs/inkling2-mini/ik2-mini-8gb.json) is the setting with the drafter (the one for coding), [`ik2-mini-8gb-nodraft.json`](docs/inkling2-mini/ik2-mini-8gb-nodraft.json) the same without it. To leave the model's routing as it computes it, set `"IK2_X_CACHE_BIAS": "0"` in `env`, at a cost in speed (measured in the guide); the window steering (`IK2_X_WIN_STEER`) is off unless set.

**5. Start and try.** The server loads the model in about a quarter of a minute. It then serves a chat page at `http://127.0.0.1:8093/` and an OpenAI-compatible API under `/v1`, and prints the speed after every answer.

```bash
python serve/server.py --engine maya --config docs/inkling2-mini/ik2-mini-8gb.json --host 127.0.0.1 --port 8093
```

The verified copying shows on a request that rewrites a file. The program below sends the repository's own 116-line `chat.py` to the model with the request to rename a function and give back the whole file. Save it as `edit-test.py` in the repository's root and run `python3 edit-test.py` from another terminal in that folder; the server's `done:` line shows the speed.

```python
import json, time, urllib.request
src = open("chat.py").read()
ask = ("Rename the function `stream` to `stream_chat` everywhere in this file. Reply with the complete "
       "updated file in one ```python block, nothing else.\n\n```python\n" + src + "```")
body = {"model": "inkling-2-mini", "max_tokens": 4000, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": ask}]}
req = urllib.request.Request("http://127.0.0.1:8093/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t0 = time.time()
out = json.load(urllib.request.urlopen(req))
n = out["usage"]["completion_tokens"]
print(out["choices"][0]["message"]["content"][-300:])
print(f"{n} tokens in {time.time() - t0:.1f} s")
```

Then read the guide's [An 8 GB card](docs/INKLING2-MINI.md#an-8-gb-card).

---

<h1 align="center">Inkling 2 Mini on ONE RTX 3090: 128 tok/s plain, up to 212 with DSpark</h1>

<p align="center"><b>Thinking Machines' 26B looped MoE, all of it in 24 GB of VRAM. 126 to 128 tok/s plain decode, 182 to 207 tok/s through the HTTP server on new code and up to 212 tok/s on edits with the official DSpark drafter, 2,742 tok/s prefill, up to 344K context, images and tools. llama.cpp gets 57 tok/s on the same card. Also runs on 8 GB GPUs at ~41 tok/s, Linux and Windows, NVIDIA CUDA and AMD HIP, with continuous batching (<code>--parallel</code>) and host-RAM conversation caching (<code>IK2_SLOT_KEEP</code>).</b></p>

<p align="center">
<a href="docs/INKLING2-MINI.md"><b>Read the guide</b></a> ·
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="https://huggingface.co/unsloth/Inkling-2-Mini-GGUF"><b>Weights on Hugging Face</b></a>
</p>

| Text, greedy (1× RTX 3090) | Plain decode, tok/s | With DSpark drafter, tok/s | llama.cpp b12590 |
|---|---:|---:|---:|
| Prose | 126 | 131 | 57.0 |
| New code | 125 | 149 (HTTP server: 182 to 207) | |
| Editing a document | 124 | 212 | |
| Copying code | 124 | 188 | |
| A 64K token document | 104 | 125 | 42.7 (65,536 deep) |

One RTX 3090 at a 300 W limit, Unsloth `UD-Q4_K_XL`, FP8 KV cache, a cold prompt every time. Short-prompt plain decode hits 128.7 tok/s CLI (129.5 tok/s over HTTP). Prefill runs at 2,742 tok/s on 4K tokens, 2,361 on 64K and 2,079 on 128K. Every launch and log is in the [guide](docs/INKLING2-MINI.md#numbers).

## What you get

* **`maya-ik2`**, an engine for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): the 24 layers, the loop (layers 6 to 17 run 3 times, 48 layer visits per token), the relative bias, the short convs and the attention residuals.
* **The whole model stays in 24 GB VRAM.** All 3,072 experts (14.7 GiB), the dense weights and an FP8 KV cache fit on one 24 GB card: 344,064 tokens without the drafter, 262,144 with it. Nothing is read from RAM or disk while it answers.
* **Runs on 8 GB GPUs too (~41 tok/s with the original project's 8 GB settings).** Those settings keep the experts in pinned host RAM with a VRAM cache and compute cache misses (both NVFP4 and Q8_0 layers) on the CPU without stalling the GPU. Measured 40 to 43 tok/s at 16K context on an RTX 5070 Laptop 8 GB (vs 12.5 tok/s in llama.cpp on the same laptop). In this fork [`ik2-mini-8gb.json`](docs/inkling2-mini/ik2-mini-8gb.json) is another file (131K context, the drafter): its numbers are at the [top of this page](#this-fork-inkling-2-mini-on-an-8-gb-card) and in the guide's [An 8 GB card](docs/INKLING2-MINI.md#an-8-gb-card).
* **Speculative decoding with the official DSpark drafter.** Thinking Machines ships a 3-layer DSpark drafter (`mtp.safetensors`) with the model. The engine verifies 2 to 8 tokens at a time in one CUDA-graphed pass and drafts only when that pays: 182 to 207 tok/s through the server on new code, up to 212 tok/s on edits, while prose stays as fast as plain decode. Greedy and sampled output stay exact.
* **Continuous batching (`--parallel N`) and conversation caching (`IK2_SLOT_KEEP`).** Pass `--parallel N` (2 to 8, single GPU) to serve concurrent requests over a shared paged global KV pool (~205 tok/s aggregate for 4 concurrent 300-token prompts on one 3090; DSpark still kicks in when 1 slot is decoding). On the default `--parallel 1` path, `IK2_SLOT_KEEP` (default `8`) parks displaced conversations (KV, conv histories, sliding windows, and drafter state) in host RAM so interleaved agent calls restore a 54.5K-token chat in ~70 ms instead of re-prefilling for 12+ seconds.
* **The original weights.** The experts of layers 0 to 19 are Thinking Machines' own NVFP4 bits, the way Unsloth's GGUF carries them. A 3090 has no FP4 hardware, so the engine decodes the 4-bit codes in registers and feeds the tensor cores.
* **Linux, Windows (MSVC / CUDA 13), and AMD (HIP).** Native Windows builds work out of the box (including `--parallel` serving and 64-bit safetensors offsets), and AMD GPUs build via ROCm/HIP (`-DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON`).
* **Images, tools, reasoning control, streaming** through OpenAI and Anthropic compatible APIs on `/v1`.

## Quick start

Linux or Windows (MSVC), an NVIDIA GPU (`sm_80` or newer, CUDA 12.8+ / 13.x; 24 GB for full resident VRAM or 8 GB+ with `ik2-mini-8gb.json`) or an AMD GPU with ROCm/HIP, CMake 3.21+, Ninja, and Python 3.10+.

```bash
git clone https://github.com/alesha-pro/maya-inkling-mini && cd maya-inkling-mini
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub

# the engine (NVIDIA CUDA; set CMAKE_CUDA_ARCHITECTURES to your GPU, e.g. 86, 89, 120)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j 24 --target maya-ik2

# the image encoder (skip it for text only)
git clone --depth 1 -b b12590 https://github.com/ggml-org/llama.cpp third_party/llama.cpp-b12590
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp-b12590
cmake --build build-vision -j 24 --target maya-vision

# the weights (17.6 GB), the drafter (0.6 GB) and the tokenizer files
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check

python serve/server.py --engine maya --config docs/inkling2-mini/ik2-mini.json --host 127.0.0.1 --port 18000
```

For an **AMD GPU (HIP)**, configure with `-DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON -DSTRATA_PREFILL_MMQ=ON` and your `AMDGPU_TARGETS` / `CMAKE_HIP_ARCHITECTURES` (for example `gfx1201`). See the [guide](docs/INKLING2-MINI.md#quick-start) for Windows MSVC and AMD HIP build flags.

Then talk to `http://127.0.0.1:18000/v1` with any OpenAI or Anthropic client, model `inkling-2-mini`. There are 6 configs in [`docs/inkling2-mini/`](docs/inkling2-mini/): the default (`ik2-mini.json`: DSpark drafter, 262K context, CPU vision), longest context (`ik2-mini-long.json`: 344K, no drafter), text only (`ik2-mini-text.json`), GPU vision (`ik2-mini-gpu-vision.json`), and 8 GB GPUs (`ik2-mini-8gb.json`, this fork's: 131K context with the drafter, and `ik2-mini-8gb-nodraft.json` without it; the ~41 tok/s above is the original project's 16K setting, this file's numbers are at the [top of this page](#this-fork-inkling-2-mini-on-an-8-gb-card)). Add `"--parallel", "4"` to `args` in a config to serve concurrent requests.

## Why it's faster than llama.cpp

llama.cpp runs about 7,350 kernel launches per token for this model. A token here is 757 launches replayed as one CUDA graph, and the GPU never waits for the host between the embedding and the logits.

After that a token costs what its weights weigh: 3.7 GB read from VRAM, half of it experts. So the kernels are built around memory speed. Attention reads the KV cache at up to 846 GB/s, the NVFP4 experts go through the tensor cores at 745 GB/s, and an FP8 cache beats FP16 deep in a context because it is half the bytes.

The drafter's window has its own path: the tokens' expert picks are grouped on the GPU so an expert is read once for all the tokens that picked it, and the window runs as one graph too. 5 tokens cost 15.6 ms against 7.8 ms for one.

The [guide](docs/INKLING2-MINI.md#how-it-works) has the details, and what I tried that didn't work.

## Quality

The engine computes the model the GGUF holds, no pruning and no requantizing. On 96 GSM8K questions, greedy: 74 solved with plain decode and 77 with the drafter (the drafter only changes which pass computes a token, so the difference is noise). Against the float64 reference in `ref/inkling2.py` the engine picks the same top token on 45 to 46 of 47 positions, and the reference agrees with llama.cpp on 47 of 47. Batched `--parallel 4` decode matches solo `forward()` with median KL ~3e-8 and 0 argmax disagreements across 125 checked rows (`IK2_SLOTS_CHECK=32`).

## Limits

* `--parallel N` (2 to 8 concurrent requests) is single-GPU and non-managed KV only; DSpark speculates when 1 slot is active and switches to batched decode when 2+ run together. Two GPUs run as expert parallel (`IK2_EP=1`) or tensor-parallel experts (`IK2_TP=1`) with `--parallel 1`, and the drafter runs on one GPU. `IK2_SLOT_KEEP` currently applies to `--parallel 1`.
* It reads `UD-Q4_K_XL` only. `UD-Q8_K_XL` keeps the last 4 layers' experts in BF16 and the engine doesn't load them.
* Decode slows down with depth, because 8 of the 48 layer visits attend over the full prefix: 16 KB of cache per token of context is read for every new token.
* The drafter helps code, edits and structured text. On free prose it accepts about 2 tokens per window and the engine mostly decodes plain.
* The image encoder runs on the CPU in the default configs. A new image takes about 4.5 s on a 48-core EPYC, the same image again 0.5 s.
* Tested hardware: Linux on RTX 3090 (with `gpu-unlock`, Ubuntu 22.04, driver 610.43) and AMD RX 9070 XT (`gfx1201`, ROCm 10.2.0 via HIP); Windows 11 (MSVC + CUDA 13.5) on RTX 4090, RTX 5090, RTX 5070 Laptop 8 GB, and dual RTX 5080 + RTX 4060 Ti. On `main`, the AMD HIP build uses the compatibility / emulated matrix-core path.

## About this repo

This is [Project Maya](https://github.com/mw00/project-maya) v1.1.70, the engine family by Peasant Smith ([@mw00](https://github.com/mw00)) and the Maya contributors, which grew out of [Strata](https://github.com/Niko1221/Strata) by Niko1221. `maya-ik2` started as the Inkling 2 Small engine from Maya's pull requests [#981](https://github.com/mw00/project-maya/pull/981) and [#1079](https://github.com/mw00/project-maya/pull/1079). This branch adds the loop, the path that keeps every expert in VRAM, the tensor core kernels for attention and experts, FP8 KV for prefill, GPU sampling candidates, speculative decoding with the official drafter, and the Mini profile of the server.

Community contributions merged here:
* [@cobra91](https://github.com/cobra91): initial Windows / CUDA 13 port and two-GPU expert parallel.
* [@PrasoonPratham](https://github.com/PrasoonPratham): Windows MSVC hardening (`SIGUSR1`, 64-bit offsets, `PrefetchVirtualMemory`, `VirtualAlloc`, CMake UTF-8 & Threads, [#3](https://github.com/alesha-pro/maya-inkling-mini/pull/3)).
* [@ImagineNotChetng](https://github.com/ImagineNotChetng): 8 GB GPU cache + CPU miss path at ~41 tok/s and `ik2-mini-8gb.json` ([#4](https://github.com/alesha-pro/maya-inkling-mini/pull/4)).
* [@joeldeteves](https://github.com/joeldeteves): native `--parallel` continuous batching with paged global KV ([#5](https://github.com/alesha-pro/maya-inkling-mini/pull/5)).
* [@DeseretSaint](https://github.com/DeseretSaint): AMD HIP build and compatibility layer for `maya-ik2` ([#7](https://github.com/alesha-pro/maya-inkling-mini/pull/7)).
* [@mkultraware](https://github.com/mkultraware): Windows `serve_multi` build fix ([#10](https://github.com/alesha-pro/maya-inkling-mini/pull/10)) and host-RAM conversation caching (`IK2_SLOT_KEEP`, [#11](https://github.com/alesha-pro/maya-inkling-mini/pull/11)).

Most of the core work is offered upstream in [mw00/project-maya#1095](https://github.com/mw00/project-maya/pull/1095). The rest of Maya (GLM-5.3, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-flash and the app around them) is still in the tree but isn't maintained here: use [upstream Maya](https://github.com/mw00/project-maya) for those.

Weights: [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its drafter by Thinking Machines, GGUF by [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).

## License

The code is MIT, as upstream ([LICENSE](LICENSE)). The model weights are Apache 2.0.
