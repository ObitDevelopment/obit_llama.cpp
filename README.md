# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Obit Mallard (this fork, branch `mallard`)

This fork adds `LLM_ARCH_MALLARD` for Obit Mallard 1.0 (9B; the 27B uses the same arch). Mallard is Qwen3.5's hybrid
with its full-attention layers converted to an MLA latent cache read through a DSA lightning indexer (top-4096 keys).
The design, parity numbers and quantization rules are in [MALLARD.md](MALLARD.md).

**Status (2026-12-01): beta, Mallard 1.0.** Correct as far as we have tested it; not yet speed-optimized.

Release checks, run on an NVIDIA A40 with both sizes at UD-Q4_K_XL:

| check | 9B | 27B |
|---|---|---|
| wikitext-2 perplexity at 8k / 32k context, this fork on Mallard | 6.79 / 7.11 | 6.36 / 6.31 |
| same, stock llama.cpp on stock Qwen (3.5-9B / 3.8-27B) | 6.97 / 7.29 | 6.69 / 6.46 |
| passcode found at 10% / 50% / 90% of a long prompt | 3 / 3 at 101k tokens | 3 / 3 at 64k tokens |
| llama-server defaults (4 slots, unified KV), 4 concurrent long prompts | each slot correct, same answers as `-np 1` | same |

- **A new user's path:** a fresh clone, the build command below, and `llama-server -m <gguf>` with nothing else.
  - This works for both sizes on the real card and on simulated 24 / 16 / 12 GB cards. Every one of them starts with the
    full 262k context and the default 4 slots, with all layers on the GPU: 7.7 GiB for the 9B and 20.3 GiB for the 27B.
  - A 100k-token prompt at 262k context, all layers on the GPU, `-np 1`: peak GPU memory 7.6 GiB (9B) and 19.8 GiB
    (27B). Prefill runs in bounded blocks, so the scratch memory stays small at any context.
  - llama-completion, llama-cli, llama-bench, llama-perplexity, llama-imatrix and llama-quantize have been run.
- **CPU:** the tiny-model parity gate passes. Real-model CPU speed is untested.
- **Other backends:** Metal, Vulkan, ROCm and SYCL are untested. The graph uses only stock ggml ops, but some (top-k
  over the whole cache) may fall back to the CPU there.
- **Port exactness (strict bar G1): missed.** fp8emu KL vs the HF release is 1.6e-3 at 8k and 2.2e-3 at 32k (9B,
  H100). That is above the bar derived from the qwen35 floor, but it is the release's own level against itself at a
  different prefill chunking (1.9e-3 / 2.1e-3). Expect 4-bit latent noise of that size; FORMAT.md §8 has the
  reference's own floors. Decode-vs-prefill (G3) passes on the H100.
- **Speed (A40, 9B UD-Q4_K_XL, `-ngl 99`):** decode is at parity with stock llama.cpp on stock Qwen at 8k and faster
  from 32k on; prefill is slower. The full table, with stock llama.cpp, this fork and the hardware limit side by side,
  is in [MALLARD.md, Performance](MALLARD.md#performance).
  - tg128 at depth 0 / 8k / 32k / 131k: this fork 84 / 82 / 81 / 75 tok/s; stock llama.cpp on Qwen3.5-9B
    88 / 84 / 75 / 52; the limit for Mallard on the A40 108 / 108 / 107 / 105. The 27B: 28.7 / 28.4 / 28.1 / 27.0
    against 30.0 / 29.1 / 27.0 / 20.7.
  - Decode reads only the top-4096 selected latent rows (the decode gather, on by default;
    `LLAMA_MALLARD_DECODE_GATHER=0` restores the whole-cache read, 8.8 tok/s at 32k).
  - Prefill runs in blocks of prompt rows, so its scratch memory stays small at any context (MALLARD.md section 1.2).
    pp512 at 8k / 32k / 131k depth is 1,759 / 559 / 214 tok/s on the 9B and 641 / 211 / 103 on the 27B.
  - Several server slots share one cache, and every decode step currently scans all of it. So 4 busy slots give about
    the same total throughput as 1.
  - Decode runs on fused CUDA kernels: indexer score + top-k over the stored keys, and one sparse-attention read of
    the selected q4_1 rows (`LLAMA_MALLARD_FUSED_INDEXER=0` / `LLAMA_MALLARD_FUSED_ATTN=0` restore the stock ops).
    Fused prefill kernels are in progress.
- **Long-context logit checks:** a few copy-heavy positions are very sensitive to engine noise, in the HF release too.
  A chunk-size change alone moves the release's own logits by KL 0.36 on one 32k row. Compare engines over several
  rows (MALLARD.md section 7, item 9).
- **Speculative decoding:** Qwen's own MTP head drafts for Mallard unchanged (1.33x on the 9B, 1.80x on the 27B on
  an A40; MALLARD.md section 6.1). On a 24 GB card the 27B with the draft model starts at 71k context with the
  default 4 slots; add `-np 1 -c <n>` to choose the context yourself.
- **Not supported:** flash attention (forced off for the Mallard layers), context shift / K-shift.
- **Untested:** session save / restore, multi-GPU splits.

```sh
# build (CPU: drop -DGGML_CUDA=ON; sm_86 = RTX 30xx / A40, sm_89 = RTX 40xx, sm_90 = H100)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;90" -DGGML_NATIVE=OFF
cmake --build build -j 16 --target llama-completion llama-quantize llama-imatrix llama-perplexity llama-bench \
    llama-mallard-logits llama-mallard-cachefmt

# convert the HF release (BF16 keeps its bf16 weights bit-exact); this tree's gguf-py is picked up automatically
python convert_hf_to_gguf.py /path/to/Obit-Mallard-1.0-9B --outtype bf16 --outfile Obit-Mallard-1.0-9B-BF16.gguf
# quantize (Mallard's MLA / indexer tensors stay at Q8_0; UD 3.1 recipes: MALLARD.md section 5)
build/bin/llama-quantize Obit-Mallard-1.0-9B-BF16.gguf Obit-Mallard-1.0-9B-Q8_0.gguf Q8_0

# run (the full 262k context: about 8 GiB of GPU memory for the 9B at Q4, 20 GiB for the 27B)
build/bin/llama-completion -m Obit-Mallard-1.0-9B-Q8_0.gguf -c 262144 -ngl 99 -p "..."
```

Cache flags. The cache has three parts per converted layer:
- the latent + rope-key row, set by `-ctk`;
- the k-norm scalars, always f32;
- the indexer keys, set by `-ctv`.

Bytes per token for the 9B, which has 8 converted layers (llama.cpp logs the types at load as `mallard cache: ...`):

| setting | latent + rope keys | indexer keys | B / token (9B) | at 131k / 262k |
|---|---|---|---|---|
| default (`-ctk` / `-ctv` left at f16) | q4_1 (FORMAT.md rounding) | q8_0 | 6,336 | 0.83 / 1.66 GB |
| `LLAMA_MALLARD_IX_CACHE=fp8emu` (parity reference: FORMAT.md FP8 E4M3 keys, emulated, held in f32) | q4_1 | FP8 values in f32 | 9,344 | 1.22 / 2.45 GB |
| `LLAMA_MALLARD_KV_EXACT=1 -ctk f32 -ctv f32` (no cache rounding; `KV_EXACT` takes `-ctk` / `-ctv` literally) | f32 | f32 | 36,992 | 4.85 / 9.70 GB |
| for scale: the release's FORMAT.md records | q4_1 | FP8 E4M3 | 6,288 | 0.82 / 1.65 GB |
| for scale: stock Qwen3.5-9B, f16 K/V | | | 32,768 | 4.29 / 8.59 GB |

The Gated-DeltaNet state is a constant on top, the same as Qwen3.5's.

Other switches:
- `LLAMA_MALLARD_DECODE_GATHER=0|1` (default 1): the gathered decode read for ubatches of at most 8 tokens past 4096
  context; 0 is the whole-cache read.
- `LLAMA_MALLARD_PREFILL_DENSE_MB=<MB>` (default 256): the scratch budget of the blocked prefill's dense read. Higher
  is a little faster at 8k-32k (the unbounded read is 6-12% faster there); 0 always uses the gathered read.
  `LLAMA_MALLARD_PREFILL_GATHER=0` restores the old one-shot whole-cache prefill, whose scratch grows with
  context x `-ub` (about 8 GB at 262k with `-ub 128` on the 27B).
- `LLAMA_MALLARD_ACT_BF16=0|1` rounds activations to bf16 at the release's points before the cache quantizers. It is on
  by default for non-F32/F16 weights.
- `NVIDIA_TF32_OVERRIDE=0` makes every CUDA F32 x F32 matmul IEEE fp32 (no TF32); use it for parity work.
- To check the cache quantizers against the release's packers:
  `python tools/mallard/test_cachefmt.py --bin build/bin --release <release dir> [--dev gpu]`.

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
