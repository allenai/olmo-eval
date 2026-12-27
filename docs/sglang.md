# SGLang generation provider

Select `-o provider.kind=sglang` to use a local SGLang engine with the existing
olmo-eval tasks, generation harness, scoring, prediction saving and metrics.
The `sglang` dependency extra installs the pinned SGLang engine, olmo-sglang
model plugin and FLA. Beaker jobs select this extra automatically when the
resolved provider is `sglang`, just as vLLM jobs select the `vllm` extra.
Use separate environments for these backends; their dependency pins conflict.

The root lock resolves these mutually exclusive extras separately. Compatibility
pins preserve the existing locked vLLM package selections. Beaker's `vllm_server`
installation consumes constraints exported from that lock. Inline `vllm` Beaker
jobs currently constrain only Torch/CUDA and resolve the remaining packages from
the extra, so these pins can change their environment relative to earlier runs.
When upgrading vLLM, update the extra and dependency-group pins together and check
exported dependency profiles for unintended changes.

## Installation and Beaker jobs

For a local Linux CUDA 13 / PyTorch 2.13 environment:

```bash
uv sync --frozen --no-group vllm --extra sglang
```

For remote evaluation, only the launcher is needed locally. Selecting SGLang
also selects the shared CUDA 13.0.2 / PyTorch 2.13 compiler-equipped base image
`01M5VBMKPG8BX4BVJBGVBMF64V`, owned by Ai2 in `open-instruct-dev`
(name: `robertb/olmo-eval-cu1302-trc2130-amd64-devel`). The author namespace
records who published it; the immutable ID selects the shared image. Harnesses with
sandboxes (code execution, such as `codex_python` for LiveCodeBench) also need Podman,
so with SGLang they select `01M765Y8PKZG005F44450HCH8R`
(`olmo-eval-cu1302-trc2130-amd64-devel-sandbox`, same workspace), the same base with
the Podman stage added. Gantry installs
the extra at job startup; users do not build an image or install GPU packages on
their laptop. The launcher selects images per model, so other providers keep
their existing default. Explicit `--image` or YAML `beaker_image` settings win.

For an exported Olmo KDA MoE Hugging Face checkpoint:

```bash
uv run --frozen --no-group vllm olmo-eval beaker launch \
    --harness default -o provider.kind=sglang \
    -o provider.kwargs.model_registration=olmo_sglang:register \
    -o provider.trust_remote_code=true \
    -o provider.kwargs.tensor_parallel_size=1 \
    -o provider.dtype=bfloat16 -o provider.max_model_len=8192 \
    -m /weka/MODEL_BUCKET/path/to/hf-checkpoint --weka-bucket MODEL_BUCKET \
    -t gsm8k -o limit=5 -o max_tokens=256 \
    -w YOUR_WORKSPACE -B YOUR_BUDGET \
    --cluster ai2/jupiter --gpus 1 --priority high \
    --min-runtime 20m --timeout 20m --no-upload --dry-run
```

Replace the uppercase placeholders and remove `--dry-run` to submit. The example
trusts the checkpoint's custom Hugging Face configuration code; use that flag only
for checkpoints whose code you trust. The limit
and token cap make this an installation check, not an accuracy measurement;
remove them and choose a suitable timeout for full evaluation. Configure normal
Beaker/GitHub access and checkpoint mounts as described in the
[launcher guide](../README.md#launching-on-beaker). Omit `--no-upload` for normal
evaluations after configuring Google Application Default Credentials.

The extra pins SGLang source `3145136dcd1238754e0ea2b2ffd546532119c71c`,
olmo-sglang `94ba0d5036c8ea7794636009d4ef233b0f3db32f`, and FLA 0.5.2.
SGLang requires Transformers 5.12.1 and PyTorch 2.13.0; the tested CUDA 13 build
uses Triton 3.7.1. The extra also pins tqdm 4.67.3 to avoid a dataset-download
regression. These are a qualified combination, not interchangeable latest
versions. The optional [fused routing arithmetic (olmo-sglang #10)](https://github.com/allenai/olmo-sglang/pull/10)
remains off by default.
For this KDA plugin pin, keep `cuda_graph_backend_prefill=disabled`: the
upstream default prefill graph backend pads tensors incompatibly with the KDA
prefill path. Decode CUDA graphs remain enabled.

The uv build configuration skips SGLang's optional Rust HTTP/gRPC servers and
multimodal transport: this provider uses the inline Python Engine. No Rust
compiler is needed. Rust-server modes are not qualified. Image requests require
the additional model preprocessing runtime described below.
`provider.package` can replace the bundled engine extra for an
explicitly managed runtime; compatibility then belongs to that configuration.

### Rebuilding the base image

The shared base uses the existing repository build and publication scripts:

```bash
./scripts/build_image.sh --cuda-devel --cuda-version 13.0.2 --torch-version 2.13.0 \
    --platform linux/amd64
./scripts/beaker/push_beaker_image.sh \
    --source olmo-eval:cu1302-trc2130-amd64-devel --workspace YOUR_WORKSPACE
```

For the sandbox variant, add `--sandbox` to the build command (the `runtime-sandbox`
stage, tagged `cu1302-trc2130-amd64-devel-sandbox`) and push that tag. The CUDA 12.8
sandbox image cannot install this SGLang pin.

SGLang compiles CUDA kernels during startup, so `--cuda-devel` is required even
when all Python packages install successfully. Select a replacement with `--image`.
The ordinary CUDA 12.8 / PyTorch 2.10 base
is incompatible with this SGLang pin; installation constraints reject it. The
launcher checks `CUDA_VERSION` inside SGLang images, including explicit images
and aliases. For CUDA 13 images it selects `/usr/local/cuda/compat` on hosts with
drivers older than R580, and native libraries on R580 or newer, before Python.
This follows the [CUDA 13 driver requirements](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/).
CUDA 12 images and images without `CUDA_VERSION` retain their own library
configuration; custom images must supply compatible driver libraries. An explicit
`--env LD_LIBRARY_PATH=...` always takes precedence. Qualify a new base
with a small GPU evaluation before changing the shared default.

## Provider settings

`provider.max_model_len` maps to `context_length`; `provider.max_concurrency`
maps to `max_running_requests`. Use `provider.kwargs.tensor_parallel_size` for
tensor parallelism so olmo-eval's GPU planner sees the allocation; the provider
maps it to SGLang's `tp_size`. The worker also forwards its allocated GPU count.
Additional engine arguments go under `provider.kwargs`, including
`mem_fraction_static` and `random_seed`. `provider.force_download` uses the
shared Hugging Face cache-refresh helper.
For model plugins, `provider.kwargs.model_registration=olmo_sglang:register`
calls that registration function before constructing the engine. Engine workers
must also be able to import the model package.

Chat requests use the model tokenizer's chat template with a generation prompt.
The provider forwards temperature, top-p, top-k, generation length and string
stops; EOS handling remains with SGLang. It retains sampled-token logprobs,
engine metadata, token IDs and finish reasons. The provider defaults
`SGLANG_RETURN_ORIGINAL_LOGPROB=1` before model registration or engine imports,
so sampled-token logprobs and `sum_logits` use raw model probabilities rather
than temperature-scaled probabilities. An explicitly conflicting flag or an
already-imported sampler with the other convention fails with a restart message.
Set the flag before importing SGLang in applications that initialize it elsewhere.
The enforced convention is recorded in request traces and output metadata;
it does not imply cross-engine numerical parity. Generation samples and their token IDs
are preserved separately from the top-ranked alternatives. Finish reasons use
the harness's `stop`/`length` strings; `sglang_finish_reason` in returned metadata
retains the engine's original matched-token or length detail.

Returned `LMOutput` objects contain sampled-token logprobs and token IDs. The
standard predictions JSONL saves generation text, finish reasons and logprob
summaries, not the full per-token arrays or arbitrary provider metadata.
Numerical replay tools must save those returned fields explicitly.

Only the batched generation strategy is supported. Continuation likelihood
scoring, prompt truncation, automatic fitting of generation length to the context
window and tool requests fail explicitly. Image requests require explicit
multimodal enablement. Request-specific
preparation errors and engine aborts leave the affected request unscored without
discarding other requests in the batch. If any sample aborts, its entire logical
request fails: pass@k never scores a reduced sample budget. All-output aborts,
engine failures and malformed or missing logprobs still raise errors.
The extra includes olmo-sglang; select its registration hook for Olmo
checkpoints. Model-specific optimization defaults come from the pinned plugin.

For top-p evaluations, select `provider.kwargs.sampling_backend=flashinfer`
in a compatible pinned runtime. This uses SGLang's existing nucleus sampler.
The olmo-sglang simple fused sampler applies only to unrestricted sampling;
its narrower coverage does not prevent efficient top-p generation. Preserve
the task's sampling settings when comparing engines.

For a small generation trial in an environment where compatible SGLang and
olmo-eval are already installed:

```bash
uv run --no-sync olmo-eval run \
    --harness default -o provider.kind=sglang \
    -o provider.kwargs.tensor_parallel_size=1 \
    -m /path/to/model -t gsm8k -o limit=5 --no-upload
```

Remote jobs install the SGLang extra into the selected compatible base image.
The launcher's CUDA/PyTorch constraints prevent silently replacing the base GPU
stack. Use `provider.package` / `provider.dependencies` for intentional overrides,
and retain the exact image, package pins and effective settings with results.

The provider delegates sampling to SGLang. It does not implement a sampler or
promise identical random draws to another backend for the same seed. Keep task
definitions and scorer revisions fixed when comparing providers, and record the
runtime and model-plugin revisions alongside the olmo-eval commit.

Equal weights and seeds also do not fix every numerical choice within an engine.
Autotuned kernels can select different launch configurations across processes
and produce different floating-point results. When investigating repeatability,
record the chosen kernel configurations and cache policy where available, along
with the runtime settings. Compare token IDs and logprobs on identical input
histories: after generated tokens differ, later logprobs describe different
conditional distributions. Repeated accuracy measurements and controlled
numerical checks answer different questions; neither substitutes for the other.


## Image requests

Set `provider.kwargs.enable_multimodal=true` to accept `LMRequest.images`.
For Olmo vision checkpoints, the SGLang extra also needs the pinned OLMo-core
image preprocessing code. On Beaker, add:

```bash
-o 'provider.dependencies=["ai2-olmo-core @ git+https://github.com/allenai/OLMo-core.git@8f8ae5df42de590268b87b3701679f8c21aecfcf"]'
```

This installs Core and its preprocessing dependencies alongside the pinned
SGLang runtime; the launcher retains its CUDA/Torch constraints. Generic
image-chat mode additionally requires a processor with a compatible
multimodal chat template; a document-trained checkpoint alone does not establish
chat accuracy.

The provider resolves olmo-eval's lazy image references inside the inference
worker, preserves their order, and forwards one image list per engine request.
Repeated samples reuse the resolved images; mixed text/image batches use empty
image slots for text requests. A declared image request that resolves to no
images fails. Tasks and scoring code are unchanged.

With the default `provider.kwargs.prompt_format=chat`, the engine's model
processor renders structured image/text messages. Images attach to the first
user turn, after any system turn. Image and text-only rows both use the processor
template and encode without automatic special tokens. Following Core/Molmo2,
BOS (or EOS if BOS is unavailable) is prepended only when missing, unless
`add_bos_token=false` explicitly disables insertion. Put images in `LMRequest.images`,
not embedded media objects in message content.

For checkpoints trained on a plain document stream, explicitly set
`provider.kwargs.prompt_format=document`. The model processor must implement
`document_prompt_ids(text, num_images=...)`; the Olmo vision processor provides
this interface. It owns the document boundary and image placeholders, while
SGLang owns image expansion and preprocessing. Later nonempty turns are encoded
separately with a leading space. Role labels are discarded; message **contents**
remain in order. For `[system "SYS", user "Q"]` and one image, the token order is
`EOS, image block, encode("SYS"), encode(" Q")`, without a chat template.
The underlying Core rule is
[`document_prompt_ids` / `message_ids` at `8f8ae5d`](https://github.com/allenai/OLMo-core/blob/8f8ae5df42de590268b87b3701679f8c21aecfcf/src/olmo_core/data/multimodal/document_layout.py).
This matches the reference provider's
[`_document_ids` at `2f383bc`](https://github.com/allenai/olmo-eval/blob/2f383bc7d26aa413a99ad2a97b7b8c7e099ddc0c/src/olmo_eval/inference/providers/olmo_core_vlm/provider.py#L476),
the OLMo-core inference integration used in Jason's reference run. Do not set
`add_bos_token`: the processor owns BOS/EOS.
The provider does not infer the prompt format from the task name or inherited
chat template.

For example, with a complete Olmo vision checkpoint and the qualified model
plugin installed:

```bash
uv run --no-sync olmo-eval run \
  --harness default -o provider.kind=sglang \
  -o provider.kwargs.model_registration=olmo_sglang:register \
  -o provider.trust_remote_code=true \
  -o provider.kwargs.enable_multimodal=true \
  -o provider.kwargs.prompt_format=document \
  -o provider.kwargs.tensor_parallel_size=1 \
  -o provider.dtype=bfloat16 -o provider.max_model_len=8192 \
  -o provider.max_concurrency=2 -o batching.chunk_size=2 \
  -o provider.kwargs.mem_fraction_static=0.65 \
  -o provider.kwargs.disable_cuda_graph=true \
  -o provider.kwargs.chunked_prefill_size=256 \
  -o provider.kwargs.attention_backend=triton \
  -o provider.kwargs.mm_feature_transport=cpu \
  -m /path/to/restored-vision-checkpoint \
  -t olmocr_bench -o prompt_templates=none \
  -o system_prompt_style=style_and_length_v2 -o limit=4 -o max_tokens=512 \
  --no-upload
```

This is a capped integration trial, not a benchmark score. The task still owns
its OCR style tag, dataset revision, renderer and official scoring. The provider
owns transport and model prompt layout. Use the checkpoint/runtime's qualified
context, memory and attention settings when launching.

For multimodal runs, returned `LMOutput` metadata also includes the unexpanded
input token IDs, resolved image count and prompt format. Request traces identify
the selected prompt format without loading image pixels.
The saved PixMo-Count comparison used this document layout with user-only
requests. It does not validate system-turn behavior; that layout has separate
contract tests. Results and run links are in the vision PR's validation section.
Chat transport validation does not establish chat accuracy for document-trained
weights. Qualify the model and processor together; checkpoints without a
multimodal chat template reject chat mode. Text-only settings retain the original
provider behavior unless multimodal mode is explicitly enabled.


## Named serving profiles

`olmo3.5-12.5b` names the qualified model geometry. SGLang registers its own
hardware-dependent defaults for that shape; other engines do not inherit them.
Select it with `-o provider.kwargs.profile=olmo3.5-12.5b` after your
`--harness` argument, alongside `-o provider.kind=sglang` and
`-o provider.kwargs.model_registration=olmo_sglang:register`.

| Selection | Behavior |
| --- | --- |
| `auto` (default) | Discover a registered profile; otherwise use generic defaults and log the reason. |
| `olmo3.5-12.5b` | Require the registered shape and supported runtime/hardware; fail before engine construction if qualification or metadata checks fail. |
| `generic` | Manual configuration: skip profiles and hardware probing; use engine defaults plus explicit options. |

Automatic and named selection use the same settings. The provider reads checkpoint
geometry and the assigned GPU's name and memory before constructing the engine.
It does not execute checkpoint configuration code to select a profile or guess
hardware from the cluster name. Explicit selection still requires the registration
hook, BF16, supported context and hardware; it is not a way to bypass these checks.

The initial profiles cover the measured BF16, 16-layer Olmo 3.5 KDA MoE shape
(hidden size 1024, 512 routed experts, top-16, latent width 512), dedicated TP1,
nonquantized text inference and an explicitly configured context up to 34,816.
All cache, attention and recurrent-state dimensions must match, not just the
model name. The GPU must have at least 95% of its memory free at startup.
This is one exact model geometry, not a preset for every Olmo 3.5 size. Under
`auto`, other sizes fall back to `generic` without applying these tuned defaults.
Explicitly requesting `olmo3.5-12.5b` on another size raises an error. Check the
startup profile log or `runtime/sglang-profile-<worker>.json` for the selected
profile and fallback reason.

| Hardware / cache choice | Running sequences | KV token pool | Recurrent slots | Memory fraction |
| --- | ---: | ---: | ---: | ---: |
| B300 288 GB, cache on (default) | 512 | 17,825,792 | 3,072 | 0.7 |
| H100 80 GB, cache off (default) | 512 | 6,684,672 | 512 | 0.9 |
| A100 80 GB, cache off | 512 | 6,684,672 | 512 | 0.9 |

The H100/B300 configurations come from the RL study; A100 comes from a bounded
olmo-eval admission comparison. These are starting configurations, not universal
throughput optima. A100 validation used short capped generations; long-response
throughput has not been qualified there. Profiles also select 8,192-token prefill chunks,
full decode graphs through admission, disabled prefill graphs, Triton attention
and FlashInfer sampling. H100's KV pool cannot hold all admitted requests at the
maximum context simultaneously; actual lengths and prefix reuse determine
occupancy. The engine may reduce admission further.

Profiles own the settings they supply. For both `auto` and a named profile,
an explicit matching value is accepted; a conflicting value raises an error
listing the setting and the profile's required value. For example,
`provider.max_concurrency=128` conflicts with the profile's 512, and
`provider.kwargs.disable_cuda_graph=true` conflicts with its full decode graphs.
Graph aliases and structured `cuda_graph_config` values are checked too.
Settings outside the profile, such as the random seed, remain configurable.

To tune settings manually, select `-o provider.kwargs.profile=generic` before
adding your desired engine options. This disables all profile defaults; it does
not retain the profile's pool sizes or graph settings. The generic engine then
chooses defaults for anything you leave unspecified. In `auto`, unsupported
model shapes, vision, tensor parallelism, quantization, contexts and hardware
retain engine defaults with a logged fallback reason. No context limit or task
sampling setting is silently changed.

### Olmo 3.5 Small on B300

Use `-o provider.kwargs.profile=olmo3.5-small` (or the default `auto`) with
`-o provider.kind=sglang` and `-o provider.kwargs.model_registration=olmo_sglang:register`
after `--harness`. This profile matches the 40-layer A4B Small geometry and
requires a dedicated TP1 B300. The named selector rejects Tiny checkpoints,
non-B300 GPUs, devices without sufficient free memory, and contexts above
147,456 tokens (for 256K RULER+ contexts, keep `profile=generic` with explicit
engine settings).

| Context tier | Resolved profile | Running / decode graph | KV token pool | Recurrent slots | Memory fraction | Auto batch sequence budget |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `<= 34,816` (`32K` gen + `2K` prompt) | `olmo3.5-small-sglang-b300-v1` | 160 | 3,342,336 | 192 | 0.88 | 160 (`1x`) |
| `<= 73,728` (`64K` gen + `8K` prompt) | `olmo3.5-small-sglang-b300-64k-v1` | 128 | 4,194,304 | 144 | 0.91 | 384 (`3x`) |
| `<= 147,456` (`128K` gen + `16K` prompt) | `olmo3.5-small-sglang-b300-128k-v1` | 96 | 4,194,304 | 112 | 0.90 | 288 (`3x`) |

All tiers use TRT-LLM MHA, FlashInfer sampling, 8K prefill chunks, disabled
prefill graphs, and prefix caching disabled. `batching.chunk_size=auto` counts
expanded samples against the resolved sequence budget. The `64k-v1` and `128k-v1`
tiers use a `3x` sequence-budget multiplier (clamped to `3 * effective_max_running_requests`)
so SGLang's continuous batcher refills freed slots immediately instead of waiting
at synchronous wave barriers for long 64K/128K stragglers, while `max_running_requests`
still strictly bounds GPU concurrency and memory.

In a [paired AIME 2022 comparison](https://beaker.org/ex/01M7XY4R77CY0C4X66TB8NJEEF)
at 32K on one B300, `v1` (`R160`) finished ten questions at 32 draws in 36m 26s,
compared with 39m 23s for the generic R96 configuration. On full HMMT Feb 2026
(`33` problems x `8` draws = `264` sequences) on one B300, `64k-v1` (`R128`,
4.19M KV, continuous queue, 30.27 GB free) finished at a 64K output cap in
**56m 27s** vs 83m 41s (`-32.6%`) for `R96` / 3.34M KV in `1x` waves; at a 128K
output cap, `128k-v1` (`R96`, 4.19M KV, continuous queue, 34.69 GB free) finished
in **71m 40s** vs 92m 30s for `R96` in `1x` waves (`-22.5%`) and 120m 13s for
`R64` / 4.72M KV in `1x` waves (`-40.4%`).

To qualify another shape, add its exact configuration contract to
`inference/model_profiles.py` and register its measured resolver and required
model hook in the engine's registry (`ENGINE_PROFILES` in
`inference/providers/sglang_profiles.py` for SGLang). A shared shape entry alone
does not enable defaults. Each engine recipe needs its own hardware validation
and versioned resolved identifier, such as `olmo3.5-12.5b-sglang-h100-v1`.

`batching.chunk_size=auto` is the harness default. With a selected SGLang profile,
it feeds the resolved engine admission and counts expanded samples: pass@16
with 512 slots normally submits 32 examples per call. A single example requesting
more samples than the limit is submitted intact and queued by the engine.
Explicit integer batch sizes, including 64, are preserved exactly. Other
providers and generic SGLang retain the historical 64-example batch behavior.

Requested provider options remain in the manifest. Before generation starts,
workers return their selected profile, effective engine settings and installed
engine/plugin revisions to the runner. These are stored in
`provider.resolved_runtime` and participate in the final model hash and uploaded
configuration. Available memory and device ordinals do not affect the hash.
`provider.resolved_runtime.arithmetic_environment` records an allowlist of the
Olmo plugin's startup switches: Core compatibility, rounding kernels, full and
tail routing, router input, shared-add norm, KDA/gate/MoE projection packing and
sampling. These values also participate in model identity, so enabling fused
routing cannot silently share an identity with the tensor implementation.
Values are captured before engine construction; JSON `null` means unset and
the recorded plugin revision defines the default. This is the inherited
configuration, not proof of which conditional kernel executed in every layer.
The snapshot neither changes the environment nor replays it automatically;
restore the desired environment before relaunching. Unrelated environment
variables and secrets are not captured.
Replicas with different resolved profiles/settings or batch sizes fail before
evaluation; use homogeneous GPUs or evaluate those configurations separately.
The saved harness batching configuration contains the resolved integer size
(including 64 for other providers) and `max_batch_sequences` when expanded
samples count against admission. Stored runtime metadata is refreshed on replay
and is never passed to engine constructors.

Each worker additionally
saves `runtime/sglang-profile-<worker>.json` with hardware, model-shape hash,
selection/fallback reason, applied defaults, effective engine options and resolved
batch limit. Request traces include the provider profile. These records distinguish
automatic decisions across hardware; they do not promise identical random draws
or numerical results across batch sizes. Existing saved integer batch settings
retain their behavior on replay.

### Validation scope

These profiles are starting configurations, not guarantees of optimal throughput
or numerical equivalence across hardware and batch sizes. Requalify changes to
the checkpoint shape, context, runtime or image on representative workloads.
The [provider PR's validation record](https://github.com/allenai/olmo-eval/pull/506)
contains the measured hardware panel and its limitations.

## Concurrency advice

For generic configurations, the harness uses 64 examples per call and SGLang
chooses its effective request limit from its configuration and memory pools.
A requested limit can be reduced by the engine, including by KDA recurrent-state
capacity. Multiple samples expand each example into separate engine requests.

After two consecutive successful calls of the same size and generation budget
(at least 16 sequences), the provider checks the engine's resolved capacity once.
When the effective request limit allows twice that many sequences, and their
estimated token budget fits within half the token pool, it logs:

```text
Consider increasing concurrency: ... Try adding '-o batching.chunk_size=128'
after your existing --harness argument.
```

The estimate uses the longest observed expanded prompt in the two calls plus the
full requested output cap, including repeated samples. Calls reporting request
retractions do not trigger the hint. Uncapped generation (`max_tokens=None`),
missing/unsupported telemetry and multiple data-parallel workers suppress it.
It does not infer capacity from free VRAM or the requested concurrency limit,
and does not change any settings.
This is advice to benchmark a larger batch, not an automatic throughput tuner or
a guarantee that transient allocations (including image processing) will fit.
If the engine limit itself is the bottleneck, this diagnostic makes no memory
claim and does not suggest raising it without a separate capacity check.
