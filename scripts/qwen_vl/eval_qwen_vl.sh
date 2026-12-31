#!/bin/bash
# Stage-1 evals of one HF Qwen3.5-family VL checkpoint (Qwen3.5 dense, Qwen3.5/3.6-35B-A3B,
# Qwen3.6-27B, Qwen3.8-27B), Qwen4-35B-A3B or Gemma 4 (google/gemma-4-26B-A4B-it) as a baseline, run on OLMo-core's native Qwen VL model through the
# olmo_core_vlm provider (QwenVLProvider) with Qwen's own prompts (-o prompt_templates=qwen).
#
# usage: eval_qwen_vl.sh <HF model id, e.g. Qwen/Qwen3.5-9B>
# PROMPTS (prompt family: qwen, gemma for Gemma 4, nemotron for Nemotron Omni, minicpm for MiniCPM-V, mistral for Mistral Small 4 — the default follows the model id).
# Env: TASKS (default: the six stage-1 tasks below), LIMIT (examples per task; unset = all), GPUS
# (default 8, one model replica per GPU), BATCH (requests decoded together per GPU, default 32),
# THINKING (unset = the chat template's default: on for Qwen3.5 >= 9B and the 3.6/3.8 models,
# off for the small ones; true|false to force), DTYPE (bfloat16), OLMO_CORE_SHA (default: the
# head of OLMo-core #1003, which has every model),
# THINK_TOKENS (reasoning tokens allowed on top of each task's answer budget when thinking is on;
# provider default 8192, full SFT-suite runs use 32768 as Qwen recommends), MAX_LEN (prompt +
# generation limit; provider default 32768, raise it with THINK_TOKENS, e.g. 65536),
# CHUNK (requests a worker hands the provider at once, default 64; with THINK_TOKENS use e.g. 512 so
# the provider's reasoning tiers can pool the long answers of many requests into full batches),
# IMAGE_TOKENS (Gemma 4 visual token budget, e.g. 1120 for OCR), REASONING_EFFORT (chat-template reasoning level, e.g. xhigh), MINRT (0: preemptible filler), WORKSPACE, CLUSTER, PRIORITY, BUDGET,
# TIMEOUT, GROUP, TAG, DRY_RUN=1. This checkout must be pushed and clean: the job runs its HEAD.
# Captions are judged afterwards with gpt-4o-2024-08-06 from the saved predictions (the stage-1
# rejudge step); the in-job judge score is not the reported one.
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n 2,13p "$0"; exit 2; }
MODEL=$1
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
TASKS=${TASKS:-"dense_caption pixmo_points_eval_mp sa_co_gold_point_4k_mp pixmo_count olmocr_bench cc_ocr_multi_scene_en"}
GPUS=${GPUS:-8}; WORKSPACE=${WORKSPACE:-ai2/oe-olmo3p5-mt}; CLUSTER=${CLUSTER:-ai2/holmes}
PRIORITY=${PRIORITY:-urgent}; TIMEOUT=${TIMEOUT:-48h}; GROUP=${GROUP:-qwen-vl-baselines}
# The image-QA ("SFT") tasks take the same prompt families (plain question + the standard
# short-answer / option-letter instruction, answer extraction before scoring); select them with
# TASKS="chart_qa doc_qa info_qa text_vqa vqa2 ai2d countbench_qa real_world_qa mmmu muir_bench mmiu blink mmmu_pro"
# The head of OLMo-core #1003 has every model (Qwen, Gemma 4, Nemotron, Muse, Inkling, MiniCPM-V,
# Mistral Small 4).
DEFAULT_SHA=f49897b25b31a8d7f7bf04d679bb095b7b31736b
OLMO_CORE_SHA=${OLMO_CORE_SHA:-$DEFAULT_SHA}
OLMO_EVAL_PY=${OLMO_EVAL_PY:-python}
HF_HOME=${HF_HOME:-/weka/oe-training-default/jasonr/hf-home}
if [[ -n $(git -C "$ROOT" status --porcelain --untracked-files=no) ]]; then
  echo "commit and push $ROOT first (the job runs its HEAD)" >&2; exit 2
fi
case $MODEL in *gemma-4*) FAMILY=gemma ;; *Nemotron*) FAMILY=nemotron ;; *Muse-Glimmer*) FAMILY=muse ;; *Inkling*) FAMILY=inkling ;; *MiniCPM-V*) FAMILY=minicpm ;; *Mistral-Small-4*) FAMILY=mistral ;; *) FAMILY=qwen ;; esac
FAMILY=${PROMPTS:-$FAMILY}
TASK_ARGS=()
for t in $TASKS; do
  TASK_ARGS+=(-t "$t" -o "prompt_templates=$FAMILY")
  [[ -n ${LIMIT:-} ]] && TASK_ARGS+=(-o "limit=$LIMIT")
  # Task packages install after provider packages. olmOCR-Bench's olmocr[bench] pulls
  # cached-path, which caps huggingface-hub < 2, while Qwen4's transformers 5.27 needs >= 2.4: put
  # hub back last (cached-path's cap is declared, not checked at import).
  [[ ($MODEL == *Qwen4* || $MODEL == *gemma-4* || $MODEL == *Muse-Glimmer* || $MODEL == *Inkling* || $MODEL == *MiniCPM-V* || $MODEL == *Mistral-Small-4*) && $t == olmocr_bench ]] && TASK_ARGS+=(-o 'dependencies=["pillow", "pymupdf", "huggingface-hub", "olmocr[bench]==0.4.27", "numpy", "huggingface-hub>=2.4"]')
done
# Mistral Small 4 is evaluated at its highest reasoning level (none / high) unless overridden.
[[ $MODEL == *Mistral-Small-4* && -z ${THINKING:-} ]] && REASONING_EFFORT=${REASONING_EFFORT:-high}
PROV=(-o "provider.kwargs.dtype=${DTYPE:-bfloat16}" -o "provider.kwargs.batch_size=${BATCH:-32}")
[[ -n ${THINKING:-} ]] && PROV+=(-o "provider.kwargs.thinking=$THINKING")
[[ -n ${THINK_TOKENS:-} ]] && PROV+=(-o "provider.kwargs.thinking_tokens=$THINK_TOKENS")
[[ -n ${MAX_LEN:-} ]] && PROV+=(-o "provider.kwargs.max_model_len=$MAX_LEN")
[[ -n ${IMAGE_TOKENS:-} ]] && PROV+=(-o "provider.kwargs.image_tokens=$IMAGE_TOKENS")
[[ -n ${REASONING_EFFORT:-} ]] && PROV+=(-o "provider.kwargs.reasoning_effort=$REASONING_EFFORT")
# MINRT=0 runs as unallocated filler (no minimum runtime, preemptible), e.g. in a workspace with
# no allocation; MINRT=<duration> sets a minimum runtime.
PREEMPT=(--no-preemptible)
if [[ ${MINRT:-} == 0 ]]; then PREEMPT=(); elif [[ -n ${MINRT:-} ]]; then PREEMPT=(--min-runtime "$MINRT"); fi
DRY=(--yes); [[ -n ${DRY_RUN:-} ]] && DRY=(--dry-run)
BUD=(); [[ -n ${BUDGET:-} ]] && BUD=(-B "$BUDGET")
DEPS='["flash-linear-attention==0.5.2", "torchvision==0.25.0"]'
# Qwen4 needs transformers' Qwen4-MoE (5.27+), and tiktoken + xgrammar for its remote-code
# tokenizer (transformers checks every import of a remote-code file).
# Gemma 4 needs transformers with gemma4 (5.5+; parity-tested on 5.27.1).
[[ $MODEL == *gemma-4* ]] && DEPS='["torchvision==0.25.0", "transformers==5.27.1"]'
# Nemotron 3 Nano Omni: remote-code processor needs transformers 5 (parity-tested on 5.22.2);
# OLMo-core's model needs no mamba-ssm / causal-conv1d (those are only for the HF reference).
[[ $MODEL == *Nemotron* ]] && DEPS='["torchvision==0.25.0", "transformers==5.22.2"]'
# Muse Glimmer: processor needs transformers 5.15+ (parity-tested on 5.27.1).
[[ $MODEL == *Muse-Glimmer* ]] && DEPS='["torchvision==0.25.0", "transformers==5.27.1"]'
# Inkling 2 Mini: processor needs transformers 5.27 (parity-tested on 5.27.1).
[[ $MODEL == *Inkling* ]] && DEPS='["torchvision==0.25.0", "transformers==5.27.1"]'
# MiniCPM-V 4.7: processor needs transformers 5.18+ (parity-tested on 5.27.1); its Qwen3.5 LM
# needs fla for the Gated DeltaNet layers.
[[ $MODEL == *MiniCPM-V* ]] && DEPS='["flash-linear-attention==0.5.2", "torchvision==0.25.0", "transformers==5.27.1"]'
# Mistral Small 4: processor needs transformers with mistral4 (5.3+; parity-tested on 5.27.1).
[[ $MODEL == *Mistral-Small-4* ]] && DEPS='["torchvision==0.25.0", "transformers==5.27.1"]'
[[ $MODEL == *Qwen4* ]] && DEPS='["flash-linear-attention==0.5.2", "torchvision==0.25.0", "transformers==5.27.1", "tiktoken", "xgrammar"]'
# The eval image's torch (2.10+cu128) grouped_mm crashes on B300 and it has no grouped_gemm, so
# MoE checkpoints run their experts as one matmul per expert (OLMo-core's gmm fallback).
MOE_ENV=(); [[ $MODEL == *A3B* || $MODEL == *A4B* ]] && MOE_ENV=(--env OLMO_USE_TORCH_GROUPED_MM=0)
SHORT=$(basename "$MODEL" | tr '[:upper:].' '[:lower:]-')
# Results are stored here as they are produced, so a preempted job that restarts skips them
# (olmo_eval.runners.asynq.resume). One directory per launch; RESUME_DIR= turns it off.
RESUME_DIR=${RESUME_DIR-/weka/oe-training-default/jasonr/eval-resume/qwenvl-$SHORT${TAG:+-$TAG}-$(date -u +%Y%m%dT%H%M%S)-$RANDOM}
RESUME_ENV=(); [[ -n $RESUME_DIR ]] && RESUME_ENV=(--env "OLMO_EVAL_RESUME_DIR=$RESUME_DIR")
(cd "$ROOT" && PYTHONPATH=$ROOT/src "$OLMO_EVAL_PY" -c "from olmo_eval.cli import main; main()" \
  beaker launch -n "qwenvl-$SHORT${THINKING:+-think$THINKING}${REASONING_EFFORT:+-effort$REASONING_EFFORT}${THINK_TOKENS:+-tt$THINK_TOKENS}${TAG:+-$TAG}" -m "$MODEL" "${TASK_ARGS[@]}" \
  --harness default ${CHUNK:+-o batching.chunk_size=$CHUNK} -o provider.kind=olmo_core_vlm -o provider.num_instances="$GPUS" "${PROV[@]}" \
  -o "provider.package=https://github.com/allenai/OLMo-core.git@$OLMO_CORE_SHA" \
  -o "provider.dependencies=$DEPS" \
  -c "$CLUSTER" --gpus "$GPUS" -p "$PRIORITY" "${PREEMPT[@]}" -T "$TIMEOUT" \
  -w "$WORKSPACE" "${BUD[@]}" -g "$GROUP" \
  --env "HF_HOME=$HF_HOME" --env OLMO_EVAL_PROVIDER_INIT_TIMEOUT=3600 --env OMP_NUM_THREADS=8 "${MOE_ENV[@]}" "${RESUME_ENV[@]}" \
  --secret-env jasonr_OPENAI_API_KEY:OPENAI_API_KEY \
  --no-save-requests --no-follow "${DRY[@]}")
