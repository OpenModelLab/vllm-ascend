# Quantization Guide

Model quantization is a technique that reduces model size and computational overhead by lowering the numerical precision of weights and activations, thereby saving memory and improving inference speed.

vLLM Ascend supports multiple quantization methods. This guide provides instructions for using different quantization tools and running quantized models on vLLM Ascend.

> **Note**
>
> You can choose to convert the model yourself or use the quantized model we uploaded.
> See [Kimi-K2-Instruct-W8A8](https://www.modelscope.cn/models/vllm-ascend/Kimi-K2-Instruct-W8A8).
> Before you quantize a model, ensure sufficient RAM is available.

## Quantization Tools

vLLM Ascend supports models quantized by two main tools: `ModelSlim` and `LLM-Compressor`.

### 1. ModelSlim (Recommended)

[ModelSlim](https://gitcode.com/Ascend/msmodelslim) is an Ascend-friendly compression tool focused on acceleration, using compression techniques, and built for Ascend hardware. It includes a series of inference optimization technologies such as quantization and compression, aiming to accelerate large language dense models, MoE models, multimodal understanding models, multimodal generation models, etc.

#### Installation

To use ModelSlim for model quantization, install it from its [official repository](https://gitcode.com/Ascend/msmodelslim):

```bash
# Install 26.0.0 version, this is currently the latest stable branch
git clone https://gitcode.com/Ascend/msmodelslim.git -b 26.0.0

cd msmodelslim

bash install.sh
```

#### Model Quantization

The following example shows how to generate W8A8 quantized weights for the [Qwen3-MoE model](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen3-MOE/README.md):

**Quantization Script:**

```bash
cd example/Qwen3-MOE

# Support multi-card quantization
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False

# Set model and save paths
export MODEL_PATH="/path/to/your/model"
export SAVE_PATH="/path/to/your/quantized_model"

# Run quantization script
python3 quant_qwen_moe_w8a8.py --model_path $MODEL_PATH \
--save_path $SAVE_PATH \
--anti_dataset ../common/qwen3-moe_anti_prompt_50.json \
--calib_dataset ../common/qwen3-moe_calib_prompt_50.json \
--trust_remote_code True
```

After quantization completes, the output directory will contain the quantized model files.

For more examples, refer to the [official examples](https://gitcode.com/Ascend/msmodelslim/tree/master/example).

### 2. LLM-Compressor

[LLM-Compressor](https://github.com/vllm-project/llm-compressor) is a unified compressed model library for faster vLLM inference.

#### Installation

```bash
pip install llmcompressor
```

#### Model Quantization

`LLM-Compressor` provides various quantization scheme examples.

##### Dense Quantization

An example to generate W8A8 dynamic quantized weights for dense model:

```bash
# Navigate to LLM-Compressor examples directory
cd examples/quantization/llm-compressor

# Run quantization script
python3 w8a8_int8_dynamic.py
```

##### MoE Quantization

An example to generate W8A8 dynamic quantized weights for MoE model:

```bash
# Navigate to LLM-Compressor examples directory
cd examples/quantization/llm-compressor

# Run quantization script
python3 w8a8_int8_dynamic_moe.py
```

For more content, refer to the [official examples](https://github.com/vllm-project/llm-compressor/tree/main/examples).

The quantization types currently supported by LLM-Compressor can be viewed in the [`compressed_tensors_config`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/quantization/configs/compressed_tensors_config.py) file.

### 3. Native FP8 checkpoints (no quantization step needed)

For models published directly in FP8, start from the official checkpoint,
for example [Qwen/Qwen3.8-27B-FP8](https://modelscope.cn/models/Qwen/Qwen3.8-27B-FP8)
or [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash).
The supported block format declares `"quant_method": "fp8"` and a
`weight_block_size` in `config.json`. The loader reads each FP8 projection
and its block scales directly. You do not need to create an FP8 model from
BF16 or store an intermediate checkpoint.

```bash
vllm serve /path/to/Qwen3.8-27B-FP8 --trust-remote-code
vllm serve /path/to/GLM-5.3-Flash --tensor-parallel-size 8 --trust-remote-code
```

How the weights are executed is selected by `fp8_mode` in `--additional-config`:

| `fp8_mode` | Weight layout kept on device | Matmul used on 950PR&950DT |
| --- | --- | --- |
| `mxfp8` (default) | Converted at load time from the published FP8 values and scales to MXFP8, one E8M0 scale per 32 elements | MXFP8 matmul / grouped matmul |
| `native` | checkpoint values kept, one `float32` scale per 128x128 tile | block-wise FP8 (G-B) matmul / grouped matmul |

```bash
# Keep the source block format at execution time.
vllm serve /path/to/Qwen3.8-27B-FP8 --trust-remote-code \
    --additional-config '{"fp8_mode": "native"}'
```

`mxfp8` stays the default because it is currently the faster of the two; `native` keeps the checkpoint layout but its performance is still being optimized. Once that gap closes, `native` is expected to become the only path, and both `fp8_mode` and the MXFP8 implementation will be deprecated and removed, so no mode selection will be needed.

`native` needs `weight_block_size` `[128, 128]` and an 950PR&950DT device. A block scale cannot describe a shard smaller than one 128x128 tile, so every per-rank (and every replicated) dimension must span whole 128-wide tiles: checkpoints with narrow fused layers, such as a shared-expert `gate_up_proj`, must use a smaller `--tensor-parallel-size`. A fused projection may still end in a partial tile, which is how a DeepSeek/GLM-style `fused_qkv_a_proj` keeps its 576-wide `kv_a` half loadable, as long as every sub-matrix boundary inside it falls on a 128-wide tile boundary. Dynamic EPLB and the fused MC2 / MegaMoe path have no block-wise FP8 support. Since `native` is an explicit opt-in, any of these conditions fails at startup with an explanatory error instead of silently changing the numbers.

Either mode needs an FP8 matmul, so A2/A3 and Atlas 300I Duo reject such a checkpoint at startup. Dequantizing it into the model dtype there would double the weight footprint to run an unquantized GEMM, which is not what the checkpoint promises: serve the BF16 release of the model on those devices, or re-quantize it with ModelSlim or LLM-Compressor.

Layers the checkpoint left unquantized, such as `visual.merger.*` on multimodal models, are listed in `ignored_layers` or `modules_to_not_convert` and are served unquantized.

Only the block-wise flavour is supported. A native FP8 checkpoint without `weight_block_size` (per-tensor or per-channel scales) has no Ascend execution path yet; re-quantize it with ModelSlim or LLM-Compressor instead.

## Online weight quantization on Ascend

Use `quantization_config` to select projections to convert during loading.
This is independent of whether you call `LLM.generate` or serve an HTTP endpoint.
The examples below require a matching vLLM build with the online configuration
frontend and the Ascend plugin. HiFloat8 also requires the two HiF8 keys shown
below, Ascend 950 (A5) and native HiFloat8 support in torch-npu.

### Choose a recipe

| Source and target | Select in `quantization_config` | Scope and limits |
| --- | --- | --- |
| BF16 to MXFP8 | `{"linear": "mxfp8", "moe": "mxfp8"}` | A5. For K-sharded Linear, align each shard to 32 elements. MoE needs local hidden and intermediate dimensions divisible by 64. |
| BF16 to dynamic INT8 | Use the explicit weight and activation pair below | Linear and routed experts. Validate on the target device before deploying on A2 or A3. |
| BF16 to HiF8 | Use the explicit HiF8 pair below | A5. The MoE path needs stacked experts and native grouped matmul. Disable fused MC2 and quantized communication. |
| Official block FP8 to MXFP8 | Use the default checkpoint loader | The backend converts eligible FP8 layers once. An explicit MXFP8 target reuses this path and conflicts with `fp8_mode=native`. Selecting additional BF16 projections changes coverage. |
| Block FP8 to HiF8 | Use the HiF8 example below | Qwen3.5-35B-A3B-FP8 text path on A5. Decode the source blocks with their scales and encode HiF8 directly. For DeepSeek-V4-Flash-0731, target only the shared experts as shown below. |
| Main output head | Add `"lm_head": "mxfp8"` or the INT8 pair | Opt in explicitly. Requires untied floating-point weights. Exclude the head from checkpoint quantization. Classification, speculative decoding and HiF8 heads are unsupported here. |

The `ascend_online` loader accepts local indexed safetensors for Qwen3
dense, Qwen3.5 MoE and GLM-5.3-Flash (BF16 or block FP8). It checks all shard headers
before yielding any tensor and delivers one loading unit at a time. Use
one checkpoint source. Keep file shuffling, multithreaded tensor delivery
and page cache release disabled. The loader creates no offline checkpoint.
Dynamic activation quantization still runs during inference.

The default ordered path reads lazily. To try host page cache prefetch on
shared storage, pass `safetensors_load_strategy="prefetch"` and
`safetensors_prefetch_num_threads=2` to `LLM`. The threads read files
after validation. They do not change the order in which the model receives
tensors. Each local rank reads a subset of files. Check available host
memory and network bandwidth first. Compare repeated loads at the same
cache residency before enabling prefetch in production.

### Load a BF16 Qwen3 dense model

Choose one recipe for this run. The INT8 recipe uses per-output-channel
weight scales and per-token activation scales. To quantize the independent
output head too, add `"lm_head": int8` to the recipe.

```python
from vllm import LLM, SamplingParams

int8 = {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}
recipe = {"linear": int8}
# On A5, use recipe = {"linear": "mxfp8"} for MXFP8.
llm = LLM(
    model="/models/Qwen3-8B",
    dtype="bfloat16",
    quantization_config=recipe,
    load_format="ascend_online",
    max_model_len=1024,
)
print(llm.generate("The capital of France is", SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text)
```

### Check the Qwen3-8B output head together with the backbone

On this development branch, use an untied BF16 Qwen3-8B checkpoint and a
matching vLLM build. For INT8, pass `{"linear": int8, "lm_head": int8}`
using the pair above. For MXFP8 on A5, pass
`{"linear": "mxfp8", "lm_head": "mxfp8"}`. The ordered loader should report
145 conversions, including 144 backbone projections and the output head.
The input embedding stays in BF16. Omit `lm_head` to retain a floating-point
output projection. Tied embeddings and speculative decoding are unsupported
when an online head is selected.

To check both recipes on one idle A5, run the following from the repository
root with a fresh output directory. Each trial starts a new engine. Set
`MODEL` to a local indexed checkpoint directory named `Qwen3-8B` and
`CARD` to the physical device ID.

```bash
set -eu
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out=joint-head
mkdir "$out"
for trial in int8-eager mxfp8-eager mxfp8-graph int8-graph; do
    flags=()
    if [[ $trial == *-graph ]]; then flags=(--graph); fi
    python -B -u -m tools.profiling.verify_online_lm_head "${MODEL:?}" \
        "${trial%-*}" "$out/$trial.json" --with-backbone "${flags[@]}" \
        >"$out/$trial.log" 2>&1
done
python -B -m tools.profiling.compare_joint_lm_head "$out" --from-logs
```

Use `results.csv` to check output storage, actual backbone graph replays,
and agreement with a BF16 head on the same hidden states. Each run also
checks the full vocabulary against a same-recipe offline projection before
sampling. A mismatch fails the run. The MXFP8 reference shares the device
quantizer. The 12 alternating pairs in `timings.csv` measure single-row
head execution with NPU events, excluding the backbone and sampling.
The comparison requires the single-device EngineCore log format.

#### Two-rank vocabulary checks

Use the same untied BF16 checkpoint and two idle A5 devices.
Set `CARDS` to two comma-separated physical IDs. These checks
quantize the backbone and output head together. The extra INT8 trial keeps
decode graph replay enabled and turns off only Ascend norm-quant fusion.
Use it to investigate differences that already occur before the projection.

```bash
set -eu
export ASCEND_RT_VISIBLE_DEVICES="${CARDS:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="$PWD/tp2-head"
mkdir "$out"
for trial in int8-eager int8-graph int8-split mxfp8-graph mxfp8-eager; do
    flags=()
    case "$trial" in
        *-graph) flags=(--graph) ;;
        *-split) flags=(--graph --disable-norm-quant) ;;
    esac
    export VLLM_CACHE_ROOT="$out/cache-$trial"
    export TORCHINDUCTOR_CACHE_DIR="$out/inductor-$trial"
    python -B -u -m tools.profiling.verify_online_lm_head "${MODEL:?}" \
        "${trial%-*}" "$out/$trial.json" --with-backbone --tp 2 "${flags[@]}" \
        >"$out/$trial.log" 2>&1
done
python -B -m tools.profiling.compare_tp2_joint_head "$out"
```

For each projection,
the verifier checks that both ranks see the same input and that the
gathered logits match the two vocabulary slices in order. The comparator
uses the smaller token ID to break ties. It reconstructs global top-5
sets, cosine similarity and KL divergence from each rank's statistics.
The reference is a BF16 head evaluated on the same quantized backbone
states. KL is measured in nats from BF16 to online. See `results.csv`
for global metrics, `scores.csv` for individual rows and `calls.csv` for
cross-mode digests. When batch layouts differ, the comparator records both
layouts and leaves the digest comparison blank. Matching layouts alone
do not establish that two calls used the same hidden states.
The timings in `ranks.csv` cover only the local
projection. They exclude the gather and cannot predict service latency.

#### Match TP2 projections by request and token

For a cross-mode comparison, repeat the five trials above in a **new private
directory**. Use the same model, flags and card order. Replace the invocation
inside the loop with the following command.

```bash
python -B -u -m tools.profiling.verify_online_lm_head "${MODEL:?}" \
    "${trial%-*}" "$out/$trial.json" --with-backbone --tp 2 --serial --save-serial "${flags[@]}" \
    >"$out/$trial.log" 2>&1
```

After the loop, run the serial comparator instead of the batched comparator.

```bash
python -B -m tools.profiling.compare_serial_tp2_head "$out"
```

Each prompt runs alone with greedy decoding. The comparator checks prompt
digests, greedy token IDs and batch-one decode replays. It accepts either
an exact token count or one extra projection after every Qwen3 EOS.
Each emitted ID must match the full-vocabulary first choice at its step.
The comparator verifies both ranks' arrays against the recorded input and
vocabulary digests before comparing hidden states and full scores.
`changes.csv` includes all projections. `returned.csv` covers only the positions
that produced returned tokens (including EOS). `details.csv` gives the
zero-based step within each prompt. A blank token marks a post-EOS row.
A difference in a hidden state means that step already differs before the head projection. Use `scores.csv` to
isolate the head against BF16 on each run's own inputs.
These checks exclude speculative decoding and concurrent traffic.

The temporary `*.rank*.npz` files contain model activations and scores.
Use public test prompts only, keep these files private and remove them
after comparison. The probe adds synchronization and copies, so do not use
its wall time to measure inference speed.

#### Check vocabulary padding and tied output heads

Use an untied BF16 Qwen3-8B checkpoint and a tied Qwen3.5-2B checkpoint.
The private boundary fixture retains every tokenizer ID and trims the two
tables to 151669 rows. TP2 pads the vocabulary to 151680 rows. Allow space
for copies of two shards. Use an executable filesystem for the Ascend
extension and keep the source checkpoints read-only.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
out="${SCRATCH:?}/vocab-test"
mkdir "$out"
python -B -m tools.profiling.prepare_vocab_tail "${MODEL:?}" "$out/trimmed" "$out/fixture.json"
run_head() {
    local name=$1 scheme=$2
    shift 2
    mkdir "$out/$name"
    ASCEND_RT_VISIBLE_DEVICES="${PAIR:?}" VLLM_ENABLE_V1_MULTIPROCESSING=1 \
        python -B -m tools.profiling.verify_online_lm_head "$out/trimmed" "$scheme" "$out/$name/result.json" \
        --tp 2 --with-backbone --vocab-tail "$@" >"$out/$name.log" 2>&1
}
run_tied() {
    mkdir "$out/$1"
    ASCEND_RT_VISIBLE_DEVICES="${CARD:?}" VLLM_ENABLE_V1_MULTIPROCESSING=0 \
        python -B -m tools.profiling.verify_tied_head "${TIED_MODEL:?}" "$2" "$3" "$out/$1/result.json" >"$out/$1.log" 2>&1
}
run_head ie int8
run_head ig int8 --graph
run_head me2 mxfp8
run_head mg mxfp8 --graph
run_tied tb bf16 tied-base
run_tied ti int8 tied-reject
run_tied tm mxfp8 tied-reject
run_tied xi int8 tied-target
run_tied xm mxfp8 tied-target
run_tied ki int8 tied-keep
run_tied km mxfp8 tied-keep
python -B -m tools.profiling.compare_vocab_tail "$out" "$out/evidence.json" --collect "$MODEL"
python -B -m tools.profiling.compare_vocab_tail "$out/evidence.json" "$out/report.json"
```

Set `PAIR` to two idle physical card IDs separated by a comma and `CARD`
to one idle ID. Check zero scores on padding, gathered vocabulary width,
byte-level weight and scale equality, and a synthetic FP32 bias on zero
inputs. The original Qwen3-8B head has no bias. A tied main head must
reject both an explicit head recipe and an explicit matching target.
Selecting only the 24 MLP down projections must preserve the shared
BF16 parameter, its address and its checkpoint bytes. Generation can
change when the backbone is quantized.

#### Isolate the LM head on GPQA Diamond

Use one idle A5 and an untied BF16 Qwen3-8B checkpoint. Use the same
GPQA Diamond JSONL as the existing Qwen evaluations. Set `MODEL`, `DATA`
and `CARD` before running. Keep the raw folder private. It contains answer
keys, per-item log probabilities and potentially sensitive log lines.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="$PWD/joint-gpqa"
mkdir "$out" "$out/raw"
for tag in bf16 int8-base int8-graph int8-split int8-eager mxfp8-base mxfp8-graph; do
    export VLLM_CACHE_ROOT="$out/cache-$tag"
    export TORCHINDUCTOR_CACHE_DIR="$out/inductor-$tag"
    python -B -u -m tools.profiling.eval_joint_head_gpqa "${MODEL:?}" "${DATA:?}" \
        "$tag" "$out/raw/$tag.json" >"$out/raw/$tag.log" 2>&1
done
python -B -m tools.profiling.compare_joint_head_gpqa "$out/raw" "$out/summary"
```

`bf16` is the floating-point reference. Each `-base` trial keeps the BF16
head on the online quantized backbone. Its `-graph` counterpart also quantizes
the head. The comparator rejects a head-only attribution if the input
digests differ. `int8-split` turns off only Ascend norm-quant fusion.
`int8-eager` runs without graph replay. The probe compares the online
projection against a same-recipe offline layer on the captured inputs.

Scoring uses single requests and ranks A through D at the first token.
Ties go to the first label. Review ties in `results.csv` and paired losses,
gains and changes between incorrect options in `pairs.csv`. The
`uniform_tie_correct` column credits the correct answer with 1/k when
it shares first place with k-1 others. `choice_nll_nats` is mean negative
log likelihood after renormalizing over A-D only. The first-token
task alone does not establish decode performance. A separate trace checks
graph replay before timing. See `bench.csv` for medians from seven timed
runs after two warmups, each with 128 input and 64 output tokens per request.
Use repeated, interleaved runs for performance decisions. Share only aggregate
results and remove the private inputs and raw scores from the scratch area
after validation.

#### Audit GPQA generation and truncation

The first-token probe above is a regression check. It disables thinking
and ranks the four option tokens without generating a solution. To check
the evaluation protocol, run a BF16 reference on one idle A5 with enough
memory for the 64 GiB KV cache, model and execution buffers.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
python -B -u -m tools.profiling.audit_gpqa_generation "${MODEL:?}" "${DATA:?}" "$PWD/gpqa-generation"
```

Use the same Qwen3-8B checkpoint and GPQA Diamond file. The output
directory must be new. The direct run uses greedy decoding for up to
128 tokens. It compares the complete prompt token stream against the
historical first-token run. The thinking run uses the
[model card](https://huggingface.co/Qwen/Qwen3-8B#best-practices)
settings with up to 32,768 output tokens. Both runs verify the exact
prompt IDs returned by the engine and reserve the entire output budget
inside a 40,960-token context.

Inspect `summary` in each JSON. All 198 questions count. An output
that hits the length limit or lacks a valid final choice is scored as
incorrect. In thinking mode the scorer requires exactly one closing
think marker and checks only the text after it. Compare `literal_correct`
(single letters only) against `correct` (also accepts simple formatting).
`no_answer` includes `length`. Keep item-level records private.
Changing the thinking mode and sampling settings together tests a
different protocol. Single-seed results are unsuitable for release
decisions or attributing differences to quantization alone.

The companion diagnostic repeats first-token scoring one question at a
time and counts how often the unrestricted first token is an option.
Then it allows 8,192 tokens with thinking off, first using the same
instructions and then requesting an explanation and a final answer line.
The direct format check scores the entire response. The last-line check
accepts only a choice on the final line, including simple answer markers.
Both reject length stops. Keep both counts to expose parsing sensitivity.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
python -B -u -m tools.profiling.audit_gpqa_direct "${MODEL:?}" "${DATA:?}" "$PWD/gpqa-direct"
```

To use the non-thinking parameters from the
[Qwen3 technical report](https://arxiv.org/html/2505.09388v1), run the
same direct audit with `--sample` and a new output directory. This uses
a 64 GiB KV cache, a 40,960-token context, up to 32,768 output tokens,
temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5.
Each setting uses the same question order and shuffled choices.
The prompts and strict parser are local diagnostics.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
python -B -u -m tools.profiling.audit_gpqa_direct "${MODEL:?}" "${DATA:?}" "$PWD/gpqa-sampled" --sample
```

#### Compare GPQA choices after thinking

Use a fresh private folder. The intermediate files contain questions
as tokens, answer keys and the final answer text. Keep them off shared
storage. The script discards the thinking tokens after rescoring.
The following example uses a single card. For two independent engines,
set the last two arguments to `0 2` and `1 2` on separate idle cards,
use distinct output directories and pass both JSON files to the comparator.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
python -B -u -m tools.profiling.audit_gpqa_thought "${MODEL:?}" "${DATA:?}" "$PWD/thought" 0 1
python -B -m tools.profiling.compare_gpqa_thought "$PWD/aggregate.json" "$PWD/thought/private.json"
```

Use the same 198 questions and model as the generation audit. First,
compare A-D with the empty thought template. For a completed response
with exactly one closing think marker, cut the sequence immediately
after that token. Discard everything that follows before scoring.
Append the usual two newlines and compare A-D again. The cue control
adds `Answer:` and compares tokens containing a leading space. The
scorer checks token boundaries. Each variant uses a separate prefill.
No gold choice is passed to the model.

Inspect `counts` in the aggregate. `direct`, `after` and `cue` are forced
choices. `strict` and `last` measure final-answer extraction from the
unmodified generation. Always use 198 as the denominator and report
coverage. The `natural` count indicates how often the greedy next token
was one of the four options. Wins and losses use only the questions
scored by the corresponding variant. Repeat sampling with multiple seeds
before drawing conclusions about model quality.

#### Compare quantized GPQA generation and BF16 prefix replay

Use the Qwen3-8B BF16 checkpoint, the original 198 GPQA Diamond questions
and the same TP1 settings as the thinking diagnostic above. Each engine
needs room for 64 GiB of KV cache plus weights and runtime buffers.
The following commands run sequentially on a single idle A5. Choose
a private, empty scratch location. The BF16 JSON includes the reasoning
prefixes needed for replay. All private JSON files contain sensitive
evaluation data. Keep them local and delete them after aggregation.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="${SCRATCH:?}/gpqa-quantized"
mkdir "$out"
for part in 0 1; do
    python -B -u -m tools.profiling.audit_gpqa_thought "${MODEL:?}" "${DATA:?}" "$out/bf16-$part" "$part" 2 --save-prefixes
    for scheme in int8 mxfp8; do
        python -B -u -m tools.profiling.audit_gpqa_thought "$MODEL" "$DATA" "$out/$scheme-$part" "$part" 2 --scheme "$scheme"
        python -B -u -m tools.profiling.audit_gpqa_thought "$MODEL" "$DATA" "$out/$scheme-replay-$part" "$part" 2 --scheme "$scheme" --replay "$out/bf16-$part/private.json"
    done
done
python -B -m tools.profiling.compare_gpqa_quantized "$out/summary.json" \
    --bf16 "$out"/bf16-[01]/private.json \
    --int8 "$out"/int8-[01]/private.json --mxfp8 "$out"/mxfp8-[01]/private.json \
    --int8-replay "$out"/int8-replay-[01]/private.json --mxfp8-replay "$out"/mxfp8-replay-[01]/private.json
```

Each online engine converts the backbone and the independent output head.
In the independent runs the model generates its own reasoning before
scoring. In replay it receives the BF16 tokens through the closing think
marker and recomputes every hidden state. The original final answer is
excluded from the input. Replay measures how changing the model affects
scores for a fixed token sequence. It cannot isolate the output head
alone. The `_switch` pairs hold the quantized weights fixed and change
the source of the reasoning tokens.

Compare the `after` and `cue` variants separately. Count incomplete
answers as incorrect out of 198. Paired flips and exact two-sided
McNemar tests use only the intersection of scored questions. Report
how many answers are missing for either member. The single seed
and unadjusted comparisons are diagnostic. Use independent seeds and
the agreed evaluation protocol for release decisions.

A first-position score mismatch between independent engines fails
the comparison by default. For diagnosis, add `--diagnose` to the
comparison command and choose a fresh output path. Inspect
`controls.<scheme>.passed`, changed rows and choice flips before
interpreting any pair. A failed control remains a failure in this mode.
Repeat on one engine with fixed request grouping to investigate.

#### Test GPQA submission size within one engine

Run this before cleaning up the private inputs from the previous section.
This checks the batch sensitivity of prefill using the same BF16 prefix
tokens, including for the quantized models. It generates no new reasoning.
Use one idle card per active engine and a new output directory.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="${SCRATCH:?}/gpqa-quantized"
for scheme in bf16 int8 mxfp8; do
    trial="$scheme-replay"
    if [ "$scheme" = bf16 ]; then trial=bf16; fi
    python -B -u -m tools.profiling.audit_gpqa_batches "${MODEL:?}" "${DATA:?}" "$scheme" \
        "$out/batches-$scheme" "$out"/bf16-[01]/private.json
    python -B -m tools.profiling.compare_gpqa_batches "$out/batches-$scheme" "$out/$scheme-batches.json" \
        --bf16 "$out"/bf16-[01]/private.json --trial "$out"/"$trial"-[01]/private.json \
        --own "$out"/"$scheme"-[01]/private.json
done
```

Every variant uses the same engine for the four passes. Submit 99, 1, 1
and 99 prompts per call. Engine scheduling may split requests further.
Compare passes 0 and 3 for repeated grouping and 1 and 2 for repeated
single requests. Compare 0 and 1, then 3 and 2 for submission effects.
The comparator also checks the earlier run and its independent-generation
control. A changed score need not change the winning option. A stable
overall count need not imply the same choices. Keep the per-item score
files private and export only the aggregate reports.

#### Compare online loading with a matching offline checkpoint

Use the original untied BF16 Qwen3-8B and the same GPQA Diamond file.
Run from the repository root in an A5 environment. Use private scratch
space with at least 10 GiB available for each disposable checkpoint plus
space for runtime caches. The checkpoint includes the output head and
excludes the token embedding. The MXFP8 exporter uses the same NPU
primitive on unfused source tensors. INT8 uses a separate CPU reference
with rounded BF16 per-channel scales and no smoothing.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
s="${SCHEME:?set int8 or mxfp8}"
dir="${SCRATCH:?}/joint-$s"
mkdir "$dir"
python -B -m tools.profiling.export_qwen3_joint "${MODEL:?}" "$dir/ref" "$s"
for mode in online offline; do
    for part in 0 1; do
        r="$dir/$mode-$part"
        python -B -m tools.profiling.eval_gpqa_checkpoint "$MODEL" "$dir/ref" "${DATA:?}" \
            "$s" "$mode" "$part" "$r"
        python -B -m tools.profiling.replay_gpqa_checkpoint "$MODEL" "$dir/ref" "$DATA" \
            "$r/private.json" "$r-replay.json"
    done
done
python -B -m tools.profiling.compare_gpqa_checkpoint "$s" "$dir/summary.json" \
    --online "$dir"/online-[01]/private.json --offline "$dir"/offline-[01]/private.json
```

You may distribute the four runs across idle cards. Keep each replay on
the original card. The main run submits 99 prompts together, rescores
one at a time, then measures two fixed workloads. Replay changes the
loader, keeps the reasoning prefix, repeats serial scoring and repeats
the fixed workloads. The two runs have different warm-up histories.
Do not use throughput from variable-length generation as a speed gate.

Check exact tensor digests, graph replay, identical outputs, completion
counts and changed choices separately. Compare scores on matched
prefixes for the effect of the loader. Count unfinished answers as
incorrect in the full-set denominator. The answer cue is a diagnostic
forced choice, not an official benchmark protocol. Keep private JSON,
generated prefixes and checkpoint files out of published results.

#### Interleave online and offline engines on one A5

Use the matching disposable checkpoint from the previous section.
Pick an idle A5 with room for both engines. Both runs use the same
card and a fresh pair of processes. The second run reverses the launch
order and workload order. CANN profiling must produce kernel_details.csv.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
s="${SCHEME:?set int8 or mxfp8}"
dir="${SCRATCH:?}/joint-$s"
for first in online offline; do
    python -B -m tools.profiling.bench_checkpoint_pair "${MODEL:?}" "$dir/ref" "$s" \
        "$first" "$dir/first-$first"
done
python -B -m tools.profiling.compare_checkpoint_pair "$dir/first-online" \
    "$dir/first-offline" "$dir/interleaved.json"
```

Run this comparison with dedicated devices and a fixed host workload.
Both engines stay resident with 8 GiB of KV cache each. Each batch runs
to completion before the next one starts. Five workloads cover batch
sizes 1, 8 and 64, a 4096-token prompt and a 256-token decode. Warm up
each engine five times per workload, then alternate ABBA and BAAB over
12 blocks. Each block ratio divides total offline time by total online
time for identical token counts. Compare per-order medians, the pooled
throughput ratio, repeated offline spread and the TTFT and TPOT tails.
The low and high fields are order statistics for a nominal 95% median
interval assuming independent blocks. Drift can violate this assumption.

Check the number of distinct output digests before interpreting the
timings. A value above one needs investigation. The post-timing profile
uses a fresh batch of eight and three decode graph replays. Compare
operator signatures and counts inside and outside the graph. Inspect
unmatched signatures in the raw counters before interpreting differences.
These are closed-loop engine trials, not a request-rate or service SLA test.

#### Restart the online service between two paired HTTP trials

Use the same Qwen3-8B checkpoint and offline reference as in the paired
streaming experiment. Reserve one idle A5 for three simultaneous TP1
servers with 8 GiB of KV cache each. Use a short scratch path. The
driver reads Linux process counters and calls `npu-smi` for the visible
physical card after each timed window.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
s="${SCHEME:?int8 or mxfp8}"
dir="${SCRATCH:?}/joint-$s"
python -B -m tools.profiling.monitor_stream_crossover "$dir/cross" "$dir/cpu.log" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true' EXIT
python -B -m tools.profiling.bench_stream_crossover "${MODEL:?}" "$dir/ref" "$s" "$dir/cross"
wait "$observer"
trap - EXIT
python -B -m tools.profiling.compare_stream_crossover "$dir/cross/run.json" "$dir/cross.json" --samples "$dir/cpu.log"
```

Start the online server before two independent offline controls. Exercise
all six service orders per workload. Restart only the online server and
reverse the order for each input. The controls stay loaded throughout.
INT8 covers 512-token output. MXFP8 also covers one and 32 concurrent
requests with 64-token output. Requests use matched synthetic token IDs.

Divide the mean of both offline durations by the online duration for
equal output counts. Report each control separately, pooled request
percentiles and complete token digest agreement. Compare the first and
last launches with care. Restart order and elapsed time change together.
Process CPU time covers all threads. Context switches and CPU placement
describe only the main thread at the window boundaries. Device samples
are taken after the requests finish and cannot attribute kernel time.

#### Measure paired streaming requests with the output head enabled

Prepare the matching offline reference as above. Use one idle A5 that
can hold two independent servers with 8 GiB of KV cache each. Run from
the repository root with a short scratch path for Unix sockets.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
s="${SCHEME:?int8 or mxfp8}"
dir="${SCRATCH:?}/joint-$s"
python -B -m tools.profiling.bench_joint_stream "${MODEL:?}" "$dir/ref" "$s" online "$dir/http"
python -B -m tools.profiling.compare_joint_stream "$dir/http/run.json" "$dir/http.json"
```

The fourth argument chooses which server starts first. For a second run
choose `offline` and fresh output paths. The two services use separate
Unix sockets. Only one receives traffic per window. The worker snapshots
145 quantized modules and checks addresses on the first decode replay.
The timing loop runs after warmup and excludes startup.

For each workload, three seeds and both request orders give six pairs
of windows. Compare the median of paired throughput ratios with the
ratio from total durations. With fixed arrivals, check send delays, time
to first token, per-token time, request tail latency and time to drain
the queue. Low offered loads can mask capacity differences. Output
lengths are fixed for timing. Token digests test repeatability and do
not measure answer quality.

#### Quantify single-request INT8 variation using two offline controls

Use the same offline reference and one idle A5 with enough free memory
for three engines (each reserves 8 GiB of KV cache). Keep the host idle
and use the same physical card throughout if testing launch order.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
dir="${SCRATCH:?}/joint-int8"
for position in 0 1 2; do
    python -B -m tools.profiling.bench_int8_single "${MODEL:?}" "$dir/ref" "$position" "$dir/slot-$position"
    python -B -m tools.profiling.compare_int8_single "$dir/slot-$position" "$dir/result-$position.json"
done
```

The position specifies when the online engine starts. The offline
engines read the same checkpoint into separate processes. Per round all
six execution orders run once. Each call generates 64 tokens on a single
128-token prompt. Divide the average duration of the two offline
controls by the online duration for equal numbers of requests. Also
compare each control separately and report the offline-to-offline ratio.
A difference between devices can confound differences in launch order.

After timing, profile each engine with 16 batch-one decode replays.
The interval between successive graph starts includes graph kernels,
gaps within the graph span and the time until the next graph starts.
Kernel coverage uses interval unions to avoid double counting parallel
streams. Time not covered by recorded kernels cannot be assigned to
host code without further evidence. Compare latency from unprofiled
requests separately from device intervals during profiling.

#### Interleave two independent output head engines

On a single idle A5 with room for **two engines**, set `CARD` and `MODEL`
to the physical device and the local indexed Qwen3-8B BF16 checkpoint.
The two engines reside on the same card. Only one generates at a time.
Keep each pair in its own process and use fresh caches.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="$PWD/head-pairs"
mkdir "$out"
for tag in int8-trace mxfp8-trace mxfp8-control int8-control; do
    flags=()
    if [[ "$tag" == *-trace ]]; then flags=(--trace); fi
    python -B -u -m tools.profiling.bench_joint_head "${MODEL:?}" "${tag%-*}" \
        "$out/$tag" "${flags[@]}" >"$out/$tag.log" 2>&1
    cp "$out/$tag.log" "$out/$tag/load.log"
done
python -B -m tools.profiling.compare_head_interleaved "$out"
```

The trace run loads the BF16 head first and records allocation history
during weight loading. The control reverses launch and batch order with
history off. Both runs keep the quantized backbone and graph settings fixed.
The comparator checks tensor digests and independently measured BF16 source
lifetimes. `memory.csv` reports per-worker allocator deltas during model load,
excluding graph capture and KV cache. A single live source can still raise
the absolute peak if its conversion happens late in the load.

For each batch size, each of eight blocks contains four generation calls.
The order alternates between ABBA and BAAB. A uses a BF16 head. B quantizes the head online.
In `blocks.csv`, a ratio greater than one means that the online head
completed the same token budget faster. Inspect both orders and both
runs before drawing conclusions from the combined median in `results.csv`.
This benchmark does not measure minimum deployment capacity.

#### Check early output-head loading

For an untied dense Qwen3 model without pipeline parallelism, the
`ascend_online` loader delivers the selected meta-device output head
before the backbone. This avoids materializing the large floating-point
vocabulary matrix when the quantized backbone is already resident. All
checkpoint headers are still validated before prefetch or delivery.
A floating-point head retains the previous order. The optimization does
not reduce the size of the largest individual source matrix.

To verify the order on one idle A5, use the same BF16 checkpoint and
GPQA Diamond file as above. Each run starts a fresh engine. Keep the
trace and the untraced control separate.

```bash
set -eu
umask 077
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
out="$PWD/head-first"
mkdir "$out"
for tag in int8-trace mxfp8-trace mxfp8-control int8-control; do
    flags=()
    if [[ "$tag" == *-trace ]]; then flags=(--trace); fi
    export VLLM_CACHE_ROOT="$out/cache-$tag"
    export TORCHINDUCTOR_CACHE_DIR="$out/inductor-$tag"
    python -B -u -m tools.profiling.check_head_first "${MODEL:?}" "${DATA:?}" \
        "${tag%-*}" "$out/$tag.json" "${flags[@]}" >"$out/$tag.log" 2>&1
done
```

Check `measured.head_order`, `source_count` and `pending` in the trace.
Expect 1, 1 and 0 respectively. Use the control's `measured.peak_bytes`
to confirm the peak independently. Compare `worker.hidden`,
`worker.vocabulary` and `gpqa.scores` to the corresponding `-graph`
entry in the earlier task evaluation. The JSON reports the common
benchmark settings under `meta.settings` and the scoring worker extension
used for this probe under `extension`.

### Run the Qwen3.5 MoE text path with MXFP8

This single-card A5 example selects language-model projections and routed
experts. The vision tower is excluded even when `language_model_only` is set.
On Qwen3.5-35B-A3B, check the startup summary for 190 online Linear modules
and 40 online MoE groups. A group contains both fused Gate/Up and Down
weights. Leave the router, embeddings and output head in their original
precision.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/models/Qwen3.5-35B-A3B",
    language_model_only=True,
    dtype="bfloat16",
    quantization_config={"linear": "mxfp8", "moe": "mxfp8", "ignore": ["visual.*"]},
    safetensors_load_strategy="lazy",
    enforce_eager=True,
    max_model_len=512,
    max_num_batched_tokens=512,
    max_num_seqs=2,
    kv_cache_memory_bytes=2 * 1024**3,
    gpu_memory_utilization=0.92,
)
print(llm.generate("The capital of France is", SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text)
```

Use `load_format="ascend_online"` when the deployment requires the checked
loading order. Measure that configuration separately from the default
loader above.

### Use the same MXFP8 layer coverage with a published Qwen3.5 FP8 checkpoint

For Qwen3.5-35B-A3B-FP8 with dynamic 128 × 128 block scales, the default
loader already converts the published FP8 projections to MXFP8 on A5. To
check the source index and enforce weight/scale ordering, enable the
ordered loader and select the same projections explicitly. Leave the
floating-point linear-attention B/A projections out of the recipe.
Including them adds 30 online Linear modules and changes the comparison.

The example uses two visible Ascend 950DT devices and the V2 model runner.
Set `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `VLLM_USE_V2_MODEL_RUNNER=1` and
`HCCL_OP_EXPANSION_MODE=AIV` before starting Python.

```python
from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model="/models/Qwen3.5-35B-A3B-FP8",
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enable_expert_parallel=False,
        load_format="ascend_online",
        safetensors_load_strategy="lazy",
        quantization_config={
            "linear": "mxfp8",
            "moe": "mxfp8",
            "ignore": [
                "visual.*", "*.gate", "*.shared_expert_gate", "*.conv1d",
                "*.in_proj_ba", "*.in_proj_a", "*.in_proj_b",
            ],
        },
        enable_prefix_caching=False,
        max_model_len=8192,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.50,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8],
        },
    )
    print(llm.generate("The capital of France is", SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text)


if __name__ == "__main__":
    main()
```

For this checkpoint, the startup summary should report 160 Linear modules
and 40 expert groups as `existing_repack`. Each selected layer uses the
current FP8 conversion path once. To run the default control, omit both
`load_format` and `quantization_config`. Set `enable_expert_parallel=True`
in both runs to distribute routed experts instead of slicing their
intermediate dimensions. Compare outputs within the same parallel setup.

### Validate the published GLM-5.3-Flash FP8 checkpoint on A5

For the GLM-5.3-Flash text path, the ordered loader supports the published
E4M3 checkpoint with dynamic activation quantization, 128 × 128 blocks and
FP32 source scales. It checks every file header before delivering weights,
including vision and MTP entries, even for language-only inference. Preserve
the original `modules_to_not_convert` list. The linear-attention output
projection stays floating point while the indexed-attention output
projection carries block scales.

For this checkpoint, the ordered loader groups each language layer and
visits layers by their first shard. It keeps each FP8 weight next to its
scale, even if the two tensors are in different files. If a custom shard
layout would cause more file switches, the loader retains the original
model order. This optimization does not affect BF16 checkpoints or the
default loader. A reduction in file switches does not guarantee a shorter
startup. Compare repeated launches with the same page cache conditions.

These options select the MLPs on four Ascend 950DT devices. The checkpoint
configuration continues to handle attention. In particular, the fused Q/KV
input projection, Q output projection and attention output projection use
the default block FP8 conversion. The absorbed KV projection stays BF16.

```python
from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model="/models/GLM-5.3-Flash",
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        load_format="ascend_online",
        safetensors_load_strategy="lazy",
        quantization_config={
            "linear": "mxfp8",
            "moe": "mxfp8",
            "ignore": ["*.self_attn.*", "visual.*", "*.visual.*"],
        },
        enforce_eager=True,
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
    )
    outputs = llm.generate("The capital of France is", SamplingParams(temperature=0, max_tokens=12))
    print(outputs[0].outputs[0].text)


if __name__ == "__main__":
    main()
```

Use four idle devices in ascending order with the V2 runner, the spawn
multiprocessing method and `HCCL_OP_EXPANSION_MODE=AIV`. For this revision,
expect 132 `existing_repack` targets per rank (90 Linear and 42 routed expert
groups). The 33 attention modules handled by the checkpoint are outside
this explicit selection. The `converted` counter counts newly quantized
floating-point layers and should stay zero for this recipe.

To check the real index and exercise missing pairs or incorrect shard
assignments, run the following from the repository root. The checks use
temporary links to the source shards and leave the checkpoint untouched.

```bash
python -m tools.profiling.verify_fp8_manifest /models/GLM-5.3-Flash manifest.json
```

For decode-only ACL Graphs, use the same four-card configuration and replace
`enforce_eager=True` and `max_num_seqs=2` in the example with
`**graph_options`. Define these options before constructing `LLM`. Prefill
stays in Eager mode.

```python
graph_options = {
    "enforce_eager": False,
    "max_num_seqs": 8,
    "compilation_config": {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    },
}
```

To compare the default and ordered loaders, run the probes sequentially in
the repository root with fresh output filenames. The first command builds
an independent reference using one idle NPU. Replace the device IDs and
model path as needed.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_OP_EXPANSION_MODE=AIV
src=/models/GLM-5.3-Flash
ASCEND_RT_VISIBLE_DEVICES=0 python -m tools.profiling.reference_glm5_block_fp8 "$src" reference.json
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python -m tools.profiling.probe_glm5_graph "$src" default default.json
python -m tools.profiling.probe_glm5_graph "$src" ordered ordered.json
python -m tools.profiling.compare_glm5_graph default.json ordered.json reference.json > graph.csv
```

The checker verifies all four ranks, including the actual decode replays
in a separate 16-token probe. The timing runs use 128 input and 128 output
tokens per request and exclude two warmup batches. Inspect `matching_samples`
and `distinct_outputs` alongside `ratio_pct`, which compares throughput with
the default loader for this same FP8 source. To collect an Eager control,
repeat both probes with `--eager` and new filenames, then compare those
files with `--execution eager`.

#### Compare GLM-5.3-Flash with a ModelSlim MXFP8 checkpoint

Use the original FP8 tokenizer for both runs. The probe fixes the option
order and closes the thinking block before scoring one token. It checks
the GPQA Diamond JSONL, token IDs and labels against the digests in
`probe_glm5_gpqa.py`. Use the matching 198-question split and the ModelSlim
conversion identified in `compare_glm5_gpqa.py`. Keep the prepared prompts
and run files private. Only the comparison summary omits per-question data.

Start with `src` and `reference.json` from the previous example. Replace the
paths and device IDs with local values. Run the two engines sequentially on
the same four idle cards.

```bash
umask 077
ms=/models/GLM-5.3-Flash-w8a8-mxfp8
data=/datasets/gpqa_diamond/train.jsonl
python -m tools.profiling.probe_glm5_gpqa "$src" prepare inputs.json "$data"
python -m tools.profiling.reference_glm5_block_fp8 "$ms" offline-ref.json --offline
ASCEND_RT_VISIBLE_DEVICES=0 python -m tools.profiling.sample_glm5_mxfp8 "$src" "$ms" samples.csv
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python -m tools.profiling.probe_glm5_gpqa "$src" offline ms.json inputs.json --offline "$ms"
python -m tools.profiling.probe_glm5_gpqa "$src" ordered explicit.json inputs.json
python -m tools.profiling.compare_glm5_gpqa ms.json explicit.json reference.json offline-ref.json > summary.json
```

Each engine must match its own reference. Inspect `offline_identical` for
the number of shared weight and scale tensors with identical bytes across
the two checkpoints. `samples.csv` measures decoded differences on eight
projections before partitioning. Check `gpqa.paired` for answer changes.
Use the independent decode benchmark for throughput and graph replay.
The single-token questions only exercise prefill.

#### Trace GLM-5.3-Flash prefill differences across hosts

Run this diagnostic on a dedicated engine with the same source and prepared
GPQA inputs on both hosts. The probe checks all named parameters, repeats
the fixed batches, and records activation digests for the first batch and
a synthetic batch. The trace adds CPU copies and synchronization. Exclude
these runs from performance measurements.

```bash
umask 077
export ASCEND_RT_VISIBLE_DEVICES=1,2,3,4
python -m tools.profiling.probe_glm5_drift "$src" native.json inputs.json
python -m tools.profiling.probe_glm5_drift "$src" detail.json inputs.json --mixing
ASCEND_RT_VISIBLE_DEVICES=6 python -m tools.profiling.probe_glm5_norm norm.json
```

The optional `--mixing` mode records the first decoder layer's
hyper-connection inputs and outputs. After tracing, it temporarily replaces
the mHC normalization helper with explicit FP32 operations for one scoring
pass. It restores the original helper and scores the same inputs again.

For an isolated control, run the first command below on host A. Transfer
the private coefficients to host B and run the second command there. Keep
the source weights identical. Compare the two reports with
`validate_replay` in `probe_glm5_mhc.py`. The replay uses synthetic inputs
and the layer-zero mixing coefficients. It does not modify model weights.

```bash
ASCEND_RT_VISIBLE_DEVICES=6 python -m tools.profiling.probe_glm5_mhc "$src" first.json --export mix.json
ASCEND_RT_VISIBLE_DEVICES=6 python -m tools.profiling.probe_glm5_mhc "$src" second.json --replay mix.json
```

Use the same trace mode for both inputs to the comparison. Keep the raw
runs, question labels and coefficient files private.

```bash
python -m tools.profiling.compare_glm5_drift host-a/detail.json host-b/detail.json reference.json > paired.json
```

Inspect `probes[].first` for the earliest unequal boundary on each rank,
`comparison.paired` for changed choices and `controls` for the normalization
experiment. A digest identifies a difference without measuring its size.
A first difference on one batch alone cannot explain every answer change.

### Check GLM-5.3-Flash BF16 against online HiF8 on eight A5 devices

Use the language model with TP8 and EP8. Reserve devices 0 through 7 for
both runs. The online recipe covers the dense MLPs, shared experts and
routed experts. Attention, vision and the output head are outside this
comparison. Use the original GLM-5.3-Flash tokenizer and template from the
official FP8 release to reproduce the fixed GPQA prompts. Both engines load
the same BF16 checkpoint and consume the same prepared token IDs.

```bash
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
src=/models/GLM-5.3-Flash-BF16
python -m tools.profiling.probe_glm5_gpqa /models/GLM-5.3-Flash prepare inputs.json /data/gpqa_diamond/train.jsonl
python -m tools.profiling.probe_glm5_hif8 "$src" bf16 base.json inputs.json
python -m tools.profiling.probe_glm5_hif8 "$src" online online.json inputs.json --reference --interim measured.json
python -m tools.profiling.compare_glm5_hif8 base.json online.json > summary.json
```

Keep the inputs and raw measurements private. Compare the two rounds of
forced-choice scoring with within-engine repeats. The throughput probe
uses separate synthetic inputs. The graph probe checks actual decode
replays for batches 1, 2, 4 and 8 on each rank.

The optional snapshot preserves measurements before the reference pass.
The full comparison requires `--reference`. This pass rereads the BF16
projections on the host, computes row scales before splitting the input
dimension, maps experts to their local slots and uses the native NPU HiF8
cast. It checks codes and FP32 scales after restoring logical layout.
Any mismatch makes the comparison exit with a nonzero status. This check
shares the hardware cast with the online method. A throughput comparison
with an offline engine requires a separate run using the same recipe.

#### Compare with a temporary ModelSlim HiF8 engine

Use the same worker settings, source directory and private inputs as above.
Reserve eight A5 devices. The writer uses one device, releases it and
leaves a CPU process holding 120 sealed memory files. For this specific
checkpoint, budget 315 GiB of host RAM for the payload plus conversion
and engine headroom. Check host and container limits separately. Allow
at least 6 GiB free in `/dev/shm` for staging a single shard. The source
directory stays read-only. Use a new private output directory for each run.

Start the holder in a separate terminal in the same container. Wait for its
`EXPORTED` line before launching the engines. The timeout starts after export.

```bash
umask 077
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
  python -m tools.profiling.export_glm5_hif8 /models/GLM-5.3-Flash-BF16 "$PWD/offline-glm" --seconds 7200
```

In the first terminal, check that all eight devices are free before each
launch. Release the memory files after the offline engine exits.

```bash
python -m tools.profiling.probe_glm5_hif8 "$src" offline slim.json inputs.json \
  --digests --offline "$PWD/offline-glm"
touch "$PWD/offline-glm/release"
python -m tools.profiling.probe_glm5_hif8 "$src" online fresh.json inputs.json --digests
python -m tools.profiling.compare_glm5_hif8_pair slim.json fresh.json --anchor online.json > pair.json
```

The exporter converts the MLP projections in layers 0 through 44. It keeps
attention, vision, the prediction layer and the output head unchanged.
The offline engine uses `quantization="ascend"` and the ModelSlim description.
The online engine starts from BF16. Both probes collect SHA-256 digests
before measuring throughput. The optional `--anchor` compares the online
digests with the independent reconstruction from the previous section.
A shared deviation can survive a two-way comparison. Inspect paired scores,
replay sequences and benchmark output digests separately. A throughput
ratio of 100 means equal median throughput. The in-memory checkpoint and
the source filesystem have different I/O costs, so compare steady-state
performance separately from initialization time.

#### Repeat GLM HiF8 on four A5 devices

Use the same private inputs and worker settings. Create the temporary
checkpoint as described above and retain it through both offline starts.
Choose a holder timeout that covers the four sequential runs. The same
four physical devices must be free before each launch.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
probe_glm_timing() {
    python -m tools.profiling.probe_glm5_hif8 "$src" "$1" "$2" inputs.json \
        --tp 4 --digests --timing "${@:3}"
}
probe_glm_timing offline a.json --offline "$PWD/offline-glm"
probe_glm_timing online b.json
probe_glm_timing online c.json
probe_glm_timing offline d.json --offline "$PWD/offline-glm"
touch "$PWD/offline-glm/release"
python -m tools.profiling.compare_glm5_timing a.json b.json c.json d.json > timing.json
```

The four independent starts put the offline path first in one pair and
last in the other. Compare `pairs[0]` (A vs B) and `pairs[1]` (D vs C).
The remaining pairs check consistency across starts. Short trials rotate
the four batches and two generation lengths (1 and 16). Each case occupies
each position once after two warmup cycles. The 128-token workload retains
the original fixed order.

For each batch, take the median across requests, then the median over
measured batches. Report frontend time to first token separately from
engine queue time and the interval between scheduling and the first token.
The latter includes engine execution and scheduling effects. It does not
isolate device kernel time. The capacity bound assumes resident weights,
the same device type and a fixed 2 GiB KV budget per device. It excludes
CPU offload. BF16 inference and full source reconstruction still require
the eight-device probe.

#### Measure GLM HiF8 source residency during loading

Use the same BF16 checkpoint and four idle A5 devices. Run the two
processes sequentially. These probes skip GPQA and the offline export.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python -m tools.profiling.probe_glm5_hif8 "$src" online trace.json \
    --tp 4 --digests --load-audit trace
python -m tools.profiling.probe_glm5_hif8 "$src" online control.json \
    --tp 4 --digests --load-audit control
python -m tools.profiling.compare_glm5_load_memory trace.json control.json > loads.csv
```

The trace matches each local BF16 allocation to its completed free and
checks the previous conversion event before materializing the next
module. Gate/Up and Down count as a single routed expert module, with
two source tensors. The comparator checks EP ownership, HiF8 weights
and scales, and fixed graph outputs. Inspect `peak_layers`,
`pending_reads` and `peak_delta_bytes` per rank. A failed residency
check exits nonzero after writing the measurements.

The loader peak excludes KV cache allocation and graph capture.
The source limit covers only the targeted BF16 weights. Retained BF16
parameters and temporary conversion buffers also contribute to the
loader peak. Both runs quantize online, so their elapsed times cannot
measure startup overhead against BF16 inference.

### Measure Qwen BF16 and HiF8 startup on one A5

Use a local BF16 Qwen3-8B or Qwen3.5-35B-A3B checkpoint. This Linux
benchmark needs enough host memory to stage the input and exported
checkpoint. It checks for three times the input size plus 128 GiB of
available RAM. Reserve 16 GiB of shared memory for temporary export
files. Run from the vllm-ascend repository with one idle physical card.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn HCCL_OP_EXPANSION_MODE=AIV
export PYTHONPATH="$PWD:$PYTHONPATH"
python -B -m tools.profiling.bench_load_hif8 "$MODEL" warm.json
python -B -m tools.profiling.compare_load_hif8 warm.json
```

For Qwen3.5-35B-A3B, pass `--moe` to the first command and select a
fresh output name for both commands. Only the language model runs.
The benchmark exports a temporary offline reference in a separate
process. The BF16 baseline and ordered online loader share the same
sealed memory files. The offline loader reads the exported HiF8 files.
Each run requires full file-page residency immediately before timing.

Each of the six possible startup orders runs once, with one fresh
process per configuration. The interval starts at weight loading and
ends after layout processing and device synchronization. Compare the
median online duration with the BF16 and offline medians separately.
Inspect the six paired differences for variability. These measurements
cover warm file pages only. Export, staging and KV cache setup are
outside the timed interval.

#### Check Qwen cold file-page startup on private disk copies

For cold trials, set `SCRATCH` to a writable directory outside the
checkpoint. Allow twice the original weight size plus 18 GiB of free
space on that filesystem. Keep the same single-device settings as
above. For Qwen3.5-35B-A3B, add `--moe` to the benchmark command.

```bash
python -B -m tools.profiling.bench_load_hif8 "$MODEL" cold.json --cold-scratch "$SCRATCH"
python -B -m tools.profiling.compare_load_hif8 cold.json
```

This mode prepares private BF16 and offline HiF8 files in one temporary
directory. It flushes the copies and makes them read-only. Before each
launch it requests eviction of the selected copies with
`POSIX_FADV_DONTNEED`. The worker checks file identity and measures
residency immediately before timing. A trial with over 1% of checkpoint
pages resident fails. The tool never requests eviction on the original
weights or drops system-wide caches.

The suite waits up to 600 seconds for the chosen device before each
launch. Set `--idle-timeout` to adjust that interval. After an
interruption use a new output name and add `--resume cold.jsonl`.
Use the same device and checkpoint. Resume requires an incomplete,
ordered journal and matching hashes for the restored files and
metadata. The result records where the new private copies begin.

To check an interrupted cold run without assigning a pass or fail, run
`python -B -m tools.profiling.compare_load_hif8 cold.jsonl --incomplete-journal`.
For prefetch, also pass `--prefetch-log` with only the completed sections.
This reports counts and the next scheduled launch. Full comparisons
still require all 18 starts. The Qwen3.5 reference exporter now sorts
JSON keys to keep the index stable across processes. If a journal from
an earlier exporter has a different index digest, start a fresh suite.

After a single restart, keep both logs. To check all 18 trials, pass the
original journal and log alongside the new log. For example, after
resuming a prefetch run from `prefetch.jsonl` into `continued.json`:

```bash
python -B -m tools.profiling.compare_load_hif8 continued.json \
    --prior-journal prefetch.jsonl --prior-log prefetch.log \
    --prefetch-log continued.log --lazy-record cold.json
```

Use `--audit-log continued.log` instead of the last line to verify the
conversion summaries. The tool checks the original records, file identities,
restart boundary and both sets of timings. One unfinished attempt at the
next scheduled launch can remain at the end of the first log. Its time is
excluded. Report the restart and any change in storage load when comparing
the two suites.

To test host prefetch, repeat the entire cold suite with a new output
name. Capture the log for verification. The two background threads read
16 MiB blocks for all three modes. The time spent prefetching overlaps
loading and must not be added to the synchronized load duration.

```bash
python -B -m tools.profiling.bench_load_hif8 "$MODEL" prefetched.json \
    --cold-scratch "$SCRATCH" --prefetch > prefetched.log 2>&1
python -B -m tools.profiling.compare_load_hif8 prefetched.json \
    --prefetch-log prefetched.log
```

For a resumed run, concatenate the complete `START` through `TRIAL`
sections for successful launches in the original schedule order.
The verifier checks the thread and block settings, progress counts,
completion and the correspondence between the log and recorded trials.

To compare the two policies, run both full suites on the same host,
device and filesystem with identical software and checkpoints. Pass
`--lazy-record cold.json` to the prefetch comparison command above.
The tool checks checkpoint hashes, card number, process IDs, page
counts, outputs and the prefetch log. Verify host and filesystem
placement separately. The result includes per-mode ranges and median
changes, plus six estimates that each omit one complete round. Only
the full six-round medians determine the 20% verdict for each policy.
Changes between runs can also reflect competing disk or CPU activity.

To cross-check the actual conversions, save the complete benchmark log
including process IDs. Run `python -B -m tools.profiling.compare_load_hif8 cold.json --audit-log cold.log`
on a single full suite. For a prefetched suite use its own JSON and log
with the same option. This also checks background reads. Each online
child must emit one matching load summary. Fused expert pairs count as
one module and two weight tensors. Reported tensor bytes include HiF8
codes, FP32 scales and BF16 offsets. The device allocation also includes
unconverted layers and other buffers. Keep these figures separate.

On network storage the check covers the Linux client file-page cache.
Server caches, read-ahead and competing I/O can affect the result.
Report cold and warm medians separately, with the backing storage and
the six paired differences. Comparing disk and memory-file trials
also changes the storage medium.

### Compare adjacent cold loads with and without host prefetch

Use one private copy of each checkpoint for an entire single-card run.
Capture both output streams and keep the record and log together.
For Qwen3-8B omit `--moe`.

```bash
python -B -u -m tools.profiling.bench_load_hif8 "$MODEL" paired.json \
    --moe --cold-scratch "$SCRATCH" --paired-io >paired.log 2>&1
python -B -m tools.profiling.compare_load_hif8 paired.json --paired-log paired.log
```

This runs 36 fresh processes. Each of the six orders of BF16, online
HiF8 and offline HiF8 has two adjacent launches per mode. Each launch
evicts its own weight files. Each mode runs first with prefetch in
three rounds and first with lazy loading in three rounds, balanced
across positions. The comparison checks the process intervals,
checkpoint identities, per-launch prefetch events, conversion summaries
and token IDs. It reports the online loading increment over BF16 within
each policy and the change from lazy to prefetch within each pair.

Use a fresh output name for every paired run. The paired schedule
requires one uninterrupted set of private files and cannot resume from
a single-policy journal. Page residency covers the client only.
Shared storage load and server-side caching can change between launches.

### Measure Qwen HiF8 HTTP startup and the first streamed token

Use the same single-device setup and writable scratch directory as the
cold-file test. Leave `VLLM_ENABLE_V1_MULTIPROCESSING` unset for the
API server. Install the matching vLLM and Ascend plugin, and run from
the vllm-ascend root with that directory on `PYTHONPATH`. The test uses
the V2 runner, a private Unix socket per launch and no public TCP port.
It creates temporary copies of the original and reference weights.
Use a new output name each time.

```bash
unset VLLM_ENABLE_V1_MULTIPROCESSING
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -B -m tools.profiling.bench_service_hif8 "$MODEL" http.json --scratch "$SCRATCH"
python -B -m tools.profiling.compare_service_hif8 http.json
```

Use Qwen3-8B by default. For Qwen3.5-35B-A3B language-only tests add
`--moe` to the benchmark command. Use `--smoke` with a separate output
to check one online launch. The comparison requires all 36 launches.
It checks the six mode permutations for each file-cache condition,
the first successful health check, the model listing, an eight-token
streamed completion, and a decode graph replay during that request.
Cold and warm refer to weight pages only. The test leaves the host's
compiler cache intact.

Only the synchronized weight-load interval is subject to the 20%
criterion. API readiness starts immediately before launching the server.
First-token time from launch includes the model listing. Request TTFT
starts immediately before sending the completion. The worker's reported
compile time can overlap profiling. Capture is part of worker warmup,
so the report also gives warmup time excluding capture.

Version 2 records also split the wait before `load_model` into engine
process creation, time to the worker constructor, worker construction,
the gap before device setup, `init_device` and the gap before loading.
The worker maps its Linux process start tick from `/proc/self/stat` to
the monotonic timer using `CLOCK_BOOTTIME`. The first boundary has
one clock tick of granularity. The API process can run concurrently
with the engine. These intervals measure elapsed wall time.
The comparison still reads earlier records with aggregate timing only.

### Compare streamed HiF8 throughput on Qwen3.5-35B-A3B

Use a local BF16 checkpoint on Linux with one idle A5 visible. Run
from the repository root with the same V2 runner and spawn settings
as the HTTP startup test. The benchmark holds sealed, anonymous
copies of the source and the independent offline export. It checks for
three times the source size plus 128 GiB of available host memory.
The exporter also needs more than 5 GiB free in `/dev/shm`.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=1
python -B -m tools.profiling.bench_stream_hif8 "$MODEL" stream.json
python -B -m tools.profiling.compare_stream_hif8 stream.json > stream-comparison.json
```

Use a new output name. Each private Unix socket serves one model.
The launch order is online, offline, offline, online, then BF16.
Each process warms up all four cases, then repeats the matrix three
times with identical seeded input IDs across processes. All clients
send the next request when a slot opens. Each request uses a fresh
connection and streams a fixed number of output tokens.

| Case | Input tokens | Output tokens | Clients | Requests per window |
| --- | ---: | ---: | ---: | ---: |
| Low concurrency | 128 | 64 | 1 | 12 |
| High concurrency | 128 | 64 | 32 | 192 |
| Long input | 2,048 | 64 | 8 | 48 |
| Long output | 128 | 512 | 8 | 16 |

Throughput counts output tokens over the whole client window, including
prefill and the final responses. Compare the six matched online/offline
ratios for each case. Also inspect the two launch orders, the range of
offline throughput and the latency percentiles before setting a threshold.
The BF16 process contributes only three windows per case. The worker
records the first decode graph replay and the captured sizes. Output
digests check exact token agreement on synthetic prompts. Use a separate
task dataset to measure model quality.

If the spread of the offline measurements approaches the target
tolerance, repeat the full five-launch suite with a new output path.
Supply both JSON files in chronological order to combine all pairs.
Run the suites on the same host and card without rebooting. The
comparison checks monotonic timestamps and checkpoint hashes.

```bash
python -B -m tools.profiling.compare_stream_hif8 stream.json repeat.json > combined.json
```

### Profile Qwen3.5 HiF8 prefill and graph decode

Use the original Qwen3.5-35B-A3B BF16 directory for all three runs.
The offline run exports its own HiF8 checkpoint in host memory.
Reserve one idle A5, at least 128 GiB of available host RAM and 6 GiB
of free space for temporary traces. Use the same physical card each
time. Run from the repository root with the NPU profiler installed.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=1
export OMP_NUM_THREADS=4 HCCL_OP_EXPANSION_MODE=AIV
model=/mnt/share/weight/Qwen3.5-35B-A3B
for mode in online bf16 offline; do
    python -B -m tools.profiling.profile_qwen35_hif8 "$model" "$mode" \
        --mode "$mode" --scratch /dev/shm || exit 1
done
python -B -m tools.profiling.compare_profile_hif8 \
    --online online --bf16 bf16 --offline offline --output kernels.json
```

Use fresh output paths. Each process warms up twice per batch shape,
times five generations of 33 tokens with tracing off, then traces a
separate generation of nine tokens. Input shapes are 1, 8 and 32
requests of 128 tokens and two requests of 2,048 tokens. Each batch
fits in one prefill step. Engine prefill time starts at scheduling.
Decode time per token averages the 32 intervals after the first token.
The summary uses the median across requests, then across batches.

The CPU comparison checks checkpoint identity, output digests, replay
counts and ordered operator signatures. It measures work from the
first RMS normalization through the last residual normalization on
one stream. It reports gaps between kernels separately. Manual
profiler stop can produce a schedule warning. Discard incomplete
traces. The checks require nine sampling boundaries and eight graph
replays with stable signatures. Use the HTTP benchmark above for
serving performance. Host dispatch and tracing can change the gaps.

#### Test split HiF8 expert scales on an isolated worker

The default GMM multiplies each expert weight scale by the activation
scale before calling the kernel. The trial keeps the weight scales and
passes a contiguous vector of activation scales via `per_token_scale`.
The trial worker replaces only the 40 expert methods of its own model.
It cannot enable the experiment on an existing server.

Use the same single-card environment and BF16 model as above. Run the
following commands sequentially in fresh output paths.

```bash
for run in first second; do
    python -B -m tools.profiling.bench_hif8_gmm_scales "$model" "$run.json" || exit 1
done
for variant in base split; do
    python -B -m tools.profiling.profile_qwen35_hif8 "$model" "$variant" \
        --mode online --scratch /dev/shm --gmm-trial "$variant" || exit 1
done
python -B -m tools.profiling.compare_hif8_gmm_scales base split \
    first.json second.json --output gmm-comparison.json
```

The isolated test uses both projections of layers 0, 13, 26 and 39.
It changes activations and expert assignments on graph replay, checks
live rows against eager execution and compares eight rows per layer
and input with a CPU FP32 product of decoded quantized operands.
Timing includes scale preparation. A positive `saved_us` means the
split path was faster. Inspect both launch orders.

The full model test compares outputs for 48 short questions and 12
open prompts in addition to the fixed batches. Check token differences
even when short answers match. The two scale evaluation orders can
round differently. Use a separate model quality evaluation before
changing serving behavior.

#### Investigate the first changed tokens and GPQA choices

Run the two GMM trials above first. Retain their `answers.json` files
under `base/` and `split/`. Use a private working directory and an
authorized local GPQA Diamond JSONL matching the digest in
`eval_qwen35_hif8.py`. The evaluator checks the dataset and tokenized
prompt digests. It does not download benchmark data.

```bash
umask 077
for variant in base split offline bf16; do
    python -B -m tools.profiling.eval_hif8_gmm_logits \
        "$model" "$data" base/answers.json split/answers.json "$variant" \
        "$variant-private.json" --scratch /dev/shm || exit 1
done
python -B -m tools.profiling.compare_hif8_gmm_logits \
    base-private.json split-private.json offline-private.json bf16-private.json \
    --model "$model" --anchors . --output aggregate.json
```

Each launch repeats the original prompts and scores the two competing
tokens again after submitting the shared prefix as a single prefill.
The latter changes both batch composition and execution phase.
The comparison checks the scheduled steps of the open prompts
separately from earlier short answers. Check whether other requests
in the same batch already diverged at each decision.

The GPQA comparison scores four candidate tokens with raw logits,
one prompt per request. It reports top ties and counts transitions
in both directions. The first maximum in A to D order wins a tie.
The shared-credit score instead divides a point among tied leaders.
A matching total alone cannot establish the same predictions.
Keep the four private results local. Only aggregate GPQA statistics
and digests are included in the comparison output, along with the
generation probes and their input metadata.

### Convert Qwen3.5 block FP8 directly to HiF8

The same recipe works with the BF16 Qwen3.5-35B-A3B source. This example
selects the language model only. Leave the checkpoint quantization metadata
in place so the loader can associate each FP8 projection with its original scale.

```python
from vllm import LLM, SamplingParams

hif8 = {"weight": "hif8_per_channel_static", "activation": "hif8_per_tensor_dynamic"}
llm = LLM(
    model="/models/Qwen3.5-35B-A3B-FP8",
    language_model_only=True,
    dtype="bfloat16",
    quantization_config={"linear": hif8, "moe": hif8, "ignore": ["visual.*"]},
    load_format="ascend_online",
    max_model_len=1024,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]},
)
print(llm.generate("What is 6 times 7?", SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text)
```

HiF8 dynamic activations share a scale across a tensor. Changing the other
requests in a batch can change the result. The V2 decode graph path falls
back to eager execution if replay would add padding. Include common decode
batch sizes in the capture list. For example, a batch of three misses
`[1, 2, 4]`. Compare outputs under the same schedule and check actual replay
counts before attributing a throughput difference to the conversion.

### Select a four-card HiF8 recipe on A5

Both examples below use TP4, expert parallelism and eager execution.
Choose four idle devices in ascending order, set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` and run from the vllm-ascend repository
root with the matching vLLM build. Supply the local model directory.
Each command uses a fresh output file.

**GLM-5.3-Flash-BF16.** Use the ordered loader with the HiF8 pair for
`linear` and `moe`. Exclude `*.self_attn.*`, `visual.*` and `*.visual.*`.
The text path selects 90 MLP and shared-expert projections plus 42 routed
expert groups. The checkpoint still needs the full index, including the
vision and MTP entries. The example validates text generation only.

```bash
export HCCL_OP_EXPANSION_MODE=AIV
python -m tools.profiling.verify_glm5_online /models/GLM-5.3-Flash-BF16 glm.json --controls
python -m tools.profiling.audit_hif8_tp4 glm glm.json
```

**DeepSeek-V4-Flash-0731.** Keep the model's original FP8 metadata and the
default checkpoint loader. Select only the shared projections with
`quantization_config={"targets": {"*.shared_experts.*": hif8}}`, where
`hif8` is the explicit pair above. The 86 projections use their original
block FP8 weights and scales to produce HiF8 directly. The 43 routed expert
groups retain the packed FP4 path. Selecting all experts for HiF8 fails
because the routed source has a different format.

```bash
python -m tools.profiling.verify_deepseek_v4_online /models/DeepSeek-V4-Flash-0731 ds.json
python -m tools.profiling.verify_deepseek_v4_online /models/DeepSeek-V4-Flash-0731 ref.json --reference
python -m tools.profiling.audit_hif8_tp4 deepseek ds.json --reference ref.json
```

The reference uses the default MXFP8 shared projections on the same cards.
The audit checks projection coverage, shapes and short continuations.
It reports differences on the common token prefix. Evaluate task quality
on the intended dataset before rollout.

### Check conversion coverage on each worker

At INFO level, look for `OQ_SUMMARY` followed by one JSON object per rank.
Each worker reports its cold load and each guarded online weight update.
Use the rank and phase to separate the workers in a combined log.
The device number is local to the worker. The version fields identify the
installed distributions. Record the Git revisions separately for local builds.

1. Check `status` and `error_type` on every rank before serving. A missing
   output head can abort the whole update after all selected projections
   have converted. Recover with a complete update of a known good version.
2. Compare `targets` with `converted` and `existing_repack`. The last field
   counts selections delegated to the checkpoint path. Verify those layers
   with the checkpoint loader. A fused expert group counts once even when
   it owns two projections. `ignored` counts distinct prefixes matched by
   explicit ignore rules. `failed` counts conversion callbacks that raised.
3. Check `stats_errors` before using the measurements. A nonzero value
   indicates missing telemetry. `source_bytes` and `target_bytes` sum the
   local storage of completed conversions, counting aliases once within
   each module. They exclude unrelated parameters, the KV cache and
   workspace. For the device allocation sampled at conversion and operation
   boundaries, use `sampled_peak_allocated_bytes`. Short-lived peaks between
   samples require separate memory profiling.
4. `elapsed_ms` covers the worker call or the span from starting an update
   through completion or failure, including time between chunks. For
   per-layer details, enable DEBUG logging and filter for `OQ_LAYER`.
   These entries give source and target dtypes, group size when available,
   scale shapes and the selected scheme. Use a device trace to confirm
   which kernels ran.

### Diagnose configuration errors

| Symptom | Action |
| --- | --- |
| `OQ_CAPABILITY` with a HiF8 recipe | Set both explicit keys as shown. Check device support and the installed vLLM and torch-npu versions. |
| Block FP8 rejects an INT8 target | Use a floating-point source for INT8. For block FP8, select MXFP8 repacking or direct HiF8 conversion. |
| `ascend_online requires a local indexed safetensors checkpoint` | Point the model path to a supported local directory containing `model.safetensors.index.json` and its shards. |
| `requires untied embeddings` | Remove the output-head recipe on models that share embedding and output weights. |

Check the quantized layer summary at startup. To disable online quantization,
remove the online recipe and restore the default loader. A checkpoint with its
own quantization metadata then follows the existing checkpoint backend.

## Running Quantized Models

Once you have a quantized model which is generated by **ModelSlim**, you can use vLLM Ascend for inference by specifying the `--quantization ascend` parameter to enable quantization features, while for models quantized by **LLM-Compressor**, it is not necessary to add this parameter.

On Atlas 300I Duo, the ModelSlim backend does not support W4A4 or W4A8.
For Qwen3-14B, see the [W8A8SC-310 example](../../tutorials/models/Qwen3-Dense.md#51-single-node-online-deployment).

### Offline Inference

```python
import torch

from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The future of AI is",
]
# Set sampling parameters
sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=40)

llm = LLM(model="/path/to/your/quantized_model",
          max_model_len=4096,
          trust_remote_code=True,
          # Set appropriate TP and DP values
          tensor_parallel_size=2,
          data_parallel_size=1,
          # Specify `quantization="ascend"` to enable quantization for models quantized by ModelSlim
          quantization="ascend")

outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

### Online Inference

```bash
# Corresponding to offline inference
python -m vllm.entrypoints.api_server \
    --model /path/to/your/quantized_model \
    --max-model-len 4096 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --data-parallel-size 1 \
    --served-model-name quantized_model \
    --quantization ascend \
    --trust-remote-code
```

## References

- [ModelSlim GitCode](https://gitcode.com/Ascend/msmodelslim)
- [LLM-Compressor GitHub](https://github.com/vllm-project/llm-compressor)
- [vLLM Quantization Guide](https://docs.vllm.ai/en/latest/features/quantization/)
