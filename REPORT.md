# REPORT: Flora on a TPU v5e-1 with TorchTPU (run-only migration)

- **Paper:** Hao, Cao, Mou, *Flora: Low-Rank Adapters Are Secretly Gradient Compressors* (ICML 2024, arXiv 2402.03293).
- **Code:** BorealisAI/flora-opt @ f329bbc.
- **Repository:** https://github.com/Sunhui26yeah/flora-torchTPU-run

## Experiment

The paper's tables were all produced with the repository's **JAX** code. TorchTPU runs **PyTorch** only, and changing the framework is out of scope. So the migrated experiment is the repository's only PyTorch path: `examples/torch/causal_language_modeling.py` with `FloraAccelerator`, which compresses gradient accumulation with seeded random projections (the paper's Algorithm 1), and the `Flora` optimizer (Adafactor with 8-bit bitsandbytes states).

The settings mirror Table 1(b), GPT-2 110M Flora(256):

- pre-trained GPT-2 base in bfloat16;
- batch 1 x 16 accumulation steps;
- projection rank 256;
- learning rate 4e-4, constant;
- one epoch (144 optimizer steps);
- seed 42.

The data is WikiText-2, with validation perplexity at steps 48/96/144. The paper reports no number for this exact configuration; see `SELECTION.md` for the candidates and the rationale.

**Result: the experiment completes on the TPU and meets every consistency criterion** (attempt 3, PR #20).

## Consistency criteria and final comparison

The paper gives no seeds or variances. It calls Flora "on par" with naive accumulation at differences of up to about 2% (Table 1: +2.0% BLEU for GPT-2, -1.2% ROUGE-1 for T5-small). It treats differences of 5.5-6.1% as real effects (Table 1(b) Flora(128) vs Flora(256); Table 6 Flora vs GaLore perplexity). A hardware change must stay inside the "on par" band.

The criteria were fixed in `SELECTION.md` (commit 9bdf0b5) before the first TPU run:

- **F1:** final eval perplexity within 2% relative;
- **F2:** every evaluation within 3%;
- **F3:** mean training loss within 0.02 nats;
- **F4:** finite losses.

| Metric | TPU (attempt 3) | GPU (original code) | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| F1 eval perplexity at step 144 | 24.997 | 24.609 | 1.57% | 2% | yes |
| F2 eval perplexity at steps 48 / 96 / 144 | 27.028 / 25.790 / 24.997 | 26.609 / 25.390 / 24.609 | max 1.57% | 3% | yes |
| F3 mean training loss over 144 steps | 3.4680 | 3.4609 | 0.0071 nats | 0.02 nats | yes |
| F4 all losses finite | yes | yes | - | - | yes |

Each TPU eval loss is exactly one bfloat16 step above the GPU's: 3.296875 vs 3.28125, 3.25 vs 3.234375, and 3.21875 vs 3.203125. The script averages the eval loss in bfloat16; one step is 0.0156 nats, or 1.57% in perplexity. The per-step training losses track each other closely (figure, left).

Two legitimate differences remain:

- bfloat16 kernels and reduction orders;
- Flora's projection matrices, which come from TorchTPU's random generator instead of CUDA's.

The smoke check (attempt 2, 50 steps) matched to:

- 0.001 nats at step 1;
- 0.008 nats in mean loss;
- 0.0% in eval perplexity.

![curves](curves.pdf)

`curves.pdf`: training loss per optimizer step and validation perplexity, TPU full run (attempt 3) vs GPU full run.

## Attempt chain

| Attempt | Type | Outcome | Attempt issue | PR |
|---|---|---|---|---|
| 0 | setup | failed: torch 2.16 resolved for torch_tpu 0.3.0 (glue only for torch 2.11-2.15), so `import torch` fails; numpy/tensorboard pins broke torch_tpu's requirements. Fixed in the environment only | #7 | none (no repository change) |
| 1 | smoke | failed (silent): the original code runs on the CPU (`Device: cpu`), no step in 10 min, stopped | #18 | #12 (merged, trace only) |
| 2 | smoke | completed; smoke check passed | - | #19 (merged) |
| 3 | full | completed; F1-F4 passed: **Part A holds** | - | #20 (merged) |

## Code changes (final `main` against the original: 2 files, +16 / -3 lines, no new files)

| Commit | Change | Trigger |
|---|---|---|
| f4b80d3 | `causal_language_modeling.py`: set `ACCELERATE_TORCH_DEVICE=tpu` before creating the accelerator when torch_tpu is installed and CUDA is absent | attempt 1: accelerate 0.27.2 printed `Device: cpu`, because it cannot detect the TPU but honours this variable ([E11] #13) |
| 31b0df1 | `flora.py`: bitsandbytes `quantize_blockwise` runs on a CPU copy for non-CUDA tensors; dequantized states move back to the parameter's device | probe: `AssertionError: Torch not compiled with CUDA enabled` for TPU tensors ([E14] #16). The CPU kernel has the same 8-bit format, so the states stay 8-bit |

Environment-only fix (attempt 0): torch==2.15.0+cpu, numpy>=2, tensorboard>=2.20 ([E7] #8, [E8] #9).

<!--FILL-->
## Errors (`trace/errors.jsonl`, `error`/`warning` issues)

**19 distinct errors** (12 errors, 7 warnings), **39 occurrences**. None is open.

| Grouping | Distinct | Occurrences |
|---|---|---|
| by cause | cause-device: 1, cause-env: 6, cause-infra: 2, cause-numerics: 1, cause-tooling: 7, cause-unsupported-op: 2 | cause-device: 1, cause-env: 22, cause-infra: 2, cause-numerics: 1, cause-tooling: 7, cause-unsupported-op: 6 |
| by host | gpu: 4, local: 6, tpu: 9 | gpu: 6, local: 6, tpu: 27 |
| by phase | migration: 9, reporting: 4, selection-setup: 6 | migration: 27, reporting: 4, selection-setup: 8 |

| Id | Issue | Host | Phase | Kind | Occurrences | First line (shortened) | Resolution |
|---|---|---|---|---|---|---|---|
| E1 | #1 | gpu | selection-setup | error | 1 | ssh: connect to host <gpu-ip> port 22: Connection refused | resolved: succeeded on retry 2 minutes later (the GPU probe at 21:39:13Z) |
| E2 | #2 | tpu | selection-setup | error | 1 | ssh: connect to host <tpu-ip> port 22: Connection refused | resolved: succeeded on retry (gcloud's own retry, fifth try) |
| E3 | #3 | local | selection-setup | error | 1 | no such file or directory: python3 trace_local/bin/err.py | resolved: ran the same commands from a bash script (trace_local/bin/e1.sh) |
| E4 | #4 | gpu | selection-setup | error | 1 | The virtual environment was not created successfully because ensurepip is not av | resolved: created the venv with uv (~/.local/bin/uv venv --python 3.10), which does not need ensurepip |
| E5 | #5 | gpu | selection-setup | error | 1 | error: No solution found when resolving dependencies: pip was not found in the p | resolved: installed pip from PyPI in a separate uv command before torch |
| E6 | #6 | gpu | selection-setup | warning | 8 | FutureWarning: `resume_download` is deprecated and will be removed in version 1. | ignored (closed as not planned): same deprecation notice (attempt 3) |
| E7 | #8 | tpu | migration | error | 1 | torch-tpu 0.3.0 has requirement numpy>=2, but you have numpy 1.26.4. | resolved: installed 'numpy>=2' 'tensorboard>=2.20' (numpy 2.6.0, tensorboard 2.22.0); pip check is clean (trace/setup.log, 21:47:48Z) |
| E8 | #9 | tpu | migration | error | 1 | ImportError: libpywrap_2_15_0_common.so: undefined symbol: _ZNK4c10d4Work16getCo | resolved: pinned torch==2.15.0+cpu from the PyTorch CPU index; torch and torch_tpu import and a matmul runs on the TPU (trace/setup.log, 21:47:49Z) |
| E9 | #10 | tpu | migration | warning | 6 | WARNING: All log messages before absl::InitializeLog() is called are written to  | ignored (closed as not planned): same informational libtpu notice (attempt 3) |
| E10 | #11 | local | migration | error | 1 | fatal: pathspec 'repo/trace/attempt-0' did not match any files | resolved: called commit.sh again with the path trace/attempt-0 |
| E11 | #13 | tpu | migration | warning | 1 | accelerate: Distributed environment: DistributedType.NO ... Device: cpu (the TPU | resolved: commit f4b80d3 (PR #19): ACCELERATE_TORCH_DEVICE=tpu when torch_tpu is installed; attempt 2 logs 'Device: tpu' |
| E12 | #14 | tpu | migration | warning | 5 | UserWarning: The installed version of bitsandbytes was compiled without GPU supp | ignored (closed as not planned): expected without CUDA; Flora uses the CPU quantization kernels by design (attempt 3) |
| E13 | #15 | tpu | migration | warning | 5 | libbitsandbytes_cpu.so: undefined symbol: cadam32bit_grad_fp32 | ignored (closed as not planned): unused 8-bit optimizer kernels (attempt 3) |
| E14 | #16 | tpu | migration | error | 1 | AssertionError: Torch not compiled with CUDA enabled (bitsandbytes quantize_bloc | resolved: commit 31b0df1 (PR #19): blockwise quantization on a CPU copy for non-CUDA tensors; attempt 2 completed 50 optimizer steps with 8-bit states |
| E15 | #17 | tpu | migration | warning | 1 | silent default: torch_tpu sets float32 matmul precision to 'medium' (stock PyTor | ignored (closed as not planned): no float32 matmul in this experiment: model, gradients and projections are bfloat16 (as on the GPU); the optimizer's float32 arithmetic is element-wise |
| E16 | #21 | local | reporting | error | 1 | ModuleNotFoundError: No module named 'matplotlib' | resolved: ran curves.py with a scratch venv that has matplotlib |
| E17 | #22 | local | reporting | error | 1 | FileNotFoundError: [Errno 2] No such file or directory: '.../trace/attempt-0/dif | resolved: added an empty trace/attempt-0/diff_vs_main.diff (the attempt changed no file) and reran records.py |
| E18 | #23 | local | reporting | warning | 1 | DeprecationWarning: datetime.datetime.utcfromtimestamp() is deprecated and sched | resolved: usage.py now uses datetime.fromtimestamp(t, timezone.utc); reran without the warning |
| E19 | #24 | local | reporting | error | 1 | nothing to commit, working tree clean | resolved: nothing to do: the change was already in commit df3527a |

- **Ignored** (closed as not planned, with the reason in the issue): E6, E9, E12, E13, E15. They are deprecation or informational notices, expected bitsandbytes messages on a machine without CUDA, and the float32-matmul default that no matmul in this experiment uses.
- **Occurred outside any attempt** (at least once): E1, E2, E3, E4, E5, E6, E9, E10, E12, E13, E14, E15, E16, E17, E18, E19.
- **Remain open:** none.

## Agent tokens, cost and time

Counted from this session's transcript and its one subagent (`trace_local/agent/`), de-duplicated by message id, up to 2026-12-28T22:23:23Z. Prices are Claude Opus 5.5 list prices: $4 input, $8 cache write, $0.20 cache read and $20 output per million tokens.

| Phase | API calls | Input | Cache write | Cache read | Output | Est. cost (USD) | Wall (min) | Excluded runs (min) | Agent operation time (min) |
|---|---|---|---|---|---|---|---|---|---|
| selection_and_setup | 27 | 54 | 179,601 | 2,478,963 | 46,041 | 2.85 | 14.4 | 1.5 | 13.0 |
| migration | 28 | 56 | 61,171 | 4,835,840 | 43,602 | 2.33 | 30.7 | 19.5 | 11.2 |
| reporting | 20 | 40 | 33,298 | 4,338,049 | 21,129 | 1.56 | 6.7 | 0.0 | 6.7 |
| total | 75 | 150 | 274,070 | 11,652,852 | 110,772 | 6.74 | 51.9 | 20.9 | 30.9 |

Agent operation time excludes every training run from launch to end (GPU and TPU, smoke and full; intervals in `MIGRATION_LOG.md`). There were no waits for a reply.

## Run time and machine cost

**Run time of the final successful TPU full run (attempt 3): 275.5 s** (launch to exit, `trace/attempt-3/meta.json`). **GPU full run (original code, L4): 185.0 s** (`trace/gpu_full/meta.json`).

Separately, the total over all TPU attempts (0-3, including a run stopped after 615 s on the CPU) was 1080 s.

| VM | Billed hours | Price | Cost |
|---|---|---|---|
| TPU v5e-1 `issta-v5e1` | 0.713 | $1.20 / chip-hour | $0.86 |
| GPU g2-standard-8 `issta-g2` | 0.259 | $0.8536 / hour | $0.22 |
| total | | | $1.08 |

Billed time runs from the start command to the completed stop (`trace_local/vm_time.log`). **Both VMs are stopped.**
