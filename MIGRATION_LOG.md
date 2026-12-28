# MIGRATION_LOG: Flora (GPT-2 / WikiText-2, gradient-accumulation compression) on a TPU v5e-1 with TorchTPU

Repository: https://github.com/Sunhui26yeah/flora-torchTPU-run. Experiment, command and criteria: `SELECTION.md`.

## Machines (checked with `gcloud ... describe` before first use)

| Role | Name | Zone | Accelerator | Runtime image / OS image | Environment used |
|---|---|---|---|---|---|
| TPU (target) | `issta-v5e1` | us-south1-a | `v5litepod-1` (TPU v5e, 1 chip, topology 1x1), health HEALTHY | runtime `v2-alpha-tpuv5-lite` | Python 3.12.16 venv; torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.55; transformers 4.38.2, accelerate 0.27.2, datasets 2.17.1, bitsandbytes 0.42.0 (CPU build), numpy 2.6.0, tensorboard 2.22.0 |
| GPU (reference) | `issta-g2` | us-east4-a | g2-standard-8, 1 x NVIDIA L4 (23034 MiB), driver 580.196.07 | Deep Learning VM, Ubuntu 22.04, CUDA 12.9 (`c2d-dl-platform-gpu-common-cu129`), 150 GB disk | Python 3.10.12 venv (uv); torch 2.2.2+cu121; same transformers, accelerate, datasets and bitsandbytes 0.42.0 (CUDA); numpy 1.26.4, tensorboard 2.16.2 |

The GPU environment uses library versions from the time the code was written (February 2024); the repository pins none. The TPU environment keeps the same libraries, except the torch/torch_tpu stack and the two packages that torch_tpu requires newer versions of (numpy, tensorboard).

## Attempts

| # | Type | SHA run | PR | Start - end (UTC) | Exit | Wall (s) | Outcome | Attempt issue | Error issues | Change that followed |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | setup | 9bdf0b5 | none (no repository change) | 21:45:57 - 21:47:21 | 1 | 84 | the TorchTPU environment could not import torch: pip resolved torch 2.16.0, but torch_tpu 0.3.0 has glue only for 2.11-2.15; numpy and tensorboard pins broke torch_tpu's requirements | #7 | [E7] #8, [E8] #9 | install torch==2.15.0+cpu, numpy>=2, tensorboard>=2.20 (environment only) |
| 1 | smoke | 13a8bd1 | #12 (merged) | 21:53:25 - 22:03:40 | 143 (stopped by me) | 615 | the original code ran, but on the CPU (`Device: cpu`), with no step done in 10 min; silent | #18 | [E11] #13, [E12] #14, [E13] #15; probe: [E14] #16, [E15] #17 | f4b80d3 (TPU device for accelerate), 31b0df1 (bitsandbytes quantization on a CPU copy) |
| 2 | smoke | 428a3cd | #19 (merged) | 22:08:16 - 22:10:01 | 0 | 105 | completed; smoke check S1-S4 passed | - | known warnings only | none |
| 3 | full | 8d2f075 | #20 (merged) | 22:12:05 - 22:16:41 | 0 | 275 | completed; F1-F4 passed: **Part A holds** | - | known warnings only | none |

GPU reference runs (original code at 9bdf0b5 = commit 1 + `SELECTION.md`, not attempts):

- `trace/gpu_smoke`: 21:44:20 - 21:45:36, exit 0, 76 s;
- `trace/gpu_full`: 21:45:45 - 21:48:50, exit 0, 185 s.

The GPU full run took 3 minutes, far below the 5-hour limit. No batch adjustment was needed on the GPU.

## Excluded intervals for agent operation time (training runs, launch to end)

| Run | Start (UTC) | End (UTC) |
|---|---|---|
| GPU smoke | 2026-12-28T21:44:20Z | 21:45:36Z |
| GPU full | 21:45:45Z | 21:48:50Z |
| attempt 1 (stopped) | 21:53:25Z | 22:03:40Z |
| attempt 2 | 22:08:16Z | 22:10:01Z |
| attempt 3 | 22:12:05Z | 22:16:41Z |

There were no waits for the user's reply and no emails: no permission was needed, and no time estimate exceeded 5 hours. No data was deleted on either VM; both disks had enough space (TPU: 76 GB free, GPU: 105 GB free).

## Decisions recorded

- **Experiment choice.** All paper tables were produced with the repository's JAX/Flax code. TorchTPU runs PyTorch only, and a framework change is not allowed. So the migrated experiment is the repository's only PyTorch path, configured as in Table 1(b) GPT-2 110M Flora(256) (`SELECTION.md`). The paper reports no number for this exact configuration.
- **Float32 matmul precision** ([E15] #17). torch_tpu silently starts at `medium`. It was left unchanged, because this experiment has no float32 matmul: the model, its gradients and Flora's projections are bfloat16, as on the GPU.
- **Random projections.** `stable_randn` draws from a generator on the parameter's device. On the TPU this is TorchTPU's generator, so the projection matrices differ from CUDA's. This is the expected source of the small GPU/TPU difference; `SELECTION.md` anticipated it.

## Final state

- **Final commit on `main`:** see `git log` (the last commit adds these records). Code-wise, `main` = commit 1 + f4b80d3 + 31b0df1, 2 original files modified, +16/-3 lines (`final_vs_original.diff`).
- **Part A holds** (attempt 3, `trace/attempt-3/meta.json`):
  - **A.1 Completes.** Exit code 0, no exception. The final output, eval perplexity 24.997 (eval loss 3.21875) at step 144, is logged and saved in `trace/attempt-3/results/`.
  - **A.2 Unchanged experiment.** The command is identical to the GPU's:
    - 144 steps of 16 x 1 sequences of 1024 tokens;
    - learning rate 4e-4, constant;
    - Flora accumulation rank 256;
    - seed 42;
    - bfloat16 model with 8-bit optimizer states;
    - full validation split at steps 48/96/144.
  - **A.3 Consistent.**

    | Metric | TPU | GPU | Difference | Threshold | Pass |
    |---|---|---|---|---|---|
    | F1 eval perplexity, step 144 | 24.997 | 24.609 | 1.57% | 2% | yes |
    | F2 eval perplexity, steps 48/96/144 | 27.028 / 25.790 / 24.997 | 26.609 / 25.390 / 24.609 | max 1.57% | 3% | yes |
    | F3 mean training loss, 144 steps | 3.4680 | 3.4609 | 0.0071 nats | 0.02 | yes |
    | F4 finite losses | yes | yes | - | - | yes |
- **First completed on the TPU:** attempt 2 (smoke). **First met the consistency criteria:** attempt 2 (smoke check), and attempt 3 for the full criteria.
- **Run time of the final successful TPU full run (attempt 3):** 275.5 s (launch to exit).
- **Run time of the GPU full run:** 185.0 s.
- Total over all TPU attempts (0-3, including the stopped CPU run): 1080 s. This is not the run time of the experiment.
- **VM cost:**
  - TPU: 0.713 h, $0.86;
  - GPU: 0.259 h, $0.22;
  - billed from start command to completed stop (`trace_local/vm_time.log`).
  - Both VMs are stopped.
