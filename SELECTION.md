# SELECTION

**SLUG: `flora`**

- Paper: Hao, Cao, Mou. *Flora: Low-Rank Adapters Are Secretly Gradient Compressors*. ICML 2024, [arXiv 2402.03293](https://arxiv.org/abs/2402.03293)
- Code: https://github.com/BorealisAI/flora-opt @ `f329bbc1b6dd08f0d677d369f77ef8cfcae4fcef` (commit 1 of this repository)

## What the repository contains

All experiments in the paper's tables were run with **JAX/Flax**: `replicate.sh`, `examples/flax/*.py` and `flora_opt/optimizers/optax`. The repository has only one **PyTorch** path:

- `flora_opt/optimizers/torch/flora.py`: the `Flora` optimizer, which compresses momentum with random projections, and `FloraAccelerator`, which compresses gradient accumulation (the paper's Algorithm 1) through post-accumulate-grad hooks;
- `examples/torch/causal_language_modeling.py`: a Hugging Face causal-LM fine-tuning script that uses them.

TorchTPU runs PyTorch only, and this task forbids changing the framework ("Keep PyTorch; change only the hardware and its backend"). Running any JAX experiment with TorchTPU would mean rewriting it in PyTorch. That rewrite would be a re-implementation, not a migration, and the GPU reference would then run different code. So **only the PyTorch path can be migrated**.

## Candidates

| # | Paper result | Model / dataset | Framework in repo | Script / command in repo | Estimated run time (one GPU/TPU chip) | Fits on v5e-1 (16 GB) | Data available |
|---|---|---|---|---|---|---|---|
| 1 | Table 1(a), Flora(256): 44.3/20.7/36.2 ROUGE | T5-3B, XSum, accumulation 16 | JAX | yes (`replicate.sh`) | days (1 epoch = 204k micro-batches of a 3B model) | no (19.5 GiB reported) | yes |
| 2 | Table 1(a), Flora(256): 33.6/11.3/26.5 | T5-small, XSum, accumulation 16 | JAX | partly (T5-3B command, change model) | ~5-10 h (204k micro-batches + generation) | yes | yes |
| 3 | Table 1(b), Flora(256): 25.4 BLEU | GPT-2 110M, IWSLT17 de-en, accumulation 16 | JAX | partly (`decoder_seq2seq.py`, no command) | ~6-10 h (206k micro-batches + generation) | yes | the IWSLT2017 loading script is not supported by recent `datasets` |
| 4 | Table 2, Flora(256): 30.2/9.51/24.0 | T5-small from scratch, XSum, momentum, 10 epochs | JAX | yes (`replicate.sh`) | > 1 day (10 epochs, batch 4) | yes | yes |
| 5 | Table 6: C4 PPL, Flora vs GaLore | LLaMA-style 60M/350M on C4 | not in this repo (GaLore code) | no | many hours | yes | C4 (very large) |
| 6 | Table 5: CIFAR-100 ViT | ViT-B/L | not in this repo | no | - | - | yes |
| **7** | mechanism of Table 1(b), Flora(256) | **GPT-2 base (124M), WikiText-2, accumulation 16, Flora rank 256** | **PyTorch** | **yes** (`examples/torch/causal_language_modeling.py`, no ready-made command) | ~10 min on L4 | yes (< 3 GB) | yes (public, no gating) |

## Chosen: candidate 7, PyTorch Flora gradient-accumulation compression for GPT-2 on WikiText-2

**Rationale.** None of candidates 1 to 6 can run with TorchTPU without a framework rewrite, which this task does not allow. Candidate 7 is the only PyTorch code in the repository. It exercises the paper's main mechanism: `FloraAccelerator` compresses accumulated gradients with seeded random projections of rank r (Algorithm 1, Table 1), and the `Flora` optimizer applies Adafactor updates with 8-bit (bitsandbytes) states. I mirror the settings of the paper's own row for this model size, Table 1(b) GPT-2 110M Flora(256):

- pre-trained GPT-2 base;
- physical batch 1 with 16 accumulation steps (Sec. 3.2, `replicate.sh`);
- projection rank 256;
- one epoch;
- no momentum;
- no learning-rate schedule ("We do not apply learning rate schedules ... or weight decay ... in any experiments", Sec. 3.2);
- learning rate 4e-4, which `replicate.sh` uses for Flora's gradient-accumulation runs ("reusing the learning rate from the baseline").

The script is a causal-LM script, so the dataset is WikiText-2 (`wikitext-2-raw-v1`), the standard dataset of the Hugging Face example the script is based on. The metric is validation perplexity, the paper's metric for language modelling (Table 6). **Caveat:** the paper reports no number for this exact configuration, so criterion B.1 is met only by its mechanism. A full run fits easily on one v5e chip: GPT-2 base in bfloat16 with compressed accumulation buffers needs a few GB.

**Command** (identical on GPU and TPU; working directory: the repository root):

```bash
python examples/torch/causal_language_modeling.py \
  --dataset_name wikitext --dataset_config_name wikitext-2-raw-v1 \
  --model_name_or_path gpt2 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --optimizer flora --accumulation-rank 256 \
  --learning_rate 4e-4 --lr_scheduler_type constant \
  --num_train_epochs 1 --max_train_steps 144 --eval_steps 48 \
  --seed 42 --with_tracking --report_to tensorboard --output_dir <run dir>/output
```

| Hyperparameter | Value | Source |
|---|---|---|
| model | `gpt2` (124M), loaded in **bfloat16** by the script (`torch_dtype=torch.bfloat16`) | Table 1(b) GPT-2 110M; dtype from the script |
| sequence length | 1024 (script default: the tokenizer maximum) | script |
| physical batch / accumulation / global batch | 1 / 16 / 16 sequences | Sec. 3.2, `replicate.sh` |
| optimizer | `Flora` (Adafactor, factored second moment, `beta1=None`, `quantization=True`, `scale_parameter=True`, clip 1.0, decay -0.8) | script and `Flora` defaults |
| accumulation compression rank | 256 (`FloraAccelerator(accumulation_compression_rank=256)`) | Table 1(b) Flora(256), `replicate.sh` `grad_acc.tau=256` |
| learning rate / schedule / weight decay | 4e-4 / constant / 0 | `replicate.sh`; Sec. 3.2 |
| steps | 144 optimizer steps = 2304 sequences, just under one epoch (about 2316 blocks of 1024 tokens; one epoch would end on a partial step) | Sec. 3.2, "1 epoch" |
| evaluation | full WikiText-2 validation split (about 241 blocks of 1024 tokens), perplexity at steps 48, 96 and 144 | script |
| seed | 42 (`accelerate.utils.set_seed`) | `examples/flax/configs/*.yaml` |
| final output | eval perplexity and eval loss at step 144 (the script saves no checkpoint) | script |

**Smoke caps** (same on GPU and TPU): `--max_train_steps 50 --eval_steps 50`, which gives 50 optimizer steps (800 micro-batches) and one full evaluation. The script has no checkpoint saving, so a smoke run covers every code path of the full run.

## Consistency criteria (Part A.3), fixed before the first TPU run

**What the paper tells us about tolerances.** The paper reports one run per setting, with no seeds, variances or error bars. It calls Flora "on par" with naive accumulation when the two differ by up to about 2% relative:

- Table 1(b) GPT-2 110M: Flora(256) 25.4 BLEU vs Naive 24.9, +2.0%;
- Table 1(a) T5-small: R1 33.6 vs 34.0, -1.2%;
- Table 1(a) T5-3B: 44.3 vs 44.4.

It presents differences of about 5% or more as real effects:

- Flora(128) 24.0 vs Flora(256) 25.4 BLEU in Table 1(b), 5.5%;
- Flora vs GaLore perplexity in Table 6, 32.52 vs 34.64, 6.1%.

A hardware change must therefore move the result by less than the paper's "on par" band. Otherwise the TPU result could change the paper's comparison.

There are two legitimate sources of GPU/TPU difference:

- bfloat16 arithmetic, with different kernels and reduction orders;
- random projections drawn from the device's random number generator, if they are drawn on the device (CUDA's Philox vs the TPU's). Then the two runs use different projection matrices, like different Flora seeds.

This is why the criteria are statistical, not bitwise. The reference is one GPU full run of the original code with seed 42.

**Full run (all must pass):**

| ID | Metric | Threshold | Justification |
|---|---|---|---|
| F1 | eval perplexity at the final step (144) | relative difference \|PPL_tpu - PPL_gpu\| / PPL_gpu <= **2%** | the paper's "on par" band (Table 1: +2.0%, -1.2%); well below the 5.5-6.1% it reports as real effects (Table 1(b), Table 6) |
| F2 | eval perplexity at each evaluation (steps 48, 96, 144) | max relative difference <= **3%** | earlier evaluations have had fewer steps to average out noise; still half the paper's smallest real effect |
| F3 | mean training loss over the 144 steps | \|difference\| <= **0.02 nats** (about 2% in perplexity) | same 2% band as F1, applied to the training objective |
| F4 | training loss at every step and eval loss are finite | no NaN or Inf | a diverging run cannot be consistent |

**Smoke run, looser** (50 steps, one evaluation at step 50; all must pass):

| ID | Metric | Threshold |
|---|---|---|
| S1 | all training losses and the eval loss are finite | no NaN or Inf |
| S2 | training loss at step 1 (same pre-trained weights, same data) | \|difference\| <= 0.05 nats |
| S3 | mean training loss over steps 1-50 | \|difference\| <= 0.05 nats |
| S4 | eval perplexity at step 50 | relative difference <= 5% |
