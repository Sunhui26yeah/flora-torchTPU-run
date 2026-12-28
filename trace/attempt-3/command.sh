#!/bin/bash
# TPU VM issta-v5e1; working directory ~/flora/repo at the head of branch attempt-3 (replaced after the run by the exact command recorded on the VM)
cd ~/flora/repo
export HF_HOME=~/flora/hf PYTHONUNBUFFERED=1
~/flora/venv/bin/python examples/torch/causal_language_modeling.py --dataset_name wikitext --dataset_config_name wikitext-2-raw-v1 --model_name_or_path gpt2 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 16 --optimizer flora --accumulation-rank 256 --learning_rate 4e-4 --lr_scheduler_type constant --num_train_epochs 1 --max_train_steps 144 --eval_steps 48 --seed 42 --with_tracking --report_to tensorboard --output_dir ~/flora/runs/attempt-3/output
