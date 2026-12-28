#!/bin/bash
# Attempt 0 (setup) on the TPU VM issta-v5e1, working directory ~/flora. The failed setup step: creating the TorchTPU environment.
python3.12 -m venv ~/flora/venv
~/flora/venv/bin/python -m pip install -U pip uv
~/flora/venv/bin/python -m pip install torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu      # resolved torch 2.16.0+cpu
~/flora/venv/bin/python -m uv pip install --python ~/flora/venv/bin/python transformers==4.38.2 accelerate==0.27.2 datasets==2.17.1 bitsandbytes==0.42.0 tensorboard==2.16.2 'numpy<2' scipy
~/flora/venv/bin/python -m uv pip install --python ~/flora/venv/bin/python --no-deps -e ~/flora/repo
~/flora/venv/bin/python -m pip check                                   # -> torch-tpu requirements numpy>=2, tensorboard>=2.20 broken
~/flora/venv/bin/python -m uv pip install --python ~/flora/venv/bin/python 'numpy>=2' 'tensorboard>=2.20'
HF_HOME=~/flora/hf ~/flora/venv/bin/python -c 'import numpy, transformers, datasets, accelerate; ...'   # -> ImportError, undefined symbol in glue_2_15_0
