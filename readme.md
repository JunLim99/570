# Reproducing and Extending Batch Normalization

This repository contains the code for the ECE570 course project reproducing the
core claims of [Ioffe & Szegedy (2015)](https://arxiv.org/abs/1502.03167) and
extending the study with a learning-rate sweep and activation function ablation.

## Project Structure

```
bn_mnist.py   — main experiment code
requirements.txt    — Python dependencies
README.md           — this file
```

## Dependencies

Python 3.8+ is required. Install dependencies with:

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Code

```bash
python3 bn_mnist.py
```

MNIST will be downloaded automatically to `./data/` on the first run (no manual
setup needed). The script runs two experiments sequentially and saves three
figure files:

| Output file             | Description                                      |
|-------------------------|--------------------------------------------------|
| `figure_lr_sweep.png`   | Final accuracy/loss vs. learning rate (summary)  |
| `figure_lr_curves.png`  | Per-LR training curves across epochs             |
| `figure_activation.png` | Sigmoid vs. ReLU × BN/NoBN comparison at LR=0.5 |

Expected runtime: ~2-3 minutes

## Experiments

**Experiment 1 — Learning Rate Sweep**
Trains BN and NoBN models (Sigmoid activation, depth=6) at learning rates
`[0.01, 0.1, 0.5, 1.0]` to identify the stability limits of each configuration.

**Experiment 2 — Activation Function Ablation**
Trains all four combinations of {BN, NoBN} × {Sigmoid, ReLU} at LR=0.5 to
analyze how activation functions interact with Batch Normalization.

## Code Attribution

* Lines 1–8 (imports and seed): standard PyTorch boilerplate.
* Lines 14–44 (`MLP` class): original implementation. Architecture design
  (linear → BN → activation blocks) is inspired by the model description in
  Ioffe & Szegedy (2015), Section 4.1, but all code is written from scratch.
* Lines 51–71 (`run_epoch`): original implementation of a standard
  train/eval loop using PyTorch primitives.
* Lines 74–88 (`train_model`): original implementation.
* Lines 95–160 (`experiment_lr_sweep`): original implementation. This
  experiment was drafted with Claude (Anthropic) assistance after Checkpoint 2.
  Code structure, formatting, and logic were reviewed, verified for
  correctness, and tested by the author.
* Lines 167–211 (`experiment_activation`): original implementation. This
  experiment was drafted with Claude (Anthropic) assistance after Checkpoint 2.
  Code structure, formatting, and logic were reviewed, verified for
  correctness, and tested by the author.
* Lines 218–243 (`main`): original implementation.

No external code was copied or adapted from other repositories.