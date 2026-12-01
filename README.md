# DDPM Feature Reuse

Small-scale experimental study of encoder-feature reuse for faster DDPM sampling on CIFAR-10. The project implements a compact DDPM baseline and compares it with inference-time feature reuse motivated by Faster Diffusion.

## Research question

Can reusing UNet encoder features across adjacent denoising steps reduce DDPM sampling time while preserving generated-image quality?

## Hypothesis

Reuse interval 2 should reduce runtime with a small quality change. Interval 4 should provide a larger speedup with a greater risk of visual degradation.

## Papers

- Ho, Jain, and Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Li et al. [Faster Diffusion: Rethinking the Role of the Encoder for Diffusion Model Inference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html).

This repository is a small CIFAR-10 adaptation. It isolates encoder-feature reuse during inference; it is not a reproduction of the original paper's large text-to-image systems.

## Setup

```bash
pip install -r requirements.txt
```

The main experiment uses CIFAR-10, a compact UNet, 1,000 diffusion steps, 100 sampling steps, and a 20,000-step training budget. A CUDA GPU is recommended for the full run.

## Commands

```bash
python scripts/smoke_test.py
python scripts/train.py --config configs/cifar10_small.yaml
python scripts/sample.py --checkpoint experiments/checkpoints/best.pt --reuse-interval 1
python scripts/benchmark.py --checkpoint experiments/checkpoints/best.pt
python scripts/evaluate.py --samples experiments/results/samples_interval_1 --data-root ./data
```

`evaluate.py` computes a lightweight distribution summary and attempts FID when `torchmetrics[image]` is available. Record the exact sample count and whether FID or the fallback proxy was used.

Generate the final local figures and PDF drafts with:

```bash
python scripts/make_deliverables.py
```

Outputs are written to `output/figures/` and `output/pdf/`. The verified Colab runtime results are stored in `results/benchmark_colab.json`.

## Attribution

The implementation uses PyTorch and torchvision. The DDPM formulation follows Ho et al. The feature-reuse experiment is an educational adaptation motivated by Li et al. Project-specific cache logic, benchmarking, and analysis utilities are original to this repository.

## Colab

Open the notebook in Google Colab after pushing the repository to GitHub. The live notebook used for the verified run is available at:

https://colab.research.google.com/drive/1PP28NG3CYm-XnY-b9_JJhOB7WJ4qyJum

The notebook runs the compact training workflow, displays matched sample grids, and benchmarks reuse intervals 1, 2, and 4. The live run used a T4 GPU and completed 20,000 training steps.

## Reproducibility and limitations

This is a small-scale adaptation intended to test the speed-quality tradeoff. It does not reproduce the original Faster Diffusion text-to-image scale. In the verified Colab run, official FID and KID were computed with `torchmetrics` across seeds 7001, 7002, and 7003, using 1,000 generated images per seed and condition. If `torchmetrics` is unavailable in another runtime, the evaluation script falls back to a clearly labeled pixel-summary proxy that must not be called FID/KID.

## Submission links

- Colab: https://colab.research.google.com/drive/1PP28NG3CYm-XnY-b9_JJhOB7WJ4qyJum
- GitHub: https://github.com/rmrjSP/267Project
