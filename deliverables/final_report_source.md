# DDPM Feature Reuse for Faster Sampling

**Author:** Ramraj Panesar  
**Project:** Graduate Deep Learning Project  
**Primary question:** Can reusing UNet encoder features across adjacent denoising steps reduce DDPM sampling time while preserving generated-image quality?

## Abstract

This project studies feature reuse during diffusion-model inference. A compact CIFAR-10 DDPM provides the foundational baseline, while a cached-encoder sampler adapts the feature-reuse idea from Faster Diffusion. In the verified Colab run, reuse interval 2 reduced measured sampling time by 21.8% and interval 4 reduced it by 32.5% relative to the baseline interval 1. The current runtime and visual evidence support an efficiency benefit, but the FID/KID quality run remains pending and the conclusions therefore remain limited to this small-scale adaptation.

## Research question and hypothesis

The research question asks whether adjacent denoising steps contain sufficiently redundant encoder representations to support cheaper sampling. The hypothesis predicts that interval 2 will reduce runtime with a small quality change, while interval 4 will provide a larger speedup with a greater risk of visual degradation.

## Paper synthesis

Ho, Jain, and Abbeel introduced DDPMs as a learned reverse process that removes noise through repeated denoising steps. The repeated neural-network evaluations create an inference bottleneck. Li et al.'s Faster Diffusion identifies temporal redundancy in UNet encoder features and reduces computation by reusing those features across nearby denoising steps. The connection is computational: this project keeps the DDPM objective and compact UNet baseline, then changes only inference-time encoder recomputation.

## Implementation

The implementation trains a compact UNet on CIFAR-10 images resized to 32 by 32 pixels. It uses a linear beta schedule, 1,000 diffusion steps, 100 sampling steps, AdamW optimization, and a 20,000-step training budget. The baseline recomputes the encoder every sampling step. The modification caches the most recent encoder features and reuses them on intermediate steps according to intervals 2 and 4.

The project is a controlled educational adaptation. It does not reproduce the original paper's large text-to-image models, data scale, or compute budget. PyTorch and torchvision provide the tensor, dataset, and model primitives. The diffusion implementation, cache logic, benchmark harness, and analysis are project-specific.

## Experimental setup

The Colab experiment used a T4 GPU. The training data used a controlled 45,000-image training split and 5,000-image validation split from CIFAR-10. The runtime benchmark used a warm-up pass, CUDA synchronization, 32-image batches, 100 sampling steps, and three timed repetitions per interval. The baseline and modified samplers used matched seeds and the same checkpoint.

## Results

| Reuse interval | Mean +/- SD time per batch | Encoder calls per sample | Speedup versus baseline |
|---:|---:|---:|---:|
| 1 | 1.372 +/- 0.006 s | 100 | 0.0% |
| 2 | 1.074 +/- 0.000 s | 50 | 21.8% |
| 4 | 0.927 +/- 0.003 s | 25 | 32.5% |

The runtime result supports the efficiency part of the hypothesis. The visual grids in the Colab notebook provide the qualitative comparison for generated images. The planned FID/KID run uses 1,000 generated images per condition and the CIFAR-10 test set as the reference. That quality metric is still pending and must be added before claiming that image quality was preserved quantitatively.

## Limitations and failure cases

The experiment uses a small model, low-resolution images, a single completed training run, and a limited sampling setup. Runtime savings may differ on larger UNets because the proportion of encoder computation changes with architecture and hardware. Feature reuse may also produce temporal inconsistency or visual artifacts when the interval becomes too large. The current evidence does not establish that interval 2 or interval 4 preserves quality on larger diffusion systems.

## Conclusion and next step

Feature reuse improved inference speed in this compact CIFAR-10 DDPM experiment. Interval 2 offers a moderate speedup, while interval 4 offers a larger speedup with a greater need for quality validation. The next required experiment is the matched FID/KID comparison across intervals 1, 2, and 4, followed by a three-seed sampling analysis if compute remains available.

## Links

- Colab notebook: https://colab.research.google.com/drive/1PP28NG3CYm-XnY-b9_JJhOB7WJ4qyJum
- GitHub repository: **PENDING PUBLIC REPOSITORY URL**

## References

1. J. Ho, A. Jain, and P. Abbeel. “Denoising Diffusion Probabilistic Models.” NeurIPS 2020. https://arxiv.org/abs/2006.11239
2. T. Li et al. “Faster Diffusion: Rethinking the Role of the Encoder for Diffusion Model Inference.” NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html
