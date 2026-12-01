# DDPM Feature Reuse for Faster Sampling

**Author:** Ramraj Panesar  
**Project:** Graduate Deep Learning Project  
**Primary question:** Can reusing UNet encoder features across adjacent denoising steps reduce DDPM sampling time while preserving generated-image quality?

## Abstract

This project studies feature reuse during diffusion-model inference. A compact CIFAR-10 DDPM provides the foundational baseline, while a cached-encoder sampler adapts the feature-reuse idea from Faster Diffusion. In the verified Colab run, reuse interval 2 reduced measured sampling time by 22.0% and interval 4 reduced it by 31.5% relative to the baseline interval 1. Official FID was computed on 1,000 generated images per condition; the results support a measurable speed-quality tradeoff in this small-scale adaptation.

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
| 1 | 1.322 +/- 0.001 s | 100 | 0.0% |
| 2 | 1.031 +/- 0.003 s | 50 | 22.0% |
| 4 | 0.906 +/- 0.001 s | 25 | 31.5% |

The runtime result supports the efficiency part of the hypothesis. The completed Colab quality cell generated 1,000 images for each interval and computed official FID with `torchmetrics`. Lower is better for the single-seed run: interval 1 = 105.5920, interval 2 = 103.4931, and interval 4 = 113.4190. A repeated-seed run used seeds 7001, 7002, and 7003, with 1,000 images per seed and interval. Across seeds, FID was 104.846 +/- 0.979 for interval 1, 105.615 +/- 1.847 for interval 2, and 114.222 +/- 2.933 for interval 4. KID was 0.046859 +/- 0.001880, 0.048055 +/- 0.003066, and 0.048337 +/- 0.003322, respectively. The repeated-seed results show that interval 4 consistently had worse quality, while interval 2 was close to baseline but not better on average. The visual grids in Colab provide complementary qualitative evidence.

## Limitations and failure cases

The experiment uses a small model, low-resolution images, one completed training run, limited compute, and 1,000 images per seed-condition. Runtime savings may differ on larger UNets because the proportion of encoder computation changes with architecture and hardware. Feature reuse may also produce temporal inconsistency or visual artifacts when the interval becomes too large. The current evidence does not establish that interval 2 or interval 4 preserves quality on larger diffusion systems.

## Conclusion and next step

Feature reuse improved inference speed in this compact CIFAR-10 DDPM experiment. Interval 2 is the practical compromise: it reduced runtime by 22.0% and stayed close to baseline quality across seeds. Interval 4 reduced runtime by 31.5% but worsened both FID and KID. These results support an efficiency/quality tradeoff in this compact setting, not a claim that more aggressive reuse universally preserves quality. A next experiment would use more seeds, more generated images, and a larger model.

## Links

- Colab notebook: https://colab.research.google.com/drive/1PP28NG3CYm-XnY-b9_JJhOB7WJ4qyJum
- GitHub repository: https://github.com/rmrjSP/267Project

## References

1. J. Ho, A. Jain, and P. Abbeel. “Denoising Diffusion Probabilistic Models.” NeurIPS 2020. https://arxiv.org/abs/2006.11239
2. T. Li et al. “Faster Diffusion: Rethinking the Role of the Encoder for Diffusion Model Inference.” NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html
