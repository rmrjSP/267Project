# DDPM Feature Reuse: Report Draft Outline

## Abstract

State the question, baseline, feature-reuse modification, main runtime result, quality result, and qualified conclusion.

## 1. Introduction

Diffusion models produce high-quality images but require repeated denoising evaluations. This project studies whether redundancy in the UNet encoder can be exploited during inference.

Research question: Can reusing UNet encoder features across adjacent denoising steps reduce DDPM sampling time while preserving image quality?

Hypothesis: Reuse every two steps will reduce runtime with a small quality change; reuse every four steps will provide a larger speedup with a larger possible quality cost.

## 2. Paper synthesis

Explain DDPM's forward noising process, learned reverse process, noise-prediction objective, and iterative sampling bottleneck. Then explain Faster Diffusion's observation that encoder features change more slowly across adjacent timesteps and its feature-reuse strategy. The technical connection is that the recent paper changes the sampling computation of the foundational DDPM-style UNet.

## 3. Implementation

Describe the compact CIFAR-10 UNet, diffusion schedule, training objective, split, and separation of encoder and decoder paths. State clearly that this is a small-scale adaptation and isolates feature reuse rather than reproducing the full original system.

## 4. Experiments

Document hardware, software, seeds, model settings, training budget, sampling steps, batch size, timing methodology, and evaluation sample count. Compare reuse intervals 1, 2, and 4.

## 5. Results and analysis

Insert benchmark tables, runtime-quality plots, training curves, and sample grids. Explain whether the hypothesis was supported and discuss quality degradation, variance, timing overhead, and limitations of CIFAR-10 scale.

## 6. Conclusion

State the observed speed-quality tradeoff and one next experiment, such as testing a larger UNet, a different timestep schedule, or decoder-only recomputation.

## References and links

Add both primary papers, supporting sources, GitHub URL, and Colab URL.
