# DDPM Feature Reuse for Faster Sampling

Author: Ramraj Panesar

## Slide 1 — Project title

DDPM Feature Reuse for Faster Sampling

Compact CIFAR-10 study inspired by DDPM and Faster Diffusion.

## Slide 2 — Diffusion sampling bottleneck

Diffusion sampling repeatedly evaluates a denoising network. The encoder is recomputed at every step in the baseline, creating a target for inference-time optimization.

## Slide 3 — DDPM foundation

DDPM learns to reverse a gradual noising process. The project keeps the noise-prediction objective and iterative reverse process from the foundational method.

## Slide 4 — Faster Diffusion connection

Faster Diffusion motivates reusing encoder representations because nearby denoising steps can contain redundant features. This project isolates that idea in a compact DDPM.

## Slide 5 — Question and hypothesis

Question: Can encoder-feature reuse reduce sampling time while preserving image quality?

Hypothesis: Interval 2 will provide a useful speedup with a small quality change. Interval 4 will be faster but more likely to degrade quality.

## Slide 6 — Baseline and modification

Baseline: recompute the UNet encoder every step.

Modification: cache encoder features and reuse them on intermediate steps. The decoder still runs at each step.

## Slide 7 — Experimental setup

CIFAR-10, 32 by 32 images, compact UNet, 20,000 training steps, 100 sampling steps, T4 GPU, matched seeds, reuse intervals 1, 2, and 4.

## Slide 8 — Runtime results

Interval 1: 1.322 s per batch.

Interval 2: 1.031 s, 22.0% faster.

Interval 4: 0.906 s, 31.5% faster.

## Slide 9 — Quality results

Repeated-seed official metrics, 1,000 images per seed/condition (lower is better): FID interval 1 = 104.846 +/- 0.979, interval 2 = 105.615 +/- 1.847, interval 4 = 114.222 +/- 2.933. KID interval 1 = 0.046859 +/- 0.001880, interval 2 = 0.048055 +/- 0.003066, interval 4 = 0.048337 +/- 0.003322. Interval 4 was fastest but had worse quality; interval 2 stayed close to baseline.

## Slide 10 — Matched sample grids

Show the same-seed sample grids for intervals 1, 2, and 4. Discuss whether larger reuse intervals introduce artifacts or loss of detail.

## Slide 11 — Limitations

Small model, low resolution, limited compute, single completed training run, and simplified adaptation. Results should not be generalized directly to large text-to-image systems.

## Slide 12 — Conclusion

Feature reuse improved sampling efficiency in the compact experiment. Interval 2 is the practical compromise; interval 4 is faster but had worse FID and KID. A larger-model, more-seed study is the next step.

References: Ho et al., DDPM, NeurIPS 2020; Li et al., Faster Diffusion, NeurIPS 2024.
